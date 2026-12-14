// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact 10-stage speaker DSP pipeline mirroring macOS's exact signal flow:
//!
//! ```text
//! Stereo In (L, R) + mvsc ∈ [0, 1]
//!   ├── NFP           Non-finite (NaN/Inf) input sanitization
//!   ├── Stage 01: Norm           — Lookahead broadband L/R-linked loudness normalizer (2ch)
//!   ├── Stage 02: VirtBass       — Analytical LR dry crossover + 6:1 multirate odd-harmonic wet path (2ch)
//!   ├── Stage 03: Tone1          — Static HPF + dynamic peaking EQ (2ch)
//!   ├── Stage 04: XTC            — Symmetric 2x2 640-pt overlap-save crosstalk cancellation FIR (2ch)
//!   ├── Stage 05: Tone2(mvsc)    — Volume-morphed loudness contour + dynamic EQ (2ch)
//!   ├── Stage 06: VolumeTaper    — Exact piecewise-linear dB volume curve(mvsc) + 20 Hz 3-tier smoother (2ch)
//!   ├── Stage 07: Comp           — Hierarchical 4-band LR4 stereo-linked compressor + ovs + sat (2ch)
//!   ├── Stage 08: Tone3          — 2ch -> Nch crossover + per-driver EQ + phase flip (Nch)
//!   ├── Stage 09: ControlFreak   — Per-band lookahead limiter + 4x TP + DeEsser + 2x OS + odd cubic shaper (Nch)
//!   └── Stage 10: LSM            — 3-tier resonance compensator + deterministic SafetyEngine (Nch)
//!         ↓
//! Protected N-channel driver output (e.g. LW, RW, LT, RT)
//! ```

mod aux_stages;
mod cfrk;
mod comp;
mod lsm_res;
mod norm;
mod tone;
mod virtbass;
mod volt;
mod xtc;

use crate::config::{ConfigError, DeviceConfig, DspStageConfig};
use crate::safety::{SafetyEngine, ViSenseSlice};

pub type StageTapFn<'f> = dyn FnMut(&'static str, &[&[f32]]) + 'f;

use self::aux_stages::{
    StageBuzz, StageDelay, StageGain, StageLowFlow, StageMatrix, StageRoute, StageVarEq,
};
use self::cfrk::Stage09ControlFreak;
use self::comp::Stage07Comp;
use self::lsm_res::Stage10ResonanceComp;
use self::norm::Stage01Norm;
use self::tone::ToneBank;
use self::virtbass::Stage02VirtBass;
use self::volt::Stage06VolumeTaper;
use self::xtc::Stage04Xtc;

const MAX_BLOCK_FRAMES: usize = 2048;

#[derive(Debug)]
enum GenericStage {
    Route(StageRoute),
    Norm(Box<Stage01Norm>),
    VirtBass(Box<Stage02VirtBass>),
    ToneBank(Box<ToneBank>),
    Xtc(Box<Stage04Xtc>),
    VarEq(Box<StageVarEq>),
    VolumeTaper(Stage06VolumeTaper),
    MbComp(Box<Stage07Comp>),
    ControlFreak(Box<Stage09ControlFreak>),
    Matrix(StageMatrix),
    Delay(StageDelay),
    Gain(StageGain),
    Buzz(StageBuzz),
    LowFlow(StageLowFlow),
    LsmResonators(Vec<Stage10ResonanceComp>),
}

/// Complete N-channel clean-room speaker DSP + safety pipeline.
#[derive(Debug)]
pub struct SpeakerPipeline {
    input_channels: usize,
    output_channels: usize,
    protection_enabled: bool,
    buf_a: Vec<Vec<f32>>,
    buf_b: Vec<Vec<f32>>,
    stages: Vec<GenericStage>,
    stage10_safety: SafetyEngine,
    #[cfg(any(test, feature = "sgv2-voicing"))]
    sgv2_ready: bool,
}

impl SpeakerPipeline {
    pub fn new(cfg: &DeviceConfig) -> Result<Self, ConfigError> {
        let sr = cfg.sample_rate_hz as f64;
        let in_ch = cfg.input_channels;
        let out_ch = cfg.output_channels;

        let mut stages = Vec::with_capacity(cfg.dsp.stages.len());
        let mut cur_ch = in_ch;
        let mut max_ch = in_ch.max(out_ch);

        for st in &cfg.dsp.stages {
            let gs = match st {
                DspStageConfig::Route(c) => {
                    cur_ch = c.outputs.len();
                    max_ch = max_ch.max(cur_ch);
                    GenericStage::Route(StageRoute::new(c))
                }
                DspStageConfig::Norm(c) => {
                    GenericStage::Norm(Box::new(Stage01Norm::new(c, cur_ch, sr)))
                }
                DspStageConfig::VirtBass(c) => {
                    GenericStage::VirtBass(Box::new(Stage02VirtBass::new(c, cur_ch, sr)))
                }
                DspStageConfig::ToneBank(c) => {
                    GenericStage::ToneBank(Box::new(ToneBank::new(c, cur_ch, sr)))
                }
                DspStageConfig::Xtc(c) => GenericStage::Xtc(Box::new(Stage04Xtc::new(c, sr))),
                DspStageConfig::VarEq(c) => {
                    GenericStage::VarEq(Box::new(StageVarEq::new(c, cur_ch, sr)))
                }
                DspStageConfig::VolumeTaper(c) => {
                    GenericStage::VolumeTaper(Stage06VolumeTaper::new(c, cur_ch, sr))
                }
                DspStageConfig::MbComp(c) => {
                    GenericStage::MbComp(Box::new(Stage07Comp::new(c, cur_ch, sr)))
                }
                DspStageConfig::ControlFreak(c) => {
                    GenericStage::ControlFreak(Box::new(Stage09ControlFreak::new(c, cur_ch, sr)))
                }
                DspStageConfig::Matrix(c) => {
                    cur_ch = c.matrix.len();
                    max_ch = max_ch.max(cur_ch);
                    GenericStage::Matrix(StageMatrix::new(c))
                }
                DspStageConfig::Delay(c) => GenericStage::Delay(StageDelay::new(c, cur_ch)),
                DspStageConfig::Gain(c) => GenericStage::Gain(StageGain::new(c)),
                DspStageConfig::Buzz(c) => GenericStage::Buzz(StageBuzz::new(c, cur_ch)),
                DspStageConfig::LowFlow(c) => GenericStage::LowFlow(StageLowFlow::new(c, cur_ch)),
                DspStageConfig::LsmResonators { configs } => GenericStage::LsmResonators(
                    configs
                        .iter()
                        .map(|rc| Stage10ResonanceComp::new(rc, cur_ch))
                        .collect(),
                ),
            };
            stages.push(gs);
        }

        Ok(Self {
            input_channels: in_ch,
            output_channels: out_ch,
            protection_enabled: true,
            buf_a: (0..max_ch.max(2))
                .map(|_| vec![0.0; MAX_BLOCK_FRAMES])
                .collect(),
            buf_b: (0..max_ch.max(2))
                .map(|_| vec![0.0; MAX_BLOCK_FRAMES])
                .collect(),
            stages,
            stage10_safety: SafetyEngine::new(&cfg.safety, cfg.sample_rate_hz)?,
            #[cfg(any(test, feature = "sgv2-voicing"))]
            sgv2_ready: Self::sgv2_topology(cfg),
        })
    }

    /// Enable or disable Stage 10b thermal/excursion protection (ONLY for offline `--render` DSP parity).
    pub fn set_protection_enabled(&mut self, enabled: bool) {
        self.protection_enabled = enabled;
    }

    /// Process one block of stereo input (`in_l`, `in_r`) through all stages into
    /// `out_drivers` (`out_channels` planar slices of length `in_l.len()`).
    pub fn process_block(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_drivers: &mut [&mut [f32]],
        mvsc: f64,
        vi_sense: ViSenseSlice<'_>,
    ) {
        self.process_block_with_taps(in_l, in_r, out_drivers, mvsc, vi_sense, None);
    }

    /// Same as `process_block`, optionally emitting per-stage audio buffers to `tap`
    /// (`tap(stage_name, planar_slices)`) for stage-by-stage parity verification against macOS.
    pub fn process_block_with_taps(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_drivers: &mut [&mut [f32]],
        mvsc: f64,
        vi_sense: ViSenseSlice<'_>,
        mut tap: Option<&mut StageTapFn<'_>>,
    ) {
        let n = in_l.len();
        assert_eq!(in_r.len(), n);
        assert_eq!(out_drivers.len(), self.output_channels);
        if n == 0 {
            return;
        }
        // Sanitize mvsc before any stage uses it (f64::NAN.clamp returns NaN).
        let mvsc = if mvsc.is_finite() {
            mvsc.clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Chunk large blocks into <= 2048-frame sub-blocks so steady-state RT never heap-allocates.
        const MAX_CHUNK: usize = MAX_BLOCK_FRAMES;
        if n > MAX_CHUNK {
            let mut off = 0;
            while off < n {
                let len = (n - off).min(MAX_CHUNK);
                let mut sub_out: Vec<&mut [f32]> = out_drivers
                    .iter_mut()
                    .map(|ch| &mut ch[off..off + len])
                    .collect();
                let sub_vi_storage = vi_sense.map(|sl| {
                    sl.iter()
                        .map(|opt| opt.map(|(v, i)| (&v[off..off + len], &i[off..off + len])))
                        .collect::<Vec<_>>()
                });
                let sub_tap = tap.as_deref_mut();
                self.process_chunk_with_taps(
                    &in_l[off..off + len],
                    &in_r[off..off + len],
                    &mut sub_out,
                    mvsc,
                    sub_vi_storage.as_deref(),
                    sub_tap,
                );
                off += len;
            }
            return;
        }
        self.process_chunk_with_taps(in_l, in_r, out_drivers, mvsc, vi_sense, tap);
    }

    fn process_chunk_with_taps(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_drivers: &mut [&mut [f32]],
        mvsc: f64,
        vi_sense: ViSenseSlice<'_>,
        mut tap: Option<&mut StageTapFn<'_>>,
    ) {
        self.process_voicing_chunk(in_l, in_r, out_drivers, mvsc, tap.as_deref_mut());
        // Stage 10b: deterministic thermal + Thiele-Small excursion safety engine
        if self.protection_enabled {
            self.stage10_safety.process_planar(out_drivers, vi_sense);
        }
        if let Some(cb) = tap {
            let refs: Vec<&[f32]> = out_drivers.iter().map(|v| &v[..]).collect();
            cb("10_LSM", &refs);
        }
    }

    // The host must independently verify the approved J715 configuration
    // and SGv2 wiring. Only the SPP3 geometry has been reviewed here.
    #[cfg(any(test, feature = "sgv2-voicing"))]
    fn sgv2_topology(cfg: &DeviceConfig) -> bool {
        if (cfg.acoustic_id, cfg.speaker_id, cfg.sample_rate_hz) != (38, Some(3), 48_000)
            || (cfg.input_channels, cfg.output_channels) != (2, 6)
        {
            return false;
        }
        let mut channels = 2;
        let mut tapers = 0;
        for stage in &cfg.dsp.stages {
            match stage {
                DspStageConfig::Route(r) => channels = r.outputs.len(),
                DspStageConfig::Matrix(m) => channels = m.matrix.len(),
                DspStageConfig::VolumeTaper(t) => {
                    if t.curve_db.len() < 2 || !t.curve_db.iter().all(|v| v.is_finite()) {
                        return false;
                    }
                    tapers += 1;
                }
                // An odd-width dynamic tone bank may allocate on its first morph.
                DspStageConfig::ToneBank(_) if channels % 2 != 0 => return false,
                DspStageConfig::LsmResonators { .. } => return false,
                _ => {}
            }
            if !(1..=32).contains(&channels) {
                return false;
            }
        }
        channels == 6 && tapers == 1
    }

    // Called immediately after the AID38 speaker-3 digest check. Leave
    // worker/standalone Gravity and generic volume-taper boxes untouched.
    #[cfg(any(test, feature = "sgv2-voicing"))]
    pub(crate) fn j715_voicing(cfg: &DeviceConfig) -> Option<Self> {
        let mut pipeline = Self::new(cfg).ok()?;
        if !pipeline.sgv2_ready {
            return None;
        }
        let stages = &mut pipeline.stages;
        let at = stages.iter().position(|s| matches!(s, GenericStage::VolumeTaper(_)))?;
        if !matches!(stages.get(at + 1), Some(GenericStage::Xtc(_))) {
            return None;
        }
        let GenericStage::VolumeTaper(taper) = &mut stages[at] else {
            return None;
        };
        if !taper.select_j715_hal() {
            return None;
        }
        // All three movable shelves in the pinned graph must be
        // represented. Drop the entire instance on an ambiguous anchor.
        let mut shelves = 0;
        for stage in stages {
            if let GenericStage::ToneBank(bank) = stage {
                shelves += bank.select_j715_shelves()?;
            }
        }
        (shelves == 3).then_some(pipeline)
    }

    /// Render one stereo quantum into SGv2 program lanes, before protection.
    /// No PCM, amplifier gain, sense or local Stage 10b processing belongs
    /// here. Only the downstream SGv2 protection graph may consume these
    /// lanes. The host passes the cubic slider scalar exactly once.
    ///
    /// A fault silences all ports and invalidates the instance. The caller
    /// must instantiate a fresh chain before accepting further program audio.
    #[cfg(any(test, feature = "sgv2-voicing"))]
    pub(crate) fn process_sgv2_voicing(
        &mut self,
        left: &[f32],
        right: &[f32],
        out: &mut [&mut [f32]; 6],
        mvsc: f64,
    ) -> bool {
        let n = left.len();
        let muted = mvsc == 0.;
        self.sgv2_ready &= self.protection_enabled
            && (1..=512).contains(&n)
            && right.len() == n
            && out.iter().all(|lane| lane.len() == n)
            && (0.0..=1.0).contains(&mvsc)
            && left.iter().chain(right).all(|x| x.is_finite());
        if self.sgv2_ready {
            // Advance filter history on zeros during mute. Neither residual
            // output nor muted client audio may reach downstream ports.
            const SILENCE: [f32; 512] = [0.; 512];
            let (l, r) = if muted {
                (&SILENCE[..n], &SILENCE[..n])
            } else {
                (left, right)
            };
            self.process_voicing_chunk(l, r, out, mvsc, None);
            self.sgv2_ready = out.iter().all(|lane| lane.iter().all(|x| x.is_finite()));
        }
        if !self.sgv2_ready || muted {
            for lane in out {
                lane.fill(0.);
            }
        }
        self.sgv2_ready
    }

    fn process_voicing_chunk(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_drivers: &mut [&mut [f32]],
        mvsc: f64,
        mut tap: Option<&mut StageTapFn<'_>>,
    ) {
        let n = in_l.len();
        // Both scratch banks are sized once in new(). Every caller either
        // chunks to MAX_BLOCK_FRAMES or enforces the smaller SGv2 quantum.
        debug_assert!(n <= MAX_BLOCK_FRAMES);

        // NFP: Non-Finite & Overrange Protection (sanitize NaN/Inf and bound to +24 dBFS at pipeline entry)
        {
            let (first, rest) = self.buf_a.split_at_mut(1);
            let l = &mut first[0][..n];
            for i in 0..n {
                l[i] = if in_l[i].is_finite() {
                    in_l[i].clamp(-16.0, 16.0)
                } else {
                    0.0
                };
            }
            if !rest.is_empty() {
                let r = &mut rest[0][..n];
                for i in 0..n {
                    r[i] = if in_r[i].is_finite() {
                        in_r[i].clamp(-16.0, 16.0)
                    } else {
                        0.0
                    };
                }
            }
            for extra in rest.iter_mut().skip(1) {
                extra[..n].fill(0.0);
            }
        }

        let mut active_is_a = true;
        let mut cur_ch = self.input_channels;
        let mut taper_db: Option<f64> = None;
        let mut tone_idx = 0usize;
        let num_stages = self.stages.len();

        for idx in 0..num_stages {
            let next_is_cfrk = idx + 1 < num_stages
                && matches!(self.stages[idx + 1], GenericStage::ControlFreak(_));
            match &mut self.stages[idx] {
                GenericStage::Route(r) => {
                    let (src_v, dst_v) = if active_is_a {
                        (&self.buf_a, &mut self.buf_b)
                    } else {
                        (&self.buf_b, &mut self.buf_a)
                    };
                    let mut src_refs: [&[f32]; 32] = [&[][..]; 32];
                    for (d, s) in src_refs[..cur_ch].iter_mut().zip(src_v[..cur_ch].iter()) {
                        *d = &s[..n];
                    }
                    let next_ch = r.outputs.len();
                    let mut dst_refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                    for (d, s) in dst_refs[..next_ch]
                        .iter_mut()
                        .zip(dst_v[..next_ch].iter_mut())
                    {
                        *d = &mut s[..n];
                    }
                    cur_ch = r.process(&src_refs[..cur_ch], &mut dst_refs[..next_ch]);
                    active_is_a = !active_is_a;
                }
                GenericStage::Matrix(m) => {
                    let (src_v, dst_v) = if active_is_a {
                        (&self.buf_a, &mut self.buf_b)
                    } else {
                        (&self.buf_b, &mut self.buf_a)
                    };
                    let mut src_refs: [&[f32]; 32] = [&[][..]; 32];
                    for (d, s) in src_refs[..cur_ch].iter_mut().zip(src_v[..cur_ch].iter()) {
                        *d = &s[..n];
                    }
                    let next_ch = m.matrix.len();
                    let mut dst_refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                    for (d, s) in dst_refs[..next_ch]
                        .iter_mut()
                        .zip(dst_v[..next_ch].iter_mut())
                    {
                        *d = &mut s[..n];
                    }
                    cur_ch = m.process(&src_refs[..cur_ch], &mut dst_refs[..next_ch]);
                    active_is_a = !active_is_a;
                }
                in_place => {
                    let cur_v = if active_is_a {
                        &mut self.buf_a
                    } else {
                        &mut self.buf_b
                    };
                    let mut ch_refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                    for (d, s) in ch_refs[..cur_ch].iter_mut().zip(cur_v[..cur_ch].iter_mut()) {
                        *d = &mut s[..n];
                    }
                    let sl = &mut ch_refs[..cur_ch];
                    let tap_label: Option<&'static str> = match in_place {
                        GenericStage::Norm(s) => {
                            s.process(sl);
                            Some("01_Norm")
                        }
                        GenericStage::VirtBass(s) => {
                            s.process(sl);
                            Some("02_VirtBass")
                        }
                        GenericStage::ToneBank(s) => {
                            s.process(sl, mvsc, taper_db);
                            tone_idx += 1;
                            match tone_idx {
                                1 => Some("03_Tone1"),
                                2 => Some("05_Tone2"),
                                3 => Some("08_Tone3"),
                                _ => None,
                            }
                        }
                        GenericStage::Xtc(s) => {
                            s.process_planar(sl);
                            Some("04_XTC")
                        }
                        GenericStage::VarEq(s) => {
                            s.process(sl, mvsc);
                            None
                        }
                        GenericStage::VolumeTaper(s) => {
                            taper_db = Some(s.process(sl, mvsc));
                            Some("06_AUVolumeTaper")
                        }
                        GenericStage::MbComp(s) => {
                            s.process(sl, taper_db);
                            Some("07_Comp")
                        }
                        GenericStage::ControlFreak(s) => {
                            s.process(sl);
                            if next_is_cfrk {
                                None
                            } else {
                                Some("09_ControlFreak")
                            }
                        }
                        GenericStage::Delay(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::Gain(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::Buzz(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::LowFlow(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::LsmResonators(list) => {
                            let apply_delay = !self.protection_enabled;
                            for res in list.iter_mut() {
                                res.process(sl, apply_delay);
                            }
                            None
                        }
                        GenericStage::Route(_) | GenericStage::Matrix(_) => unreachable!(),
                    };
                    if let (Some(label), Some(cb)) = (tap_label, tap.as_deref_mut()) {
                        let mut ro_refs: [&[f32]; 32] = [&[][..]; 32];
                        for (d, s) in ro_refs[..cur_ch].iter_mut().zip(sl.iter()) {
                            *d = &s[..];
                        }
                        cb(label, &ro_refs[..cur_ch]);
                    }
                }
            }
        }

        let final_v = if active_is_a {
            &self.buf_a
        } else {
            &self.buf_b
        };
        for (c, dst) in out_drivers.iter_mut().enumerate() {
            dst.copy_from_slice(&final_v[c][..n]);
        }
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn safety(&self) -> &SafetyEngine {
        &self.stage10_safety
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn safety_mut(&mut self) -> &mut SafetyEngine {
        &mut self.stage10_safety
    }
}

#[cfg(test)]
mod sgv2_tests {
    use super::*;
    use crate::runtime::tests::fixture;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    // Only count heap activity on the current test thread while rendering.
    // The real audio thread never installs this allocator.
    thread_local! {
        static HEAP_CALLS: Cell<Option<usize>> = const { Cell::new(None) };
    }
    struct CountHeap;
    impl CountHeap {
        fn record() {
            let _ = HEAP_CALLS.try_with(|calls| {
                if let Some(n) = calls.get() {
                    calls.set(Some(n.saturating_add(1)));
                }
            });
        }
    }
    #[global_allocator]
    static ALLOCATOR: CountHeap = CountHeap;
    // SAFETY: Record a thread-local counter without allocating, then forward
    // every allocation and release unchanged to the same system allocator.
    unsafe impl GlobalAlloc for CountHeap {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            Self::record();
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            Self::record();
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[test]
    fn voicing_matches_last_stage_tap_and_preserves_worker_protection() {
        let cfg = fixture();
        let mut voice = SpeakerPipeline::new(&cfg).unwrap();
        let mut worker = SpeakerPipeline::new(&cfg).unwrap();
        let left = std::array::from_fn::<_, 512, _>(|i| (i as f32 * 0.23).sin() * 0.1);
        let right = left.map(|x| -x * 0.5);
        let mut out = [[0.; 512]; 6];
        let mut protected = out;
        for (frames, slider) in [(512, 1.), (1, 0.75), (128, 0.5), (256, 0.25), (511, 1.)] {
            let (l, r) = (&left[..frames], &right[..frames]);
            let mut ports = out.each_mut().map(|a| &mut a[..frames]);
            HEAP_CALLS.set(Some(0));
            let ok = voice.process_sgv2_voicing(l, r, &mut ports, slider);
            let count = HEAP_CALLS.replace(None);
            assert!(ok);
            assert_eq!(count, Some(0));
            let mut taps = 0;
            worker.process_block_with_taps(
                l,
                r,
                &mut protected.each_mut().map(|a| &mut a[..frames]),
                slider,
                None,
                Some(&mut |name, lanes| {
                    // The fixture routes stereo through one taper into six
                    // lanes and ends with a tone bank, before Stage 10b.
                    if name == "03_Tone1" {
                        assert_eq!(lanes.len(), 6);
                        for (lane, reference) in ports.iter().zip(lanes) {
                            assert_eq!(&**lane, *reference);
                        }
                        taps += 1;
                    }
                }),
            );
            assert_eq!(taps, 1);
            assert!(voice.protection_enabled && worker.protection_enabled);
            if frames == 512 {
                assert!(out.iter().all(|lane| lane.iter().any(|v| *v != 0.)));
                assert_ne!(out, protected);
            }
        }
    }

    #[test]
    fn routed_stereo_has_one_taper_and_mute_clears_every_lane() {
        let mut cfg = fixture();
        cfg.dsp
            .stages
            .retain(|s| !matches!(s, DspStageConfig::ToneBank(_)));
        for slider in [0.5, 1.0] {
            let mut voice = SpeakerPipeline::new(&cfg).unwrap();
            for control in [slider, 0.] {
                let mut out = [[f32::NAN; 512]; 6];
                assert!(voice.process_sgv2_voicing(
                    &[0.125; 512],
                    &[-0.25; 512],
                    &mut out.each_mut().map(|a| &mut a[..]),
                    control
                ));
                let gain = if control == 0. {
                    0.
                } else if control == 1. {
                    1.
                } else {
                    10f32.powf(-15.2184 / 20.)
                };
                for (i, lane) in out.iter().enumerate() {
                    let expected = gain * if i % 2 == 0 { 0.125 } else { -0.25 };
                    assert!(lane.iter().all(|x| if control == 0. {
                        x.to_bits() == 0
                    } else {
                        (*x - expected).abs() < 1e-5
                    }));
                }
            }
        }
    }

    #[test]
    fn invalid_port_input_or_output_silences_all_lanes_and_latches() {
        for kind in 0..13 {
            let mut cfg = fixture();
            match kind {
                9 => cfg.speaker_id = None,
                10 => {
                    cfg.dsp.stages.remove(0);
                }
                11 => cfg.dsp.stages.push(cfg.dsp.stages[0].clone()),
                12 => {
                    let DspStageConfig::Route(r) = &mut cfg.dsp.stages[1] else {
                        unreachable!()
                    };
                    r.outputs[5][0].gain = f64::MAX;
                }
                _ => {}
            }
            let mut voice = SpeakerPipeline::new(&cfg).unwrap();
            let mut out = [[1.; 513]; 6];
            let mut left = [0.2; 513];
            let mut right = [-0.3; 513];
            let mut n = 512;
            let mut slider = 0.5;
            match kind {
                0 => left[511] = f32::NAN,
                1 => right[0] = f32::INFINITY,
                2 => slider = f64::NAN,
                3 => slider = -0.1,
                4 => slider = 1.1,
                5 => n = 0,
                6 => n = 513,
                _ => {}
            }
            let mut ports = out.each_mut().map(|a| &mut a[..n]);
            if kind == 7 {
                ports[4] = &mut [];
            }
            let nr = if kind == 8 { n - 1 } else { n };
            assert!(
                !voice.process_sgv2_voicing(&left[..n], &right[..nr], &mut ports, slider),
                "{kind}"
            );
            assert!(ports.iter().all(|a| a.iter().all(|x| x.to_bits() == 0)));
            let mut ports = out.each_mut().map(|a| &mut a[..512]);
            assert!(!voice.process_sgv2_voicing(&[0.2; 512], &[-0.3; 512], &mut ports, 0.5));
            assert!(ports.iter().all(|a| a.iter().all(|x| x.to_bits() == 0)));
        }
    }
}
