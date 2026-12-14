// SPDX-License-Identifier: GPL-2.0-or-later
//! Private comparison filter for the program inputs of SGv2. An instance
//! cannot own the hardware gate. The host must keep the original lane map,
//! telemetry, output limiter, graph checks and supervisor in place.
use crate::config::{EXPECTED_CONFIG_HASHES, HardwareIdentity, load_and_verify_config};
use crate::dsp::SpeakerPipeline;
use std::ffi::{c_char, c_void};
use std::os::unix::fs::MetadataExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;

type Handle = *mut c_void;
const MAX: usize = 512;
const VOLUME: usize = 8;
const DB: usize = 9;
const HEALTH: usize = 10;
const PORTS: usize = 11;

#[repr(C)]
struct Descriptor {
    uri: *const c_char,
    instantiate:
        unsafe extern "C" fn(*const Descriptor, f64, *const c_char, *const *const c_void) -> Handle,
    connect: unsafe extern "C" fn(Handle, u32, *mut c_void),
    activate: unsafe extern "C" fn(Handle),
    run: unsafe extern "C" fn(Handle, u32),
    deactivate: unsafe extern "C" fn(Handle),
    cleanup: unsafe extern "C" fn(Handle),
    extension: unsafe extern "C" fn(*const c_char) -> *const c_void,
}

// SAFETY: The only data pointer in this immutable ABI table is a static URI.
unsafe impl Sync for Descriptor {}
static DESCRIPTOR: Descriptor = Descriptor {
    uri: c"urn:omarchy:gravity:j715:voice".as_ptr(),
    instantiate,
    connect,
    activate,
    run,
    deactivate,
    cleanup,
    extension,
};

#[unsafe(no_mangle)]
extern "C" fn lv2_descriptor(index: u32) -> *const Descriptor {
    if index == 0 { &DESCRIPTOR } else { ptr::null() }
}

fn load() -> Option<SpeakerPipeline> {
    // The lab supplies only a hash-pinned tuning. Never export unit
    // calibration, raw sensor data or identity to a PipeWire client.
    let root = Path::new("/run/gravity-voicing");
    let file = root.join("AID38_spk3.json");
    let dir = root.symlink_metadata().ok()?;
    let st = file.symlink_metadata().ok()?;
    if !dir.is_dir()
        || dir.uid() != 0
        || dir.mode() & 0o7777 != 0o750
        || !st.is_file()
        || st.uid() != 0
        || st.gid() != dir.gid()
        || st.nlink() != 1
        || st.mode() & 0o7777 != 0o440
        || st.len() > (16 << 20)
    {
        return None;
    }
    // Select the single reviewed *tuning* hash. Physical identity, calibration
    // and protection belong independently to SGv2 and its own checked blob.
    let variant = HardwareIdentity {
        acoustic_id: 38,
        speaker_id: Some(3),
        spts: vec![],
    };
    let cfg = load_and_verify_config(&file, &variant, EXPECTED_CONFIG_HASHES).ok()?;
    SpeakerPipeline::j715_voicing(&cfg)
}

// A hard mute must not expose a previous program's delay buffers on a
// quick unmute. Flush at wall-clock speed, with one DSP pass per sample.
// These conservative regression limits are specific to this offline port.
// They are not a thermal model or a replacement for SGv2 protection.
// The measured high-to-quiet path needed 10,240 frames. Reserve a
// further full quiet window before admitting the next program.
const FLUSH_FRAMES: usize = 12_288;
const QUIET_FRAMES: usize = 2048;
const QUIET_LEVEL: f32 = 1e-8;
const FADE_FRAMES: usize = 960;

#[derive(Default)]
struct Drain {
    elapsed: usize,
    quiet: usize,
    stable: usize,
}

impl Drain {
    fn ready(&self) -> bool {
        self.elapsed >= FLUSH_FRAMES && self.quiet >= QUIET_FRAMES
    }

    fn observe(&mut self, lanes: &[&mut [f32]; 6], len: usize) -> bool {
        self.elapsed = self.elapsed.saturating_add(len);
        self.stable = self.stable.saturating_add(len);
        for frame in 0..len {
            if lanes.iter().all(|row| row[frame].abs() < QUIET_LEVEL) {
                self.quiet = self.quiet.saturating_add(1);
            } else {
                self.quiet = 0;
            }
        }
        // A chain that cannot settle after one second at a stable setting
        // must fault. A timeout must never authorize output.
        self.stable < 48_000 || self.ready()
    }
}

struct Voice {
    pipeline: Option<SpeakerPipeline>,
    ports: [*mut f32; PORTS],
    fault: bool,
    active: bool,
    dirty: bool,
    last_level: f32,
    drain: Option<Drain>,
    fade: usize,
    input: [[f32; MAX]; 2],
    output: [[f32; MAX]; 6],
}

fn valid_program(lane: &[f32]) -> bool {
    lane.iter().all(|s| s.is_finite() && s.abs() < 1.)
}

impl Voice {
    fn new(pipeline: Option<SpeakerPipeline>) -> Self {
        Self {
            fault: pipeline.is_none(),
            pipeline,
            ports: [ptr::null_mut(); PORTS],
            active: false,
            dirty: false,
            last_level: 0.,
            drain: None,
            fade: FADE_FRAMES,
            input: [[0.; MAX]; 2],
            output: [[0.; MAX]; 6],
        }
    }

    // SAFETY: The LV2 host connects n readable frames per input and n
    // writable frames per output. Control ports refer to individual floats.
    unsafe fn process(&mut self, n: usize) -> bool {
        if self.fault || !self.active || self.ports[..=VOLUME].iter().any(|p| p.is_null()) {
            return false;
        }
        let volume = unsafe { *self.ports[VOLUME] };
        if !(0.0..=1.0).contains(&volume)
            || (!self.ports[DB].is_null() && unsafe { *self.ports[DB] } != 1.0)
        {
            return false;
        }
        // LV2 permits in-place I/O. Never form mutable references to
        // host memory. Copy both stereo inputs before writing any output.
        let Some(pipeline) = &mut self.pipeline else {
            return false;
        };
        if volume == 0. && self.dirty {
            self.drain = Some(Drain::default());
            self.dirty = false;
        }
        // During a mute keep the last positive setting. The pipeline's
        // scalar-zero path masks residuals, so it cannot prove quiescence.
        if volume > 0. && self.last_level != volume {
            if let Some(drain) = &mut self.drain {
                drain.quiet = 0;
                drain.stable = 0;
            }
            self.last_level = volume;
        }
        for at in (0..n).step_by(MAX) {
            let len = (n - at).min(MAX);
            for c in 0..2 {
                unsafe {
                    ptr::copy_nonoverlapping(
                        self.ports[c].add(at),
                        self.input[c].as_mut_ptr(),
                        len,
                    );
                }
            }
            let mut leading = 0;
            if let Some(drain) = &self.drain {
                if self
                    .input
                    .iter()
                    .any(|row| row[..len].iter().any(|x| !x.is_finite()))
                {
                    return false;
                }
                let first = (0..len).find(|&i| self.input[0][i] != 0. || self.input[1][i] != 0.);
                if let Some(start) = first.filter(|_| volume > 0. && drain.ready()) {
                    self.drain = None;
                    self.fade = 0;
                    leading = start;
                } else {
                    for row in &mut self.input {
                        row[..len].fill(0.);
                    }
                }
            }
            let level = if self.drain.is_some() {
                self.last_level
            } else {
                volume
            };
            if self.drain.is_none() && volume > 0. && !self.dirty {
                self.dirty = self
                    .input
                    .iter()
                    .any(|row| row[..len].iter().any(|&x| x != 0.));
            }
            // Starting a fresh signal at an arbitrary phase can excite
            // the filters even if the old tail has settled. Window the
            // INPUT too. Use the same phase for stereo and all outputs.
            if self.drain.is_none() && self.fade < FADE_FRAMES {
                for i in leading..len {
                    let gain =
                        (self.fade + i - leading).min(FADE_FRAMES) as f32 / FADE_FRAMES as f32;
                    for row in &mut self.input {
                        row[i] *= gain;
                    }
                }
            }
            let mut lanes = self.output.each_mut().map(|row| &mut row[..len]);
            if !pipeline.process_sgv2_voicing(
                &self.input[0][..len],
                &self.input[1][..len],
                &mut lanes,
                level.into(),
            ) || lanes.iter().any(|row| !valid_program(row))
            {
                return false;
            }
            if let Some(drain) = &mut self.drain {
                if !drain.observe(&lanes, len) {
                    return false;
                }
                for row in &mut lanes {
                    row.fill(0.);
                }
            } else if self.fade < FADE_FRAMES {
                for i in 0..len {
                    let gain = if i < leading {
                        0.
                    } else {
                        let gain = self.fade as f32 / FADE_FRAMES as f32;
                        self.fade = (self.fade + 1).min(FADE_FRAMES);
                        gain
                    };
                    for row in &mut lanes {
                        row[i] *= gain;
                    }
                }
            }
            for (idx, row) in lanes.iter().enumerate() {
                unsafe {
                    ptr::copy_nonoverlapping(row.as_ptr(), self.ports[idx + 2].add(at), len);
                }
            }
        }
        true
    }
}

unsafe extern "C" fn instantiate(
    _: *const Descriptor,
    rate: f64,
    _: *const c_char,
    _: *const *const c_void,
) -> Handle {
    if rate != 48_000. {
        return ptr::null_mut();
    }
    let pipeline = catch_unwind(load).unwrap_or(None);
    Box::into_raw(Box::new(Voice::new(pipeline))).cast()
}

unsafe extern "C" fn connect(h: Handle, port: u32, data: *mut c_void) {
    if let Some(v) = unsafe { h.cast::<Voice>().as_mut() } {
        if let Some(slot) = v.ports.get_mut(port as usize) {
            *slot = data.cast();
        }
    }
}
unsafe extern "C" fn activate(h: Handle) {
    if let Some(v) = unsafe { h.cast::<Voice>().as_mut() } {
        v.active = true;
    }
}
unsafe extern "C" fn deactivate(h: Handle) {
    if let Some(v) = unsafe { h.cast::<Voice>().as_mut() } {
        // The comparison instance is single-use. Never restart stale filter
        // history on a new session. A graph restart needs a fresh instance.
        v.active = false;
        v.fault = true;
    }
}
unsafe extern "C" fn run(h: Handle, frames: u32) {
    let Some(v) = (unsafe { h.cast::<Voice>().as_mut() }) else {
        return;
    };
    let n = frames as usize;
    let ok = catch_unwind(AssertUnwindSafe(|| unsafe { v.process(n) })).unwrap_or(false);
    if !ok {
        v.fault = true;
        for p in &v.ports[2..8] {
            if !p.is_null() {
                unsafe {
                    ptr::write_bytes(*p, 0, n);
                }
            }
        }
    }
    if !v.ports[HEALTH].is_null() {
        unsafe {
            *v.ports[HEALTH] = if ok { 0. } else { 1. };
        }
    }
}
unsafe extern "C" fn cleanup(h: Handle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h.cast::<Voice>()) });
    }
}
unsafe extern "C" fn extension(_: *const c_char) -> *const c_void {
    ptr::null()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::tests::fixture;

    const FRAMES: usize = 1024;
    const UNTOUCHED: f32 = 17.0;

    // A synthetic host. Build the instance directly, without consulting the
    // tuning file, a device tree, a service or any device.
    struct Host {
        handle: Handle,
        stereo: [[f32; FRAMES]; 2],
        lanes: [[f32; FRAMES]; 6],
        volume: f32,
        db: f32,
        health: f32,
    }

    impl Host {
        fn new() -> Self {
            let pipe = SpeakerPipeline::new(&fixture()).unwrap();
            let handle = Box::into_raw(Box::new(Voice::new(Some(pipe)))).cast();
            // SAFETY: The handle owns a fresh Voice until Drop.
            unsafe { (DESCRIPTOR.activate)(handle) };
            Self {
                handle,
                stereo: [
                    std::array::from_fn(|i| 0.04 * (i as f32 * 0.087).sin()),
                    std::array::from_fn(|i| 0.02 * (i as f32 * 0.61).cos()),
                ],
                lanes: [[UNTOUCHED; FRAMES]; 6],
                volume: 0.75,
                db: 1.,
                health: f32::NAN,
            }
        }

        fn render(&mut self, n: usize, in_place: bool, missing: Option<usize>) {
            assert!(n <= FRAMES);
            self.lanes.fill([UNTOUCHED; FRAMES]);
            self.health = f32::NAN;
            let mut ports = [ptr::null_mut(); PORTS];
            for (p, buffer) in ports[..2].iter_mut().zip(&mut self.stereo) {
                *p = buffer.as_mut_ptr();
            }
            for (p, buffer) in ports[2..8].iter_mut().zip(&mut self.lanes) {
                *p = buffer.as_mut_ptr();
            }
            if in_place {
                // Deliberately overlap the first output with the second input.
                ports[2] = ports[1];
                ports[3] = ports[0];
            }
            ports[VOLUME] = &raw mut self.volume;
            ports[DB] = &raw mut self.db;
            ports[HEALTH] = &raw mut self.health;
            if let Some(index) = missing {
                ports[index] = ptr::null_mut();
            }
            // SAFETY: Every connected buffer lives through run, and the
            // complete port table is renewed before each subsequent call.
            unsafe {
                for (i, p) in ports.into_iter().enumerate() {
                    (DESCRIPTOR.connect)(self.handle, i as u32, p.cast());
                }
                (DESCRIPTOR.run)(self.handle, n as u32);
            }
        }
    }

    impl Drop for Host {
        fn drop(&mut self) {
            // SAFETY: Unique live allocation created by Host::new.
            unsafe { (DESCRIPTOR.cleanup)(self.handle) }
        }
    }

    #[test]
    fn six_lane_host_matches_reference_and_allows_in_place_buffers() {
        assert!(std::ptr::eq(lv2_descriptor(0), &DESCRIPTOR));
        assert!(lv2_descriptor(1).is_null());
        for n in [0, 128, 512, 513, 1024] {
            let mut host = Host::new();
            let mut in_place = Host::new();
            let mut reference = SpeakerPipeline::new(&fixture()).unwrap();
            let mut expected = [[UNTOUCHED; FRAMES]; 6];
            for at in (0..n).step_by(512) {
                let end = (at + 512).min(n);
                assert!(reference.process_sgv2_voicing(
                    &host.stereo[0][at..end],
                    &host.stereo[1][at..end],
                    &mut expected.each_mut().map(|lane| &mut lane[at..end]),
                    host.volume.into(),
                ));
            }
            host.render(n, false, None);
            in_place.render(n, true, Some(DB));
            assert_eq!((host.health, in_place.health), (0., 0.));
            for (k, lane) in expected.iter().enumerate() {
                assert_eq!(&host.lanes[k], lane);
                let aliased = if k < 2 {
                    &in_place.stereo[1 - k]
                } else {
                    &in_place.lanes[k]
                };
                assert_eq!(&aliased[..n], &lane[..n]);
                if k < 2 {
                    assert_eq!(&aliased[n..], &host.stereo[1 - k][n..]);
                } else {
                    assert_eq!(&aliased[n..], &lane[n..]);
                }
                if n != 0 {
                    assert!(lane[..n].iter().all(|x| x.is_finite() && x.abs() <= 1.));
                    assert!(lane[..n].iter().any(|x| *x != 0.));
                }
            }
        }
    }

    #[test]
    fn mute_clears_filter_tails_and_allows_a_new_quantum() {
        let mut host = Host::new();
        host.render(512, false, None);
        assert_eq!(host.health, 0.);
        host.volume = 0.;
        host.render(1024, true, None);
        assert_eq!(host.health, 0.);
        for lane in host.stereo.iter().chain(&host.lanes[2..]) {
            assert!(lane.iter().all(|x| x.to_bits() == 0));
        }
        host.volume = 0.5;
        host.stereo[1].fill(-0.01);
        let mut recovered = false;
        for i in 0..92 {
            host.render(512, false, None);
            assert_eq!(host.health, 0.);
            if host.lanes[5][..512].iter().any(|x| *x != 0.) {
                assert!(i * 512 + 1024 >= FLUSH_FRAMES);
                recovered = true;
                break;
            }
        }
        assert!(recovered);
    }

    #[test]
    fn zero_and_short_mutes_block_stale_output_until_new_input() {
        for gap in [0, 1, 128, 512, 1024] {
            let mut host = Host::new();
            host.volume = 1.;
            host.render(1024, false, None);
            host.volume = 0.;
            host.render(gap, false, None);
            host.volume = 0.25;
            host.stereo.fill([0.; FRAMES]);
            for _ in 0..48 {
                host.render(1024, false, None);
                assert_eq!(host.health, 0.);
                assert!(host.lanes.iter().flatten().all(|x| x.to_bits() == 0));
            }
            host.stereo[0][100..].fill(0.01);
            host.render(1024, false, None);
            assert_eq!(host.health, 0.);
            assert!(
                host.lanes
                    .iter()
                    .all(|lane| lane[..101].iter().all(|&x| x == 0.))
            );
            assert!(host.lanes[0].iter().any(|&x| x != 0.));
        }
    }

    #[test]
    fn residual_or_changed_control_must_not_release_early() {
        let mut drain = Drain {
            elapsed: FLUSH_FRAMES,
            quiet: QUIET_FRAMES,
            stable: 1024,
        };
        let mut lanes = [[0.; MAX]; 6];
        lanes[5][MAX - 1] = QUIET_LEVEL;
        assert!(drain.observe(&lanes.each_mut().map(|l| &mut l[..]), MAX));
        assert!(!drain.ready());
        drain.stable = 48_000 - MAX;
        assert!(!drain.observe(&lanes.each_mut().map(|l| &mut l[..]), MAX));
        let mut host = Host::new();
        host.render(512, false, None);
        host.volume = 0.;
        host.render(1, false, None);
        for i in 0..32 {
            host.volume = if i % 2 == 0 { 0.25 } else { 0.125 };
            host.render(512, false, None);
            assert_eq!(host.health, 0.);
            assert!(
                host.lanes
                    .iter()
                    .all(|row| row[..512].iter().all(|&x| x == 0.))
            );
        }
        host.stereo[1][511] = f32::NAN;
        host.render(512, false, None);
        assert_eq!(host.health, 1.);
    }

    #[test]
    fn program_headroom_and_device_topology_are_mandatory() {
        assert!(valid_program(&[0., 0.999, -0.999]));
        for bad in [-1., 1., -1.01, 1.01, f32::NAN, f32::INFINITY] {
            assert!(!valid_program(&[0., bad]));
        }
        // The general stereo fixture is not the selected device graph.
        assert!(SpeakerPipeline::j715_voicing(&fixture()).is_none());
    }

    #[test]
    fn fault_in_final_chunk_clears_earlier_audio_and_latches() {
        for fault in 0..9 {
            let mut host = Host::new();
            let mut missing = None;
            match fault {
                0 => host.stereo[1][1023] = f32::NAN,
                1 => host.volume = f32::INFINITY,
                2 => host.volume = 1.1,
                3 => host.db = -1.,
                4 => missing = Some(VOLUME),
                5 => missing = Some(0),
                6 => missing = Some(7),
                7 => host.stereo[1][1023] = 8., // finite, over full scale after taper
                _ => {
                    // SAFETY: No run is active, and the handle is still live.
                    unsafe {
                        (DESCRIPTOR.deactivate)(host.handle);
                        (DESCRIPTOR.activate)(host.handle);
                    }
                }
            }
            host.render(FRAMES, false, missing);
            assert_eq!(host.health, 1., "{fault}");
            for (i, lane) in host.lanes.iter().enumerate() {
                if missing == Some(i + 2) {
                    assert!(lane.iter().all(|x| *x == UNTOUCHED));
                } else {
                    assert!(lane.iter().all(|x| x.to_bits() == 0));
                }
            }
            host.volume = 0.5;
            host.db = 1.;
            host.stereo[1][1023] = 0.;
            host.render(FRAMES, false, None);
            assert_eq!(host.health, 1.);
            assert!(host.lanes.iter().flatten().all(|x| x.to_bits() == 0));
        }
    }
}
