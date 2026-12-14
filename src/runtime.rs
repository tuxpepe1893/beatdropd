// SPDX-License-Identifier: GPL-2.0-or-later
//! Live Omarchy J715 runtime for Gravity DSP on the Aurora protection lease.
//!
//! Only the dedicated AppleJ715 card is eligible. Bind the two endpoints, check
//! the routing, gain and calibration, then arm only for an active audio client.
//! The kernel owns amplifier gain. Never use Gravity's volume-unlock operation
//! or a best-effort PCM, and never substitute estimated power for lost capture.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::config::DeviceConfig;
use crate::dsp::SpeakerPipeline;
use crate::lease::{DriverGainTarget, LeaseError, LeaseParams, SpeakerLease};
use crate::thermal::DriverThermalState;

const WATCHDOG_MS: u32 = 30;
const RING_MS: u32 = 16;
const DRIVERS: usize = 6;
/// 256 frames at 48 kHz give a 5.33 ms period.
pub const DEFAULT_PERIOD_FRAMES: usize = 256;
/// Three periods make a 16 ms ring on both streams.
pub const DEFAULT_RING_PERIODS: usize = 3;
/// Default silence duration before auto-muting hardware amplifiers (ms).
/// Kept at 3 s so short pauses, video seeks, and track switches do not
/// power-cycle the speaker amplifiers.
pub const DEFAULT_IDLE_MUTE_MS: u64 = 3000;
/// Silent pre-roll periods written immediately after `output.prepare()` so the
/// ALSA ring reaches `start_threshold` and TDM clocks lock on pure zeros before
/// live audio starts.
pub const ARM_SETTLE_PERIODS: usize = DEFAULT_RING_PERIODS;
/// Duration of the raised-cosine fade-in ramp applied after arming amplifiers (ms).
const FADE_IN_MS: f64 = 10.0;
/// Minimum cooldown after hardware-mute before re-arming amplifiers (rate-limits mute/unmute spam).
const MUTE_REARM_COOLDOWN: Duration = Duration::from_millis(100);
/// Silence peak threshold (-100 dBFS) for idle auto-mute.
const IDLE_SILENCE_PEAK: f32 = 1e-5;
static SHUTDOWN_FLAG: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone)]
pub struct RuntimeOptions {
    pub state_path: PathBuf,
    pub audio_socket: PathBuf,
    pub control_socket: Option<PathBuf>,
    pub initial_mvsc: f64,
    pub period_frames: usize,
    pub periods: usize,
    pub idle_mute_ms: u64,
    pub wait_card_secs: u64,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            state_path: PathBuf::from(crate::j715::STATE),
            audio_socket: PathBuf::from(crate::j715::SOCKET),
            control_socket: None,
            initial_mvsc: 0.0,
            period_frames: DEFAULT_PERIOD_FRAMES,
            periods: DEFAULT_RING_PERIODS,
            idle_mute_ms: DEFAULT_IDLE_MUTE_MS,
            wait_card_secs: 30,
        }
    }
}

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("lease error: {0}")]
    Lease(#[from] LeaseError),
    #[error("fatal kernel speaker protection fault latched (mask=0x{0:02x}); failing closed")]
    FatalHardwareFault(u32),
    #[error("ALSA PCM error ({op}): {source}")]
    Pcm {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("required ALSA device not found: {0}")]
    DeviceNotFound(String),
    #[error("failed to persist thermal safety state at {path}: {source}")]
    ThermalPersist {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("J715 safety check failed: {0}")]
    Safety(&'static str),
    #[error("PCM stream xrun/underrun")]
    Xrun,
    #[error("PCM stream suspended")]
    Suspended,
}

/// Abstract stereo input stream feeding `beatdropd` (PipeWire bridge or test source).
pub trait AudioInputSource: Send {
    /// Fill `left` and `right` (`len == period_frames`). Return `Ok(false)` on clean EOF.
    fn read_stereo(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<bool, RuntimeError>;
    /// Check for queued controls or expiry during persistence, arming or DSP.
    fn period_current(&mut self) -> bool {
        true
    }
    /// Notify the input source when the hardware output PCM is actively armed/running.
    fn set_armed(&mut self, _armed: bool) {}
}

/// Abstract multi-channel protected speaker output sink (Linux ALSA PCM or test sink).
pub trait SpeakerOutputSink: Send {
    /// Called only after the background persistence worker has been started.
    fn setup_thread(&self) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn prepare(&mut self) -> Result<(), RuntimeError>;
    fn drop_stream(&mut self) -> Result<(), RuntimeError>;
    fn write_planar(&mut self, channels: &[&[f32]]) -> Result<(), RuntimeError>;
}

/// Mandatory J715 V/I sense capture source for closed-loop thermal tracking.
pub trait ViSenseSource: Send {
    /// Prepare & start capture before playback starts (no-op for mock sources).
    fn ensure_started(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
    /// Stop capture when playback drops so shared MCA clocks restart cleanly.
    fn drop_stream(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn ensure_current(&self) -> Result<(), RuntimeError> {
        Ok(())
    }
    /// Capture one period of per-driver `(V, I)` arrays (`v_bufs[ch]`, `i_bufs[ch]`).
    /// Only `Ok(true)` means one complete, fresh period. Anything else stops J715.
    fn read_vi(
        &mut self,
        v_bufs: &mut [Vec<f32>],
        i_bufs: &mut [Vec<f32>],
        frames: usize,
    ) -> Result<bool, RuntimeError>;
}

/// Convert planar `f32` `[-1.0, 1.0]` samples into interleaved `S32_LE` (Q1.31 full scale).
pub fn pack_planar_to_s32(channels: &[&[f32]], out: &mut [i32]) {
    let n_ch = channels.len();
    if n_ch == 0 {
        return;
    }
    let frames = channels[0].len();
    debug_assert_eq!(out.len(), frames * n_ch);
    const SCALE: f64 = 2_147_483_647.0;
    for (f, out_frame) in out.chunks_exact_mut(n_ch).enumerate().take(frames) {
        for (dst, ch) in out_frame.iter_mut().zip(channels.iter()) {
            let s = ch[f];
            let clamped = if s.is_finite() {
                (s as f64).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            *dst = (clamped * SCALE).round() as i32;
        }
    }
}

/// Convert planar `f32` `[-1.0, 1.0]` samples into interleaved `S24_LE` (signed 24-bit in low 3 bytes of i32).
pub fn pack_planar_to_s24_lsb32(channels: &[&[f32]], out: &mut [i32]) {
    let n_ch = channels.len();
    if n_ch == 0 {
        return;
    }
    let frames = channels[0].len();
    debug_assert_eq!(out.len(), frames * n_ch);
    const SCALE: f64 = 8_388_607.0;
    for (f, out_frame) in out.chunks_exact_mut(n_ch).enumerate().take(frames) {
        for (dst, ch) in out_frame.iter_mut().zip(channels.iter()) {
            let s = ch[f];
            let clamped = if s.is_finite() {
                (s as f64).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let v = (clamped * SCALE).round() as i32;
            *dst = v.clamp(-8_388_608, 8_388_607);
        }
    }
}

/// De-interleave stereo `f32` samples into planar `(left, right)`.
pub fn unpack_interleaved_f32_stereo(src: &[f32], left: &mut [f32], right: &mut [f32]) {
    let frames = left.len().min(right.len()).min(src.len() / 2);
    for f in 0..frames {
        let l = src[f * 2];
        let r = src[f * 2 + 1];
        left[f] = if l.is_finite() { l } else { 0.0 };
        right[f] = if r.is_finite() { r } else { 0.0 };
    }
}

/// De-interleave stereo `S32_LE` samples into normalized planar `f32` `[-1.0, 1.0]`.
pub fn unpack_interleaved_s32_stereo(src: &[i32], left: &mut [f32], right: &mut [f32]) {
    let frames = left.len().min(right.len()).min(src.len() / 2);
    const INV: f32 = 1.0 / 2_147_483_648.0;
    for f in 0..frames {
        left[f] = (src[f * 2] as f32) * INV;
        right[f] = (src[f * 2 + 1] as f32) * INV;
    }
}

/// De-interleave stereo `S16_LE` samples into normalized planar `f32` `[-1.0, 1.0]`.
pub fn unpack_interleaved_s16_stereo(src: &[i16], left: &mut [f32], right: &mut [f32]) {
    let frames = left.len().min(right.len()).min(src.len() / 2);
    const INV: f32 = 1.0 / 32_768.0;
    for f in 0..frames {
        left[f] = (src[f * 2] as f32) * INV;
        right[f] = (src[f * 2 + 1] as f32) * INV;
    }
}

/// Parse a live control command (`mvsc <0..1>` or `{"mvsc": 0.75}`).
pub fn parse_mvsc_command(line: &str) -> Option<f64> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("mvsc ") {
        let v: f64 = rest.trim().parse().ok()?;
        if v.is_finite() {
            return Some(v.clamp(0.0, 1.0));
        }
    }
    if trimmed.starts_with('{')
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(v) = val.get("mvsc").and_then(|x| x.as_f64())
        && v.is_finite()
    {
        return Some(v.clamp(0.0, 1.0));
    }
    None
}

fn validate_j715(cfg: &DeviceConfig, opts: &RuntimeOptions) -> Result<(), RuntimeError> {
    if cfg.acoustic_id != 38
        || cfg.speaker_id != Some(3)
        || (cfg.input_channels, cfg.output_channels, cfg.sample_rate_hz) != (2, DRIVERS, 48_000)
        || (opts.period_frames, opts.periods) != (DEFAULT_PERIOD_FRAMES, DEFAULT_RING_PERIODS)
        || opts.control_socket.is_some()
        || opts.initial_mvsc != 0.0
        || cfg.safety.drivers.len() != DRIVERS
        || cfg.safety.drivers.iter().enumerate().any(|(n, d)| {
            d.amp.sense_mode != crate::config::SenseMode::ClosedLoop
                || d.amp.sense_slots(n) != (2 * n, 2 * n + 1)
                || !d.effective_calibration().2
                || ![d.amp.vi_v_full_scale, d.amp.vi_i_full_scale]
                    .into_iter()
                    .all(|v| v.is_some_and(|s| s.is_finite() && s > 0.0))
        })
    {
        return Err(RuntimeError::Safety(
            "expected protected J715 geometry and calibration",
        ));
    }
    Ok(())
}

fn check_lease<L: SpeakerLease>(lease: &L, armed: bool) -> Result<(), RuntimeError> {
    let st = lease.status()?;
    if st.fault_flags != 0 {
        return Err(RuntimeError::FatalHardwareFault(st.fault_flags));
    }
    if st.armed != u32::from(armed)
        || st.muted != u32::from(!armed)
        || (armed && st.timeout_ms != WATCHDOG_MS)
    {
        return Err(RuntimeError::Safety("unexpected protection state"));
    }
    Ok(())
}

// One monitor per driver. A successful read alone cannot distinguish a live
// converter from a frozen DMA lane. Require independently changing samples on
// both lanes even during the silent pre-roll and reject a repeated period.
struct Feedback {
    v_last: [f32; DEFAULT_PERIOD_FRAMES],
    i_last: [f32; DEFAULT_PERIOD_FRAMES],
    drive: [f64; DEFAULT_RING_PERIODS],
    previous_drive: f64,
    previous_response: f64,
}

impl Feedback {
    const fn new() -> Self {
        Self {
            v_last: [0.; DEFAULT_PERIOD_FRAMES],
            i_last: [0.; DEFAULT_PERIOD_FRAMES],
            drive: [0.; DEFAULT_RING_PERIODS],
            previous_drive: 0.,
            previous_response: 0.,
        }
    }

    fn queued(&mut self, pcm: &[f32], vfs: f64) {
        self.drive.rotate_left(1);
        self.drive[DEFAULT_RING_PERIODS - 1] = vfs * rms(pcm);
    }

    fn check(
        &mut self,
        v: &[f32],
        i: &[f32],
        driver: &crate::config::DriverSafetySpec,
    ) -> Result<(), RuntimeError> {
        for (samples, last, scale) in [
            (v, &mut self.v_last, driver.amp.sense_v_scale()),
            (i, &mut self.i_last, driver.amp.sense_i_scale()),
        ] {
            if samples.len() != DEFAULT_PERIOD_FRAMES
                || samples
                    .iter()
                    .any(|s| !s.is_finite() || s.abs() >= 32767. * scale)
                || samples.iter().all(|&x| x == samples[0])
                || samples == last
            {
                return Err(RuntimeError::Safety(
                    "missing, clipped or stale feedback lane",
                ));
            }
            last.copy_from_slice(samples);
        }

        let vrms = rms(v);
        let irms = rms(i);
        let mean = |s: &[f32]| s.iter().map(|&x| f64::from(x)).sum::<f64>() / s.len() as f64;
        let vdc = mean(v);
        let idc = mean(i);
        let vac = (vrms * vrms - vdc * vdc).max(0.).sqrt();
        let iac = (irms * irms - idc * idc).max(0.).sqrt();
        let r_ref = driver.effective_calibration().0;
        let expected = self.drive[0];
        let max_expected = self.previous_drive.max(expected);
        // Conservative refusal thresholds for this experimental port. Noise
        // on quiet converters is not evidence of a response to program audio.
        // Above 64 ADC counts RMS require plausible impedance, positive real
        // power and a response to each driven period. Account for a period
        // straddling the playback/capture boundary without forgetting isolated
        // transients when the following command returns to silence.
        let noise_v = 32. * f64::from(driver.amp.sense_v_scale());
        let noise_i = 32. * f64::from(driver.amp.sense_i_scale());
        let power = v
            .iter()
            .zip(i)
            .map(|(&v, &i)| f64::from(v) * f64::from(i))
            .sum::<f64>()
            / v.len() as f64
            - vdc * idc;
        if vrms > max_expected * 1.5 + noise_v || irms > max_expected * 2. / r_ref + noise_i {
            return Err(RuntimeError::Safety("feedback exceeds delayed drive"));
        }
        let plausible = vac > noise_v
            && iac > 0.
            && vac >= 0.5 * r_ref * iac
            && vac <= 4. * r_ref * iac
            && power > 0.1 * vac * iac;
        if vrms > noise_v && !plausible {
            return Err(RuntimeError::Safety("unusable voltage/current pair"));
        }
        let response = if plausible { vac } else { 0. };
        if self.previous_drive >= 2. * noise_v
            && self.previous_response.max(response) < self.previous_drive * 0.5
        {
            return Err(RuntimeError::Safety(
                "missing measured response to driver output",
            ));
        }
        self.previous_response = response;
        self.previous_drive = expected;
        Ok(())
    }
}

fn rms(samples: &[f32]) -> f64 {
    (samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
}

fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn stop<L: SpeakerLease, O: SpeakerOutputSink, S: ViSenseSource>(
    lease: &mut L,
    output: &mut O,
    sense: &mut S,
) -> Result<(), RuntimeError> {
    // Attempt every operation even if the lease write or a DROP fails.
    let muted = lease.mute();
    let playback = output.drop_stream();
    let capture = sense.drop_stream();
    muted?;
    playback?;
    capture?;
    check_lease(lease, false)
}

// Gravity gain step 8 vs Aurora step 15 at 0.5 dB per step. Round down
// floor(8388607 * 10^(-3.5/20)) so S24 packing cannot round above the cap.
// No client option changes this final attenuation or the pre-attenuation model.
const MAX_S24: i32 = 5_606_474;
const OUTPUT_GAIN: f32 = MAX_S24 as f32 / 8_388_607.0;
const SILENT_PERIODS: usize = 32;
const ZERO_PERIOD: [f32; DEFAULT_PERIOD_FRAMES] = [0.; DEFAULT_PERIOD_FRAMES];
const SILENCE: [&[f32]; DRIVERS] = [&ZERO_PERIOD; DRIVERS];

fn protected_sample(value: f32) -> Result<f32, RuntimeError> {
    if !value.is_finite() {
        return Err(RuntimeError::Safety("invalid protected output"));
    }
    Ok(value.clamp(-1., 1.) * OUTPUT_GAIN)
}

fn arm<L: SpeakerLease, O: SpeakerOutputSink, S: ViSenseSource>(
    lease: &mut L,
    output: &mut O,
    sense: &mut S,
    pipeline: &mut SpeakerPipeline,
    gain_targets: &[DriverGainTarget],
    deadline: Option<Instant>,
) -> Result<(), RuntimeError> {
    let timely = || {
        if SHUTDOWN_FLAG.load(Ordering::Acquire)
            || deadline.is_some_and(|end| Instant::now() >= end)
        {
            return Err(RuntimeError::Safety("arming interrupted or overdue"));
        }
        Ok(())
    };
    check_lease(lease, false)?;
    if !pipeline.safety().temperatures_valid() {
        return Err(RuntimeError::Safety("invalid or hot initial thermal state"));
    }
    let values = lease
        .verify_amp_gain(gain_targets)?
        .ok_or(RuntimeError::Safety("missing amplifier gain readback"))?;
    if values.len() != DRIVERS
        || values
            .iter()
            .zip(gain_targets)
            .any(|(&v, target)| !v.is_finite() || v < 11.899 || v != target.volts_full_scale)
    {
        return Err(RuntimeError::Safety(
            "invalid or reduced amplifier reference",
        ));
    }
    pipeline
        .safety_mut()
        .set_per_driver_hw_volts_full_scale(&values);
    output.prepare()?;
    timely()?;
    lease.unmute(LeaseParams {
        timeout_ms: WATCHDOG_MS,
        max_ring_ms: RING_MS,
    })?;
    check_lease(lease, true)?;
    timely()?;
    sense.ensure_started()?;
    for _ in 0..ARM_SETTLE_PERIODS {
        timely()?;
        output.write_planar(&SILENCE)?;
    }
    Ok(())
}

// A second guard at the sink boundary covers every write, including prefill.
// The check never creates an input source, a control socket or program buffers.
struct ZeroOnly<'a, O>(&'a mut O);

impl<O: SpeakerOutputSink> SpeakerOutputSink for ZeroOnly<'_, O> {
    fn prepare(&mut self) -> Result<(), RuntimeError> {
        self.0.prepare()
    }
    fn drop_stream(&mut self) -> Result<(), RuntimeError> {
        self.0.drop_stream()
    }
    fn write_planar(&mut self, channels: &[&[f32]]) -> Result<(), RuntimeError> {
        if channels.len() != DRIVERS
            || channels
                .iter()
                .any(|ch| ch.len() != DEFAULT_PERIOD_FRAMES || ch.iter().any(|&s| s != 0.))
        {
            return Err(RuntimeError::Safety("silent check requires exact zeros"));
        }
        self.0.write_planar(&SILENCE)
    }
}

fn silent_check<L: SpeakerLease, O: SpeakerOutputSink, S: ViSenseSource>(
    cfg: &DeviceConfig,
    pipeline: &mut SpeakerPipeline,
    lease: &mut L,
    output: &mut O,
    sense: &mut S,
    opts: &RuntimeOptions,
) -> Result<(), RuntimeError> {
    validate_j715(cfg, opts)?;
    let mut feedback = [const { Feedback::new() }; DRIVERS];
    let mut v = vec![vec![0.; DEFAULT_PERIOD_FRAMES]; DRIVERS];
    let mut i = v.clone();
    let targets = DriverGainTarget::from_config(cfg);
    let state_err = |source| RuntimeError::ThermalPersist {
        path: opts.state_path.clone(),
        source,
    };
    lease.mute()?;
    check_lease(lease, false)?;
    pipeline
        .safety()
        .snapshot_with_clean(unix_seconds(), false)
        .save_atomic(&opts.state_path)
        .map_err(state_err)?;
    output.setup_thread()?;
    let mut zero = ZeroOnly(output);
    let result = (|| {
        let deadline = Instant::now() + Duration::from_secs(1);
        arm(lease, &mut zero, sense, pipeline, &targets, Some(deadline))?;
        for _ in 0..SILENT_PERIODS {
            read_feedback(sense, &mut v, &mut i, &mut feedback, cfg)?;
            if SHUTDOWN_FLAG.load(Ordering::Acquire) || Instant::now() >= deadline {
                return Err(RuntimeError::Safety("silent check interrupted or overdue"));
            }
            lease.renew()?;
            sense.ensure_current()?;
            zero.write_planar(&SILENCE)?;
        }
        check_lease(lease, true)?;
        if SHUTDOWN_FLAG.load(Ordering::Acquire) || Instant::now() >= deadline {
            return Err(RuntimeError::Safety("silent check interrupted or overdue"));
        }
        Ok(())
    })();
    let stopped = stop(lease, &mut zero, sense);
    result.and(stopped)?;
    // Only a verified withdrawal, both stream DROPs and a clean status
    // permit recording clean shutdown. Any earlier error leaves it dirty.
    pipeline
        .safety()
        .save_state_file(&opts.state_path)
        .map_err(state_err)
}

/// Generic loop shared by the Aurora adapter and deterministic in-memory tests.
#[allow(clippy::too_many_arguments)]
pub fn run_rt_loop<L, I, O, S>(
    cfg: &DeviceConfig,
    pipeline: &mut SpeakerPipeline,
    lease: &mut L,
    input: &mut I,
    output: &mut O,
    sense: &mut S,
    opts: &RuntimeOptions,
    shutdown: Arc<AtomicBool>,
    mvsc_bits: Arc<AtomicU64>,
    client_muted: Arc<AtomicBool>,
) -> Result<(), RuntimeError>
where
    L: SpeakerLease,
    I: AudioInputSource,
    O: SpeakerOutputSink,
    S: ViSenseSource,
{
    let n_out = cfg.output_channels;
    validate_j715(cfg, opts)?;
    pipeline.set_protection_enabled(true);
    pipeline
        .safety_mut()
        .set_output_attenuation(f64::from(OUTPUT_GAIN));
    const PERIOD: usize = DEFAULT_PERIOD_FRAMES;
    let period_dur = Duration::from_secs_f64(PERIOD as f64 / 48_000.);
    let idle_periods = (opts.idle_mute_ms as f64 * 48. / PERIOD as f64)
        .ceil()
        .max(1.) as u64;
    let fade_len = (48. * FADE_IN_MS) as usize;
    let gain_targets = DriverGainTarget::from_config(cfg);
    let state_err = |source| RuntimeError::ThermalPersist {
        path: opts.state_path.clone(),
        source,
    };

    // The single background writer receives numbers only. No procfs, JSON,
    // fsync, or competing temp-file writes while audio is armed.
    let state_path = opts.state_path.clone();
    let mut snapshot = pipeline.safety().snapshot_with_clean(unix_seconds(), false);
    type States = [DriverThermalState; DRIVERS];
    let states = |pipeline: &SpeakerPipeline| {
        let mut states = [DriverThermalState::default(); DRIVERS];
        for (dst, state) in states.iter_mut().zip(pipeline.safety().thermal_states()) {
            *dst = state;
        }
        states
    };
    let (tx, rx) = mpsc::sync_channel::<(States, Option<mpsc::Sender<()>>)>(1);
    let writer = thread::Builder::new()
        .name("thermal".into())
        .spawn(move || -> std::io::Result<()> {
            while let Ok((states, receipt)) = rx.recv() {
                for ((_, state), value) in snapshot.drivers.iter_mut().zip(states) {
                    *state = value;
                }
                snapshot.saved_unix_s = unix_seconds();
                (snapshot.boot_id, snapshot.saved_boottime_s) =
                    crate::safety::current_boot_id_and_boottime();
                snapshot.save_atomic(&state_path)?;
                if let Some(ack) = receipt {
                    let _ = ack.send(());
                }
            }
            Ok(())
        })
        .map_err(state_err)?;

    let mut left = [0.0; PERIOD];
    let mut right = [0.0; PERIOD];
    let mut out = [[0.0_f32; PERIOD]; DRIVERS];
    let mut vi_v = vec![vec![0.0_f32; PERIOD]; n_out];
    let mut vi_i = vec![vec![0.0_f32; PERIOD]; n_out];
    let mut feedback = [const { Feedback::new() }; DRIVERS];
    let mut active = false;
    let mut last_save = Instant::now();
    let mut last_muted_tick = Instant::now();
    let mut next_idle_tick = last_muted_tick;
    let mut last_mute_at: Option<Instant> = None;
    let mut fade_pos = 0;
    // Three 256-frame periods cover the volume ramp and 352-sample
    // lookahead. Retain thermal/protection history throughout. IIR tails
    // and hardware periods already handed to the DMA cannot be recalled.
    let mut drain_periods = 0usize;
    let mut previous_mvsc = None;
    let mut silent_periods: u64 = 0;
    let stopping = || shutdown.load(Ordering::Acquire) || SHUTDOWN_FLAG.load(Ordering::Acquire);
    let check_writer = || {
        if writer.is_finished() {
            Err(state_err(std::io::Error::other("thermal writer stopped")))
        } else {
            Ok(())
        }
    };
    output.setup_thread()?;
    let result = (|| -> Result<(), RuntimeError> {
        lease.mute()?;
        check_lease(lease, false)?;
        while !stopping() {
            check_writer()?;
            if !input.read_stereo(&mut left, &mut right)? || stopping() {
                break;
            }
            let mut peak = 0.0_f32;
            for &s in left.iter().chain(&right) {
                if !s.is_finite() {
                    return Err(RuntimeError::Safety("non-finite input"));
                }
                peak = peak.max(s.abs());
            }
            let mvsc = f64::from_bits(mvsc_bits.load(Ordering::Acquire));
            if !(0.0..=1.0).contains(&mvsc) {
                return Err(RuntimeError::Safety("invalid volume"));
            }
            if peak < IDLE_SILENCE_PEAK {
                silent_periods = silent_periods.saturating_add(1);
            } else {
                silent_periods = 0;
            }
            let muted = client_muted.load(Ordering::Acquire) || mvsc == 0.;
            if muted
                || silent_periods >= idle_periods
                || (!active
                    && (silent_periods != 0
                        || last_mute_at.is_some_and(|t| t.elapsed() < MUTE_REARM_COOLDOWN)))
            {
                if active {
                    active = false;
                    input.set_armed(false);
                    stop(lease, output, sense)?;
                    last_muted_tick = Instant::now();
                    last_mute_at = Some(last_muted_tick);
                    next_idle_tick = last_muted_tick + period_dur;
                }
                let now = Instant::now();
                if now < next_idle_tick {
                    thread::sleep(next_idle_tick - now);
                }
                let after = Instant::now();
                pipeline
                    .safety_mut()
                    .cooldown_idle(after.duration_since(last_muted_tick).as_secs_f64());
                last_muted_tick = after;
                next_idle_tick = if after > next_idle_tick + period_dur * 2 {
                    after + period_dur
                } else {
                    next_idle_tick + period_dur
                };
                continue;
            }

            if !active {
                // Every grant, including wake, waits for a committed dirty
                // snapshot. Serialize it after any pending periodic record.
                let (ack, committed) = mpsc::channel();
                tx.send((states(pipeline), Some(ack)))
                    .map_err(|_| state_err(std::io::Error::other("thermal writer unavailable")))?;
                committed.recv().map_err(|_| {
                    state_err(std::io::Error::other("dirty snapshot not committed"))
                })?;
                check_writer()?;
                if stopping() {
                    break;
                }
                // No old wake packet may trigger a grant after a delayed
                // commit, IPC disconnect or intervening desktop mute.
                if !input.period_current() {
                    continue;
                }
                active = true; // include partial startup in the common teardown
                arm(lease, output, sense, pipeline, &gain_targets, None)?;
                feedback.fill_with(Feedback::new);
                // Two successive captures must pass before the first
                // program write. Keep the ring full of zeros between them.
                read_feedback(sense, &mut vi_v, &mut vi_i, &mut feedback, cfg)?;
                if stopping() {
                    break;
                }
                lease.renew()?;
                sense.ensure_current()?;
                output.write_planar(&SILENCE)?;
                input.set_armed(true);
                if previous_mvsc.is_some() {
                    drain_periods = 3;
                }
                fade_pos = 0;
                last_save = Instant::now();
            }

            read_feedback(sense, &mut vi_v, &mut vi_i, &mut feedback, cfg)?;
            // Do not feed an input invalidated during a blocking capture
            // into DSP delay lines, even when its output would be discarded.
            let usable_input = input.period_current();
            if previous_mvsc.is_some_and(|v| v > mvsc) {
                drain_periods = 3;
            }
            previous_mvsc = Some(mvsc);
            if !usable_input || drain_periods > 0 {
                left.fill(0.);
                right.fill(0.);
            }
            let vi_refs: [_; DRIVERS] =
                std::array::from_fn(|c| Some((vi_v[c].as_slice(), vi_i[c].as_slice())));
            let mut output_refs = out.each_mut().map(|c| c.as_mut_slice());
            pipeline.process_block(
                &left,
                &right,
                &mut output_refs[..n_out],
                mvsc,
                Some(&vi_refs[..n_out]),
            );
            if !pipeline.safety().temperatures_valid() {
                return Err(RuntimeError::Safety(
                    "overtemperature or invalid thermal estimate",
                ));
            }
            for channel in &mut out[..n_out] {
                for (f, value) in channel.iter_mut().enumerate() {
                    *value = protected_sample(*value)?;
                    let k = fade_pos + f;
                    if k < fade_len {
                        *value *= (0.5
                            * (1. - (std::f64::consts::PI * k as f64 / fade_len as f64).cos()))
                            as f32;
                    }
                }
            }
            fade_pos = (fade_pos + PERIOD).min(fade_len);

            if last_save.elapsed() >= Duration::from_millis(500) {
                last_save = Instant::now();
                tx.try_send((states(pipeline), None))
                    .map_err(|_| state_err(std::io::Error::other("thermal writer unavailable")))?;
            }
            check_writer()?;
            if stopping() {
                break;
            }
            // Aurora checks owner, levels, route, sleeps and grant on every
            // renewal. A lapse or PCM failure ends this session permanently.
            lease.renew()?;
            sense.ensure_current()?;
            // A control may have changed while obtaining the second startup
            // capture or doing DSP. Preserve feedback for actual output only.
            if !input.period_current() || !usable_input {
                if client_muted.load(Ordering::Acquire) {
                    active = false;
                    input.set_armed(false);
                    stop(lease, output, sense)?;
                    last_muted_tick = Instant::now();
                    last_mute_at = Some(last_muted_tick);
                    next_idle_tick = last_muted_tick + period_dur;
                    continue;
                }
                out.fill([0.; PERIOD]);
            } else if drain_periods > 0 {
                // Send exactly zero, even if filters retained input from the
                // preceding level or a paused section skipped the DSP.
                drain_periods -= 1;
                out.fill([0.; PERIOD]);
                fade_pos = 0;
            }
            for c in 0..n_out {
                feedback[c].queued(&out[c], gain_targets[c].volts_full_scale);
            }
            output.write_planar(&out.each_ref().map(|c| c.as_slice())[..n_out])?;
        }
        Ok(())
    })();

    input.set_armed(false);
    let stopped = if active {
        stop(lease, output, sense)
    } else {
        Ok(())
    };
    drop(tx);
    let persisted = writer
        .join()
        .unwrap_or_else(|_| Err(std::io::Error::other("thermal writer panicked")))
        .map_err(state_err);
    let clean = result.is_ok() && stopped.is_ok() && persisted.is_ok();
    let final_save = if clean {
        pipeline.safety().save_state_file(&opts.state_path)
    } else {
        pipeline
            .safety()
            .snapshot_with_clean(unix_seconds(), false)
            .save_atomic(&opts.state_path)
    }
    .map_err(state_err);
    result.and(stopped).and(persisted).and(final_save)
}

fn read_feedback<S: ViSenseSource>(
    source: &mut S,
    vs: &mut [Vec<f32>],
    is: &mut [Vec<f32>],
    feedback: &mut [Feedback; DRIVERS],
    cfg: &DeviceConfig,
) -> Result<(), RuntimeError> {
    if !source.read_vi(vs, is, DEFAULT_PERIOD_FRAMES)? {
        return Err(RuntimeError::Safety("missing current sense period"));
    }
    for (c, driver) in cfg.safety.drivers.iter().enumerate() {
        feedback[c].check(&vs[c], &is[c], driver)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-dependency Linux `<uapi/sound/asound.h>` ALSA PCM & Control Runtime
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
pub mod linux_rt {
    use std::fs::{File, OpenOptions};
    use std::mem::size_of;
    use std::os::fd::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    use tracing::{info, warn};

    use super::{
        RuntimeError, RuntimeOptions, SHUTDOWN_FLAG, SpeakerOutputSink, ViSenseSource,
        pack_planar_to_s24_lsb32, run_rt_loop,
    };
    use crate::aurora::AuroraLease;
    use crate::config::DeviceConfig;
    use crate::dsp::SpeakerPipeline;
    use crate::lease::{LeaseError, SpeakerLease};

    // Standard Linux ioctl encoding (`include/uapi/asm-generic/ioctl.h`).
    const IOC_NONE: libc::c_ulong = 0;
    const IOC_WRITE: libc::c_ulong = 1;
    const IOC_READ: libc::c_ulong = 2;
    const IOC_READWRITE: libc::c_ulong = IOC_READ | IOC_WRITE;

    const fn ioc(dir: libc::c_ulong, ty: u8, nr: libc::c_ulong, size: usize) -> libc::c_ulong {
        (dir << 30) | ((size as libc::c_ulong) << 16) | ((ty as libc::c_ulong) << 8) | nr
    }

    // ALSA control discovery ioctls ('U')
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndCtlCardInfo {
        card: libc::c_int,
        pad: libc::c_int,
        id: [u8; 16],
        driver: [u8; 16],
        name: [u8; 32],
        longname: [u8; 80],
        reserved_: [u8; 16],
        mixername: [u8; 80],
        components: [u8; 128],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmInfoUapi {
        device: u32,
        subdevice: u32,
        stream: libc::c_int,
        card: libc::c_int,
        id: [u8; 64],
        name: [u8; 80],
        subname: [u8; 32],
        dev_class: libc::c_int,
        dev_subclass: libc::c_int,
        subdevices_count: u32,
        subdevices_avail: u32,
        pad1: [u8; 16],
        reserved: [u8; 64],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndMask {
        bits: [u32; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndInterval {
        min: u32,
        max: u32,
        flags: u32, // openmin:1, openmax:1, integer:1, empty:1
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmHwParams {
        flags: u32,
        masks: [SndMask; 3],
        mres: [SndMask; 5],
        intervals: [SndInterval; 12],
        ires: [SndInterval; 9],
        rmask: u32,
        cmask: u32,
        info: u32,
        msbits: u32,
        rate_num: u32,
        rate_den: u32,
        fifo_size: libc::c_ulong,
        sync: [u8; 16],
        reserved: [u8; 48],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmSwParams {
        tstamp_mode: libc::c_int,
        period_step: u32,
        sleep_min: u32,
        avail_min: libc::c_ulong,
        xfer_align: libc::c_ulong,
        start_threshold: libc::c_ulong,
        stop_threshold: libc::c_ulong,
        silence_threshold: libc::c_ulong,
        silence_size: libc::c_ulong,
        boundary: libc::c_ulong,
        proto: u32,
        tstamp_type: u32,
        reserved: [u8; 56],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndXferi {
        result: libc::c_long,
        buf: *mut libc::c_void,
        frames: libc::c_ulong,
    }

    // Compile-time verification against Linux LP64 `<uapi/sound/asound.h>` sizes.
    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(size_of::<SndCtlCardInfo>() == 376);
        assert!(size_of::<SndPcmInfoUapi>() == 288);
        assert!(size_of::<SndPcmHwParams>() == 608);
        assert!(size_of::<SndPcmSwParams>() == 136);
        assert!(size_of::<SndXferi>() == 24);
    };

    const SNDRV_CTL_IOCTL_CARD_INFO: libc::c_ulong =
        ioc(IOC_READ, b'U', 0x01, size_of::<SndCtlCardInfo>());
    const SNDRV_CTL_IOCTL_PCM_NEXT_DEVICE: libc::c_ulong =
        ioc(IOC_READ, b'U', 0x30, size_of::<libc::c_int>());
    const SNDRV_CTL_IOCTL_PCM_INFO: libc::c_ulong =
        ioc(IOC_READWRITE, b'U', 0x31, size_of::<SndPcmInfoUapi>());

    const SNDRV_PCM_IOCTL_INFO: libc::c_ulong =
        ioc(IOC_READ, b'A', 0x01, size_of::<SndPcmInfoUapi>());
    const SNDRV_PCM_IOCTL_DELAY: libc::c_ulong =
        ioc(IOC_READ, b'A', 0x21, size_of::<libc::c_long>());
    const SNDRV_PCM_IOCTL_HW_REFINE: libc::c_ulong =
        ioc(IOC_READWRITE, b'A', 0x10, size_of::<SndPcmHwParams>());
    const SNDRV_PCM_IOCTL_HW_PARAMS: libc::c_ulong =
        ioc(IOC_READWRITE, b'A', 0x11, size_of::<SndPcmHwParams>());
    const SNDRV_PCM_IOCTL_SW_PARAMS: libc::c_ulong =
        ioc(IOC_READWRITE, b'A', 0x13, size_of::<SndPcmSwParams>());
    const SNDRV_PCM_IOCTL_PREPARE: libc::c_ulong = ioc(IOC_NONE, b'A', 0x40, 0);
    const SNDRV_PCM_IOCTL_START: libc::c_ulong = ioc(IOC_NONE, b'A', 0x42, 0);
    const SNDRV_PCM_IOCTL_DROP: libc::c_ulong = ioc(IOC_NONE, b'A', 0x43, 0);
    const SNDRV_PCM_IOCTL_WRITEI_FRAMES: libc::c_ulong =
        ioc(IOC_WRITE, b'A', 0x50, size_of::<SndXferi>());
    const SNDRV_PCM_IOCTL_READI_FRAMES: libc::c_ulong =
        ioc(IOC_READ, b'A', 0x51, size_of::<SndXferi>());

    const SNDRV_PCM_STREAM_PLAYBACK: libc::c_int = 0;
    const SNDRV_PCM_STREAM_CAPTURE: libc::c_int = 1;

    const SNDRV_PCM_ACCESS_RW_INTERLEAVED: u32 = 3;
    const SNDRV_PCM_FORMAT_S16_LE: u32 = 2;
    const SNDRV_PCM_FORMAT_S24_LE: u32 = 6;
    const SNDRV_PCM_SUBFORMAT_STD: u32 = 0;

    // Interval indices relative to SNDRV_PCM_HW_PARAM_FIRST_INTERVAL (8)
    const INT_CHANNELS: usize = 10 - 8;
    const INT_RATE: usize = 11 - 8;
    const INT_PERIOD_SIZE: usize = 13 - 8;
    const INT_PERIODS: usize = 15 - 8;
    const INT_BUFFER_SIZE: usize = 17 - 8;

    fn cstr_bytes(buf: &[u8]) -> String {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).to_string()
    }

    fn hw_params_any() -> SndPcmHwParams {
        let mut p: SndPcmHwParams = unsafe { std::mem::zeroed() };
        for m in &mut p.masks {
            m.bits = [!0u32; 8];
        }
        for iv in &mut p.intervals {
            iv.min = 0;
            iv.max = u32::MAX;
            iv.flags = 0;
        }
        p.rmask = !0u32;
        p
    }

    fn mask_set_single(m: &mut SndMask, val: u32) {
        m.bits = [0; 8];
        let idx = (val / 32) as usize;
        if idx < 8 {
            m.bits[idx] = 1u32 << (val % 32);
        }
    }

    fn interval_set_single(iv: &mut SndInterval, val: u32) {
        iv.min = val;
        iv.max = val;
        iv.flags = 1 << 2; // integer = 1
    }

    fn pcm_request(capture: bool) -> SndPcmHwParams {
        let period = super::DEFAULT_PERIOD_FRAMES as u32;
        let periods = super::DEFAULT_RING_PERIODS as u32;
        let (channels, format) = if capture {
            (12, SNDRV_PCM_FORMAT_S16_LE)
        } else {
            (6, SNDRV_PCM_FORMAT_S24_LE)
        };
        let mut hw = hw_params_any();
        mask_set_single(&mut hw.masks[0], SNDRV_PCM_ACCESS_RW_INTERLEAVED);
        mask_set_single(&mut hw.masks[1], format);
        mask_set_single(&mut hw.masks[2], SNDRV_PCM_SUBFORMAT_STD);
        for (k, val) in [
            (INT_CHANNELS, channels),
            (INT_RATE, 48_000),
            (INT_PERIOD_SIZE, period),
            (INT_PERIODS, periods),
            (INT_BUFFER_SIZE, period * periods),
        ] {
            interval_set_single(&mut hw.intervals[k], val);
        }
        hw
    }

    // Check the interval again after the driver callback. A rational rate
    // and a live backend clock cannot make a zero capture interval safe:
    // linux-aurora pcm_native.c:snd_pcm_post_start divides by runtime->rate.
    // Never allow NO_PERIOD_WAKEUP on the feedback path.
    fn check_geometry(hw: &SndPcmHwParams, capture: bool) -> Result<(), RuntimeError> {
        let requested = pcm_request(capture);
        if hw.flags & (1 << 2) != 0
            || (hw.rate_num, hw.rate_den) != (48_000, 1)
            || hw
                .masks
                .iter()
                .zip(requested.masks)
                .any(|(a, b)| a.bits != b.bits)
        {
            return Err(RuntimeError::Safety("unverified PCM format or exact rate"));
        }
        for k in [
            INT_CHANNELS,
            INT_RATE,
            INT_PERIOD_SIZE,
            INT_PERIODS,
            INT_BUFFER_SIZE,
        ] {
            let actual = hw.intervals[k];
            if actual.min != actual.max
                || actual.flags & 0b1011 != 0
                || actual.min != requested.intervals[k].min
            {
                return Err(RuntimeError::Safety("PCM geometry changed during setup"));
            }
        }
        Ok(())
    }

    struct RawAlsaPcm {
        file: File,
        channels: usize,
    }

    impl RawAlsaPcm {
        /// The ioctl on the open descriptor must agree with the enumeration.
        /// The frame size, cycle time and watchdog budget form a single contract.
        fn open(endpoint: &Endpoint, lease: &AuroraLease) -> Result<Self, RuntimeError> {
            use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
            let capture = endpoint.stream == SNDRV_PCM_STREAM_CAPTURE;
            let channels = if capture { 12 } else { 6 };
            let period = super::DEFAULT_PERIOD_FRAMES as u32;
            let periods = super::DEFAULT_RING_PERIODS as u32;
            let buffer = period * periods;

            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(endpoint.path())
                .map_err(|source| RuntimeError::Pcm { op: "open", source })?;
            if !file
                .metadata()
                .map_err(|source| RuntimeError::Pcm {
                    op: "PCM metadata",
                    source,
                })?
                .file_type()
                .is_char_device()
            {
                return Err(RuntimeError::Safety("expected an ALSA character device"));
            }
            let mut info: SndPcmInfoUapi = unsafe { std::mem::zeroed() };
            if unsafe { libc::ioctl(file.as_raw_fd(), SNDRV_PCM_IOCTL_INFO, &mut info) } < 0 {
                return Err(pcm_error("PCM_INFO"));
            }
            if Endpoint::checked(&info)? != *endpoint {
                return Err(RuntimeError::Safety("PCM changed during open"));
            }

            let mut refined = pcm_request(capture);
            if unsafe { libc::ioctl(file.as_raw_fd(), SNDRV_PCM_IOCTL_HW_REFINE, &mut refined) } < 0
            {
                return Err(pcm_error("HW_REFINE"));
            }
            check_geometry(&refined, capture)?;
            if capture {
                lease.check_backend_rate()?;
            }
            // Start again with zero numerator and denominator. The kernel
            // must supply the exact rational on this second ioctl as well.
            let mut hw = pcm_request(capture);
            if unsafe { libc::ioctl(file.as_raw_fd(), SNDRV_PCM_IOCTL_HW_PARAMS, &mut hw) } < 0 {
                return Err(pcm_error("HW_PARAMS"));
            }
            lease.check_backend_rate()?;
            check_geometry(&hw, capture)?;
            let mut sw: SndPcmSwParams = unsafe { std::mem::zeroed() };
            sw.tstamp_mode = 0;
            sw.period_step = 1;
            sw.avail_min = period.into();
            sw.start_threshold = if capture { 1 } else { buffer.into() };
            sw.stop_threshold = buffer.into();
            sw.boundary = (buffer as libc::c_ulong) << 16;
            if unsafe { libc::ioctl(file.as_raw_fd(), SNDRV_PCM_IOCTL_SW_PARAMS, &mut sw) } < 0 {
                return Err(pcm_error("SW_PARAMS"));
            }
            if sw.tstamp_mode != 0
                || sw.avail_min != u64::from(period)
                || sw.start_threshold != if capture { 1 } else { u64::from(buffer) }
                || sw.stop_threshold != u64::from(buffer)
            {
                return Err(RuntimeError::Safety(
                    "unexpected PCM start or stop thresholds",
                ));
            }
            Ok(Self { file, channels })
        }

        // Nonblocking reads may run ahead of capture, especially at wake. Wait
        // for one fresh period with a deadline shorter than the 16 ms ring,
        // then reject backlog, short transfers, poll failures and xruns.
        fn ready(&self, events: libc::c_short) -> Result<(), RuntimeError> {
            let mut pfd = libc::pollfd {
                fd: self.file.as_raw_fd(),
                events,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, 11) };
            if rc < 0 {
                return Err(pcm_error("poll"));
            }
            if rc != 1 || pfd.revents != events {
                return Err(RuntimeError::Safety(
                    "PCM deadline missed or stream interrupted",
                ));
            }
            Ok(())
        }

        fn ensure_current(&self) -> Result<(), RuntimeError> {
            let mut lag: libc::c_long = 0;
            if unsafe { libc::ioctl(self.file.as_raw_fd(), SNDRV_PCM_IOCTL_DELAY, &mut lag) } < 0 {
                return Err(pcm_error("DELAY"));
            }
            if !(0..super::DEFAULT_PERIOD_FRAMES as libc::c_long).contains(&lag) {
                return Err(RuntimeError::Safety("stale or invalid capture backlog"));
            }
            Ok(())
        }

        fn prepare(&self) -> Result<(), RuntimeError> {
            let ret = unsafe { libc::ioctl(self.file.as_raw_fd(), SNDRV_PCM_IOCTL_PREPARE as _) };
            if ret < 0 {
                return Err(RuntimeError::Pcm {
                    op: "PREPARE",
                    source: std::io::Error::last_os_error(),
                });
            }
            Ok(())
        }

        fn start(&self) -> Result<(), RuntimeError> {
            let ret = unsafe { libc::ioctl(self.file.as_raw_fd(), SNDRV_PCM_IOCTL_START as _) };
            if ret < 0 {
                return Err(pcm_error("START"));
            }
            Ok(())
        }

        fn drop_stream(&self) -> Result<(), RuntimeError> {
            let ret = unsafe { libc::ioctl(self.file.as_raw_fd(), SNDRV_PCM_IOCTL_DROP as _) };
            if ret < 0 {
                return Err(RuntimeError::Pcm {
                    op: "DROP",
                    source: std::io::Error::last_os_error(),
                });
            }
            Ok(())
        }

        fn writei(&self, ptr: *const u8, frames: usize) -> Result<usize, RuntimeError> {
            let mut xfer = SndXferi {
                result: 0,
                buf: ptr as *mut libc::c_void,
                frames: frames as libc::c_ulong,
            };
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_PCM_IOCTL_WRITEI_FRAMES as _,
                    &mut xfer as *mut _,
                )
            };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                return match err.raw_os_error() {
                    Some(libc::EPIPE) => Err(RuntimeError::Xrun),
                    Some(libc::ESTRPIPE) => Err(RuntimeError::Suspended),
                    _ => Err(RuntimeError::Pcm {
                        op: "WRITEI",
                        source: err,
                    }),
                };
            }
            Ok(xfer.result.max(0) as usize)
        }

        fn readi(&self, ptr: *mut u8, frames: usize) -> Result<usize, RuntimeError> {
            let mut xfer = SndXferi {
                result: 0,
                buf: ptr as *mut libc::c_void,
                frames: frames as libc::c_ulong,
            };
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_PCM_IOCTL_READI_FRAMES as _,
                    &mut xfer as *mut _,
                )
            };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                return match err.raw_os_error() {
                    Some(libc::EPIPE) => Err(RuntimeError::Xrun),
                    Some(libc::ESTRPIPE) => Err(RuntimeError::Suspended),
                    _ => Err(RuntimeError::Pcm {
                        op: "READI",
                        source: err,
                    }),
                };
            }
            Ok(xfer.result.max(0) as usize)
        }
    }

    struct AlsaSpeakerOutput {
        pcm: RawAlsaPcm,
        i32_buf: Vec<i32>,
    }

    impl SpeakerOutputSink for AlsaSpeakerOutput {
        fn setup_thread(&self) -> Result<(), RuntimeError> {
            // Only the I/O thread requests FIFO. The writer stays non-RT.
            unsafe {
                if libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) != 0 {
                    return Err(RuntimeError::Safety("required memory locking failed"));
                }
                let param = libc::sched_param { sched_priority: 70 };
                if libc::sched_setscheduler(0, libc::SCHED_FIFO, &param) != 0 {
                    return Err(RuntimeError::Safety("required FIFO scheduling unavailable"));
                }
            }
            set_rt_uclamp_min(0);
            Ok(())
        }

        fn prepare(&mut self) -> Result<(), RuntimeError> {
            self.pcm.prepare()
        }

        fn drop_stream(&mut self) -> Result<(), RuntimeError> {
            self.pcm.drop_stream()
        }

        fn write_planar(&mut self, channels: &[&[f32]]) -> Result<(), RuntimeError> {
            let frames = channels.first().map(|c| c.len()).unwrap_or(0);
            if frames != super::DEFAULT_PERIOD_FRAMES
                || channels.len() != self.pcm.channels
                || channels.iter().any(|c| c.len() != frames)
            {
                return Err(RuntimeError::Safety("wrong speaker output dimensions"));
            }
            if channels.iter().any(|ch| {
                ch.iter()
                    .any(|s| !s.is_finite() || s.abs() > super::OUTPUT_GAIN)
            }) {
                return Err(RuntimeError::Safety("output exceeds the J715 ceiling"));
            }
            pack_planar_to_s24_lsb32(channels, &mut self.i32_buf);
            if self.i32_buf.iter().any(|x| x.abs() > super::MAX_S24) {
                return Err(RuntimeError::Safety("S24 output exceeds the J715 ceiling"));
            }
            self.pcm.ready(libc::POLLOUT)?;
            if self.pcm.writei(self.i32_buf.as_ptr().cast(), frames)? != frames {
                return Err(RuntimeError::Safety("incomplete speaker write"));
            }
            Ok(())
        }
    }

    struct AlsaSenseInput {
        pcm: RawAlsaPcm,
        raw: Vec<i16>,
        scale: [(f32, f32); 6],
    }

    impl ViSenseSource for AlsaSenseInput {
        fn ensure_started(&mut self) -> Result<(), RuntimeError> {
            self.pcm.prepare()?;
            self.pcm.start()
        }

        fn drop_stream(&mut self) -> Result<(), RuntimeError> {
            self.pcm.drop_stream()
        }

        fn ensure_current(&self) -> Result<(), RuntimeError> {
            self.pcm.ensure_current()
        }

        fn read_vi(
            &mut self,
            v_bufs: &mut [Vec<f32>],
            i_bufs: &mut [Vec<f32>],
            frames: usize,
        ) -> Result<bool, RuntimeError> {
            if frames != super::DEFAULT_PERIOD_FRAMES || self.pcm.channels != 12 {
                return Err(RuntimeError::Safety("unexpected sense geometry"));
            }
            self.pcm.ready(libc::POLLIN)?;
            if self.pcm.readi(self.raw.as_mut_ptr().cast(), frames)? != frames {
                return Err(RuntimeError::Safety("incomplete sense read"));
            }
            self.pcm.ensure_current()?;
            decode_sense(&self.raw, &self.scale, v_bufs, i_bufs)?;
            Ok(true)
        }
    }

    // The hash-verified Gravity profile describes V,I, whereas Aurora exposes I,V
    // for the six J715 drivers, already in playback order. Convert exactly
    // once, at the device boundary. Never rewrite a verified tuning bundle.
    fn decode_sense(
        raw: &[i16],
        scale: &[(f32, f32); 6],
        vs: &mut [Vec<f32>],
        is: &mut [Vec<f32>],
    ) -> Result<(), RuntimeError> {
        if raw.len() != 12 * super::DEFAULT_PERIOD_FRAMES
            || vs.len() != 6
            || is.len() != 6
            || vs
                .iter()
                .chain(is.iter())
                .any(|c| c.len() != super::DEFAULT_PERIOD_FRAMES)
            || raw.iter().any(|&s| s == i16::MIN || s == i16::MAX)
        {
            return Err(RuntimeError::Safety("invalid or clipped sense period"));
        }
        for lane in 1..12 {
            if (0..lane).any(|other| raw.chunks_exact(12).all(|f| f[lane] == f[other])) {
                return Err(RuntimeError::Safety("duplicate sense lanes"));
            }
        }
        for (f, frame) in raw.chunks_exact(12).enumerate() {
            for (d, &(v_scale, i_scale)) in scale.iter().enumerate() {
                vs[d][f] = f32::from(frame[d * 2 + 1]) * v_scale;
                is[d][f] = f32::from(frame[d * 2]) * i_scale;
            }
        }
        Ok(())
    }

    fn pcm_error(op: &'static str) -> RuntimeError {
        RuntimeError::Pcm {
            op,
            source: std::io::Error::last_os_error(),
        }
    }

    #[derive(Debug, Clone, Copy, Eq, PartialEq)]
    struct Endpoint {
        card: i32,
        device: u32,
        stream: i32,
    }

    impl Endpoint {
        fn checked(p: &SndPcmInfoUapi) -> Result<Self, RuntimeError> {
            let valid = match p.stream {
                SNDRV_PCM_STREAM_PLAYBACK if p.device == 1 => ["Secondary", "Secondary (*)"],
                SNDRV_PCM_STREAM_CAPTURE if p.device == 2 => ["Speaker Sense", "Speaker Sense (*)"],
                _ => return Err(RuntimeError::Safety("unknown PCM direction")),
            };
            if p.card < 0
                || p.subdevice != 0
                || p.subdevices_count != 1
                || !valid.contains(&cstr_bytes(&p.id).as_str())
            {
                return Err(RuntimeError::Safety("unexpected AppleJ715 PCM identity"));
            }
            Ok(Self {
                card: p.card,
                stream: p.stream,
                device: p.device,
            })
        }

        fn path(&self) -> PathBuf {
            let suffix = if self.stream == SNDRV_PCM_STREAM_PLAYBACK {
                "p"
            } else {
                "c"
            };
            PathBuf::from(format!(
                "/dev/snd/pcmC{}D{}{suffix}",
                self.card, self.device
            ))
        }
    }

    fn discover_pair(ctl_path: &Path, expected_card: i32) -> Result<[Endpoint; 2], RuntimeError> {
        use std::os::unix::fs::OpenOptionsExt;
        let ctl = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(ctl_path)
            .map_err(|source| RuntimeError::Pcm { op: "card", source })?;
        let mut cinfo: SndCtlCardInfo = unsafe { std::mem::zeroed() };
        if unsafe { libc::ioctl(ctl.as_raw_fd(), SNDRV_CTL_IOCTL_CARD_INFO, &mut cinfo) } < 0 {
            return Err(pcm_error("CARD_INFO"));
        }
        if cinfo.card != expected_card || cstr_bytes(&cinfo.id) != "AppleJ715" {
            return Err(RuntimeError::Safety(
                "control card changed during discovery",
            ));
        }
        let mut pair = [None, None];
        let mut dev: i32 = -1;
        loop {
            let prev = dev;
            if unsafe { libc::ioctl(ctl.as_raw_fd(), SNDRV_CTL_IOCTL_PCM_NEXT_DEVICE, &mut dev) }
                < 0
            {
                return Err(pcm_error("PCM_NEXT_DEVICE"));
            }
            if dev == -1 {
                break;
            }
            if dev <= prev {
                return Err(RuntimeError::Safety("invalid PCM enumeration"));
            }
            for stream in [SNDRV_PCM_STREAM_PLAYBACK, SNDRV_PCM_STREAM_CAPTURE] {
                let mut p: SndPcmInfoUapi = unsafe { std::mem::zeroed() };
                p.stream = stream;
                p.device = dev as u32;
                if unsafe { libc::ioctl(ctl.as_raw_fd(), SNDRV_CTL_IOCTL_PCM_INFO, &mut p) } < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::ENOENT) {
                        continue; // This endpoint has no substream in that direction.
                    }
                    return Err(RuntimeError::Pcm {
                        op: "CTL_PCM_INFO",
                        source: err,
                    });
                }
                if p.card != expected_card
                    || p.device != dev as u32
                    || p.stream != stream
                    || p.subdevices_avail != 1
                    || pair[stream as usize].is_some()
                {
                    return Err(RuntimeError::Safety(
                        "busy, duplicate or mismatched speaker PCM",
                    ));
                }
                pair[stream as usize] = Some(Endpoint::checked(&p)?);
            }
        }
        let [Some(playback), Some(sense)] = pair else {
            return Err(RuntimeError::Safety("missing speaker PCM"));
        };
        Ok([playback, sense])
    }

    #[test]
    fn fixed_rate_and_geometry_require_agreement_at_both_setup_steps() {
        for capture in [false, true] {
            {
                let mut hw = pcm_request(capture);
                assert!(check_geometry(&hw, capture).is_err());
                hw.rate_num = 48_000;
                hw.rate_den = 1;
                check_geometry(&hw, capture).unwrap();
                for k in [INT_CHANNELS, INT_PERIOD_SIZE, INT_PERIODS, INT_BUFFER_SIZE] {
                    let mut bad = hw;
                    bad.intervals[k].min += 1;
                    bad.intervals[k].max += 1;
                    assert!(check_geometry(&bad, capture).is_err());
                }
                let mut bad = hw;
                bad.masks[1].bits[0] |= 1 << 10;
                assert!(check_geometry(&bad, capture).is_err());
                let mut no_wakeup = hw;
                no_wakeup.flags |= 1 << 2;
                assert!(check_geometry(&no_wakeup, capture).is_err());
                for rate in [0, 44_100, 48_000, 96_000] {
                    interval_set_single(&mut hw.intervals[INT_RATE], rate);
                    let expected = rate == 48_000;
                    assert_eq!(check_geometry(&hw, capture).is_ok(), expected);
                    for (num, den) in [(0, 0), (48_000, 0), (44_100, 1), (48_000, 2)] {
                        let mut bad = hw;
                        bad.rate_num = num;
                        bad.rate_den = den;
                        assert!(check_geometry(&bad, capture).is_err());
                    }
                    let mut bad = hw;
                    bad.intervals[INT_RATE].max += 1;
                    assert!(check_geometry(&bad, capture).is_err());
                    bad = hw;
                    bad.intervals[INT_RATE].flags |= 1;
                    assert!(check_geometry(&bad, capture).is_err());
                }
            }
        }
    }

    #[test]
    fn playback_and_sense_require_exact_id_number_and_direction() {
        for (device, stream, name) in [(1, 0, "Secondary"), (2, 1, "Speaker Sense")] {
            let mut p: SndPcmInfoUapi = unsafe { std::mem::zeroed() };
            p.card = 4;
            p.device = device;
            p.stream = stream;
            p.subdevices_count = 1;
            p.id[..name.len()].copy_from_slice(name.as_bytes());
            assert_eq!(Endpoint::checked(&p).unwrap().card, 4);
            p.id[name.len()..name.len() + 4].copy_from_slice(b" (*)");
            Endpoint::checked(&p).unwrap();
            p.subdevices_count = 2;
            assert!(Endpoint::checked(&p).is_err());
            p.subdevices_count = 1;
            p.device += 1;
            assert!(Endpoint::checked(&p).is_err());
            p.device = device;
            p.stream ^= 1;
            assert!(Endpoint::checked(&p).is_err());
            p.stream = stream;
            p.id[0] = b'X';
            assert!(Endpoint::checked(&p).is_err());
        }
    }

    #[test]
    fn capture_swaps_each_pair_once_and_refuses_short_or_clipped_data() {
        const N: usize = super::DEFAULT_PERIOD_FRAMES;
        let mut v = vec![vec![0.; N]; 6];
        let mut i = v.clone();
        let scale = std::array::from_fn(|c| (0.0001 * (c + 1) as f32, 0.00001 * (c + 1) as f32));
        let mut raw = vec![0i16; N * 12];
        for frame in raw.chunks_exact_mut(12) {
            for c in 0..6 {
                frame[2 * c] = -100 - c as i16;
                frame[2 * c + 1] = 300 + c as i16;
            }
        }
        decode_sense(&raw, &scale, &mut v, &mut i).unwrap();
        for c in 0..6 {
            assert_eq!(v[c][N - 1], (300. + c as f32) * scale[c].0);
            assert_eq!(i[c][0], (-100. - c as f32) * scale[c].1);
        }
        assert!(decode_sense(&raw[1..], &scale, &mut v, &mut i).is_err());
        for lane in 0..12 {
            let good = raw[lane];
            for clip in [i16::MIN, i16::MAX] {
                raw[lane] = clip;
                assert!(decode_sense(&raw, &scale, &mut v, &mut i).is_err());
            }
            raw[lane] = good;
        }
        for frame in raw.chunks_exact_mut(12) {
            frame[11] = frame[0];
        }
        assert!(decode_sense(&raw, &scale, &mut v, &mut i).is_err());
    }

    extern "C" fn handle_signal(_sig: libc::c_int) {
        SHUTDOWN_FLAG.store(true, Ordering::SeqCst);
    }

    /// Pin the current process/thread to efficiency (lowest-capacity) cores on
    /// heterogeneous SoCs (e.g. CPUs 1-4 on M4 Max, 0-3 on M1-M3/M4 Air/Neo).
    /// Respects any pre-existing CPU affinity mask and is a no-op on homogeneous CPUs.
    pub fn pin_to_efficiency_cores() {
        let mut orig: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut orig) } != 0 {
            return;
        }

        let mut caps: Vec<(usize, u32)> = Vec::new();
        for cpu in 0..128usize {
            if !unsafe { libc::CPU_ISSET(cpu, &orig) } {
                continue;
            }
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(cap) = text.trim().parse::<u32>() {
                    if cap > 0 {
                        caps.push((cpu, cap));
                    }
                }
            }
        }
        if caps.len() < 2 {
            return;
        }
        let min_cap = caps.iter().map(|&(_, c)| c).min().unwrap_or(0);
        let max_cap = caps.iter().map(|&(_, c)| c).max().unwrap_or(0);
        if min_cap >= max_cap {
            return;
        }

        let mut ecores: Vec<usize> = Vec::new();
        let mut target: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for (cpu, cap) in caps {
            if cap == min_cap {
                unsafe { libc::CPU_SET(cpu, &mut target) };
                ecores.push(cpu);
            }
        }
        if ecores.is_empty() {
            return;
        }
        if unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &target) } == 0 {
            info!(
                cpus = ?ecores,
                capacity = min_cap,
                "pinned beatdropd to efficiency cores"
            );
        } else {
            warn!("failed to pin beatdropd to efficiency cores");
        }
    }

    /// Lower per-task RT `uclamp_min` so `SCHED_FIFO` audio wakes do not force
    /// `schedutil` to boost the CPU cluster to maximum frequency.
    pub fn set_rt_uclamp_min(util_min: u32) {
        #[repr(C)]
        struct SchedAttr {
            size: u32,
            sched_policy: u32,
            sched_flags: u64,
            sched_nice: i32,
            sched_priority: u32,
            sched_runtime: u64,
            sched_deadline: u64,
            sched_period: u64,
            sched_util_min: u32,
            sched_util_max: u32,
        }
        const SCHED_FLAG_KEEP_POLICY: u64 = 0x08;
        const SCHED_FLAG_KEEP_PARAMS: u64 = 0x10;
        const SCHED_FLAG_UTIL_CLAMP_MIN: u64 = 0x20;

        let attr = SchedAttr {
            size: size_of::<SchedAttr>() as u32,
            sched_policy: 0,
            sched_flags: SCHED_FLAG_KEEP_POLICY
                | SCHED_FLAG_KEEP_PARAMS
                | SCHED_FLAG_UTIL_CLAMP_MIN,
            sched_nice: 0,
            sched_priority: 0,
            sched_runtime: 0,
            sched_deadline: 0,
            sched_period: 0,
            sched_util_min: util_min.min(1024),
            sched_util_max: 1024,
        };
        let rc = unsafe {
            libc::syscall(
                libc::SYS_sched_setattr,
                0 as libc::pid_t,
                &attr as *const SchedAttr,
                0u32,
            )
        };
        if rc == 0 {
            info!(util_min = attr.sched_util_min, "set RT uclamp_min");
        } else {
            warn!(
                errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
                "sched_setattr(uclamp_min) unavailable; continuing with kernel default"
            );
        }
    }

    enum Mode {
        Program,
        SilentCheck,
    }

    pub fn run_linux_daemon(
        cfg: &DeviceConfig,
        pipeline: &mut SpeakerPipeline,
        opts: &RuntimeOptions,
    ) -> Result<(), RuntimeError> {
        run_linux(cfg, pipeline, opts, Mode::Program)
    }

    /// Bounded zero-only session. Success establishes no response under load.
    pub fn run_linux_silent_check(
        cfg: &DeviceConfig,
        pipeline: &mut SpeakerPipeline,
        opts: &RuntimeOptions,
    ) -> Result<(), RuntimeError> {
        run_linux(cfg, pipeline, opts, Mode::SilentCheck)
    }

    fn run_linux(
        cfg: &DeviceConfig,
        pipeline: &mut SpeakerPipeline,
        opts: &RuntimeOptions,
        mode: Mode,
    ) -> Result<(), RuntimeError> {
        super::validate_j715(cfg, opts)?;
        if opts.state_path != Path::new(crate::j715::STATE)
            || opts.audio_socket != Path::new(crate::j715::SOCKET)
        {
            return Err(RuntimeError::Safety("unexpected session paths"));
        }
        pipeline.set_protection_enabled(true);
        // Pin daemon (and all threads it spawns) to efficiency cores before RT setup.
        pin_to_efficiency_cores();

        unsafe {
            libc::signal(
                libc::SIGTERM,
                handle_signal as *const () as libc::sighandler_t,
            );
            libc::signal(
                libc::SIGINT,
                handle_signal as *const () as libc::sighandler_t,
            );
        }

        // Restore persisted thermal state (or conservatively assume warm start).
        match pipeline.safety_mut().load_state_file(&opts.state_path) {
            Ok(true) => {
                info!(path = %opts.state_path.display(), "restored persisted thermal state")
            }
            Ok(false) => info!("no prior thermal state file; initialized conservative warm start"),
            Err(source) => {
                return Err(RuntimeError::ThermalPersist {
                    path: opts.state_path.clone(),
                    source,
                });
            }
        }

        // Resolve by card identity, never by a preferred number or a device
        // supplied by the client. Only wait for card registration, never retry
        // an ownership, validation or protection failure.
        let deadline = std::time::Instant::now() + Duration::from_secs(opts.wait_card_secs);
        let card = loop {
            if SHUTDOWN_FLAG.load(Ordering::Relaxed) {
                return Err(RuntimeError::Safety("interrupted before card registration"));
            }
            match std::fs::canonicalize("/proc/asound/AppleJ715") {
                Ok(path) => {
                    break path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .and_then(|s| s.strip_prefix("card"))
                        .and_then(|s| s.parse::<u8>().ok())
                        .ok_or(RuntimeError::Safety("unexpected ALSA card path"))?
                        as i32;
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::NotFound
                        && std::time::Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(250))
                }
                Err(_) => return Err(RuntimeError::DeviceNotFound("AppleJ715".into())),
            }
        };
        let ctl_path = PathBuf::from(format!("/dev/snd/controlC{card}"));
        let [playback, sense] = discover_pair(&ctl_path, card)?;
        let mut lease = AuroraLease::open(&ctl_path)?;
        let slots = lease
            .speaker_channel_map()?
            .ok_or(RuntimeError::Safety("missing channel map"))?;
        if slots != crate::aurora::CHANNELS {
            return Err(RuntimeError::Safety("unexpected channel order"));
        }
        crate::lease::verify_speaker_channel_map(cfg, &slots)
            .map_err(|msg| RuntimeError::Lease(LeaseError::HardwareMismatch(msg)))?;

        // Acquire both PCMs while muted. Opening these descriptors neither
        // grants protection nor permits playback. Drop them on any error.
        let pf = super::DEFAULT_PERIOD_FRAMES;
        let mut output = AlsaSpeakerOutput {
            pcm: RawAlsaPcm::open(&playback, &lease)?,
            i32_buf: vec![0; pf * 6],
        };
        let mut sense_input = AlsaSenseInput {
            pcm: RawAlsaPcm::open(&sense, &lease)?,
            raw: vec![0; pf * 12],
            scale: std::array::from_fn(|i| {
                let amp = &cfg.safety.drivers[i].amp;
                (amp.sense_v_scale(), amp.sense_i_scale())
            }),
        };

        if matches!(mode, Mode::SilentCheck) {
            return super::silent_check(
                cfg,
                pipeline,
                &mut lease,
                &mut output,
                &mut sense_input,
                opts,
            );
        }
        let shutdown = Arc::new(AtomicBool::new(false));
        let mvsc_bits = Arc::new(AtomicU64::new(opts.initial_mvsc.to_bits()));
        let client_muted = Arc::new(AtomicBool::new(true));
        let mut input = crate::ipc::UnixAudioServer::bind(
            &opts.audio_socket,
            cfg.sample_rate_hz,
            pf,
            Arc::clone(&mvsc_bits),
            Arc::clone(&client_muted),
        )
        .map_err(|source| RuntimeError::Pcm {
            op: "audio_socket_bind",
            source,
        })?;
        run_rt_loop(
            cfg,
            pipeline,
            &mut lease,
            &mut input,
            &mut output,
            &mut sense_input,
            opts,
            shutdown,
            mvsc_bits,
            client_muted,
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::{DspStageConfig, SenseMode, UnitCalibration};
    use crate::lease::LeaseStatus;
    use crate::thermal::ThermalSnapshot;
    use std::collections::VecDeque;
    use std::sync::{Mutex, atomic::AtomicUsize};

    pub(crate) fn fixture() -> DeviceConfig {
        let mut cfg = crate::tests::sample_device_config(SenseMode::ClosedLoop);
        cfg.acoustic_id = 38;
        cfg.speaker_id = Some(3);
        cfg.output_channels = DRIVERS;
        cfg.safety.drivers.extend_from_within(..2);
        for (n, d) in cfg.safety.drivers.iter_mut().enumerate() {
            d.name = ["lw", "rw", "lt", "rt", "lw2", "rw2"][n].to_owned();
            d.spts_key = Some(format!("spA{n}"));
            d.amp.vi_v_full_scale = Some(14.);
            d.amp.vi_i_full_scale = Some(3.75);
            d.unit_calibration = Some(UnitCalibration {
                r_ref_ohms: 4.,
                t_ref_c: 25.,
            });
        }
        for stage in &mut cfg.dsp.stages {
            if let DspStageConfig::Route(r) = stage {
                r.outputs.extend_from_within(..2);
            }
        }
        cfg
    }

    #[test]
    fn final_attenuation_and_s24_ceiling_cannot_be_exceeded() {
        let upper = 10.0_f64.powf(-3.5 / 20.);
        assert!(f64::from(OUTPUT_GAIN) <= upper);
        assert_eq!(MAX_S24, (upper * 8_388_607.).floor() as i32);
        for value in [-f32::MAX, -16., -1., -0.5, 0., 0.01, 0.5, 1., 16., f32::MAX] {
            let sample = protected_sample(value).unwrap();
            assert_eq!(sample, value.clamp(-1., 1.) * OUTPUT_GAIN);
            let mut packed = [0; DRIVERS];
            pack_planar_to_s24_lsb32(&[[sample].as_slice(); DRIVERS], &mut packed);
            for word in packed {
                assert!(word.abs() <= MAX_S24);
                if value.abs() >= 1. {
                    assert_eq!(word.abs(), MAX_S24);
                }
            }
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(protected_sample(bad).is_err());
        }
    }

    #[test]
    fn attenuated_feedback_is_measured_without_reducing_modeled_heating() {
        use crate::thermal::ThermalModel;
        for d in &fixture().safety.drivers {
            let mut model = ThermalModel::new(d, 48_000);
            let mut reference = model.clone();
            model.set_output_attenuation(f64::from(OUTPUT_GAIN));
            assert_eq!(model.volts_full_scale(), 11.9);
            let voltage = [OUTPUT_GAIN; DEFAULT_PERIOD_FRAMES];
            let current = [OUTPUT_GAIN / 4.; DEFAULT_PERIOD_FRAMES];
            let dt = DEFAULT_PERIOD_FRAMES as f64 / 48_000.;
            for _ in 0..20 {
                model.update_block_with_power_and_vcmd(
                    dt,
                    0.2,
                    Some(1.),
                    Some((&voltage, &current)),
                );
                reference.update_block_with_power_and_vcmd(dt, 0.2, Some(1.), None);
                assert!(model.coil_temp_c() >= reference.coil_temp_c());
            }
            let telemetry = model.telemetry();
            assert!(!telemetry.vi_fallback_active);
            assert!((telemetry.last_measured_r_ohms.unwrap() - 4.).abs() < 1e-5);
        }
    }

    #[test]
    fn zero_only_sink_refuses_any_injected_input() {
        let (_, mut output, _) = mock_session();
        let mut sink = ZeroOnly(&mut output);
        for c in 0..DRIVERS {
            for x in [f32::MIN_POSITIVE, -0.01, 1., f32::NAN, f32::INFINITY] {
                let mut injection = ZERO_PERIOD;
                injection[DEFAULT_PERIOD_FRAMES - 1] = x;
                let mut channels = SILENCE;
                channels[c] = &injection;
                assert!(sink.write_planar(&channels).is_err());
            }
        }
        assert!(sink.write_planar(&SILENCE[..5]).is_err());
        assert_eq!(output.writes, 0);
    }

    #[test]
    fn expired_pilot_cannot_request_a_grant_after_prepare() {
        let cfg = fixture();
        let mut pipeline = SpeakerPipeline::new(&cfg).unwrap();
        let (mut lease, mut out, mut sense) = mock_session();
        let targets = DriverGainTarget::from_config(&cfg);
        let result = arm(
            &mut lease,
            &mut out,
            &mut sense,
            &mut pipeline,
            &targets,
            Some(Instant::now()),
        );
        assert!(matches!(
            result,
            Err(RuntimeError::Safety("arming interrupted or overdue"))
        ));
        assert!(!lease.held);
        assert_eq!((lease.arms, out.writes, sense.reads), (0, 0, 0));
    }

    #[test]
    fn silent_check_withdraws_its_only_grant_on_success_or_error() {
        let cfg = fixture();
        for fault in [
            Fault::None,
            Fault::Missing,
            Fault::Frozen,
            Fault::Capture,
            Fault::Lapse,
            Fault::Grant,
            Fault::Drop,
            Fault::Gain,
        ] {
            let mut pipeline = SpeakerPipeline::new(&cfg).unwrap();
            let (mut lease, mut out, mut capture) = session(fault);
            let path = std::env::temp_dir().join(format!("j715-zero-{fault:?}.json"));
            let opts = RuntimeOptions {
                state_path: path.clone(),
                ..Default::default()
            };
            let result = silent_check(
                &cfg,
                &mut pipeline,
                &mut lease,
                &mut out,
                &mut capture,
                &opts,
            );
            assert_eq!(
                result.is_ok(),
                fault == Fault::None,
                "{fault:?}: {result:?}"
            );
            assert!(!lease.held && lease.arms <= 1);
            assert_eq!((out.audible, out.drops, capture.drops), (0, 1, 1));
            let state: ThermalSnapshot =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(state.clean_shutdown, fault == Fault::None);
            if fault == Fault::None {
                assert_eq!(lease.arms, 1);
                assert_eq!(lease.renewals, SILENT_PERIODS);
                assert_eq!(capture.reads, SILENT_PERIODS);
                assert_eq!(out.writes, ARM_SETTLE_PERIODS + SILENT_PERIODS);
            }
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn every_lane_requires_fresh_changing_current_and_voltage() {
        let cfg = fixture();
        let mut v = vec![vec![0.0; DEFAULT_PERIOD_FRAMES]; DRIVERS];
        let mut i = v.clone();
        for c in 0..DRIVERS {
            v[c][0] = 0.001;
            i[c][1] = -0.001;
        }
        for c in 0..DRIVERS {
            for lane in [true, false] {
                for sample in [0., 0.003, f32::NAN, f32::INFINITY, 14.] {
                    let (mut bad_v, mut bad_i) = (v.clone(), i.clone());
                    if lane {
                        bad_v[c].fill(sample)
                    } else {
                        bad_i[c].fill(sample)
                    }
                    assert!(
                        Feedback::new()
                            .check(&bad_v[c], &bad_i[c], &cfg.safety.drivers[c])
                            .is_err()
                    );
                }
                let mut feedback = Feedback::new();
                feedback
                    .check(&v[c], &i[c], &cfg.safety.drivers[c])
                    .unwrap();
                let (mut next_v, mut next_i) = (v.clone(), i.clone());
                if lane {
                    next_v[c][1] = -0.001
                } else {
                    next_i[c][0] = 0.001
                }
                assert!(
                    feedback
                        .check(&next_v[c], &next_i[c], &cfg.safety.drivers[c])
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn delayed_transient_requires_a_plausible_response_even_after_silence() {
        let cfg = fixture();
        for d in &cfg.safety.drivers {
            for (scale, valid) in [
                (0.25, true),
                (0., false),
                (-0.25, false),
                (0.01, false),
                (1., false),
            ] {
                let mut feedback = Feedback::new();
                let quiet = [0.; DEFAULT_PERIOD_FRAMES];
                // Initial impulse has just crossed the DMA ring. Its response
                // may be split into the following capture period.
                feedback.queued(&[0.1; DEFAULT_PERIOD_FRAMES], 11.9);
                for _ in 1..DEFAULT_RING_PERIODS {
                    feedback.queued(&quiet, 11.9);
                }
                let mut v = quiet;
                let mut i = quiet;
                v[0] = 0.001;
                i[0] = 0.0002;
                feedback.check(&v, &i, d).unwrap();
                feedback.queued(&quiet, 11.9);
                for f in 0..DEFAULT_PERIOD_FRAMES {
                    v[f] = if f % 2 == 0 { 1.19 } else { -1.19 };
                    i[f] = v[f] * scale;
                }
                assert_eq!(feedback.check(&v, &i, d).is_ok(), valid);
                v.fill(0.);
                i.fill(0.);
                v[1] = 0.001;
                i[1] = 0.0002;
                let mut missing = Feedback::new();
                missing.previous_drive = 1.19;
                assert!(missing.check(&v, &i, d).is_err());
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        None,
        Idle,
        Missing,
        Frozen,
        Capture,
        NoiseOnly(usize),
        Grant,
        Lapse,
        Gain,
        Output,
        Drop,
        Hot,
        OpenLoop,
    }

    pub(crate) struct Lease {
        fault: Fault,
        pub held: bool,
        pub arms: usize,
        pub renewals: usize,
    }
    impl SpeakerLease for Lease {
        fn unmute(&mut self, p: LeaseParams) -> Result<(), LeaseError> {
            assert_eq!((p.timeout_ms, p.max_ring_ms), (30, 16));
            self.arms += 1;
            self.held = true;
            if self.fault == Fault::Grant {
                return Err(LeaseError::Expired);
            }
            Ok(())
        }
        fn renew(&mut self) -> Result<(), LeaseError> {
            assert!(self.held);
            self.renewals += 1;
            if self.fault == Fault::Lapse && self.renewals == 2 {
                return Err(LeaseError::Expired);
            }
            Ok(())
        }
        fn mute(&mut self) -> Result<(), LeaseError> {
            self.held = false;
            Ok(())
        }
        fn status(&self) -> Result<LeaseStatus, LeaseError> {
            Ok(LeaseStatus {
                armed: self.held as u32,
                muted: (!self.held) as u32,
                timeout_ms: 30,
                fault_flags: 0,
            })
        }
        fn verify_amp_gain(&self, _: &[DriverGainTarget]) -> Result<Option<Vec<f64>>, LeaseError> {
            assert!(!self.held);
            Ok((self.fault != Fault::Gain).then(|| vec![11.9; DRIVERS]))
        }
    }
    struct Input(usize, bool);
    impl AudioInputSource for Input {
        fn read_stereo(&mut self, l: &mut [f32], r: &mut [f32]) -> Result<bool, RuntimeError> {
            if self.0 == 0 {
                return Ok(false);
            }
            self.0 -= 1;
            for f in 0..l.len() {
                let t = (f + self.0 * DEFAULT_PERIOD_FRAMES) as f32;
                l[f] = if self.1 {
                    0.
                } else {
                    0.07 * ((0.051 * t).sin() + (0.70 * t).sin())
                };
                r[f] = -l[f];
            }
            Ok(true)
        }
    }

    type Ring = Arc<Mutex<VecDeque<Vec<Vec<f32>>>>>;
    pub(crate) struct Output {
        ring: Ring,
        fault: Fault,
        pub writes: usize,
        audible: usize,
        pub drops: usize,
    }
    impl SpeakerOutputSink for Output {
        fn prepare(&mut self) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn drop_stream(&mut self) -> Result<(), RuntimeError> {
            self.ring.lock().unwrap().clear();
            self.drops += 1;
            if self.fault == Fault::Drop {
                return Err(RuntimeError::Xrun);
            }
            Ok(())
        }
        fn write_planar(&mut self, channels: &[&[f32]]) -> Result<(), RuntimeError> {
            assert_eq!(channels.len(), DRIVERS);
            assert!(
                channels
                    .iter()
                    .all(|ch| ch.iter().all(|s| s.abs() <= OUTPUT_GAIN))
            );
            self.writes += 1;
            if channels.iter().any(|ch| ch.iter().any(|x| *x != 0.)) {
                assert!(self.writes > DEFAULT_RING_PERIODS + 1);
                self.audible += 1;
                if self.fault == Fault::Output {
                    return Err(RuntimeError::Xrun);
                }
            }
            self.ring
                .lock()
                .unwrap()
                .push_back(channels.iter().map(|c| c.to_vec()).collect());
            Ok(())
        }
    }
    pub(crate) struct Capture {
        ring: Ring,
        fault: Fault,
        reads: usize,
        drops: usize,
    }
    impl ViSenseSource for Capture {
        fn ensure_started(&mut self) -> Result<(), RuntimeError> {
            if self.fault == Fault::Capture {
                return Err(RuntimeError::Suspended);
            }
            Ok(())
        }
        fn drop_stream(&mut self) -> Result<(), RuntimeError> {
            self.drops += 1;
            Ok(())
        }
        fn read_vi(
            &mut self,
            v: &mut [Vec<f32>],
            i: &mut [Vec<f32>],
            frames: usize,
        ) -> Result<bool, RuntimeError> {
            if self.fault == Fault::Missing {
                return Ok(false);
            }
            self.reads += 1;
            let period = self.ring.lock().unwrap().pop_front().unwrap();
            for c in 0..DRIVERS {
                for f in 0..frames {
                    let noise = if (f + self.reads) % 2 == 0 {
                        0.0005
                    } else {
                        -0.0005
                    };
                    let command = if self.fault == Fault::NoiseOnly(c) {
                        0.
                    } else {
                        11.9 * period[c][f]
                    };
                    v[c][f] = command + noise;
                    i[c][f] = if c == 5 && self.fault == Fault::Frozen {
                        if f == 0 { 0.001 } else { 0. }
                    } else {
                        v[c][f] / 4.
                    };
                }
            }
            Ok(true)
        }
    }

    fn session(fault: Fault) -> (Lease, Output, Capture) {
        let lease = Lease {
            fault,
            held: false,
            arms: 0,
            renewals: 0,
        };
        let out = Output {
            ring: Ring::default(),
            fault,
            writes: 0,
            audible: 0,
            drops: 0,
        };
        let capture = Capture {
            ring: out.ring.clone(),
            fault,
            reads: 0,
            drops: 0,
        };
        (lease, out, capture)
    }
    pub(crate) fn mock_session() -> (Lease, Output, Capture) {
        session(Fault::None)
    }
    #[test]
    fn a_lower_slider_flushes_delayed_dsp_output_before_fade_in() {
        struct DropGain(Input, Arc<AtomicU64>);
        impl AudioInputSource for DropGain {
            fn read_stereo(&mut self, l: &mut [f32], r: &mut [f32]) -> Result<bool, RuntimeError> {
                if self.0.0 <= 3 {
                    self.1.store(0.125f64.to_bits(), Ordering::Release);
                }
                self.0.read_stereo(l, r)
            }
        }
        let cfg = fixture();
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        let (mut lease, mut out, mut capture) = mock_session();
        let path = std::env::temp_dir().join("j715-transition.json");
        let opts = RuntimeOptions {
            state_path: path.clone(),
            ..Default::default()
        };
        let gain = Arc::new(AtomicU64::new(1f64.to_bits()));
        let mut input = DropGain(Input(8, false), gain.clone());
        run_rt_loop(
            &cfg,
            &mut pipe,
            &mut lease,
            &mut input,
            &mut out,
            &mut capture,
            &opts,
            Arc::new(AtomicBool::new(false)),
            gain,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        assert_eq!(out.writes, ARM_SETTLE_PERIODS + 1 + 8);
        assert_eq!(out.audible, 5);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn cancelled_wake_never_delivers_audio() {
        struct Delayed {
            input: Input,
            cancel_at: usize,
            checks: usize,
            muted: Arc<AtomicBool>,
        }
        impl AudioInputSource for Delayed {
            fn read_stereo(&mut self, l: &mut [f32], r: &mut [f32]) -> Result<bool, RuntimeError> {
                self.input.read_stereo(l, r)
            }
            fn period_current(&mut self) -> bool {
                self.checks += 1;
                if self.checks >= self.cancel_at {
                    self.muted.store(true, Ordering::Release);
                    return false;
                }
                true
            }
        }

        // Mute queued during persistence, capture warmup, or DSP respectively.
        for cancel_at in 1..=3 {
            let cfg = fixture();
            let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
            let (mut lease, mut out, mut capture) = mock_session();
            let path = std::env::temp_dir().join(format!("j715-cancel-{cancel_at}.json"));
            let opts = RuntimeOptions {
                state_path: path.clone(),
                ..Default::default()
            };
            let muted = Arc::new(AtomicBool::new(false));
            let mut delayed = Delayed {
                input: Input(1, false),
                cancel_at,
                checks: 0,
                muted: muted.clone(),
            };
            run_rt_loop(
                &cfg,
                &mut pipe,
                &mut lease,
                &mut delayed,
                &mut out,
                &mut capture,
                &opts,
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicU64::new(1.0f64.to_bits())),
                muted,
            )
            .unwrap();
            assert!(delayed.checks >= cancel_at);
            assert_eq!(out.audible, 0);
            assert!(!lease.held);
            assert_eq!(lease.arms, usize::from(cancel_at > 1));
            assert_eq!(out.drops, lease.arms);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn protected_loop_preflight_sense_and_teardown() {
        use std::sync::atomic::Ordering::Relaxed;
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        for fault in [
            Fault::None,
            Fault::Idle,
            Fault::Missing,
            Fault::Frozen,
            Fault::Capture,
            Fault::Grant,
            Fault::Lapse,
            Fault::Gain,
            Fault::Output,
            Fault::Drop,
            Fault::Hot,
            Fault::OpenLoop,
        ]
        .into_iter()
        .chain((0..DRIVERS).map(Fault::NoiseOnly))
        {
            let mut cfg = fixture();
            if fault == Fault::OpenLoop {
                cfg.safety.drivers[5].amp.sense_mode = SenseMode::OpenLoop;
            }
            let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
            if fault == Fault::Hot {
                let mut snapshot = pipe.safety().snapshot_with_clean(unix_seconds(), false);
                snapshot.drivers[3].1.dt_coil_c = 150.;
                pipe.safety_mut()
                    .restore_snapshot(&snapshot, unix_seconds());
            }
            let path =
                std::env::temp_dir().join(format!("j715-rt-{}.json", NEXT.fetch_add(1, Relaxed)));
            let opts = RuntimeOptions {
                state_path: path.clone(),
                ..Default::default()
            };
            let (mut lease, mut out, mut capture) = session(fault);
            let result = run_rt_loop(
                &cfg,
                &mut pipe,
                &mut lease,
                &mut Input(12, fault == Fault::Idle),
                &mut out,
                &mut capture,
                &opts,
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicU64::new(1.0_f64.to_bits())),
                Arc::new(AtomicBool::new(false)),
            );
            let clean = matches!(fault, Fault::None | Fault::Idle);
            assert_eq!(result.is_ok(), clean, "{fault:?}: {result:?}");
            assert!(!lease.held && lease.arms <= 1);
            assert_eq!(out.drops, capture.drops);
            if matches!(
                fault,
                Fault::Hot | Fault::OpenLoop | Fault::Gain | Fault::Idle
            ) {
                assert_eq!(lease.arms, 0);
            }
            if matches!(
                fault,
                Fault::Missing | Fault::Frozen | Fault::Capture | Fault::Grant | Fault::Lapse
            ) {
                assert_eq!(out.audible, 0);
            }
            if fault == Fault::None {
                assert_eq!(out.audible, 12);
            }
            if fault != Fault::OpenLoop {
                let state: ThermalSnapshot =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                assert_eq!(state.clean_shutdown, clean);
                std::fs::remove_file(path).unwrap();
            }
        }
    }
}
