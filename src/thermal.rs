// SPDX-License-Identifier: GPL-2.0-or-later
//! 2-node Foster RC thermal model with coherence-gated low-frequency closed-loop
//! V/I fusion, coupled back-EMF open-loop power tracking, and restart persistence.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::config::{DriverSafetySpec, SenseMode};

/// Minimum worst-case chassis ambient temperature floor (°C) assumed when no live enclosure
/// thermistor is available (guards against hot laptop chassis exceeding nominal 46-50 °C tuning).
pub const MIN_WORST_CASE_AMBIENT_C: f64 = 50.0;
/// Minimum low-frequency RMS current (A) required before trusting live R_dc estimation.
const MIN_IMPEDANCE_I_RMS_A: f64 = 0.025;
/// Minimum squared V/I coherence required to accept a closed-loop R_dc measurement.
const MIN_VI_COHERENCE_SQ: f64 = 0.96;
/// Closed-loop V/I low-pass cutoff (Hz) — stays well below driver f0 to avoid back-EMF bias.
const VI_LPF_CUTOFF_HZ: f64 = 100.0;

#[derive(Debug, Clone, Copy)]
struct LpBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl LpBiquad {
    fn butterworth2(fc_hz: f64, sr_hz: f64) -> Self {
        let k = (PI * fc_hz.clamp(10.0, 0.45 * sr_hz) / sr_hz).tan();
        let k2 = k * k;
        let sqrt2 = std::f64::consts::SQRT_2;
        let norm = 1.0 / (1.0 + sqrt2 * k + k2);
        Self {
            b0: k2 * norm,
            b1: 2.0 * k2 * norm,
            b2: k2 * norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - sqrt2 * k + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Persistent thermal state for a single driver, saved across daemon restarts.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct DriverThermalState {
    /// Voice-coil temperature rise above magnet/frame (°C).
    pub dt_coil_c: f64,
    /// Magnet/frame temperature rise above ambient (°C).
    pub dt_magnet_c: f64,
    /// Closed-loop inferred ambient/model offset (°C, clamped).
    pub closed_loop_bias_c: f64,
}

/// Serializable snapshot of all drivers' thermal states for persistence across restarts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermalSnapshot {
    pub version: u32,
    pub saved_unix_s: u64,
    /// Linux kernel `/proc/sys/kernel/random/boot_id` at save time (H10: anti-NTP-jump guard).
    #[serde(default)]
    pub boot_id: Option<String>,
    /// Monotonic `CLOCK_BOOTTIME` seconds at save time (immune to NTP wall-clock jumps).
    #[serde(default)]
    pub saved_boottime_s: Option<u64>,
    /// True only when written during a graceful muted teardown; crash/periodic snapshots
    /// leave this false so restarts never decay below conservative warm-start temperatures.
    #[serde(default)]
    pub clean_shutdown: bool,
    pub drivers: Vec<(String, DriverThermalState)>,
}

impl ThermalSnapshot {
    /// Atomically persist thermal state with parent directory creation and `fsync()`
    /// on both the temporary file and its parent directory (C12).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn save_atomic(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::fs::{self, File};
        use std::io::Write;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        // Never follow a pre-existing temp file. A failed directory fsync
        // is a failure to commit the dirty marker before granting playback.
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        let mut opts = File::options();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.create_new(true).write(true).open(&tmp)?;
        if let Err(e) = f.write_all(&json)
            .and_then(|_| f.sync_all())
            .and_then(|_| fs::rename(&tmp, path))
        {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        File::open(dir)?.sync_all()
    }
}

/// Live telemetry reported by a driver's thermal estimator.
#[derive(Debug, Clone, Copy)]
pub struct ThermalTelemetry {
    #[cfg(test)]
    pub temp_coil_c: f64,
    #[cfg(test)]
    pub temp_magnet_c: f64,
    pub last_measured_r_ohms: Option<f64>,
    pub vi_fallback_active: bool,
}

/// 2-node thermal RC estimator for one speaker driver.
#[derive(Debug, Clone)]
pub struct ThermalModel {
    r_coil: f64,
    tau_coil: f64,
    r_magnet: f64,
    tau_magnet: f64,
    ambient_c: f64,
    soft_limit_c: f64,
    hard_limit_c: f64,
    headroom_c: f64,
    slow_release_s: f64,
    use_back_emf_power: bool,
    alpha_at_tref: f64,
    parasitic_r: f64,
    calibrated: bool,
    volts_full_scale: f64,
    #[cfg(test)]
    r_min_ohms: f64,
    r_ref_ohms: f64,
    t_ref_c: f64,
    sense_mode: SenseMode,
    v_lpf: LpBiquad,
    i_lpf: LpBiquad,
    vi_dropout_s: f64,
    state: DriverThermalState,
    /// Pure open-loop coil rise floor (C7 fix: prevents drifted V/I from erasing real heating).
    dt_coil_open_c: f64,
    /// Pure open-loop magnet rise floor (prevents scaled/drifted V/I from undercounting magnet heat).
    dt_magnet_open_c: f64,
    last_measured_r: Option<f64>,
    vi_fallback_active: bool,
    // Changes only the voltage expected from an attenuating output stage.
    output_gain: f64,
    cmd_v_hist: [f64; 6],
    cmd_v_hist_idx: usize,
    cmd_v_hist_len: usize,
}

impl ThermalModel {
    pub fn new(spec: &DriverSafetySpec, sample_rate_hz: u32) -> Self {
        let (r_ref_ohms, t_ref_c, calibrated) = spec.effective_calibration();
        let (soft_limit_c, hard_limit_c) = spec.effective_limits_c();
        let ambient_c = spec.thermal.ambient_c.max(MIN_WORST_CASE_AMBIENT_C);
        let alpha_at_tref =
            spec.thermal.alpha_20c / (1.0 + spec.thermal.alpha_20c * (t_ref_c - 20.0));
        let sr = sample_rate_hz.max(8000) as f64;

        Self {
            r_coil: spec.thermal.r_coil_k_per_w,
            tau_coil: spec.thermal.tau_coil_s,
            r_magnet: spec.thermal.r_magnet_k_per_w,
            tau_magnet: spec.thermal.tau_magnet_s,
            ambient_c,
            soft_limit_c,
            hard_limit_c,
            headroom_c: spec.thermal.headroom_c.clamp(0.0, 20.0),
            slow_release_s: spec.thermal.slow_release_s.max(0.5),
            use_back_emf_power: spec.thermal.use_back_emf_power,
            alpha_at_tref,
            parasitic_r: spec.thermal.parasitic_r_ohms,
            calibrated,
            volts_full_scale: spec.amp.volts_full_scale,
            #[cfg(test)]
            r_min_ohms: spec.amp.r_min_ohms,
            r_ref_ohms,
            t_ref_c,
            sense_mode: spec.amp.sense_mode,
            v_lpf: LpBiquad::butterworth2(VI_LPF_CUTOFF_HZ, sr),
            i_lpf: LpBiquad::butterworth2(VI_LPF_CUTOFF_HZ, sr),
            vi_dropout_s: 0.0,
            state: DriverThermalState::default(),
            dt_coil_open_c: 0.0,
            dt_magnet_open_c: 0.0,
            last_measured_r: None,
            vi_fallback_active: false,
            output_gain: 1.0,
            cmd_v_hist: [0.0; 6],
            cmd_v_hist_idx: 0,
            cmd_v_hist_len: 0,
        }
    }

    pub fn use_back_emf_power(&self) -> bool {
        self.use_back_emf_power
    }

    pub fn slow_release_s(&self) -> f64 {
        self.slow_release_s
    }

    pub fn volts_full_scale(&self) -> f64 {
        self.volts_full_scale
    }

    pub(crate) fn set_output_attenuation(&mut self, gain: f64) {
        assert!(gain > 0.0 && gain < 1.0);
        self.output_gain = gain;
        self.state.closed_loop_bias_c = self.state.closed_loop_bias_c.max(0.0);
    }

    pub fn set_volts_full_scale(&mut self, vfs: f64) {
        if vfs.is_finite() && vfs > 0.0 {
            self.volts_full_scale = vfs;
        }
    }

    /// Restore persisted state, decaying temperatures analytically by elapsed time.
    /// If `elapsed_s <= 0` (or clock jumped backwards), preserves temperatures conservatively.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn restore_state(&mut self, saved: DriverThermalState, elapsed_s: f64) {
        if !saved.dt_coil_c.is_finite()
            || !saved.dt_magnet_c.is_finite()
            || !saved.closed_loop_bias_c.is_finite()
        {
            self.assume_warm_start();
            return;
        }
        let dt = if elapsed_s.is_finite() && elapsed_s > 0.0 {
            elapsed_s
        } else {
            0.0
        };
        let decay_coil = (-dt / self.tau_coil).exp();
        let decay_mag = (-dt / self.tau_magnet).exp();
        self.state.dt_coil_c = saved.dt_coil_c.clamp(0.0, 200.0) * decay_coil;
        self.dt_coil_open_c = self.state.dt_coil_c;
        self.state.dt_magnet_c = saved.dt_magnet_c.clamp(0.0, 200.0) * decay_mag;
        self.dt_magnet_open_c = self.state.dt_magnet_c;
        self.state.closed_loop_bias_c = saved.closed_loop_bias_c.clamp(-5.0, 80.0) * decay_mag;
    }

    /// Assume a conservatively warm speaker state after an unclean reboot, missing/corrupt
    /// state file, or untrusted wall-clock jump (C12).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn assume_warm_start(&mut self) {
        let (warm_coil, warm_mag) = self.warm_start_rises();
        self.state.dt_coil_c = warm_coil;
        self.dt_coil_open_c = warm_coil;
        self.state.dt_magnet_c = warm_mag;
        self.dt_magnet_open_c = warm_mag;
        self.state.closed_loop_bias_c = 0.0;
    }

    /// Floor restored state at warm-start values when recovering from an unclean/crash snapshot.
    pub fn floor_at_warm_start(&mut self) {
        let (warm_coil, warm_mag) = self.warm_start_rises();
        self.state.dt_coil_c = self.state.dt_coil_c.max(warm_coil);
        self.dt_coil_open_c = self.dt_coil_open_c.max(warm_coil);
        self.state.dt_magnet_c = self.state.dt_magnet_c.max(warm_mag);
        self.dt_magnet_open_c = self.dt_magnet_open_c.max(warm_mag);
        if self.state.closed_loop_bias_c < 0.0 {
            self.state.closed_loop_bias_c = 0.0;
        }
    }

    fn warm_start_rises(&self) -> (f64, f64) {
        let headroom = (self.soft_limit_c - self.ambient_c).max(10.0);
        // Use the steady-state thermal resistance split so the slow magnet node is not
        // underestimated after a quick reboot following sustained playback, starting right
        // at soft_limit_c (100% of headroom) rather than below it.
        let r_sum = (self.r_coil + self.r_magnet).max(1e-6);
        let mag_frac = (self.r_magnet / r_sum).clamp(0.35, 0.85);
        let coil_frac = (1.0 - mag_frac).max(0.15);
        (coil_frac * headroom, mag_frac * headroom)
    }

    pub(crate) fn within_limits(&self) -> bool {
        self.coil_temp_c().is_finite() && self.coil_temp_c() < self.hard_limit_c
            && self.magnet_temp_c().is_finite() && self.magnet_temp_c() < self.hard_limit_c
    }

    pub fn state(&self) -> DriverThermalState {
        self.state
    }

    #[inline]
    pub fn coil_temp_c(&self) -> f64 {
        self.ambient_c
            + self.state.dt_coil_c
            + self.state.dt_magnet_c
            + self.state.closed_loop_bias_c
    }

    #[inline]
    pub fn magnet_temp_c(&self) -> f64 {
        self.ambient_c + self.state.dt_magnet_c + self.state.closed_loop_bias_c
    }

    #[inline]
    pub fn max_sustainable_power_w(&self) -> f64 {
        // Regulate steady-state coil temperature conservatively toward soft_limit_c
        // (with hard_limit_c as absolute ceiling), matching macOS LSM sustained regulation.
        let steady_target = self.soft_limit_c;
        let headroom_c = (steady_target - self.magnet_temp_c()).max(0.0);
        headroom_c / self.r_coil
    }

    /// Conservative flat open-loop electrical power (W) from post-limiter output PCM block.
    #[cfg(test)]
    #[inline]
    pub fn open_loop_power_w(&self, output_pcm: &[f32]) -> f64 {
        if output_pcm.is_empty() {
            return 0.0;
        }
        let mut sum_sq = 0.0_f64;
        for &s in output_pcm {
            let x = if s.is_finite() { s as f64 } else { 0.0 };
            sum_sq += x * x;
        }
        let mean_sq = sum_sq / (output_pcm.len() as f64);
        let v_rms_sq = mean_sq * self.volts_full_scale * self.volts_full_scale;
        v_rms_sq / self.r_min_ohms
    }

    /// Advance the 2-node thermal model over a block of duration `dt_s` given
    /// modeled open-loop electrical power `p_open_w`, optional commanded RMS voltage
    /// `cmd_v_rms_v`, and optional closed-loop V/I capture.
    pub fn update_block_with_power(
        &mut self,
        dt_s: f64,
        p_open_w: f64,
        vi_sense: Option<(&[f32], &[f32])>,
    ) {
        self.update_block_with_power_and_vcmd(dt_s, p_open_w, None, vi_sense);
    }

    pub fn update_block_with_power_and_vcmd(
        &mut self,
        dt_s: f64,
        p_open_w: f64,
        cmd_v_rms_v: Option<f64>,
        vi_sense: Option<(&[f32], &[f32])>,
    ) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }

        let p_open = if p_open_w.is_finite() && p_open_w > 0.0 {
            p_open_w
        } else {
            0.0
        };
        let mut p_eff = p_open;
        self.last_measured_r = None;
        self.vi_fallback_active = false;

        if self.sense_mode == SenseMode::ClosedLoop {
            match vi_sense {
                Some((vs, is)) if !vs.is_empty() && vs.len() == is.len() => {
                    let mut sum_vi = 0.0_f64;
                    let mut sum_vv = 0.0_f64;
                    let mut sum_ii = 0.0_f64;
                    let mut sum_vv_lp = 0.0_f64;
                    let mut sum_ii_lp = 0.0_f64;
                    let mut sum_vi_lp = 0.0_f64;
                    let mut valid = true;

                    for (&v, &i) in vs.iter().zip(is.iter()) {
                        if !v.is_finite() || !i.is_finite() {
                            valid = false;
                            break;
                        }
                        let vf = v as f64;
                        let if_ = i as f64;
                        sum_vi += vf * if_;
                        sum_vv += vf * vf;
                        sum_ii += if_ * if_;

                        // Low-frequency (<100 Hz) V/I band avoids back-EMF bias around f0 (~521 Hz).
                        let v_lp = self.v_lpf.step(vf);
                        let i_lp = self.i_lpf.step(if_);
                        sum_vv_lp += v_lp * v_lp;
                        sum_ii_lp += i_lp * i_lp;
                        sum_vi_lp += v_lp * i_lp;
                    }

                    if valid {
                        let n = vs.len() as f64;
                        let p_meas = (sum_vi / n).max(0.0);
                        let i_lp_rms = (sum_ii_lp / n).sqrt();
                        let denom_coh_lp = sum_vv_lp * sum_ii_lp;
                        let coh_sq_lp = if denom_coh_lp > 1e-18 {
                            (sum_vi_lp * sum_vi_lp) / denom_coh_lp
                        } else {
                            0.0
                        };
                        let denom_coh_bb = sum_vv * sum_ii;
                        let coh_sq_bb = if denom_coh_bb > 1e-18 {
                            (sum_vi * sum_vi) / denom_coh_bb
                        } else {
                            0.0
                        };

                        let v_rms = (sum_vv / n).sqrt();
                        if let Some(v_cmd) = cmd_v_rms_v
                            && v_cmd.is_finite()
                            && v_cmd >= 0.0
                        {
                            self.cmd_v_hist[self.cmd_v_hist_idx] = v_cmd * self.output_gain;
                            self.cmd_v_hist_idx =
                                (self.cmd_v_hist_idx + 1) % self.cmd_v_hist.len();
                            if self.cmd_v_hist_len < self.cmd_v_hist.len() {
                                self.cmd_v_hist_len += 1;
                            }
                        }
                        // Sanity-check sensed voltage against the recent DMA pipeline window
                        // of commanded PCM voltages (absorbs 1..4 period playback->sense skew
                        // on transients while still catching scaled/mismatched V-sense).
                        let v_scale_plausible = if self.cmd_v_hist_len > 0 {
                            let slice = &self.cmd_v_hist[..self.cmd_v_hist_len];
                            let v_min = slice.iter().copied().fold(f64::INFINITY, f64::min);
                            let v_max = slice.iter().copied().fold(0.0_f64, f64::max);
                            if v_max > 0.25 {
                                v_rms >= 0.80 * v_min && v_rms <= 1.25 * v_max
                            } else {
                                true
                            }
                        } else {
                            true
                        };

                        let lf_valid = v_scale_plausible
                            && i_lp_rms >= MIN_IMPEDANCE_I_RMS_A
                            && sum_vi_lp > 0.0
                            && coh_sq_lp >= MIN_VI_COHERENCE_SQ;

                        // C7/C9 fix: NEVER let a broken/skewed/HF-only V/I sensor undercut open-loop
                        // power p_open. Only allow p_meas < p_open when BOTH low-frequency V/I
                        // resistance calibration (lf_valid) AND broadband coherence are proven;
                        // otherwise conservatively take max(p_open, p_meas).
                        let bb_power_trusted = lf_valid
                            && coh_sq_bb >= 0.70
                            && p_meas >= 0.45 * p_open
                            && sum_vi > 0.0;

                        if lf_valid {
                            self.vi_dropout_s = 0.0;
                            p_eff = if bb_power_trusted {
                                p_meas
                            } else {
                                p_open.max(p_meas)
                            };

                            let r_meas_raw = sum_vi_lp / sum_ii_lp;
                            // Factory `spts` R_cal already includes lead/sense resistance
                            // (verified by clean-room LSM SysID scan); only subtract R_par
                            // when uncalibrated nominal R_dc is used.
                            let r_eff = if self.calibrated {
                                r_meas_raw.max(0.1)
                            } else {
                                (r_meas_raw - self.parasitic_r).max(0.1)
                            };
                            let t_meas = self.t_ref_c
                                + (r_eff / self.r_ref_ohms - 1.0) / self.alpha_at_tref;
                            if t_meas.is_finite() && (-20.0..=250.0).contains(&t_meas) {
                                self.last_measured_r = Some(r_eff);
                                let err = t_meas - self.coil_temp_c();
                                let tau_fast = if err > 0.0 { 0.20 } else { 0.80 };
                                let alpha_fast = 1.0 - (-dt_s / tau_fast).exp();
                                let alpha_bias = 1.0 - (-dt_s / 1.5).exp();
                                // C7 fix: floor dt_coil_c against open-loop dt_coil_open_c - 5 C so
                                // a drifted/cold V/I sensor can never erase real open-loop heating.
                                let coil_floor = (self.dt_coil_open_c - 5.0).max(0.0);
                                self.state.dt_coil_c =
                                    (self.state.dt_coil_c + alpha_fast * err).max(coil_floor);
                                // H5 fix: tightly bound negative bias to -5 °C so a V/I offset
                                // or dropout can never mask +45 °C of real heating.
                                self.state.closed_loop_bias_c =
                                    (self.state.closed_loop_bias_c + alpha_bias * err)
                                        .clamp(-5.0, 80.0);
                            }
                        } else {
                            self.vi_fallback_active = true;
                            self.vi_dropout_s += dt_s;
                            // H5/C7 fix: snap negative bias to 0 and restore open-loop coil floor.
                            if self.state.closed_loop_bias_c < 0.0 {
                                self.state.closed_loop_bias_c = 0.0;
                            }
                            if self.state.dt_coil_c < self.dt_coil_open_c {
                                self.state.dt_coil_c = self.dt_coil_open_c;
                            }
                            if self.state.dt_magnet_c < self.dt_magnet_open_c {
                                self.state.dt_magnet_c = self.dt_magnet_open_c;
                            }
                            p_eff = p_open.max(p_meas);
                        }
                    } else {
                        self.vi_fallback_active = true;
                        self.vi_dropout_s += dt_s;
                        self.v_lpf.reset();
                        self.i_lpf.reset();
                        if self.state.closed_loop_bias_c < 0.0 {
                            self.state.closed_loop_bias_c = 0.0;
                        }
                        if self.state.dt_coil_c < self.dt_coil_open_c {
                            self.state.dt_coil_c = self.dt_coil_open_c;
                        }
                        if self.state.dt_magnet_c < self.dt_magnet_open_c {
                            self.state.dt_magnet_c = self.dt_magnet_open_c;
                        }
                        p_eff = p_open;
                    }
                }
                _ => {
                    self.vi_fallback_active = true;
                    self.vi_dropout_s += dt_s;
                    if self.state.closed_loop_bias_c < 0.0 {
                        self.state.closed_loop_bias_c = 0.0;
                    }
                    if self.state.dt_coil_c < self.dt_coil_open_c {
                        self.state.dt_coil_c = self.dt_coil_open_c;
                    }
                    if self.state.dt_magnet_c < self.dt_magnet_open_c {
                        self.state.dt_magnet_c = self.dt_magnet_open_c;
                    }
                    p_eff = p_open;
                }
            }
        }

        // For the attenuated J715 output, physical feedback may increase
        // the estimate. Never credit the reduction against modeled heating.
        if self.output_gain < 1.0 {
            p_eff = p_eff.max(p_open);
            self.state.dt_coil_c = self.state.dt_coil_c.max(self.dt_coil_open_c);
            self.state.dt_magnet_c = self.state.dt_magnet_c.max(self.dt_magnet_open_c);
            self.state.closed_loop_bias_c = self.state.closed_loop_bias_c.max(0.0);
        }
        let a_coil = (-dt_s / self.tau_coil).exp();
        let a_mag = (-dt_s / self.tau_magnet).exp();
        self.dt_coil_open_c =
            a_coil * self.dt_coil_open_c + (1.0 - a_coil) * self.r_coil * p_open;
        self.dt_magnet_open_c =
            a_mag * self.dt_magnet_open_c + (1.0 - a_mag) * self.r_magnet * p_open;
        let coil_floor = (self.dt_coil_open_c - 5.0).max(0.0);
        let mag_floor = (self.dt_magnet_open_c - 5.0).max(0.0);
        self.state.dt_coil_c =
            (a_coil * self.state.dt_coil_c + (1.0 - a_coil) * self.r_coil * p_eff).max(coil_floor);
        self.state.dt_magnet_c =
            (a_mag * self.state.dt_magnet_c + (1.0 - a_mag) * self.r_magnet * p_eff).max(mag_floor);
    }

    /// Convenience wrapper for tests calling with raw PCM directly.
    #[cfg(test)]
    pub fn update_block(
        &mut self,
        dt_s: f64,
        output_pcm: &[f32],
        vi_sense: Option<(&[f32], &[f32])>,
    ) {
        let p_open = self.open_loop_power_w(output_pcm);
        self.update_block_with_power(dt_s, p_open, vi_sense);
    }

    /// Predictive target linear thermal gain in `[0.0, 1.0]` for an upcoming block of `dt_s`.
    ///
    /// Matches macOS LSM's `SoftLimit` onset (`0.000 dB` below `soft_limit_c`), regulates
    /// steady-state temperature conservatively at `soft_limit_c` (never looser than macOS
    /// on sustained woofer/tweeter torture), and strictly prevents end-of-block overshoot
    /// past `hard_limit_c` even under instantaneous full-scale tweeter surges.
    pub fn target_gain(&self, proposed_input_power_w: f64, dt_s: f64) -> f64 {
        if !proposed_input_power_w.is_finite() || !dt_s.is_finite() {
            return 0.0;
        }
        let t_now = self.coil_temp_c();
        if !t_now.is_finite() || t_now >= self.hard_limit_c {
            return 0.0;
        }
        let dt = dt_s.max(1e-4);
        let a_coil = (-dt / self.tau_coil).exp();
        let a_mag = (-dt / self.tau_magnet).exp();
        let gain_per_w = (1.0 - a_coil) * self.r_coil + (1.0 - a_mag) * self.r_magnet;
        let t_base_next = self.ambient_c
            + self.state.closed_loop_bias_c
            + a_coil * self.state.dt_coil_c
            + a_mag * self.state.dt_magnet_c;
        let t_pred_next = t_base_next + gain_per_w * proposed_input_power_w;

        // 100% transparent below soft_limit_c (matches macOS LSM: 0.000 dB on real loud music).
        if t_now <= self.soft_limit_c && t_pred_next <= self.soft_limit_c {
            return 1.0;
        }

        // Above soft_limit_c: smooth transition from transient headroom toward steady soft_limit_c
        // regulation, while guaranteeing T_next <= hard_limit_c - 1 °C on every block.
        let t_eff = t_now.max(t_pred_next);
        let span = (self.hard_limit_c - self.soft_limit_c).max(1.0);
        let frac = ((t_eff - self.soft_limit_c) / span).clamp(0.0, 1.0);

        // Predictive hard ceiling prevents any single-block surge from breaching hard_limit_c.
        let t_hard_ceil = (self.hard_limit_c - 1.0).max(self.soft_limit_c);
        let p_block_hard = ((t_hard_ceil - t_base_next).max(0.0)) / gain_per_w.max(1e-9);

        // Steady-state power ceiling holds coil right around soft_limit_c + small transient headroom.
        let knee_span = self.headroom_c.min(0.4 * span);
        let t_reg_target = self.soft_limit_c + knee_span * (1.0 - frac);
        let p_block_reg = ((t_reg_target - t_base_next).max(0.0)) / gain_per_w.max(1e-9);
        let p_steady = self.max_sustainable_power_w();

        // Blend smoothly at onset (frac near 0), then tightly enforce steady soft_limit_c ceiling.
        let p_allow = p_block_hard
            .min(p_block_reg.max(p_steady))
            .min(p_steady + (1.0 - frac).powi(2) * p_block_hard);

        if proposed_input_power_w > 1e-9 {
            (p_allow / proposed_input_power_w).max(0.0).sqrt().min(1.0)
        } else {
            1.0
        }
    }

    pub fn telemetry(&self) -> ThermalTelemetry {
        ThermalTelemetry {
            #[cfg(test)]
            temp_coil_c: self.coil_temp_c(),
            #[cfg(test)]
            temp_magnet_c: self.magnet_temp_c(),
            last_measured_r_ohms: self.last_measured_r,
            vi_fallback_active: self.vi_fallback_active,
        }
    }
}
