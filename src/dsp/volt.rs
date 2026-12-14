// SPDX-License-Identifier: GPL-2.0-or-later
//! Stage `06_AUVolumeTaper` (`volt`) — Bit-exact (0 ULP) piecewise-linear dB volume
//! curve with `vDSP_vgen` ramp and 1-pole 3-tier vectorized TDF-II gain smoother.
//!
//! Pure safe Rust (zero `unsafe`), zero RT heap allocations in `process()`.

use crate::config::VolumeTaperConfig;
use crate::primitives::apple_libm::expf;
use crate::primitives::vdsp_vec::vgen;

const DEFAULT_SCRATCH_FRAMES: usize = 4096;
const LN10_OVER_20: f32 = (std::f64::consts::LN_10 / 20.0) as f32;

/// Bit-exact macOS `06_AUVolumeTaper` (`volt`) processor.
#[derive(Debug, Clone)]
pub struct Stage06VolumeTaper {
    curve_db: Vec<f64>,
    // Enabled only on the digest-checked J715 SGv2 program path.
    hal_min_db: Option<f64>,
    r: f32,
    b: f32,
    h: [f32; 8],
    c1: [f32; 8],
    g_cur: Option<f32>,
    g_state: Option<f32>,
    z1: f32,
    block_idx: u64,
    ramp_buf: Vec<f32>,
    gain_buf: Vec<f32>,
}

impl Stage06VolumeTaper {
    /// Constructs a bit-exact `06_AUVolumeTaper` processor from `VolumeTaperConfig`.
    pub fn new(cfg: &VolumeTaperConfig, _n_ch: usize, sr: f64) -> Self {
        let r = expf((-1.0 / (sr / 600.0)) as f32);
        let b = (1.0f64 - (r as f64)) as f32;

        // Precompute 1-pole 3-tier TDF-II tables in f64 from f32 (b, r), cast to f32.
        let rd = r as f64;
        let bd = b as f64;
        let mut h = [0.0f32; 8];
        let mut c1 = [0.0f32; 8];
        let mut z1d = 0.0f64;
        for (i, hi) in h.iter_mut().enumerate() {
            let xi = if i == 0 { 1.0 } else { 0.0 };
            let out = bd * xi + z1d;
            z1d = rd * out;
            *hi = out as f32;
        }
        let mut c1d = 1.0f64;
        c1[0] = 1.0f32;
        for c1i in c1.iter_mut().skip(1) {
            c1d *= rd;
            *c1i = c1d as f32;
        }

        Self {
            curve_db: cfg.curve_db.clone(),
            hal_min_db: None,
            r,
            b,
            h,
            c1,
            g_cur: None,
            g_state: None,
            z1: 0.0,
            block_idx: 0,
            ramp_buf: vec![0.0; DEFAULT_SCRATCH_FRAMES],
            gain_buf: vec![0.0; DEFAULT_SCRATCH_FRAMES],
        }
    }

    // Gravity inserts STANDARD_TAPER_DB for the joined pair of mvol
    // gains. Its endpoints match this device's HAL configuration, but
    // interpolation between the saved knots does not implement that law.
    #[cfg(any(test, feature = "sgv2-voicing"))]
    pub(super) fn select_j715_hal(&mut self) -> bool {
        if self.hal_min_db.is_some()
            || self.block_idx != 0
            || self.curve_db.len() != 17
            || self.curve_db[0] != -63.5
            || self.curve_db[16] != 0.
            || !self.curve_db.windows(2).all(|p| p[0] < p[1])
        {
            return false;
        }
        self.hal_min_db = Some(self.curve_db[0]);
        true
    }

    /// Evaluate the active volume law for downstream stages.
    pub fn gain_db(&self, mvsc: f64) -> f64 {
        if let Some(min_db) = self.hal_min_db {
            return min_db + (-min_db) * mvsc.clamp(0., 1.).sqrt();
        }
        if self.curve_db.is_empty() {
            return 0.0;
        }
        if self.curve_db.len() == 1 {
            return self.curve_db[0];
        }
        let n = self.curve_db.len() - 1;
        let scaled = mvsc.clamp(0.0, 1.0) * (n as f64);
        let idx = (scaled.floor() as usize).min(n - 1);
        let frac = scaled - (idx as f64);
        self.curve_db[idx] + frac * (self.curve_db[idx + 1] - self.curve_db[idx])
    }

    fn eval_curve_gain_f32(&self, mvsc: f64) -> f32 {
        if self.hal_min_db.is_some() {
            return expf((self.gain_db(mvsc) as f32) * LN10_OVER_20);
        }
        if self.curve_db.is_empty() {
            return 1.0f32;
        }
        if self.curve_db.len() == 1 {
            let db_f32 = self.curve_db[0] as f32;
            return expf(db_f32 * LN10_OVER_20);
        }
        let n = self.curve_db.len() - 1;
        let v = mvsc.clamp(0.0, 1.0) as f32;
        let scaled = v * (n as f32);
        let idx = (scaled.floor() as isize).clamp(0, (n - 1) as isize) as usize;
        let frac = scaled - (idx as f32);
        let c0 = self.curve_db[idx] as f32;
        let c1 = self.curve_db[idx + 1] as f32;
        let db_f32 = frac.mul_add(c1 - c0, c0);
        expf(db_f32 * LN10_OVER_20)
    }

    fn needs_smoothing(&self, g_target: f32) -> bool {
        if self.block_idx == 0 || self.g_cur != Some(g_target) {
            return true;
        }
        let Some(y_last) = self.g_state else {
            return true;
        };
        if g_target > 0.0 && y_last > 0.0 {
            (20.0 * ((y_last as f64) / (g_target as f64)).log10()).abs() >= 0.01
        } else {
            ((y_last as f64) - (g_target as f64)).abs() > 1e-6
        }
    }

    fn smooth_block(&mut self, g_start: f32, g_end: f32, n: usize) {
        if n > self.ramp_buf.len() {
            self.ramp_buf.resize(n, 0.0);
            self.gain_buf.resize(n, 0.0);
        }
        let ramp = &mut self.ramp_buf[..n];
        if n <= 1 {
            ramp.fill(g_start);
        } else if g_start == g_end {
            ramp.fill(g_end);
        } else {
            vgen(g_start, g_end, ramp);
        }

        let r = self.r;
        let b = self.b;
        let h = &self.h;
        let c1 = &self.c1;
        let out = &mut self.gain_buf[..n];
        let mut z1 = self.z1;
        let mut i = 0usize;

        // 8-wide tier
        while i + 8 <= n {
            let x0 = ramp[i];
            let x1 = ramp[i + 1];
            let x2 = ramp[i + 2];
            let x3 = ramp[i + 3];
            let x4 = ramp[i + 4];
            let x5 = ramp[i + 5];
            let x6 = ramp[i + 6];
            let x7 = ramp[i + 7];

            out[i] = c1[0].mul_add(z1, h[0] * x0);
            out[i + 1] = c1[1].mul_add(z1, h[0].mul_add(x1, h[1] * x0));
            out[i + 2] = c1[2].mul_add(z1, h[0].mul_add(x2, h[1].mul_add(x1, h[2] * x0)));
            out[i + 3] = c1[3].mul_add(
                z1,
                h[0].mul_add(x3, h[1].mul_add(x2, h[2].mul_add(x1, h[3] * x0))),
            );

            let a4 = c1[4].mul_add(
                z1,
                h[1].mul_add(x3, h[2].mul_add(x2, h[3].mul_add(x1, h[4] * x0))),
            );
            let b4 = h[0] * x4;
            out[i + 4] = a4 + b4;

            let a5 = c1[5].mul_add(
                z1,
                h[2].mul_add(x3, h[3].mul_add(x2, h[4].mul_add(x1, h[5] * x0))),
            );
            let b5 = h[0].mul_add(x5, h[1] * x4);
            out[i + 5] = a5 + b5;

            let a6 = c1[6].mul_add(
                z1,
                h[3].mul_add(x3, h[4].mul_add(x2, h[5].mul_add(x1, h[6] * x0))),
            );
            let b6 = h[0].mul_add(x6, h[1].mul_add(x5, h[2] * x4));
            out[i + 6] = a6 + b6;

            let a7 = c1[7].mul_add(
                z1,
                h[4].mul_add(x3, h[5].mul_add(x2, h[6].mul_add(x1, h[7] * x0))),
            );
            let b7 = h[0].mul_add(x7, h[1].mul_add(x6, h[2].mul_add(x5, h[3] * x4)));
            out[i + 7] = a7 + b7;

            z1 = r * out[i + 7];
            i += 8;
        }

        // 4-wide tier
        while i + 4 <= n {
            let x0 = ramp[i];
            let x1 = ramp[i + 1];
            let x2 = ramp[i + 2];
            let x3 = ramp[i + 3];

            out[i] = c1[0].mul_add(z1, h[0] * x0);
            out[i + 1] = c1[1].mul_add(z1, h[0].mul_add(x1, h[1] * x0));
            out[i + 2] = c1[2].mul_add(z1, h[0].mul_add(x2, h[1].mul_add(x1, h[2] * x0)));
            out[i + 3] = c1[3].mul_add(
                z1,
                h[0].mul_add(x3, h[1].mul_add(x2, h[2].mul_add(x1, h[3] * x0))),
            );

            z1 = r * out[i + 3];
            i += 4;
        }

        // Scalar tail
        while i < n {
            let y = b.mul_add(ramp[i], z1);
            z1 = r * y;
            out[i] = y;
            i += 1;
        }

        self.z1 = z1;
        if n > 0 {
            self.g_state = Some(out[n - 1]);
        }
    }

    /// Processes planar channels in-place for one audio block at volume `mvsc` in `[0, 1]`,
    /// returning the interpolated taper dB (`f64`) for downstream stages.
    pub fn process(&mut self, channels: &mut [&mut [f32]], mvsc: f64) -> f64 {
        let g_db = self.gain_db(mvsc);
        if channels.is_empty() {
            return g_db;
        }
        let n = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        if n == 0 {
            return g_db;
        }

        let g_target = self.eval_curve_gain_f32(mvsc);
        let g_prev = match self.g_cur {
            Some(g) => g,
            None => {
                self.g_cur = Some(g_target);
                self.g_state = Some(g_target);
                self.z1 = self.r * g_target;
                g_target
            }
        };

        if self.needs_smoothing(g_target) {
            self.smooth_block(g_prev, g_target, n);
            self.g_cur = Some(g_target);
            let gains = &self.gain_buf[..n];
            for ch in channels.iter_mut() {
                for (s, &gk) in ch[..n].iter_mut().zip(gains.iter()) {
                    *s *= gk;
                }
            }
        } else {
            self.g_state = Some(g_target);
            self.z1 = self.r * g_target;
            for ch in channels.iter_mut() {
                for s in ch[..n].iter_mut() {
                    *s *= g_target;
                }
            }
        }

        self.block_idx = self.block_idx.saturating_add(1);
        g_db
    }
}

#[cfg(test)]
mod hal_tests {
    use super::*;

    fn ramp() -> VolumeTaperConfig {
        VolumeTaperConfig {
            curve_db: (0..=16).map(|i| -63.5 * (1. - i as f64 / 16.)).collect(),
        }
    }

    #[test]
    fn device_law_is_opt_in_and_applied_once() {
        let mut stage = Stage06VolumeTaper::new(&ramp(), 2, 48000.);
        assert_eq!(stage.gain_db(0.25), -47.625);
        assert!(stage.select_j715_hal());
        assert!(!stage.select_j715_hal());
        for i in 0..=256 {
            let x = i as f64 / 256.;
            let expected = -63.5 * (1. - x.sqrt());
            assert!((stage.gain_db(x) - expected).abs() < 1e-12);
            assert!((stage.eval_curve_gain_f32(x) as f64 - 10f64.powf(expected / 20.)).abs() < 1e-6);
        }
        let mut stereo = [[0.125f32; 512]; 2];
        let db = stage.process(&mut stereo.each_mut().map(|row| &mut row[..]), 0.25);
        assert_eq!(db, -31.75);
        for sample in stereo.into_iter().flatten() {
            assert!((sample as f64 - 0.125 * 10f64.powf(db / 20.)).abs() < 1e-6);
        }
    }

    #[test]
    fn refuse_wrong_or_active_taper() {
        for bad in 0..6 {
            let mut cfg = ramp();
            match bad {
                0 => cfg.curve_db[0] -= 1.,
                1 => cfg.curve_db[16] += 0.1,
                2 => cfg.curve_db[5] = f64::NAN,
                3 => cfg.curve_db.swap(3, 4),
                4 => cfg.curve_db.truncate(16),
                _ => (),
            }
            let mut stage = Stage06VolumeTaper::new(&cfg, 2, 48000.);
            if bad == 5 {
                stage.process(&mut [&mut [0.1; 16]], 0.2);
            }
            assert!(!stage.select_j715_hal());
        }
    }
}
