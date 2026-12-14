// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact pure-Rust `AUToneMeister` (`tmst`) engine backing
//! `03_Tone1`, `05_Tone2`, and `08_Tone3` (plus all 13 fleet filter types).
//!
//! Architecture (matching macOS `AUToneMeister` to 0 ULP):
//! 1. Optional scalar input gain (`expf(input_gain_db * ln(10)/20)`).
//! 2. All active static slots FIRST in strict slot order inside one multi-channel
//!    `BiquadmSetup` (`vDSP_biquadm`). When there are no dynamic slots and
//!    `n_sec > 0`, `phase_flip_mask` is folded into section 0 `[b0, b1, b2]` so
//!    zero samples preserve their `+0.0f` sign bit.
//! 3. All active dynamic slots (`DynamicPeaking`, `DynamicLowShelf`,
//!    `DynamicHighShelf`) AFTER static slots in strict slot order:
//!    - `DynamicPeaking` (type 15): parallel `BP(f0, Q)` (`BiquadmSetup`) with
//!      mono `L + R` BP sidechain (`SetCoefficientsSingle` float32 coeffs),
//!      block-RMS (`svesq` + `vdbcon`) + FMA 1-pole AR (`enable_ar = true`) or
//!      full-rate 2+2 RBJ allpass Hilbert (`alpha = sin(w0)*sinh(0.5/0.37f)`,
//!      `0.5*fh` / `2.0*fh`) + 16-sample ZOH hop (`enable_ar = false`), 44-knot
//!      `[-100, 0] dB` float32 Cubic B-Spline LUT (`Af..Df` FMA Horner), and
//!      20 Hz RBJ `Q = 0.707` 3-tier float32 TDF-II linear-gain smoother.
//!    - `DynamicLowShelf` (type 17): mono `L + R` `LP2(f0)` (`SetCoefficientsSingle`)
//!      sidechain + 2+2 RBJ allpass Hilbert at `sqrt(20 * f0)` (16-sample ZOH hop),
//!      44-knot float32 Cubic B-Spline LUT, 20 Hz RBJ smoother, per-block `meanv`
//!      pole target `fp = f0 * (1 / mean(G))`, `kp = tan(2*pi*fp/fs)`, 32-sample
//!      chunked 961-sample quadratic output crossfade, and float32 TDF-II LP1.
//!    - `DynamicHighShelf` (type 18): fleet dynamic high-shelf support.
//! 4. Optional `output_gain_db` and remaining `phase_flip_mask` scaling.
//! 5. Post-slot 1921-sample (`0..=1920`, `40 ms` at `48 kHz`) 32-sample chunked
//!    quadratic startup crossfade (`vramp`/`vsq`/`vmul`/`vadd`) on all non-taper
//!    banks: full-block-aligned unmorphed base -> `mvsc`-morphed bank when
//!    `has_morph && mvsc > 0`, or self-crossfade otherwise.

use std::f64::consts::PI as PID;

use crate::config::{ToneBankConfig, ToneFilterType, ToneSlotConfig};
use crate::primitives::vdsp_biquadm::BiquadmSetup;
use crate::primitives::{apple_libm, vdsp_conv, vdsp_vec};

/// Maximum per-call frame count processed without chunking (zero RT heap allocations).
const MAX_SCRATCH: usize = 2048;
/// Default `AUToneMeister` `MaxAllowedFilterOrder` (param 5).
const DEFAULT_MAX_ORDER: i32 = 10;
/// Default `AUToneMeister` `AlgorithmVersion` (param 12).
const DEFAULT_ALG_VER: i32 = 1;
/// Exact `1 / sqrt(2)` (`0.7071067811865476`).
const INV_SQRT2: f64 = f64::from_bits(0x3fe6_a09e_667f_3bce);
/// Single-precision `1 / sqrt(2)` for mono Hilbert detector scaling.
const INV_SQRT2_F32: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// Exact `(float)(log(10.0) / 20.0)` (`0x3debc607`).
const LN10_DIV_20: f32 = (std::f64::consts::LN_10 / 20.0) as f32;
/// Exact `(float)(log(10.0) / 40.0)`.
const LN10_DIV_40: f32 = (std::f64::consts::LN_10 / 40.0) as f32;
/// Portable exact macOS ARM64 `cosf(atan2f(0.0f, -1.0f) * 0.5f)` (`0x33a22169`).
const COS_HALF_ATAN2_NEG: f32 = f32::from_bits(0x33a2_2169);
/// Portable exact macOS ARM64 `sinf(atan2f(0.0f, -1.0f) * 0.5f)` (`1.0f32`).
const SIN_HALF_ATAN2_NEG: f32 = 1.0f32;

#[inline]
fn is_dynamic_type(ft: ToneFilterType) -> bool {
    matches!(
        ft,
        ToneFilterType::DynamicPeaking
            | ToneFilterType::DynamicLowShelf
            | ToneFilterType::DynamicHighShelf
    )
}

#[inline]
fn gain_db_to_f32(db: f64) -> f32 {
    let dbf = db as f32;
    if dbf != 0.0f32 {
        apple_libm::expf(dbf * LN10_DIV_20)
    } else {
        1.0f32
    }
}

// =========================================================================
// 1. Static biquad coefficient designers (AUToneMeister + fleet filter types)
// =========================================================================

#[derive(Clone, Copy, Debug)]
struct Cpx {
    re: f32,
    im: f32,
}

#[inline]
fn blt_cpx(s: Cpx) -> Cpx {
    let nr = 1.0f32 + s.re;
    let ni = s.im;
    let dr = 1.0f32 - s.re;
    let di = -s.im;
    let d2 = dr.mul_add(dr, di * di);
    let inv = 1.0f32 / d2;
    Cpx {
        re: nr.mul_add(dr, ni * di) * inv,
        im: ni.mul_add(dr, -(nr * di)) * inv,
    }
}

#[inline]
fn blt_real_a1(w: f32) -> f32 {
    let z = blt_cpx(Cpx { re: -w, im: 0.0f32 });
    -z.re
}

#[derive(Clone, Copy, Debug)]
struct BiquadSec {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadSec {
    #[inline]
    const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }

    #[inline]
    const fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self { b0, b1, b2, a1, a2 }
    }

    #[inline]
    fn from_unnorm(b: [f64; 3], a: [f64; 3]) -> Self {
        let a0 = if a[0].abs() > 1e-15 { a[0] } else { 1.0 };
        Self {
            b0: b[0] / a0,
            b1: b[1] / a0,
            b2: b[2] / a0,
            a1: a[1] / a0,
            a2: a[2] / a0,
        }
    }
}

/// Type 9 (`ScalarGain`): `[expf(g * ln(10)/20), 0, 0, 0, 0]`.
fn design_gain(gain_db: f32, dst: &mut Vec<BiquadSec>) {
    let g = apple_libm::expf(gain_db * LN10_DIV_20);
    dst.push(BiquadSec::new(g as f64, 0.0, 0.0, 0.0, 0.0));
}

/// Types 3 & 4 (`LowPass` / `HighPass`): Proakis/Mitra FMA Butterworth + 1st-order `cot`.
fn design_butterworth(f0: f32, order: i32, is_hp: bool, fs: f64, dst: &mut Vec<BiquadSec>) {
    let order = order.clamp(1, 20);
    let n_pairs = order / 2;
    let w0 = (2.0 * PID * (f0 as f64) / fs) as f32;
    let cw = apple_libm::cosf(w0);
    let sw = apple_libm::sinf(w0);

    for k in 0..n_pairs {
        let sp = (((2 * k + 1) as f64) * PID / (2.0 * (order as f64))).sin() as f32;
        let a2 = (-sp).mul_add(sw, 1.0f32) / sp.mul_add(sw, 1.0f32);
        let a1 = -(1.0f32 + a2) * cw;
        let mut b0 = ((1.0f32 + a2) + a1) * 0.25f32;
        let b1 = if is_hp {
            let gain = ((1.0f32 - a1) + a2) / (4.0f32 * b0);
            b0 *= gain;
            -2.0f32 * b0
        } else {
            2.0f32 * b0
        };
        dst.push(BiquadSec::new(
            b0 as f64, b1 as f64, b0 as f64, a1 as f64, a2 as f64,
        ));
    }

    if (order & 1) != 0 {
        let cot_w = (1.0 / ((w0 as f64) * 0.5).tan()) as f32;
        let a1 = (1.0f32 - cot_w) / (1.0f32 + cot_w);
        let mut b0 = 1.0f32 / (2.0f32 / (1.0f32 + a1));
        let b1 = if is_hp {
            let gain = (1.0f32 - a1) / (2.0f32 * b0);
            b0 *= gain;
            -b0
        } else {
            b0
        };
        dst.push(BiquadSec::new(b0 as f64, b1 as f64, 0.0, a1 as f64, 0.0));
    }
}

/// Type 1 (`Peaking`): 0-ULP normalized analog prototype + complex-polar `sqrt` poles +
/// float32 complex-division `|H_a(fs/6)|`, `|H_a(fs/3)|` + 3-point double matching +
/// exact double-precision cut inversion `1 / H_boost`.
fn design_peaking(
    f0: f32,
    q: f32,
    gain_db: f32,
    alg_ver: i32,
    fs: f32,
    dst: &mut Vec<BiquadSec>,
) {
    if !q.is_finite() || q <= 0.0f32 || !f0.is_finite() || f0 <= 0.0f32 || !gain_db.is_finite() {
        dst.push(BiquadSec::identity());
        return;
    }
    let inv = gain_db < 0.0f32;
    let g_lin = apple_libm::expf(gain_db * LN10_DIV_20);
    let a_lin = apple_libm::expf(gain_db * LN10_DIV_40);
    let (a1_a, b1_a) = if alg_ver == 0 {
        let qp = if inv { q / g_lin } else { q * g_lin };
        let a1_a = 1.0f32 / qp;
        let b1_a = if inv { a1_a / g_lin } else { g_lin / qp };
        (a1_a, b1_a)
    } else {
        let qp = q * a_lin;
        if inv {
            let a1_a = g_lin / qp;
            let b1_a = a1_a / g_lin;
            (a1_a, b1_a)
        } else {
            let b1_a = g_lin / qp;
            let a1_a = 1.0f32 / qp;
            (a1_a, b1_a)
        }
    };
    let w0 = (2.0 * PID * (f0 as f64) / (fs as f64)) as f32;

    let hb = 0.5f32 * a1_a;
    let hb2 = hb * hb;
    let disc_p = hb2 - 1.0f32;
    let (sdr, sdi) = if disc_p >= 0.0f32 {
        (disc_p.sqrt(), 0.0f32)
    } else {
        let r = (-disc_p).sqrt();
        (r * COS_HALF_ATAN2_NEG, r * SIN_HALF_ATAN2_NEG)
    };
    let z1r = w0 * (-hb + sdr);
    let z1i = w0 * sdi;
    let z2r = w0 * (-hb - sdr);
    let z2i = w0 * (-sdi);
    let a1f = if disc_p >= 0.0f32 {
        -(apple_libm::expf(z1r) + apple_libm::expf(z2r))
    } else {
        let p1r = apple_libm::expf(z1r) * apple_libm::cosf(z1i);
        let p2r = apple_libm::expf(z2r) * apple_libm::cosf(z2i);
        -(p1r + p2r)
    };
    let a2f = apple_libm::expf(z1r + z2r);

    let mut hs = [0.0f32; 2];
    for (m, h_out) in hs.iter_mut().enumerate() {
        let r = (if m == 0 { fs / 6.0f32 } else { fs / 3.0f32 }) / f0;
        let r2 = r * r;
        let dd = 1.0f32 - r2;
        let nn = b1_a * r;
        let nd = a1_a * r;
        let nd2 = nd * nd;
        let den2 = dd.mul_add(dd, nd2);
        let invd = 1.0f32 / den2;
        let nn_nd = nn * nd;
        let zr = dd.mul_add(dd, nn_nd) * invd;
        let nnd = nn * dd;
        let zi = (-dd).mul_add(nd, nnd) * invd;
        let zr2 = zr * zr;
        *h_out = zi.mul_add(zi, zr2).sqrt();
    }

    const S32D: f64 = 0.866_025_403_784_438_6;
    let a1 = a1f as f64;
    let a2 = a2f as f64;
    let r1 = (1.0 + 0.5 * a1) - 0.5 * a2;
    let i1 = S32D * (a1 + a2);
    let a1_sq = r1 * r1 + i1 * i1;
    let r2 = (1.0 - 0.5 * a1) - 0.5 * a2;
    let i2 = S32D * (a1 - a2);
    let a2_sq = r2 * r2 + i2 * i2;
    let m1 = (a1_sq * (hs[0] as f64)) * (hs[0] as f64);
    let m2 = (a2_sq * (hs[1] as f64)) * (hs[1] as f64);
    let s0 = (1.0 + a1) + a2;
    let rad1 = (s0 * s0 + 2.0 * (m2 - m1)) as f32;
    let b1f = 0.5f32 * ((s0 as f32) - (if rad1 > 0.0f32 { rad1 } else { 0.0f32 }).sqrt());
    let w = s0 - (b1f as f64);
    let t = s0 + (b1f as f64);
    let disc = 3.0 * (4.0 * m1 - t * t);
    let b2f = (((3.0 * w) as f32) - ((if disc > 0.0 { disc } else { 0.0 }) as f32).sqrt()) / 6.0f32;
    let b0d = w - (b2f as f64);

    if !b0d.is_finite() || b0d == 0.0 {
        dst.push(BiquadSec::identity());
        return;
    }

    if inv {
        dst.push(BiquadSec::new(
            1.0 / b0d,
            a1 / b0d,
            a2 / b0d,
            (b1f as f64) / b0d,
            (b2f as f64) / b0d,
        ));
    } else {
        dst.push(BiquadSec::new(
            (b0d as f32) as f64,
            b1f as f64,
            b2f as f64,
            a1,
            a2,
        ));
    }
}

/// Type 2 (`FirstOrderShelf`) & Type 0 (`BandShelf` edges): Unified 0-ULP Continuous-Order
/// Butterworth Shelf (`blt_cpx` + `blt_real_a1` + remainder-last).
fn design_cont_shelf(
    f_a: f32,
    f_b: f32,
    gain_db: f32,
    max_order: i32,
    fs: f64,
    dst: &mut Vec<BiquadSec>,
) {
    if gain_db == 0.0f32 {
        return;
    }
    let is_hs = f_a > f_b;
    let mut f_hi = if is_hs { f_a as f64 } else { f_b as f64 };
    let f_lo = if is_hs { f_b as f64 } else { f_a as f64 };
    if f_hi <= f_lo {
        f_hi = f_lo * 1.0001;
    }

    let mut n_ord = (gain_db as f64).abs() / (3.0 * (f_hi.ln() - f_lo.ln()) / 2.0_f64.ln());
    if n_ord < 1.0 {
        n_ord = 1.0;
    }
    if n_ord > (max_order as f64) {
        n_ord = max_order as f64;
    }

    let wcd = (PID * (f_lo * f_hi).sqrt() / fs).tan();
    let gd = 10.0_f64.powf((gain_db as f64) / 20.0);
    let start_cnt = dst.len();

    if n_ord <= 1.0 + 1e-12 {
        let ad = gd.sqrt();
        let wcf = wcd as f32;
        let (wz, wp) = if is_hs {
            ((wcd / ad) as f32, (wcd * ad) as f32)
        } else {
            let af = ad as f32;
            (wcf * af, wcf * (1.0f32 / af))
        };
        let z1 = blt_real_a1(wz);
        let a1 = blt_real_a1(wp);
        let h_nyq = (1.0f32 - z1) / (1.0f32 - a1);
        let mut b0 = 1.0f32 / h_nyq;
        let mut b1 = z1 / h_nyq;
        if is_hs {
            let gf = gd as f32;
            b0 *= gf;
            b1 *= gf;
        }
        dst.push(BiquadSec::new(b0 as f64, b1 as f64, 0.0, a1 as f64, 0.0));
        let pwc = blt_real_a1(wcf);
        dst.push(BiquadSec::new(1.0, pwc as f64, 0.0, pwc as f64, 0.0));
        return;
    }

    let m_lo = n_ord.floor() as i32;
    let m_hi = n_ord.ceil() as i32;
    let frac = n_ord - (m_lo as f64);
    let n_pairs = m_hi / 2;
    let rem = n_ord - 2.0 * (n_pairs as f64);

    let ad_p = gd.powf(1.0 / (2.0 * n_ord));
    for k in 0..n_pairs {
        let mut th_lo = if m_lo > 0 {
            PID * ((m_lo - 2 * k - 1) as f64) / (2.0 * (m_lo as f64))
        } else {
            0.0
        };
        if th_lo < 0.0 {
            th_lo = 0.0;
        }
        let mut th_hi = PID * ((m_hi - 2 * k - 1) as f64) / (2.0 * (m_hi as f64));
        if th_hi < 0.0 {
            th_hi = 0.0;
        }
        let th = th_lo + frac * (th_hi - th_lo);
        let wzd = if is_hs { wcd / ad_p } else { wcd * ad_p };
        let wpd = if is_hs { wcd * ad_p } else { wcd / ad_p };
        let sz = Cpx {
            re: (-wzd * th.cos()) as f32,
            im: (wzd * th.sin()) as f32,
        };
        let sp = Cpx {
            re: (-wpd * th.cos()) as f32,
            im: (wpd * th.sin()) as f32,
        };
        let zz = blt_cpx(sz);
        let zp = blt_cpx(sp);
        let z1 = -2.0f32 * zz.re;
        let z2 = zz.re.mul_add(zz.re, zz.im * zz.im);
        let a1 = -2.0f32 * zp.re;
        let a2 = zp.re.mul_add(zp.re, zp.im * zp.im);
        let h_nyq = ((1.0f32 - z1) + z2) / ((1.0f32 - a1) + a2);
        let b0 = 1.0f32 / h_nyq;
        let b1 = z1 / h_nyq;
        let b2 = z2 / h_nyq;
        dst.push(BiquadSec::new(
            b0 as f64, b1 as f64, b2 as f64, a1 as f64, a2 as f64,
        ));
    }

    let ad_r = gd.powf(rem / (2.0 * n_ord));
    let wcf = wcd as f32;
    let (mut wz_r, mut wp_r) = if is_hs {
        ((wcd / ad_r) as f32, (wcd * ad_r) as f32)
    } else {
        ((wcd * ad_r) as f32, (wcd / ad_r) as f32)
    };
    if rem.abs() < 1e-12 {
        wz_r = wcf;
        wp_r = wcf;
    }
    let z1 = blt_real_a1(wz_r);
    let a1 = blt_real_a1(wp_r);
    let h_nyq = (1.0f32 - z1) / (1.0f32 - a1);
    let b0 = 1.0f32 / h_nyq;
    let b1 = z1 / h_nyq;
    dst.push(BiquadSec::new(b0 as f64, b1 as f64, 0.0, a1 as f64, 0.0));

    if is_hs && dst.len() > start_cnt {
        let gf = gd as f32;
        dst[start_cnt].b0 = ((dst[start_cnt].b0 as f32) * gf) as f64;
        dst[start_cnt].b1 = ((dst[start_cnt].b1 as f32) * gf) as f64;
        dst[start_cnt].b2 = ((dst[start_cnt].b2 as f32) * gf) as f64;
    }
}

fn rbj_lowshelf_sec(f0: f64, q: f64, gain_db: f64, sr: f64) -> BiquadSec {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PID * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
    let b = [
        a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * c + two_sqrt_a_alpha),
        2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * c),
        a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * c - two_sqrt_a_alpha),
    ];
    let a = [
        (a_lin + 1.0) + (a_lin - 1.0) * c + two_sqrt_a_alpha,
        -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * c),
        (a_lin + 1.0) + (a_lin - 1.0) * c - two_sqrt_a_alpha,
    ];
    BiquadSec::from_unnorm(b, a)
}

fn rbj_highshelf_sec(f0: f64, q: f64, gain_db: f64, sr: f64) -> BiquadSec {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PID * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
    let b = [
        a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * c + two_sqrt_a_alpha),
        -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * c),
        a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * c - two_sqrt_a_alpha),
    ];
    let a = [
        (a_lin + 1.0) - (a_lin - 1.0) * c + two_sqrt_a_alpha,
        2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * c),
        (a_lin + 1.0) - (a_lin - 1.0) * c - two_sqrt_a_alpha,
    ];
    BiquadSec::from_unnorm(b, a)
}

fn first_order_highshelf_sec(fc: f64, gain_db: f64, sr: f64) -> BiquadSec {
    let f = fc.clamp(5.0, 0.49 * sr);
    let g = 10.0_f64.powf(gain_db / 20.0);
    let k = (PID * f / sr).tan();
    let sg = g.sqrt();
    BiquadSec::from_unnorm([g + sg * k, -g + sg * k, 0.0], [1.0 + sg * k, -1.0 + sg * k, 0.0])
}

fn resonant_hp2_sec(f0: f64, q: f64, sr: f64) -> BiquadSec {
    let f = f0.clamp(5.0, 0.49 * sr);
    let w0 = 2.0 * PID * f / sr;
    let c = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    BiquadSec::from_unnorm(
        [(1.0 + c) * 0.5, -(1.0 + c), (1.0 + c) * 0.5],
        [1.0 + alpha, -2.0 * c, 1.0 - alpha],
    )
}

// A J715 automation point moves the whole Butterworth shelf. The saved
// type-0 slot stores its first edge in the anchor, while the other points
// specify the geometric centre of the inner edges. Type 2 uses the first
// edge throughout. Keep the original edge ratios even across a wide glide.
#[derive(Clone, Copy, Debug)]
enum ShelfMotion {
    Band([f64; 4]),
    Single([f64; 2]),
}

impl ShelfMotion {
    fn reference(self) -> f64 {
        match self {
            Self::Band([_, b, c, _]) => (b * c).sqrt(),
            Self::Single([a, _]) => a,
        }
    }

    fn valid_at(self, hz: f64, sr: f64) -> bool {
        if !sr.is_finite() || !(0.0 < hz && hz < sr * 0.5) {
            return false;
        }
        let scale = hz / self.reference();
        let edge = |f: f64| (f * scale) as f32;
        let in_band = |f: f32| f > 0.0 && f64::from(f) < sr * 0.5;
        match self {
            Self::Band(edges) => {
                let [a, b, c, d] = edges.map(edge);
                in_band(a) && a < b && b < c && c < d && in_band(d)
            }
            Self::Single(edges) => {
                let [a, b] = edges.map(edge);
                in_band(a) && in_band(b) && a != b
            }
        }
    }

    fn design(self, hz: f32, db: f32, sr: f64, dst: &mut Vec<BiquadSec>) {
        dst.clear();
        let scale = f64::from(hz) / self.reference();
        let edge = |f: f64| (f * scale) as f32;
        match self {
            Self::Band(edges) => {
                let [a, b, c, d] = edges.map(edge);
                design_cont_shelf(a, b, -db, DEFAULT_MAX_ORDER, sr, dst);
                design_cont_shelf(c, d, db, DEFAULT_MAX_ORDER, sr, dst);
            }
            Self::Single([_, b]) => {
                design_cont_shelf(hz, edge(b), db, DEFAULT_MAX_ORDER, sr, dst);
            }
        }
    }
}

fn design_static_slot(
    slot: &ToneSlotConfig,
    f_hz: f32,
    g_db: f32,
    fs: f64,
    dst: &mut Vec<BiquadSec>,
) {
    dst.clear();
    match slot.filter_type {
        ToneFilterType::ScalarGain => design_gain(g_db, dst),
        ToneFilterType::HighPass => {
            let ord = (slot.order as f32).round() as i32;
            design_butterworth(f_hz, ord, true, fs, dst);
        }
        ToneFilterType::LowPass => {
            let ord = (slot.order as f32).round() as i32;
            design_butterworth(f_hz, ord, false, fs, dst);
        }
        ToneFilterType::Peaking => {
            design_peaking(f_hz, slot.q as f32, g_db, DEFAULT_ALG_VER, fs as f32, dst);
        }
        ToneFilterType::FirstOrderShelf => {
            if slot.q > 20.0 {
                design_cont_shelf(f_hz, slot.q as f32, g_db, DEFAULT_MAX_ORDER, fs, dst);
            } else {
                dst.push(first_order_highshelf_sec(f_hz as f64, g_db as f64, fs));
            }
        }
        ToneFilterType::BandShelf => {
            // Low edge (f0, f1, -g) FIRST, high edge (f2, f3, +g) SECOND
            let f0 = f_hz;
            let f1 = slot.q as f32;
            let f2 = slot.order as f32;
            let f3 = slot.threshold_db.unwrap_or(2000.0) as f32;
            design_cont_shelf(f0, f1, -g_db, DEFAULT_MAX_ORDER, fs, dst);
            design_cont_shelf(f2, f3, g_db, DEFAULT_MAX_ORDER, fs, dst);
        }
        ToneFilterType::LowShelf => {
            dst.push(rbj_lowshelf_sec(f_hz as f64, slot.q, g_db as f64, fs));
        }
        ToneFilterType::HighShelf => {
            dst.push(rbj_highshelf_sec(f_hz as f64, slot.q, g_db as f64, fs));
        }
        ToneFilterType::ResonantHighPass => {
            dst.push(resonant_hp2_sec(f_hz as f64, slot.q, fs));
        }
        ToneFilterType::Tilt => {
            let spread = 2.0_f64.powf(1.45 * slot.q.max(0.3));
            let mut s1 = first_order_highshelf_sec((f_hz as f64) / spread, g_db as f64, fs);
            let s2 = first_order_highshelf_sec((f_hz as f64) * spread, g_db as f64, fs);
            let sc = 10.0_f64.powf(-(g_db as f64) / 20.0);
            s1.b0 *= sc;
            s1.b1 *= sc;
            s1.b2 *= sc;
            dst.push(s1);
            dst.push(s2);
        }
        ToneFilterType::DynamicPeaking
        | ToneFilterType::DynamicLowShelf
        | ToneFilterType::DynamicHighShelf => {}
    }
}

/// Evaluate pure-float32 piecewise-linear dB gain / piecewise-log Hz frequency Aux morphing
/// matching `tone_apply_aux_morph` in `stage08_tone3.c` verbatim.
fn eval_slot_morph(slot: &ToneSlotConfig, morph_param: f64, _morph_from_taper_db: bool) -> (f32, f32) {
    let pts = &slot.morph_points;
    if pts.is_empty() {
        return (slot.freq_hz as f32, slot.gain_db as f32);
    }
    let v = morph_param as f32;
    let first = &pts[0];
    if v <= first.mvsc as f32 {
        return (first.freq_hz as f32, first.gain_db as f32);
    }
    let last = &pts[pts.len() - 1];
    if v >= last.mvsc as f32 {
        return (last.freq_hz as f32, last.gain_db as f32);
    }
    for w in pts.windows(2) {
        let a = w[0].mvsc as f32;
        let b = w[1].mvsc as f32;
        if v <= b {
            let t = if b > a { (v - a) / (b - a) } else { 0.0f32 };
            let g0 = w[0].gain_db as f32;
            let g1 = w[1].gain_db as f32;
            let f0 = w[0].freq_hz as f32;
            let f1 = w[1].freq_hz as f32;
            let g_out = g0 + t * (g1 - g0);
            let f_out = if f0 > 0.0f32 && f1 > 0.0f32 {
                f0 * apple_libm::expf(t * (f1 / f0).ln())
            } else {
                f0 + t * (f1 - f0)
            };
            return (f_out, g_out);
        }
    }
    (last.freq_hz as f32, last.gain_db as f32)
}

// =========================================================================
// 2. Dynamic DSP primitives (1:1 with stage08_tone3.c)
// =========================================================================

#[derive(Clone, Debug)]
struct DynBq {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl DynBq {
    fn new_hp2(fc: f64, q: f64, fs: f64) -> Self {
        let mut s = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        s.set_hp2(fc, q, fs);
        s
    }

    fn set_hp2(&mut self, fc: f64, q: f64, fs: f64) {
        let k = (PID * fc.clamp(5.0, 0.49 * fs) / fs).tan();
        let d = 1.0 + k / q + k * k;
        self.b0 = 1.0 / d;
        self.b1 = -2.0 * self.b0;
        self.b2 = self.b0;
        self.a1 = 2.0 * (k * k - 1.0) / d;
        self.a2 = (1.0 - k / q + k * k) / d;
    }

    fn set_first_order_hs(&mut self, fc: f64, gain_db: f64, fs: f64) {
        let sec = first_order_highshelf_sec(fc, gain_db, fs);
        self.b0 = sec.b0;
        self.b1 = sec.b1;
        self.b2 = sec.b2;
        self.a1 = sec.a1;
        self.a2 = sec.a2;
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Bilinear BP(f0, Q) coefficients `[b0, b1, b2, a1, a2]`.
fn bp_coeffs_bilinear(f0: f64, q: f64, fs: f64) -> [f64; 5] {
    let k = (PID * f0 / fs).tan();
    let d = 1.0 + k / q + k * k;
    let b0 = (k / q) / d;
    [
        b0,
        0.0,
        -b0,
        2.0 * (k * k - 1.0) / d,
        (1.0 - k / q + k * k) / d,
    ]
}

/// Bilinear Butterworth LP2(f0, 1/sqrt(2)) coefficients `[b0, b1, b2, a1, a2]`.
fn lp2_coeffs_bilinear(f0: f64, fs: f64) -> [f64; 5] {
    let q = INV_SQRT2;
    let k = (PID * f0 / fs).tan();
    let d = 1.0 + k / q + k * k;
    let b0 = (k * k) / d;
    [
        b0,
        2.0 * b0,
        b0,
        2.0 * (k * k - 1.0) / d,
        (1.0 - k / q + k * k) / d,
    ]
}

/// RBJ 2nd-order allpass with `alpha = sin(w0) * sinh(0.5 / Q_sinh)`.
fn ap2_coeffs_sinh(fc: f64, q_sinh: f64, fs: f64) -> [f64; 5] {
    let w0 = 2.0 * PID * fc / fs;
    let cw = w0.cos();
    let sw = w0.sin();
    let al = sw * (0.5 / q_sinh).sinh();
    let d = 1.0 + al;
    let b0 = (1.0 - al) / d;
    let b1 = -2.0 * cw / d;
    [b0, b1, 1.0, b1, b0]
}

/// 2-channel 2+2 RBJ allpass Hilbert quadrature coefficient table (`fA = 0.5*fh, fB = 2.0*fh`).
fn hilbert_ap2_coeffs(f_hilb: f64, fs: f64) -> [f64; 10] {
    let fh = f_hilb.clamp(5.0, 10_000.0);
    let q_sinh = 0.37f32 as f64;
    let ca = ap2_coeffs_sinh(0.5 * fh, q_sinh, fs);
    let cb = ap2_coeffs_sinh(2.0 * fh, q_sinh, fs);
    [
        ca[0], ca[1], ca[2], ca[3], ca[4], cb[0], cb[1], cb[2], cb[3], cb[4],
    ]
}

fn make_hilbert_ap2(f_hilb: f64, fs: f64) -> BiquadmSetup {
    let cab = hilbert_ap2_coeffs(f_hilb, fs);
    BiquadmSetup::new(&cab, 1, 2)
}

fn update_hilbert_ap2_f32(setup: &mut BiquadmSetup, f_hilb: f64, fs: f64) {
    let cab = hilbert_ap2_coeffs(f_hilb, fs);
    let cab_f32 = cab.map(|v| v as f32);
    setup.set_coefficients_f32(&cab_f32, 0, 0, 1, 2);
}

/// Precomputed float32 44-knot `[-100, 0] dB` uniform cubic B-spline LUT (`Af..Df`)
/// matching `build_dyn_bsp_coeffs` / `eval_dyn_bsp` in `stage08_tone3.c` to 0 ULP.
#[derive(Clone, Debug)]
struct DynBspLut {
    af: [f32; 44],
    bf: [f32; 44],
    cf: [f32; 44],
    df: [f32; 44],
}

impl DynBspLut {
    fn new(gain_db: f32, ratio: f32, thresh_db: f32, is_up: bool) -> Self {
        let mut c_knots = [0.0f32; 44];
        let mut l = -100.0f32;
        const ST: f32 = 100.0f32 / 43.0f32;
        let slope = if ratio > 0.0f32 {
            1.0f32 - 1.0f32 / ratio
        } else {
            0.0f32
        };
        let g_max = gain_db.abs();
        for ck in &mut c_knots {
            let mut gdb = 0.0f32;
            if is_up {
                if l < thresh_db {
                    let mut b = slope * (thresh_db - l);
                    if b > g_max {
                        b = g_max;
                    }
                    gdb = b;
                }
            } else if l > thresh_db {
                let mut cut = if ratio >= 10.0f32 {
                    l - thresh_db
                } else {
                    slope * (l - thresh_db)
                };
                if cut > g_max {
                    cut = g_max;
                }
                gdb = -cut;
            }
            *ck = apple_libm::expf(gdb * LN10_DIV_20);
            l += ST;
        }
        const INV6: f32 = 1.0f32 / 6.0f32;
        const TWO3: f32 = 2.0f32 / 3.0f32;
        let mut af = [0.0f32; 44];
        let mut bf = [0.0f32; 44];
        let mut cf = [0.0f32; 44];
        let mut df = [0.0f32; 44];
        for k in 0..44 {
            let c0 = c_knots[if k > 0 { k - 1 } else { 0 }];
            let c1 = c_knots[k];
            let c2 = c_knots[if k + 1 < 44 { k + 1 } else { 43 }];
            let c3 = c_knots[if k + 2 < 44 { k + 2 } else { 43 }];
            af[k] = INV6.mul_add(c3, (-0.5f32).mul_add(c2, 0.5f32.mul_add(c1, (-INV6) * c0)));
            bf[k] = 0.5f32.mul_add(c2, (-1.0f32).mul_add(c1, 0.5f32 * c0));
            cf[k] = 0.5f32.mul_add(c2, (-0.5f32) * c0);
            df[k] = INV6.mul_add(c2, INV6.mul_add(c0, TWO3 * c1));
        }
        Self { af, bf, cf, df }
    }

    #[inline(always)]
    fn eval(&self, lv: f32) -> f32 {
        let lv = if lv > -100.0f32 { lv } else { -100.0f32 };
        let p = ((lv + 100.0f32) * 0.43f32).clamp(0.0f32, 43.0f32);
        let ki = p.floor() as usize;
        let t = p - (ki as f32);
        self.af[ki]
            .mul_add(t, self.bf[ki])
            .mul_add(t, self.cf[ki])
            .mul_add(t, self.df[ki])
    }
}

/// Exact 20 Hz AUToneMeister linear-gain smoother:
/// RBJ type=13 LP2 (`alpha = sin(w0) * sinh(0.5 / 0.707)`) at `fc = 20.0 Hz, Q = 0.707`,
/// float32-truncated coeffs into 3-tier float32 TDF-II, initialized to exact unity
/// TDF-II steady state matching `dynbq3_init_smoother_20hz` / `dynbq3_process` to 0 ULP.
#[derive(Clone, Debug)]
struct DynBq3 {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    h: [f32; 8],
    c1: [f32; 8],
    c2: [f32; 8],
    z1: f32,
    z2: f32,
}

impl DynBq3 {
    fn init_smoother_20hz(fs: f64, init_val: f32) -> Self {
        let w0 = 2.0 * PID * 20.0 / fs;
        let cw = w0.cos();
        let sw = w0.sin();
        let al = sw * (0.5_f64 / 0.707_f64).sinh();
        let d = 1.0 + al;
        let b0d = (1.0 - cw) / (2.0 * d);
        let b1d = 2.0 * b0d;
        let b2d = b0d;
        let a1d = -2.0 * cw / d;
        let a2d = (1.0 - al) / d;
        let b0 = b0d as f32;
        let b1 = b1d as f32;
        let b2 = b2d as f32;
        let a1 = a1d as f32;
        let a2 = a2d as f32;

        let (bd0, bd1, bd2, ad1, ad2) = (b0 as f64, b1 as f64, b2 as f64, a1 as f64, a2 as f64);
        let mut h = [0.0f32; 8];
        let mut c1 = [0.0f32; 8];
        let mut c2 = [0.0f32; 8];

        let (mut z1d, mut z2d) = (0.0f64, 0.0f64);
        for (k, hk) in h.iter_mut().enumerate() {
            let x = if k == 0 { 1.0 } else { 0.0 };
            let y = bd0 * x + z1d;
            z1d = bd1 * x - ad1 * y + z2d;
            z2d = bd2 * x - ad2 * y;
            *hk = y as f32;
        }
        z1d = 1.0;
        z2d = 0.0;
        for c1k in &mut c1 {
            let y = z1d;
            z1d = -ad1 * y + z2d;
            z2d = -ad2 * y;
            *c1k = y as f32;
        }
        z1d = 0.0;
        z2d = 1.0;
        for c2k in &mut c2 {
            let y = z1d;
            z1d = -ad1 * y + z2d;
            z2d = -ad2 * y;
            *c2k = y as f32;
        }

        let z1 = ((init_val as f64) * (bd1 + bd2 - ad1 - ad2)) as f32;
        let z2 = ((init_val as f64) * (bd2 - ad2)) as f32;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            h,
            c1,
            c2,
            z1,
            z2,
        }
    }

    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        let n = input.len().min(out.len());
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let h = &self.h;
        let c1 = &self.c1;
        let c2 = &self.c2;
        let mut z1 = self.z1;
        let mut z2 = self.z2;
        let mut i = 0usize;

        while i + 8 <= n {
            let x = &input[i..i + 8];
            let y = &mut out[i..i + 8];
            for k in 0..4 {
                let mut acc = h[k] * x[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(x[j], acc);
                }
                y[k] = c2[k].mul_add(z2, c1[k].mul_add(z1, acc));
            }
            for k in 4..8 {
                let a_acc = c1[k].mul_add(
                    z1,
                    h[k - 3].mul_add(
                        x[3],
                        h[k - 2].mul_add(x[2], h[k - 1].mul_add(x[1], h[k] * x[0])),
                    ),
                );
                let mut b_acc = c2[k].mul_add(z2, h[k - 4] * x[4]);
                for j in 5..=k {
                    b_acc = h[k - j].mul_add(x[j], b_acc);
                }
                y[k] = a_acc + b_acc;
            }
            z1 = (-a1).mul_add(y[7], (-a2).mul_add(y[6], b1.mul_add(x[7], b2 * x[6])));
            z2 = (-a2).mul_add(y[7], b2 * x[7]);
            i += 8;
        }
        while i + 4 <= n {
            let x = &input[i..i + 4];
            let y = &mut out[i..i + 4];
            for k in 0..4 {
                let mut acc = h[k] * x[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(x[j], acc);
                }
                y[k] = c2[k].mul_add(z2, c1[k].mul_add(z1, acc));
            }
            z1 = (-a1).mul_add(y[3], (-a2).mul_add(y[2], b1.mul_add(x[3], b2 * x[2])));
            z2 = (-a2).mul_add(y[3], b2 * x[3]);
            i += 4;
        }
        while i < n {
            let xv = input[i];
            let yv = b0.mul_add(xv, z1);
            z1 = (-a1).mul_add(yv, b1.mul_add(xv, z2));
            z2 = b2.mul_add(xv, (-a2) * yv);
            out[i] = yv;
            i += 1;
        }
        self.z1 = z1;
        self.z2 = z2;
    }
}

/// Pick the two sidechain monitor channels for a dynamic slot.
/// For standard stereo (`n_ch >= 2`, `ch_mask & 3 == 3`) returns `(0, Some(1))` -> `L + R`.
fn pick_sidechain_channels(ch_mask: u32, n_ch: usize) -> (usize, Option<usize>) {
    let mut first = None;
    let mut second = None;
    for c in 0..n_ch.min(32) {
        if (ch_mask & (1u32 << c)) != 0 {
            if first.is_none() {
                first = Some(c);
            } else {
                second = Some(c);
                break;
            }
        }
    }
    match (first, second) {
        (Some(a), b) => (a, b),
        (None, _) => (0, if n_ch > 1 { Some(1) } else { None }),
    }
}

// =========================================================================
// 3. Per-slot dynamic processors (Type 15, Type 17, Type 18)
// =========================================================================

#[derive(Clone, Debug)]
struct DynScratch {
    sc_in: Vec<f32>,
    sc_out: Vec<f32>,
    ha_out: Vec<f32>,
    hb_out: Vec<f32>,
    gin: Vec<f32>,
    gout: Vec<f32>,
    au_out: Vec<Vec<f32>>,
}

impl DynScratch {
    fn new(has_dyn: bool, n_ch: usize) -> Self {
        if has_dyn {
            Self {
                sc_in: vec![0.0_f32; MAX_SCRATCH],
                sc_out: vec![0.0_f32; MAX_SCRATCH],
                ha_out: vec![0.0_f32; MAX_SCRATCH],
                hb_out: vec![0.0_f32; MAX_SCRATCH],
                gin: vec![0.0_f32; MAX_SCRATCH],
                gout: vec![0.0_f32; MAX_SCRATCH],
                au_out: (0..n_ch).map(|_| vec![0.0_f32; MAX_SCRATCH]).collect(),
            }
        } else {
            Self {
                sc_in: Vec::new(),
                sc_out: Vec::new(),
                ha_out: Vec::new(),
                hb_out: Vec::new(),
                gin: Vec::new(),
                gout: Vec::new(),
                au_out: Vec::new(),
            }
        }
    }
}

#[derive(Clone, Debug)]
struct DynPeakingState {
    slot_idx: usize,
    n_ch: usize,
    ch_mask: u32,
    sc0: usize,
    sc1: Option<usize>,
    f0: f32,
    q: f32,
    g_db_max: f32,
    ratio: f32,
    thresh_db: f32,
    att_ms: f32,
    rel_ms: f32,
    ar_en: bool,
    bp_sc: BiquadmSetup,
    bp_au: BiquadmSetup,
    ap_hb: Option<BiquadmSetup>,
    bsp: DynBspLut,
    lp_g: DynBq3,
    env: f32,
    cur_gt: f32,
    sample_pos: usize,
}

impl DynPeakingState {
    fn new(slot_idx: usize, cfg: &ToneSlotConfig, n_ch: usize, fs: f64) -> Self {
        let f0 = cfg.freq_hz as f32;
        let q = cfg.q as f32;
        let g_db_max = cfg.gain_db as f32;
        let ratio = cfg.order as f32;
        let thresh_db = cfg.threshold_db.unwrap_or(-20.0) as f32;
        let ar_en = cfg.enable_ar.unwrap_or(cfg.attack_ms.is_some());
        let att_ms = cfg.attack_ms.unwrap_or(0.0) as f32;
        let rel_ms = cfg.release_ms.unwrap_or(0.0) as f32;
        let (sc0, sc1) = pick_sidechain_channels(cfg.channel_mask, n_ch);

        let c_bp = bp_coeffs_bilinear(f0 as f64, q as f64, fs);
        // Match `vDSP_biquadm_SetCoefficientsSingle` on 1-ch sidechain `bp_sc`.
        let c_bp_sc = c_bp.map(|v| (v as f32) as f64);
        let au_ch = n_ch.max(1);
        let mut c_bp_all = Vec::with_capacity(au_ch * 5);
        for _ in 0..au_ch {
            c_bp_all.extend_from_slice(&c_bp);
        }

        Self {
            slot_idx,
            n_ch,
            ch_mask: cfg.channel_mask,
            sc0,
            sc1,
            f0,
            q,
            g_db_max,
            ratio,
            thresh_db,
            att_ms,
            rel_ms,
            ar_en,
            bp_sc: BiquadmSetup::new(&c_bp_sc, 1, 1),
            bp_au: BiquadmSetup::new(&c_bp_all, 1, au_ch),
            ap_hb: if ar_en {
                None
            } else {
                Some(make_hilbert_ap2(f0 as f64, fs))
            },
            bsp: DynBspLut::new(g_db_max, ratio, thresh_db, g_db_max > 0.0f32),
            lp_g: DynBq3::init_smoother_20hz(fs, 1.0f32),
            env: 0.0f32,
            cur_gt: 1.0f32,
            sample_pos: 0,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64, is_initial: bool) {
        self.f0 = f_hz;
        self.g_db_max = g_db;
        self.bsp = DynBspLut::new(g_db, self.ratio, self.thresh_db, g_db > 0.0f32);
        let c_bp = bp_coeffs_bilinear(f_hz as f64, self.q as f64, fs);
        let cf = c_bp.map(|v| v as f32);
        self.bp_sc.set_coefficients_f32(&cf, 0, 0, 1, 1);
        if is_initial && (self.n_ch & 1) != 0 {
            let au_ch = self.n_ch.max(1);
            let mut c_bp_all = Vec::with_capacity(au_ch * 5);
            for _ in 0..au_ch {
                c_bp_all.extend_from_slice(&c_bp);
            }
            self.bp_au = BiquadmSetup::new(&c_bp_all, 1, au_ch);
        } else {
            for c in 0..self.n_ch.max(1) {
                self.bp_au.set_coefficients_f32(&cf, 0, c, 1, 1);
            }
        }
        if let Some(ap_hb) = &mut self.ap_hb {
            update_hilbert_ap2_f32(ap_hb, f_hz as f64, fs);
        }
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        scratch: &mut DynScratch,
    ) {
        let n_ch = channels.len().min(self.n_ch).min(32);
        if n_ch == 0 || m == 0 {
            return;
        }
        if self.g_db_max == 0.0f32 {
            self.sample_pos += m;
            return;
        }

        match self.sc1 {
            Some(c1) => {
                vdsp_vec::vadd(&channels[self.sc0][..m], &channels[c1][..m], &mut scratch.sc_in[..m]);
            }
            None => {
                scratch.sc_in[..m].copy_from_slice(&channels[self.sc0][..m]);
            }
        }

        self.bp_sc.process(
            &[&scratch.sc_in[..m]],
            &mut [&mut scratch.sc_out[..m]],
            m,
        );

        let mut in_refs: [&[f32]; 32] = [&[]; 32];
        for c in 0..n_ch {
            in_refs[c] = &channels[c][..m];
        }
        let mut out_refs: [&mut [f32]; 32] = Default::default();
        let mut rest = &mut scratch.au_out[..n_ch];
        for slot in &mut out_refs[..n_ch] {
            let Some((first, tail)) = rest.split_first_mut() else {
                break;
            };
            *slot = &mut first[..m];
            rest = tail;
        }
        self.bp_au.process(&in_refs[..n_ch], &mut out_refs[..n_ch], m);

        if self.ar_en {
            let ss = vdsp_conv::svesq(&scratch.sc_out[..m]);
            let rms = if self.sc1.is_some() {
                (0.5f32 * ss / (m as f32)).sqrt()
            } else {
                (ss / (m as f32)).sqrt()
            };
            let dt = (m as f64) / fs;
            let a = if rms > self.env {
                if self.att_ms > 0.0f32 {
                    (-dt / ((self.att_ms as f64) * 1e-3)).exp() as f32
                } else {
                    0.0f32
                }
            } else if self.rel_ms > 0.0f32 {
                (-dt / ((self.rel_ms as f64) * 1e-3)).exp() as f32
            } else {
                0.0f32
            };
            self.env = (1.0f32 - a).mul_add(rms - self.env, self.env);
            let mut lv = [-100.0f32; 1];
            vdsp_vec::vdbcon(&[self.env], 1.0f32, &mut lv, true);
            self.cur_gt = self.bsp.eval(lv[0]);
            scratch.gin[..m].fill(self.cur_gt);
        } else {
            if let Some(ap_hb) = &mut self.ap_hb {
                ap_hb.process(
                    &[&scratch.sc_out[..m], &scratch.sc_out[..m]],
                    &mut [&mut scratch.ha_out[..m], &mut scratch.hb_out[..m]],
                    m,
                );
            }
            let scale = if self.sc1.is_some() {
                0.5f32
            } else {
                INV_SQRT2_F32
            };
            for k in 0..m {
                if ((self.sample_pos + k) & 15) == 0 {
                    let ha = scratch.ha_out[k];
                    let hb = scratch.hb_out[k];
                    let v = scale * hb.mul_add(hb, ha * ha).sqrt();
                    let mut lv = [-100.0f32; 1];
                    vdsp_vec::vdbcon(&[v], 1.0f32, &mut lv, true);
                    self.cur_gt = self.bsp.eval(lv[0]);
                }
                scratch.gin[k] = self.cur_gt;
            }
        }

        self.lp_g.process(&scratch.gin[..m], &mut scratch.gout[..m]);

        for (c, (ch_slice, au_slice)) in channels
            .iter_mut()
            .zip(scratch.au_out.iter())
            .enumerate()
            .take(n_ch)
        {
            if (self.ch_mask & (1u32 << c)) != 0 {
                let ch = &mut ch_slice[..m];
                let au = &au_slice[..m];
                let gout = &scratch.gout[..m];
                for k in 0..m {
                    let gm1 = gout[k] - 1.0f32;
                    ch[k] += gm1 * au[k];
                }
            }
        }
        self.sample_pos += m;
    }
}

#[derive(Clone, Debug)]
struct DynLowShelfState {
    slot_idx: usize,
    ch_mask: u32,
    sc0: usize,
    sc1: Option<usize>,
    f0: f32,
    g_db_max: f32,
    ratio: f32,
    thresh_db: f32,
    att_ms: f32,
    rel_ms: f32,
    ar_en: bool,
    f_b0o: f32,
    f_a1o: f32,
    f_b0n: f32,
    f_a1n: f32,
    z_old: Vec<f32>,
    z_new: Vec<f32>,
    f_sum: f32,
    s_cnt: i32,
    xfade_len: usize,
    ramp_len: usize,
    xf_pos: usize,
    xf_inc: f32,
    xf_cinc: f32,
    xf_v: [f32; 32],
    sc_lp: BiquadmSetup,
    ap_hb: Option<BiquadmSetup>,
    bsp: DynBspLut,
    lp_g: DynBq3,
    env: f32,
    cur_gt: f32,
    sample_pos: usize,
}

impl DynLowShelfState {
    fn new(slot_idx: usize, cfg: &ToneSlotConfig, n_ch: usize, fs: f64) -> Self {
        let f0 = cfg.freq_hz as f32;
        let g_db_max = cfg.gain_db as f32;
        let ratio = cfg.order as f32;
        let thresh_db = cfg.threshold_db.unwrap_or(-15.0) as f32;
        let ar_en = cfg.enable_ar.unwrap_or(cfg.attack_ms.is_some());
        let att_ms = cfg.attack_ms.unwrap_or(0.0) as f32;
        let rel_ms = cfg.release_ms.unwrap_or(0.0) as f32;
        let (sc0, sc1) = pick_sidechain_channels(cfg.channel_mask, n_ch);

        let xfade_len = (0.02 * fs).round() as usize + 1;
        let ramp_len = xfade_len.saturating_sub(1).max(1);
        let xf_inc = 1.0f32 / (ramp_len as f32);
        let xf_cinc = 32.0f32 * xf_inc;

        let c_lp = lp2_coeffs_bilinear(f0 as f64, fs);
        // Match `vDSP_biquadm_SetCoefficientsSingle` on 1-ch sidechain `sc_lp`.
        let c_lp_sc = c_lp.map(|v| (v as f32) as f64);

        Self {
            slot_idx,
            ch_mask: cfg.channel_mask,
            sc0,
            sc1,
            f0,
            g_db_max,
            ratio,
            thresh_db,
            att_ms,
            rel_ms,
            ar_en,
            f_b0o: 0.0f32,
            f_a1o: 0.0f32,
            f_b0n: 0.0f32,
            f_a1n: 0.0f32,
            z_old: vec![0.0_f32; n_ch],
            z_new: vec![0.0_f32; n_ch],
            f_sum: 0.0f32,
            s_cnt: 0,
            xfade_len,
            ramp_len,
            xf_pos: xfade_len,
            xf_inc,
            xf_cinc,
            xf_v: [0.0f32; 32],
            sc_lp: BiquadmSetup::new(&c_lp_sc, 1, 1),
            ap_hb: if ar_en {
                None
            } else {
                Some(make_hilbert_ap2((20.0 * (f0 as f64)).sqrt(), fs))
            },
            bsp: DynBspLut::new(g_db_max, ratio, thresh_db, true),
            lp_g: DynBq3::init_smoother_20hz(fs, 1.0f32),
            env: 0.0f32,
            cur_gt: 1.0f32,
            sample_pos: 0,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64, _is_initial: bool) {
        self.f0 = f_hz;
        self.g_db_max = g_db;
        self.bsp = DynBspLut::new(g_db, self.ratio, self.thresh_db, true);
        let c_lp = lp2_coeffs_bilinear(f_hz as f64, fs);
        let cf = c_lp.map(|v| v as f32);
        self.sc_lp.set_coefficients_f32(&cf, 0, 0, 1, 1);
        let fh = (20.0 * (f_hz as f64)).sqrt();
        if let Some(ap_hb) = &mut self.ap_hb {
            update_hilbert_ap2_f32(ap_hb, fh, fs);
        }
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        scratch: &mut DynScratch,
    ) {
        let n_ch = channels.len().min(self.z_old.len());
        if n_ch == 0 || m == 0 {
            return;
        }
        if self.g_db_max <= 0.0f32 {
            self.sample_pos += m;
            return;
        }

        match self.sc1 {
            Some(c1) => {
                vdsp_vec::vadd(&channels[self.sc0][..m], &channels[c1][..m], &mut scratch.sc_in[..m]);
            }
            None => {
                scratch.sc_in[..m].copy_from_slice(&channels[self.sc0][..m]);
            }
        }

        self.sc_lp.process(
            &[&scratch.sc_in[..m]],
            &mut [&mut scratch.sc_out[..m]],
            m,
        );

        if self.ar_en {
            let ss = vdsp_conv::svesq(&scratch.sc_out[..m]);
            let rms = if self.sc1.is_some() {
                (0.5f32 * ss / (m as f32)).sqrt()
            } else {
                (ss / (m as f32)).sqrt()
            };
            let dt = (m as f64) / fs;
            let a = if rms > self.env {
                if self.att_ms > 0.0f32 {
                    (-dt / ((self.att_ms as f64) * 1e-3)).exp() as f32
                } else {
                    0.0f32
                }
            } else if self.rel_ms > 0.0f32 {
                (-dt / ((self.rel_ms as f64) * 1e-3)).exp() as f32
            } else {
                0.0f32
            };
            self.env = (1.0f32 - a).mul_add(rms - self.env, self.env);
            let mut lv = [-100.0f32; 1];
            vdsp_vec::vdbcon(&[self.env], 1.0f32, &mut lv, true);
            self.cur_gt = self.bsp.eval(lv[0]);
            scratch.gin[..m].fill(self.cur_gt);
        } else {
            if let Some(ap_hb) = &mut self.ap_hb {
                ap_hb.process(
                    &[&scratch.sc_out[..m], &scratch.sc_out[..m]],
                    &mut [&mut scratch.ha_out[..m], &mut scratch.hb_out[..m]],
                    m,
                );
            }
            let scale = if self.sc1.is_some() {
                0.5f32
            } else {
                INV_SQRT2_F32
            };
            for k in 0..m {
                if ((self.sample_pos + k) & 15) == 0 {
                    let ha = scratch.ha_out[k];
                    let hb = scratch.hb_out[k];
                    let v = scale * hb.mul_add(hb, ha * ha).sqrt();
                    let mut lv = [-100.0f32; 1];
                    vdsp_vec::vdbcon(&[v], 1.0f32, &mut lv, true);
                    self.cur_gt = self.bsp.eval(lv[0]);
                }
                scratch.gin[k] = self.cur_gt;
            }
        }

        self.lp_g.process(&scratch.gin[..m], &mut scratch.gout[..m]);

        // Per-block meanv accumulator matching `vDSP_meanv(gout, 1, &mv, m)`.
        let mv = vdsp_vec::sve(&scratch.gout[..m]) / (m as f32);
        self.f_sum += mv;
        self.s_cnt += 1;

        // Launch a new 961-sample quadratic pole crossfade whenever the previous one finished.
        if self.xf_pos >= self.xfade_len {
            let mut gbf = self.f_sum / (self.s_cnt as f32);
            self.f_sum = 0.0f32;
            self.s_cnt = 0;
            if gbf < 1.0f32 {
                gbf = 1.0f32;
            }
            let fp = self.f0 * (1.0f32 / gbf);
            let mut kp = (2.0 * PID * (fp as f64) / fs).tan();
            if kp < 1e-5 {
                kp = 1e-5;
            }
            self.f_b0n = (kp / (1.0 + kp)) as f32;
            self.f_a1n = ((kp - 1.0) / (1.0 + kp)) as f32;
            if self.sample_pos == 0 {
                self.f_b0o = self.f_b0n;
                self.f_a1o = self.f_a1n;
            }
            self.z_new[..n_ch].copy_from_slice(&self.z_old[..n_ch]);
            self.xf_pos = 0;
            self.xf_v = init_vramp_32(self.xf_inc);
        }

        let mut k = 0usize;
        while k < m {
            if self.xf_pos < self.xfade_len {
                let lane = self.xf_pos & 31;
                let n = (32 - lane).min(m - k).min(self.xfade_len - self.xf_pos);
                let mut w = [0.0f32; 32];
                let mut omw = [0.0f32; 32];
                for j in 0..n {
                    let vj = self.xf_v[lane + j];
                    let wj = vj * vj;
                    w[j] = wj;
                    omw[j] = if self.xf_pos + j < self.ramp_len {
                        1.0f32 - wj
                    } else {
                        0.0f32
                    };
                }

                for (c, ch_slice) in channels.iter_mut().enumerate().take(n_ch) {
                    if (self.ch_mask & (1u32 << c)) == 0 {
                        continue;
                    }
                    let ch = &mut ch_slice[k..k + n];
                    let mut zo = self.z_old[c];
                    let mut zn = self.z_new[c];
                    for j in 0..n {
                        let x = ch[j];
                        let lp_o = self.f_b0o.mul_add(x, zo);
                        zo = (-self.f_a1o).mul_add(lp_o, self.f_b0o * x);
                        let lp_n = self.f_b0n.mul_add(x, zn);
                        zn = (-self.f_a1n).mul_add(lp_n, self.f_b0n * x);
                        let t1 = lp_o * omw[j];
                        let t2 = lp_n * w[j];
                        let ml = t1 + t2;
                        let gm1 = scratch.gout[k + j] - 1.0f32;
                        ch[j] = x + gm1 * ml;
                    }
                    self.z_old[c] = zo;
                    self.z_new[c] = zn;
                }

                self.xf_pos += n;
                k += n;
                if (self.xf_pos & 31) == 0 {
                    let cinc = self.xf_cinc;
                    for v in &mut self.xf_v {
                        *v += cinc;
                    }
                }
                if self.xf_pos >= self.xfade_len {
                    self.z_old[..n_ch].copy_from_slice(&self.z_new[..n_ch]);
                    self.f_b0o = self.f_b0n;
                    self.f_a1o = self.f_a1n;
                }
            } else {
                let gm1 = scratch.gout[k] - 1.0f32;
                for (c, ch_slice) in channels.iter_mut().enumerate().take(n_ch) {
                    if (self.ch_mask & (1u32 << c)) == 0 {
                        continue;
                    }
                    let x = ch_slice[k];
                    let y_o = self.f_b0o.mul_add(x, self.z_old[c]);
                    self.z_old[c] = (-self.f_a1o).mul_add(y_o, self.f_b0o * x);
                    ch_slice[k] = x + gm1 * y_o;
                }
                k += 1;
            }
        }
        self.sample_pos += m;
    }
}

#[derive(Clone, Debug)]
struct DynHighShelfState {
    slot_idx: usize,
    ch_mask: u32,
    sc0: usize,
    sc1: Option<usize>,
    f0: f64,
    ratio: f32,
    thresh_db: f32,
    att_ms: f32,
    rel_ms: f32,
    ar_en: bool,
    sc_hp: DynBq,
    ap_hb: Option<BiquadmSetup>,
    hs_ch: Vec<DynBq>,
    bsp: DynBspLut,
    lp_g: DynBq3,
    env: f32,
    cur_gt: f32,
    sample_pos: usize,
}

impl DynHighShelfState {
    fn new(slot_idx: usize, cfg: &ToneSlotConfig, n_ch: usize, fs: f64) -> Self {
        let f0 = (cfg.freq_hz as f32) as f64;
        let g_db_max = cfg.gain_db as f32;
        let ratio = cfg.order as f32;
        let thresh_db = cfg.threshold_db.unwrap_or(-20.0) as f32;
        let ar_en = cfg.enable_ar.unwrap_or(cfg.attack_ms.is_some());
        let att_ms = cfg.attack_ms.unwrap_or(0.0) as f32;
        let rel_ms = cfg.release_ms.unwrap_or(0.0) as f32;
        let (sc0, sc1) = pick_sidechain_channels(cfg.channel_mask, n_ch);
        let mut hs = DynBq::new_hp2(f0, INV_SQRT2, fs);
        hs.set_first_order_hs(f0, 0.0, fs);
        Self {
            slot_idx,
            ch_mask: cfg.channel_mask,
            sc0,
            sc1,
            f0,
            ratio,
            thresh_db,
            att_ms,
            rel_ms,
            ar_en,
            sc_hp: DynBq::new_hp2(f0, INV_SQRT2, fs),
            ap_hb: if ar_en {
                None
            } else {
                Some(make_hilbert_ap2(f0, fs))
            },
            hs_ch: vec![hs; n_ch],
            bsp: DynBspLut::new(g_db_max, ratio, thresh_db, g_db_max > 0.0f32),
            lp_g: DynBq3::init_smoother_20hz(fs, 1.0f32),
            env: 0.0f32,
            cur_gt: 1.0f32,
            sample_pos: 0,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64, _is_initial: bool) {
        self.f0 = f_hz as f64;
        self.bsp = DynBspLut::new(g_db, self.ratio, self.thresh_db, g_db > 0.0f32);
        self.sc_hp.set_hp2(self.f0, INV_SQRT2, fs);
        if let Some(ap_hb) = &mut self.ap_hb {
            update_hilbert_ap2_f32(ap_hb, self.f0, fs);
        }
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        scratch: &mut DynScratch,
    ) {
        let n_ch = channels.len().min(self.hs_ch.len());
        if n_ch == 0 || m == 0 {
            return;
        }

        for (k, sc_slot) in scratch.sc_out.iter_mut().enumerate().take(m) {
            let x_sc = match self.sc1 {
                Some(c1) => (channels[self.sc0][k] + channels[c1][k]) as f64,
                None => channels[self.sc0][k] as f64,
            };
            *sc_slot = self.sc_hp.step(x_sc) as f32;
        }

        if self.ar_en {
            let ss = vdsp_conv::svesq(&scratch.sc_out[..m]);
            let rms = if self.sc1.is_some() {
                (0.5f32 * ss / (m as f32)).sqrt()
            } else {
                (ss / (m as f32)).sqrt()
            };
            let dt = (m as f64) / fs;
            let a = if rms > self.env {
                if self.att_ms > 0.0f32 {
                    (-dt / ((self.att_ms as f64) * 1e-3)).exp() as f32
                } else {
                    0.0f32
                }
            } else if self.rel_ms > 0.0f32 {
                (-dt / ((self.rel_ms as f64) * 1e-3)).exp() as f32
            } else {
                0.0f32
            };
            self.env = (1.0f32 - a).mul_add(rms - self.env, self.env);
            let mut lv = [-100.0f32; 1];
            vdsp_vec::vdbcon(&[self.env], 1.0f32, &mut lv, true);
            self.cur_gt = self.bsp.eval(lv[0]);
            scratch.gin[..m].fill(self.cur_gt);
        } else {
            if let Some(ap_hb) = &mut self.ap_hb {
                ap_hb.process(
                    &[&scratch.sc_out[..m], &scratch.sc_out[..m]],
                    &mut [&mut scratch.ha_out[..m], &mut scratch.hb_out[..m]],
                    m,
                );
            }
            let scale = if self.sc1.is_some() {
                0.5f32
            } else {
                INV_SQRT2_F32
            };
            for k in 0..m {
                if ((self.sample_pos + k) & 15) == 0 {
                    let ha = scratch.ha_out[k];
                    let hb = scratch.hb_out[k];
                    let v = scale * hb.mul_add(hb, ha * ha).sqrt();
                    let mut lv = [-100.0f32; 1];
                    vdsp_vec::vdbcon(&[v], 1.0f32, &mut lv, true);
                    self.cur_gt = self.bsp.eval(lv[0]);
                }
                scratch.gin[k] = self.cur_gt;
            }
        }

        self.lp_g.process(&scratch.gin[..m], &mut scratch.gout[..m]);

        for (k, &g_k) in scratch.gout.iter().enumerate().take(m) {
            if (k & 15) == 0 {
                let g_db = 20.0 * (g_k as f64).max(1e-6).log10();
                for (c, hs) in self.hs_ch.iter_mut().enumerate().take(n_ch) {
                    if (self.ch_mask & (1u32 << c)) != 0 {
                        hs.set_first_order_hs(self.f0, g_db, fs);
                    }
                }
            }
            for (c, (ch_slice, hs)) in channels
                .iter_mut()
                .zip(self.hs_ch.iter_mut())
                .enumerate()
                .take(n_ch)
            {
                if (self.ch_mask & (1u32 << c)) != 0 {
                    let x = ch_slice[k] as f64;
                    ch_slice[k] = hs.step(x) as f32;
                }
            }
        }
        self.sample_pos += m;
    }
}

#[derive(Clone, Debug)]
enum DynSlot {
    Peaking(DynPeakingState),
    LowShelf(DynLowShelfState),
    HighShelf(DynHighShelfState),
}

impl DynSlot {
    fn slot_idx(&self) -> usize {
        match self {
            Self::Peaking(s) => s.slot_idx,
            Self::LowShelf(s) => s.slot_idx,
            Self::HighShelf(s) => s.slot_idx,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64, is_initial: bool) {
        match self {
            Self::Peaking(s) => s.apply_morph(f_hz, g_db, fs, is_initial),
            Self::LowShelf(s) => s.apply_morph(f_hz, g_db, fs, is_initial),
            Self::HighShelf(s) => s.apply_morph(f_hz, g_db, fs, is_initial),
        }
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        scratch: &mut DynScratch,
    ) {
        match self {
            Self::Peaking(s) => s.process(channels, m, fs, scratch),
            Self::LowShelf(s) => s.process(channels, m, fs, scratch),
            Self::HighShelf(s) => s.process(channels, m, fs, scratch),
        }
    }
}

// =========================================================================
// 4. ToneCore: one full AUToneMeister bank instance
// =========================================================================

/// Exact 32-element ramp matching macOS ARM64 `vDSP_vramp(&0.0f, &inc, v, 1, 32)`.
fn init_vramp_32(inc: f32) -> [f32; 32] {
    let mut v = [0.0f32; 32];
    vdsp_vec::vramp(0.0f32, inc, &mut v);
    v
}

#[derive(Clone, Debug)]
struct ToneCore {
    n_ch: usize,
    sr: f64,
    in_gain: f32,
    out_gain: f32,
    phase_flip_mask: u32,
    fold_phase_flip: bool,
    n_sec: usize,
    slot_caps: Vec<usize>,
    shelf_motion: Vec<Option<ShelfMotion>>,
    biquadm: Option<BiquadmSetup>,
    dyn_slots: Vec<DynSlot>,
    // Pre-allocated RT scratch (zero allocs in steady-state process())
    dyn_scratch: DynScratch,
    tmp_secs: Vec<BiquadSec>,
    ch_secs: Vec<Vec<BiquadSec>>,
    coeffs_f32: Vec<f32>,
}

impl ToneCore {
    fn new(
        slots: &[ToneSlotConfig],
        n_ch: usize,
        sr: f64,
        in_gain: f32,
        out_gain: f32,
        phase_flip_mask: u32,
    ) -> Self {
        let mut dyn_slots = Vec::new();
        for (idx, slot) in slots.iter().enumerate() {
            match slot.filter_type {
                ToneFilterType::DynamicPeaking => {
                    dyn_slots.push(DynSlot::Peaking(DynPeakingState::new(idx, slot, n_ch, sr)));
                }
                ToneFilterType::DynamicLowShelf => {
                    dyn_slots.push(DynSlot::LowShelf(DynLowShelfState::new(idx, slot, n_ch, sr)));
                }
                ToneFilterType::DynamicHighShelf => {
                    dyn_slots.push(DynSlot::HighShelf(DynHighShelfState::new(idx, slot, n_ch, sr)));
                }
                _ => {}
            }
        }

        // Compute worst-case static section count per slot across base, morph vertices,
        // and intermediate continuous-order shelf crossings (`f0 ≈ q` expands to
        // `DEFAULT_MAX_ORDER / 2 + 1` sections per shelf edge) so live coefficient updates
        // never truncate trailing slots or shift downstream biquad state registers.
        let mut tmp_secs = Vec::with_capacity(32);
        let mut ch_secs: Vec<Vec<BiquadSec>> = (0..n_ch).map(|_| Vec::with_capacity(64)).collect();
        let mut max_ch_cap = vec![0usize; n_ch];
        let mut slot_caps = vec![0usize; slots.len()];
        let max_cont_shelf_edge = (DEFAULT_MAX_ORDER / 2 + 1) as usize;

        for (slot_idx, slot) in slots.iter().enumerate() {
            if is_dynamic_type(slot.filter_type) {
                continue;
            }
            let mut slot_max = 0usize;
            design_static_slot(slot, slot.freq_hz as f32, slot.gain_db as f32, sr, &mut tmp_secs);
            slot_max = slot_max.max(tmp_secs.len());
            for pt in &slot.morph_points {
                design_static_slot(slot, pt.freq_hz as f32, pt.gain_db as f32, sr, &mut tmp_secs);
                slot_max = slot_max.max(tmp_secs.len());
            }
            if !slot.morph_points.is_empty() {
                match slot.filter_type {
                    ToneFilterType::FirstOrderShelf => {
                        slot_max = slot_max.max(max_cont_shelf_edge);
                    }
                    ToneFilterType::BandShelf => {
                        slot_max = slot_max.max(2 * max_cont_shelf_edge);
                    }
                    _ => {}
                }
            }
            slot_caps[slot_idx] = slot_max;
            for (c, cap) in max_ch_cap.iter_mut().enumerate().take(n_ch.min(32)) {
                if (slot.channel_mask & (1u32 << c)) != 0 {
                    *cap += slot_max;
                }
            }
        }

        // Build exact base f64 coefficient table (padding variable-order morphing shelf slots
        // to their reserved `slot_caps[slot_idx]` with identity sections).
        for (slot_idx, slot) in slots.iter().enumerate() {
            if is_dynamic_type(slot.filter_type) {
                continue;
            }
            design_static_slot(slot, slot.freq_hz as f32, slot.gain_db as f32, sr, &mut tmp_secs);
            let pad = slot_caps[slot_idx].saturating_sub(tmp_secs.len());
            for (c, secs) in ch_secs.iter_mut().enumerate().take(n_ch.min(32)) {
                if (slot.channel_mask & (1u32 << c)) != 0 {
                    secs.extend_from_slice(&tmp_secs);
                    secs.extend(std::iter::repeat_n(BiquadSec::identity(), pad));
                }
            }
        }

        let n_sec = max_ch_cap.iter().copied().max().unwrap_or(0);
        let fold_phase_flip = dyn_slots.is_empty() && n_sec > 0 && phase_flip_mask != 0;

        let biquadm = if n_sec > 0 && n_ch > 0 {
            let mut coeffs_f64 = vec![0.0_f64; n_sec * n_ch * 5];
            for s in 0..n_sec {
                for (c, ch_s) in ch_secs.iter().enumerate().take(n_ch) {
                    let base = (s * n_ch + c) * 5;
                    let sec = if s < ch_s.len() {
                        ch_s[s]
                    } else {
                        BiquadSec::identity()
                    };
                    coeffs_f64[base] = sec.b0;
                    coeffs_f64[base + 1] = sec.b1;
                    coeffs_f64[base + 2] = sec.b2;
                    coeffs_f64[base + 3] = sec.a1;
                    coeffs_f64[base + 4] = sec.a2;
                }
            }
            if fold_phase_flip {
                for c in 0..n_ch.min(32) {
                    if (phase_flip_mask & (1u32 << c)) != 0 {
                        let base = c * 5;
                        coeffs_f64[base] = -coeffs_f64[base];
                        coeffs_f64[base + 1] = -coeffs_f64[base + 1];
                        coeffs_f64[base + 2] = -coeffs_f64[base + 2];
                    }
                }
            }
            Some(BiquadmSetup::new(&coeffs_f64, n_sec, n_ch))
        } else {
            None
        };

        let has_dyn = !dyn_slots.is_empty();
        let coeffs_f32 = vec![0.0_f32; n_sec * n_ch * 5];

        Self {
            n_ch,
            sr,
            in_gain,
            out_gain,
            phase_flip_mask,
            fold_phase_flip,
            n_sec,
            slot_caps,
            shelf_motion: Vec::new(),
            biquadm,
            dyn_slots,
            dyn_scratch: DynScratch::new(has_dyn, n_ch),
            tmp_secs,
            ch_secs,
            coeffs_f32,
        }
    }

    /// Update all static & dynamic slot parameters for `morph_param` (zero heap allocations in steady state).
    fn update_morph(
        &mut self,
        slots: &[ToneSlotConfig],
        morph_param: f64,
        morph_from_taper_db: bool,
        is_initial: bool,
    ) {
        if self.n_sec > 0 {
            for ch in &mut self.ch_secs {
                ch.clear();
            }
            for (slot_idx, slot) in slots.iter().enumerate() {
                if is_dynamic_type(slot.filter_type) {
                    continue;
                }
                let (f_hz, g_db) = eval_slot_morph(slot, morph_param, morph_from_taper_db);
                if let Some(Some(shelf)) = self.shelf_motion.get(slot_idx) {
                    shelf.design(f_hz, g_db, self.sr, &mut self.tmp_secs);
                } else {
                    design_static_slot(slot, f_hz, g_db, self.sr, &mut self.tmp_secs);
                }
                let cap = self.slot_caps.get(slot_idx).copied().unwrap_or(self.tmp_secs.len());
                let take = self.tmp_secs.len().min(cap);
                let pad = cap.saturating_sub(take);
                for (c, secs) in self.ch_secs.iter_mut().enumerate().take(self.n_ch.min(32)) {
                    if (slot.channel_mask & (1u32 << c)) != 0 {
                        secs.extend_from_slice(&self.tmp_secs[..take]);
                        secs.extend(std::iter::repeat_n(BiquadSec::identity(), pad));
                    }
                }
            }
            for s in 0..self.n_sec {
                for c in 0..self.n_ch {
                    let base = (s * self.n_ch + c) * 5;
                    let sec = if s < self.ch_secs[c].len() {
                        self.ch_secs[c][s]
                    } else {
                        BiquadSec::identity()
                    };
                    self.coeffs_f32[base] = sec.b0 as f32;
                    self.coeffs_f32[base + 1] = sec.b1 as f32;
                    self.coeffs_f32[base + 2] = sec.b2 as f32;
                    self.coeffs_f32[base + 3] = sec.a1 as f32;
                    self.coeffs_f32[base + 4] = sec.a2 as f32;
                }
            }
            if self.fold_phase_flip {
                for c in 0..self.n_ch.min(32) {
                    if (self.phase_flip_mask & (1u32 << c)) != 0 {
                        let base = c * 5;
                        self.coeffs_f32[base] = -self.coeffs_f32[base];
                        self.coeffs_f32[base + 1] = -self.coeffs_f32[base + 1];
                        self.coeffs_f32[base + 2] = -self.coeffs_f32[base + 2];
                    }
                }
            }
            if let Some(bqm) = &mut self.biquadm {
                bqm.set_coefficients_f32(&self.coeffs_f32, 0, 0, self.n_sec, self.n_ch);
            }
        }

        for dyn_slot in &mut self.dyn_slots {
            let slot = &slots[dyn_slot.slot_idx()];
            if !slot.morph_points.is_empty() {
                let (f_hz, g_db) = eval_slot_morph(slot, morph_param, morph_from_taper_db);
                dyn_slot.apply_morph(f_hz, g_db, self.sr, is_initial);
            }
        }
    }

    /// Process a single block of `m <= MAX_SCRATCH` frames in-place across `channels`.
    fn process_block(&mut self, channels: &mut [&mut [f32]], m: usize) {
        let n_ch = channels.len().min(self.n_ch).min(32);
        if n_ch == 0 || m == 0 {
            return;
        }

        // Stage 0: scalar input gain
        if self.in_gain != 1.0f32 {
            let g = self.in_gain;
            for ch in channels[..n_ch].iter_mut() {
                for s in &mut ch[..m] {
                    *s *= g;
                }
            }
        }

        // Stage 1: All active static slots FIRST via multi-channel BiquadmSetup
        if let Some(bqm) = &mut self.biquadm {
            bqm.process_inplace(channels, m);
        }

        // Stage 2: All active dynamic slots AFTER static slots in strict slot order
        for dyn_slot in &mut self.dyn_slots {
            dyn_slot.process(channels, m, self.sr, &mut self.dyn_scratch);
        }

        // Stage 3: Output gain and (if not folded into section 0) phase flip
        for (c, ch) in channels[..n_ch].iter_mut().enumerate() {
            let flip = !self.fold_phase_flip && c < 32 && ((self.phase_flip_mask >> c) & 1) != 0;
            let scale = if flip { -self.out_gain } else { self.out_gain };
            if scale == -1.0f32 {
                for s in &mut ch[..m] {
                    *s = f32::from_bits(s.to_bits() ^ 0x8000_0000);
                }
            } else if scale != 1.0f32 {
                for s in &mut ch[..m] {
                    *s *= scale;
                }
            }
        }
    }
}

// =========================================================================
// 5. Public `ToneBank` API
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartupXfadeMode {
    Inactive,
    SelfInplace,
    TwoBank,
}

/// Clean-room bit-exact `AUToneMeister` multi-channel static + dynamic tone bank.
#[derive(Clone, Debug)]
pub struct ToneBank {
    n_ch: usize,
    selection_closed: bool,
    morph_from_taper_db: bool,
    has_morph: bool,
    has_active_dsp: bool,
    slots: Vec<ToneSlotConfig>,
    main_core: ToneCore,
    old_core: Option<ToneCore>,
    old_buf: Vec<Vec<f32>>,
    cur_morph: Option<f64>,
    xfade_mode: StartupXfadeMode,
    xfade_pos: usize,
    ramp_len: usize,
    ramp_cinc: f32,
    ramp_v: [f32; 32],
}

impl ToneBank {
    /// Construct a new `ToneBank` from `ToneBankConfig` for `n_ch` channels at `sr` Hz.
    pub fn new(cfg: &ToneBankConfig, n_ch: usize, sr: f64) -> Self {
        let mut slots = cfg.slots.clone();
        for s in &mut slots {
            s.morph_points.sort_by(|a, b| {
                a.mvsc
                    .partial_cmp(&b.mvsc)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let has_morph = slots.iter().any(|s| !s.morph_points.is_empty());
        let in_gain = gain_db_to_f32(cfg.input_gain_db);
        let out_gain = gain_db_to_f32(cfg.output_gain_db);

        let main_core = ToneCore::new(
            &slots,
            n_ch,
            sr,
            in_gain,
            out_gain,
            cfg.phase_flip_mask,
        );
        let (old_core, old_buf) = if has_morph && !cfg.morph_from_taper_db {
            (
                Some(ToneCore::new(
                    &slots,
                    n_ch,
                    sr,
                    in_gain,
                    out_gain,
                    cfg.phase_flip_mask,
                )),
                (0..n_ch).map(|_| vec![0.0_f32; MAX_SCRATCH]).collect(),
            )
        } else {
            (None, Vec::new())
        };

        let ramp_len = (0.04 * sr).round() as usize;
        let has_active_dsp = main_core.n_sec > 0 || !main_core.dyn_slots.is_empty();
        let (xfade_mode, ramp_cinc, ramp_v) =
            if ramp_len > 0 && has_active_dsp && !cfg.morph_from_taper_db {
                let inc = 1.0f32 / (ramp_len as f32);
                let mode = if has_morph {
                    // Decided on first `process()` once `mvsc` is known (`TwoBank` if `mvsc > 0`, else `SelfInplace`).
                    StartupXfadeMode::Inactive
                } else {
                    StartupXfadeMode::SelfInplace
                };
                (mode, 32.0f32 * inc, init_vramp_32(inc))
            } else {
                (StartupXfadeMode::Inactive, 0.0f32, [0.0f32; 32])
            };

        Self {
            n_ch,
            selection_closed: false,
            morph_from_taper_db: cfg.morph_from_taper_db,
            has_morph,
            has_active_dsp,
            slots,
            main_core,
            old_core,
            old_buf,
            cur_morph: None,
            xfade_mode,
            xfade_pos: 0,
            ramp_len,
            ramp_cinc,
            ramp_v,
        }
    }

    /// Select the J715 voicing law once, before any audio. Validate every
    /// point before changing the bank. Only the active core follows volume,
    /// and the startup crossfade still begins at the saved coefficients.
    pub(super) fn select_j715_shelves(&mut self) -> Option<usize> {
        if self.selection_closed {
            return None;
        }
        self.selection_closed = true;
        let mut plan = vec![None; self.slots.len()];
        let mut anchors = Vec::new();
        for (i, slot) in self.slots.iter().enumerate() {
            let points = &slot.morph_points;
            if points.is_empty() {
                continue;
            }
            let shelf = match slot.filter_type {
                ToneFilterType::BandShelf => {
                    ShelfMotion::Band([slot.freq_hz, slot.q, slot.order, slot.threshold_db?])
                }
                ToneFilterType::FirstOrderShelf => {
                    if !(slot.q.is_finite() && slot.q > 0.0) {
                        return None;
                    }
                    if slot.q <= 20.0 {
                        continue; // The ordinary, single-frequency high shelf.
                    }
                    ShelfMotion::Single([slot.freq_hz, slot.q])
                }
                _ => continue,
            };
            let mut matches = points.iter().enumerate().filter(|(_, p)| {
                p.freq_hz == slot.freq_hz && p.gain_db == slot.gain_db
            });
            let (anchor, _) = matches.next()?;
            if points.len() < 2
                || matches.next().is_some()
                || (anchor != 0 && anchor + 1 != points.len())
            {
                return None;
            }
            // Strict ordering after the f32 conversion used for interpolation.
            // Between adjacent points the log-frequency glide is monotonic.
            let mut previous = f32::NEG_INFINITY;
            for (j, point) in points.iter().enumerate() {
                let control = point.mvsc as f32;
                let hz = if j == anchor { shelf.reference() } else { point.freq_hz };
                if !control.is_finite()
                    || control <= previous
                    || !(point.gain_db as f32).is_finite()
                    || !shelf.valid_at(f64::from(hz as f32), self.main_core.sr)
                {
                    return None;
                }
                previous = control;
            }
            anchors.push((i, anchor, shelf.reference()));
            plan[i] = Some(shelf);
        }
        for &(i, anchor, reference) in &anchors {
            self.slots[i].morph_points[anchor].freq_hz = reference;
        }
        self.main_core.shelf_motion = plan;
        Some(anchors.len())
    }

    /// Process planar audio channels in-place at volume control `mvsc` and optional `taper_db`.
    pub fn process(&mut self, channels: &mut [&mut [f32]], mvsc: f64, taper_db: Option<f64>) {
        let n_ch = channels.len().min(self.n_ch).min(32);
        if n_ch == 0 {
            return;
        }
        let total_frames = channels[0].len();
        if total_frames == 0 {
            return;
        }

        self.selection_closed = true;
        if self.has_morph {
            let morph_param = if self.morph_from_taper_db {
                taper_db.unwrap_or(0.0)
            } else {
                (mvsc as f32) as f64
            };
            match self.cur_morph {
                None => {
                    self.main_core.update_morph(
                        &self.slots,
                        morph_param,
                        self.morph_from_taper_db,
                        true,
                    );
                    if !self.morph_from_taper_db && self.ramp_len > 0 && self.has_active_dsp {
                        self.xfade_pos = 0;
                        if (mvsc as f32) > 0.0f32 && self.old_core.is_some() {
                            self.xfade_mode = StartupXfadeMode::TwoBank;
                        } else {
                            self.xfade_mode = StartupXfadeMode::SelfInplace;
                        }
                    }
                    self.cur_morph = Some(morph_param);
                }
                Some(prev) if (morph_param - prev).abs() > 1e-6 => {
                    self.main_core.update_morph(
                        &self.slots,
                        morph_param,
                        self.morph_from_taper_db,
                        false,
                    );
                    self.cur_morph = Some(morph_param);
                }
                _ => {}
            }
        }

        // Fast zero-alloc single-block path for `total_frames <= MAX_SCRATCH`
        if total_frames <= MAX_SCRATCH {
            self.process_chunk(channels, total_frames);
            return;
        }

        // Chunked zero-alloc path for oversized blocks (> 2048 frames)
        let mut offset = 0usize;
        while offset < total_frames {
            let m = (total_frames - offset).min(MAX_SCRATCH);
            let mut sub: [&mut [f32]; 32] = Default::default();
            let mut rest = &mut channels[..n_ch];
            for slot in &mut sub[..n_ch] {
                let Some((first, tail)) = rest.split_first_mut() else {
                    break;
                };
                *slot = &mut first[offset..offset + m];
                rest = tail;
            }
            self.process_chunk(&mut sub[..n_ch], m);
            offset += m;
        }
    }

    fn process_chunk(&mut self, channels: &mut [&mut [f32]], m: usize) {
        let n_ch = channels.len().min(self.n_ch).min(32);
        if n_ch == 0 || m == 0 {
            return;
        }

        match self.xfade_mode {
            StartupXfadeMode::Inactive => {
                self.main_core.process_block(channels, m);
            }
            StartupXfadeMode::SelfInplace => {
                self.main_core.process_block(channels, m);
                let lim = self.ramp_len + 1;
                let mut k = 0usize;
                while k < m && self.xfade_pos < lim {
                    let lane = self.xfade_pos & 31;
                    let take = (32 - lane).min(m - k).min(lim - self.xfade_pos);
                    let mut w = [0.0f32; 32];
                    let mut omw = [0.0f32; 32];
                    for i in 0..take {
                        let vi = self.ramp_v[lane + i];
                        let wi = vi * vi;
                        w[i] = wi;
                        omw[i] = if self.xfade_pos + i < self.ramp_len {
                            1.0f32 - wi
                        } else {
                            0.0f32
                        };
                    }
                    for ch in channels[..n_ch].iter_mut() {
                        for i in 0..take {
                            let y = ch[k + i];
                            let t1 = y * omw[i];
                            let t2 = y * w[i];
                            ch[k + i] = t1 + t2;
                        }
                    }
                    k += take;
                    self.xfade_pos += take;
                    if (self.xfade_pos & 31) == 0 {
                        let cinc = self.ramp_cinc;
                        for v in &mut self.ramp_v {
                            *v += cinc;
                        }
                    }
                }
                if self.xfade_pos >= lim {
                    self.xfade_mode = StartupXfadeMode::Inactive;
                }
            }
            StartupXfadeMode::TwoBank => {
                let lim = self.ramp_len + 1;
                if self.xfade_pos < lim {
                    // Copy FULL block of raw input into `old_buf` so AR=1 block RMS in
                    // `old_core` sees the full block size `m` (matching block-aligned startup xfade).
                    for (dst, src) in self.old_buf.iter_mut().zip(channels.iter()).take(n_ch) {
                        dst[..m].copy_from_slice(&src[..m]);
                    }
                    self.main_core.process_block(channels, m);

                    if let Some(old_core) = &mut self.old_core {
                        let mut old_slices: [&mut [f32]; 32] = Default::default();
                        let mut rest = &mut self.old_buf[..n_ch];
                        for slot in &mut old_slices[..n_ch] {
                            let Some((first, tail)) = rest.split_first_mut() else {
                                break;
                            };
                            *slot = &mut first[..m];
                            rest = tail;
                        }
                        old_core.process_block(&mut old_slices[..n_ch], m);
                    }

                    let mut k = 0usize;
                    while k < m && self.xfade_pos < lim {
                        let lane = self.xfade_pos & 31;
                        let take = (32 - lane).min(m - k).min(lim - self.xfade_pos);
                        let mut w = [0.0f32; 32];
                        let mut omw = [0.0f32; 32];
                        for i in 0..take {
                            let vi = self.ramp_v[lane + i];
                            let wi = vi * vi;
                            w[i] = wi;
                            omw[i] = if self.xfade_pos + i < self.ramp_len {
                                1.0f32 - wi
                            } else {
                                0.0f32
                            };
                        }
                        for (old_buf_c, new_buf_c) in
                            self.old_buf.iter().zip(channels.iter_mut()).take(n_ch)
                        {
                            let old_ch = &old_buf_c[k..k + take];
                            let new_ch = &mut new_buf_c[k..k + take];
                            for i in 0..take {
                                let t1 = old_ch[i] * omw[i];
                                let t2 = new_ch[i] * w[i];
                                new_ch[i] = t1 + t2;
                            }
                        }
                        k += take;
                        self.xfade_pos += take;
                        if (self.xfade_pos & 31) == 0 {
                            let cinc = self.ramp_cinc;
                            for v in &mut self.ramp_v {
                                *v += cinc;
                            }
                        }
                    }
                    if self.xfade_pos >= lim {
                        self.xfade_mode = StartupXfadeMode::Inactive;
                    }
                } else {
                    self.xfade_mode = StartupXfadeMode::Inactive;
                    self.main_core.process_block(channels, m);
                }
            }
        }
    }
}

#[cfg(test)]
mod j715_shelf_tests {
    use super::*;
    use crate::config::VolumeMorphPoint;

    fn point(mvsc: f64, freq_hz: f64, gain_db: f64) -> VolumeMorphPoint {
        VolumeMorphPoint { mvsc, freq_hz, gain_db }
    }

    fn band() -> ToneSlotConfig {
        ToneSlotConfig {
            filter_type: ToneFilterType::BandShelf,
            channel_mask: 3,
            freq_hz: 40.0,
            q: 60.0,
            order: 135.0,
            threshold_db: Some(180.0),
            gain_db: -6.0,
            attack_ms: None,
            release_ms: None,
            enable_ar: None,
            morph_points: vec![point(0.0, 40.0, -6.0), point(1.0, 360.0, -2.0)],
        }
    }

    fn bank(slots: Vec<ToneSlotConfig>) -> ToneBank {
        let cfg = ToneBankConfig {
            phase_flip_mask: 0,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            morph_from_taper_db: false,
            slots,
        };
        ToneBank::new(&cfg, 2, 48_000.0)
    }

    // Compare coefficients against an independently positioned static slot.
    // A gain-only check misses a reversed slope or a shifted crossover.
    fn check_slot(bank: &mut ToneBank, slider: f64, expected: &ToneSlotConfig) {
        bank.process(&mut [&mut [0.; 8], &mut [0.; 8]], slider, None);
        let mut sections = Vec::new();
        design_static_slot(
            expected,
            expected.freq_hz as f32,
            expected.gain_db as f32,
            48_000.0,
            &mut sections,
        );
        assert!(sections.len() <= bank.main_core.slot_caps[0]);
        sections.resize(bank.main_core.slot_caps[0], BiquadSec::identity());
        let coefficients = |s: &BiquadSec| [s.b0, s.b1, s.b2, s.a1, s.a2];
        for channel in &bank.main_core.ch_secs {
            assert!(channel.iter().take(sections.len()).map(coefficients)
                .eq(sections.iter().map(coefficients)));
        }
    }

    #[test]
    fn band_moves_all_edges_and_preserves_gain_interpolation() {
        let mut selected = bank(vec![band()]);
        assert_eq!(selected.select_j715_shelves(), Some(1));
        assert_eq!(selected.select_j715_shelves(), None);
        // Saved inner edges at 60 and 135 give a 90 Hz centre. At half
        // travel the log interpolation to 360 Hz doubles every frequency.
        for (slider, scale, gain_db) in [(0., 1., -6.), (0.5, 2., -4.), (1., 4., -2.)] {
            let expected = ToneSlotConfig {
                freq_hz: 40. * scale,
                q: 60. * scale,
                order: 135. * scale,
                threshold_db: Some(180. * scale),
                gain_db,
                ..band()
            };
            check_slot(&mut selected, slider, &expected);
        }
        let mut original = bank(vec![band()]);
        check_slot(&mut original, 1., &ToneSlotConfig {
            freq_hz: 360.,
            gain_db: -2.,
            ..band()
        });
        assert_eq!(original.select_j715_shelves(), None);
    }

    #[test]
    fn type_two_preserves_direction_and_accepts_the_saved_endpoint_last() {
        for q in [80., 180.] {
            let slot = ToneSlotConfig {
                filter_type: ToneFilterType::FirstOrderShelf,
                freq_hz: 120.,
                q,
                morph_points: vec![point(0., 240., -2.), point(1., 120., -6.)],
                ..band()
            };
            let mut selected = bank(vec![slot.clone()]);
            assert_eq!(selected.select_j715_shelves(), Some(1));
            check_slot(&mut selected, 1., &slot);
            check_slot(&mut selected, 0., &ToneSlotConfig {
                freq_hz: 240.,
                q: q * 2.,
                gain_db: -2.,
                ..slot
            });
        }
    }

    #[test]
    fn malformed_second_slot_cannot_partially_select_the_first() {
        for case in 0..11 {
            let mut bad = band();
            match case {
                0 => bad.morph_points[0].gain_db = -5.,
                1 => bad.morph_points[1] = point(1., 40., -6.),
                2 => {
                    bad.morph_points[0].mvsc = 0.5;
                    bad.morph_points.insert(0, point(0., 90., -5.));
                }
                3 => bad.morph_points[1].mvsc = 0.,
                4 => bad.morph_points.truncate(1),
                5 => bad.threshold_db = None,
                6 => bad.order = bad.q,
                7 => bad.morph_points[1].freq_hz = 12_000., // upper edge at Nyquist
                8 => bad.morph_points[1].freq_hz = 0.,
                9 => bad.morph_points[1].mvsc = f64::NAN,
                _ => bad.morph_points[1].gain_db = f64::NAN,
            }
            let mut invalid = bank(vec![band(), bad]);
            assert_eq!(invalid.select_j715_shelves(), None, "case {case}");
            assert_eq!(invalid.slots[0].morph_points[0].freq_hz, 40.);
            assert!(invalid.main_core.shelf_motion.is_empty());
        }
    }

    #[test]
    fn static_and_ordinary_high_shelves_are_unchanged() {
        let fixed = ToneSlotConfig { morph_points: vec![], ..band() };
        let ordinary = ToneSlotConfig {
            filter_type: ToneFilterType::FirstOrderShelf,
            q: 0.707,
            ..band()
        };
        let mut selected = bank(vec![fixed.clone(), ordinary.clone()]);
        assert_eq!(selected.select_j715_shelves(), Some(0));
        assert_eq!(selected.select_j715_shelves(), None);
        let mut combined = bank(vec![fixed, band(), ordinary, band()]);
        assert_eq!(combined.select_j715_shelves(), Some(2));
    }
}
