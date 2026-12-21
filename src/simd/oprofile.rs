//! P7_OPROFILE - SSE2-optimized scoring profile.
//! Direct port of impl_sse/p7_oprofile.c.
#![allow(
    clippy::approx_constant,
    clippy::erasing_op,
    clippy::identity_op,
    clippy::needless_range_loop
)]

use crate::profile::*;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::util::cmath::c_log_to_f32;
use crate::util::cmath::{c_expf_to_f32, c_logf_to_f32, ESL_CONST_LOG2};

/// Striped segment length for byte-precision (MSV) vectors: ceil(M/16), min 2.
/// Mirrors C macro `p7O_NQB`.
pub fn nqb(m: usize) -> usize {
    2.max(((m.max(1) - 1) / 16) + 1)
}

/// Striped segment length for word-precision (Viterbi) vectors: ceil(M/8), min 2.
/// Mirrors C macro `p7O_NQW`.
pub fn nqw(m: usize) -> usize {
    2.max(((m.max(1) - 1) / 8) + 1)
}

/// Striped segment length for float-precision (Forward) vectors: ceil(M/4), min 2.
/// Mirrors C macro `p7O_NQF`.
pub fn nqf(m: usize) -> usize {
    2.max(((m.max(1) - 1) / 4) + 1)
}

// Viterbi transition order in twv
pub const P7O_BM: usize = 0;
pub const P7O_MM: usize = 1;
pub const P7O_IM: usize = 2;
pub const P7O_DM: usize = 3;
pub const P7O_MD: usize = 4;
pub const P7O_MI: usize = 5;
pub const P7O_II: usize = 6;
pub const P7O_DD: usize = 7;

// Special states
pub const P7O_E: usize = 0;
pub const P7O_N: usize = 1;
pub const P7O_J: usize = 2;
pub const P7O_C: usize = 3;
pub const P7O_NXSTATES: usize = 4;
pub const P7O_MOVE: usize = 0;
pub const P7O_LOOP: usize = 1;
pub const P7O_NXTRANS: usize = 2;

/// Emit a tracehash record of the Forward-space rfv/tfv/xf vectors of `om`,
/// for cross-implementation diff debugging. Gated on `tracehash` feature.
#[cfg(feature = "tracehash")]
fn trace_oprofile_fwd_vectors(om: &OProfile) {
    for x in 0..om.abc_kp {
        for (q, lanes) in om.rfv[x].iter().enumerate() {
            let mut th = tracehash::th_call!("oprofile_rfv_bits");
            th.input_usize(om.m);
            th.input_usize(om.abc_kp);
            th.input_usize(x);
            th.input_usize(q);
            for lane in lanes {
                th.output_u64(lane.to_bits() as u64);
            }
            th.finish();
        }
    }

    for (idx, lanes) in om.tfv.iter().enumerate() {
        let mut th = tracehash::th_call!("oprofile_tfv_bits");
        th.input_usize(om.m);
        th.input_usize(idx);
        for lane in lanes {
            th.output_u64(lane.to_bits() as u64);
        }
        th.finish();
    }

    for state in 0..P7O_NXSTATES {
        for trans in 0..P7O_NXTRANS {
            let mut th = tracehash::th_call!("oprofile_xf_bits");
            th.input_usize(om.m);
            th.input_usize(state);
            th.input_usize(trans);
            th.output_u64(om.xf[state][trans].to_bits() as u64);
            th.finish();
        }
    }
}

/// Emit a tracehash record of the raw log-space tfv lanes before exp() lifting.
#[cfg(feature = "tracehash")]
fn trace_oprofile_tfv_source(m: usize, idx: usize, lanes: &[f32; 4]) {
    let mut th = tracehash::th_call!("oprofile_tfv_source_bits");
    th.input_usize(m);
    th.input_usize(idx);
    for lane in lanes {
        th.output_u64(lane.to_bits() as u64);
    }
    th.finish();
}

/// 16-byte aligned wrapper around `[f32; 4]` for use with SSE `_mm_load_ps`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(align(16))]
#[derive(Debug, Clone, Copy)]
pub struct AlignedF32x4(pub [f32; 4]);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl AlignedF32x4 {
    /// Wrap a `[f32; 4]` into an aligned lane container.
    #[inline]
    pub fn from_array(v: [f32; 4]) -> Self {
        Self(v)
    }

    /// Return a `*const f32` to the first lane (16-byte aligned).
    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        self.0.as_ptr()
    }
}

/// Optimized profile for SSE2 SIMD operations.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OProfile {
    // === MSV byte-precision fields ===
    /// MSV byte-precision match scores: `rbv[residue_code][q_vector][16 bytes]`
    pub rbv: Vec<Vec<[u8; 16]>>,
    /// SSV signed-byte match scores, with extra wrapped vectors for band code.
    pub sbv: Vec<Vec<[u8; 16]>>,
    pub tbm_b: u8,
    pub tec_b: u8,
    pub tjb_b: u8,
    pub scale_b: f32,
    pub base_b: u8,
    pub bias_b: u8,

    // === Viterbi word-precision fields ===
    /// Word-precision match emission scores: `rwv[residue_code][q_vector][8 words]`
    pub rwv: Vec<Vec<[i16; 8]>>,
    /// Word-precision transition scores: twv[j][8 words]
    /// Layout: for each q, 7 transitions (BM,MM,IM,DM,MD,MI,II), then DD at end
    pub twv: Vec<[i16; 8]>,
    /// Special state word scores: `xw[state][transition]`
    pub xw: [[i16; P7O_NXTRANS]; P7O_NXSTATES],
    pub scale_w: f32,
    pub base_w: i16,
    pub ddbound_w: i16,
    pub ncj_roundoff: f32,

    // === Forward/Backward float-precision fields ===
    /// Float-precision emission scores (probability ratios): `rfv[residue][q_vector][4 floats]`
    pub rfv: Vec<Vec<[f32; 4]>>,
    /// Float-precision transition scores: tfv[j][4 floats]
    pub tfv: Vec<[f32; 4]>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub rfv_a: Vec<Vec<AlignedF32x4>>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub tfv_a: Vec<AlignedF32x4>,
    /// Special state float scores: `xf[state][transition]`
    pub xf: [[f32; P7O_NXTRANS]; P7O_NXSTATES],

    // === Common fields ===
    pub m: usize,
    pub l: i32,
    /// Upper bound on emitted sequence length (HMM `MAXL`); written as the
    /// `.h3f` `max_length` field. Mirrors C `om->max_length`, copied from
    /// `gm->max_length` in `p7_oprofile_Convert` (p7_oprofile.c:1097). `-1`
    /// when the model has no MAXL line.
    pub max_length: i32,
    pub nj: f32,
    pub mode: i32,
    pub evparam: [f32; 6],
    pub cutoff: [f32; 6],
    pub compo: [f32; 20],
    pub name: String,
    pub abc_k: usize,
    pub abc_kp: usize,
}

/// Convert a float log-odds score to a biased MSV byte (`u8`).
///
/// Matches C `biased_byteify`: `result = (uint8_t)(-round(scale_b * sc)) + bias_b`.
/// For positive `sc` the negated rounded value is negative; unsigned wrapping
/// then yields the correct offset byte. Saturates to 255.
fn biased_byteify(scale_b: f32, bias_b: u8, sc: f32) -> u8 {
    let negated = -(scale_b * sc).round();
    if negated > (255 - bias_b) as f32 {
        255
    } else {
        // Match C's unsigned wrap behavior: cast to i32 first, then wrapping add
        let ival = negated as i32;
        (ival as u8).wrapping_add(bias_b)
    }
}

/// Convert a float log-odds score to a Viterbi-precision signed word (`i16`).
/// Mirrors C `wordify`: rounds `scale_w * sc` and saturates to `[-32768, 32767]`.
fn wordify(scale_w: f32, sc: f32) -> i16 {
    let sc = (scale_w * sc).round();
    if sc >= 32767.0 {
        32767
    } else if sc <= -32768.0 {
        -32768
    } else {
        sc as i16
    }
}

/// Convert a float log-odds score to an unbiased MSV byte cost.
/// Mirrors C `unbiased_byteify`: negates and rounds, saturating to 255.
fn unbiased_byteify(scale_b: f32, sc: f32) -> u8 {
    let negated = -(scale_b * sc).round();
    if negated > 255.0 {
        255
    } else {
        negated as i32 as u8
    }
}

pub(crate) fn msv_length_cost(scale_b: f32, l: i32) -> u8 {
    unbiased_byteify(scale_b, c_logf_to_f32(3.0_f32 / (l as f32 + 3.0)))
}

/// Vectorized 4-lane `expf` port of Easel's `esl_sse_expf`, used to lift log
/// scores into probability space when building the Forward/Backward profile.
/// Uses the Cephes minimax polynomial; falls back to `f32::INFINITY` / `0.0`
/// on over/underflow.
///
/// # Safety
/// Requires SSE2 to be available at runtime.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
unsafe fn esl_sse_expf4(x: [f32; 4]) -> [f32; 4] {
    use crate::simd::sse::*;

    const CEPHES_P0: f32 = 1.987_569_150_0e-4;
    const CEPHES_P1: f32 = 1.398_199_950_7e-3;
    const CEPHES_P2: f32 = 8.333_451_907_3e-3;
    const CEPHES_P3: f32 = 4.166_579_589_4e-2;
    const CEPHES_P4: f32 = 1.666_666_545_9e-1;
    const CEPHES_P5: f32 = 5.000_000_120_1e-1;
    const C0: f32 = 0.693_359_375;
    const C1: f32 = -2.121_944_4e-4;
    const LOG2R: f32 = 1.442_695_040_888_963_4_f32;
    const MAXLOGF: f32 = 88.376_262_664_794_9;
    const MINLOGF: f32 = -88.376_262_664_794_9;

    let mut xv = _mm_loadu_ps(x.as_ptr());
    let maxmask = _mm_cmpgt_ps(xv, _mm_set1_ps(MAXLOGF));
    let minmask = _mm_cmple_ps(xv, _mm_set1_ps(MINLOGF));

    let mut fx = _mm_mul_ps(xv, _mm_set1_ps(LOG2R));
    fx = _mm_add_ps(fx, _mm_set1_ps(0.5));

    let mut k = _mm_cvttps_epi32(fx);
    let tmp = _mm_cvtepi32_ps(k);
    let mut mask = _mm_cmpgt_ps(tmp, fx);
    mask = _mm_and_ps(mask, _mm_set1_ps(1.0));
    fx = _mm_sub_ps(tmp, mask);
    k = _mm_cvttps_epi32(fx);

    let tmp = _mm_mul_ps(fx, _mm_set1_ps(C0));
    let zc = _mm_mul_ps(fx, _mm_set1_ps(C1));
    xv = _mm_sub_ps(xv, tmp);
    xv = _mm_sub_ps(xv, zc);
    let z = _mm_mul_ps(xv, xv);

    let mut y = _mm_set1_ps(CEPHES_P0);
    y = _mm_mul_ps(y, xv);
    y = _mm_add_ps(y, _mm_set1_ps(CEPHES_P1));
    y = _mm_mul_ps(y, xv);
    y = _mm_add_ps(y, _mm_set1_ps(CEPHES_P2));
    y = _mm_mul_ps(y, xv);
    y = _mm_add_ps(y, _mm_set1_ps(CEPHES_P3));
    y = _mm_mul_ps(y, xv);
    y = _mm_add_ps(y, _mm_set1_ps(CEPHES_P4));
    y = _mm_mul_ps(y, xv);
    y = _mm_add_ps(y, _mm_set1_ps(CEPHES_P5));
    y = _mm_mul_ps(y, z);
    y = _mm_add_ps(y, xv);
    y = _mm_add_ps(y, _mm_set1_ps(1.0));

    k = _mm_add_epi32(k, _mm_set1_epi32(127));
    k = _mm_slli_epi32(k, 23);
    fx = _mm_castsi128_ps(k);
    y = _mm_mul_ps(y, fx);

    let infv = _mm_set1_ps(f32::INFINITY);
    y = _mm_or_ps(_mm_and_ps(maxmask, infv), _mm_andnot_ps(maxmask, y));
    y = _mm_andnot_ps(minmask, y);

    let mut out = [0.0_f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), y);
    out
}

/// Scalar fallback for `esl_sse_expf4` on non-x86 builds.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn esl_sse_expf4(x: [f32; 4]) -> [f32; 4] {
    x.map(esl_sse_expf_lane)
}

/// Scalar fallback for one lane of Easel's `esl_sse_expf()`. Uses the same
/// Cephes minimax polynomial as the SSE version for bitwise parity.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn esl_sse_expf_lane(mut x: f32) -> f32 {
    const CEPHES_P0: f32 = 1.9875691500e-4;
    const CEPHES_P1: f32 = 1.3981999507e-3;
    const CEPHES_P2: f32 = 8.3334519073e-3;
    const CEPHES_P3: f32 = 4.1665795894e-2;
    const CEPHES_P4: f32 = 1.6666665459e-1;
    const CEPHES_P5: f32 = 5.0000001201e-1;
    const C0: f32 = 0.693359375;
    const C1: f32 = -2.12194440e-4;
    const LOG2R: f32 = 1.44269504088896341_f32;
    const MAXLOGF: f32 = 88.3762626647949;
    const MINLOGF: f32 = -88.3762626647949;

    if x > MAXLOGF {
        return f32::INFINITY;
    }
    if x <= MINLOGF {
        return 0.0;
    }

    let mut fx = x * LOG2R;
    fx += 0.5;
    let mut k = fx as i32;
    let tmp = k as f32;
    if tmp > fx {
        fx = tmp - 1.0;
        k -= 1;
    } else {
        fx = tmp;
    }

    let tmp = fx * C0;
    let z = fx * C1;
    x -= tmp;
    x -= z;
    let z = x * x;

    let mut y = CEPHES_P0;
    y *= x;
    y += CEPHES_P1;
    y *= x;
    y += CEPHES_P2;
    y *= x;
    y += CEPHES_P3;
    y *= x;
    y += CEPHES_P4;
    y *= x;
    y += CEPHES_P5;
    y *= z;
    y += x;
    y += 1.0;

    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    y * pow2
}

struct MfConversion {
    rbv: Vec<Vec<[u8; 16]>>,
    sbv: Vec<Vec<[u8; 16]>>,
    tbm_b: u8,
    tec_b: u8,
    tjb_b: u8,
    scale_b: f32,
    base_b: u8,
    bias_b: u8,
}

fn update_ssv_scores(rbv: &[Vec<[u8; 16]>], sbv: &mut [Vec<[u8; 16]>], bias_b: u8) {
    let bias = bias_b.wrapping_add(127);
    for (msv, ssv) in rbv.iter().zip(sbv) {
        for (q, stripe) in ssv.iter_mut().enumerate() {
            *stripe = msv[q % msv.len()].map(|score| bias.saturating_sub(score) ^ 127);
        }
    }
}

/// Port of C `mf_conversion()`: build the MSV/SSV byte-score profile.
fn mf_conversion(gm: &Profile) -> MfConversion {
    let m = gm.m;
    let nq = nqb(m);
    let kp = gm.abc_kp;
    let k = gm.abc_k;
    let scale_b = (3.0 / ESL_CONST_LOG2) as f32;
    let base_b: u8 = 190;

    let mut max_sc = 0.0_f32;
    for x in 0..k {
        for node in 1..=m {
            let sc = gm.msc(node, x);
            if sc.is_finite() && sc > max_sc {
                max_sc = sc;
            }
        }
    }

    let bias_b = unbiased_byteify(scale_b, -max_sc);
    let mut rbv = vec![vec![[0u8; 16]; nq]; kp];
    for x in 0..kp {
        for q in 0..nq {
            let mut tmp = [0u8; 16];
            for z in 0..16 {
                let node = q + 1 + z * nq;
                tmp[z] = if node <= m {
                    biased_byteify(scale_b, bias_b, gm.msc(node, x))
                } else {
                    255
                };
            }
            rbv[x][q] = tmp;
        }
    }

    let mut sbv = vec![vec![[0u8; 16]; nq + 17]; kp];
    update_ssv_scores(&rbv, &mut sbv, bias_b);

    let tbm_b = unbiased_byteify(
        scale_b,
        c_logf_to_f32(2.0_f32 / (m as f32 * (m as f32 + 1.0))),
    );
    let tec_b = unbiased_byteify(scale_b, c_logf_to_f32(0.5_f32));
    let tjb_b = unbiased_byteify(scale_b, c_logf_to_f32(3.0_f32 / (gm.l as f32 + 3.0)));

    MfConversion {
        rbv,
        sbv,
        tbm_b,
        tec_b,
        tjb_b,
        scale_b,
        base_b,
        bias_b,
    }
}

struct VfConversion {
    rwv: Vec<Vec<[i16; 8]>>,
    twv: Vec<[i16; 8]>,
    xw: [[i16; P7O_NXTRANS]; P7O_NXSTATES],
    scale_w: f32,
    base_w: i16,
    ddbound_w: i16,
}

/// Port of C `vf_conversion()`: build the Viterbi word-score profile.
fn vf_conversion(gm: &Profile) -> VfConversion {
    let m = gm.m;
    let kp = gm.abc_kp;
    let scale_w = (500.0 / ESL_CONST_LOG2) as f32;
    let base_w: i16 = 12000;
    let nqw = nqw(m);

    let mut rwv = vec![vec![[0i16; 8]; nqw]; kp];
    for x in 0..kp {
        for q in 0..nqw {
            let mut tmp = [0i16; 8];
            for z in 0..8 {
                let node = q + 1 + z * nqw;
                tmp[z] = if node <= m {
                    wordify(scale_w, gm.msc(node, x))
                } else {
                    -32768
                };
            }
            rwv[x][q] = tmp;
        }
    }

    let mut twv = vec![[0i16; 8]; 8 * nqw];
    let mut j = 0;
    for q in 0..nqw {
        let k = q + 1;
        let trans_specs: [(usize, usize, i16); 7] = [
            (P7P_BM, k.wrapping_sub(1), 0),
            (P7P_MM, k.wrapping_sub(1), 0),
            (P7P_IM, k.wrapping_sub(1), 0),
            (P7P_DM, k.wrapping_sub(1), 0),
            (P7P_MD, k, 0),
            (P7P_MI, k, 0),
            (P7P_II, k, -1),
        ];
        for &(tg, kb, maxval) in &trans_specs {
            let mut tmp = [0i16; 8];
            for z in 0..8 {
                let node = kb + z * nqw;
                let val = if node < m {
                    wordify(scale_w, gm.tsc(node, tg))
                } else {
                    -32768
                };
                tmp[z] = if val >= maxval { maxval } else { val };
            }
            twv[j] = tmp;
            j += 1;
        }
    }
    for q in 0..nqw {
        let k = q + 1;
        let mut tmp = [0i16; 8];
        for z in 0..8 {
            let node = k + z * nqw;
            tmp[z] = if node < m {
                wordify(scale_w, gm.tsc(node, P7P_DD))
            } else {
                -32768
            };
        }
        twv[j] = tmp;
        j += 1;
    }

    let mut xw = [[0i16; P7O_NXTRANS]; P7O_NXSTATES];
    xw[P7O_E][P7O_LOOP] = wordify(scale_w, gm.xsc[P7P_E][P7P_LOOP]);
    xw[P7O_E][P7O_MOVE] = wordify(scale_w, gm.xsc[P7P_E][P7P_MOVE]);
    xw[P7O_N][P7O_MOVE] = wordify(scale_w, gm.xsc[P7P_N][P7P_MOVE]);
    xw[P7O_N][P7O_LOOP] = 0;
    xw[P7O_C][P7O_MOVE] = wordify(scale_w, gm.xsc[P7P_C][P7P_MOVE]);
    xw[P7O_C][P7O_LOOP] = 0;
    xw[P7O_J][P7O_MOVE] = wordify(scale_w, gm.xsc[P7P_J][P7P_MOVE]);
    xw[P7O_J][P7O_LOOP] = 0;

    let mut ddbound_w: i16 = -32768;
    for node in 2..m.saturating_sub(1) {
        let dd = wordify(scale_w, gm.tsc(node, P7P_DD)) as i32;
        let dm = wordify(scale_w, gm.tsc(node + 1, P7P_DM)) as i32;
        let bm = wordify(scale_w, gm.tsc(node + 1, P7P_BM)) as i32;
        let ddtmp = dd + dm - bm;
        if ddtmp > ddbound_w as i32 {
            ddbound_w = ddtmp.min(32767) as i16;
        }
    }

    VfConversion {
        rwv,
        twv,
        xw,
        scale_w,
        base_w,
        ddbound_w,
    }
}

struct FbConversion {
    rfv: Vec<Vec<[f32; 4]>>,
    tfv: Vec<[f32; 4]>,
    xf: [[f32; P7O_NXTRANS]; P7O_NXSTATES],
}

/// Port of C `fb_conversion()`: build Forward/Backward probability vectors.
fn fb_conversion(gm: &Profile) -> FbConversion {
    let m = gm.m;
    let kp = gm.abc_kp;
    let nqf = nqf(m);
    let mut rfv = vec![vec![[0.0f32; 4]; nqf]; kp];
    for x in 0..kp {
        for q in 0..nqf {
            let mut tmp = [0.0f32; 4];
            for z in 0..4 {
                let node = q + 1 + z * nqf;
                tmp[z] = if node <= m {
                    gm.msc(node, x)
                } else {
                    f32::NEG_INFINITY
                };
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                rfv[x][q] = unsafe { esl_sse_expf4(tmp) };
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                rfv[x][q] = esl_sse_expf4(tmp);
            }
        }
    }

    let mut tfv = vec![[0.0f32; 4]; 8 * nqf];
    let mut j = 0;
    for q in 0..nqf {
        let k = q + 1;
        let trans_specs: [(usize, usize); 7] = [
            (P7P_BM, k.wrapping_sub(1)),
            (P7P_MM, k.wrapping_sub(1)),
            (P7P_IM, k.wrapping_sub(1)),
            (P7P_DM, k.wrapping_sub(1)),
            (P7P_MD, k),
            (P7P_MI, k),
            (P7P_II, k),
        ];
        for &(tg, kb) in &trans_specs {
            let mut tmp = [0.0f32; 4];
            for z in 0..4 {
                let node = kb + z * nqf;
                tmp[z] = if node < m {
                    gm.tsc(node, tg)
                } else {
                    f32::NEG_INFINITY
                };
            }
            #[cfg(feature = "tracehash")]
            trace_oprofile_tfv_source(m, j, &tmp);
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                tfv[j] = unsafe { esl_sse_expf4(tmp) };
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                tfv[j] = esl_sse_expf4(tmp);
            }
            j += 1;
        }
    }
    for q in 0..nqf {
        let k = q + 1;
        let mut tmp = [0.0f32; 4];
        for z in 0..4 {
            let node = k + z * nqf;
            tmp[z] = if node < m {
                gm.tsc(node, P7P_DD)
            } else {
                f32::NEG_INFINITY
            };
        }
        #[cfg(feature = "tracehash")]
        trace_oprofile_tfv_source(m, j, &tmp);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            tfv[j] = unsafe { esl_sse_expf4(tmp) };
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            tfv[j] = esl_sse_expf4(tmp);
        }
        j += 1;
    }

    let mut xf = [[0.0f32; P7O_NXTRANS]; P7O_NXSTATES];
    xf[P7O_E][P7O_LOOP] = c_expf_to_f32(gm.xsc[P7P_E][P7P_LOOP]);
    xf[P7O_E][P7O_MOVE] = c_expf_to_f32(gm.xsc[P7P_E][P7P_MOVE]);
    xf[P7O_N][P7O_LOOP] = c_expf_to_f32(gm.xsc[P7P_N][P7P_LOOP]);
    xf[P7O_N][P7O_MOVE] = c_expf_to_f32(gm.xsc[P7P_N][P7P_MOVE]);
    xf[P7O_C][P7O_LOOP] = c_expf_to_f32(gm.xsc[P7P_C][P7P_LOOP]);
    xf[P7O_C][P7O_MOVE] = c_expf_to_f32(gm.xsc[P7P_C][P7P_MOVE]);
    xf[P7O_J][P7O_LOOP] = c_expf_to_f32(gm.xsc[P7P_J][P7P_LOOP]);
    xf[P7O_J][P7O_MOVE] = c_expf_to_f32(gm.xsc[P7P_J][P7P_MOVE]);

    FbConversion { rfv, tfv, xf }
}

impl OProfile {
    /// C: none (Rust-only)
    ///
    /// Check that the striped tables have the sizes [`Self::convert`] gives
    /// an `M`-node model in an alphabet of `Kp` codes (`self.m`,
    /// `self.abc_kp`), which the SIMD kernels index without bounds checks.
    pub(crate) fn check_shape(&self) -> crate::errors::HmmerResult<()> {
        let (m, kp) = (self.m, self.abc_kp);
        let (qb, qw, qf) = (nqb(m), nqw(m), nqf(m));
        let rows_ok = |rows: usize, q: usize| rows == kp && q > 0;
        let ok = m > 0
            && kp >= 4
            && self.abc_k + 3 <= kp
            && rows_ok(self.rbv.len(), qb)
            && self.rbv.iter().all(|r| r.len() == qb)
            && rows_ok(self.sbv.len(), qb)
            && self.sbv.iter().all(|r| r.len() == qb + 17)
            && rows_ok(self.rwv.len(), qw)
            && self.rwv.iter().all(|r| r.len() == qw)
            && self.twv.len() == 8 * qw
            && rows_ok(self.rfv.len(), qf)
            && self.rfv.iter().all(|r| r.len() == qf)
            && self.tfv.len() == 8 * qf;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let ok = ok
            && self.rfv_a.len() == kp
            && self.rfv_a.iter().all(|r| r.len() == qf)
            && self.tfv_a.len() == 8 * qf;
        if ok {
            Ok(())
        } else {
            Err(crate::errors::HmmerError::InvalidArg(
                "optimized profile tables do not fit its model size and alphabet".into(),
            ))
        }
    }

    /// Convert a standard `Profile` into the SSE-striped optimized profile.
    ///
    /// Ports C `p7_oprofile_Convert()`: runs the MSV (byte), Viterbi (word),
    /// and Forward/Backward (float) striping conversions in one pass.
    /// Allocates storage from the model and alphabet dimensions of `gm`. Sets `mode`, `L`, `M`,
    /// `nj`, `evparam`, `cutoff`, `compo`, and copies the model name.
    ///
    /// `gm` must already be populated by [`crate::profile::profile_config`].
    /// The result owns newly allocated striped tables and initially uses
    /// `gm.l` as the expected target length. Update this length before scoring
    /// a different target with [`Self::reconfig_length`].
    ///
    /// Returns [`crate::errors::HmmerError::InvalidArg`] if `gm` has no nodes
    /// or score tables that do not fit `gm.m` and its alphabet.
    pub fn convert(gm: &Profile) -> crate::errors::HmmerResult<Self> {
        crate::dp::check_profile(gm)?;
        Ok(Self::convert_unchecked(gm))
    }

    /// C: p7_oprofile_Convert (impl_sse/p7_oprofile.c)
    ///
    /// [`Self::convert`] without its profile check, for callers whose profile
    /// was built by `profile_config` (or already checked).
    pub(crate) fn convert_unchecked(gm: &Profile) -> Self {
        let m = gm.m;
        let kp = gm.abc_kp;
        let k = gm.abc_k;

        let mf = mf_conversion(gm);
        let vf = vf_conversion(gm);
        let fb = fb_conversion(gm);

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let rfv_a: Vec<Vec<AlignedF32x4>> = fb
            .rfv
            .iter()
            .map(|rows| rows.iter().copied().map(AlignedF32x4::from_array).collect())
            .collect();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let tfv_a: Vec<AlignedF32x4> = fb
            .tfv
            .iter()
            .copied()
            .map(AlignedF32x4::from_array)
            .collect();

        let om = OProfile {
            rbv: mf.rbv,
            sbv: mf.sbv,
            tbm_b: mf.tbm_b,
            tec_b: mf.tec_b,
            tjb_b: mf.tjb_b,
            scale_b: mf.scale_b,
            base_b: mf.base_b,
            bias_b: mf.bias_b,
            rwv: vf.rwv,
            twv: vf.twv,
            xw: vf.xw,
            scale_w: vf.scale_w,
            base_w: vf.base_w,
            ddbound_w: vf.ddbound_w,
            ncj_roundoff: 0.0,
            rfv: fb.rfv,
            tfv: fb.tfv,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            rfv_a,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            tfv_a,
            xf: fb.xf,
            m,
            l: gm.l,
            max_length: gm.max_length,
            nj: gm.nj,
            mode: gm.mode,
            evparam: gm.evparam,
            cutoff: gm.cutoff,
            compo: gm.compo,
            name: gm.name.clone(),
            abc_k: k,
            abc_kp: kp,
        };

        #[cfg(feature = "tracehash")]
        trace_oprofile_fwd_vectors(&om);

        om
    }

    /// Set the target sequence length of the MSVFilter part of the model.
    ///
    /// Ports `p7_oprofile_ReconfigMSVLength`: recomputes only `tjb_b` for a
    /// new mean target length `l`. The acceleration pipeline (and nhmmer's
    /// long-target SSV scan) uses this to defer reconfiguring the rest of the
    /// length model until after the MSV stage.
    ///
    /// `l` is the nonnegative expected target length in residues (amino acids
    /// or nucleotides), excluding sentinels. During a database search, use
    /// the actual target length, or the window length when scoring a window.
    /// This does not update the generic profile or the background model.
    pub fn reconfig_msv_length(&mut self, l: i32) {
        self.tjb_b = self.msv_length_cost(l);
    }

    pub(crate) fn msv_length_cost(&self, l: i32) -> u8 {
        msv_length_cost(self.scale_b, l)
    }

    /// Set the target sequence length of the optimized model.
    ///
    /// Ports `p7_oprofile_ReconfigLength` (combines MSV + "rest" length
    /// reconfigs): updates `tjb_b`, N/C/J transition floats `xf` and words
    /// `xw` for a new mean target length `l`. Does not touch the null model
    /// (caller must also call [`crate::bg::Bg::set_length`]). Must be fast — sits in the hot
    /// path, called once per target sequence.
    ///
    /// `l` is the nonnegative expected target length in residues (amino acids
    /// or nucleotides), excluding sentinels. During a database search, use
    /// the actual target length, or the window length when scoring a window.
    /// This does not update the generic profile or the background model.
    pub fn reconfig_length(&mut self, l: i32) {
        self.reconfig_msv_length(l);
        self.reconfig_rest_length(l);
    }

    /// Set the target sequence length of the main profile, excluding MSVFilter.
    ///
    /// Ports `p7_oprofile_ReconfigRestLength`: updates N/C/J transition floats
    /// and words for Forward/Viterbi filters without touching `tjb_b`.
    ///
    /// `l` is the nonnegative expected target length in residues (amino acids
    /// or nucleotides), excluding sentinels. During a database search, use
    /// the actual target length, or the window length when scoring a window.
    /// This does not update the generic profile or the background model.
    pub fn reconfig_rest_length(&mut self, l: i32) {
        let pmove = (2.0 + self.nj) / (l as f32 + 2.0 + self.nj);
        let ploop = 1.0 - pmove;

        let log_pmove = c_logf_to_f32(pmove);
        self.xw[P7O_N][P7O_MOVE] = wordify(self.scale_w, log_pmove);
        self.xw[P7O_C][P7O_MOVE] = wordify(self.scale_w, log_pmove);
        self.xw[P7O_J][P7O_MOVE] = wordify(self.scale_w, log_pmove);

        self.xf[P7O_N][P7O_LOOP] = ploop;
        self.xf[P7O_N][P7O_MOVE] = pmove;
        self.xf[P7O_C][P7O_LOOP] = ploop;
        self.xf[P7O_C][P7O_MOVE] = pmove;
        self.xf[P7O_J][P7O_LOOP] = ploop;
        self.xf[P7O_J][P7O_MOVE] = pmove;

        self.l = l;
    }

    /// Reconfigure the optimized profile into multihit mode for target length `l`.
    ///
    /// Ports `p7_oprofile_ReconfigMultihit`: sets E->{move,loop}=0.5 and
    /// `nj=1`, mirroring the unihit/multihit flip done during domain
    /// definition. Calls `reconfig_length(l)` to refresh the length model.
    /// Avoids rebuilding through generic log-space scores so low-bit parity
    /// with the original is preserved.
    ///
    /// `l` is the nonnegative expected target length in residues (amino acids
    /// or nucleotides), excluding sentinels. During a database search, use
    /// the actual target length, or the window length when scoring a window.
    /// This does not update the generic profile or the background model.
    pub fn reconfig_multihit(&mut self, l: i32) {
        self.xf[P7O_E][P7O_MOVE] = 0.5;
        self.xf[P7O_E][P7O_LOOP] = 0.5;
        self.nj = 1.0;

        let e = -(ESL_CONST_LOG2 as f32);
        self.xw[P7O_E][P7O_MOVE] = wordify(self.scale_w, e);
        self.xw[P7O_E][P7O_LOOP] = wordify(self.scale_w, e);

        self.reconfig_length(l);
    }

    /// Reconfigure the optimized profile into unihit mode for target length `l`.
    ///
    /// Ports `p7_oprofile_ReconfigUnihit`: sets E->move=1, E->loop=0, `nj=0`,
    /// and refreshes the length model via `reconfig_length(l)`. Used by domain
    /// definition to score isolated single-domain envelopes.
    ///
    /// `l` is the nonnegative expected target length in residues (amino acids
    /// or nucleotides), excluding sentinels. During a database search, use
    /// the actual target length, or the window length when scoring a window.
    /// This does not update the generic profile or the background model.
    pub fn reconfig_unihit(&mut self, l: i32) {
        self.xf[P7O_E][P7O_MOVE] = 1.0;
        self.xf[P7O_E][P7O_LOOP] = 0.0;
        self.nj = 0.0;

        self.xw[P7O_E][P7O_MOVE] = 0;
        self.xw[P7O_E][P7O_LOOP] = i16::MIN;

        self.reconfig_length(l);
    }

    /// Retrieve Forward (float) residue emission values into a flat array.
    ///
    /// Ports `p7_oprofile_GetFwdEmissionArray`: extracts an implicit 2D
    /// `(M+1) * Kp` table from the striped/interleaved `rfv`, converting back
    /// to emission values weighted by background. Canonical residues:
    /// `arr[k * Kp + x] = rfv[x][q][z] * bg.f[x]`. Degenerate / ambiguity
    /// codes are filled via `esl_abc_FExpectScVec`-style expectation over
    /// canonical residues weighted by `bg.f`.
    pub(crate) fn get_fwd_emissions(
        &self,
        bg: &crate::bg::Bg,
        abc: &crate::alphabet::Alphabet,
    ) -> Vec<f32> {
        let m = self.m;
        let kp = self.abc_kp;
        let k = abc.k;
        let nq = nqf(m);
        let cell_cnt = (m + 1) * kp;
        let mut arr = vec![0.0_f32; cell_cnt];

        for x in 0..k {
            for q in 0..nq {
                let lanes = self.rfv[x][q];
                for z in 0..4 {
                    let node = q + 1 + z * nq;
                    let idx = kp * node + x;
                    if idx < cell_cnt {
                        arr[idx] = lanes[z] * bg.f[x];
                    }
                }
            }
        }

        // Degenerate residue expectations: for each model position, fill in the
        // ambiguity columns as the bg.f-weighted mean of the matching canonical
        // values. Mirrors esl_abc_FExpectScVec over raw probabilities.
        for pos in 0..=m {
            let row = &mut arr[pos * kp..(pos + 1) * kp];
            for x in (k + 1)..=kp.saturating_sub(3) {
                if !abc.is_residue(x as u8) {
                    continue;
                }
                let mut numer = 0.0_f32;
                let mut denom = 0.0_f32;
                for i in 0..k {
                    if abc.degen[x][i] {
                        numer += row[i] * bg.f[i];
                        denom += bg.f[i];
                    }
                }
                row[x] = if denom > 0.0 { numer / denom } else { 0.0 };
            }
        }

        arr
    }

    /// Return the striped Forward emission odds ratio for match node `k` and
    /// residue code `x`, matching C's `p7_oprofile_FGetEmission()`.
    pub fn fwd_emission_odds(&self, k: usize, x: usize) -> Option<f32> {
        if k == 0 || k > self.m || x >= self.rfv.len() {
            return None;
        }
        let nq = nqf(self.m);
        let q = (k - 1) % nq;
        let z = (k - 1) / nq;
        self.rfv
            .get(x)
            .and_then(|rows| rows.get(q))
            .and_then(|lanes| lanes.get(z))
            .copied()
    }

    /// Update the Forward/Backward match emissions for a new bg distribution.
    ///
    /// Ports `p7_oprofile_UpdateFwdEmissionScores`: rewrites the striped `rfv`
    /// (and its aligned mirror `rfv_a`) in place using precomputed raw
    /// Forward emissions from `get_fwd_emissions`. Reorders the loops over
    /// `(q, x, z)` to minimize working scratch. Used by nhmmer long_target
    /// per-envelope reparameterization.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn update_fwd_emission_scores(
        &mut self,
        bg: &crate::bg::Bg,
        fwd_emissions: &[f32],
        abc: &crate::alphabet::Alphabet,
        mask: Option<&[u8]>,
    ) {
        let m = self.m;
        let kp = self.abc_kp;
        let k = abc.k;
        let nq = nqf(m);

        // Row in sc_arr: for each of the 4 lanes (z), Kp residue scores.
        let mut sc_arr = vec![0.0_f32; kp * 4];

        for q in 0..nq {
            // Canonical residues — compute log(prob / bg.f)
            for x in 0..k {
                for z in 0..4 {
                    let node = q + 1 + z * nq;
                    sc_arr[z * kp + x] = if node <= m {
                        if mask.and_then(|mask| mask.get(node)) == Some(&b'm') {
                            0.0
                        } else {
                            c_log_to_f32((fwd_emissions[kp * node + x] as f64) / (bg.f[x] as f64))
                        }
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                let tmp = [
                    sc_arr[0 * kp + x],
                    sc_arr[1 * kp + x],
                    sc_arr[2 * kp + x],
                    sc_arr[3 * kp + x],
                ];
                let packed = unsafe { esl_sse_expf4(tmp) };
                self.rfv[x][q] = packed;
                self.rfv_a[x][q] = AlignedF32x4::from_array(packed);
            }

            // Gap, nonresidue, missing codes — -infinity.
            for z in 0..4 {
                sc_arr[z * kp + k] = f32::NEG_INFINITY;
                sc_arr[z * kp + kp - 2] = f32::NEG_INFINITY;
                sc_arr[z * kp + kp - 1] = f32::NEG_INFINITY;
            }

            // Ambiguity codes: expectation over canonical codes.
            for z in 0..4 {
                let base = z * kp;
                for x in (k + 1)..=kp.saturating_sub(3) {
                    if !abc.is_residue(x as u8) {
                        continue;
                    }
                    let mut numer = 0.0_f32;
                    let mut denom = 0.0_f32;
                    for i in 0..k {
                        if abc.degen[x][i] {
                            numer += sc_arr[base + i] * bg.f[i];
                            denom += bg.f[i];
                        }
                    }
                    sc_arr[base + x] = if denom > 0.0 { numer / denom } else { 0.0 };
                }
            }

            for x in k..kp {
                let tmp = [
                    sc_arr[0 * kp + x],
                    sc_arr[1 * kp + x],
                    sc_arr[2 * kp + x],
                    sc_arr[3 * kp + x],
                ];
                let packed = unsafe { esl_sse_expf4(tmp) };
                self.rfv[x][q] = packed;
                self.rfv_a[x][q] = AlignedF32x4::from_array(packed);
            }
        }
    }

    /// Rebase pressed emission scores as C nhmmscan does for --bgfile.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn rebase_emissions(
        &mut self,
        old_bg: &crate::bg::Bg,
        new_bg: &crate::bg::Bg,
        abc: &crate::alphabet::Alphabet,
        mask: Option<&[u8]>,
    ) {
        let mut emissions = self.get_fwd_emissions(old_bg, abc);
        if let Some(mask) = mask {
            for (node, row) in emissions.chunks_exact_mut(abc.kp).enumerate().skip(1) {
                if mask.get(node) == Some(&b'm') {
                    row[..abc.k].copy_from_slice(&new_bg.f);
                }
            }
        }
        self.update_fwd_emission_scores(new_bg, &emissions, abc, mask);
        let mut max_score = 0.0_f32;
        for row in emissions.chunks_exact_mut(abc.kp).skip(1) {
            for (value, freq) in row[..abc.k].iter_mut().zip(&new_bg.f) {
                *value = c_log_to_f32(*value as f64 / *freq as f64);
                max_score = max_score.max(*value);
            }
            for x in abc.k..abc.kp {
                row[x] = if abc.is_residue(x as u8) {
                    let mut sum = 0.0_f32;
                    let mut weight = 0.0_f32;
                    for i in 0..abc.k {
                        if abc.degen[x][i] {
                            sum += row[i] * new_bg.f[i];
                            weight += new_bg.f[i];
                        }
                    }
                    sum / weight
                } else {
                    f32::NEG_INFINITY
                };
            }
        }
        self.scale_b = (3.0 / ESL_CONST_LOG2) as f32;
        self.base_b = 190;
        self.bias_b = unbiased_byteify(self.scale_b, -max_score);
        let m = self.m;
        let score = |node: usize, residue: usize| {
            if node <= m {
                emissions[node * abc.kp + residue]
            } else {
                f32::NEG_INFINITY
            }
        };
        let qb = nqb(m);
        let qw = nqw(m);
        for x in 0..abc.kp {
            for (q, stripe) in self.rbv[x].iter_mut().enumerate() {
                *stripe = std::array::from_fn(|z| {
                    biased_byteify(self.scale_b, self.bias_b, score(q + 1 + z * qb, x))
                });
            }
            for (q, stripe) in self.rwv[x].iter_mut().enumerate() {
                *stripe = std::array::from_fn(|z| wordify(self.scale_w, score(q + 1 + z * qw, x)));
            }
        }
        update_ssv_scores(&self.rbv, &mut self.sbv, self.bias_b);
    }

    /// Read an already-quantized Viterbi transition word from the SSE-striped
    /// `twv` layout. Used by wider SIMD restripers to preserve C/SSE word
    /// scores exactly, including `maxval` clamping for II and padding lanes.
    pub fn twv_word_at(&self, node: usize, tsc_type: usize) -> i16 {
        let nq = nqw(self.m);
        let q = (node) % nq;
        let z = (node) / nq;
        if z < 8 && q < self.twv.len() / 8 {
            // Map back: twv layout is [q*7+t] for t=0..6, then DD at 7*nq+q
            let idx = match tsc_type {
                P7P_BM => q * 7 + P7O_BM,
                P7P_MM => q * 7 + P7O_MM,
                P7P_IM => q * 7 + P7O_IM,
                P7P_DM => q * 7 + P7O_DM,
                P7P_MD => q * 7 + P7O_MD,
                P7P_MI => q * 7 + P7O_MI,
                P7P_II => q * 7 + P7O_II,
                P7P_DD => 7 * nq + q,
                _ => return -32768,
            };
            if idx < self.twv.len() && z < 8 {
                return self.twv[idx][z];
            }
        }
        -32768
    }
}

/// Public re-export of `wordify` for use by AVX2/NEON restriping.
/// Mirrors C `wordify`: rounds `scale_w * sc` and saturates to i16 range.
pub fn wordify_pub(scale_w: f32, sc: f32) -> i16 {
    let sc = (scale_w * sc).round();
    if sc >= 32767.0 {
        32767
    } else if sc <= -32768.0 {
        -32768
    } else {
        sc as i16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use std::path::Path;

    /// Smoke test: build an OProfile from a real test HMM and check basic invariants.
    #[test]
    fn test_oprofile_convert() {
        let hmm = crate::hmmfile::read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);
        let mut gm = Profile::new(hmm.m, &abc);
        profile_config(&hmm, &bg, &mut gm, 400, P7_LOCAL).unwrap();

        let om = OProfile::convert_unchecked(&gm);
        assert_eq!(om.m, 20);
        assert!(om.scale_b > 4.0 && om.scale_b < 5.0);
        assert_eq!(om.base_b, 190);
        assert!(om.bias_b > 0);
    }

    /// Validate the striped segment-length macro for byte-precision vectors.
    #[test]
    fn test_nqb() {
        assert_eq!(nqb(20), 2);
        assert_eq!(nqb(16), 2);
        assert_eq!(nqb(17), 2);
        assert_eq!(nqb(32), 2);
        assert_eq!(nqb(33), 3);
        assert_eq!(nqb(100), 7);
    }
}
