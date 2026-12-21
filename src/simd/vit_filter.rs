//! SSE2-optimized Viterbi filter (int16 precision).
//! Direct port of impl_sse/vitfilter.c p7_ViterbiFilter().
#![allow(clippy::absurd_extreme_comparisons, clippy::needless_range_loop)]

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::sse::*;

use crate::alphabet::Dsq;
use crate::simd::oprofile::*;
use crate::util::cmath::ESL_CONST_LOG2;

/// Result of Viterbi filter.
pub enum VitResult {
    /// Computed Viterbi score in nats; the caller applies the filter threshold.
    Ok(f32),
    /// Score overflowed
    Overflow,
}

/// Calculate an approximate Viterbi score using signed 16-bit precision.
///
/// Striped SIMD Viterbi (Farrar) in reduced precision (signed 16-bit words).
/// Computes an approximation of the Viterbi score for `dsq[1..=l]` against
/// the optimized profile `om`, returning the score in nats.
///
/// The score may overflow on high-scoring sequences (returned as
/// `VitResult::Overflow`) but will not underflow. The profile must be in
/// local or unilocal alignment mode; that's what guarantees limited dynamic
/// range so the int16 arithmetic doesn't underflow.
///
/// # Safety
/// Requires SSE2.
///
/// `l` counts target residues, excluding sentinels. Read residues from
/// `dsq[1..=l]`; index 0 is a sentinel/unused boundary, not a residue.
/// Use codes from the same alphabet as `om`, and update the profile's length
/// configuration for the target before scoring. Scores are returned in nats,
/// prior to null-model subtraction and division by `ln(2)` for bits.
/// The optimized profile must retain the vector dimensions produced by its
/// constructor/conversion, and every residue code must index a stored
/// emission row. The sequence slice must contain all requested positions.
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
pub unsafe fn p7_viterbi_filter(dsq: &[Dsq], l: usize, om: &OProfile) -> VitResult {
    p7_viterbi_filter_with_scratch(dsq, l, om, &mut Vec::new())
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
pub(crate) unsafe fn p7_viterbi_filter_with_scratch(
    dsq: &[Dsq],
    l: usize,
    om: &OProfile,
    dp: &mut Vec<__m128i>,
) -> VitResult {
    let q_count = nqw(om.m);
    let nscells = 3; // M, D, I per q

    // DP row: dp[q*3+0]=M, dp[q*3+1]=D, dp[q*3+2]=I
    let neg_inf = _mm_set1_epi16(i16::MIN);
    dp.clear();
    dp.resize(q_count * nscells, neg_inf);

    let neg_inf_v = {
        let v = _mm_set1_epi16(-32768);
        _mm_srli_si128::<14>(v) // only lowest 2 bytes = -32768, rest = 0
    };

    let mut xn: i16 = om.base_w;
    let mut xb = xn.wrapping_add(om.xw[P7O_N][P7O_MOVE]);
    let mut xj: i16 = -32768;
    let mut xc: i16 = -32768;

    macro_rules! mmx {
        ($q:expr) => {
            dp[$q * nscells + 0]
        };
    }
    macro_rules! dmx {
        ($q:expr) => {
            dp[$q * nscells + 1]
        };
    }
    macro_rules! imx {
        ($q:expr) => {
            dp[$q * nscells + 2]
        };
    }

    for i in 1..=l {
        // C indexes `om->rwv[dsq[i]]` unconditionally (vitfilter.c:127): rwv is
        // filled for all Kp codes (oprofile.rs builds it `for x in 0..kp`), and
        // every valid digital code is < Kp, so the row always exists and the
        // recurrence (and per-row special-state updates) must advance.
        let xi = dsq[i] as usize;
        let rsc = &om.rwv[xi];

        let mut dcv = _mm_set1_epi16(-32768);
        let mut xev = _mm_set1_epi16(-32768);
        let mut dmaxv = _mm_set1_epi16(-32768);
        let xbv = _mm_set1_epi16(xb);

        // Right shift by 1 word (2 bytes), fill with -32768
        let mut mpv = _mm_slli_si128::<2>(mmx!(q_count - 1));
        mpv = _mm_or_si128(mpv, neg_inf_v);
        let mut dpv = _mm_slli_si128::<2>(dmx!(q_count - 1));
        dpv = _mm_or_si128(dpv, neg_inf_v);
        let mut ipv = _mm_slli_si128::<2>(imx!(q_count - 1));
        ipv = _mm_or_si128(ipv, neg_inf_v);

        let mut tsc_idx = 0;

        for q in 0..q_count {
            // Match state: max(B+tBM, M+tMM, I+tIM, D+tDM) + emission
            let tsc_bm = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_mm = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_im = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_dm = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;

            let mut sv = _mm_adds_epi16(xbv, tsc_bm);
            sv = _mm_max_epi16(sv, _mm_adds_epi16(mpv, tsc_mm));
            sv = _mm_max_epi16(sv, _mm_adds_epi16(ipv, tsc_im));
            sv = _mm_max_epi16(sv, _mm_adds_epi16(dpv, tsc_dm));

            let rsc_v = _mm_loadu_si128(rsc[q].as_ptr() as *const __m128i);
            sv = _mm_adds_epi16(sv, rsc_v);
            xev = _mm_max_epi16(xev, sv);

            // Save previous values before overwriting
            mpv = mmx!(q);
            dpv = dmx!(q);
            ipv = imx!(q);

            // Store M and D
            mmx!(q) = sv;
            dmx!(q) = dcv;

            // Calculate next D partially (M->D only)
            let tsc_md = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            dcv = _mm_adds_epi16(sv, tsc_md);
            dmaxv = _mm_max_epi16(dcv, dmaxv);

            // Calculate and store I
            let tsc_mi = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_ii = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let isv = _mm_max_epi16(_mm_adds_epi16(mpv, tsc_mi), _mm_adds_epi16(ipv, tsc_ii));
            imx!(q) = isv;
        }

        // Horizontal max of xEv
        let xe = hmax_epi16(xev);
        if xe >= 32767 {
            return VitResult::Overflow;
        }

        // Special states (scalar)
        xn = xn.wrapping_add(om.xw[P7O_N][P7O_LOOP]);
        xc = max_word_sums(xc, om.xw[P7O_C][P7O_LOOP], xe, om.xw[P7O_E][P7O_MOVE]);
        xj = max_word_sums(xj, om.xw[P7O_J][P7O_LOOP], xe, om.xw[P7O_E][P7O_LOOP]);
        xb = max_word_sums(xj, om.xw[P7O_J][P7O_MOVE], xn, om.xw[P7O_N][P7O_MOVE]);

        // Lazy F loop: check if DD paths need evaluation
        let dmax = hmax_epi16(dmaxv);
        if (dmax as i32) + (om.ddbound_w as i32) > (xb as i32) {
            // Must compute DD paths
            dcv = _mm_slli_si128::<2>(dcv);
            dcv = _mm_or_si128(dcv, neg_inf_v);
            let dd_offset = 7 * q_count;

            for q in 0..q_count {
                dmx!(q) = _mm_max_epi16(dcv, dmx!(q));
                let tsc_dd = _mm_loadu_si128(om.twv[dd_offset + q].as_ptr() as *const __m128i);
                dcv = _mm_adds_epi16(dmx!(q), tsc_dd);
            }

            // Up to 3 more passes for segment boundary improvements
            loop {
                dcv = _mm_slli_si128::<2>(dcv);
                dcv = _mm_or_si128(dcv, neg_inf_v);
                let mut broke = false;
                for q in 0..q_count {
                    if !any_gt_epi16(dcv, dmx!(q)) {
                        broke = true;
                        break;
                    }
                    dmx!(q) = _mm_max_epi16(dcv, dmx!(q));
                    let tsc_dd = _mm_loadu_si128(om.twv[dd_offset + q].as_ptr() as *const __m128i);
                    dcv = _mm_adds_epi16(dmx!(q), tsc_dd);
                }
                if broke {
                    break;
                }
            }
        } else {
            // Just store last M->D partial
            dcv = _mm_slli_si128::<2>(dcv);
            dmx!(0) = _mm_or_si128(dcv, neg_inf_v);
        }
    }

    // Final score: C->T
    if xc > -32768 {
        let mut sc = xc as f32 + om.xw[P7O_C][P7O_MOVE] as f32 - om.base_w as f32;
        sc /= om.scale_w;
        sc -= 3.0; // NN/CC/JJ approximation
        VitResult::Ok(sc)
    } else {
        VitResult::Ok(f32::NEG_INFINITY)
    }
}

/// Finds windows within potentially long sequence blocks with Viterbi scores
/// above threshold (vewy vewy fast, in limited precision).
///
/// Port of `p7_ViterbiFilter_longtarget` (hmmer/src/impl_sse/vitfilter.c:292).
/// Computes the striped 16-bit Viterbi DP across `dsq[1..=l]` and captures
/// the positions at which the E-state score exceeds the threshold required
/// for the supplied P-value (usually p=0.001). The model must be in local or
/// unilocal mode (limited-dynamic-range guarantee).
///
/// After a row's E-state peak crosses the threshold, a window is emitted at
/// that position (peak model position k, length=1) and the M/D/I vectors are
/// reset so the search restarts for the next peak. `filtersc` is the combined
/// (nullsc + bias-scaled) filter score in nats; `p_thresh` is the F2 P-value.
///
/// # Safety
/// Requires SSE2.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
pub(crate) unsafe fn p7_viterbi_filter_longtarget_with_scratch(
    dsq: &[Dsq],
    l: usize,
    om: &OProfile,
    filtersc: f32,
    p_thresh: f64,
    dp: &mut Vec<__m128i>,
) -> Vec<crate::simd::ssv_longtarget::HmmWindow> {
    use crate::simd::ssv_longtarget::HmmWindow;
    use crate::stats::gumbel;

    let q_count = nqw(om.m);
    let nscells = 3;
    let neg_inf = _mm_set1_epi16(i16::MIN);
    dp.clear();
    dp.resize(q_count * nscells, neg_inf);

    // Convert the P-value threshold into a raw int16 E-state score threshold,
    // inverting C's VitFilter bit-score conversion (vitfilter.c:334):
    //   invP = esl_gumbel_invsurv(P, VMU, VLAMBDA)
    // C adds the special-state offsets before rounding and narrows the
    // resulting int to a signed word (vitfilter.c:312,335).
    let inv_p = gumbel::invsurv(
        p_thresh,
        om.evparam[crate::hmm::P7_VMU] as f64,
        om.evparam[crate::hmm::P7_VLAMBDA] as f64,
    );
    let inv_p = inv_p as f32;
    let sc_thresh = longtarget_threshold_word(
        (filtersc as f64 + ESL_CONST_LOG2 * inv_p as f64 + 3.0) * om.scale_w as f64
            - om.xw[P7O_E][P7O_MOVE] as f64
            - om.xw[P7O_C][P7O_MOVE] as f64
            + om.base_w as f64,
    );

    let neg_inf_v = {
        let v = _mm_set1_epi16(-32768);
        _mm_srli_si128::<14>(v)
    };

    let mut xn: i16 = om.base_w;
    let mut xb = xn.wrapping_add(om.xw[P7O_N][P7O_MOVE]);
    let mut xj: i16 = -32768;
    let mut xc: i16 = -32768;

    macro_rules! mmx {
        ($q:expr) => {
            dp[$q * nscells + 0]
        };
    }
    macro_rules! dmx {
        ($q:expr) => {
            dp[$q * nscells + 1]
        };
    }
    macro_rules! imx {
        ($q:expr) => {
            dp[$q * nscells + 2]
        };
    }

    let mut windows: Vec<HmmWindow> = Vec::new();

    for i in 1..=l {
        // C indexes `om->rwv[dsq[i]]` unconditionally (vitfilter.c:127): rwv is
        // filled for all Kp codes (oprofile.rs builds it `for x in 0..kp`), and
        // every valid digital code is < Kp, so the row always exists and the
        // recurrence (and per-row special-state updates) must advance.
        let xi = dsq[i] as usize;
        let rsc = &om.rwv[xi];

        let mut dcv = _mm_set1_epi16(-32768);
        let mut xev = _mm_set1_epi16(-32768);
        let mut dmaxv = _mm_set1_epi16(-32768);
        let xbv = _mm_set1_epi16(xb);

        let mut mpv = _mm_slli_si128::<2>(mmx!(q_count - 1));
        mpv = _mm_or_si128(mpv, neg_inf_v);
        let mut dpv = _mm_slli_si128::<2>(dmx!(q_count - 1));
        dpv = _mm_or_si128(dpv, neg_inf_v);
        let mut ipv = _mm_slli_si128::<2>(imx!(q_count - 1));
        ipv = _mm_or_si128(ipv, neg_inf_v);

        let mut tsc_idx = 0;
        for q in 0..q_count {
            let tsc_bm = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_mm = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_im = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_dm = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;

            let mut sv = _mm_adds_epi16(xbv, tsc_bm);
            sv = _mm_max_epi16(sv, _mm_adds_epi16(mpv, tsc_mm));
            sv = _mm_max_epi16(sv, _mm_adds_epi16(ipv, tsc_im));
            sv = _mm_max_epi16(sv, _mm_adds_epi16(dpv, tsc_dm));

            let rsc_v = _mm_loadu_si128(rsc[q].as_ptr() as *const __m128i);
            sv = _mm_adds_epi16(sv, rsc_v);
            xev = _mm_max_epi16(xev, sv);

            mpv = mmx!(q);
            dpv = dmx!(q);
            ipv = imx!(q);

            mmx!(q) = sv;
            dmx!(q) = dcv;

            let tsc_md = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            dcv = _mm_adds_epi16(sv, tsc_md);
            dmaxv = _mm_max_epi16(dcv, dmaxv);

            let tsc_mi = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let tsc_ii = _mm_loadu_si128(om.twv[tsc_idx].as_ptr() as *const __m128i);
            tsc_idx += 1;
            let isv = _mm_max_epi16(_mm_adds_epi16(mpv, tsc_mi), _mm_adds_epi16(ipv, tsc_ii));
            imx!(q) = isv;
        }

        let xe = hmax_epi16(xev);
        if xe >= sc_thresh {
            // Peak! Add a window at this row and reset the DP state.
            // Find the position k responsible for the peak by un-striping
            // the M stripe that hit the max. Emit one window per matching k
            // (mirrors C loop at vitfilter.c:418-425).
            let mut union_buf = [0i16; 8];
            for q in 0..q_count {
                _mm_storeu_si128(union_buf.as_mut_ptr() as *mut __m128i, mmx!(q));
                for z in 0..8 {
                    if union_buf[z] == xe && (q + q_count * z + 1) <= om.m {
                        let k = q + q_count * z + 1;
                        windows.push(HmmWindow {
                            // C vitfilter.c:423 passes `pos=i` (1-based sequence
                            // position where Vit peak fires).
                            n: i,
                            k,
                            length: 1,
                            score: 0.0,
                            target_len: l,
                            complement: false,
                            // Vit peaks are produced per sub-sequence in the
                            // per-segment RC-local frame; sensible defaults
                            // (one segment, no concatenated-FM flip). See
                            // HmmWindow field docs.
                            id: 0,
                            fm_n: -1,
                            fm_start: -1,
                            fm_bwt_len: 0,
                        });
                    }
                }
                // Reset M/D/I to -infinity so the search restarts.
                mmx!(q) = _mm_set1_epi16(-32768);
                dmx!(q) = _mm_set1_epi16(-32768);
                imx!(q) = _mm_set1_epi16(-32768);
            }
        } else {
            // Normal special-state update and lazy F loop.
            xn = xn.wrapping_add(om.xw[P7O_N][P7O_LOOP]);
            xc = max_word_sums(xc, om.xw[P7O_C][P7O_LOOP], xe, om.xw[P7O_E][P7O_MOVE]);
            xj = max_word_sums(xj, om.xw[P7O_J][P7O_LOOP], xe, om.xw[P7O_E][P7O_LOOP]);
            xb = max_word_sums(xj, om.xw[P7O_J][P7O_MOVE], xn, om.xw[P7O_N][P7O_MOVE]);

            let dmax = hmax_epi16(dmaxv);
            if (dmax as i32) + (om.ddbound_w as i32) > (xb as i32) {
                dcv = _mm_slli_si128::<2>(dcv);
                dcv = _mm_or_si128(dcv, neg_inf_v);
                let dd_offset = 7 * q_count;
                for q in 0..q_count {
                    dmx!(q) = _mm_max_epi16(dcv, dmx!(q));
                    let tsc_dd = _mm_loadu_si128(om.twv[dd_offset + q].as_ptr() as *const __m128i);
                    dcv = _mm_adds_epi16(dmx!(q), tsc_dd);
                }
                loop {
                    dcv = _mm_slli_si128::<2>(dcv);
                    dcv = _mm_or_si128(dcv, neg_inf_v);
                    let mut broke = false;
                    for q in 0..q_count {
                        if !any_gt_epi16(dcv, dmx!(q)) {
                            broke = true;
                            break;
                        }
                        dmx!(q) = _mm_max_epi16(dcv, dmx!(q));
                        let tsc_dd =
                            _mm_loadu_si128(om.twv[dd_offset + q].as_ptr() as *const __m128i);
                        dcv = _mm_adds_epi16(dmx!(q), tsc_dd);
                    }
                    if broke {
                        break;
                    }
                }
            } else {
                dcv = _mm_slli_si128::<2>(dcv);
                dmx!(0) = _mm_or_si128(dcv, neg_inf_v);
            }
        }
    }

    windows
}

#[inline]
fn longtarget_threshold_word(score: f64) -> i16 {
    filter_threshold_int(score) as i16
}

/// Horizontal max of 8 signed int16 elements in an SSE2 vector
/// (Easel `esl_sse_hmax_epi16` equivalent: log2(8)=3 reduction steps).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
unsafe fn hmax_epi16(a: __m128i) -> i16 {
    let a = _mm_max_epi16(
        a,
        _mm_shuffle_epi32::<{ super::shuffle_mask(1, 0, 3, 2) }>(a),
    );
    let a = _mm_max_epi16(
        a,
        _mm_shufflelo_epi16::<{ super::shuffle_mask(1, 0, 3, 2) }>(a),
    );
    let a = _mm_max_epi16(a, _mm_srli_epi32::<16>(a));
    _mm_cvtsi128_si32(a) as i16
}

/// Check if any signed int16 lane of `a` is greater than the corresponding
/// lane of `b`. Used by the lazy-F termination test in Viterbi.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
unsafe fn any_gt_epi16(a: __m128i, b: __m128i) -> bool {
    any_sign_bit(_mm_cmpgt_epi16(a, b))
}

/// C compares the promoted scalar sums and narrows only the winning score.
#[inline(always)]
fn max_word_sums(a: i16, b: i16, c: i16, d: i16) -> i16 {
    (i32::from(a) + i32::from(b)).max(i32::from(c) + i32::from(d)) as i16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use crate::profile::*;
    use std::path::Path;

    #[test]
    fn special_state_maximum_precedes_narrowing() {
        assert_eq!(max_word_sums(i16::MIN, -1, 12000, -4227), 7773);
        assert_eq!(max_word_sums(i16::MAX, 1, 1, 1), i16::MIN);
        assert_eq!(max_word_sums(i16::MIN, -1, i16::MIN, -2), i16::MAX);
    }

    #[test]
    fn longtarget_threshold_wraps_after_rounding() {
        assert_eq!(longtarget_threshold_word(32767.5), i16::MIN);
        assert_eq!(longtarget_threshold_word(-32769.0), i16::MAX);
        assert_eq!(longtarget_threshold_word(f64::NEG_INFINITY), 0);
    }

    /// Smoke test: run `p7_viterbi_filter` on a short non-matching sequence and
    /// confirm a finite score or a clean overflow result.
    #[test]
    fn test_viterbi_filter_basic() {
        if !crate::simd::sse::available() {
            return;
        }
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

        // Test with a non-matching sequence
        let dsq = abc.digitize(b"AAAAAAAAAAGGGGGGGGGG");
        let result = unsafe { p7_viterbi_filter(&dsq, 20, &om) };
        match result {
            VitResult::Ok(sc) => {
                assert!(sc.is_finite(), "Vit score should be finite, got {}", sc);
            }
            VitResult::Overflow => {}
        }
    }
}
