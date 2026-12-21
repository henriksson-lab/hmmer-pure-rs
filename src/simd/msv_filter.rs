//! SSE2-optimized MSV filter.
//! Direct port of impl_sse/msvfilter.c p7_MSVFilter().
#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]

use crate::alphabet::Dsq;
use crate::simd::oprofile::{nqb, OProfile};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::sse::*;

/// Result of the MSV filter: either a finite score or a saturating overflow.
pub enum MsvResult {
    /// Computed MSV score in nats; the caller applies the filter threshold.
    Ok(f32),
    /// Score overflowed (extremely high-scoring hit)
    Overflow,
}

/// Calculate an approximate MSV score using byte precision (C: `p7_MSVFilter`).
///
/// Computes an approximation of the MSV score for digital sequence `dsq` of length `l`
/// using optimized profile `om`. Returns the estimated MSV score in nats, or `Overflow`
/// for very high-scoring sequences (the score may overflow but will not underflow).
///
/// The model may be in any mode because only its match emission scores are used; the
/// MSV filter inherently assumes a multihit local mode and uses its own special state
/// transition scores rather than the scores in the profile.
///
/// # Safety
/// Requires SSE2 support. Caller must verify CPU support.
///
/// `l` counts target residues, excluding sentinels. Read residues from
/// `dsq[1..=l]`; index 0 is a sentinel/unused boundary, not a residue.
/// Use codes from the same alphabet as `om`, and update the profile's length
/// configuration for the target before scoring. Scores are returned in nats,
/// prior to null-model subtraction and division by `ln(2)` for bits.
/// The optimized profile must retain the vector dimensions produced by its
/// constructor/conversion, and every residue code must index a stored
/// emission row. The sequence slice must contain all requested positions.
#[cfg(any(test, feature = "tracehash"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
pub unsafe fn p7_msv_filter(dsq: &[Dsq], l: usize, om: &OProfile) -> MsvResult {
    let q_count = nqb(om.m);

    // C p7_MSVFilter first tries the highly-optimized SSV filter; if it returns
    // a definitive result (eslOK score or eslERANGE overflow) we return it
    // directly. Only when SSV returns eslENORESULT do we run the full MSV DP.
    // (msvfilter.c:102-104)
    match super::ssv_filter::ssv_filter(dsq, l, om) {
        super::ssv_filter::SsvResult::Ok(sc) => return MsvResult::Ok(sc),
        super::ssv_filter::SsvResult::Overflow => return MsvResult::Overflow,
        super::ssv_filter::SsvResult::NoResult => {}
    }

    let mut dp: Vec<__m128i> = vec![_mm_setzero_si128(); q_count];
    let dp = &mut dp;
    let biasv = _mm_set1_epi8(om.bias_b as i8);
    let basev = _mm_set1_epi8(om.base_b as i8);
    let ceilingv = _mm_cmpeq_epi8(biasv, biasv); // all 0xFF

    let tjbm = om.tjb_b.wrapping_add(om.tbm_b);
    let tjbmv = _mm_set1_epi8(tjbm as i8);
    let tecv = _mm_set1_epi8(om.tec_b as i8);

    let mut xjv = _mm_setzero_si128();
    let mut xbv = _mm_subs_epu8(basev, tjbmv);

    for i in 1..=l {
        // C indexes `om->rbv[dsq[i]]` unconditionally for every residue 1..L:
        // rbv is filled for all Kp codes (oprofile.rs builds it `for x in 0..kp`,
        // covering canonical + degenerate + gap/missing), and every valid digital
        // code is < Kp, so the row always exists and the recurrence must advance.
        // (msvfilter.c:134)
        let xi = dsq[i] as usize;
        let rsc_ptr = om.rbv.get_unchecked(xi).as_ptr();
        let dp_ptr = dp.as_mut_ptr();

        let mut xev = _mm_setzero_si128();

        // Right shift by 1 byte (shift in zero = -infinity in offset arithmetic)
        let mut mpv = _mm_slli_si128::<1>(*dp_ptr.add(q_count - 1));

        for q in 0..q_count {
            // Calculate new M(i,q)
            let mut sv = _mm_max_epu8(mpv, xbv);
            sv = _mm_adds_epu8(sv, biasv);
            // Load emission score and subtract (in offset arithmetic, subtraction = adding score)
            let rsc_v = _mm_loadu_si128((*rsc_ptr.add(q)).as_ptr() as *const __m128i);
            sv = _mm_subs_epu8(sv, rsc_v);
            xev = _mm_max_epu8(xev, sv);

            let cell = dp_ptr.add(q);
            mpv = *cell;
            *cell = sv;
        }

        // Test for overflow
        let tempv = _mm_adds_epu8(xev, biasv);
        let tempv = _mm_cmpeq_epi8(tempv, ceilingv);
        let overflow = any_sign_bit(tempv);

        // Horizontal max across the xEv vector
        let mut tempv = _mm_shuffle_epi32::<{ shuffle_mask(2, 3, 0, 1) }>(xev);
        xev = _mm_max_epu8(xev, tempv);
        tempv = _mm_shuffle_epi32::<{ shuffle_mask(0, 1, 2, 3) }>(xev);
        xev = _mm_max_epu8(xev, tempv);
        tempv = _mm_shufflelo_epi16::<{ shuffle_mask(2, 3, 0, 1) }>(xev);
        xev = _mm_max_epu8(xev, tempv);
        tempv = _mm_srli_si128::<1>(xev);
        xev = _mm_max_epu8(xev, tempv);
        // Broadcast the max to all positions
        xev = _mm_shuffle_epi32::<{ shuffle_mask(0, 0, 0, 0) }>(xev);

        if overflow {
            return MsvResult::Overflow;
        }

        // E->C transition
        xev = _mm_subs_epu8(xev, tecv);
        // J state update
        xjv = _mm_max_epu8(xjv, xev);
        // B state update
        xbv = _mm_max_epu8(basev, xjv);
        xbv = _mm_subs_epu8(xbv, tjbmv);
    }

    // Extract final J value
    let xj = _mm_extract_epi16::<0>(xjv) as u16 as u8;

    finish_msv(xj, om, l != 0)
}

/// Rust helper variant that reuses a caller-owned single DP row.
///
/// Identical math to `p7_msv_filter` but skips the per-call allocation by reusing the
/// caller's `dp` vector. Keep tracehash builds on `p7_msv_filter()` unless a trace proves
/// this allocation change is harmless for exact instrumentation-sensitive comparisons.
///
/// `l` is the number of residues at `dsq[1..=l]`. `dp` may start empty;
/// it is resized and overwritten when the DP recurrence runs, and can
/// be retained across calls. Returned scores are in nats.
///
/// # Safety
/// Requires the CPU support and valid sequence/profile layout documented
/// for `p7_msv_filter`.
#[cfg(any(test, not(feature = "tracehash")))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
pub unsafe fn p7_msv_filter_with_scratch_rust_helper(
    dsq: &[Dsq],
    l: usize,
    om: &OProfile,
    dp: &mut Vec<__m128i>,
) -> MsvResult {
    // C p7_MSVFilter first tries the highly-optimized SSV filter; if it returns
    // a definitive result (eslOK score or eslERANGE overflow) we return it
    // directly. Only when SSV returns eslENORESULT do we run the full MSV DP.
    // (msvfilter.c:102-104)
    match super::ssv_filter::ssv_filter(dsq, l, om) {
        super::ssv_filter::SsvResult::Ok(sc) => return MsvResult::Ok(sc),
        super::ssv_filter::SsvResult::Overflow => return MsvResult::Overflow,
        super::ssv_filter::SsvResult::NoResult => {}
    }

    msv_dp(dsq, l, om, dp, true)
}

/// Runs only the striped MSV dynamic-programming recurrence (C: the body of
/// `p7_MSVFilter` after the `p7_SSVFilter` shortcut), without the SSV pre-filter.
///
/// This is the faithful MSV DP that C falls back to when SSV returns
/// `eslENORESULT`. It is split out so callers (and AVX2 cross-check tests) can
/// exercise the DP directly without the SSV short-circuit.
///
/// # Safety
/// Requires SSE2 support.
///
/// `l` is the number of residues at `dsq[1..=l]`. `dp` may start empty;
/// it is resized and overwritten when the DP recurrence runs, and can
/// be retained across calls. Returned scores are in nats.
///
/// # Safety
/// Requires the CPU support and valid sequence/profile layout documented
/// for `p7_msv_filter`.
#[cfg(test)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
pub unsafe fn p7_msv_filter_dp_only_rust_helper(
    dsq: &[Dsq],
    l: usize,
    om: &OProfile,
    dp: &mut Vec<__m128i>,
) -> MsvResult {
    msv_dp(dsq, l, om, dp, false)
}

#[cfg(any(test, not(feature = "tracehash")))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse2"))]
unsafe fn msv_dp(
    dsq: &[Dsq],
    l: usize,
    om: &OProfile,
    dp: &mut Vec<__m128i>,
    use_ssv_floor: bool,
) -> MsvResult {
    let q_count = nqb(om.m);
    let zerov = _mm_setzero_si128();
    dp.resize(q_count, zerov);
    for v in dp.iter_mut() {
        *v = zerov;
    }

    let biasv = _mm_set1_epi8(om.bias_b as i8);
    let basev = _mm_set1_epi8(om.base_b as i8);
    let ceilingv = _mm_cmpeq_epi8(biasv, biasv); // all 0xFF

    let tjbm = om.tjb_b.wrapping_add(om.tbm_b);
    let tjbmv = _mm_set1_epi8(tjbm as i8);
    let tecv = _mm_set1_epi8(om.tec_b as i8);

    let mut xjv = _mm_setzero_si128();
    let mut xbv = _mm_subs_epu8(basev, tjbmv);

    for i in 1..=l {
        // C indexes `om->rbv[dsq[i]]` unconditionally for every residue 1..L:
        // rbv is filled for all Kp codes (oprofile.rs builds it `for x in 0..kp`,
        // covering canonical + degenerate + gap/missing), and every valid digital
        // code is < Kp, so the row always exists and the recurrence must advance.
        // (msvfilter.c:134)
        let xi = dsq[i] as usize;
        let rsc_ptr = om.rbv.get_unchecked(xi).as_ptr();
        let dp_ptr = dp.as_mut_ptr();

        let mut xev = _mm_setzero_si128();

        // Right shift by 1 byte (shift in zero = -infinity in offset arithmetic)
        let mut mpv = _mm_slli_si128::<1>(*dp_ptr.add(q_count - 1));

        for q in 0..q_count {
            // Calculate new M(i,q)
            let mut sv = _mm_max_epu8(mpv, xbv);
            sv = _mm_adds_epu8(sv, biasv);
            // Load emission score and subtract (in offset arithmetic, subtraction = adding score)
            let rsc_v = _mm_loadu_si128((*rsc_ptr.add(q)).as_ptr() as *const __m128i);
            sv = _mm_subs_epu8(sv, rsc_v);
            xev = _mm_max_epu8(xev, sv);

            let cell = dp_ptr.add(q);
            mpv = *cell;
            *cell = sv;
        }

        // Test for overflow
        let tempv = _mm_adds_epu8(xev, biasv);
        let tempv = _mm_cmpeq_epi8(tempv, ceilingv);
        let overflow = any_sign_bit(tempv);

        // Horizontal max across the xEv vector
        let mut tempv = _mm_shuffle_epi32::<{ shuffle_mask(2, 3, 0, 1) }>(xev);
        xev = _mm_max_epu8(xev, tempv);
        tempv = _mm_shuffle_epi32::<{ shuffle_mask(0, 1, 2, 3) }>(xev);
        xev = _mm_max_epu8(xev, tempv);
        tempv = _mm_shufflelo_epi16::<{ shuffle_mask(2, 3, 0, 1) }>(xev);
        xev = _mm_max_epu8(xev, tempv);
        tempv = _mm_srli_si128::<1>(xev);
        xev = _mm_max_epu8(xev, tempv);
        // Broadcast the max to all positions
        xev = _mm_shuffle_epi32::<{ shuffle_mask(0, 0, 0, 0) }>(xev);

        if overflow {
            return MsvResult::Overflow;
        }

        // E->C transition
        xev = _mm_subs_epu8(xev, tecv);
        // J state update
        xjv = _mm_max_epu8(xjv, xev);
        // B state update
        xbv = _mm_max_epu8(basev, xjv);
        xbv = _mm_subs_epu8(xbv, tjbmv);
    }

    // Extract final J value
    let xj = _mm_extract_epi16::<0>(xjv) as u16 as u8;

    finish_msv(xj, om, use_ssv_floor && l != 0)
}

#[inline]
fn finish_msv(xj: u8, om: &OProfile, use_ssv_floor: bool) -> MsvResult {
    let mut xj = i32::from(xj);
    if use_ssv_floor {
        // C's SSV recurrence starts its maximum at the empty diagonal. When
        // MSV finds nothing better and C's byte-range check permits SSV, C
        // returns that baseline score instead of the lower nonempty score.
        let entry = i32::from(om.tjb_b) + i32::from(om.tbm_b);
        let exit = i32::from(om.tec_b);
        let bias = i32::from(om.bias_b);
        let xe = i32::from(om.base_b) - entry;
        let empty_diagonal = xe - exit;
        if xj < empty_diagonal && entry + exit + bias < 127 {
            if xe >= 255 - bias {
                return MsvResult::Overflow;
            }
            xj = empty_diagonal;
        }
    }

    let mut sc = (xj - i32::from(om.tjb_b)) as f32 - om.base_b as f32;
    sc /= om.scale_b;
    sc -= 3.0; // approximate L * log(L/(L+3)) for NN,CC,JJ

    MsvResult::Ok(sc)
}

use super::shuffle_mask;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use crate::profile::*;
    use std::path::Path;

    #[test]
    fn msv_subtracts_the_final_length_cost_without_wrapping() {
        let hmm = crate::hmmfile::read_first_hmm_file_auto(Path::new("test_data/Globin_pfam.hmm"))
            .unwrap();
        let abc = Alphabet::amino();
        let bg = Bg::new(&abc);
        let length = 19;
        let gm = Profile::from_hmm(&hmm, &bg, length, SearchMode::LocalMultihit).unwrap();
        let om = OProfile::convert_unchecked(&gm);
        let dsq = abc.digitize(&[b'*'; 19]);
        let expected = (-f32::from(om.tjb_b) - f32::from(om.base_b)) / om.scale_b - 3.0;
        let mut dp = Vec::new();

        assert!(
            matches!(unsafe { p7_msv_filter_dp_only_rust_helper(&dsq, length, &om, &mut dp) },
            MsvResult::Ok(score) if score == expected)
        );
    }

    #[test]
    fn striped_ssv_matches_full_msv_with_empty_diagonal() {
        if !crate::simd::sse::available() {
            return;
        }
        let abc = Alphabet::amino();
        let bg = Bg::new(&abc);
        let mut dp = Vec::new();
        let sequence = b"ACDEFGHIKLMNPQRSTVWYBXZ".repeat(12);
        for hmm in
            crate::hmmfile::read_hmm_file(Path::new("test_data/gecco_cluster1_hmms.hmm")).unwrap()
        {
            let gm = Profile::from_hmm(&hmm, &bg, 100, SearchMode::LocalMultihit).unwrap();
            let mut om = OProfile::convert_unchecked(&gm);
            for len in [1, 16, 57, sequence.len()] {
                om.reconfig_msv_length(len as i32);
                let dsq = abc.digitize(&sequence[..len]);
                let actual =
                    unsafe { p7_msv_filter_with_scratch_rust_helper(&dsq, len, &om, &mut dp) };
                let expected = unsafe { msv_dp(&dsq, len, &om, &mut dp, true) };
                match (actual, expected) {
                    (MsvResult::Ok(a), MsvResult::Ok(b)) => {
                        assert_eq!(a, b, "{} L={len}", hmm.name)
                    }
                    (MsvResult::Overflow, MsvResult::Overflow) => (),
                    _ => panic!("saturation mismatch for {} L={len}", hmm.name),
                }
            }
        }
    }

    /// Smoke test: MSV filter returns a finite score (or overflow) on a tiny model.
    #[test]
    fn test_msv_filter_basic() {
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
        profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL).unwrap();

        let om = OProfile::convert_unchecked(&gm);
        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");

        let result = unsafe { p7_msv_filter(&dsq, 20, &om) };
        match result {
            MsvResult::Ok(sc) => {
                // MSV score may be negative for short sequences
                assert!(sc.is_finite(), "MSV score {} should be finite", sc);
            }
            MsvResult::Overflow => {
                // Overflow is also acceptable for a perfect match
            }
        }
    }
}
