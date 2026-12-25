//! Generic (non-SIMD) Forward algorithm.
//! Direct port of generic_fwdback.c.

use crate::alphabet::Dsq;
use crate::dp::gmx::*;
use crate::errors::HmmerResult;
use crate::logsum::p7_flogsum;
use crate::profile::*;

/// The Forward algorithm: total log-likelihood summed over all alignments.
///
/// Standard Forward DP. Given digital sequence `dsq` (1-based, `dsq[1..=L]`),
/// profile `gm`, and DP matrix `gx`, fills `gx` and returns the Forward lod
/// score in nats. Subtract the null-model score and divide by `ln(2)` to
/// obtain a bit score. The log-sum table is (re)initialized internally via
/// `p7_flogsuminit`. Counterpart of `p7_GForward`.
///
/// `l` is the number of target residues (amino acids or nucleotides), excluding
/// sentinels. `dsq` must contain valid digital alphabet codes at `1..=l`, with
/// an unused/sentinel element at index 0. Configure `gm` for this target length
/// before scoring. `gx` must already have capacity for `gm.m` model nodes and
/// `l` residues, including boundary row/column 0; this function does not grow it.
/// The active matrix cells are overwritten. The returned score is in natural-log
/// units; converting a null-corrected score to bits also requires division by
/// `ln(2)`.
///
/// Returns [`HmmerError::InvalidArg`] if `gm` has no nodes or score tables
/// that do not fit `gm.m` and its alphabet, if `dsq` is shorter than `l + 1`
/// or holds a residue code outside the alphabet at `1..=l`, or if `gx` is
/// smaller than `gm.m` by `l`.
///
/// [`HmmerError::InvalidArg`]: crate::errors::HmmerError::InvalidArg
pub fn g_forward(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> HmmerResult<f32> {
    crate::dp::check_seq_args(dsq, l, gm, gx)?;
    Ok(g_forward_unchecked(dsq, l, gm, gx))
}

/// C: p7_GForward (generic_fwdback.c)
///
/// [`g_forward`] without its argument checks, for callers that have
/// already validated them (or built them consistently).
pub(crate) fn g_forward_unchecked(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    g_forward_impl::<false, false>(dsq, l, gm, gx)
}

/// Score without retaining posterior decoding cells. The caller provides a two-row matrix.
pub(crate) fn g_forward_score_only(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    g_forward_impl::<true, false>(dsq, l, gm, gx)
}

/// Track the maximum match score using a two-row matrix.
pub(crate) fn g_hybrid_score_only(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    g_forward_impl::<true, true>(dsq, l, gm, gx)
}

fn g_forward_impl<const ROLLING: bool, const HYBRID: bool>(
    dsq: &[Dsq],
    l: usize,
    gm: &Profile,
    gx: &mut Gmx,
) -> f32 {
    let m = gm.m;
    let esc: f32 = if gm.is_local() {
        0.0
    } else {
        f32::NEG_INFINITY
    };

    // Restores the caller's floating point mode on return.
    let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();

    // Initialization of row 0
    gx.set_xmx(0, P7G_N, 0.0);
    gx.set_xmx(0, P7G_B, gm.xsc[P7P_N][P7P_MOVE]);
    gx.set_xmx(0, P7G_E, f32::NEG_INFINITY);
    gx.set_xmx(0, P7G_C, f32::NEG_INFINITY);
    gx.set_xmx(0, P7G_J, f32::NEG_INFINITY);
    for k in 0..=m {
        gx.set_mmx(0, k, f32::NEG_INFINITY);
        gx.set_imx(0, k, f32::NEG_INFINITY);
        gx.set_dmx(0, k, f32::NEG_INFINITY);
    }

    let transitions = gm.tsc.as_chunks::<P7P_NTRANS>().0;
    // DP recursion
    let mut hybrid = f32::NEG_INFINITY;
    for (pos, &xi) in dsq.iter().enumerate().take(l + 1).skip(1) {
        let (i, prev) = if ROLLING {
            (pos & 1, (pos - 1) & 1)
        } else {
            (pos, pos - 1)
        };
        let prev_begin = gx.xmx(prev, P7G_B);
        let emissions = gm.rsc[xi as usize].as_chunks::<P7P_NR>().0;
        let (previous, row) = gx.core_rows_for_update(prev, i, m);
        row[0] = [f32::NEG_INFINITY; P7G_NSCELLS];

        let mut left_match = f32::NEG_INFINITY;
        let mut left_delete = f32::NEG_INFINITY;
        let mut end = f32::NEG_INFINITY;
        for k in 1..m {
            let from_left = transitions[k - 1];
            let from_above = transitions[k];
            let [diag_match, diag_insert, diag_delete] = previous[k - 1];
            let [above_match, above_insert, _] = previous[k];
            let [match_emission, insert_emission] = emissions[k];

            let match_score = p7_flogsum(
                p7_flogsum(
                    diag_match + from_left[P7P_MM],
                    diag_insert + from_left[P7P_IM],
                ),
                p7_flogsum(
                    prev_begin + from_left[P7P_BM],
                    diag_delete + from_left[P7P_DM],
                ),
            ) + match_emission;
            let insert_score = p7_flogsum(
                above_match + from_above[P7P_MI],
                above_insert + from_above[P7P_II],
            ) + insert_emission;
            let delete_score = p7_flogsum(
                left_match + from_left[P7P_MD],
                left_delete + from_left[P7P_DD],
            );
            row[k] = [match_score, insert_score, delete_score];

            if HYBRID {
                hybrid = hybrid.max(match_score);
            }
            // Forward includes D->E.
            end = p7_flogsum(p7_flogsum(match_score + esc, delete_score + esc), end);
            left_match = match_score;
            left_delete = delete_score;
        }

        // The last node has no insert state and may exit into E in any mode.
        let from_left = transitions[m - 1];
        let [diag_match, diag_insert, diag_delete] = previous[m - 1];
        let match_score = p7_flogsum(
            p7_flogsum(
                diag_match + from_left[P7P_MM],
                diag_insert + from_left[P7P_IM],
            ),
            p7_flogsum(
                prev_begin + from_left[P7P_BM],
                diag_delete + from_left[P7P_DM],
            ),
        ) + emissions[m][P7P_MSC];
        let delete_score = p7_flogsum(
            left_match + from_left[P7P_MD],
            left_delete + from_left[P7P_DD],
        );
        row[m] = [match_score, f32::NEG_INFINITY, delete_score];
        if HYBRID {
            hybrid = hybrid.max(match_score);
        }
        let end = p7_flogsum(p7_flogsum(match_score, delete_score), end);
        gx.set_xmx(i, P7G_E, end);

        // J state
        let sc = p7_flogsum(
            gx.xmx(prev, P7G_J) + gm.xsc[P7P_J][P7P_LOOP],
            end + gm.xsc[P7P_E][P7P_LOOP],
        );
        gx.set_xmx(i, P7G_J, sc);

        // C state
        let sc = p7_flogsum(
            gx.xmx(prev, P7G_C) + gm.xsc[P7P_C][P7P_LOOP],
            end + gm.xsc[P7P_E][P7P_MOVE],
        );
        gx.set_xmx(i, P7G_C, sc);

        // N state
        gx.set_xmx(i, P7G_N, gx.xmx(prev, P7G_N) + gm.xsc[P7P_N][P7P_LOOP]);

        // B state
        let sc = p7_flogsum(
            gx.xmx(i, P7G_N) + gm.xsc[P7P_N][P7P_MOVE],
            gx.xmx(i, P7G_J) + gm.xsc[P7P_J][P7P_MOVE],
        );
        gx.set_xmx(i, P7G_B, sc);
    }

    if !ROLLING {
        gx.m = m;
        gx.l = l;
    }
    if HYBRID {
        return hybrid;
    }

    // T state: C->T transition
    let last = if ROLLING { l & 1 } else { l };
    gx.xmx(last, P7G_C) + gm.xsc[P7P_C][P7P_MOVE]
}

/// The Hybrid algorithm: run Forward, then return the maximum Match-state
/// value in the Forward matrix. Counterpart of `p7_GHybrid`.
///
/// `l` is the number of target residues (amino acids or nucleotides), excluding
/// sentinels. `dsq` must contain valid digital alphabet codes at `1..=l`, with
/// an unused/sentinel element at index 0. Configure `gm` for this target length
/// before scoring. `gx` must already have capacity for `gm.m` model nodes and
/// `l` residues, including boundary row/column 0; this function does not grow it.
/// The active matrix cells are overwritten. The returned score is in natural-log
/// units; converting a null-corrected score to bits also requires division by
/// `ln(2)`.
///
/// Returns [`HmmerError::InvalidArg`] if `gm` has no nodes or score tables
/// that do not fit `gm.m` and its alphabet, if `dsq` is shorter than `l + 1`
/// or holds a residue code outside the alphabet at `1..=l`, or if `gx` is
/// smaller than `gm.m` by `l`.
///
/// [`HmmerError::InvalidArg`]: crate::errors::HmmerError::InvalidArg
pub fn g_hybrid(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> HmmerResult<f32> {
    crate::dp::check_seq_args(dsq, l, gm, gx)?;
    Ok(g_hybrid_unchecked(dsq, l, gm, gx))
}

/// C: p7_GHybrid (generic_fwdback.c)
///
/// [`g_hybrid`] without its argument checks, for callers that have
/// already validated them (or built them consistently).
pub(crate) fn g_hybrid_unchecked(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    g_forward_impl::<false, true>(dsq, l, gm, gx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use crate::dp::generic_viterbi::{g_viterbi_score_only, g_viterbi_unchecked};
    use std::path::Path;

    #[test]
    fn rolling_scores_match_full_matrices() {
        let hmm = crate::hmmfile::read_first_hmm_file_auto(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);
        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWYXX");
        let mut gm = Profile::new(hmm.m, &abc);
        // The row stride can exceed the active profile width when scratch is reused.
        let mut full = Gmx::new(hmm.m + 3, dsq.len() - 2);
        let mut rolling = Gmx::new(hmm.m + 5, 1);
        for mode in [P7_LOCAL, P7_UNILOCAL, P7_GLOCAL, P7_UNIGLOCAL] {
            crate::profile::profile_config(&hmm, &bg, &mut gm, 21, mode).unwrap();
            for l in [21, 0, 1, 8, 20] {
                let forward = g_forward_unchecked(&dsq, l, &gm, &mut full);
                let mut hybrid = f32::NEG_INFINITY;
                for i in 1..=l {
                    for k in 1..=gm.m {
                        hybrid = hybrid.max(full.mmx(i, k));
                    }
                }
                let viterbi = g_viterbi_unchecked(&dsq, l, &gm, &mut full);
                assert_eq!(
                    g_forward_score_only(&dsq, l, &gm, &mut rolling).to_bits(),
                    forward.to_bits()
                );
                assert_eq!(
                    g_hybrid_score_only(&dsq, l, &gm, &mut rolling).to_bits(),
                    hybrid.to_bits()
                );
                assert_eq!(
                    g_viterbi_score_only(&dsq, l, &gm, &mut rolling).to_bits(),
                    viterbi.to_bits()
                );
            }
        }
    }

    #[test]
    fn test_forward_basic() {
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
        crate::profile::profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL).unwrap();

        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");
        let l = dsq.len() - 2;

        let mut gx = Gmx::new(gm.m, l);
        let fwd_sc = g_forward_unchecked(&dsq, l, &gm, &mut gx);

        // Forward score >= Viterbi score
        let mut gx2 = Gmx::new(gm.m, l);
        let vit_sc = crate::dp::generic_viterbi::g_viterbi_unchecked(&dsq, l, &gm, &mut gx2);
        assert!(
            fwd_sc >= vit_sc - 0.01,
            "Forward {} should be >= Viterbi {}",
            fwd_sc,
            vit_sc
        );
    }

    #[test]
    fn test_hybrid_matches_max_forward_match_cell() {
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
        crate::profile::profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL).unwrap();

        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");
        let l = dsq.len() - 2;
        let mut gx = Gmx::new(gm.m, l);
        let hybrid = g_hybrid_unchecked(&dsq, l, &gm, &mut gx);
        let mut expected = f32::NEG_INFINITY;
        for i in 1..=l {
            for k in 1..=gm.m {
                expected = expected.max(gx.mmx(i, k));
            }
        }
        assert_eq!(hybrid, expected);
        assert!(hybrid.is_finite());
    }
}
