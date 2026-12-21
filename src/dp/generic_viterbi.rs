//! Generic (non-SIMD) Viterbi algorithm.
//! Direct port of generic_viterbi.c.

use crate::alphabet::Dsq;
use crate::dp::gmx::*;
use crate::errors::HmmerResult;
use crate::profile::*;

/// The Viterbi algorithm: maximum-scoring single-path alignment.
///
/// Standard Viterbi DP. Given digital sequence `dsq` (1-based, `dsq[1..=L]`),
/// profile `gm`, and DP matrix `gx`, returns the Viterbi lod score in nats and
/// leaves the filled Viterbi matrix in `gx` (so the caller may then recover the
/// path via `g_trace`). Caller subtracts a null model lod score and converts to
/// bits. Counterpart of `p7_GViterbi`.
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
pub fn g_viterbi(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> HmmerResult<f32> {
    crate::dp::check_seq_args(dsq, l, gm, gx)?;
    Ok(g_viterbi_unchecked(dsq, l, gm, gx))
}

/// C: p7_GViterbi (generic_viterbi.c)
///
/// [`g_viterbi`] without its argument checks, for callers that have
/// already validated them (or built them consistently).
pub(crate) fn g_viterbi_unchecked(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    g_viterbi_impl::<false>(dsq, l, gm, gx)
}

/// Score without retaining traceback cells. The caller provides a two-row matrix.
pub(crate) fn g_viterbi_score_only(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    g_viterbi_impl::<true>(dsq, l, gm, gx)
}

fn g_viterbi_impl<const ROLLING: bool>(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    let m = gm.m;
    let esc: f32 = if gm.is_local() {
        0.0
    } else {
        f32::NEG_INFINITY
    };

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

            let match_score = (diag_match + from_left[P7P_MM])
                .max(diag_insert + from_left[P7P_IM])
                .max(diag_delete + from_left[P7P_DM])
                .max(prev_begin + from_left[P7P_BM])
                + match_emission;
            let insert_score = (above_match + from_above[P7P_MI])
                .max(above_insert + from_above[P7P_II])
                + insert_emission;
            let delete_score =
                (left_match + from_left[P7P_MD]).max(left_delete + from_left[P7P_DD]);
            row[k] = [match_score, insert_score, delete_score];

            // Only the final D_M state can exit to E.
            end = end.max(match_score + esc);
            left_match = match_score;
            left_delete = delete_score;
        }

        // The last node has no insert state and may exit into E in any mode.
        let from_left = transitions[m - 1];
        let [diag_match, diag_insert, diag_delete] = previous[m - 1];
        let match_score = (diag_match + from_left[P7P_MM])
            .max(diag_insert + from_left[P7P_IM])
            .max(diag_delete + from_left[P7P_DM])
            .max(prev_begin + from_left[P7P_BM])
            + emissions[m][P7P_MSC];
        let delete_score = (left_match + from_left[P7P_MD]).max(left_delete + from_left[P7P_DD]);
        row[m] = [match_score, f32::NEG_INFINITY, delete_score];
        let end = end.max(match_score).max(delete_score);
        gx.set_xmx(i, P7G_E, end);

        // Special states
        // J state
        let sc = gx.xmx(prev, P7G_J) + gm.xsc[P7P_J][P7P_LOOP];
        let sc = sc.max(end + gm.xsc[P7P_E][P7P_LOOP]);
        gx.set_xmx(i, P7G_J, sc);

        // C state
        let sc = gx.xmx(prev, P7G_C) + gm.xsc[P7P_C][P7P_LOOP];
        let sc = sc.max(end + gm.xsc[P7P_E][P7P_MOVE]);
        gx.set_xmx(i, P7G_C, sc);

        // N state
        gx.set_xmx(i, P7G_N, gx.xmx(prev, P7G_N) + gm.xsc[P7P_N][P7P_LOOP]);

        // B state
        let sc = gx.xmx(i, P7G_N) + gm.xsc[P7P_N][P7P_MOVE];
        let sc = sc.max(gx.xmx(i, P7G_J) + gm.xsc[P7P_J][P7P_MOVE]);
        gx.set_xmx(i, P7G_B, sc);
    }

    if !ROLLING {
        gx.m = m;
        gx.l = l;
    }

    // T state (not stored): C->T transition
    let last = if ROLLING { l & 1 } else { l };
    gx.xmx(last, P7G_C) + gm.xsc[P7P_C][P7P_MOVE]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use std::path::Path;

    fn setup() -> (crate::hmm::Hmm, Alphabet, Bg, Profile) {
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
        (hmm, abc, bg, gm)
    }

    #[test]
    fn test_viterbi_basic() {
        let (_, abc, _, gm) = setup();

        // Digitize a test sequence
        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");
        let l = dsq.len() - 2; // subtract sentinels

        let mut gx = Gmx::new(gm.m, l);
        let sc = g_viterbi_unchecked(&dsq, l, &gm, &mut gx);

        // Score should be positive for a matching sequence
        assert!(
            sc > 0.0,
            "Viterbi score {} should be positive for matching seq",
            sc
        );
    }
}
