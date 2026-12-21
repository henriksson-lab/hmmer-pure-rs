//! Generic (non-SIMD) MSV (Multi-Segment Viterbi) algorithm.
//! Direct port of generic_msv.c.

#![allow(clippy::needless_range_loop)]

use crate::alphabet::Dsq;
use crate::dp::gmx::*;
use crate::errors::HmmerResult;
use crate::profile::Profile;
use crate::util::cmath::c_logf_to_f32;

/// The MSV score algorithm (slow, correct reference version).
///
/// Calculates the maximal score of ungapped local segment pair alignments,
/// equivalent to setting all MM transitions to 1.0 in a multihit local profile.
/// `dsq` is a 1-based digital sequence (`dsq[1..=L]`); `nu` is the configured
/// expected number of hits (default 2.0). Returns the MSV lod score in nats.
/// CC, NN, JJ transitions are real scores here (unlike the SIMD impls which fix
/// them to 0). Counterpart of `p7_GMSV`.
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
/// `nu` must be at least 1: it determines the mean number of ungapped hits,
/// with 1 disabling the transition to another hit.
///
/// Returns [`HmmerError::InvalidArg`] if `gm` has no nodes or score tables
/// that do not fit `gm.m` and its alphabet, if `dsq` is shorter than `l + 1`
/// or holds a residue code outside the alphabet at `1..=l`, or if `gx` is
/// smaller than `gm.m` by `l`.
///
/// [`HmmerError::InvalidArg`]: crate::errors::HmmerError::InvalidArg
pub fn g_msv(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx, nu: f32) -> HmmerResult<f32> {
    crate::dp::check_seq_args(dsq, l, gm, gx)?;
    Ok(g_msv_unchecked(dsq, l, gm, gx, nu))
}

/// C: p7_GMSV (generic_msv.c)
///
/// [`g_msv`] without its argument checks, for callers that have
/// already validated them (or built them consistently).
pub(crate) fn g_msv_unchecked(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx, nu: f32) -> f32 {
    let m = gm.m;
    let [tloop, tmove, tbmk, tej, tec] = msv_transitions(l, m, nu);

    // Initialization of row 0
    gx.set_xmx(0, P7G_N, 0.0);
    gx.set_xmx(0, P7G_B, tmove);
    gx.set_xmx(0, P7G_E, f32::NEG_INFINITY);
    gx.set_xmx(0, P7G_C, f32::NEG_INFINITY);
    gx.set_xmx(0, P7G_J, f32::NEG_INFINITY);
    for k in 0..=m {
        gx.set_mmx(0, k, f32::NEG_INFINITY);
    }

    // DP recursion
    for i in 1..=l {
        let xi = dsq[i] as usize;

        gx.set_mmx(i, 0, f32::NEG_INFINITY);
        gx.set_xmx(i, P7G_E, f32::NEG_INFINITY);

        for k in 1..=m {
            // Match state: only from previous M or B
            let sc = gx.mmx(i - 1, k - 1).max(gx.xmx(i - 1, P7G_B) + tbmk);
            gx.set_mmx(i, k, gm.msc(k, xi) + sc);

            // E state update
            let e = gx.xmx(i, P7G_E).max(gx.mmx(i, k));
            gx.set_xmx(i, P7G_E, e);
        }

        // Special states
        let j = (gx.xmx(i - 1, P7G_J) + tloop).max(gx.xmx(i, P7G_E) + tej);
        gx.set_xmx(i, P7G_J, j);

        let c = (gx.xmx(i - 1, P7G_C) + tloop).max(gx.xmx(i, P7G_E) + tec);
        gx.set_xmx(i, P7G_C, c);

        gx.set_xmx(i, P7G_N, gx.xmx(i - 1, P7G_N) + tloop);

        let b = (gx.xmx(i, P7G_N) + tmove).max(gx.xmx(i, P7G_J) + tmove);
        gx.set_xmx(i, P7G_B, b);
    }

    gx.m = m;
    gx.l = l;

    gx.xmx(l, P7G_C) + tmove
}

/// Generic MSV when the caller only needs the score. Retain the previous
/// diagonal match value as the current row overwrites it.
pub(crate) fn g_msv_score_only(
    dsq: &[Dsq],
    l: usize,
    gm: &Profile,
    row: &mut Vec<f32>,
    nu: f32,
) -> f32 {
    let [tloop, tmove, tbmk, tej, tec] = msv_transitions(l, gm.m, nu);
    row.clear();
    row.resize(gm.m, f32::NEG_INFINITY);

    let mut n = 0.0;
    let mut b = tmove;
    let mut c = f32::NEG_INFINITY;
    let mut j = f32::NEG_INFINITY;
    for &residue in &dsq[1..=l] {
        let x = residue as usize;
        let mut diag = f32::NEG_INFINITY;
        let mut e = f32::NEG_INFINITY;
        let start = b + tbmk;
        for (k, cell) in row.iter_mut().enumerate() {
            let prev = *cell;
            *cell = gm.msc(k + 1, x) + diag.max(start);
            e = e.max(*cell);
            diag = prev;
        }
        j = (j + tloop).max(e + tej);
        c = (c + tloop).max(e + tec);
        n += tloop;
        b = (n + tmove).max(j + tmove);
    }
    c + tmove
}

fn msv_transitions(l: usize, m: usize, nu: f32) -> [f32; 5] {
    [
        c_logf_to_f32(l as f32 / (l as f32 + 3.0)),
        c_logf_to_f32(3.0_f32 / (l as f32 + 3.0)),
        c_logf_to_f32(2.0_f32 / (m as f32 * (m as f32 + 1.0))),
        c_logf_to_f32((nu - 1.0) / nu),
        c_logf_to_f32(1.0_f32 / nu),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use crate::profile::*;
    use std::path::Path;

    #[test]
    fn test_msv_basic() {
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

        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");
        let l = dsq.len() - 2;

        let mut gx = Gmx::new(gm.m, l);
        let sc = g_msv_unchecked(&dsq, l, &gm, &mut gx, 2.0);

        assert!(sc > 0.0, "MSV score {} should be positive", sc);

        let mut row = vec![f32::INFINITY; gm.m];
        for residues in [b"ACDEFGHIKLMNPQRSTVWY".as_slice(), b"YXCDEFMKT", b"Y", b""] {
            let dsq = abc.digitize(residues);
            for nu in [1.0, 1.5, 2.0] {
                let expected = g_msv_unchecked(&dsq, residues.len(), &gm, &mut gx, nu);
                let score = g_msv_score_only(&dsq, residues.len(), &gm, &mut row, nu);
                assert_eq!(score.to_bits(), expected.to_bits());
            }
        }
    }
}
