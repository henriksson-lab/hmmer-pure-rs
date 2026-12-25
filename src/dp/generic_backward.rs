//! Generic (non-SIMD) Backward algorithm.
//! Direct port of generic_fwdback.c p7_GBackward().

use crate::alphabet::Dsq;
use crate::dp::gmx::*;
use crate::errors::HmmerResult;
use crate::logsum::p7_flogsum;
use crate::profile::*;

/// The Backward algorithm: log-likelihood summed over all completions.
///
/// Standard Backward DP. Given digital sequence `dsq` (1-based, `dsq[1..=L]`),
/// profile `gm`, and DP matrix `gx`, fills `gx` and returns the Backward lod
/// score in nats. Cell `(i,k)` stores the probability of getting *out* of that
/// cell, exclusive of emitting residue `x_i`. Forward and Backward overall
/// scores agree within numerical tolerance. Counterpart of `p7_GBackward`.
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
pub fn g_backward(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> HmmerResult<f32> {
    crate::dp::check_seq_args(dsq, l, gm, gx)?;
    Ok(g_backward_unchecked(dsq, l, gm, gx))
}

/// C: p7_GBackward (generic_fwdback.c)
///
/// [`g_backward`] without its argument checks, for callers that have
/// already validated them (or built them consistently).
pub(crate) fn g_backward_unchecked(dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) -> f32 {
    let m = gm.m;
    if l == 0 {
        // A complete alignment needs at least one match emission.
        gx.dp_mem[..(m + 1) * P7G_NSCELLS].fill(f32::NEG_INFINITY);
        gx.xmx[..P7G_NXCELLS].fill(f32::NEG_INFINITY);
        gx.m = m;
        gx.l = 0;
        return f32::NEG_INFINITY;
    }

    let esc: f32 = if gm.is_local() {
        0.0
    } else {
        f32::NEG_INFINITY
    };

    // Restores the caller's floating point mode on return.
    let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();

    // Initialize row L
    gx.set_xmx(l, P7G_J, f32::NEG_INFINITY);
    gx.set_xmx(l, P7G_B, f32::NEG_INFINITY);
    gx.set_xmx(l, P7G_N, f32::NEG_INFINITY);
    gx.set_xmx(l, P7G_C, gm.xsc[P7P_C][P7P_MOVE]); // C<-T
    gx.set_xmx(l, P7G_E, gx.xmx(l, P7G_C) + gm.xsc[P7P_E][P7P_MOVE]); // E<-C

    gx.set_mmx(l, m, gx.xmx(l, P7G_E));
    gx.set_dmx(l, m, gx.xmx(l, P7G_E));
    gx.set_imx(l, m, f32::NEG_INFINITY);

    for k in (1..m).rev() {
        let mm = p7_flogsum(gx.xmx(l, P7G_E) + esc, gx.dmx(l, k + 1) + gm.tsc(k, P7P_MD));
        gx.set_mmx(l, k, mm);
        let dm = p7_flogsum(gx.xmx(l, P7G_E) + esc, gx.dmx(l, k + 1) + gm.tsc(k, P7P_DD));
        gx.set_dmx(l, k, dm);
        gx.set_imx(l, k, f32::NEG_INFINITY);
    }

    let transitions = gm.tsc.as_chunks::<P7P_NTRANS>().0;
    for i in (1..l).rev() {
        let next_j = gx.xmx(i + 1, P7G_J);
        let next_c = gx.xmx(i + 1, P7G_C);
        let next_n = gx.xmx(i + 1, P7G_N);
        let emissions = gm.rsc[dsq[i + 1] as usize].as_chunks::<P7P_NR>().0;
        let (next, row) = gx.core_rows_for_update(i + 1, i, m);

        let xb = backward_begin(next, transitions, emissions);
        let xj = p7_flogsum(
            next_j + gm.xsc[P7P_J][P7P_LOOP],
            xb + gm.xsc[P7P_J][P7P_MOVE],
        );
        let xc = next_c + gm.xsc[P7P_C][P7P_LOOP];
        let xe = p7_flogsum(xj + gm.xsc[P7P_E][P7P_LOOP], xc + gm.xsc[P7P_E][P7P_MOVE]);
        let xn = p7_flogsum(
            next_n + gm.xsc[P7P_N][P7P_LOOP],
            xb + gm.xsc[P7P_N][P7P_MOVE],
        );

        row[m] = [xe, f32::NEG_INFINITY, xe];
        let exit = xe + esc;
        let mut next_delete = xe;
        for k in (1..m).rev() {
            let from_here = transitions[k];
            let after_match = next[k + 1][P7G_M];
            let after_insert = next[k][P7G_I];
            let match_emission = emissions[k + 1][P7P_MSC];
            let insert_emission = emissions[k][P7P_ISC];

            let mm = p7_flogsum(
                p7_flogsum(
                    after_match + from_here[P7P_MM] + match_emission,
                    after_insert + from_here[P7P_MI] + insert_emission,
                ),
                p7_flogsum(exit, next_delete + from_here[P7P_MD]),
            );
            let im = p7_flogsum(
                after_match + from_here[P7P_IM] + match_emission,
                after_insert + from_here[P7P_II] + insert_emission,
            );
            let dm = p7_flogsum(
                after_match + from_here[P7P_DM] + match_emission,
                p7_flogsum(next_delete + from_here[P7P_DD], exit),
            );
            row[k] = [mm, im, dm];
            next_delete = dm;
        }

        gx.set_xmx(i, P7G_B, xb);
        gx.set_xmx(i, P7G_J, xj);
        gx.set_xmx(i, P7G_C, xc);
        gx.set_xmx(i, P7G_E, xe);
        gx.set_xmx(i, P7G_N, xn);
    }

    // At i=0, only N and B are reachable.
    let emissions = gm.rsc[dsq[1] as usize].as_chunks::<P7P_NR>().0;
    let (first, row_zero) = gx.core_rows_for_update(1, 0, m);
    let xb = backward_begin(first, transitions, emissions);
    row_zero[1..].fill([f32::NEG_INFINITY; P7G_NSCELLS]);
    let xn = p7_flogsum(
        gx.xmx(1, P7G_N) + gm.xsc[P7P_N][P7P_LOOP],
        xb + gm.xsc[P7P_N][P7P_MOVE],
    );
    gx.set_xmx(0, P7G_N, xn);
    gx.set_xmx(0, P7G_B, xb);
    gx.set_xmx(0, P7G_J, f32::NEG_INFINITY);
    gx.set_xmx(0, P7G_C, f32::NEG_INFINITY);
    gx.set_xmx(0, P7G_E, f32::NEG_INFINITY);

    gx.m = m;
    gx.l = l;
    gx.xmx(0, P7G_N)
}

// B can transition to any match state. Sum in increasing node order as in C.
fn backward_begin(
    next: &[[f32; P7G_NSCELLS]],
    transitions: &[[f32; P7P_NTRANS]],
    emissions: &[[f32; P7P_NR]],
) -> f32 {
    let mut begin = next[1][P7G_M] + transitions[0][P7P_BM] + emissions[1][P7P_MSC];
    for k in 2..next.len() {
        begin = p7_flogsum(
            begin,
            next[k][P7G_M] + transitions[k - 1][P7P_BM] + emissions[k][P7P_MSC],
        );
    }
    begin
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use crate::dp::generic_fwdback::g_forward_unchecked;
    use std::path::Path;

    #[test]
    fn empty_sequence_is_unalignable() {
        let hmm = crate::hmmfile::read_first_hmm_file_auto(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);
        let mut gm = Profile::new(hmm.m, &abc);
        crate::profile::profile_config(&hmm, &bg, &mut gm, 1, P7_LOCAL).unwrap();
        let mut gx = Gmx::new(hmm.m + 3, 0);
        gx.dp_mem.fill(1.0);
        gx.xmx.fill(1.0);
        let empty = [crate::alphabet::DSQ_SENTINEL];
        assert_eq!(
            g_backward(&empty, 0, &gm, &mut gx).unwrap(),
            f32::NEG_INFINITY
        );
        assert_eq!((gx.m, gx.l), (hmm.m, 0));
        assert_eq!(gx.special(0, P7G_N), Some(f32::NEG_INFINITY));
        assert_eq!(gx.cell(0, hmm.m, P7G_M), Some(f32::NEG_INFINITY));
    }

    #[test]
    fn test_backward_basic() {
        crate::logsum::p7_flogsuminit();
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

        let mut gx_fwd = Gmx::new(gm.m, l);
        let fwd_sc = g_forward_unchecked(&dsq, l, &gm, &mut gx_fwd);

        let mut gx_bck = Gmx::new(gm.m, l);
        let bck_sc = g_backward_unchecked(&dsq, l, &gm, &mut gx_bck);

        // Forward and Backward should give the same overall score
        assert!(
            (fwd_sc - bck_sc).abs() < 0.1,
            "Forward {} and Backward {} should agree",
            fwd_sc,
            bck_sc
        );
    }
}
