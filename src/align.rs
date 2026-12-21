//! Aligning sequences to a profile HMM: the library form of `hmmalign`.
//!
//! [`align_sequences`] aligns each sequence to the model (Forward/Backward,
//! posterior decoding, maximum expected accuracy traceback) and returns the
//! multiple alignment as an [`Msa`] with per-residue posterior probabilities
//! (`#=GR PP`), their column consensus (`#=GC PP_cons`) and the model's
//! consensus columns (`#=GC RF`). Write it in any format with
//! [`crate::msa::write_msa`]. [`align_sequences_with_mapali`] also includes
//! the alignment the model was built from (`hmmalign --mapali`).
//!
//! C: p7_tracealign_Seqs and its helpers (hmmer/src/p7_tracealign.c), and
//! map_alignment (hmmer/src/hmmalign.c). Moved from `subcmd/hmmalign.rs`.
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, unused_imports)
)]
// Moved verbatim from the CLI (the per-architecture `return`s, C-shaped
// conditionals and trace tuples are kept as they were).
#![allow(
    clippy::needless_return,
    clippy::collapsible_if,
    clippy::type_complexity
)]

use crate::alphabet::Alphabet;
use crate::bg::Bg;
use crate::dp::gmx::Gmx;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::Hmm;
use crate::msa::{Msa, StockholmCutoffs};
use crate::profile::{self, Profile, P7_UNILOCAL};
use crate::sequence::Sequence;
use crate::trace::State;
use crate::{
    dp::generic_backward::g_backward_unchecked,
    dp::generic_decoding::g_decoding_in_place,
    dp::generic_fwdback::g_forward_unchecked,
    dp::generic_optacc::{g_oa_trace_unchecked, g_optimal_accuracy_unchecked},
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::{simd::oprofile::OProfile, simd::probmx::ProbMx};

/// Settings for [`align_sequences`]; `Default` equals the `hmmalign`
/// defaults.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlignOptions {
    /// Drop residues outside the aligned region (`--trim`).
    pub trim: bool,
}

/// Align `sequences` to `hmm` and return the multiple alignment.
///
/// Sequences must be digitized in the model's alphabet (invalid residue
/// codes return [`HmmerError::Alphabet`]). Rows keep each sequence's name,
/// accession and description; the alignment itself is unnamed, as from
/// hmmalign.
///
/// C: p7_tracealign_Seqs (hmmer/src/p7_tracealign.c) as hmmalign.c calls it.
pub fn align_sequences(
    hmm: &Hmm,
    sequences: &[Sequence],
    options: &AlignOptions,
) -> HmmerResult<Msa> {
    let abc = model_alphabet(hmm, sequences)?;
    let bg = Bg::new(&abc);
    Ok(build_text_msa(hmm, &abc, &bg, sequences, options.trim)?.into_msa())
}

/// As [`align_sequences`], with the rows of `mapped`, the alignment `hmm`
/// was built from, placed first and kept as they were (`hmmalign --mapali`).
/// The model must carry the alignment's checksum and column map (hmmbuild
/// records both); a different alignment is rejected
/// ([`HmmerError::Format`]).
///
/// C: map_alignment (hmmer/src/hmmalign.c) followed by p7_tracealign_Seqs
/// over the mapped and new traces.
pub fn align_sequences_with_mapali(
    hmm: &Hmm,
    sequences: &[Sequence],
    mapped: &Msa,
    options: &AlignOptions,
) -> HmmerResult<Msa> {
    let abc = model_alphabet(hmm, sequences)?;
    let bg = Bg::new(&abc);
    Ok(build_text_msa_with_mapali(hmm, &abc, &bg, sequences, mapped, options.trim)?.into_msa())
}

/// C: none (Rust-only). The model's alphabet, after checking every sequence
/// is a valid target in it.
fn model_alphabet(hmm: &Hmm, sequences: &[Sequence]) -> HmmerResult<Alphabet> {
    let abc = hmm.check_shape()?;
    for sq in sequences {
        crate::search::validate_target(sq, &abc)?;
    }
    Ok(abc)
}

struct AlignmentRow {
    name: String,
    acc: Option<String>,
    desc: Option<String>,
    aseq: Vec<u8>,
    ppline: Option<Vec<u8>>,
}

struct TextMsa {
    rows: Vec<AlignmentRow>,
    rfline: Vec<u8>,
    pp_cons: Vec<u8>,
    mm: Option<Vec<u8>>,
}

/// Align every input sequence to `hmm` (Forward/Backward + posterior decoding +
/// optimal accuracy traceback) and stitch the per-sequence traces into a single
/// text MSA, computing per-column PP_cons. Counterpart to the alignment block of
/// `main()` in hmmalign.c when no `--mapali` is supplied.
/// A per-sequence alignment result: the optimal-accuracy traceback and a small
/// per-trace-position posterior vector (`pp_z[z]` = the posterior for the residue
/// emitted at trace position `z`; 0 for non-emitting states).
type AlignedTrace = (crate::trace::Trace, Vec<f32>);

/// Forward/Backward + posterior decoding + optimal-accuracy traceback for every
/// sequence. Mirrors the per-sequence loop in C `p7_tracealign_Seqs`: the DP
/// matrices (and the profile) are allocated ONCE and reused (grown) across
/// sequences via `p7_gmx_GrowTo`-style reuse, so only the trace and a small
/// O(L) posterior vector are retained per sequence — never the O(M*L) matrices.
fn align_traces(
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sequences: &[Sequence],
) -> HmmerResult<Vec<AlignedTrace>> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        return align_traces_optimized(hmm, abc, bg, sequences);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        return align_traces_generic(hmm, abc, bg, sequences);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn align_traces_optimized(
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sequences: &[Sequence],
) -> HmmerResult<Vec<AlignedTrace>> {
    let mut gm = Profile::new(hmm.m, abc);
    profile::profile_config(hmm, bg, &mut gm, 100, P7_UNILOCAL)?;
    let mut om = OProfile::convert_unchecked(&gm);
    let mut fwd = ProbMx::new_full(hmm.m, 0)?;
    let mut bck = ProbMx::new_full(hmm.m, 0)?;
    let mut generic_dp = None;

    let mut out = Vec::with_capacity(sequences.len());
    for sq in sequences {
        if sq.n == 0 {
            out.push(empty_sequence_trace());
            continue;
        }
        om.reconfig_length(sq.n as i32);
        fwd.resize_full(hmm.m, sq.n)?;
        bck.resize_full(hmm.m, sq.n)?;
        let fwd_sc =
            unsafe { crate::simd::fwd_filter::forward_parser_pmx(&sq.dsq, sq.n, &om, &mut fwd) };
        let decoded = unsafe {
            let bck_sc =
                crate::simd::bck_filter::backward_parser_pmx(&sq.dsq, sq.n, &om, fwd_sc, &mut bck);
            fwd_sc.is_finite()
                && bck_sc.is_finite()
                && crate::simd::optacc::posterior_decoding_in_place(&fwd, &mut bck, &om)
        };
        if !decoded {
            // In unilocal mode two strong regions can overflow probability-space
            // decoding. C tracealign recomputes this sequence in log space.
            let dp = generic_dp.get_or_insert_with(|| std::array::from_fn(|_| Gmx::new(hmm.m, 0)));
            out.push(align_trace_generic(sq, &mut gm, dp)?);
            continue;
        }
        let mut tr = unsafe {
            crate::simd::optacc::optimal_accuracy_pmx(&om, &bck, &mut fwd);
            crate::simd::optacc::oa_trace_pmx(&om, &bck, &fwd)
        };
        let pp_z = tr
            .pp
            .take()
            .ok_or_else(|| HmmerError::Internal("SIMD alignment trace has no posteriors".into()))?;
        out.push((tr, pp_z));
    }
    Ok(out)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn align_traces_generic(
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sequences: &[Sequence],
) -> HmmerResult<Vec<AlignedTrace>> {
    // Configure the (L-independent) profile scores ONCE; only the length model
    // is updated per sequence via reconfig_length. Mirrors C p7_tracealign_Seqs,
    // which calls p7_ProfileConfig once and p7_ReconfigLength per target.
    let mut gm = Profile::new(hmm.m, abc);
    profile::profile_config(hmm, bg, &mut gm, 100, P7_UNILOCAL)?;
    let mut dp = std::array::from_fn(|_| Gmx::new(hmm.m, 0));

    let mut out = Vec::with_capacity(sequences.len());
    for sq in sequences {
        if sq.n == 0 {
            out.push(empty_sequence_trace());
            continue;
        }
        out.push(align_trace_generic(sq, &mut gm, &mut dp)?);
    }
    Ok(out)
}

fn align_trace_generic(
    sq: &Sequence,
    gm: &mut Profile,
    dp: &mut [Gmx; 2],
) -> HmmerResult<AlignedTrace> {
    profile::reconfig_length(gm, sq.n as i32);
    for matrix in dp.iter_mut() {
        matrix.grow_to(gm.m, sq.n);
    }

    let [fwd, bck] = dp;
    g_forward_unchecked(&sq.dsq, sq.n, gm, fwd);
    g_backward_unchecked(&sq.dsq, sq.n, gm, bck);
    g_decoding_in_place(gm, fwd, bck);
    g_optimal_accuracy_unchecked(gm, bck, fwd);
    let mut tr = g_oa_trace_unchecked(gm, bck, fwd)?;
    let pp_z = tr
        .pp
        .take()
        .ok_or_else(|| HmmerError::Internal("generic alignment trace has no posteriors".into()))?;
    Ok((tr, pp_z))
}

/// C: none (Rust-only)
///
/// The alignment of a sequence with no residues: S N B E C T, which aligns
/// nothing and renders as an all-gap row, as hmmalign prints an empty
/// sequence. The DP kernels need at least one residue, so empty sequences
/// skip them.
fn empty_sequence_trace() -> AlignedTrace {
    let mut tr = crate::trace::Trace::new();
    for st in [State::S, State::N, State::B, State::E, State::C, State::T] {
        tr.append(st, 0, 0);
    }
    let pp_z = vec![0.0; tr.n];
    (tr, pp_z)
}

fn build_text_msa(
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sequences: &[Sequence],
    trim: bool,
) -> HmmerResult<TextMsa> {
    let traces = align_traces(hmm, abc, bg, sequences)?;

    let (inscount, matuse, matmap, alen) =
        map_new_msa(hmm.m, traces.iter().map(|(trace, _)| trace), trim)?;
    let mut rows = Vec::with_capacity(sequences.len());
    let mut pp_cons_sum = vec![0.0_f32; alen];
    let mut pp_cons_n = vec![0usize; alen];

    for (sq, (tr, pp_z)) in sequences.iter().zip(traces.iter()) {
        let (mut aseq, mut ppline) = make_text_row(abc, sq, tr, pp_z, &matuse, &matmap, alen, trim);
        rejustify_insertions_text(
            abc,
            &mut aseq,
            &mut ppline,
            &inscount,
            &matmap,
            &matuse,
            hmm.m,
        );
        for z in 0..tr.n {
            if tr.st[z] == State::M {
                let apos = matmap[tr.k[z]] - 1;
                pp_cons_sum[apos] += pp_z[z].min(1.0);
                pp_cons_n[apos] += 1;
            }
        }
        rows.push(AlignmentRow {
            name: sq.name.clone(),
            acc: (!sq.acc.is_empty()).then(|| sq.acc.clone()),
            desc: (!sq.desc.is_empty()).then(|| sq.desc.clone()),
            aseq,
            ppline: Some(ppline),
        });
    }

    let mut rfline = vec![b'.'; alen];
    for k in 1..=hmm.m {
        if matuse[k] {
            rfline[matmap[k] - 1] = b'x';
        }
    }

    let mut pp_cons = Vec::with_capacity(alen);
    for apos in 0..alen {
        if pp_cons_n[apos] > 0 {
            pp_cons.push(pp_to_byte(pp_cons_sum[apos] / pp_cons_n[apos] as f32));
        } else {
            pp_cons.push(b'.');
        }
    }

    Ok(TextMsa {
        rows,
        rfline,
        pp_cons,
        mm: alignment_model_mask(hmm, &matuse, &matmap, alen),
    })
}

/// Variant of `build_text_msa` that also folds in a previously built `--mapali`
/// MSA. Verifies the HMM checksum/map, computes per-column insert widths spanning
/// both the source MSA and the new traces, then emits a merged alignment. Mirrors
/// the `map_alignment()` + main-loop path in hmmalign.c.
fn build_text_msa_with_mapali(
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sequences: &[Sequence],
    mapped: &Msa,
    trim: bool,
) -> HmmerResult<TextMsa> {
    if hmm.flags & crate::hmm::P7H_CHKSUM == 0 {
        return Err(HmmerError::Format(
            "HMM has no checksum. --mapali unreliable without it.".into(),
        ));
    }
    if hmm.flags & crate::hmm::P7H_MAP == 0 || hmm.map.is_none() {
        return Err(HmmerError::Format(
            "HMM has no map. --mapali can't work without it.".into(),
        ));
    }
    let checksum = crate::msa::checksum(mapped, abc);
    if checksum != hmm.checksum {
        return Err(HmmerError::Format(
            "--mapali MSA isn't same as the one HMM came from (checksum mismatch)".into(),
        ));
    }

    let Some(map) = hmm.map.as_ref() else {
        return Err(HmmerError::Format(
            "HMM has no map. --mapali can't work without it.".into(),
        ));
    };
    check_mapali_shape(mapped, map, hmm.m)?;
    let mapped_pairs = faux_from_mapped_msa(mapped, map, abc, hmm.m);
    let traces = align_traces(hmm, abc, bg, sequences)?;

    let all_traces = mapped_pairs
        .iter()
        .map(|(_, trace)| trace)
        .chain(traces.iter().map(|(trace, _)| trace));
    let (inscount, matuse, matmap, alen) = map_new_msa(hmm.m, all_traces, trim)?;

    let mut rows = Vec::with_capacity(mapped.nseq + sequences.len());
    for (sq, tr) in mapped_pairs {
        let (mut aseq, mut ppline) =
            make_text_row(abc, &sq, &tr, &[], &matuse, &matmap, alen, trim);
        rejustify_insertions_text(
            abc,
            &mut aseq,
            &mut ppline,
            &inscount,
            &matmap,
            &matuse,
            hmm.m,
        );
        rows.push(AlignmentRow {
            name: sq.name,
            acc: (!sq.acc.is_empty()).then_some(sq.acc),
            desc: (!sq.desc.is_empty()).then_some(sq.desc),
            aseq,
            ppline: None,
        });
    }

    let mut pp_cons_sum = vec![0.0_f32; alen];
    let mut pp_cons_n = vec![0usize; alen];
    for (sq, (tr, pp_z)) in sequences.iter().zip(traces.iter()) {
        let (mut aseq, mut ppline) = make_text_row(abc, sq, tr, pp_z, &matuse, &matmap, alen, trim);
        rejustify_insertions_text(
            abc,
            &mut aseq,
            &mut ppline,
            &inscount,
            &matmap,
            &matuse,
            hmm.m,
        );
        for z in 0..tr.n {
            if tr.st[z] == State::M {
                let apos = matmap[tr.k[z]] - 1;
                pp_cons_sum[apos] += pp_z[z].min(1.0);
                pp_cons_n[apos] += 1;
            }
        }
        rows.push(AlignmentRow {
            name: sq.name.clone(),
            acc: (!sq.acc.is_empty()).then(|| sq.acc.clone()),
            desc: (!sq.desc.is_empty()).then(|| sq.desc.clone()),
            aseq,
            ppline: Some(ppline),
        });
    }

    let mut rfline = vec![b'.'; alen];
    for k in 1..=hmm.m {
        if matuse[k] {
            rfline[matmap[k] - 1] = b'x';
        }
    }
    let mut pp_cons = Vec::with_capacity(alen);
    for apos in 0..alen {
        if pp_cons_n[apos] > 0 {
            pp_cons.push(pp_to_byte(pp_cons_sum[apos] / pp_cons_n[apos] as f32));
        } else {
            pp_cons.push(b'.');
        }
    }

    Ok(TextMsa {
        rows,
        rfline,
        pp_cons,
        mm: alignment_model_mask(hmm, &matuse, &matmap, alen),
    })
}

/// C: none (Rust-only)
///
/// Check that the `--mapali` alignment's rows and annotation agree with its
/// `nseq`/`alen`, and that the model's map sends each of its `m` nodes to a
/// column of the alignment. The checksum alone does not guarantee this: the
/// map and the alignment's fields can be edited independently.
fn check_mapali_shape(mapped: &Msa, map: &[i32], m: usize) -> HmmerResult<()> {
    let n = mapped.nseq;
    if mapped.aseq.len() != n
        || mapped.sqname.len() < n
        || mapped.sqacc.len() < n
        || mapped.sqdesc.len() < n
        || mapped.aseq.iter().any(|row| row.len() != mapped.alen)
    {
        return Err(HmmerError::Format(
            "--mapali alignment rows do not match its sequence count and length".into(),
        ));
    }
    let in_range = |&c: &i32| c >= 1 && (c as usize) <= mapped.alen;
    if map.len() <= m || !map[1..=m].iter().all(in_range) {
        return Err(HmmerError::Format(
            "HMM map does not fit the --mapali alignment".into(),
        ));
    }
    Ok(())
}

fn faux_from_mapped_msa(
    mapped: &Msa,
    map: &[i32],
    abc: &Alphabet,
    m: usize,
) -> Vec<(Sequence, crate::trace::Trace)> {
    let mut matassign = vec![false; mapped.alen + 1];
    for k in 1..=m {
        matassign[map[k] as usize] = true;
    }

    (0..mapped.nseq)
        .map(|idx| {
            let mut sq = Sequence::new();
            sq.name = mapped.sqname[idx].clone();
            sq.acc = mapped.sqacc[idx].clone();
            sq.desc = mapped.sqdesc[idx].clone();

            let mut tr = crate::trace::Trace::new();
            tr.append(State::B, 0, 0);

            let mut k = 0usize;
            let mut rpos = 1usize;
            for (apos0, &ch) in mapped.aseq[idx].iter().enumerate() {
                let apos = apos0 + 1;
                let code = abc.digitize_symbol(ch);
                let is_residue = abc.is_residue(code) || code == abc.nonresidue_code();
                let is_gap = matches!(ch, b'-' | b'.' | b'_');
                let is_missing = code == abc.missing_code();

                if matassign[apos] {
                    k += 1;
                    if is_residue {
                        sq.dsq.push(code);
                        tr.append(State::M, k, rpos);
                        rpos += 1;
                    } else if is_gap {
                        tr.append(State::D, k, 0);
                    } else if is_missing {
                        if tr.st.last().copied() != Some(State::X) {
                            tr.append(State::X, k, 0);
                        }
                    }
                } else if is_residue {
                    sq.dsq.push(code);
                    tr.append(State::I, k, rpos);
                    rpos += 1;
                } else if is_missing && tr.st.last().copied() != Some(State::X) {
                    tr.append(State::X, k, 0);
                }
            }

            tr.append(State::E, 0, 0);
            tr.m = k;
            tr.l = mapped.alen;
            sq.n = sq.dsq.len() - 1;
            sq.l = sq.n;
            sq.dsq.push(crate::alphabet::DSQ_SENTINEL);

            (sq, tr)
        })
        .collect()
}

fn alignment_model_mask(
    hmm: &Hmm,
    matuse: &[bool],
    matmap: &[usize],
    alen: usize,
) -> Option<Vec<u8>> {
    let columns = (1..=hmm.m).map(|k| matuse[k].then(|| matmap[k] - 1));
    project_model_mask(hmm, alen, columns)
}

/// C: tracealign.c annotate_mm. The terminal match column keeps the
/// default dot, just as in Easel's Stockholm output from HMMER.
pub(crate) fn project_model_mask(
    hmm: &Hmm,
    alen: usize,
    columns: impl IntoIterator<Item = Option<usize>>,
) -> Option<Vec<u8>> {
    let mask = hmm.mm.as_ref()?;
    let mut annotation = vec![b'.'; alen];
    for (column, &value) in columns
        .into_iter()
        .take(hmm.m.saturating_sub(1))
        .zip(mask.iter().skip(1))
    {
        if let Some(column) = column {
            annotation[column] = value;
        }
    }
    Some(annotation)
}

/// Build the merged-MSA coordinate system (insert widths, matuse flags, matmap,
/// total `alen`) from a set of traces. Mirrors Easel's `esl_msa_MapNew` /
/// HMMER's `p7_tracealign_Seqs()` map-construction step.
fn map_new_msa<'a>(
    m: usize,
    traces: impl IntoIterator<Item = &'a crate::trace::Trace>,
    trim: bool,
) -> HmmerResult<(Vec<usize>, Vec<bool>, Vec<usize>, usize)> {
    let mut inscount = vec![0usize; m + 1];
    let mut matuse = vec![true; m + 1];
    matuse[0] = false;
    let mut insnum = vec![0usize; m + 1];

    for tr in traces {
        insnum.fill(0);
        for z in 1..tr.n {
            match tr.st[z] {
                State::I => insnum[tr.k[z]] += 1,
                State::N if tr.st[z - 1] == State::N => insnum[0] += 1,
                State::C if tr.st[z - 1] == State::C => insnum[m] += 1,
                State::M => matuse[tr.k[z]] = true,
                State::J => {
                    return Err(HmmerError::Internal(
                        "J state in a unihit alignment trace".into(),
                    ))
                }
                _ => {}
            }
        }
        for k in 0..=m {
            inscount[k] = inscount[k].max(insnum[k]);
        }
    }

    if trim {
        inscount[0] = 0;
        inscount[m] = 0;
    }

    let mut matmap = vec![0usize; m + 1];
    let mut alen = inscount[0];
    for k in 1..=m {
        if matuse[k] {
            matmap[k] = alen + 1;
            alen += 1 + inscount[k];
        } else {
            matmap[k] = alen;
            alen += inscount[k];
        }
    }

    Ok((inscount, matuse, matmap, alen))
}

/// Render one sequence's trace as text-aligned residues plus the matching PP
/// (posterior-probability) annotation row, using `matmap` to place match-state
/// residues and contiguous insert positions for I/N/C states.
#[allow(clippy::too_many_arguments)]
fn make_text_row(
    abc: &Alphabet,
    sq: &Sequence,
    tr: &crate::trace::Trace,
    pp_z: &[f32],
    matuse: &[bool],
    matmap: &[usize],
    alen: usize,
    trim: bool,
) -> (Vec<u8>, Vec<u8>) {
    let mut aseq = vec![b'.'; alen];
    let mut ppline = vec![b'.'; alen];
    for k in 1..matuse.len() {
        if matuse[k] {
            aseq[matmap[k] - 1] = b'-';
        }
    }

    let mut apos = 0usize;
    for z in 0..tr.n {
        match tr.st[z] {
            State::M => {
                let idx = matmap[tr.k[z]] - 1;
                aseq[idx] = (abc.sym[sq.dsq[tr.i[z]] as usize] as char).to_ascii_uppercase() as u8;
                if let Some(&pp) = pp_z.get(z) {
                    ppline[idx] = pp_to_byte(pp.min(1.0));
                }
                apos = matmap[tr.k[z]];
            }
            State::D => {
                if matuse[tr.k[z]] {
                    aseq[matmap[tr.k[z]] - 1] = b'-';
                }
                apos = matmap[tr.k[z]];
            }
            State::I => {
                let node = tr.k[z];
                if apos < alen && (!trim || (node != 0 && node != matmap.len() - 1)) {
                    aseq[apos] =
                        (abc.sym[sq.dsq[tr.i[z]] as usize] as char).to_ascii_lowercase() as u8;
                    if let Some(&pp) = pp_z.get(z) {
                        ppline[apos] = pp_to_byte(pp.min(1.0));
                    }
                    apos += 1;
                }
            }
            State::N | State::C => {
                if !trim && tr.i[z] > 0 && apos < alen {
                    aseq[apos] =
                        (abc.sym[sq.dsq[tr.i[z]] as usize] as char).to_ascii_lowercase() as u8;
                    if let Some(&pp) = pp_z.get(z) {
                        ppline[apos] = pp_to_byte(pp.min(1.0));
                    }
                    apos += 1;
                }
            }
            State::E => {
                apos = matmap[matmap.len() - 1];
            }
            State::X if z > 0 && tr.st[z - 1] == State::B => {
                // In a mapped fragment the next state identifies the first
                // match or insert region. M and D will overwrite their own
                // match column when it is present in the fragment.
                apos = matmap[tr.k[z + 1]];
                aseq[..apos].fill(b'~');
            }
            State::X if tr.st.get(z + 1) == Some(&State::E) => {
                aseq[apos..].fill(b'~');
            }
            _ => {}
        }
    }

    (aseq, ppline)
}

/// Right-justify the second half of each insert region in `aseq`/`ppline` so
/// inserts pack toward the flanking match columns. Replicates HMMER's
/// `rejustify_inserts_text` behavior.
fn rejustify_insertions_text(
    abc: &Alphabet,
    aseq: &mut [u8],
    ppline: &mut [u8],
    inserts: &[usize],
    matmap: &[usize],
    matuse: &[bool],
    m: usize,
) {
    // esl_abc_CIsGap / esl_abc_CIsResidue: by the character's code, so `~`
    // (missing data) is neither a gap nor a residue and stays in place.
    let is_text_gap = |c: u8| abc.is_gap(abc.digitize_symbol(c));
    let is_text_residue = |c: u8| abc.is_residue(abc.digitize_symbol(c));

    for k in 0..m {
        if inserts[k] <= 1 {
            continue;
        }

        let start = matmap[k];
        let end = matmap[k + 1] - usize::from(matuse[k + 1]);
        let mut nins = (start..end)
            .filter(|&apos| is_text_residue(aseq[apos]))
            .count();
        if k == 0 {
            nins = 0;
        } else {
            nins /= 2;
        }

        let floor = (start + nins) as isize;
        let mut opos = end as isize - 1;
        let mut npos = end as isize - 1;
        while opos >= floor {
            if is_text_gap(aseq[opos as usize]) {
                opos -= 1;
                continue;
            }
            aseq[npos as usize] = aseq[opos as usize];
            ppline[npos as usize] = ppline[opos as usize];
            opos -= 1;
            npos -= 1;
        }
        while npos >= floor {
            aseq[npos as usize] = b'.';
            ppline[npos as usize] = b'.';
            npos -= 1;
        }
    }
}

/// Convert a posterior probability in [0,1] to its single-character bin
/// (`0`-`9`, `*`, or `.`) used in Stockholm PP annotation lines.
fn pp_to_byte(pp: f32) -> u8 {
    let p = pp.clamp(0.0, 1.0);
    if p >= 0.95 {
        b'*'
    } else if p >= 0.85 {
        b'9'
    } else if p >= 0.75 {
        b'8'
    } else if p >= 0.65 {
        b'7'
    } else if p >= 0.55 {
        b'6'
    } else if p >= 0.45 {
        b'5'
    } else if p >= 0.35 {
        b'4'
    } else if p >= 0.25 {
        b'3'
    } else if p >= 0.15 {
        b'2'
    } else if p >= 0.05 {
        b'1'
    } else if p > 0.0 {
        b'0'
    } else {
        b'.'
    }
}

impl TextMsa {
    /// C: none (Rust-only). The assembled rows as an [`Msa`]; absent
    /// accessions and descriptions become empty strings.
    fn into_msa(self) -> Msa {
        let nseq = self.rows.len();
        let alen = self.rfline.len();
        let mut msa = Msa {
            name: String::new(),
            acc: None,
            desc: None,
            author: None,
            sqname: Vec::with_capacity(nseq),
            sqacc: Vec::with_capacity(nseq),
            sqdesc: Vec::with_capacity(nseq),
            weights: None,
            aseq: Vec::with_capacity(nseq),
            pp: Vec::with_capacity(nseq),
            nseq,
            alen,
            rf: Some(self.rfline),
            mm: self.mm,
            ss_cons: None,
            sa_cons: None,
            pp_cons: Some(self.pp_cons),
            cutoffs: StockholmCutoffs::default(),
        };
        for row in self.rows {
            msa.sqname.push(row.name);
            msa.sqacc.push(row.acc.unwrap_or_default());
            msa.sqdesc.push(row.desc.unwrap_or_default());
            msa.aseq.push(row.aseq);
            msa.pp.push(row.ppline);
        }
        msa
    }
}
