//! HMM builder — construct profile HMMs from multiple sequence alignments.
//! Simplified port of p7_builder.c and build.c.

use crate::alphabet::{Alphabet, AlphabetType};
use crate::bg::Bg;
use crate::calibrate::CalibrationConfig;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::*;
use crate::msa::{self, Msa};
use crate::prior::PriorStrategy;
use crate::tophits::MsaLayout;
use crate::trace::{State as TraceState, Trace};
use crate::util::random::{esl_rand64_deal, Rand64};
use crate::util::scorematrix::{ScoreMatrix, ScoreMatrixError};

pub const DEFAULT_WINDOW_BETA: f64 = 1e-7;

/// Default PB-weighting config values, mirroring `ESL_MSAWEIGHT_CFG`
/// (esl_msaweight.h:30-37). `ignore_rf` is supplied per-call because the
/// HMMER builder flips it with `--hand` (p7_builder.c:814); the rest are the
/// fixed Easel defaults.
const PB_FRAGTHRESH: f32 = 0.5;
const PB_SYMFRAC: f32 = 0.5;
/// `eslMSAWEIGHT_ALLOW_SAMP` (TRUE): permit the deep-alignment subsampling
/// consensus path. (esl_msaweight.h:33)
const PB_ALLOW_SAMP: bool = true;
/// `eslMSAWEIGHT_SAMPTHRESH` (50000): if `nseq > sampthresh`, determine
/// consensus from a subsample rather than all sequences. (esl_msaweight.h:34)
const PB_SAMPTHRESH: usize = 50000;
/// `eslMSAWEIGHT_NSAMP` (10000): number of sequences in the subsample.
/// (esl_msaweight.h:35)
const PB_NSAMP: usize = 10000;
/// `eslMSAWEIGHT_MAXFRAG` (5000): if the subsample contains more than this
/// many fragments, reject sampling and fall back to all sequences.
/// (esl_msaweight.h:36)
const PB_MAXFRAG: usize = 5000;
/// `eslMSAWEIGHT_RNGSEED` (42): fixed RNG seed for reproducible subsampling.
/// (esl_msaweight.h:37)
const PB_RNGSEED: u64 = 42;

/// C: none (Rust-only)
///
/// Check that an alignment's fields agree with each other: `nseq` rows (and
/// names), every row exactly `alen` symbols that `abc` digitizes (a gap, or
/// a code below `Kp`; whitespace and other ignored characters would shift
/// the columns), and, if present, one supplied weight per sequence. The
/// builder indexes rows by `nseq` and columns by `alen`.
pub(crate) fn check_msa_shape(msa: &Msa, abc: &Alphabet) -> HmmerResult<()> {
    if msa.aseq.len() != msa.nseq || msa.sqname.len() != msa.nseq {
        return Err(HmmerError::Format(format!(
            "alignment has {} rows and {} names, but nseq is {}",
            msa.aseq.len(),
            msa.sqname.len(),
            msa.nseq
        )));
    }
    for (name, row) in msa.sqname.iter().zip(&msa.aseq) {
        if row.len() != msa.alen {
            return Err(HmmerError::Format(format!(
                "alignment row {name} has length {}, expected {}",
                row.len(),
                msa.alen
            )));
        }
        if let Some(&ch) = row
            .iter()
            .find(|&&ch| ch != b'-' && ch != b'.' && abc.digitize_symbol(ch) as usize >= abc.kp)
        {
            return Err(HmmerError::Format(format!(
                "alignment row {name} contains symbol '{}' that is not an aligned residue or gap",
                ch.escape_ascii()
            )));
        }
    }
    if let Some(w) = &msa.weights {
        if w.len() != msa.nseq {
            return Err(HmmerError::Format(format!(
                "alignment has {} sequence weights for {} sequences",
                w.len(),
                msa.nseq
            )));
        }
    }
    Ok(())
}

/// C: none (Rust-only)
///
/// Digitize `msa` into exactly `nseq` rows of `alen + 2` codes (sentinels at
/// both ends), the shape every builder step indexes. For an alignment that
/// passes [`check_msa_shape`] this equals [`Msa::digitize`]; otherwise
/// missing rows or columns and symbols that do not digitize to a code below
/// `Kp` become missing data, so the weighting and architecture helpers that
/// cannot return an error never index out of bounds.
fn digitize_aligned(msa: &Msa, abc: &Alphabet) -> Vec<Vec<u8>> {
    let gap = abc.gap_code();
    let missing = abc.missing_code();
    (0..msa.nseq)
        .map(|idx| {
            let row = msa.aseq.get(idx).map(Vec::as_slice).unwrap_or(&[]);
            let mut dsq = Vec::with_capacity(msa.alen + 2);
            dsq.push(crate::alphabet::DSQ_SENTINEL);
            for col in 0..msa.alen {
                dsq.push(match row.get(col) {
                    Some(b'-' | b'.') => gap,
                    Some(&ch) => {
                        let code = abc.digitize_symbol(ch);
                        if (code as usize) < abc.kp {
                            code
                        } else {
                            missing
                        }
                    }
                    None => missing,
                });
            }
            dsq.push(crate::alphabet::DSQ_SENTINEL);
            dsq
        })
        .collect()
}

/// Henikoff position-based sequence weights, normalized to sum to `nseq`.
///
/// Faithful port of Easel's `esl_msaweight_PB_adv()` (esl_msaweight.c:182) as
/// invoked by the HMMER builder (`relative_weights`, p7_builder.c:809) with the
/// default config. Consensus columns are determined by RF annotation when
/// present and `ignore_rf` is false (i.e. `--hand`); otherwise by the symfrac
/// gap-fraction rule over fragment-aware counts (`consensus_by_all`). Counts
/// are collected with HMMER's fragment-span rule so fragments' external gaps
/// are excluded. The per-residue PB rule `1/(r·ct)`, per-sequence `/rlen`
/// normalization, and final scale-to-`nseq` all match the C exactly.
///
/// The deep-alignment subsampling path (`consensus_by_sample`, nseq > 50000) is
/// reproduced bit-faithfully: it samples `nsamp` sequence indices with Easel's
/// 64-bit Mersenne Twister (`esl_rand64`) + Vitter sequential sampling
/// (`esl_rand64_Deal`), marks fragments by the same span rule, and determines
/// consensus columns from the sample (or rejects when too many fragments are
/// seen, falling back to `consensus_by_all`).
/// Returns one weight per MSA row in input order. `abc` must match the
/// alignment alphabet. Set `ignore_rf` to `false` to use existing RF
/// reference annotation for consensus columns, or `true` to infer columns
/// from the alignment instead.
pub fn pb_weights(msa: &Msa, abc: &Alphabet, ignore_rf: bool) -> Vec<f64> {
    let nseq = msa.nseq;
    let alen = msa.alen;
    let k = abc.k;
    let kp = abc.kp;

    // Contract: single-sequence MSA gets weight 1.0 (esl_msaweight.c:199).
    if nseq == 1 {
        return vec![1.0];
    }
    if nseq == 0 || alen == 0 {
        return vec![1.0; nseq];
    }

    let ax = digitize_aligned(msa, abc);

    // Count matrix ct[apos=0..=alen][a=0..Kp-1]; apos is 1-based, [0][] unused.
    let mut ct = vec![vec![0i32; kp]; alen + 1];
    // Consensus column indices (1-based), in increasing order.
    let mut conscols: Vec<usize> = Vec::with_capacity(alen);

    // Determine consensus columns early if we can. RF takes priority; else, on
    // a deep alignment, sample to determine consensus (esl_msaweight.c:205-207).
    // ncons stays 0 if neither path is used or the sample is rejected.
    if let Some(rf) = msa.rf.as_ref().filter(|_| !ignore_rf) {
        consensus_by_rf(rf, abc, alen, &mut conscols);
    } else if PB_ALLOW_SAMP && nseq > PB_SAMPTHRESH {
        consensus_by_sample(&ax, abc, alen, nseq, &mut ct, &mut conscols);
    }

    // Collect count matrix (over all columns, or only consensus columns if
    // already known), excluding fragments' external gaps.
    collect_counts(&ax, abc, alen, nseq, &conscols, &mut ct);

    // If consensus columns weren't determined yet, do it now from <ct>.
    if conscols.is_empty() {
        consensus_by_all(&ct, abc, alen, &mut conscols);
    }

    // If still nothing, that's pathological -- use all columns.
    if conscols.is_empty() {
        conscols.extend(1..=alen);
    }

    let ncons = conscols.len();

    // Count how many different canonical residues are used in each consensus
    // column: r[j] (esl_msaweight.c:224-231).
    let mut r = vec![0i32; ncons];
    for (j, &apos) in conscols.iter().enumerate() {
        for &count in ct[apos].iter().take(k) {
            if count > 0 {
                r[j] += 1;
            }
        }
    }

    // Bump sequence weights using the PB rule (esl_msaweight.c:234-246).
    let mut weights = vec![0.0_f64; nseq];
    for idx in 0..nseq {
        let mut rlen = 0i32;
        for (j, &apos) in conscols.iter().enumerate() {
            let a = ax[idx][apos] as usize;
            if a < k {
                weights[idx] += 1.0 / (r[j] * ct[apos][a]) as f64;
                rlen += 1;
            }
        }
        if rlen > 0 {
            weights[idx] /= rlen as f64;
        }
    }

    // Normalize to sum to 1, then scale to nseq (esl_vec_DNorm + DScale).
    let sum: f64 = weights.iter().sum();
    if sum != 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        let uniform = 1.0 / nseq as f64;
        weights.fill(uniform);
    }
    for w in &mut weights {
        *w *= nseq as f64;
    }

    weights
}

/// Use RF annotation to define consensus columns (esl_msaweight.c:271).
/// A column is consensus unless its RF character maps to the gap symbol
/// (`esl_abc_CIsGap`). `conscols` is filled with 1-based indices.
fn consensus_by_rf(rf: &[u8], abc: &Alphabet, alen: usize, conscols: &mut Vec<usize>) {
    let gap = abc.gap_code();
    for apos in 1..=alen {
        let c = rf.get(apos - 1).copied().unwrap_or(b' ');
        if abc.digitize_symbol(c) == gap {
            continue;
        }
        conscols.push(apos);
    }
}

/// Use counts from all sequences to determine consensus (esl_msaweight.c:400).
/// A column is consensus if its gap fraction `ct[K]/tot < symfrac`, where
/// `tot` sums symbol codes `0..Kp-2` (residues + gaps, incl. degeneracies,
/// excl. nonresidue/missing). Float arithmetic mirrors the C cast order.
fn consensus_by_all(ct: &[Vec<i32>], abc: &Alphabet, alen: usize, conscols: &mut Vec<usize>) {
    let k = abc.k;
    let kp = abc.kp;
    for (apos, row) in ct.iter().enumerate().take(alen + 1).skip(1) {
        let tot: i32 = row.iter().take(kp - 2).sum();
        if (row[k] as f32 / tot as f32) < PB_SYMFRAC {
            conscols.push(apos);
        }
    }
}

/// Collect the observed symbol-count matrix `ct[apos][a]`, applying HMMER's
/// fragment-span rule so fragments' external (terminal) gaps are not counted
/// (esl_msaweight.c:434). A sequence is a fragment if its aligned span
/// `rpos-lpos+1 < ceil(fragthresh*alen)`; full-length sequences count columns
/// `1..=alen`, fragments only `lpos..=rpos`. If `conscols` is non-empty, only
/// those columns are counted (a pure optimization that matches C).
fn collect_counts(
    ax: &[Vec<u8>],
    abc: &Alphabet,
    alen: usize,
    nseq: usize,
    conscols: &[usize],
    ct: &mut [Vec<i32>],
) {
    // C re-zeros the whole matrix here (esl_mat_ISet, esl_msaweight.c:443), so
    // any counts left over from consensus_by_sample are discarded.
    for row in ct.iter_mut() {
        row.iter_mut().for_each(|c| *c = 0);
    }

    let minspan = (PB_FRAGTHRESH * alen as f32).ceil() as i64;

    let alen_i = alen as i64;
    for ax_seq in ax.iter().take(nseq) {
        // Leftmost / rightmost aligned residue (1..=alen), as 1-based signed
        // indices to mirror C's int loops (lpos may exit at alen+1, rpos at 0).
        let mut lpos: i64 = 1;
        while lpos <= alen_i && !abc.is_residue(ax_seq[lpos as usize]) {
            lpos += 1;
        }
        let mut rpos: i64 = alen_i;
        while rpos >= 1 && !abc.is_residue(ax_seq[rpos as usize]) {
            rpos -= 1;
        }

        // Fragment test: span = rpos-lpos+1. Full-length seqs reset to whole
        // alignment; fragments keep the [lpos,rpos] span. (span <= 0 for the
        // all-gap / empty case, which is < minspan, so treated as a fragment.)
        let span = rpos - lpos + 1;
        if span >= minspan {
            lpos = 1;
            rpos = alen_i;
        }

        if !conscols.is_empty() {
            for &apos in conscols {
                let apos = apos as i64;
                if apos > rpos {
                    break;
                }
                if apos < lpos {
                    continue;
                }
                let a = ax_seq[apos as usize] as usize;
                ct[apos as usize][a] += 1;
            }
        } else {
            let mut apos = lpos;
            while apos <= rpos {
                let a = ax_seq[apos as usize] as usize;
                ct[apos as usize][a] += 1;
                apos += 1;
            }
        }
    }
}

/// Determine consensus columns from a statistical subsample of sequences,
/// for deep alignments (esl_msaweight.c:321, `consensus_by_sample`).
///
/// Faithful port: samples `nsamp` sequence indices (0..nseq-1) without
/// replacement using Easel's 64-bit Mersenne Twister seeded with
/// `eslMSAWEIGHT_RNGSEED` (42) and the Vitter sequential-sampling `Deal`
/// algorithm, then collects observed symbol counts in `ct` over each sampled
/// sequence's fragment span (marking fragments by the `minspan = ceil(fragthresh*alen)`
/// rule). If at most `maxfrag` fragments are seen, consensus columns are those
/// with gap fraction `ct[K]/tot < symfrac`; otherwise sampling is rejected
/// (`conscols` left empty), and the caller falls back to `consensus_by_all`.
///
/// On entry `ct` is overwritten (zeroed then filled); on success `conscols`
/// holds the 1-based consensus-column indices. The `ct` populated here is
/// discarded by `collect_counts`, which re-zeros it — exactly as in C.
fn consensus_by_sample(
    ax: &[Vec<u8>],
    abc: &Alphabet,
    alen: usize,
    nseq: usize,
    ct: &mut [Vec<i32>],
    conscols: &mut Vec<usize>,
) {
    let k = abc.k;
    let kp = abc.kp;

    // Zero ct (esl_mat_ISet, esl_msaweight.c:340).
    for row in ct.iter_mut() {
        row.iter_mut().for_each(|c| *c = 0);
    }

    // Sample nsamp indices in 0..nseq-1, sorted ascending (esl_rand64_Deal).
    let mut rng = Rand64::new(PB_RNGSEED);
    let sampidx = esl_rand64_deal(&mut rng, PB_NSAMP as i64, nseq as i64);

    let minspan = (PB_FRAGTHRESH * alen as f32).ceil() as i64;
    let alen_i = alen as i64;
    let mut nfrag = 0usize;

    for &idx64 in &sampidx {
        let idx = idx64 as usize;
        let ax_seq = &ax[idx];

        let mut lpos: i64 = 1;
        while lpos <= alen_i && !abc.is_residue(ax_seq[lpos as usize]) {
            lpos += 1;
        }
        let mut rpos: i64 = alen_i;
        while rpos >= 1 && !abc.is_residue(ax_seq[rpos as usize]) {
            rpos -= 1;
        }
        if rpos - lpos + 1 < minspan {
            nfrag += 1;
        } else {
            lpos = 1;
            rpos = alen_i;
        }

        let mut apos = lpos;
        while apos <= rpos {
            let a = ax_seq[apos as usize] as usize;
            ct[apos as usize][a] += 1;
            apos += 1;
        }
    }

    if nfrag <= PB_MAXFRAG {
        for (apos, row) in ct.iter().enumerate().take(alen + 1).skip(1) {
            let tot: i32 = row.iter().take(kp - 2).sum();
            if (row[k] as f32 / tot as f32) < PB_SYMFRAC {
                conscols.push(apos);
            }
        }
    }
    // else: too many fragments -> reject; conscols stays empty (eslFAIL path).
}

/// Apply the `#=GC MM` model mask to the digitized alignment in place
/// (`do_modelmask`, build.c:222). In every column marked `'m'`, each non-gap,
/// non-missing residue is rewritten to the degenerate "any" symbol (Kp-3).
/// `ax` rows are 1-based (`ax[seq][1..=alen]`); `msa.mm[apos-1]` is the mask.
fn do_modelmask(ax: &mut [Vec<u8>], abc: &Alphabet, msa: &Msa) {
    let Some(mm) = msa.mm.as_ref() else {
        return;
    };
    let any = abc.unknown_code(); // Kp-3
    let gap = abc.gap_code(); // K
    let missing = abc.missing_code(); // Kp-1
    for apos in 1..=msa.alen {
        if mm.get(apos - 1).copied() != Some(b'm') {
            continue;
        }
        for row in ax.iter_mut() {
            let c = row[apos];
            if c != gap && c != missing {
                row[apos] = any;
            }
        }
    }
}

/// Transfer rf/mm/cs/ca optional annotation from the MSA to the model
/// (`annotate_model`, build.c:338). Each line, if present in the MSA, is
/// emitted as a model array `hmm.X[0..=M]` where index 0 is a leading space
/// and indices 1..=M hold the source character at each successive match
/// column. The MM line maps `'.'` to `'-'` exactly as C does (build.c:360).
/// (The alignment column map is set separately by the caller, matching the
/// `p7H_MAP` portion of annotate_model.)
fn annotate_model(hmm: &mut Hmm, matassign: &[bool], msa: &Msa) {
    let alen = msa.alen;

    if let Some(rf) = msa.rf.as_ref() {
        let mut out = vec![b' '; hmm.m + 2];
        let mut k = 1usize;
        for apos in 1..=alen {
            if matassign[apos - 1] {
                out[k] = rf.get(apos - 1).copied().unwrap_or(b' ');
                k += 1;
            }
        }
        hmm.rf = Some(out);
        hmm.flags |= P7H_RF;
    }

    if let Some(mm) = msa.mm.as_ref() {
        let mut out = vec![b' '; hmm.m + 2];
        let mut k = 1usize;
        for apos in 1..=alen {
            if matassign[apos - 1] {
                let c = mm.get(apos - 1).copied().unwrap_or(b' ');
                out[k] = if c == b'.' { b'-' } else { c };
                k += 1;
            }
        }
        hmm.mm = Some(out);
        hmm.flags |= P7H_MMASK;
    }

    if let Some(ss) = msa.ss_cons.as_ref() {
        let mut out = vec![b' '; hmm.m + 2];
        let mut k = 1usize;
        for apos in 1..=alen {
            if matassign[apos - 1] {
                out[k] = ss.get(apos - 1).copied().unwrap_or(b' ');
                k += 1;
            }
        }
        hmm.cs = Some(out);
        hmm.flags |= P7H_CS;
    }

    if let Some(sa) = msa.sa_cons.as_ref() {
        let mut out = vec![b' '; hmm.m + 2];
        let mut k = 1usize;
        for apos in 1..=alen {
            if matassign[apos - 1] {
                out[k] = sa.get(apos - 1).copied().unwrap_or(b' ');
                k += 1;
            }
        }
        hmm.ca = Some(out);
        hmm.flags |= P7H_CA;
    }
}

fn normalize_weights_to_nseq(weights: &mut [f64], nseq: usize) {
    let sum: f64 = weights.iter().sum();
    if sum > 0.0 {
        let scale = nseq as f64 / sum;
        for weight in weights {
            *weight *= scale;
        }
    } else if nseq > 0 {
        weights.fill(1.0);
    }
}

/// Use MSA-supplied sequence weights exactly as parsed, or 1.0 defaults.
/// The returned vector follows MSA row order and is not renormalized.
/// Supplied weights should have one entry per sequence; the result always
/// has `nseq` entries, missing ones 1.0.
pub fn given_weights(msa: &Msa) -> Vec<f64> {
    let mut weights = msa.weights.clone().unwrap_or_default();
    weights.resize(msa.nseq, 1.0);
    weights
}

/// BLOSUM relative weights: single-linkage cluster at pairwise identity
/// `max_id`, then divide one unit of weight over each cluster.
/// `max_id` is an identity fraction in `[0, 1]`, not a percentage.
/// `abc` must match the MSA alphabet. Pairwise identity counts identical
/// residue-code matches relative to the shorter sequence's residue count.
pub fn blosum_weights(msa: &Msa, abc: &Alphabet, max_id: f64) -> Vec<f64> {
    let nseq = msa.nseq;
    if nseq <= 1 {
        return vec![1.0; nseq];
    }
    let mut dsu = cluster_sequences(msa, abc, max_id);

    let mut cluster_id = vec![usize::MAX; nseq];
    let mut cluster_sizes = Vec::<usize>::new();
    for seq in 0..nseq {
        let root = dsu.find(seq);
        if cluster_id[root] == usize::MAX {
            cluster_id[root] = cluster_sizes.len();
            cluster_sizes.push(0);
        }
        cluster_sizes[cluster_id[root]] += 1;
    }

    let mut weights = vec![0.0; nseq];
    for (seq, weight) in weights.iter_mut().enumerate() {
        let cluster = cluster_id[dsu.find(seq)];
        *weight = 1.0 / cluster_sizes[cluster] as f64;
    }
    normalize_weights_to_nseq(&mut weights, nseq);
    weights
}

/// Number of single-linkage clusters at pairwise identity `max_id`.
///
/// This is the effective-sequence-number calculation used by hmmbuild
/// `--eclust`: any pair with identity >= cutoff links their clusters.
/// `max_id` is an identity fraction in `[0, 1]`, not a percentage.
/// `abc` must match the MSA alphabet. Pairwise identity counts identical
/// residue-code matches relative to the shorter sequence's residue count.
pub fn single_linkage_cluster_count(msa: &Msa, abc: &Alphabet, max_id: f64) -> usize {
    if msa.nseq <= 1 {
        return msa.nseq;
    }
    cluster_sequences(msa, abc, max_id).nclusters
}

fn cluster_sequences(msa: &Msa, abc: &Alphabet, max_id: f64) -> DisjointSet {
    let alignment = AlignmentIdentity::new(msa, abc);
    let mut dsu = DisjointSet::new(msa.nseq);
    for i in 0..msa.nseq {
        let mut left_root = dsu.find(i);
        for j in i + 1..msa.nseq {
            let right_root = dsu.find(j);
            // Pairs already in the same component cannot change the
            // single-linkage clustering.
            if left_root != right_root && alignment.between(i, j) >= max_id {
                left_root = dsu.union_roots(left_root, right_root);
                if dsu.nclusters == 1 {
                    return dsu;
                }
            }
        }
    }
    dsu
}

/// Gerstein/Sonnhammer/Chothia tree weights, using UPGMA over fractional
/// pairwise differences, normalized to sum to `nseq`.
/// The returned vector follows MSA row order; `abc` must match the alignment
/// alphabet. Empty and single-sequence alignments return zero and one
/// weights, respectively.
pub fn gsc_weights(msa: &Msa, abc: &Alphabet) -> Vec<f64> {
    let nseq = msa.nseq;
    if nseq <= 1 {
        return vec![1.0; nseq];
    }
    let alignment = AlignmentIdentity::new(msa, abc);
    let mut distances = PairDistances::new(nseq);
    for i in 0..nseq {
        for j in i + 1..nseq {
            let distance = 1.0 - alignment.between(i, j);
            distances.set(i, j, distance);
        }
    }

    let tree = upgma_tree(distances);
    let mut clade_size = vec![0usize; nseq - 1];
    for node in (0..nseq - 1).rev() {
        clade_size[node] = child_clade_size(tree.left[node], &clade_size)
            + child_clade_size(tree.right[node], &clade_size);
    }

    let mut x = vec![0.0_f64; nseq - 1];
    for node in (0..nseq - 1).rev() {
        x[node] = tree.ld[node] + tree.rd[node];
        if tree.left[node] > 0 {
            x[node] += x[tree.left[node] as usize];
        }
        if tree.right[node] > 0 {
            x[node] += x[tree.right[node] as usize];
        }
    }

    let mut weights = vec![0.0_f64; nseq];
    x[0] = 0.0;
    for node in 0..nseq - 1 {
        let mut lw = tree.ld[node];
        if tree.left[node] > 0 {
            lw += x[tree.left[node] as usize];
        }
        let mut rw = tree.rd[node];
        if tree.right[node] > 0 {
            rw += x[tree.right[node] as usize];
        }

        let (lx, rx) = if lw + rw == 0.0 {
            let left_share =
                child_clade_size(tree.left[node], &clade_size) as f64 / clade_size[node] as f64;
            let right_share =
                child_clade_size(tree.right[node], &clade_size) as f64 / clade_size[node] as f64;
            (x[node] * left_share, x[node] * right_share)
        } else {
            (x[node] * lw / (lw + rw), x[node] * rw / (lw + rw))
        };

        assign_gsc_child_weight(tree.left[node], lx + tree.ld[node], &mut x, &mut weights);
        assign_gsc_child_weight(tree.right[node], rx + tree.rd[node], &mut x, &mut weights);
    }
    normalize_weights_to_nseq(&mut weights, nseq);
    weights
}

struct AlignmentIdentity {
    rows: Vec<Vec<u8>>,
    residue_counts: Vec<usize>,
}

impl AlignmentIdentity {
    fn new(msa: &Msa, abc: &Alphabet) -> Self {
        let mut rows = digitize_aligned(msa, abc);
        let residue_counts = rows
            .iter_mut()
            .map(|row| {
                let mut count = 0;
                for code in row {
                    if abc.is_residue(*code) {
                        count += 1;
                    } else {
                        *code = crate::alphabet::DSQ_SENTINEL;
                    }
                }
                count
            })
            .collect();
        Self {
            rows,
            residue_counts,
        }
    }

    fn between(&self, a: usize, b: usize) -> f64 {
        let denom = self.residue_counts[a].min(self.residue_counts[b]);
        if denom == 0 {
            return 0.0;
        }
        let nid = self.rows[a]
            .iter()
            .zip(&self.rows[b])
            .fold(0usize, |count, (&x, &y)| {
                count + usize::from(x == y && x != crate::alphabet::DSQ_SENTINEL)
            });
        nid as f64 / denom as f64
    }
}

#[derive(Clone)]
struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
    nclusters: usize,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
            nclusters: n,
        }
    }

    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            self.parent[x] = self.find(self.parent[x]);
        }
        self.parent[x]
    }

    fn union_roots(&mut self, mut root_a: usize, mut root_b: usize) -> usize {
        debug_assert_ne!(root_a, root_b);
        if self.rank[root_a] < self.rank[root_b] {
            std::mem::swap(&mut root_a, &mut root_b);
        }
        self.parent[root_b] = root_a;
        self.nclusters -= 1;
        if self.rank[root_a] == self.rank[root_b] {
            self.rank[root_a] += 1;
        }
        root_a
    }
}

struct UpgmaTree {
    left: Vec<i32>,
    right: Vec<i32>,
    ld: Vec<f64>,
    rd: Vec<f64>,
}

/// Store one copy of each symmetric distance, in the same row/column order
/// Easel uses to choose the first minimum. The diagonal is never examined.
struct PairDistances {
    offsets: Vec<usize>,
    values: Vec<f64>,
}

impl PairDistances {
    fn new(n: usize) -> Self {
        let mut offsets = Vec::with_capacity(n);
        let mut len = 0;
        for i in 0..n {
            offsets.push(len);
            len += n - i - 1;
        }
        Self {
            offsets,
            values: vec![0.0; len],
        }
    }

    fn index(&self, a: usize, b: usize) -> usize {
        debug_assert_ne!(a, b);
        let (row, col) = (a.min(b), a.max(b));
        self.offsets[row] + col - row - 1
    }

    fn get(&self, a: usize, b: usize) -> f64 {
        self.values[self.index(a, b)]
    }

    fn set(&mut self, a: usize, b: usize, value: f64) {
        let index = self.index(a, b);
        self.values[index] = value;
    }

    fn swap_indices(&mut self, a: usize, b: usize, n_active: usize) {
        for other in 0..n_active {
            if other != a && other != b {
                let i = self.index(a, other);
                let j = self.index(b, other);
                self.values.swap(i, j);
            }
        }
    }
}

fn upgma_tree(mut distances: PairDistances) -> UpgmaTree {
    let ntaxa = distances.offsets.len();
    let mut idx: Vec<i32> = (0..ntaxa).map(|i| -(i as i32)).collect();
    let mut nin = vec![1usize; ntaxa];
    let mut height = vec![0.0_f64; ntaxa - 1];
    let mut tree = UpgmaTree {
        left: vec![0; ntaxa - 1],
        right: vec![0; ntaxa - 1],
        ld: vec![0.0; ntaxa - 1],
        rd: vec![0.0; ntaxa - 1],
    };

    for n_active in (2..=ntaxa).rev() {
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut min_distance = distances.get(0, 1);
        for row in 0..n_active - 1 {
            let start = distances.offsets[row];
            let active_row = &distances.values[start..start + n_active - row - 1];
            for (offset, &distance) in active_row.iter().enumerate() {
                if distance < min_distance {
                    min_distance = distance;
                    best_i = row;
                    best_j = row + 1 + offset;
                }
            }
        }

        let node = n_active - 2;
        tree.left[node] = idx[best_i];
        tree.right[node] = idx[best_j];
        height[node] = min_distance / 2.0;
        tree.ld[node] = height[node];
        tree.rd[node] = height[node];
        if idx[best_i] > 0 {
            tree.ld[node] = (tree.ld[node] - height[idx[best_i] as usize]).max(0.0);
        }
        if idx[best_j] > 0 {
            tree.rd[node] = (tree.rd[node] - height[idx[best_j] as usize]).max(0.0);
        }

        if best_j != n_active - 1 {
            distances.swap_indices(best_j, n_active - 1, n_active);
            idx.swap(best_j, n_active - 1);
            nin.swap(best_j, n_active - 1);
        }
        if best_i != n_active - 2 {
            distances.swap_indices(best_i, n_active - 2, n_active);
            idx.swap(best_i, n_active - 2);
            nin.swap(best_i, n_active - 2);
        }

        let i = n_active - 2;
        let j = n_active - 1;
        for col in 0..i {
            let distance = (nin[i] as f64 * distances.get(i, col)
                + nin[j] as f64 * distances.get(j, col))
                / (nin[i] + nin[j]) as f64;
            distances.set(i, col, distance);
        }
        nin[i] += nin[j];
        idx[i] = node as i32;
    }

    tree
}

fn child_clade_size(child: i32, clade_size: &[usize]) -> usize {
    if child > 0 {
        clade_size[child as usize]
    } else {
        1
    }
}

fn assign_gsc_child_weight(child: i32, value: f64, x: &mut [f64], weights: &mut [f64]) {
    if child > 0 {
        x[child as usize] = value;
    } else {
        weights[(-child) as usize] = value;
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EffectiveSeqNumber {
    Entropy {
        target_re: Option<f64>,
        target_sigma: Option<f64>,
    },
    EntropyExp {
        target_re: Option<f64>,
        target_sigma: Option<f64>,
    },
    Cluster {
        identity_cutoff: f64,
    },
    None,
    Set(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelativeWeighting {
    PositionBased,
    Gsc,
    Blosum { identity_cutoff: f64 },
    Given,
    None,
}

/// C: none (Rust-only; hmmbuild.c's option table enforces these ranges)
///
/// Check the parameters of the weighting and effective-sequence-number
/// strategies: identity cutoffs (`--wid`, `--eid`) in `[0, 1]`, entropy
/// targets (`--ere`, `--esigma`) positive and finite, a fixed effective
/// sequence number (`--eset`) finite and non-negative.
pub(crate) fn validate_strategies(
    weighting: RelativeWeighting,
    effn: EffectiveSeqNumber,
) -> HmmerResult<()> {
    let unit = |label: &str, v: f64| {
        if (0.0..=1.0).contains(&v) {
            Ok(())
        } else {
            Err(HmmerError::InvalidArg(format!("{label} must be in [0, 1]")))
        }
    };
    let positive = |label: &str, v: Option<f64>| match v {
        Some(v) if !(v > 0.0 && v.is_finite()) => Err(HmmerError::InvalidArg(format!(
            "{label} must be positive and finite"
        ))),
        _ => Ok(()),
    };
    if let RelativeWeighting::Blosum { identity_cutoff } = weighting {
        unit("BLOSUM identity cutoff", identity_cutoff)?;
    }
    match effn {
        EffectiveSeqNumber::Entropy {
            target_re,
            target_sigma,
        }
        | EffectiveSeqNumber::EntropyExp {
            target_re,
            target_sigma,
        } => {
            positive("target relative entropy", target_re)?;
            positive("target sigma", target_sigma)?;
        }
        EffectiveSeqNumber::Cluster { identity_cutoff } => {
            unit("cluster identity cutoff", identity_cutoff)?;
        }
        // C's --eset has no range, but a negative or non-finite count only
        // yields a broken model (NaN EFFN) or an opaque calibration error.
        EffectiveSeqNumber::Set(n) if !(n >= 0.0 && n.is_finite()) => {
            return Err(HmmerError::InvalidArg(
                "effective sequence number must be finite and >= 0".into(),
            ));
        }
        EffectiveSeqNumber::None | EffectiveSeqNumber::Set(_) => {}
    }
    Ok(())
}

/// Derive the builder's alignment-column architecture assignment.
///
/// Returns one byte per alignment column: `x` for match columns and `.` for
/// insert columns. This is the same fragment-marking, weighting, and `--hand`
/// logic used by `build_hmm_from_msa_with_prior()`, exposed so `hmmbuild -O`
/// can write the post-processed MSA that corresponds to the built model.
/// `abc` must match the alignment alphabet. `symfrac` is the minimum
/// weighted residue fraction for selecting a match column in automatic
/// architecture mode (a fraction from 0 to 1). `fragthresh` is the residue
/// length cutoff as a fraction of the alignment length for identifying
/// fragments. With `hand_arch`, RF reference annotation selects match
/// columns when present; otherwise automatic selection is used.
/// `weighting_strategy` determines relative sequence contributions.
pub fn model_mask_from_msa(
    msa: &Msa,
    abc: &Alphabet,
    symfrac: f32,
    fragthresh: f32,
    hand_arch: bool,
    weighting_strategy: RelativeWeighting,
) -> Vec<u8> {
    let weights = alignment_weights(msa, abc, hand_arch, weighting_strategy);
    weighted_model_mask(
        msa,
        abc,
        symfrac,
        f64::from(fragthresh),
        hand_arch,
        &weights,
    )
}

pub(crate) fn weighted_model_mask(
    msa: &Msa,
    abc: &Alphabet,
    symfrac: f32,
    fragthresh: f64,
    hand_arch: bool,
    weights: &[f64],
) -> Vec<u8> {
    let mut ax = digitize_aligned(msa, abc);
    mark_fragments_old(&mut ax, abc, msa.alen, fragthresh);
    model_mask_from_digitized(msa, abc, &ax, weights, symfrac, hand_arch)
}

pub(crate) fn alignment_weights(
    msa: &Msa,
    abc: &Alphabet,
    hand_arch: bool,
    weighting_strategy: RelativeWeighting,
) -> Vec<f64> {
    match weighting_strategy {
        RelativeWeighting::PositionBased => pb_weights(msa, abc, !hand_arch),
        RelativeWeighting::Gsc => gsc_weights(msa, abc),
        RelativeWeighting::Blosum { identity_cutoff } => blosum_weights(msa, abc, identity_cutoff),
        RelativeWeighting::Given => given_weights(msa),
        RelativeWeighting::None => vec![1.0; msa.nseq],
    }
}

/// Return aligned text rows with fragment flanks marked as missing (`~`),
/// matching the `esl_msa_MarkFragments_old()` step in the C builder flow.
/// `fragthresh` is the sequence residue-length cutoff as a fraction of
/// `msa.alen`. Returns one zero-based text row per input row, preserving
/// alignment width. The input MSA is unchanged and `abc` must match it.
pub fn fragment_marked_msa_rows(msa: &Msa, abc: &Alphabet, fragthresh: f32) -> Vec<Vec<u8>> {
    let mut ax = digitize_aligned(msa, abc);
    mark_fragments_old(&mut ax, abc, msa.alen, f64::from(fragthresh));
    let missing = abc.missing_code();
    let mut rows = msa.aseq.clone();
    for (row, ax_row) in rows.iter_mut().zip(&ax) {
        for (apos, ch) in row.iter_mut().enumerate().take(msa.alen) {
            if ax_row[apos + 1] == missing {
                *ch = b'~';
            }
        }
    }
    rows
}

/// Reconstruct the processed text MSA that HMMER's builder saves with
/// `hmmbuild -O`: mark fragments, build doctored faux traces from the assigned
/// match columns, trace-align them, annotate RF, and rejustify insertions.
/// `model_mask` must have one byte per original alignment column, with
/// `x` marking match columns (as returned by [`model_mask_from_msa`]).
/// `fragthresh` uses the same units as [`fragment_marked_msa_rows`]. Returns
/// `(rf_annotation, aligned_rows)` with zero-based text columns; processed
/// width can differ from the original MSA.
pub fn tracealigned_post_msa_rows(
    msa: &Msa,
    abc: &Alphabet,
    model_mask: &[u8],
    fragthresh: f32,
) -> HmmerResult<(Vec<u8>, Vec<Vec<u8>>)> {
    check_msa_shape(msa, abc)?;
    if model_mask.len() != msa.alen {
        return Err(HmmerError::InvalidArg(format!(
            "model mask has {} columns, alignment has {}",
            model_mask.len(),
            msa.alen
        )));
    }
    let mut ax = digitize_aligned(msa, abc);
    mark_fragments_old(&mut ax, abc, msa.alen, f64::from(fragthresh));
    do_modelmask(&mut ax, abc, msa);
    let matassign: Vec<bool> = model_mask.iter().map(|&ch| ch == b'x').collect();
    let traces = faux_trace_from_msa(&ax, &matassign, abc);
    let model_len = matassign.iter().filter(|&&is_match| is_match).count();
    post_msa_rows(abc, &ax, &traces, model_len)
}

fn post_msa_rows(
    abc: &Alphabet,
    ax: &[Vec<u8>],
    traces: &[Trace],
    model_len: usize,
) -> HmmerResult<(Vec<u8>, Vec<Vec<u8>>)> {
    let (inscount, matuse, matmap, alen) = tracealign_map_new_msa(model_len, traces)?;
    let mut rows = tracealign_make_text_rows(abc, ax, traces, &matuse, &matmap, model_len, alen);
    tracealign_rejustify_insertions(abc, &mut rows, &inscount, &matmap, &matuse, model_len);
    let rf = tracealign_rf(model_len, alen, &matuse, &matmap);
    Ok((rf, rows))
}

/// Faux traces from an MSA are single-domain, so a J state is an internal
/// error.
fn tracealign_map_new_msa(m: usize, traces: &[Trace]) -> HmmerResult<MsaLayout> {
    let mut inscount = vec![0usize; m + 1];
    let mut matuse = vec![false; m + 1];
    let mut insnum = vec![0usize; m + 1];

    for tr in traces {
        insnum.fill(0);
        for z in 1..tr.n {
            match tr.st[z] {
                TraceState::I => insnum[tr.k[z]] += 1,
                TraceState::N if tr.st[z - 1] == TraceState::N => insnum[0] += 1,
                TraceState::C if tr.st[z - 1] == TraceState::C => insnum[m] += 1,
                TraceState::M => matuse[tr.k[z]] = true,
                TraceState::J => {
                    return Err(HmmerError::Internal(
                        "J state unsupported in builder MSA reconstruction".to_string(),
                    ))
                }
                _ => {}
            }
        }
        for k in 0..=m {
            inscount[k] = inscount[k].max(insnum[k]);
        }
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

fn tracealign_make_text_rows(
    abc: &Alphabet,
    ax: &[Vec<u8>],
    traces: &[Trace],
    matuse: &[bool],
    matmap: &[usize],
    m: usize,
    alen: usize,
) -> Vec<Vec<u8>> {
    let mut rows = Vec::with_capacity(traces.len());
    for (idx, tr) in traces.iter().enumerate() {
        let mut row = vec![b'.'; alen];
        for k in 1..=m {
            if matuse[k] {
                row[matmap[k] - 1] = b'-';
            }
        }

        let mut apos = 0usize;
        for z in 0..tr.n {
            match tr.st[z] {
                TraceState::M => {
                    row[matmap[tr.k[z]] - 1] =
                        abc.sym[ax[idx][tr.i[z]] as usize].to_ascii_uppercase();
                    apos = matmap[tr.k[z]];
                }
                TraceState::D => {
                    if matuse[tr.k[z]] {
                        row[matmap[tr.k[z]] - 1] = b'-';
                    }
                    apos = matmap[tr.k[z]];
                }
                TraceState::I => {
                    if apos < alen {
                        row[apos] = abc.sym[ax[idx][tr.i[z]] as usize].to_ascii_lowercase();
                        apos += 1;
                    }
                }
                TraceState::N | TraceState::C => {
                    if tr.i[z] > 0 && apos < alen {
                        row[apos] = abc.sym[ax[idx][tr.i[z]] as usize].to_ascii_lowercase();
                        apos += 1;
                    }
                }
                TraceState::E => {
                    apos = matmap[m];
                }
                TraceState::X => {
                    if z > 0 && tr.st[z - 1] == TraceState::B {
                        let next_k = tr.k[z + 1];
                        for ch in row.iter_mut().take(matmap[next_k]) {
                            *ch = b'~';
                        }
                        apos = matmap[next_k];
                    } else if z + 1 < tr.n && tr.st[z + 1] == TraceState::E {
                        for ch in row.iter_mut().take(alen).skip(apos) {
                            *ch = b'~';
                        }
                    }
                }
                _ => {}
            }
        }
        rows.push(row);
    }
    rows
}

fn tracealign_rejustify_insertions(
    abc: &Alphabet,
    rows: &mut [Vec<u8>],
    inserts: &[usize],
    matmap: &[usize],
    matuse: &[bool],
    m: usize,
) {
    let is_residue = |ch: u8| abc.is_residue(abc.digitize_symbol(ch.to_ascii_uppercase()));
    let is_gap = |ch: u8| matches!(ch, b'.' | b'-' | b'_');

    for row in rows {
        for k in 0..m {
            if inserts[k] <= 1 {
                continue;
            }
            let start = matmap[k];
            let end_exclusive = matmap[k + 1] - usize::from(matuse[k + 1]);
            let mut nins = row[start..end_exclusive]
                .iter()
                .filter(|&&ch| is_residue(ch))
                .count();
            if k == 0 {
                nins = 0;
            } else {
                nins /= 2;
            }

            let mut npos = end_exclusive as isize - 1;
            let mut opos = end_exclusive as isize - 1;
            let stop = (start + nins) as isize;
            while opos >= stop {
                if is_gap(row[opos as usize]) {
                    opos -= 1;
                } else {
                    row[npos as usize] = row[opos as usize];
                    npos -= 1;
                    opos -= 1;
                }
            }
            while npos >= stop {
                row[npos as usize] = b'.';
                npos -= 1;
            }
        }
    }
}

fn tracealign_rf(m: usize, alen: usize, matuse: &[bool], matmap: &[usize]) -> Vec<u8> {
    let mut rf = vec![b'.'; alen];
    for k in 1..=m {
        if matuse[k] {
            rf[matmap[k] - 1] = b'x';
        }
    }
    rf
}

/// Build a profile HMM from a multiple sequence alignment.
///
/// Pipeline: PB weights -> mark fragments -> assign match columns
/// (fast architecture, or `--hand` from RF) -> faux trace counts ->
/// effective Neff estimation -> Dirichlet priors ->
/// composition/consensus annotation -> E-value calibration.
/// Counterpart to C's `p7_Builder()` (with `build.c`'s `build_model()`).
/// `abc` must match the alignment alphabet. `symfrac` is the minimum
/// weighted residue fraction for selecting a match column in automatic
/// architecture mode (a fraction from 0 to 1). `fragthresh` is the residue
/// length cutoff as a fraction of the alignment length for identifying
/// fragments. With `hand_arch`, RF reference annotation selects match
/// columns when present; otherwise automatic selection is used.
/// `weighting_strategy` determines relative sequence contributions.
/// `bg` must use the same alphabet. `effn_strategy` determines effective
/// sequence count; `seed` selects the calibration random stream. Returns
/// an annotated model with default priors and calibration settings, or an
/// error if calibration fails. If no match columns are selected, returns
/// an error, as C's `p7_Builder` does.
#[allow(clippy::too_many_arguments)]
pub fn build_hmm_from_msa(
    msa: &Msa,
    abc: &Alphabet,
    bg: &Bg,
    symfrac: f32,
    fragthresh: f32,
    hand_arch: bool,
    weighting_strategy: RelativeWeighting,
    effn_strategy: EffectiveSeqNumber,
    seed: u32,
) -> Result<Hmm, String> {
    build_hmm_from_msa_with_prior(
        msa,
        abc,
        bg,
        symfrac,
        fragthresh,
        hand_arch,
        weighting_strategy,
        effn_strategy,
        PriorStrategy::Default,
        CalibrationConfig::default(),
        seed,
    )
}

/// Build an HMM using explicit prior and calibration settings.
///
/// Alignment, alphabet, architecture, weighting, seed, and error semantics
/// are those of [`build_hmm_from_msa`]. `prior_strategy` selects how weighted
/// counts become probabilities; `calibration_config` controls simulation
/// lengths in residues, sample counts, and Forward tail fraction.
#[allow(clippy::too_many_arguments)]
pub fn build_hmm_from_msa_with_prior(
    msa: &Msa,
    abc: &Alphabet,
    bg: &Bg,
    symfrac: f32,
    fragthresh: f32,
    hand_arch: bool,
    weighting_strategy: RelativeWeighting,
    effn_strategy: EffectiveSeqNumber,
    prior_strategy: PriorStrategy,
    calibration_config: CalibrationConfig,
    seed: u32,
) -> Result<Hmm, String> {
    build_hmm_from_msa_with_prior_and_max_insert(
        msa,
        abc,
        bg,
        symfrac,
        fragthresh,
        hand_arch,
        weighting_strategy,
        effn_strategy,
        prior_strategy,
        calibration_config,
        seed,
        None,
    )
}

/// Build an HMM with explicit priors, calibration, and an optional insertion cap.
///
/// Arguments and errors follow [`build_hmm_from_msa_with_prior`].
/// `max_insert_len` is a residue count: `Some(limit)` caps insert
/// self-transition counts at `limit` times the insert-entry count before
/// parameter estimation. `None` leaves insertion counts unrestricted.
#[allow(clippy::too_many_arguments)]
pub fn build_hmm_from_msa_with_prior_and_max_insert(
    msa: &Msa,
    abc: &Alphabet,
    bg: &Bg,
    symfrac: f32,
    fragthresh: f32,
    hand_arch: bool,
    weighting_strategy: RelativeWeighting,
    effn_strategy: EffectiveSeqNumber,
    prior_strategy: PriorStrategy,
    calibration_config: CalibrationConfig,
    seed: u32,
    max_insert_len: Option<usize>,
) -> Result<Hmm, String> {
    build_msa_model(
        msa,
        abc,
        bg,
        symfrac,
        fragthresh,
        hand_arch,
        weighting_strategy,
        effn_strategy,
        prior_strategy,
        calibration_config,
        seed,
        max_insert_len,
        false,
    )
    .map(|(hmm, _)| hmm)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_msa_model(
    msa: &Msa,
    abc: &Alphabet,
    bg: &Bg,
    symfrac: f32,
    fragthresh: f32,
    hand_arch: bool,
    weighting_strategy: RelativeWeighting,
    effn_strategy: EffectiveSeqNumber,
    prior_strategy: PriorStrategy,
    calibration_config: CalibrationConfig,
    seed: u32,
    max_insert_len: Option<usize>,
    save_processed: bool,
) -> Result<(Hmm, Option<msa::FullStockholm>), String> {
    check_msa_shape(msa, abc).map_err(|e| e.to_string())?;
    // hmmbuild runs in HMMER's floating point mode (impl_Init in main).
    validate_strategies(weighting_strategy, effn_strategy).map_err(|e| e.to_string())?;
    let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
    if bg.f.len() != abc.k {
        return Err("background does not match the alphabet".to_string());
    }
    let k = abc.k;
    let nseq = msa.nseq;

    // Digitize the alignment, then mark fragment flanks as missing data
    // before architecture assignment and faux-trace counting, matching
    // esl_msa_MarkFragments_old() in the C builder flow.
    let mut ax = digitize_aligned(msa, abc);
    let weights = alignment_weights(msa, abc, hand_arch, weighting_strategy);
    mark_fragments_old(&mut ax, abc, msa.alen, f64::from(fragthresh));

    let matassign: Vec<bool> =
        model_mask_from_digitized(msa, abc, &ax, &weights, symfrac, hand_arch)
            .into_iter()
            .map(|sym| sym == b'x')
            .collect();

    // Apply the #=GC MM model mask (do_modelmask, build.c:222): rewrite
    // non-gap residues in 'm'-marked columns to the degenerate "any" symbol
    // (Kp-3) before counting, so those columns get degenerate emission counts.
    // Architecture and weighting above used the unmasked residues, matching C
    // (do_modelmask runs at the top of matassign2hmm, after modelmaking).
    do_modelmask(&mut ax, abc, msa);

    let m = matassign.iter().filter(|&&x| x).count();
    if m == 0 {
        // p7_builder.c:844/851: matassign2hmm's eslENORESULT. The message
        // keeps C's trailing newline (hmmbuild prints it after "build
        // failed: ").
        return Err(if hand_arch && msa.rf.is_some() {
            format!(
                "Alignment {} has no annotated consensus columns - can't build a model.\n",
                msa.name
            )
        } else {
            format!(
                "Alignment {} has no consensus columns w/ > {}% residues - can't build a model.\n",
                msa.name,
                (100.0 * symfrac) as i32
            )
        });
    }

    let mut hmm = Hmm::new(m, abc.abc_type, k);
    hmm.name = msa.name.clone();
    if let Some(ref acc) = msa.acc {
        hmm.acc = Some(acc.clone());
        hmm.flags |= P7H_ACC;
    }
    if let Some(ref desc) = msa.desc {
        hmm.desc = Some(desc.trim_end().to_string()); // p7_hmm_SetDescription chops
        hmm.flags |= P7H_DESC;
    }
    hmm.nseq = nseq as i32;
    hmm.eff_nseq = nseq as f32;

    let eff_nseq: f32 = weights.iter().sum::<f64>() as f32;
    hmm.eff_nseq = eff_nseq;

    // Step 2: Count weighted residues and transitions
    for node in 0..=m {
        for x in 0..k {
            hmm.mat[node][x] = 0.0;
            hmm.ins[node][x] = 0.0;
        }
        hmm.t[node] = [0.0; NTRANSITIONS];
    }

    let traces = faux_trace_from_msa(&ax, &matassign, abc);

    // Count observed residues and transitions from doctored faux traces,
    // matching C's build.c -> p7_trace_FauxFromMSA() -> p7_trace_Doctor()
    // -> p7_trace_Count() flow.
    for seq in 0..nseq {
        let w = weights[seq] as f32;
        if traces[seq].n == 0 {
            continue;
        }
        count_trace(&mut hmm, &ax[seq], w, &traces[seq], abc);
    }

    if let Some(max_insert_len) = max_insert_len {
        clamp_insert_self_transition_counts(&mut hmm, max_insert_len);
    }

    // Transfer rf/mm/cs/ca annotation from the MSA (annotate_model, build.c:338):
    // for each annotation line present, copy the original character at every
    // match column into a 1-based model array hmm->X[1..M], with index 0 = ' '.
    annotate_model(&mut hmm, &matassign, msa);

    // Store alignment column map for hmmalign --mapali.
    let mut map = vec![0i32; m + 1];
    let mut node = 0usize;
    for (col, &is_match) in matassign.iter().enumerate().take(msa.alen) {
        if is_match {
            node += 1;
            map[node] = (col + 1) as i32;
        }
    }
    hmm.map = Some(map);
    hmm.flags |= P7H_MAP;

    // Store the training alignment checksum for hmmalign --mapali verification.
    hmm.checksum = msa::checksum(msa, abc);
    hmm.flags |= P7H_CHKSUM;

    // Effective sequence number estimation acts on count HMMs, then the
    // resulting ratio rescales counts before final parameterization.
    let uniform_neff = match effn_strategy {
        EffectiveSeqNumber::Entropy {
            target_re,
            target_sigma,
        } => Some(crate::eweight::entropy_weight(
            &mut hmm,
            bg,
            prior_strategy,
            target_re,
            target_sigma,
        )),
        EffectiveSeqNumber::EntropyExp {
            target_re,
            target_sigma,
        } => {
            crate::eweight::entropy_weight_exp(
                &mut hmm,
                bg,
                prior_strategy,
                target_re,
                target_sigma,
            );
            None
        }
        EffectiveSeqNumber::Cluster { identity_cutoff } => {
            let nclusters = single_linkage_cluster_count(msa, abc, identity_cutoff) as f32;
            hmm.eff_nseq = nclusters;
            Some(nclusters)
        }
        EffectiveSeqNumber::None => {
            hmm.eff_nseq = hmm.nseq as f32;
            Some(hmm.nseq as f32)
        }
        EffectiveSeqNumber::Set(value) => {
            hmm.eff_nseq = value;
            Some(value)
        }
    };
    if let Some(neff) = uniform_neff {
        let scale = if hmm.nseq > 0 {
            neff as f64 / hmm.nseq as f64
        } else {
            1.0
        };
        crate::eweight::scale_counts(&mut hmm, scale);
    }

    // Parameterize emission/transition counts with the selected prior strategy.
    crate::prior::apply_priors_with_strategy(&mut hmm, prior_strategy);

    hmm.compo[hmm.abc_k..].fill(0.0);
    crate::hmm::set_composition(&mut hmm);
    crate::hmm::set_consensus(&mut hmm, abc, None);

    // E-value calibration by simulation (p7_builder.c:1010 -> p7_Calibrate).
    // A failed fit is fatal in C ("build failed: failed to determine fwd tau").
    crate::calibrate::calibrate_with_config(&mut hmm, abc, bg, seed, calibration_config)?;

    // C p7_Builder replaces masked emissions after composition and calibration.
    // Its loop excludes the terminal match state.
    if let Some(mm) = &hmm.mm {
        for (row, &mask) in hmm.mat[1..m].iter_mut().zip(&mm[1..m]) {
            if mask == b'm' {
                row.copy_from_slice(&bg.f);
            }
        }
    }

    if abc.abc_type != AlphabetType::Amino {
        set_max_length_from_beta(&mut hmm, DEFAULT_WINDOW_BETA);
    }

    let processed = if save_processed {
        let (rf, rows) = post_msa_rows(abc, &ax, &traces, m).map_err(|e| e.to_string())?;
        Some(processed_stockholm(
            msa,
            rf,
            rows,
            weights,
            weighting_strategy,
        ))
    } else {
        None
    };
    Ok((hmm, processed))
}

pub(crate) fn processed_stockholm(
    msa: &Msa,
    rf: Vec<u8>,
    rows: Vec<Vec<u8>>,
    mut weights: Vec<f64>,
    weighting: RelativeWeighting,
) -> msa::FullStockholm {
    let has_wgts = msa.weights.is_some()
        || !matches!(
            weighting,
            RelativeWeighting::None | RelativeWeighting::Given
        );
    if !has_wgts {
        weights.fill(-1.0);
    }
    let nseq = msa.nseq;
    msa::FullStockholm {
        name: (!msa.name.is_empty()).then(|| msa.name.clone()),
        acc: msa.acc.clone(),
        desc: msa.desc.clone(),
        sqname: msa.sqname.clone(),
        aseq: rows,
        has_wgts,
        wgt: weights,
        sqacc: vec![None; nseq],
        sqdesc: vec![None; nseq],
        ss: vec![None; nseq],
        sa: vec![None; nseq],
        pp: vec![None; nseq],
        alen: rf.len(),
        rf: Some(rf),
        ..Default::default()
    }
}

/// Copy optional Stockholm GA, TC, and NC bit-score cutoffs into `hmm`.
///
/// Each supplied pair is `(sequence_cutoff, domain_cutoff)` in bits.
/// Corresponding HMM annotation flags are set; absent cutoff families
/// leave existing values and flags unchanged.
pub fn copy_stockholm_cutoffs_to_hmm(cutoffs: msa::StockholmCutoffs, hmm: &mut Hmm) {
    if let Some([seq_cutoff, dom_cutoff]) = cutoffs.ga {
        hmm.cutoff[P7_GA1] = seq_cutoff;
        hmm.cutoff[P7_GA2] = dom_cutoff;
        hmm.flags |= P7H_GA;
    }
    if let Some([seq_cutoff, dom_cutoff]) = cutoffs.tc {
        hmm.cutoff[P7_TC1] = seq_cutoff;
        hmm.cutoff[P7_TC2] = dom_cutoff;
        hmm.flags |= P7H_TC;
    }
    if let Some([seq_cutoff, dom_cutoff]) = cutoffs.nc {
        hmm.cutoff[P7_NC1] = seq_cutoff;
        hmm.cutoff[P7_NC2] = dom_cutoff;
        hmm.flags |= P7H_NC;
    }
}

fn clamp_insert_self_transition_counts(hmm: &mut Hmm, max_insert_len: usize) {
    let max_insert_len = max_insert_len as f32;
    for node in 1..hmm.m {
        let max_ii = max_insert_len * hmm.t[node][MI];
        if hmm.t[node][II] > max_ii {
            hmm.t[node][II] = max_ii;
        }
    }
}

/// Compute HMMER's beta-derived maximum likely emitted sequence length.
///
/// This is the Rust counterpart of C `p7_Builder_MaxLength()`: it accumulates
/// the emitted-length distribution for the core model until the remaining tail
/// mass is below `emit_thresh`, bounded by `min(20*M, 100000)` and at least `M`.
/// `hmm` must contain transition probabilities. `emit_thresh` is a tail
/// probability (typically `1e-7`), not a sequence length. Returns a residue
/// count suitable for a nucleotide search window; the bounded computation
/// may stop before the requested tail probability is reached. Models with
/// at most one node, or a transition table shorter than `m + 1`, give 1.
pub fn max_length_from_beta(hmm: &Hmm, emit_thresh: f64) -> i32 {
    let model_len = hmm.m;
    // A model whose transition table is shorter than its length (the fields
    // are public) is treated like a one-node model rather than indexed past.
    if model_len <= 1 || hmm.t.len() <= model_len {
        return 1;
    }

    let length_bound = model_len.max(model_len.saturating_mul(20).min(100_000));
    let mut max_length = i32::try_from(length_bound).unwrap_or(i32::MAX);

    let mut i_dp = vec![[0.0_f64; 2]; model_len + 1];
    let mut m_dp = vec![[0.0_f64; 2]; model_len + 1];
    let mut d_dp = vec![[0.0_f64; 2]; model_len + 1];

    m_dp[1][0] = 1.0;
    i_dp[1][0] = 0.0;
    d_dp[1][0] = 0.0;
    m_dp[2][0] = 0.0;
    i_dp[2][0] = 0.0;
    d_dp[2][0] = hmm.t[1][MD] as f64;
    for k in 3..=model_len {
        m_dp[k][0] = 0.0;
        i_dp[k][0] = 0.0;
        d_dp[k][0] = hmm.t[k - 1][DD] as f64 * d_dp[k - 1][0];
    }

    m_dp[1][1] = 0.0;
    d_dp[1][1] = 0.0;
    d_dp[2][1] = 0.0;
    i_dp[2][1] = 0.0;
    i_dp[1][1] = hmm.t[1][MI] as f64 * m_dp[1][0];
    m_dp[2][1] = hmm.t[1][MM] as f64 * m_dp[1][0];
    for k in 3..=model_len {
        m_dp[k][1] = hmm.t[k - 1][DM] as f64 * d_dp[k - 1][0];
        i_dp[k][1] = 0.0;
        d_dp[k][1] =
            hmm.t[k - 1][MD] as f64 * m_dp[k - 1][1] + hmm.t[k - 1][DD] as f64 * d_dp[k - 1][1];
    }

    let mut p_sum =
        m_dp[model_len][0] + m_dp[model_len][1] + d_dp[model_len][0] + d_dp[model_len][1];

    let mut col_ptr = 0usize;
    for col in 3..=length_bound {
        let prev_col_ptr = 1 - col_ptr;
        let mut surv = 0.0_f64;

        m_dp[1][col_ptr] = 0.0;
        d_dp[1][col_ptr] = 0.0;
        i_dp[1][col_ptr] = hmm.t[1][II] as f64 * i_dp[1][prev_col_ptr];
        surv += i_dp[1][col_ptr];

        for k in 2..=model_len {
            m_dp[k][col_ptr] = hmm.t[k - 1][MM] as f64 * m_dp[k - 1][prev_col_ptr]
                + hmm.t[k - 1][DM] as f64 * d_dp[k - 1][prev_col_ptr]
                + hmm.t[k - 1][IM] as f64 * i_dp[k - 1][prev_col_ptr];
            i_dp[k][col_ptr] = hmm.t[k][MI] as f64 * m_dp[k][prev_col_ptr]
                + hmm.t[k][II] as f64 * i_dp[k][prev_col_ptr];
            d_dp[k][col_ptr] = hmm.t[k - 1][MD] as f64 * m_dp[k - 1][col_ptr]
                + hmm.t[k - 1][DD] as f64 * d_dp[k - 1][col_ptr];

            surv += i_dp[k][col_ptr]
                + m_dp[k][col_ptr] * (1.0 - hmm.t[k][MD] as f64)
                + d_dp[k][col_ptr] * (1.0 - hmm.t[k][DD] as f64);
        }
        surv += m_dp[model_len][col_ptr] * hmm.t[model_len][MD] as f64
            + d_dp[model_len][col_ptr] * hmm.t[model_len][DD] as f64
            - i_dp[model_len][col_ptr];

        p_sum += m_dp[model_len][col_ptr] + d_dp[model_len][col_ptr];
        let denom = surv + p_sum;
        if denom > 0.0 {
            surv /= denom;
        }

        if surv < emit_thresh {
            max_length = col as i32;
            break;
        }

        col_ptr = 1 - col_ptr;
    }

    max_length
}

/// `emit_thresh` is the permitted emitted-length tail probability.
/// Stores the residue count from [`max_length_from_beta`] in
/// `hmm.max_length`.
pub fn set_max_length_from_beta(hmm: &mut Hmm, emit_thresh: f64) {
    hmm.max_length = max_length_from_beta(hmm, emit_thresh);
}

fn model_mask_from_digitized(
    msa: &Msa,
    abc: &Alphabet,
    ax: &[Vec<u8>],
    weights: &[f64],
    symfrac: f32,
    hand_arch: bool,
) -> Vec<u8> {
    let gap = abc.gap_code();
    let missing = abc.missing_code();
    let mut mask = vec![b'.'; msa.alen];

    for (col, mask_col) in mask.iter_mut().enumerate().take(msa.alen) {
        let mut residue_wt = 0.0_f32;
        let mut total_wt = 0.0_f32;
        for seq in 0..msa.nseq {
            let pos = col + 1;
            if pos < ax[seq].len() - 1 {
                let residue = ax[seq][pos];
                if abc.is_residue(residue) {
                    residue_wt = (residue_wt as f64 + weights[seq]) as f32;
                    total_wt = (total_wt as f64 + weights[seq]) as f32;
                } else if residue == gap {
                    total_wt = (total_wt as f64 + weights[seq]) as f32;
                } else if residue == missing {
                    continue;
                }
            }
        }
        if residue_wt > 0.0 && total_wt > 0.0 && residue_wt / total_wt >= symfrac {
            *mask_col = b'x';
        }
    }

    // Only `--hand` architecture uses input RF; fast architecture ignores it.
    if hand_arch {
        if let Some(ref rf) = msa.rf {
            for col in 0..msa.alen.min(rf.len()) {
                mask[col] = if rf[col] != b' ' && !abc.is_gap(abc.digitize_symbol(rf[col])) {
                    b'x'
                } else {
                    b'.'
                };
            }
        }
    }

    mask
}

/// Generate one faux traceback per MSA row consistent with the `matassign[]`
/// architecture, then run trace doctoring to remove D->I / I->D conflicts.
/// Counterpart to C's `p7_trace_FauxFromMSA()` + `p7_trace_Doctor()`.
fn faux_trace_from_msa(ax: &[Vec<u8>], matassign: &[bool], abc: &Alphabet) -> Vec<Trace> {
    let mut traces = Vec::with_capacity(ax.len());
    for row in ax {
        let mut tr = Trace::new();
        tr.append(TraceState::B, 0, 0);

        let mut k = 0usize;
        for apos in 1..=matassign.len() {
            let sym = row[apos];
            if matassign[apos - 1] {
                k += 1;
                if abc.is_residue(sym) || sym == abc.nonresidue_code() {
                    tr.append(TraceState::M, k, apos);
                } else if abc.is_gap(sym) {
                    tr.append(TraceState::D, k, 0);
                } else if abc.is_missing(sym) && tr.st.last().copied() != Some(TraceState::X) {
                    tr.append(TraceState::X, k, 0);
                }
            } else if abc.is_residue(sym) || sym == abc.nonresidue_code() {
                tr.append(TraceState::I, k, apos);
            } else if abc.is_missing(sym) && tr.st.last().copied() != Some(TraceState::X) {
                tr.append(TraceState::X, k, 0);
            }
        }
        tr.append(TraceState::E, 0, 0);
        tr.m = k;
        tr.l = matassign.len();
        doctor_trace(&mut tr);
        traces.push(tr);
    }
    traces
}

/// Mark short fragment sequences' leading/trailing gaps as missing-data
/// symbols so they don't contribute spurious counts at flanking positions.
/// Counterpart to Easel's `esl_msa_MarkFragments_old()`.
fn mark_fragments_old(ax: &mut [Vec<u8>], abc: &Alphabet, alen: usize, fragthresh: f64) {
    let missing = abc.missing_code();
    for row in ax {
        let rlen = row
            .iter()
            .skip(1)
            .take(alen)
            .filter(|&&sym| abc.is_residue(sym))
            .count();
        if (rlen as f64) <= fragthresh * alen as f64 {
            for sym in row.iter_mut().take(alen + 1).skip(1) {
                if abc.is_residue(*sym) {
                    break;
                }
                *sym = missing;
            }
            for sym in row[1..=alen].iter_mut().rev() {
                if abc.is_residue(*sym) {
                    break;
                }
                *sym = missing;
            }
        }
    }
}

/// Collapse adjacent D-I / I-D pairs in a faux trace into single M states,
/// matching the HMMER architecture's disallowed D<->I transitions.
/// Counterpart to C's `p7_trace_Doctor()`.
fn doctor_trace(tr: &mut Trace) {
    let mut new_st = Vec::with_capacity(tr.n);
    let mut new_k = Vec::with_capacity(tr.n);
    let mut new_i = Vec::with_capacity(tr.n);
    let mut opos = 0usize;

    while opos < tr.n {
        if opos + 1 < tr.n && tr.st[opos] == TraceState::D && tr.st[opos + 1] == TraceState::I {
            new_st.push(TraceState::M);
            new_k.push(tr.k[opos]);
            new_i.push(tr.i[opos + 1]);
            opos += 2;
        } else if opos + 1 < tr.n
            && tr.st[opos] == TraceState::I
            && tr.st[opos + 1] == TraceState::D
        {
            new_st.push(TraceState::M);
            new_k.push(tr.k[opos + 1]);
            new_i.push(tr.i[opos]);
            opos += 2;
        } else {
            new_st.push(tr.st[opos]);
            new_k.push(tr.k[opos]);
            new_i.push(tr.i[opos]);
            opos += 1;
        }
    }

    tr.st = new_st;
    tr.k = new_k;
    tr.i = new_i;
    tr.n = tr.st.len();
}

/// Accumulate weight `wt` for symbol `sym` into count vector `ct[0..K]`.
/// Distributes degenerate residues evenly over their canonical members.
/// Counterpart to Easel's `esl_abc_FCount()`.
fn fcount(abc: &Alphabet, ct: &mut [f32], sym: u8, wt: f32) {
    if abc.is_canonical(sym) || abc.is_gap(sym) {
        if let Some(slot) = ct.get_mut(sym as usize) {
            *slot += wt;
        }
    } else if abc.is_missing(sym) || sym == abc.nonresidue_code() {
    } else if abc.is_degenerate(sym) {
        let denom = abc.ndegen[sym as usize] as f32;
        if denom > 0.0 {
            for (y, count) in ct.iter_mut().enumerate().take(abc.k) {
                if abc.degen[sym as usize][y] {
                    *count += wt / denom;
                }
            }
        }
    }
}

/// Accumulate weighted emission and transition counts from one trace into
/// `hmm`. Skips X (missing data) regions at the trace ends. Counterpart to
/// C's `p7_trace_Count()`.
fn count_trace(hmm: &mut Hmm, dsq: &[u8], wt: f32, tr: &Trace, abc: &Alphabet) {
    let mut z1 = 0usize;
    let mut z2 = tr.n.saturating_sub(1);

    if tr.n >= 2 && tr.st[0] == TraceState::B && tr.st[1] == TraceState::X {
        for z in 2..tr.n.saturating_sub(1) {
            if tr.st[z] == TraceState::M {
                z1 = z;
                break;
            }
        }
    }
    if tr.n >= 2 && tr.st[tr.n - 1] == TraceState::E && tr.st[tr.n - 2] == TraceState::X {
        for z in (1..=tr.n.saturating_sub(3)).rev() {
            if tr.st[z] == TraceState::M {
                z2 = z;
                break;
            }
        }
    }

    for z in z1..z2 {
        if tr.st[z] == TraceState::X {
            continue;
        }

        let st = tr.st[z];
        let st2 = tr.st[z + 1];
        let k = tr.k[z];
        let k2 = tr.k[z + 1];
        let i = tr.i[z];

        if st == TraceState::M {
            fcount(abc, &mut hmm.mat[k], dsq[i], wt);
        } else if st == TraceState::I {
            fcount(abc, &mut hmm.ins[k], dsq[i], wt);
        }

        if st2 == TraceState::X {
            continue;
        }

        if st == TraceState::B {
            if st2 == TraceState::M && k2 > 1 {
                hmm.t[0][MD] += wt;
                for ktmp in 1..k2.saturating_sub(1) {
                    hmm.t[ktmp][DD] += wt;
                }
                hmm.t[k2 - 1][DM] += wt;
            } else {
                match st2 {
                    TraceState::M => hmm.t[0][MM] += wt,
                    TraceState::I => hmm.t[0][MI] += wt,
                    TraceState::D => hmm.t[0][MD] += wt,
                    _ => {}
                }
            }
        } else if st == TraceState::M {
            match st2 {
                TraceState::M => hmm.t[k][MM] += wt,
                TraceState::I => hmm.t[k][MI] += wt,
                TraceState::D => hmm.t[k][MD] += wt,
                TraceState::E => hmm.t[k][MM] += wt,
                _ => {}
            }
        } else if st == TraceState::I {
            match st2 {
                TraceState::M => hmm.t[k][IM] += wt,
                TraceState::I => hmm.t[k][II] += wt,
                TraceState::E => hmm.t[k][IM] += wt,
                _ => {}
            }
        } else if st == TraceState::D {
            match st2 {
                TraceState::M => hmm.t[k][DM] += wt,
                TraceState::D => hmm.t[k][DD] += wt,
                TraceState::E => hmm.t[k][DM] += wt,
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_excludes_nonresidues_and_clusters_transitively() {
        let records = b"# STOCKHOLM 1.0\na AAX-\nb AA--\nc ACX~\nd CCC-\ne ----\n//\n";
        let msa = crate::msa::read_stockholm_from_reader(std::io::BufReader::new(&records[..]))
            .unwrap()
            .remove(0);
        let abc = Alphabet::amino();
        let identity = AlignmentIdentity::new(&msa, &abc);
        assert_eq!(identity.between(0, 1), 1.0);
        assert_eq!(identity.between(0, 2), 2.0 / 3.0);
        assert_eq!(identity.between(1, 2), 0.5);
        assert_eq!(identity.between(0, 4), 0.0);
        assert_eq!(single_linkage_cluster_count(&msa, &abc, 0.62), 3);
        let weights = blosum_weights(&msa, &abc, 0.62);
        assert_eq!(&weights[0..3], &[weights[0]; 3]);
        assert!((weights[3] / weights[0] - 3.0).abs() < 1e-12);
        assert_eq!(weights[3], weights[4]);
    }

    #[test]
    fn copies_stockholm_cutoffs_to_hmm_flags() {
        let cutoffs = crate::msa::StockholmCutoffs {
            ga: Some([25.0, 24.0]),
            tc: Some([30.0, 29.0]),
            nc: Some([-1.0, -2.0]),
        };
        let mut hmm = Hmm::new(1, AlphabetType::Amino, 20);
        copy_stockholm_cutoffs_to_hmm(cutoffs, &mut hmm);

        assert_eq!(hmm.cutoff[P7_GA1], 25.0);
        assert_eq!(hmm.cutoff[P7_GA2], 24.0);
        assert_eq!(hmm.cutoff[P7_TC1], 30.0);
        assert_eq!(hmm.cutoff[P7_TC2], 29.0);
        assert_eq!(hmm.cutoff[P7_NC1], -1.0);
        assert_eq!(hmm.cutoff[P7_NC2], -2.0);
        assert!(hmm.flags & P7H_GA != 0);
        assert!(hmm.flags & P7H_TC != 0);
        assert!(hmm.flags & P7H_NC != 0);
    }

    #[test]
    fn max_length_from_beta_tracks_tail_mass() {
        let hmm =
            crate::hmmfile::read_hmm_file_auto(std::path::Path::new("hmmer/tutorial/MADE1.hmm"))
                .unwrap()
                .remove(0);

        let loose = max_length_from_beta(&hmm, 0.5);
        let default = max_length_from_beta(&hmm, DEFAULT_WINDOW_BETA);

        assert!(loose > 0);
        assert!(default > 0);
        assert!(loose < default);
    }
}

/*****************************************************************
 * Single-sequence builder — port of p7_builder.c
 *
 * The slice of P7_BUILDER that parameterizes single-sequence queries:
 * p7_builder_Create(), p7_builder_LoadScoreSystem(),
 * p7_builder_SetScoreSystem(), and p7_SingleBuilder().
 *****************************************************************/

/// `p7_builder_Create()` default seed (p7_builder.c:77).
pub const DEFAULT_BUILDER_SEED: u32 = 42;

/// Gap-open/gap-extend defaults for single-sequence queries.
///
/// C keeps these in each driver's `ESL_OPTIONS` rather than in `P7_BUILDER`
/// (which initializes `popen`/`pextend` to -1, p7_builder.c:150-151):
/// phmmer.c:71-72 and hmmbuild.c:580-581 use the amino pair; nhmmer.c:96-97
/// and hmmbuild.c:577-578 use the nucleotide pair.
pub const POPEN_AMINO: f64 = 0.02;
pub const PEXTEND_AMINO: f64 = 0.4;
pub const POPEN_NUCLEIC: f64 = 0.03125;
pub const PEXTEND_NUCLEIC: f64 = 0.75;

/// Port of the single-sequence slice of `P7_BUILDER` (hmmer.h:1290-1326).
///
/// Only the fields `p7_SingleBuilder()` reads are carried. The MSA-building
/// fields (`arch_strategy`, `wgt_strategy`, `effn_strategy`, `prior`, ...) stay
/// as the positional parameters of [`build_hmm_from_msa`] and friends; folding
/// those in is a separate change.
///
/// Deviation from C: `P7_BUILDER` holds `abc`, a borrowed `ESL_ALPHABET *`.
/// Carrying that as a Rust lifetime would infect every caller, so the alphabet
/// is passed to the methods that need it and only `abc_type` is stored.
#[derive(Debug, Clone)]
pub struct Builder {
    /// `bld->abc->type`.
    pub abc_type: AlphabetType,
    /// `bld->S`, the score matrix; `None` until a score system is set.
    pub s: Option<ScoreMatrix>,
    /// `bld->Q`, conditional residue probabilities P(b|a), `Kp x Kp`.
    pub q: Option<Vec<Vec<f64>>>,
    /// `bld->popen`, gap-open probability. -1 until set, as in C.
    pub popen: f64,
    /// `bld->pextend`, gap-extend probability. -1 until set, as in C.
    pub pextend: f64,
    /// `bld->w_len`, an explicitly set window length, or -1.
    pub w_len: i32,
    /// `bld->w_beta`, tail mass for deriving the window length.
    pub w_beta: f64,
    /// `bld->r`'s seed. C reseeds to this before calibrating each model when
    /// `do_reseeding` is set (p7_builder.c:127-128).
    pub seed: u32,
    /// `bld->do_reseeding`; FALSE only when `seed == 0`, which C treats as
    /// "choose arbitrarily and allow run-to-run variation".
    pub do_reseeding: bool,
    /// `bld->EmL` .. `bld->Eft`, the calibration sampling config.
    pub calibration: CalibrationConfig,
    /// `bld->errbuf`.
    pub errbuf: String,
}

impl Builder {
    /// Port of `p7_builder_Create()` (p7_builder.c:52) for the single-sequence
    /// fields, with `go == NULL` (i.e. all defaults).
    ///
    /// Note C does **not** initialize `w_len`/`w_beta` here — every caller
    /// assigns them right after (nhmmer.c:882-883, hmmbuild.c:604-605). This
    /// port initializes them to the values those callers use by default rather
    /// than leaving them indeterminate.
    /// `abc_type` selects protein, DNA, or RNA defaults. The score system is
    /// initially unset: call [`Self::load_score_system`],
    /// [`Self::set_score_system`], or [`Self::set_score_system_from_matrix`]
    /// before building a single-sequence HMM.
    pub fn new(abc_type: AlphabetType) -> Self {
        Builder {
            abc_type,
            s: None,
            q: None,
            popen: -1.0,
            pextend: -1.0,
            w_len: -1,
            w_beta: DEFAULT_WINDOW_BETA,
            seed: DEFAULT_BUILDER_SEED,
            do_reseeding: DEFAULT_BUILDER_SEED != 0,
            calibration: CalibrationConfig::default(),
            errbuf: String::new(),
        }
    }

    /// `p7_builder_Create()` sets the seed from `--seed` (p7_builder.c:92);
    /// `seed == 0` means "arbitrary seed, no reseeding" (p7_builder.c:123-128).
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self.do_reseeding = seed != 0;
        self
    }

    /// `bld->EmL` .. `bld->Eft` (p7_builder.c:113-119).
    /// Set simulation lengths (residues), sample counts, and Forward tail
    /// fraction for subsequent builds. Returns the updated builder.
    pub fn with_calibration(mut self, calibration: CalibrationConfig) -> Self {
        self.calibration = calibration;
        self
    }

    /// `bld->w_len` / `bld->w_beta`, as nhmmer.c:882-883 and hmmbuild.c:604-605
    /// assign them.
    /// Configure nucleotide model window lengths. Positive `w_len` sets an
    /// explicit residue count. Otherwise `w_beta` selects the emitted-length
    /// tail probability used by [`max_length_from_beta`]; zero selects `4*M`.
    /// `None` uses `-1` for length and [`DEFAULT_WINDOW_BETA`] for probability.
    /// These settings do not affect protein models.
    pub fn with_window(mut self, w_len: Option<i32>, w_beta: Option<f64>) -> Self {
        self.w_len = w_len.unwrap_or(-1);
        self.w_beta = w_beta.unwrap_or(DEFAULT_WINDOW_BETA);
        self
    }

    /// The gap defaults for this builder's alphabet: amino 0.02/0.4, nucleotide
    /// 0.03125/0.75 (hmmbuild.c:575-582).
    /// The tuple is `(gap_open_probability, gap_extension_probability)`;
    /// these values are probabilities, not bit-score penalties.
    pub fn default_gap_probs(abc_type: AlphabetType) -> (f64, f64) {
        match abc_type {
            AlphabetType::Amino => (POPEN_AMINO, PEXTEND_AMINO),
            _ => (POPEN_NUCLEIC, PEXTEND_NUCLEIC),
        }
    }

    /// Port of `p7_builder_LoadScoreSystem()` (p7_builder.c:196).
    ///
    /// Initializes the builder to parameterize single-sequence queries using
    /// the built-in score matrix named `matrix`, converting its scores to
    /// conditional probabilities against the background frequencies in `bg`.
    /// `abc` and `bg` must use the builder's alphabet. `popen` and `pextend`
    /// are gap transition probabilities, not scores: use `0 <= popen <= 0.5`
    /// and `0 <= pextend < 1` for valid transitions. Returns an error if the
    /// matrix cannot be loaded or converted to probabilities against `bg`.
    /// On success the builder retains the score system for subsequent builds.
    pub fn load_score_system(
        &mut self,
        matrix: &str,
        popen: f64,
        pextend: f64,
        bg: &Bg,
        abc: &Alphabet,
    ) -> Result<(), String> {
        self.errbuf.clear();

        let mut s = ScoreMatrix::create(abc);
        s.set(matrix, abc).map_err(|e| match e {
            ScoreMatrixError::NotFound(_) => {
                format!("no matrix named {matrix} is available as a built-in")
            }
            ScoreMatrixError::Invalid(_) => {
                format!("failed to set score matrix {matrix} as a built-in")
            }
        })?;

        self.finish_score_system(s, popen, pextend, bg, abc, matrix)
    }

    /// Port of `p7_builder_SetScoreSystem()` (p7_builder.c:283).
    ///
    /// Like [`Self::load_score_system`], but reads the matrix from `mxfile`. A
    /// `None` `mxfile` means "use the alphabet's default built-in": BLOSUM62
    /// for amino, DNA1 otherwise (p7_builder.c:296-301).
    /// `abc` and `bg` must use the builder's alphabet. `popen` and `pextend`
    /// are gap transition probabilities, not scores: use `0 <= popen <= 0.5`
    /// and `0 <= pextend < 1` for valid transitions. Returns an error if the
    /// matrix cannot be loaded or converted to probabilities against `bg`.
    /// On success the builder retains the score system for subsequent builds.
    pub fn set_score_system(
        &mut self,
        mxfile: Option<&std::path::Path>,
        popen: f64,
        pextend: f64,
        bg: &Bg,
        abc: &Alphabet,
    ) -> Result<(), String> {
        self.errbuf.clear();

        let (s, label) = match mxfile {
            None => {
                let name = ScoreMatrix::default_builtin_name(abc.abc_type);
                let mut s = ScoreMatrix::create(abc);
                s.set(name, abc)
                    .map_err(|e| format!("failed to set score matrix {name}: {e}"))?;
                (s, name.to_string())
            }
            Some(path) => {
                let s = ScoreMatrix::from_file_for_alphabet(path, abc).map_err(|e| match e {
                    ScoreMatrixError::Invalid(m) if m.starts_with("Failed to find or open") => m,
                    other => format!("Failed to read matrix from {}:\n{other}", path.display()),
                })?;
                (s, path.display().to_string())
            }
        };

        self.finish_score_system(s, popen, pextend, bg, abc, &label)
    }

    /// The tail shared by `p7_builder_LoadScoreSystem()` (p7_builder.c:219-232)
    /// and `p7_builder_SetScoreSystem()` (p7_builder.c:314-327): probify the
    /// matrix against `bg`, convert the joint probabilities to conditionals,
    /// and record the gap probabilities.
    /// Install an already-constructed score matrix. This is the shared tail of
    /// `p7_builder_LoadScoreSystem()` and `p7_builder_SetScoreSystem()`,
    /// exposed for callers that obtained an `ESL_SCOREMATRIX` some other way.
    /// `abc` and `bg` must use the builder's alphabet. `popen` and `pextend`
    /// are gap transition probabilities, not scores: use `0 <= popen <= 0.5`
    /// and `0 <= pextend < 1` for valid transitions. Returns an error if the
    /// matrix cannot be loaded or converted to probabilities against `bg`.
    /// On success the builder retains the score system for subsequent builds.
    pub fn set_score_system_from_matrix(
        &mut self,
        s: ScoreMatrix,
        popen: f64,
        pextend: f64,
        bg: &Bg,
        abc: &Alphabet,
    ) -> Result<(), String> {
        let label = s.name().to_string();
        self.finish_score_system(s, popen, pextend, bg, abc, &label)
    }

    fn finish_score_system(
        &mut self,
        s: ScoreMatrix,
        popen: f64,
        pextend: f64,
        bg: &Bg,
        abc: &Alphabet,
        label: &str,
    ) -> Result<(), String> {
        // "A wasteful conversion of the HMMER single-precision background
        // probs to Easel double-prec" (p7_builder.c:221-222).
        let f: Vec<f64> = bg.f[..abc.k].iter().map(|&x| x as f64).collect();

        let (_lambda, mut q) = s.probify_given_bg(&f, &f, abc).map_err(|e| match e {
            ScoreMatrixError::Invalid(m) if m.contains("bracket") => {
                format!("input score matrix {label} has no valid solution for lambda: {m}")
            }
            ScoreMatrixError::Invalid(m) if m.contains("converge") => {
                format!("failed to solve input score matrix {label} for lambda: are you sure it's valid?")
            }
            other => format!(
                "unexpected error in solving input score matrix {label} for probability parameters: {other}"
            ),
        })?;

        crate::util::scorematrix::joint_to_conditional_on_query(abc, &mut q);

        self.s = Some(s);
        self.q = Some(q);
        self.popen = popen;
        self.pextend = pextend;
        Ok(())
    }

    /// Port of `p7_SingleBuilder()` (p7_builder.c:496).
    ///
    /// Builds a profile HMM from the single sequence `sq`. The score system
    /// must have been set first by [`Self::load_score_system`] or
    /// [`Self::set_score_system`].
    ///
    /// Deviations from C, both deliberate:
    ///  - C's `opt_tr` faux trace (p7_builder.c:520-530) is not produced. No
    ///    upstream caller ever requests it — phmmer.c:557, nhmmer.c:905/:931
    ///    and hmmbuild.c:963/:1040/:1232 all pass `NULL`.
    ///  - C's `opt_gm`/`opt_om` are by-products of its `calibrate()`
    ///    (p7_builder.c:1010). This port's callers build the profile and
    ///    optimized profile themselves from the returned HMM, via
    ///    `profile_config()` / `OProfile::convert()`.
    ///
    /// `name` becomes the model name. `n` is the number of query residues,
    /// with codes in `dsq[1..=n]` from `abc` and digital sentinels outside
    /// that range. `abc` and `bg` must match the builder's alphabet.
    /// Returns an annotated, E-value-calibrated HMM, or an error if no score
    /// system is installed, the query is empty or does not fit `dsq`, the
    /// alphabets disagree, `w_beta` is outside `[0, 1]`, or calibration
    /// fails.
    pub fn single_builder(
        &self,
        name: &str,
        dsq: &[crate::alphabet::Dsq],
        n: usize,
        abc: &Alphabet,
        bg: &Bg,
    ) -> Result<Hmm, String> {
        let q = self
            .q
            .as_ref()
            .ok_or_else(|| "score system not initialized".to_string())?;
        // Rust-only checks: p7_Seqmodel indexes dsq[1..=n], Q by residue
        // code and bg by K; C trusts its callers (which skip empty queries).
        if n == 0 {
            return Err("query sequence has no residues".to_string());
        }
        // p7_builder_Create (p7_builder.c) rejects a beta outside [0, 1].
        if !(0.0..=1.0).contains(&self.w_beta) {
            return Err("Invalid window-length beta value".to_string());
        }
        if abc.abc_type != self.abc_type
            || q.len() != abc.kp
            || q.iter().any(|row| row.len() < abc.k)
            || bg.f.len() != abc.k
        {
            return Err("alphabet, background and score system do not match".to_string());
        }
        match dsq.get(1..=n) {
            Some(residues) if residues.iter().all(|&x| (x as usize) < abc.kp) => {}
            _ => {
                return Err(format!(
                    "query must have {n} valid digital residues at dsq[1..={n}]"
                ))
            }
        }

        let mut hmm =
            crate::seqmodel::seqmodel(abc, dsq, n, name, q, &bg.f, self.popen, self.pextend);
        crate::hmm::set_composition(&mut hmm);
        crate::hmm::set_consensus(&mut hmm, abc, Some(dsq));

        // calibrate() (p7_builder.c:1010) -> p7_Calibrate(). Its errbuf text
        // is what the drivers print after "build failed: ".
        crate::calibrate::calibrate_with_config(&mut hmm, abc, bg, self.seed, self.calibration)?;

        // p7_builder.c:512-516: nucleotide models carry a window length.
        if matches!(self.abc_type, AlphabetType::Dna | AlphabetType::Rna) {
            if self.w_len > 0 {
                hmm.max_length = self.w_len;
            } else if self.w_beta == 0.0 {
                hmm.max_length = (hmm.m * 4) as i32;
            } else {
                set_max_length_from_beta(&mut hmm, self.w_beta);
            }
        }

        Ok(hmm)
    }
}
