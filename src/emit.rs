//! Sampling sequences from a profile HMM, and consensus sequences: the
//! library form of `hmmemit`.
//!
//! An [`Emitter`] samples from the core model (`hmmemit` default) or from a
//! configured search profile (`hmmemit -p`), with any random generator state
//! the caller supplies, so a sequence of samples is reproducible from a seed
//! (`MersenneTwister::new(seed)`; seed 0 picks an arbitrary seed, as
//! `hmmemit --seed 0`). [`consensus`] and [`fancy_consensus`] are `-c` and
//! `-C`.
//!
//! C: p7_CoreEmit and p7_ProfileEmit (hmmer/src/emit.c), p7_emit_SimpleConsensus
//! and p7_emit_FancyConsensus, and hmmemit.c's alignment output. Moved from
//! `subcmd/hmmemit.rs`.
// Moved verbatim from the CLI, which allowed these too.
#![allow(clippy::needless_range_loop, clippy::if_same_then_else)]

use crate::alphabet::{Alphabet, Dsq, DSQ_SENTINEL};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::{Hmm, DD, DM, II, IM, MD, MI, MM};
use crate::msa::{Msa, StockholmCutoffs};
use crate::profile::{
    profile_config, Profile, SearchMode, P7P_BM, P7P_C, P7P_E, P7P_J, P7P_MOVE, P7P_N,
    P7P_NXSTATES, P7P_NXTRANS,
};
use crate::sequence::Sequence;
use crate::trace::{State, Trace};
use crate::util::cmath::c_exp_to_f32;
use crate::util::random::MersenneTwister;

/// What to sample from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmitSource {
    /// The core model: one complete pass through it (hmmemit default).
    #[default]
    Model,
    /// The search profile in `mode`, with flanking sequence from a length
    /// model for `target_length` residues (hmmemit `-p`, `-L` default 400,
    /// `--local` default, `--unilocal`, `--glocal`, `--uniglocal`).
    Profile {
        mode: SearchMode,
        target_length: usize,
    },
}

/// Samples sequences from one model.
pub struct Emitter<'h> {
    hmm: &'h Hmm,
    alphabet: Alphabet,
    background: Bg,
    profile: Option<ProfileSampler>,
}

struct ProfileSampler {
    special: [[f32; P7P_NXTRANS]; P7P_NXSTATES],
    local_starts: Option<Vec<f32>>,
}

impl ProfileSampler {
    fn new(profile: &Profile) -> Self {
        let special = profile
            .xsc
            .map(|row| row.map(|score| c_exp_to_f32(score as f64)));
        let local_starts = profile.is_local().then(|| {
            let mut weights = vec![0.0; profile.m + 1];
            for (k, weight) in weights.iter_mut().enumerate().skip(1) {
                *weight =
                    c_exp_to_f32(profile.tsc(k - 1, P7P_BM) as f64) * (profile.m - k + 1) as f32;
            }
            weights
        });
        Self {
            special,
            local_starts,
        }
    }
}

impl<'h> Emitter<'h> {
    /// C: none (Rust-only)
    ///
    /// Prepare to sample from `hmm`.
    pub fn new(hmm: &'h Hmm, source: EmitSource) -> HmmerResult<Self> {
        let alphabet = hmm.check_shape()?;
        check_sampling_distributions(hmm)?;
        let background = Bg::new(&alphabet);
        let profile = match source {
            EmitSource::Model => None,
            EmitSource::Profile {
                mode,
                target_length,
            } => {
                let length = i32::try_from(target_length)
                    .map_err(|_| HmmerError::InvalidArg("target_length must fit in i32".into()))?;
                let mut gm = Profile::new(hmm.m, &alphabet);
                profile_config(hmm, &background, &mut gm, length, mode.into())?;
                Some(ProfileSampler::new(&gm))
            }
        };
        Ok(Self {
            hmm,
            alphabet,
            background,
            profile,
        })
    }

    /// C: none (Rust-only)
    ///
    /// The alphabet of emitted sequences.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// C: p7_CoreEmit / p7_ProfileEmit (hmmer/src/emit.c), per EmitSource
    ///
    /// Sample one sequence (digital, unnamed).
    pub fn emit(&self, rng: &mut MersenneTwister) -> HmmerResult<Sequence> {
        let mut sq = Sequence::new();
        self.emit_into(rng, &mut sq)?;
        Ok(sq)
    }

    pub(crate) fn emit_into(
        &self,
        rng: &mut MersenneTwister,
        sq: &mut Sequence,
    ) -> HmmerResult<()> {
        match &self.profile {
            Some(profile) => profile_emit(self.hmm, profile, &self.background, rng, sq, None),
            None => core_emit(self.hmm, &self.alphabet, rng, sq, None),
        }
    }

    /// Sample `n` sequences from the core model and return them aligned to
    /// it, as `hmmemit -a`: rows `<model>-sample<i>`, every consensus column
    /// kept, `#=GC RF` marking them.
    ///
    /// C: the `-a` branch of hmmemit.c (`p7_CoreEmit`, then
    /// `p7_tracealign_Seqs(.., p7_ALL_CONSENSUS_COLS, ..)`).
    ///
    /// Every sample is held in memory until the alignment is built, so
    /// memory grows linearly with `n`; bound `n` accordingly. `n` above
    /// `i32::MAX` (C's `-N` is an `int`) returns [`HmmerError::Range`].
    pub fn emit_alignment(&self, n: usize, rng: &mut MersenneTwister) -> HmmerResult<Msa> {
        if n > i32::MAX as usize {
            return Err(HmmerError::Range(format!(
                "cannot align {n} samples; at most {} are allowed",
                i32::MAX
            )));
        }
        let hmm = self.hmm;
        let abc = &self.alphabet;
        // Grows as samples arrive: `n` is caller-chosen and may be huge.
        let mut samples = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            let mut sq = Sequence::new();
            let mut trace = Trace::new();
            core_emit(hmm, abc, rng, &mut sq, Some(&mut trace))?;
            samples.push((sq, trace));
        }
        let traces: Vec<&Trace> = samples.iter().map(|(_, tr)| tr).collect();
        let (inscount, matmap, alen) = map_core_alignment(hmm.m, &traces);
        let aseq: Vec<Vec<u8>> = samples
            .iter()
            .map(|(seq, trace)| {
                let mut row = render_core_alignment_row(abc, seq, trace, &inscount, &matmap, alen);
                rejustify_insertions(abc, &mut row, hmm.m, &inscount, &matmap);
                row
            })
            .collect();
        Ok(Msa {
            name: String::new(),
            acc: None,
            desc: None,
            author: None,
            sqname: (1..=n).map(|i| format!("{}-sample{i}", hmm.name)).collect(),
            sqacc: vec![String::new(); n],
            sqdesc: vec![String::new(); n],
            weights: None,
            aseq,
            pp: vec![None; n],
            nseq: n,
            alen,
            rf: Some(core_rf_line(hmm.m, &inscount, &matmap, alen)),
            mm: crate::align::project_model_mask(
                hmm,
                alen,
                matmap.iter().skip(1).copied().map(Some),
            ),
            ss_cons: None,
            sa_cons: None,
            pp_cons: None,
            cutoffs: StockholmCutoffs::default(),
        })
    }
}

/// The majority-residue consensus of `hmm`, in text (`hmmemit -c`): the most
/// probable residue of each match state; masked positions are the unknown
/// residue (`X`/`N`).
///
/// C: p7_emit_SimpleConsensus (hmmer/src/emit.c)
pub fn consensus(hmm: &Hmm) -> HmmerResult<Vec<u8>> {
    let abc = hmm.check_shape()?;
    Ok(simple_consensus(hmm, &abc))
}

/// The consensus of `hmm` with probability-dependent case (`hmmemit -C`):
/// uppercase where the top residue's probability is at least `min_upper`,
/// lowercase where it is at least `min_lower`, else the unknown residue
/// (`--minl`, `--minu`; both default 0).
///
/// C: p7_emit_FancyConsensus (hmmer/src/emit.c)
pub fn fancy_consensus(hmm: &Hmm, min_lower: f32, min_upper: f32) -> HmmerResult<Vec<u8>> {
    let abc = hmm.check_shape()?;
    Ok(fancy_consensus_text(hmm, &abc, min_lower, min_upper))
}

/// C: none (Rust-only)
///
/// Check the distributions emission samples from: each must be finite,
/// non-negative and sum to one within the tolerance `esl_rnd_FChoose`
/// asserts (0.99..1.01), and an insert state that can be entered must be
/// able to leave (`t_IM > 0`), or sampling would never end.
fn check_sampling_distributions(hmm: &Hmm) -> HmmerResult<()> {
    let ok = |p: &[f32]| {
        let sum: f64 = p.iter().map(|&x| x as f64).sum();
        p.iter().all(|x| x.is_finite() && *x >= 0.0) && sum > 0.99 && sum < 1.01
    };
    // Whether delete state k can be entered (from M or D at node k-1).
    let mut delete_reachable = false;
    for k in 0..=hmm.m {
        let t = &hmm.t[k];
        if k > 0 {
            let prev = &hmm.t[k - 1];
            delete_reachable = prev[MD] > 0.0 || (delete_reachable && prev[DD] > 0.0);
        }
        if !ok(&t[MM..=MD]) || (k > 0 && !ok(&hmm.mat[k])) || (delete_reachable && !ok(&t[DM..=DD]))
        {
            return Err(HmmerError::InvalidArg(format!(
                "model parameters at node {k} are not probability distributions"
            )));
        }
        // Insert state k is only sampled when it can be entered.
        if t[MI] > 0.0 && (!ok(&t[IM..=II]) || t[IM] <= 0.0 || !ok(&hmm.ins[k])) {
            return Err(HmmerError::InvalidArg(format!(
                "model insert state {k} is not a probability distribution that can be left"
            )));
        }
    }
    Ok(())
}

fn simple_consensus(hmm: &Hmm, abc: &Alphabet) -> Vec<u8> {
    let mut seq = Vec::with_capacity(hmm.m);
    for node in 1..=hmm.m {
        if masked_node(hmm, node) {
            seq.push(abc.sym[abc.unknown_code() as usize]);
        } else {
            seq.push(abc.sym[argmax(&hmm.mat[node][..abc.k])]);
        }
    }
    seq
}

fn fancy_consensus_text(hmm: &Hmm, abc: &Alphabet, min_lower: f32, min_upper: f32) -> Vec<u8> {
    let unknown = (abc.sym[abc.unknown_code() as usize] as char).to_ascii_lowercase() as u8;
    let mut seq = Vec::with_capacity(hmm.m);
    for node in 1..=hmm.m {
        if masked_node(hmm, node) {
            seq.push(unknown);
        } else {
            let x = argmax(&hmm.mat[node][..abc.k]);
            let p = hmm.mat[node][x];
            let c = abc.sym[x] as char;
            if p < min_lower {
                seq.push(unknown);
            } else if p >= min_upper {
                seq.push(c.to_ascii_uppercase() as u8);
            } else {
                seq.push(c.to_ascii_lowercase() as u8);
            }
        }
    }
    seq
}

fn core_emit(
    hmm: &Hmm,
    abc: &Alphabet,
    rng: &mut MersenneTwister,
    sq: &mut Sequence,
    mut trace: Option<&mut Trace>,
) -> HmmerResult<()> {
    sq.reuse();
    let mut k = 0usize;
    let mut i = 0usize;
    let mut state = State::B;

    if let Some(tr) = trace.as_mut() {
        tr.clear();
        tr.append(state, k, i);
    }
    while state != State::E {
        state = match state {
            State::B | State::M => match rng.sample_discrete(&hmm.t[k][MM..=MD]) {
                0 => State::M,
                1 => State::I,
                _ => State::D,
            },
            State::I => match rng.sample_discrete(&hmm.t[k][IM..=II]) {
                0 => State::M,
                _ => State::I,
            },
            State::D => match rng.sample_discrete(&hmm.t[k][DM..=DD]) {
                0 => State::M,
                _ => State::D,
            },
            _ => return Err(HmmerError::Internal("invalid core emit state".into())),
        };

        if matches!(state, State::M | State::D) {
            k += 1;
        }
        if matches!(state, State::M | State::I) {
            i += 1;
        }
        if k == hmm.m + 1 {
            if state == State::M {
                state = State::E;
                k = 0;
            } else {
                return Err(HmmerError::Format(
                    "model transitions do not end in the last match state".into(),
                ));
            }
        }

        let residue: Option<Dsq> = match state {
            State::M => Some(rng.sample_residue(&hmm.mat[k][..abc.k])),
            State::I => Some(rng.sample_residue(&hmm.ins[k][..abc.k])),
            _ => None,
        };
        if let Some(tr) = trace.as_mut() {
            tr.append(state, k, i);
        }
        if let Some(x) = residue {
            sq.dsq.push(x);
        }
    }
    sq.dsq.push(DSQ_SENTINEL);
    sq.n = sq.dsq.len().saturating_sub(2);
    sq.l = sq.n;
    if let Some(tr) = trace {
        tr.m = hmm.m;
        tr.l = i;
    }
    Ok(())
}

fn profile_emit(
    hmm: &Hmm,
    profile: &ProfileSampler,
    bg: &Bg,
    rng: &mut MersenneTwister,
    sq: &mut Sequence,
    mut trace: Option<&mut Trace>,
) -> HmmerResult<()> {
    sq.reuse();
    let mut k = 0usize;
    let mut i = 0usize;
    let mut kend = hmm.m;
    let mut state = State::N;

    if let Some(tr) = trace.as_mut() {
        tr.clear();
        tr.append(State::S, k, i);
        tr.append(State::N, k, i);
    }
    while state != State::T {
        let previous = state;
        state = match state {
            State::B => {
                if let Some(weights) = &profile.local_starts {
                    k = rng.sample_discrete(weights);
                    kend = k + rng.roll(hmm.m - k + 1);
                    State::M
                } else {
                    match rng.sample_discrete(&hmm.t[0][MM..=MD]) {
                        0 => {
                            k = 1;
                            State::M
                        }
                        1 => {
                            k = 0;
                            State::I
                        }
                        _ => {
                            k = 1;
                            State::D
                        }
                    }
                }
            }
            State::M => {
                if k == kend {
                    State::E
                } else {
                    match rng.sample_discrete(&hmm.t[k][MM..=MD]) {
                        0 => State::M,
                        1 => State::I,
                        _ => State::D,
                    }
                }
            }
            State::D => {
                if k == kend {
                    State::E
                } else if rng.sample_discrete(&hmm.t[k][DM..=DD]) == 0 {
                    State::M
                } else {
                    State::D
                }
            }
            State::I => {
                if rng.sample_discrete(&hmm.t[k][IM..=II]) == 0 {
                    State::M
                } else {
                    State::I
                }
            }
            State::N => {
                if rng.sample_discrete(&profile.special[P7P_N]) == P7P_MOVE {
                    State::B
                } else {
                    State::N
                }
            }
            State::E => {
                if rng.sample_discrete(&profile.special[P7P_E]) == P7P_MOVE {
                    State::C
                } else {
                    State::J
                }
            }
            State::C => {
                if rng.sample_discrete(&profile.special[P7P_C]) == P7P_MOVE {
                    State::T
                } else {
                    State::C
                }
            }
            State::J => {
                if rng.sample_discrete(&profile.special[P7P_J]) == P7P_MOVE {
                    State::B
                } else {
                    State::J
                }
            }
            _ => return Err(HmmerError::Internal("invalid profile emit state".into())),
        };

        if state == State::E {
            k = 0;
        } else if state == State::M && previous != State::B {
            k += 1;
        } else if state == State::D {
            // Glocal B->D sets k to 1 before this advance. A one-node model
            // has no second delete state.
            k = (k + 1).min(hmm.m);
        }

        let residue = if state == State::M {
            Some(rng.sample_residue(&hmm.mat[k][..hmm.abc_k]))
        } else if state == State::I {
            Some(rng.sample_residue(&hmm.ins[k][..hmm.abc_k]))
        } else if matches!(state, State::N | State::C | State::J) && previous == state {
            Some(rng.sample_residue(&bg.f[..hmm.abc_k]))
        } else {
            None
        };

        if let Some(x) = residue {
            i += 1;
            sq.dsq.push(x);
        }
        if let Some(tr) = trace.as_mut() {
            tr.append(state, k, i);
        }
    }

    sq.dsq.push(DSQ_SENTINEL);
    sq.n = sq.dsq.len().saturating_sub(2);
    sq.l = sq.n;
    if let Some(tr) = trace {
        tr.m = hmm.m;
        tr.l = i;
    }
    Ok(())
}

fn map_core_alignment(m: usize, traces: &[&Trace]) -> (Vec<usize>, Vec<usize>, usize) {
    let mut inscount = vec![0usize; m + 1];
    let mut insnum = vec![0usize; m + 1];
    for tr in traces {
        insnum.fill(0);
        for z in 1..tr.n {
            if tr.st[z] == State::I {
                insnum[tr.k[z]] += 1;
            }
        }
        for k in 0..=m {
            inscount[k] = inscount[k].max(insnum[k]);
        }
    }

    let mut matmap = vec![0usize; m + 1];
    let mut alen = inscount[0];
    for k in 1..=m {
        matmap[k] = alen;
        alen += 1 + inscount[k];
    }
    (inscount, matmap, alen)
}

fn render_core_alignment_row(
    abc: &Alphabet,
    sq: &Sequence,
    tr: &Trace,
    inscount: &[usize],
    matmap: &[usize],
    alen: usize,
) -> Vec<u8> {
    let mut row = vec![b'.'; alen];
    for k in 1..matmap.len() {
        row[matmap[k]] = b'-';
    }
    let mut used_insert = vec![0usize; inscount.len()];
    for z in 0..tr.n {
        match tr.st[z] {
            State::M => row[matmap[tr.k[z]]] = abc.sym[sq.dsq[tr.i[z]] as usize],
            State::D => row[matmap[tr.k[z]]] = b'-',
            State::I => {
                let base = if tr.k[z] == 0 { 0 } else { matmap[tr.k[z]] + 1 };
                let col = base + used_insert[tr.k[z]];
                row[col] = (abc.sym[sq.dsq[tr.i[z]] as usize] as char).to_ascii_lowercase() as u8;
                used_insert[tr.k[z]] += 1;
            }
            _ => {}
        }
    }
    row
}

/// Rejustify the inserted residues of a single alignment row, mirroring Easel's
/// `rejustify_insertions_digital()` (`tracealign.c`). For each node `k` whose
/// insert column run is longer than 1, residues are split in half: the first
/// `nres/2` stay left-justified and the remainder are pushed flush-right within
/// the run (gaps fall in the middle). The N-terminal run (`k == 0`) is fully
/// right-justified (`nres -> 0` left), and the C-terminal run (`k == m`) is left
/// untouched (the C loop runs `k = 0 .. m-1`).
///
/// Columns are 0-based here: match node `k` (`k >= 1`) occupies `matmap[k]` and
/// its insert run is `matmap[k]+1 ..= matmap[k]+inscount[k]`; the N-terminal run
/// is `0 ..= inscount[0]-1`.
fn rejustify_insertions(
    abc: &Alphabet,
    row: &mut [u8],
    m: usize,
    inscount: &[usize],
    matmap: &[usize],
) {
    let is_residue = |c: u8| {
        let up = c.to_ascii_uppercase();
        up != b'.' && up != b'-' && abc.sym[..abc.k].contains(&up)
    };

    for k in 0..m {
        if inscount[k] <= 1 {
            continue;
        }
        // Insert run [lo, hi] inclusive, 0-based.
        let (lo, hi) = if k == 0 {
            (0usize, inscount[0] - 1)
        } else {
            (matmap[k] + 1, matmap[k] + inscount[k])
        };

        let nres = row[lo..=hi].iter().filter(|&&c| is_residue(c)).count();
        // N-terminus is fully right-justified; otherwise split in half (the
        // number of residues that stay left-justified).
        let nleft = if k == 0 { 0 } else { nres / 2 };
        let split = lo + nleft; // first column that receives right-justified content

        // Pack residues toward the right end (hi down to split), then gap-fill.
        let mut npos = hi as isize;
        let mut opos = hi as isize;
        while opos >= split as isize {
            if !is_residue(row[opos as usize]) {
                opos -= 1;
            } else {
                row[npos as usize] = row[opos as usize];
                npos -= 1;
                opos -= 1;
            }
        }
        while npos >= split as isize {
            row[npos as usize] = b'.';
            npos -= 1;
        }
    }
}

fn core_rf_line(m: usize, inscount: &[usize], matmap: &[usize], alen: usize) -> Vec<u8> {
    let mut rf = vec![b'.'; alen];
    for k in 1..=m {
        rf[matmap[k]] = b'x';
        for col in matmap[k] + 1..matmap[k] + 1 + inscount[k] {
            rf[col] = b'.';
        }
    }
    rf
}

fn masked_node(hmm: &Hmm, node: usize) -> bool {
    hmm.mm
        .as_ref()
        .and_then(|mm| mm.get(node))
        .is_some_and(|&c| c == b'm')
}

fn argmax(xs: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in xs.iter().enumerate() {
        if x > best_v {
            best_i = i;
            best_v = x;
        }
    }
    best_i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejustify_splits_inserts_like_easel() {
        // One node (k=1) with an insert run of width 3 holding two residues.
        // matmap[1]=0 (match col), insert run = cols 1..=3, match2 at col 4.
        // Easel: nres=2 -> nleft=1; left residue stays at col1, the other
        // flushes right to col3, gap in the middle: "s.s".
        let abc = Alphabet::amino();
        let inscount = vec![0usize, 3usize, 0usize];
        let matmap = vec![0usize, 0usize, 4usize];
        let mut row = b"Ass.-".to_vec(); // left-justified inserts before rejustify
        rejustify_insertions(&abc, &mut row, 2, &inscount, &matmap);
        assert_eq!(&row, b"As.s-");
    }

    #[test]
    fn simple_consensus_uses_masked_unknown_code() {
        let mut hmm = Hmm::new(2, crate::alphabet::AlphabetType::Amino, 20);
        hmm.name = "x".to_string();
        hmm.mat[1][0] = 1.0;
        hmm.mat[2][1] = 1.0;
        hmm.mm = Some(vec![b' ', b'.', b'm', b'\0']);
        let abc = Alphabet::amino();
        assert_eq!(simple_consensus(&hmm, &abc), b"AX");
    }

    #[test]
    fn fancy_consensus_applies_thresholds_and_case() {
        let mut hmm = Hmm::new(3, crate::alphabet::AlphabetType::Amino, 20);
        hmm.mat[1][0] = 0.2;
        hmm.mat[2][1] = 0.5;
        hmm.mat[3][2] = 0.9;
        let abc = Alphabet::amino();
        assert_eq!(fancy_consensus_text(&hmm, &abc, 0.4, 0.8), b"xcD");
    }

    #[test]
    fn glocal_profile_emits_through_a_one_node_start_delete() {
        let abc = Alphabet::amino();
        let mut hmm = Hmm::new(1, abc.abc_type, abc.k);
        hmm.t[0][MD] = 1.0;
        hmm.t[1][MM] = 1.0;
        hmm.t[1][DM] = 1.0;
        hmm.mat[1][0] = 1.0;
        let emitter = Emitter::new(
            &hmm,
            EmitSource::Profile {
                mode: SearchMode::GlocalUnihit,
                target_length: 0,
            },
        )
        .unwrap();
        let sq = emitter.emit(&mut MersenneTwister::new(42)).unwrap();
        assert_eq!(sq.n, 0);
        assert_eq!(sq.dsq, [DSQ_SENTINEL, DSQ_SENTINEL]);
    }

    #[test]
    fn core_alignment_renders_stockholm_shape() {
        let mut hmm = Hmm::new(2, crate::alphabet::AlphabetType::Amino, 20);
        hmm.t[0][MM] = 1.0;
        hmm.t[1][MM] = 1.0;
        hmm.t[2][MM] = 1.0;
        hmm.mat[1][0] = 1.0;
        hmm.mat[2][1] = 1.0;
        let abc = Alphabet::amino();
        let mut rng = MersenneTwister::new(1);
        let _ = &abc;
        hmm.name = "h".to_string();
        let msa = Emitter::new(&hmm, EmitSource::Model)
            .unwrap()
            .emit_alignment(1, &mut rng)
            .unwrap();
        let mut out = Vec::new();
        crate::msa::write_msa(&mut out, &msa, crate::msa::MsaFormat::Stockholm, true).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("# STOCKHOLM 1.0\n\n"));
        assert!(text.contains("h-sample1 AC"));
        assert!(text.contains("#=GC RF   xx"));
        assert!(text.ends_with("//\n"));
    }

    #[test]
    fn profile_emit_matches_c_fixed_seed_fn3_modes() {
        let hmm = crate::hmmfile::read_hmm_file(std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        )))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);

        let cases = [
            (
                SearchMode::LocalMultihit,
                b"DIYCALVTEVALHMLTKFRHDAEEAKIHVTLLKTMEYGLQGTQSPHPSGISESHLVALWFRSIGMILGKKAYYKRETQQLVNEFTIAAQGRRYTQEELTEDDNTSTEYEVHQQWVANTTEI".as_slice(),
            ),
            (
                SearchMode::LocalUnihit,
                b"DIYCALVTEVALHMLTKFRHDGADGAGHFTVDKIVPPYAADGQGTQSPHPSGISESHLVALWFRSIGMILGKKAYYKRETQQLVNEFTIAAQGRRYTQEELTEDLDMVR".as_slice(),
            ),
            (
                SearchMode::GlocalMultihit,
                b"DIYCALVTEVALHMLTKFRHDIDKPTILKSKEAHERELTLQWSPSQYSGGSRDSMFKVTYSAFNSSKSQKITVEEKGPQYAITYLNAEVGFALKVQTVRDEGTGDWHMVRTMEVAHHVVVCNVTDNKVYVSWAKARAPNARNTFYRLVYKPSNSMHMWKERIRKSNHGTSQAVSDEGLLEGEQYGIKVSAVTPNLPQPQSRWLMVKPHMEELG".as_slice(),
            ),
            (
                SearchMode::GlocalUnihit,
                b"DIYCALVTEVALHMLTKFRHDGADGAGHFTVDKIVPPYAADGQGTQSPKETSDPQALVVYSAKSVTLNWNHPEEGIRNYSGFYYSLDEVEAAPGPNSTQDEETEDTFGDGVLKVAGLVVVANYTFKLTYVSGADFRNA".as_slice(),
            ),
        ];

        for (mode, expected) in cases {
            let source = EmitSource::Profile {
                mode,
                target_length: 25,
            };
            let emitter = Emitter::new(&hmm, source).unwrap();
            let mut rng = MersenneTwister::new(7);
            let seq = emitter.emit(&mut rng).unwrap();
            assert_eq!(seq.residue_text(&abc), expected);
            let gm = emitter.profile.as_ref().unwrap();
            let mut rng = MersenneTwister::new(7);
            let mut trace = Trace::new();
            let mut sq = Sequence::new();
            profile_emit(&hmm, gm, &bg, &mut rng, &mut sq, Some(&mut trace)).unwrap();
            assert_eq!(trace.st.first(), Some(&State::S));
            assert_eq!(trace.st.last(), Some(&State::T));
        }
    }
}
