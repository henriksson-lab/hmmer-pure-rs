//! P7_TRACE — Viterbi traceback path through the HMM.
//! Port of p7_trace.c and generic_vtrace.c.

use crate::alphabet::{Alphabet, Dsq};
use crate::dp::gmx::*;
use crate::errors::HmmerResult;
use crate::profile::*;

/// State types in a trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    S = 4,  // Start
    N = 5,  // N-terminal
    B = 6,  // Begin
    M = 1,  // Match
    D = 2,  // Delete
    I = 3,  // Insert
    E = 7,  // End
    C = 8,  // C-terminal
    T = 9,  // Terminal
    J = 10, // Join (multi-domain)
    X = 11, // Missing data / fragment marker
}

/// A traceback path through the HMM.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Trace {
    /// State type at each position
    pub st: Vec<State>,
    /// Model node index (1..M for M/D/I, 0 otherwise)
    pub k: Vec<usize>,
    /// Sequence position (1..L for emitting states, 0 otherwise)
    pub i: Vec<usize>,
    /// Trace length
    pub n: usize,
    /// Model length for traces constructed relative to a model/MSA
    pub m: usize,
    /// Sequence/alignment coordinate length
    pub l: usize,
    /// Optional posterior probability annotation, parallel to state path.
    pub pp: Option<Vec<f32>>,
}

impl Trace {
    /// Allocate a new empty (growable, reusable) traceback.
    /// Port of `p7_trace_Create()`; PP storage is allocated lazily on the first
    /// `append_with_pp()` call (matching `p7_trace_CreateWithPP()`).
    pub fn new() -> Self {
        Trace {
            st: Vec::new(),
            k: Vec::new(),
            i: Vec::new(),
            n: 0,
            m: 0,
            l: 0,
            pp: None,
        }
    }

    /// Reinitialize the trace, retaining allocations for reuse.
    /// Port of `p7_trace_Reuse()`.
    /// `m` and `l` metadata are retained; set them separately if reusing the
    /// allocation for a different model or sequence.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.st.clear();
        self.k.clear();
        self.i.clear();
        if let Some(pp) = &mut self.pp {
            pp.clear();
        }
        self.n = 0;
    }

    /// Append one state (no PP) to a left-to-right-growing trace.
    /// Port of `p7_trace_Append()`. For emit-on-transition states (N/C/J), the
    /// first state in a run is recorded with i=0; subsequent ones carry `i`.
    /// `k` is a 1-based model-node index for M/D/I states, and `i` a 1-based
    /// sequence coordinate for emitting states. Unused coordinates are stored
    /// as zero according to the state type. This does not validate the path
    /// or update the trace's model/sequence length metadata.
    #[inline(always)]
    pub fn append(&mut self, state: State, k: usize, i: usize) {
        self.append_internal(state, k, i, None);
    }

    /// Append one state with an associated posterior probability for emitted
    /// residues. Port of `p7_trace_AppendWithPP()`; lazily allocates `self.pp`.
    /// `pp` is silently ignored for nonemitting states (recorded as 0.0).
    /// Coordinates follow [`Self::append`]. `pp` is a linear posterior
    /// probability in `[0, 1]`, not a log probability or a percentage.
    #[inline(always)]
    pub fn append_with_pp(&mut self, state: State, k: usize, i: usize, pp: f32) {
        self.append_internal(state, k, i, Some(pp));
    }

    /// Convert a backwards traceback to a forward trace, retaining the
    /// coordinate and posterior for each emitted residue.
    pub(crate) fn reverse_traceback(&mut self) {
        for z in 0..self.n.saturating_sub(1) {
            let state = self.st[z];
            if matches!(state, State::N | State::J | State::C)
                && state == self.st[z + 1]
                && self.i[z] == 0
                && self.i[z + 1] > 0
            {
                self.i.swap(z, z + 1);
                if let Some(pp) = &mut self.pp {
                    pp.swap(z, z + 1);
                }
            }
        }
        self.st.reverse();
        self.k.reverse();
        self.i.reverse();
        if let Some(pp) = &mut self.pp {
            pp.reverse();
        }
    }

    /// Shared implementation backing both `append` and `append_with_pp`.
    /// Encodes the state-specific rules for which of (k, i, pp) get stored.
    #[inline(always)]
    fn append_internal(&mut self, state: State, k: usize, i: usize, pp: Option<f32>) {
        self.st.push(state);
        // Per-state stored pp (C zeroes pp for all nonemitting states, and for
        // the first N/C/J in a run; see p7_trace_AppendWithPP, p7_trace.c:1056-1085).
        let mut stored_pp = pp.unwrap_or(0.0);
        match state {
            State::N | State::C | State::J => {
                let emitted = self.st.len() > 1 && self.st[self.st.len() - 2] == state;
                self.k.push(0);
                if emitted {
                    self.i.push(i);
                } else {
                    // First N/C/J in a run is non-emitting: i=0, pp=0.0.
                    self.i.push(0);
                    stored_pp = 0.0;
                }
            }
            State::S | State::B | State::E | State::T => {
                self.k.push(0);
                self.i.push(0);
                stored_pp = 0.0;
            }
            State::X => {
                self.k.push(k);
                self.i.push(i);
                stored_pp = 0.0;
            }
            State::D => {
                self.k.push(k);
                self.i.push(0);
                stored_pp = 0.0;
            }
            State::M | State::I => {
                self.k.push(k);
                self.i.push(i);
            }
        }
        if pp.is_some() {
            let n = self.n;
            self.pp.get_or_insert_with(|| vec![0.0; n]).push(stored_pp);
        } else if let Some(pp_values) = &mut self.pp {
            pp_values.push(0.0);
        }
        self.n += 1;
    }

    /// Return the (hmmfrom, hmmto, sqfrom, sqto) bounds of the first domain
    /// (states between the first B and the next E). Port of
    /// `p7_trace_GetDomainCoords()` restricted to the first domain.
    /// Bounds are 1-based and inclusive, anchored on match states. Returns
    /// `None` if no match state is found before the first domain end.
    pub fn domain_coords(&self) -> Option<(usize, usize, usize, usize)> {
        let mut hmmfrom = 0;
        let mut hmmto = 0;
        let mut sqfrom = 0;
        let mut sqto = 0;
        let mut in_domain = false;

        let states = self.st.iter().zip(&self.k).zip(&self.i).take(self.n);
        for ((&st, &k), &i) in states {
            if st == State::B {
                in_domain = true;
            }
            if in_domain && st == State::M {
                if hmmfrom == 0 {
                    hmmfrom = k;
                    sqfrom = i;
                }
                hmmto = k;
                sqto = i;
            }
            if st == State::E {
                break;
            }
        }

        if hmmfrom > 0 {
            Some((hmmfrom, hmmto, sqfrom, sqto))
        } else {
            None
        }
    }
}

impl Default for Trace {
    fn default() -> Self {
        Self::new()
    }
}

/// Float near-equality test. Faithful port of `esl_FCompare_old`
/// (hmmer/easel/easel.c:2400). Used by the Viterbi traceback to compare a DP
/// cell value against `prev + tsc + emission` candidate predecessors.
#[inline]
fn esl_fcompare_old(a: f32, b: f32, tol: f32) -> bool {
    if a.is_infinite() && b.is_infinite() {
        return true;
    }
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    if a == b {
        return true;
    }
    if a.abs() == 0.0 && b.abs() <= tol {
        return true;
    }
    if b.abs() == 0.0 && a.abs() <= tol {
        return true;
    }
    if 2.0 * (a - b).abs() / (a + b).abs() <= tol {
        return true;
    }
    false
}

/// Viterbi traceback: walk a filled generic Viterbi DP matrix `gx` backwards
/// from T to S to recover the optimal state path. Faithful port of
/// `p7_GTrace()` in `hmmer/src/generic_vtrace.c`. Reconstructs an M+I+D path
/// plus the surrounding S/N/B/E/C/J/T scaffold and returns it forward-ordered.
///
/// This is a reconstruction traceback: predecessor scores are compared against
/// the full `prev + tsc + emission` sum in exactly the order Viterbi computed
/// them (B,M,I,D for M-states), per the J1/121 note in the C source, so the
/// near-equality tie-break matches C cell-for-cell.
/// `l` is the target residue count, excluding sentinels; `dsq[1..=l]`
/// must contain codes in the profile alphabet. `gx` must be the completed
/// generic Viterbi matrix for this exact sequence and configured profile,
/// with room for `l` residues and `gm.m` model nodes. A matrix that was not
/// filled by Viterbi for this sequence yields an invalid (truncated)
/// traceback, never a panic.
///
/// Returns [`HmmerError::InvalidArg`] if `gm` has no nodes or score tables
/// that do not fit `gm.m` and its alphabet, if `dsq` is shorter than `l + 1`
/// or holds a residue code outside the alphabet at `1..=l`, or if `gx` is
/// smaller than `gm.m` by `l`.
///
/// [`HmmerError::InvalidArg`]: crate::errors::HmmerError::InvalidArg
pub fn g_trace(dsq: &[Dsq], l: usize, gm: &Profile, gx: &Gmx) -> HmmerResult<Trace> {
    crate::dp::check_seq_args(dsq, l, gm, gx)?;
    let mut tr = Trace::new();
    visit_viterbi_trace(dsq, l, gm, gx, |state, k, i| tr.append(state, k, i));
    if tr.n != 0 {
        tr.m = gm.m;
        tr.l = l;
        tr.reverse_traceback();
    }
    Ok(tr)
}

/// Count the core states in a Viterbi traceback for a matching sequence,
/// profile and DP matrix.
pub(crate) fn viterbi_alignment_length(dsq: &[Dsq], l: usize, gm: &Profile, gx: &Gmx) -> usize {
    let mut length = 0;
    visit_viterbi_trace(dsq, l, gm, gx, |state, _, _| {
        length += usize::from(matches!(state, State::M | State::D | State::I));
    });
    length
}

/// Walk the traceback from T to S for either trace materialization or counting.
fn visit_viterbi_trace(
    dsq: &[Dsq],
    l: usize,
    gm: &Profile,
    gx: &Gmx,
    mut visit: impl FnMut(State, usize, usize),
) {
    let m = gm.m;
    let tol = 1e-5_f32;
    if dsq.len() <= l || !gmx_covers(gx, m, l) {
        return;
    }

    let mut i = l; // position in seq (1..L)
    let mut k = 0usize; // position in model (1..M)

    visit(State::T, k, i);
    visit(State::C, k, i);
    let mut sprv = State::C;

    while sprv != State::S {
        // A valid matrix never traces C/J/I to row 0 or M/D to node 0 (their
        // predecessors are at i-1 or k-1). A malformed one (e.g. all -inf,
        // where every comparison succeeds) can; stop rather than underflow.
        let at_edge = match sprv {
            State::C | State::J | State::I => i == 0,
            State::M => i == 0 || k == 0,
            State::D => k == 0,
            _ => false,
        };
        if at_edge {
            break;
        }
        // rsc[dsq[i]] available only for i>0; emission scores indexed with x=dsq[i].
        let scur: State = match sprv {
            State::C => {
                // C(i) comes from C(i-1) or E(i)
                if esl_fcompare_old(
                    gx.xmx(i, P7G_C),
                    gx.xmx(i - 1, P7G_C) + gm.xsc[P7P_C][P7P_LOOP],
                    tol,
                ) {
                    State::C
                } else if esl_fcompare_old(
                    gx.xmx(i, P7G_C),
                    gx.xmx(i, P7G_E) + gm.xsc[P7P_E][P7P_MOVE],
                    tol,
                ) {
                    State::E
                } else {
                    // C couldn't be traced (impossible in a valid matrix).
                    break;
                }
            }
            State::E => {
                // E connects from any M state; k set here.
                if gm.is_local() {
                    // Can't come from D in a local Viterbi trace.
                    let mut found = 0usize;
                    let mut kk = m;
                    while kk >= 1 {
                        if esl_fcompare_old(gx.xmx(i, P7G_E), gx.mmx(i, kk), tol) {
                            found = kk;
                            break;
                        }
                        kk -= 1;
                    }
                    if found == 0 {
                        break; // E couldn't be traced
                    }
                    k = found;
                    State::M
                } else {
                    // glocal mode: we come from either M_M or D_M
                    if esl_fcompare_old(gx.xmx(i, P7G_E), gx.mmx(i, m), tol) {
                        k = m;
                        State::M
                    } else if esl_fcompare_old(gx.xmx(i, P7G_E), gx.dmx(i, m), tol) {
                        k = m;
                        State::D
                    } else {
                        break; // E couldn't be traced
                    }
                }
            }
            State::M => {
                // M connects from i-1,k-1, or B. Test B-entry FIRST, then MM, IM, DM,
                // comparing against the full prev+tsc+emission sum (J1/121).
                let msc = gm.msc(k, dsq[i] as usize);
                let s = if esl_fcompare_old(
                    gx.mmx(i, k),
                    gx.xmx(i - 1, P7G_B) + gm.tsc(k - 1, P7P_BM) + msc,
                    tol,
                ) {
                    State::B
                } else if esl_fcompare_old(
                    gx.mmx(i, k),
                    gx.mmx(i - 1, k - 1) + gm.tsc(k - 1, P7P_MM) + msc,
                    tol,
                ) {
                    State::M
                } else if esl_fcompare_old(
                    gx.mmx(i, k),
                    gx.imx(i - 1, k - 1) + gm.tsc(k - 1, P7P_IM) + msc,
                    tol,
                ) {
                    State::I
                } else if esl_fcompare_old(
                    gx.mmx(i, k),
                    gx.dmx(i - 1, k - 1) + gm.tsc(k - 1, P7P_DM) + msc,
                    tol,
                ) {
                    State::D
                } else {
                    break; // M couldn't be traced
                };
                k -= 1;
                i -= 1;
                s
            }
            State::D => {
                // D connects from M,D at i,k-1
                let s = if esl_fcompare_old(
                    gx.dmx(i, k),
                    gx.mmx(i, k - 1) + gm.tsc(k - 1, P7P_MD),
                    tol,
                ) {
                    State::M
                } else if esl_fcompare_old(
                    gx.dmx(i, k),
                    gx.dmx(i, k - 1) + gm.tsc(k - 1, P7P_DD),
                    tol,
                ) {
                    State::D
                } else {
                    break; // D couldn't be traced
                };
                k -= 1;
                s
            }
            State::I => {
                // I connects from M,I at i-1,k
                let isc = gm.isc(k, dsq[i] as usize);
                let s = if esl_fcompare_old(
                    gx.imx(i, k),
                    gx.mmx(i - 1, k) + gm.tsc(k, P7P_MI) + isc,
                    tol,
                ) {
                    State::M
                } else if esl_fcompare_old(
                    gx.imx(i, k),
                    gx.imx(i - 1, k) + gm.tsc(k, P7P_II) + isc,
                    tol,
                ) {
                    State::I
                } else {
                    break; // I couldn't be traced
                };
                i -= 1;
                s
            }
            State::N => {
                // N connects from S, N
                if i == 0 {
                    State::S
                } else {
                    State::N
                }
            }
            State::B => {
                // B connects from N, J
                if esl_fcompare_old(
                    gx.xmx(i, P7G_B),
                    gx.xmx(i, P7G_N) + gm.xsc[P7P_N][P7P_MOVE],
                    tol,
                ) {
                    State::N
                } else if esl_fcompare_old(
                    gx.xmx(i, P7G_B),
                    gx.xmx(i, P7G_J) + gm.xsc[P7P_J][P7P_MOVE],
                    tol,
                ) {
                    State::J
                } else {
                    break; // B couldn't be traced
                }
            }
            State::J => {
                // J connects from E(i) or J(i-1)
                if esl_fcompare_old(
                    gx.xmx(i, P7G_J),
                    gx.xmx(i - 1, P7G_J) + gm.xsc[P7P_J][P7P_LOOP],
                    tol,
                ) {
                    State::J
                } else if esl_fcompare_old(
                    gx.xmx(i, P7G_J),
                    gx.xmx(i, P7G_E) + gm.xsc[P7P_E][P7P_LOOP],
                    tol,
                ) {
                    State::E
                } else {
                    break; // J couldn't be traced
                }
            }
            _ => break, // bogus state
        };

        visit(scur, k, i);

        // For NCJ, we had to defer the i decrement.
        if (scur == State::N || scur == State::J || scur == State::C) && scur == sprv {
            i -= 1;
        }

        sprv = scur;
    }
}

/// C: none (Rust-only)
///
/// Whether `gx` has cells for rows `0..=l` and columns `0..=m`, derived from
/// its public buffers (allocated dimensions, not the active `m`/`l`).
fn gmx_covers(gx: &Gmx, m: usize, l: usize) -> bool {
    let rows = gx.xmx.len() / P7G_NXCELLS;
    rows > l
        && gx
            .dp_mem
            .len()
            .checked_div(rows * P7G_NSCELLS)
            .is_some_and(|width| width > m)
}

/// Build the printable alignment-display strings (model, mline, aseq, ppline,
/// rfline) for a single-domain trace `tr`. Equivalent to a minimal
/// `p7_alidisplay_Create()` call. Use `alignment_display_with_pp` for real PPs.
/// Supply a trace for a single domain (the display spans the first through
/// last match state), with 1-based sequence positions into `dsq` and model
/// positions into `hmm`. `abc` must match both. Returns `None` if the trace
/// contains no match states, or positions outside `dsq` (or `pp`). Without
/// posterior data the PP line uses placeholder characters.
pub fn alignment_display(
    tr: &Trace,
    dsq: &[Dsq],
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
) -> Option<AlignmentDisplay> {
    alignment_display_with_pp(tr, dsq, hmm, abc, None)
}

/// Like `alignment_display`, but uses the supplied posterior-probability
/// matrix to emit a real ppline. Port of `p7_alidisplay_Create()` with PPs.
/// Other arguments and empty-trace handling follow [`alignment_display`].
/// `pp`, when present, must contain posterior probabilities on the linear
/// 0-to-1 scale for this sequence/model, indexed by the same 1-based
/// sequence and model coordinates as `tr`. `None` uses placeholders.
pub fn alignment_display_with_pp(
    tr: &Trace,
    dsq: &[Dsq],
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    pp: Option<&crate::dp::gmx::Gmx>,
) -> Option<AlignmentDisplay> {
    alignment_display_with_pp_bg(tr, dsq, hmm, abc, pp, None)
}

/// Like `alignment_display_with_pp` but with an override for the per-residue
/// background frequencies. Used in long_target mode where the model is
/// reparameterized: C's p7_alidisplay_Create compares `FGetEmission > 1.0`
/// (i.e. emission / reparameterized_bg > 1), so Rust's mline `+` threshold
/// needs the same reparameterized bg to be byte-identical.
/// Sequence, trace, and posterior-matrix contracts follow
/// [`alignment_display_with_pp`]. `bg_override` contains canonical residue
/// frequencies in alphabet order; `None` uses default amino frequencies
/// or uniform nucleotide frequencies.
pub fn alignment_display_with_pp_bg(
    tr: &Trace,
    dsq: &[Dsq],
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    pp: Option<&crate::dp::gmx::Gmx>,
    bg_override: Option<&[f32]>,
) -> Option<AlignmentDisplay> {
    alignment_display_with_pp_emission_odds(tr, dsq, hmm, abc, pp, bg_override, None)
}

/// Build an alignment display, optionally using optimized-profile emission
/// odds for C-style match-line `+` decisions.
/// Arguments follow [`alignment_display_with_pp_bg`]. For protein models,
/// `emission_odds` is called with `(model_node, residue_code)`, where the
/// node is 1-based and the residue code is zero-based. It returns a linear
/// emission/background ratio; `None` from the callback falls back to the
/// HMM probability comparison. Nucleotide models use the latter directly.
/// Returns `None` when the trace has no match states.
pub fn alignment_display_with_pp_emission_odds(
    tr: &Trace,
    dsq: &[Dsq],
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    pp: Option<&crate::dp::gmx::Gmx>,
    bg_override: Option<&[f32]>,
    emission_odds: Option<&dyn Fn(usize, usize) -> Option<f32>>,
) -> Option<AlignmentDisplay> {
    display_alignment(tr, dsq, hmm, abc, pp, bg_override, emission_odds, false)
}

/// Render per-step posteriors and all optimized emission odds as C does.
pub(crate) fn alignment_display_from_optimized_trace(
    tr: &Trace,
    dsq: &[Dsq],
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    emission_odds: &dyn Fn(usize, usize) -> Option<f32>,
) -> Option<AlignmentDisplay> {
    display_alignment(tr, dsq, hmm, abc, None, None, Some(emission_odds), true)
}

#[allow(clippy::too_many_arguments)]
fn display_alignment(
    tr: &Trace,
    dsq: &[Dsq],
    hmm: &crate::hmm::Hmm,
    abc: &Alphabet,
    pp: Option<&crate::dp::gmx::Gmx>,
    bg_override: Option<&[f32]>,
    emission_odds: Option<&dyn Fn(usize, usize) -> Option<f32>>,
    optimized_trace: bool,
) -> Option<AlignmentDisplay> {
    // C anchors the display window on M states ONLY (p7_alidisplay.c:108-119):
    // z1 = first p7T_M state, z2 = last p7T_M state. Interior D/I between them
    // are still emitted, but leading/trailing D and I (e.g. a `...M D D E`
    // delete-trailer) are excluded so they don't leak into the display or
    // over-advance hmmto/sqto.
    if tr.st.len() < tr.n || tr.k.len() < tr.n || tr.i.len() < tr.n {
        return None;
    }
    let states = &tr.st[..tr.n];
    let z1 = states.iter().position(|&state| state == State::M)?;
    let z2 = states.iter().rposition(|&state| state == State::M)?;
    let trace_pp = if optimized_trace {
        tr.pp.as_deref()
    } else {
        None
    };
    // The fields are public: reject a trace whose coordinates fall outside
    // `dsq` or the posterior matrix instead of indexing past them.
    let fits = |z: usize| match tr.st[z] {
        State::M | State::I => {
            tr.i[z] < dsq.len() && pp.is_none_or(|pp| gmx_covers(pp, tr.k[z], tr.i[z]))
        }
        _ => true,
    };
    if !(z1..=z2).all(fits) {
        return None;
    }

    let columns = z2 - z1 + 1;
    let rf_annot = hmm.rf.as_ref().filter(|rf| !rf.is_empty() && rf[0] != 0);
    let has_rf = rf_annot.is_some();
    let mut model = String::with_capacity(columns);
    let mut mline = String::with_capacity(columns);
    let mut aseq = String::with_capacity(columns);
    let mut ppline = String::with_capacity(columns);
    let mut rfline = String::with_capacity(if has_rf { columns } else { 0 });
    let mut hmmfrom = 0;
    let mut hmmto = 0;
    let mut sqfrom = 0;
    let mut sqto = 0;

    for z in z1..=z2 {
        match tr.st[z] {
            State::M => {
                let k = tr.k[z];
                let i = tr.i[z];
                if hmmfrom == 0 {
                    hmmfrom = k;
                    sqfrom = i;
                }
                hmmto = k;
                sqto = i;
                if let Some(rf) = rf_annot {
                    rfline.push(if k < rf.len() { rf[k] as char } else { '.' });
                }

                // Model consensus
                let cons_ch = if let Some(ref cons) = hmm.consensus {
                    if k < cons.len() {
                        cons[k] as char
                    } else {
                        'x'
                    }
                } else {
                    'x'
                };
                model.push(cons_ch);

                // Target sequence
                let seq_ch = if i > 0 && (dsq[i] as usize) < abc.kp {
                    abc.sym[dsq[i] as usize] as char
                } else {
                    '?'
                };
                aseq.push(seq_ch);

                // Match line: C HMMER (p7_alidisplay.c:220-224) pushes the
                // model character on identity, `+` when emission-odds ratio
                // exceeds 1.0 (positive log-odds), space otherwise.
                if cons_ch.eq_ignore_ascii_case(&seq_ch) {
                    mline.push(cons_ch);
                } else {
                    let x = dsq[i] as usize;
                    let sc = hmm
                        .mat
                        .get(k)
                        .and_then(|row| row.get(x))
                        .copied()
                        .unwrap_or(0.0);
                    let bg = if let Some(bg_f) = bg_override {
                        bg_f.get(x).copied().unwrap_or(0.25)
                    } else if hmm.abc_k == 4 {
                        0.25_f32
                    } else {
                        crate::bg::AMINO_FREQUENCIES.get(x).copied().unwrap_or(0.05)
                    };
                    let positive_emission = if let Some(get_odds) =
                        emission_odds.filter(|_| optimized_trace || hmm.abc_k > 4)
                    {
                        get_odds(k, x)
                            .map(|odds| odds > 1.0)
                            .unwrap_or(x < hmm.abc_k && sc > bg)
                    } else {
                        x < hmm.abc_k && sc > bg
                    };
                    if positive_emission {
                        mline.push('+');
                    } else {
                        mline.push(' ');
                    }
                }
                // PP for match state
                if let Some(pp_val) = trace_pp.and_then(|values| values.get(z)) {
                    ppline.push(crate::dp::generic_optacc::pp_to_char(pp_val.min(1.0)));
                } else if let Some(pp_mx) = pp {
                    let pp_val = pp_mx.mmx(i, k);
                    ppline.push(crate::dp::generic_optacc::pp_to_char(pp_val.min(1.0)));
                } else {
                    ppline.push('*');
                }
            }
            State::I => {
                let i = tr.i[z];
                let k = tr.k[z];
                if has_rf {
                    rfline.push('.');
                }
                model.push('.');
                let seq_ch = if i > 0 && (dsq[i] as usize) < abc.kp {
                    (abc.sym[dsq[i] as usize] as char).to_ascii_lowercase()
                } else {
                    'x'
                };
                aseq.push(seq_ch);
                mline.push(' ');
                // PP for insert state: C HMMER uses the I-state posterior at
                // (i, k). We look at pp.imx(i, k) when available, else '.'.
                if let Some(pp_val) = trace_pp.and_then(|values| values.get(z)) {
                    ppline.push(crate::dp::generic_optacc::pp_to_char(pp_val.min(1.0)));
                } else if let Some(pp_mx) = pp {
                    let pp_val = pp_mx.imx(i, k);
                    ppline.push(crate::dp::generic_optacc::pp_to_char(pp_val.min(1.0)));
                } else {
                    ppline.push('.');
                }
                if sqto == 0 && sqfrom == 0 {
                    sqfrom = i;
                }
                sqto = i;
            }
            State::D => {
                let k = tr.k[z];
                if hmmfrom == 0 {
                    hmmfrom = k;
                }
                hmmto = k;
                if let Some(rf) = rf_annot {
                    rfline.push(if k < rf.len() { rf[k] as char } else { '.' });
                }

                let cons_ch = if let Some(ref cons) = hmm.consensus {
                    if k < cons.len() {
                        cons[k] as char
                    } else {
                        'x'
                    }
                } else {
                    'x'
                };
                model.push(cons_ch);
                aseq.push('-');
                mline.push(' ');
                ppline.push('.');
            }
            _ => {}
        }
    }

    Some(AlignmentDisplay {
        model,
        mline,
        aseq,
        ppline,
        rfline,
        hmmfrom,
        hmmto,
        sqfrom,
        sqto,
    })
}

/// Compute the same coordinate span as `alignment_display_with_pp` without
/// constructing printable alignment strings.
/// Returns `(hmmfrom, hmmto, sqfrom, sqto)` as 1-based inclusive endpoints,
/// or `None` if there are no match states. Use a single-domain trace;
/// leading/trailing insertions and deletions outside the outer match
/// states are excluded.
pub fn alignment_coords(tr: &Trace) -> Option<(usize, usize, usize, usize)> {
    // M-only anchoring, matching C's p7_alidisplay_Create (z1 = first M,
    // z2 = last M). Leading/trailing D and I are excluded.
    if tr.st.len() < tr.n || tr.k.len() < tr.n || tr.i.len() < tr.n {
        return None;
    }
    let mut z1 = None;
    let mut z2 = None;
    for z in 0..tr.n {
        if tr.st[z] == State::M {
            if z1.is_none() {
                z1 = Some(z);
            }
            z2 = Some(z);
        }
    }

    let z1 = z1?;
    let z2 = z2?;
    let mut hmmfrom = 0;
    let mut hmmto = 0;
    let mut sqfrom = 0;
    let mut sqto = 0;

    for z in z1..=z2 {
        match tr.st[z] {
            State::M => {
                let k = tr.k[z];
                let i = tr.i[z];
                if hmmfrom == 0 {
                    hmmfrom = k;
                    sqfrom = i;
                }
                hmmto = k;
                sqto = i;
            }
            State::I => {
                let i = tr.i[z];
                if sqto == 0 && sqfrom == 0 {
                    sqfrom = i;
                }
                sqto = i;
            }
            State::D => {
                let k = tr.k[z];
                if hmmfrom == 0 {
                    hmmfrom = k;
                }
                hmmto = k;
            }
            _ => {}
        }
    }

    Some((hmmfrom, hmmto, sqfrom, sqto))
}

/// Alignment display data for one domain.
#[non_exhaustive]
pub struct AlignmentDisplay {
    pub model: String,
    pub mline: String,
    pub ppline: String,
    pub aseq: String,
    pub rfline: String,
    pub hmmfrom: usize,
    pub hmmto: usize,
    pub sqfrom: usize,
    pub sqto: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use crate::dp::generic_viterbi::g_viterbi_unchecked;
    use crate::dp::gmx::Gmx;
    use std::path::Path;

    /// Sanity check: a Viterbi traceback over the 20aa toy HMM produces a
    /// well-formed S...T trace covering plausible model and sequence coords.
    #[test]
    fn test_traceback_basic() {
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
        profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL).unwrap();

        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");
        let l = dsq.len() - 2;

        let mut gx = Gmx::new(gm.m, l);
        g_viterbi_unchecked(&dsq, l, &gm, &mut gx);

        let tr = g_trace(&dsq, l, &gm, &gx).unwrap();
        assert!(tr.n > 0, "Trace should be non-empty");

        // Should contain S...B...M...E...C...T
        assert_eq!(tr.st[0], State::S);
        assert_eq!(*tr.st.last().unwrap(), State::T);

        // Check domain coords
        let coords = tr.domain_coords();
        assert!(coords.is_some());
        let (hf, ht, sf, st) = coords.unwrap();
        assert!(hf >= 1 && ht <= 20);
        assert!(sf >= 1 && st <= 20);
    }

    /// `alignment_display` produces nonempty model/aseq strings of equal length
    /// for a basic 20aa Viterbi traceback.
    #[test]
    fn test_alignment_display() {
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
        profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL).unwrap();

        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");
        let l = dsq.len() - 2;

        let mut gx = Gmx::new(gm.m, l);
        g_viterbi_unchecked(&dsq, l, &gm, &mut gx);

        let tr = g_trace(&dsq, l, &gm, &gx).unwrap();
        let ad = alignment_display(&tr, &dsq, &hmm, &abc);
        assert!(ad.is_some());
        let ad = ad.unwrap();
        assert!(!ad.model.is_empty());
        assert!(!ad.aseq.is_empty());
        assert_eq!(ad.model.len(), ad.aseq.len());
    }
}
