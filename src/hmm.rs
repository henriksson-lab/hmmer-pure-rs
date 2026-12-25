//! P7_HMM - Core profile HMM model.
//! Direct port of HMMER's P7_HMM data structure.

use crate::alphabet::{Alphabet, AlphabetType};
use crate::errors::{HmmerError, HmmerResult};

/// Number of statistical parameters stored in models
pub const NEVPARAM: usize = 6;
/// Number of Pfam score cutoffs stored in models
pub const NCUTOFFS: usize = 6;
/// Maximum alphabet size
pub const MAXABET: usize = 20;

/// Number of transitions per node
pub const NTRANSITIONS: usize = 7;

// Transition indices
pub const MM: usize = 0;
pub const MI: usize = 1;
pub const MD: usize = 2;
pub const IM: usize = 3;
pub const II: usize = 4;
pub const DM: usize = 5;
pub const DD: usize = 6;

// E-value parameter indices
pub const P7_MMU: usize = 0;
pub const P7_MLAMBDA: usize = 1;
pub const P7_VMU: usize = 2;
pub const P7_VLAMBDA: usize = 3;
pub const P7_FTAU: usize = 4;
pub const P7_FLAMBDA: usize = 5;

// Cutoff indices
pub const P7_GA1: usize = 0;
pub const P7_GA2: usize = 1;
pub const P7_TC1: usize = 2;
pub const P7_TC2: usize = 3;
pub const P7_NC1: usize = 4;
pub const P7_NC2: usize = 5;

// Flag constants
pub const P7H_HASBITS: u32 = 1 << 0;
pub const P7H_DESC: u32 = 1 << 1;
pub const P7H_RF: u32 = 1 << 2;
pub const P7H_CS: u32 = 1 << 3;
pub const P7H_STATS: u32 = 1 << 7;
pub const P7H_MAP: u32 = 1 << 8;
pub const P7H_ACC: u32 = 1 << 9;
pub const P7H_GA: u32 = 1 << 10;
pub const P7H_TC: u32 = 1 << 11;
pub const P7H_NC: u32 = 1 << 12;
pub const P7H_CA: u32 = 1 << 13;
pub const P7H_COMPO: u32 = 1 << 14;
pub const P7H_CHKSUM: u32 = 1 << 15;
pub const P7H_CONS: u32 = 1 << 16;
pub const P7H_MMASK: u32 = 1 << 17;

pub const EVPARAM_UNSET: f32 = -99999.0;
pub const CUTOFF_UNSET: f32 = -99999.0;
pub const COMPO_UNSET: f32 = -1.0;

/// Core profile HMM model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Hmm {
    /// Model length (number of nodes)
    pub m: usize,
    /// Alphabet type
    pub abc_type: AlphabetType,
    /// Alphabet size (K)
    pub abc_k: usize,

    /// Transition probabilities: `t[0..M][0..6]`
    /// `t[0]` = begin transitions, `t[1..M]` = node transitions
    pub t: Vec<[f32; NTRANSITIONS]>,
    /// Match emission probabilities: `mat[0..M][0..K-1]`
    /// `mat[0]` is unused (begins at 1)
    pub mat: Vec<Vec<f32>>,
    /// Insert emission probabilities: `ins[0..M][0..K-1]`
    pub ins: Vec<Vec<f32>>,

    // Annotation
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub rf: Option<Vec<u8>>,        // 0..M+1
    pub mm: Option<Vec<u8>>,        // model mask, 0..M+1
    pub consensus: Option<Vec<u8>>, // 0..M+1
    pub cs: Option<Vec<u8>>,        // 0..M+1
    pub ca: Option<Vec<u8>>,        // 0..M+1

    // Metadata
    pub comlog: Option<String>,
    pub nseq: i32,
    pub eff_nseq: f32,
    pub max_length: i32,
    pub ctime: Option<String>,
    pub map: Option<Vec<i32>>, // 0..M+1
    pub checksum: u32,

    // Statistical parameters
    pub evparam: [f32; NEVPARAM],
    pub cutoff: [f32; NCUTOFFS],
    pub compo: [f32; MAXABET],

    // Flags
    pub flags: u32,
}

impl Hmm {
    /// Allocate a new P7_HMM with `m` nodes for an alphabet of size `abc_k`.
    ///
    /// All transition and emission tables are zeroed; metadata fields are set
    /// to their "unset" sentinels. Combines the C shell+body allocation:
    /// counterpart to `p7_hmm_Create()` / `p7_hmm_CreateBody()`.
    ///
    /// `m` counts match states; `abc_k` is the number of canonical residues
    /// (20 for amino acids, 4 for DNA/RNA) and must agree with `abc_type`.
    /// Nodes are 1-based, with extra node-0 tables for begin/insert transitions.
    /// This allocates storage only: fill and normalize probability tables before
    /// configuring a scoring profile or computing occupancy.
    ///
    /// Like `Vec::with_capacity`, this panics (capacity overflow) or aborts
    /// (out of memory) if `m` nodes cannot be allocated. Use
    /// [`Hmm::try_new`] when `m` comes from untrusted input.
    pub fn new(m: usize, abc_type: AlphabetType, abc_k: usize) -> Self {
        // Saturating, so an absurd `m` fails in the allocator rather than in
        // the size arithmetic.
        let rows = m.saturating_add(1);
        let t = vec![[0.0f32; NTRANSITIONS]; rows];
        let mat = vec![vec![0.0f32; abc_k]; rows];
        let ins = vec![vec![0.0f32; abc_k]; rows];
        Self::with_tables(m, abc_type, abc_k, t, mat, ins)
    }

    /// C: p7_hmm_Create (hmmer/src/p7_hmm.c), returning its allocation
    /// failure
    ///
    /// As [`Hmm::new`], but returns [`HmmerError::Range`] instead of failing
    /// when the tables for `m` nodes overflow `usize` or cannot be
    /// allocated, and [`HmmerError::Alphabet`] when `abc_k` disagrees with a
    /// known `abc_type`.
    pub fn try_new(m: usize, abc_type: AlphabetType, abc_k: usize) -> HmmerResult<Self> {
        if abc_type != AlphabetType::Unknown && Alphabet::new(abc_type)?.k != abc_k {
            return Err(HmmerError::Alphabet(
                "model alphabet size does not match its alphabet type".into(),
            ));
        }
        let too_big = || HmmerError::Range(format!("model of {m} nodes is too large"));
        let rows = m.checked_add(1).ok_or_else(too_big)?;
        // Every table row is at least one f32; reject sizes whose byte count
        // overflows before trying to allocate.
        rows.checked_mul(NTRANSITIONS.max(abc_k))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(too_big)?;
        let mut t = Vec::new();
        t.try_reserve_exact(rows).map_err(|_| too_big())?;
        t.resize(rows, [0.0f32; NTRANSITIONS]);
        let emissions = || -> HmmerResult<Vec<Vec<f32>>> {
            let mut table = Vec::new();
            table.try_reserve_exact(rows).map_err(|_| too_big())?;
            for _ in 0..rows {
                let mut row = Vec::new();
                row.try_reserve_exact(abc_k).map_err(|_| too_big())?;
                row.resize(abc_k, 0.0f32);
                table.push(row);
            }
            Ok(table)
        };
        let mat = emissions()?;
        let ins = emissions()?;
        Ok(Self::with_tables(m, abc_type, abc_k, t, mat, ins))
    }

    /// The C shell of `p7_hmm_Create`, given its probability tables.
    fn with_tables(
        m: usize,
        abc_type: AlphabetType,
        abc_k: usize,
        t: Vec<[f32; NTRANSITIONS]>,
        mat: Vec<Vec<f32>>,
        ins: Vec<Vec<f32>>,
    ) -> Self {
        Hmm {
            m,
            abc_type,
            abc_k,
            t,
            mat,
            ins,
            name: String::new(),
            acc: None,
            desc: None,
            rf: None,
            mm: None,
            consensus: None,
            cs: None,
            ca: None,
            comlog: None,
            nseq: -1,
            eff_nseq: -1.0,
            max_length: -1,
            ctime: None,
            map: None,
            checksum: 0,
            evparam: [EVPARAM_UNSET; NEVPARAM],
            cutoff: [CUTOFF_UNSET; NCUTOFFS],
            compo: [COMPO_UNSET; MAXABET],
            flags: 0,
        }
    }

    /// C: none (Rust-only)
    ///
    /// Check that the model's dimensions are consistent: a known alphabet
    /// whose size is `abc_k`, at least one node, and transition and emission
    /// tables covering nodes `0..=m` with one entry per canonical residue.
    /// Returns the model's alphabet. Entry points that index the tables by
    /// `m` and `abc_k` call this first, since the fields are public.
    pub(crate) fn check_shape(&self) -> HmmerResult<Alphabet> {
        if self.abc_type == AlphabetType::Unknown {
            return Err(HmmerError::Alphabet("model alphabet is unknown".into()));
        }
        let abc = Alphabet::new(self.abc_type)?;
        if self.abc_k != abc.k {
            return Err(HmmerError::Alphabet(
                "model alphabet size does not match its alphabet type".into(),
            ));
        }
        if self.m == 0 {
            return Err(HmmerError::InvalidArg("model has no match states".into()));
        }
        if self.t.len() <= self.m || self.mat.len() <= self.m || self.ins.len() <= self.m {
            return Err(HmmerError::InvalidArg(
                "model probability tables are shorter than the model length".into(),
            ));
        }
        if self.mat[..=self.m]
            .iter()
            .chain(&self.ins[..=self.m])
            .any(|row| row.len() != abc.k)
        {
            return Err(HmmerError::InvalidArg(
                "model emission row has wrong alphabet size".into(),
            ));
        }
        Ok(abc)
    }
}

/// Port of `p7_hmm_CalculateOccupancy()` (p7_hmm.c:1338).
///
/// `mocc[k]` is the expected occupancy of match state k; `iocc[k]` that of
/// insert state k. Both slices must be at least `hmm.m + 1` long.
///
/// The mixed precision is C's, not an accident: `1.0` is a `double` literal, so
/// `(1.0 - mocc[k-1]) * hmm->t[k-1][p7H_DM]` is evaluated in double and only
/// the final sum is narrowed back to `float`. The first product stays in
/// `float`. Computing the whole line in `f32` shifts results in the last bits.
///
/// `hmm` must contain valid core probabilities. Match outputs are 1-based
/// with `mocc[0] = 0`; `iocc[0]` describes the initial insert state. Insert
/// occupancies count expected emissions and can exceed 1. Undersized output
/// slices or model tables leave the outputs unwritten.
pub fn calculate_occupancy(hmm: &Hmm, mocc: &mut [f32], iocc: Option<&mut [f32]>) {
    if mocc.len() <= hmm.m
        || hmm.t.len() <= hmm.m
        || iocc.as_ref().is_some_and(|iocc| iocc.len() <= hmm.m)
    {
        return;
    }
    mocc[0] = 0.0; // no M_0 state
    if hmm.m >= 1 {
        mocc[1] = hmm.t[0][MI] + hmm.t[0][MM]; // initialize w/ 1 - B->D_1
    }
    for k in 2..=hmm.m {
        let prev = mocc[k - 1];
        let match_or_insert = prev * (hmm.t[k - 1][MM] + hmm.t[k - 1][MI]);
        let delete_entry = (1.0_f64 - prev as f64) * hmm.t[k - 1][DM] as f64;
        mocc[k] = (match_or_insert as f64 + delete_entry) as f32;
    }

    if let Some(iocc) = iocc {
        iocc[0] = hmm.t[0][MI] / hmm.t[0][IM];
        for k in 1..=hmm.m {
            iocc[k] = mocc[k] * hmm.t[k][MI] / hmm.t[k][IM];
        }
    }
}

/// Port of `p7_hmm_SetComposition()` (p7_hmm.c:625).
///
/// Sets `hmm.compo[]` to the model's expected residue composition, weighting
/// each match emission by its occupancy and each insert emission by its insert
/// occupancy, then normalizing. Raises `P7H_COMPO`.
///
/// Requires a nonempty HMM with valid transition and emission probabilities.
/// The result is stored in canonical alphabet order in `hmm.compo`;
/// this mutates the annotation and flags, not the emission tables. A model
/// with inconsistent dimensions is left unchanged.
pub fn set_composition(hmm: &mut Hmm) {
    if hmm.check_shape().is_err() {
        return;
    }
    let mut mocc = vec![0.0_f32; hmm.m + 1];
    let mut iocc = vec![0.0_f32; hmm.m + 1];
    calculate_occupancy(hmm, &mut mocc, Some(&mut iocc));

    let k = hmm.abc_k.min(MAXABET);
    crate::util::vectorops::f_set(&mut hmm.compo[..k], 0.0);
    crate::util::vectorops::f_add_scaled(&mut hmm.compo[..k], &hmm.ins[0][..k], iocc[0]);
    for node in 1..=hmm.m {
        let mocc_k = mocc[node];
        let iocc_k = iocc[node];
        for x in 0..k {
            hmm.compo[x] += hmm.mat[node][x] * mocc_k;
            hmm.compo[x] += hmm.ins[node][x] * iocc_k;
        }
    }

    crate::util::vectorops::f_norm(&mut hmm.compo[..k]);
    hmm.flags |= P7H_COMPO;
}

/// Port of `p7_hmm_SetConsensus()` (p7_hmm.c:702).
///
/// With `dsq` given (C's `sq` argument, used for single-sequence query models),
/// the consensus residue at node k is the query's own residue; otherwise it is
/// the most probable match emission. Either way the symbol is upper-cased when
/// its match-emission probability reaches `mthresh` and lower-cased otherwise.
/// `mthresh` is 0.5 for amino, 0.9 for DNA/RNA, 0.5 for anything else.
///
/// Deviation from C, deliberate: when `dsq[k]` is a *degenerate* code, C
/// evaluates `hmm->mat[k][x]` with `x >= K`, which reads past the end of that
/// node's emission vector into the next node's (P7_HMM allocates `mat` as one
/// contiguous `(M+1)*K` block). That is an out-of-bounds read whose value is an
/// artifact of the allocation, and at `k` near `M` it runs off the allocation
/// entirely. This port treats a degenerate residue as below threshold, i.e.
/// lower-cased. For DNA/RNA, where `mthresh` is 0.9 and single-sequence
/// self-emission probabilities are well under that, canonical residues are
/// lower-cased too, so the two agree in practice.
///
/// `abc` must match the HMM's alphabet. A supplied `dsq` must contain query
/// residues at indices `1..=hmm.m` (excluding its leading sentinel from the
/// count); nodes past the end of a short slice, or of the model's emission
/// table, get a blank consensus. Stores a 1-based ASCII consensus array and
/// sets `P7H_CONS`, replacing any previous consensus annotation.
pub fn set_consensus(hmm: &mut Hmm, abc: &crate::alphabet::Alphabet, dsq: Option<&[u8]>) {
    let mthresh: f32 = match hmm.abc_type {
        AlphabetType::Dna | AlphabetType::Rna => 0.9,
        _ => 0.5,
    };

    let mut cons = vec![b' '; hmm.m + 2];
    for node in 1..=hmm.m {
        let Some(row) = hmm.mat.get(node).and_then(|row| row.get(..abc.k)) else {
            continue;
        };
        let x = match dsq {
            Some(dsq) => match dsq.get(node) {
                Some(&x) => x as usize,
                None => continue,
            },
            None => {
                // Easel selects the first residue among tied maxima.
                let mut best = 0;
                for (i, &p) in row.iter().enumerate().skip(1) {
                    if p > row[best] {
                        best = i;
                    }
                }
                best
            }
        };
        if x >= abc.kp {
            continue;
        }
        let sym = abc.sym[x];
        let p = if x < abc.k { row[x] } else { 0.0 };
        cons[node] = if p >= mthresh {
            sym.to_ascii_uppercase()
        } else {
            sym.to_ascii_lowercase()
        };
    }
    hmm.consensus = Some(cons);
    hmm.flags |= P7H_CONS;
}
