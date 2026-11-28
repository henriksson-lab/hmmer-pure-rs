//! Strand-aware DNA/RNA searches with nhmmer's windowed long-target pipeline.
//!
//! [`NucleotideSearcher`] is the nucleotide counterpart of
//! [`crate::Searcher`]: it searches both strands of each target (unless told
//! otherwise), reports hits in forward-strand coordinates with a strand, and
//! computes E-values over the number of residues searched, as `nhmmer` does.
//!
//! Targets are scored in parallel. [`NucleotideSearchSession::add`] buffers
//! targets and searches each full batch on a thread pool, so a plain read loop
//! uses every core without any threading code in the caller. Results are
//! identical to a single-threaded search.
//!
//! FM-index targets (`makehmmerdb`) are not supported here; use the `nhmmer`
//! subcommand for those.

use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::alphabet::{Alphabet, AlphabetType};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::{Hmm, COMPO_UNSET, EVPARAM_UNSET, P7_FLAMBDA, P7_MLAMBDA, P7_VLAMBDA};
use crate::pipeline::{Pipeline, ZSetBy};
use crate::profile::{self, hmm_average_match_composition, Profile, P7_LOCAL};
use crate::sequence::Sequence;
use crate::simd::oprofile::OProfile;
use crate::subcmd::nhmmer::{
    nhmmer_max_length, search_sequence, NhmmerBiasWindowLengths, NhmmerThresholdConfig,
};
use crate::tophits::{Domain, Hit, TopHits, P7_IS_INCLUDED, P7_IS_REPORTED};
use crate::util::cmath::{c_exp_f64, c_log_f64};

/// Which strands of each target to search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Strands {
    /// Search the target as given and its reverse complement (default).
    #[default]
    Both,
    /// Search only the target as given (nhmmer `--watson`).
    Forward,
    /// Search only the reverse complement (nhmmer `--crick`).
    Reverse,
}

impl Strands {
    fn count(self) -> u64 {
        match self {
            Strands::Both => 2,
            Strands::Forward | Strands::Reverse => 1,
        }
    }
}

/// Settings for [`NucleotideSearcher`]; defaults match the `nhmmer` CLI on
/// FASTA targets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NucleotideSearchOptions {
    /// Maximum hit E-value for reporting (default 10).
    pub evalue: f64,
    /// Maximum hit E-value for inclusion (default 0.01).
    pub inclusion_evalue: f64,
    /// Strands to search (default both).
    pub strands: Strands,
    /// Maximum hit window length in residues (nhmmer `--w_length`); `None`
    /// uses the model's `MAXL`, or derives it from the model.
    pub window_length: Option<i32>,
    /// Database size per strand in residues (nhmmer `-Z`, but in residues
    /// rather than megabases), or `None` to count every added residue. Set
    /// this when one search is split over several sessions or processes.
    pub database_residues: Option<f64>,
    /// Bypass the Viterbi and Forward filter gates (nhmmer `--max`). Slower.
    pub max_sensitivity: bool,
    /// Enable the composition bias filter (default true).
    pub bias_filter: bool,
    /// Enable null2 score correction (default true).
    pub null2: bool,
    /// Stochastic traceback seed (default 42).
    pub seed: u32,
    /// Worker threads; 0 (default) uses rayon's global pool, which has one
    /// thread per core unless `RAYON_NUM_THREADS` says otherwise.
    pub threads: usize,
    /// Residues buffered before a batch is searched in parallel (default
    /// 4,000,000). Larger batches use more memory but balance load better.
    pub batch_residues: usize,
}

impl Default for NucleotideSearchOptions {
    fn default() -> Self {
        Self {
            evalue: 10.0,
            inclusion_evalue: 0.01,
            strands: Strands::Both,
            window_length: None,
            database_residues: None,
            max_sensitivity: false,
            bias_filter: true,
            null2: true,
            seed: 42,
            threads: 0,
            batch_residues: 4_000_000,
        }
    }
}

impl NucleotideSearchOptions {
    fn validate(&self) -> HmmerResult<()> {
        for (label, value) in [
            ("evalue", self.evalue),
            ("inclusion_evalue", self.inclusion_evalue),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(HmmerError::InvalidArg(format!(
                    "{label} must be finite and nonnegative"
                )));
            }
        }
        if self
            .database_residues
            .is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err(HmmerError::InvalidArg(
                "database_residues must be finite and positive".into(),
            ));
        }
        if self.window_length.is_some_and(|w| w <= 3) {
            return Err(HmmerError::InvalidArg(
                "window_length must be greater than 3".into(),
            ));
        }
        if self.batch_residues == 0 {
            return Err(HmmerError::InvalidArg(
                "batch_residues must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Scoring state for one calibrated DNA or RNA query model.
///
/// Immutable once built, so one searcher serves all worker threads.
pub struct NucleotideSearcher {
    /// Copy of the query with nhmmer's window length (`max_length`) set.
    hmm: Hmm,
    alphabet: Alphabet,
    background: Bg,
    profile: Profile,
    optimized: OProfile,
    /// Holds the reporting/inclusion thresholds used by final thresholding.
    pipeline: Pipeline,
    thresholds: NhmmerThresholdConfig,
    max_length: i32,
    options: NucleotideSearchOptions,
    pool: Option<rayon::ThreadPool>,
}

impl NucleotideSearcher {
    /// Prepare a search with default options.
    ///
    /// The model must be a calibrated DNA or RNA HMM. Protein models are
    /// rejected; use [`crate::Searcher`] for those.
    pub fn new(hmm: &Hmm) -> HmmerResult<Self> {
        Self::with_options(hmm, NucleotideSearchOptions::default())
    }

    /// Prepare a search with explicit options.
    pub fn with_options(hmm: &Hmm, options: NucleotideSearchOptions) -> HmmerResult<Self> {
        options.validate()?;
        if !matches!(hmm.abc_type, AlphabetType::Dna | AlphabetType::Rna) {
            return Err(HmmerError::Alphabet(
                "nucleotide search requires a DNA or RNA model; use Searcher for protein".into(),
            ));
        }
        if hmm
            .evparam
            .iter()
            .any(|v| !v.is_finite() || *v == EVPARAM_UNSET)
            || [P7_MLAMBDA, P7_VLAMBDA, P7_FLAMBDA]
                .iter()
                .any(|&i| hmm.evparam[i] <= 0.0)
        {
            return Err(HmmerError::NotCalibrated(
                "search requires a calibrated HMM; calibrate the model before constructing a NucleotideSearcher".into(),
            ));
        }
        if !crate::simd::sse::available() {
            return Err(HmmerError::Unsupported(
                "nucleotide search requires x86_64 (SSE2) or aarch64 (NEON)".into(),
            ));
        }

        crate::logsum::p7_flogsuminit();
        crate::util::simd_env::init();

        let alphabet = Alphabet::new(hmm.abc_type);
        let mut background = Bg::new(&alphabet);
        let composition = if hmm.compo[..alphabet.k].iter().all(|v| *v == COMPO_UNSET) {
            hmm_average_match_composition(hmm)
        } else {
            hmm.compo[..alphabet.k].to_vec()
        };
        background.set_filter(hmm.m, &composition);

        // Same setup order as the nhmmer CLI: profiles come from the model as
        // read, then the search copy gets its window length.
        let mut profile = Profile::new(hmm.m, &alphabet);
        profile::profile_config(hmm, &background, &mut profile, 400, P7_LOCAL);
        let optimized = OProfile::convert(&profile);

        let max_length = nhmmer_max_length(hmm, options.window_length, None);
        let mut search_hmm = hmm.clone();
        search_hmm.max_length = max_length;

        let mut pipeline = Pipeline::new();
        pipeline.new_model(&profile);
        // nhmmer defaults (FASTA targets), not hmmsearch's 1e-3 / 1e-5.
        pipeline.f1 = 0.02;
        pipeline.f2 = 3e-3;
        pipeline.f3 = 3e-5;
        if options.max_sensitivity {
            pipeline.f2 = 1.0;
            pipeline.f3 = 1.0;
        }
        pipeline.e_value_threshold = options.evalue;
        pipeline.inc_e = options.inclusion_evalue;
        pipeline.do_max = options.max_sensitivity;
        pipeline.do_biasfilter = options.bias_filter && !options.max_sensitivity;
        pipeline.do_null2 = options.null2;
        pipeline.seed = options.seed;
        pipeline.z_setby = if options.database_residues.is_some() {
            ZSetBy::Option
        } else {
            ZSetBy::Ntargets
        };
        let thresholds = NhmmerThresholdConfig::from_pipeline(&pipeline);

        let pool = if options.threads > 0 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(options.threads)
                    .start_handler(|_| crate::util::simd_env::init())
                    .build()
                    .map_err(|e| HmmerError::General(format!("thread pool: {e}")))?,
            )
        } else {
            None
        };

        Ok(Self {
            hmm: search_hmm,
            alphabet,
            background,
            profile,
            optimized,
            pipeline,
            thresholds,
            max_length,
            options,
            pool,
        })
    }

    /// Alphabet used to digitize every target for this query.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// Window length (residues) used for windowing and E-values.
    pub fn window_length(&self) -> i32 {
        self.max_length
    }

    /// Search a slice of targets and return final results.
    pub fn search<'t>(
        &self,
        targets: impl IntoIterator<Item = &'t Sequence>,
    ) -> HmmerResult<NucleotideSearchResults> {
        let mut session = self.begin_search();
        for target in targets {
            session.add(target)?;
        }
        session.finish()
    }

    /// Begin a streaming search. Add targets, then call
    /// [`NucleotideSearchSession::finish`].
    pub fn begin_search(&self) -> NucleotideSearchSession<'_> {
        NucleotideSearchSession {
            searcher: self,
            pending: Vec::new(),
            pending_residues: 0,
            hits: Vec::new(),
            stats: NucleotideSearchStats::default(),
        }
    }

    /// Search both requested strands of one target; thread safe.
    fn search_target(&self, seqidx: i64, sq: &Sequence) -> HmmerResult<TargetOutcome> {
        // FTZ/DAZ is per thread; this is a cheap register write.
        crate::util::simd_env::init();
        let mut out = TargetOutcome::default();
        if sq.n == 0 {
            return Ok(out);
        }
        let opts = &self.options;
        let msv = AtomicU64::new(0);
        let bias = AtomicU64::new(0);
        let vit = AtomicU64::new(0);
        let fwd = AtomicU64::new(0);
        let run = |strand_sq: &Sequence, is_complement: bool| {
            search_sequence(
                strand_sq,
                &self.hmm,
                &self.profile,
                &self.optimized,
                &self.background,
                self.max_length,
                self.pipeline.f1,
                self.pipeline.f2,
                self.pipeline.f3,
                opts.max_sensitivity,
                !self.pipeline.do_biasfilter,
                !opts.null2,
                opts.seed,
                NhmmerBiasWindowLengths::default(),
                self.thresholds,
                is_complement,
                &msv,
                &bias,
                &vit,
                &fwd,
                None,
                None,
            )
            .map_err(HmmerError::General)
        };

        if matches!(opts.strands, Strands::Both | Strands::Forward) {
            out.hits.extend(run(sq, false)?);
        }
        if matches!(opts.strands, Strands::Both | Strands::Reverse) {
            let mut rc = sq.clone();
            self.alphabet.revcomp(&mut rc.dsq, rc.n);
            let mut rc_hits = run(&rc, true)?;
            // Back to forward-strand coordinates; minus-strand hits keep
            // start > end, as in nhmmer output.
            let n = sq.n as i64;
            for hit in &mut rc_hits {
                for dom in &mut hit.dcl {
                    dom.iali = n - dom.iali + 1;
                    dom.jali = n - dom.jali + 1;
                    dom.ienv = n - dom.ienv + 1;
                    dom.jenv = n - dom.jenv + 1;
                    if let Some(ad) = dom.ad.as_mut() {
                        ad.sqfrom = sq.n.saturating_sub(ad.sqfrom) + 1;
                        ad.sqto = sq.n.saturating_sub(ad.sqto) + 1;
                    }
                }
            }
            out.hits.extend(rc_hits);
        }
        for hit in &mut out.hits {
            hit.seqidx = seqidx;
        }
        out.past_msv = msv.load(Ordering::Relaxed);
        out.past_bias = bias.load(Ordering::Relaxed);
        out.past_viterbi = vit.load(Ordering::Relaxed);
        out.past_forward = fwd.load(Ordering::Relaxed);
        Ok(out)
    }
}

#[derive(Default)]
struct TargetOutcome {
    hits: Vec<Hit>,
    past_msv: u64,
    past_bias: u64,
    past_viterbi: u64,
    past_forward: u64,
}

/// An unfinished streaming search; obtain results with [`Self::finish`].
///
/// [`Self::add`] copies the target, so the caller's buffer can be reused at
/// once. Targets are searched in parallel batches; `finish` searches the
/// last partial batch.
#[must_use = "add targets and call finish() to obtain search results"]
pub struct NucleotideSearchSession<'s> {
    searcher: &'s NucleotideSearcher,
    pending: Vec<(i64, Sequence)>,
    pending_residues: usize,
    hits: Vec<Hit>,
    stats: NucleotideSearchStats,
}

impl NucleotideSearchSession<'_> {
    /// Alphabet required by targets added to this session.
    pub fn alphabet(&self) -> &Alphabet {
        self.searcher.alphabet()
    }

    /// Validate one complete target and queue it for searching.
    ///
    /// Invalid targets are rejected immediately and leave the session
    /// unchanged. When the queue reaches the batch size, the whole batch is
    /// searched in parallel before this returns.
    pub fn add(&mut self, target: &Sequence) -> HmmerResult<()> {
        crate::search::validate_target(target, self.alphabet())?;
        self.stats.targets += 1;
        self.stats.residues += target.n as u64;
        self.pending.push((self.stats.targets as i64, target.clone()));
        self.pending_residues += target.n;
        if self.pending_residues >= self.searcher.options.batch_residues {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> HmmerResult<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let s = self.searcher;
        let batch = std::mem::take(&mut self.pending);
        self.pending_residues = 0;
        // `collect` keeps input order, so results match a serial search.
        let work = || -> Vec<HmmerResult<TargetOutcome>> {
            batch
                .par_iter()
                .map(|(idx, sq)| s.search_target(*idx, sq))
                .collect()
        };
        let outcomes = match &s.pool {
            Some(pool) => pool.install(work),
            None => work(),
        };
        for outcome in outcomes {
            let o = outcome?;
            self.hits.extend(o.hits);
            self.stats.past_msv += o.past_msv;
            self.stats.past_bias += o.past_bias;
            self.stats.past_viterbi += o.past_viterbi;
            self.stats.past_forward += o.past_forward;
        }
        Ok(())
    }

    /// Search any queued targets, compute E-values, remove duplicate hits
    /// from overlapping windows, apply thresholds, and sort.
    pub fn finish(mut self) -> HmmerResult<NucleotideSearchResults> {
        self.flush()?;
        let s = self.searcher;
        let strands = s.options.strands.count() as f64;
        let per_strand = s
            .options
            .database_residues
            .unwrap_or(self.stats.residues as f64);
        let searched = per_strand * strands;

        // nhmmer E-values: lnP += log(N / W), then E = exp(lnP).
        // Same f32 arithmetic as C p7_tophits_ComputeNhmmerEvalues.
        let ln_nw = c_log_f64(((searched as f32) / (s.max_length as f32)) as f64);
        let mut th = TopHits::new();
        th.hits = std::mem::take(&mut self.hits);
        for hit in &mut th.hits {
            hit.lnp += ln_nw;
            hit.sortkey = hit.lnp;
            if let Some(dom0) = hit.dcl.first_mut() {
                dom0.lnp = hit.lnp;
            }
        }
        th.sort_by_seqidx_and_alipos();
        th.remove_duplicates();
        th.sort_by_sortkey();
        th.threshold(&s.pipeline, 1.0, 1.0);

        Ok(NucleotideSearchResults {
            hits: th,
            residues_searched: searched,
            stats: self.stats,
        })
    }
}

/// Counts for one search. Filter counts are residues passing each stage,
/// summed over strands, as in nhmmer's statistics block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NucleotideSearchStats {
    /// Number of added targets, including empty ones.
    pub targets: u64,
    /// Residues added (one strand), excluding sentinels.
    pub residues: u64,
    pub past_msv: u64,
    pub past_bias: u64,
    pub past_viterbi: u64,
    pub past_forward: u64,
}

/// Final hits of a nucleotide search.
#[derive(Debug)]
pub struct NucleotideSearchResults {
    hits: TopHits,
    residues_searched: f64,
    stats: NucleotideSearchStats,
}

impl NucleotideSearchResults {
    /// Hits passing the reporting threshold, best first.
    pub fn reported_hits(&self) -> impl Iterator<Item = NucleotideHit<'_>> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_REPORTED != 0)
            .filter_map(NucleotideHit::new)
    }

    /// Hits passing the inclusion threshold, best first.
    pub fn included_hits(&self) -> impl Iterator<Item = NucleotideHit<'_>> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_INCLUDED != 0)
            .filter_map(NucleotideHit::new)
    }

    /// Residues the E-values were computed over (all searched strands).
    pub fn residues_searched(&self) -> f64 {
        self.residues_searched
    }

    pub fn stats(&self) -> NucleotideSearchStats {
        self.stats
    }

    /// The underlying hit list, for callers that need every field.
    pub fn top_hits(&self) -> &TopHits {
        &self.hits
    }
}

/// Strand of a nucleotide hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Plus,
    Minus,
}

/// One nucleotide hit (one aligned region; a target can have several).
///
/// Coordinates are 1-based, inclusive, on the forward strand of the target.
/// For minus-strand hits `from > to`, as in nhmmer's tabular output.
#[derive(Debug, Clone, Copy)]
pub struct NucleotideHit<'a> {
    hit: &'a Hit,
    domain: &'a Domain,
}

impl<'a> NucleotideHit<'a> {
    fn new(hit: &'a Hit) -> Option<Self> {
        hit.dcl.first().map(|domain| Self { hit, domain })
    }

    pub fn target_name(&self) -> &'a str {
        &self.hit.name
    }
    pub fn target_accession(&self) -> &'a str {
        &self.hit.acc
    }
    pub fn target_description(&self) -> &'a str {
        &self.hit.desc
    }
    pub fn target_length(&self) -> usize {
        self.hit.n
    }
    pub fn strand(&self) -> Strand {
        if self.domain.iali <= self.domain.jali {
            Strand::Plus
        } else {
            Strand::Minus
        }
    }
    /// Bit score.
    pub fn score(&self) -> f32 {
        self.hit.score
    }
    /// Composition bias correction, bits.
    pub fn bias(&self) -> f32 {
        self.domain.dombias
    }
    /// E-value over all residues searched.
    pub fn evalue(&self) -> f64 {
        c_exp_f64(self.hit.lnp)
    }
    pub fn ali_from(&self) -> i64 {
        self.domain.iali
    }
    pub fn ali_to(&self) -> i64 {
        self.domain.jali
    }
    pub fn env_from(&self) -> i64 {
        self.domain.ienv
    }
    pub fn env_to(&self) -> i64 {
        self.domain.jenv
    }
    /// Model coordinates of the alignment, if alignment data is present.
    pub fn hmm_from(&self) -> Option<usize> {
        self.domain.ad.as_ref().map(|ad| ad.hmmfrom)
    }
    pub fn hmm_to(&self) -> Option<usize> {
        self.domain.ad.as_ref().map(|ad| ad.hmmto)
    }
    /// The underlying hit record.
    pub fn raw(&self) -> &'a Hit {
        self.hit
    }
}
