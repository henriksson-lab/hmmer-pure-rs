//! Strand-aware DNA/RNA searches with nhmmer's windowed long-target
//! pipeline: the library form of `nhmmer`.
//!
//! [`NucleotideSearcher`] is the nucleotide counterpart of
//! [`crate::Searcher`]: it searches both strands of each target (unless told
//! otherwise), reports hits in forward-strand coordinates with a strand, and
//! computes E-values over the number of residues searched, as `nhmmer` does.
//! Defaults equal the `nhmmer` command's, and [`NucleotideSearchResults`]
//! writes every report it writes.
//!
//! Targets are either sequences, streamed through a
//! [`NucleotideSearchSession`] (which buffers them and searches each full
//! batch on a thread pool, so a plain read loop uses every core), or an
//! FM-index database built by `makehmmerdb` ([`FmDatabase`]). Results are
//! identical for any thread count.

use std::io::{self, Write};
use std::path::Path;

use rayon::prelude::*;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::alphabet::{Alphabet, AlphabetType, DSQ_SENTINEL};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use std::collections::HashMap;

use crate::fm_search::{
    FmTotals, NhmmerFmSeedConfig, NhmmerFmSequenceMeta, NhmmerSearchFmContext, NhmmerTargetDb,
    PreparedFmSearch,
};
use crate::hmm::{Hmm, COMPO_UNSET, EVPARAM_UNSET, P7_FLAMBDA, P7_MLAMBDA, P7_VLAMBDA};
use crate::longtarget::{
    complement_hits_to_forward, fm_block_window_runs, nhmmer_max_length, search_fm_window_run,
    search_sequence, FmWindowRun, LongTargetConfig, LongTargetCounters, LongTargetModel,
    LongTargetScoreData, NHMMER_DEFAULT_BLOCK_LENGTH,
};
use crate::msa::Msa;
use crate::pipeline::{Pipeline, PipelineOptions};
use crate::profile::{self, hmm_average_match_composition, Profile, P7_LOCAL};
use crate::report::{self, ReportOptions};
use crate::sequence::Sequence;
use crate::simd::oprofile::OProfile;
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
    fn forward(self) -> bool {
        matches!(self, Strands::Both | Strands::Forward)
    }
    fn reverse(self) -> bool {
        matches!(self, Strands::Both | Strands::Reverse)
    }
    fn count(self) -> u64 {
        u64::from(self.forward()) + u64::from(self.reverse())
    }
}

/// FM-index seed settings (nhmmer `--seed_*`); used only for
/// [`FmDatabase`] targets. `Default` equals the nhmmer defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct FmSeedOptions {
    /// Maximum seed length (`--seed_max_depth`, 15).
    pub max_depth: usize,
    /// Net score a seed must reach, in bits (`--seed_sc_thresh`, 15).
    pub score_threshold: f32,
    /// Required score density, bits per position (`--seed_sc_density`, 0.75).
    pub score_density: f32,
    /// Maximum run with score below max minus `drop_limit`
    /// (`--seed_drop_max_len`, 4).
    pub drop_max_len: usize,
    /// Maximum drop in a low-growth run, bits (`--seed_drop_lim`, 0.3).
    pub drop_limit: f32,
    /// Minimum run of positive scores (`--seed_req_pos`, 5).
    pub required_positive: usize,
    /// Consecutive consensus matches that bypass the score threshold
    /// (`--seed_consens_match`, 11).
    pub consensus_match: usize,
    /// Window around a seed scanned for the full SSV diagonal
    /// (`--seed_ssv_length`, 100).
    pub ssv_length: usize,
}

impl Default for FmSeedOptions {
    fn default() -> Self {
        let c = NhmmerFmSeedConfig::default();
        Self {
            max_depth: c.max_depth,
            score_threshold: c.score_threshold_bits as f32,
            score_density: c.score_density_bits as f32,
            drop_max_len: c.drop_max_len,
            drop_limit: c.drop_lim_bits as f32,
            required_positive: c.consec_pos_req,
            consensus_match: c.consensus_match_req,
            ssv_length: c.ssv_length as usize,
        }
    }
}

impl FmSeedOptions {
    fn config(&self) -> NhmmerFmSeedConfig {
        NhmmerFmSeedConfig {
            max_depth: self.max_depth,
            score_threshold_bits: self.score_threshold as f64,
            score_density_bits: self.score_density as f64,
            drop_max_len: self.drop_max_len,
            drop_lim_bits: self.drop_limit as f64,
            consec_pos_req: self.required_positive,
            consensus_match_req: self.consensus_match,
            ssv_length: i32::try_from(self.ssv_length).unwrap_or(i32::MAX),
        }
    }
}

/// Settings for [`NucleotideSearcher`]; `Default` equals the `nhmmer`
/// defaults.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NucleotideSearchOptions {
    /// Thresholds, filters, seed and bias windows (default
    /// [`PipelineOptions::nhmmer`]). The domain thresholds are not used.
    /// `database_size` is in residues per strand (nhmmer `-Z` is in
    /// megabases); `None` counts the residues searched. `f1` applies to
    /// sequence targets; FM-index targets use [`Self::fm_f1`].
    pub pipeline: PipelineOptions,
    /// MSV filter threshold for FM-index targets (default 0.03, as nhmmer;
    /// `--F1` sets both).
    pub fm_f1: f64,
    /// Strands to search (default both; `--watson`, `--crick`).
    pub strands: Strands,
    /// Maximum hit window length in residues (`--w_length`); `None` uses the
    /// model's `MAXL`, or derives it from the model.
    pub window_length: Option<i32>,
    /// Tail mass at which the window length is derived (`--w_beta`), used
    /// when `window_length` is `None`.
    pub window_beta: Option<f64>,
    /// Length of the blocks long targets are read in (`--block_length`;
    /// default 262144): each window holds this many new residues plus the
    /// model's maximum hit length of overlap with the previous one.
    pub block_length: Option<usize>,
    /// How targets are cut into windows (default [`WindowLayout::Blocked`],
    /// as nhmmer with worker threads).
    pub window_layout: WindowLayout,
    /// Background residue frequencies (`--bgfile`); `None` uses the default.
    pub background: Option<Bg>,
    /// FM-index seeding (`--seed_*`).
    pub fm_seeds: FmSeedOptions,
    /// Worker threads; 0 (default) uses rayon's global pool, which has one
    /// thread per core unless `RAYON_NUM_THREADS` says otherwise. Counts
    /// above four threads per available CPU are capped to that.
    pub threads: usize,
    /// Residue limit for a parallel batch (default 4,000,000).
    /// Batches of short targets are also bounded by record count.
    pub batch_residues: usize,
}

impl Default for NucleotideSearchOptions {
    fn default() -> Self {
        Self {
            pipeline: PipelineOptions::nhmmer(),
            fm_f1: PipelineOptions::nhmmer_fm().f1,
            strands: Strands::Both,
            window_length: None,
            window_beta: None,
            block_length: None,
            window_layout: WindowLayout::Blocked,
            background: None,
            fm_seeds: FmSeedOptions::default(),
            threads: 0,
            batch_residues: 4_000_000,
        }
    }
}

impl NucleotideSearchOptions {
    /// C: none (Rust-only)
    ///
    /// Check that every value is in its valid range.
    pub fn validate(&self) -> HmmerResult<()> {
        self.pipeline.validate()?;
        if !self.fm_f1.is_finite() || self.fm_f1 <= 0.0 {
            return Err(HmmerError::InvalidArg(
                "fm_f1 must be finite and positive".into(),
            ));
        }
        self.validate_windows()
    }

    fn validate_windows(&self) -> HmmerResult<()> {
        if self.window_length.is_some_and(|w| w <= 3) {
            return Err(HmmerError::InvalidArg(
                "window_length must be greater than 3".into(),
            ));
        }
        if self.window_beta.is_some_and(|b| !(0.0..=1.0).contains(&b)) {
            return Err(HmmerError::InvalidArg(
                "window_beta must be in [0, 1]".into(),
            ));
        }
        if self.block_length.is_some_and(|b| b < 50_000) {
            return Err(HmmerError::InvalidArg(
                "block_length must be at least 50000".into(),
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

/// How long targets are cut into overlapping windows, each searched on its
/// own. The windows only matter near their edges, so hits rarely differ;
/// the filter statistics do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum WindowLayout {
    /// As nhmmer with worker threads (`--cpu` above 0, its default):
    /// sequences are packed into blocks of `block_length` new residues, so
    /// where a sequence's windows fall depends on the sequences before it.
    #[default]
    Blocked,
    /// As nhmmer `--cpu 0`: each sequence is read on its own, in windows of
    /// `block_length` new residues.
    PerSequence,
}

/// An FM-index target database built by `makehmmerdb`.
pub struct FmDatabase {
    db: NhmmerTargetDb,
}

/// Whether a database read from makehmmerdb bytes lacks the complement-strand
/// indexes (`makehmmerdb --fwd_only`).
fn fm_forward_only(db: &NhmmerTargetDb) -> bool {
    db.fm_totals.is_some()
        && !db.fm_index_records.is_empty()
        && db.fm_index_records.iter().all(|record| record.kind == 0)
}

impl FmDatabase {
    /// C: none (Rust-only)
    ///
    /// Open a database file. Large files are memory-mapped.
    pub fn open(path: &Path) -> HmmerResult<Self> {
        crate::fm_search::read_makehmmerdb_target_database(path, &Alphabet::dna())
            .map(|db| Self { db })
            .map_err(HmmerError::Format)
    }

    /// C: none (Rust-only)
    ///
    /// Parse a database from memory (the bytes `makehmmerdb` writes).
    pub fn from_bytes(bytes: &[u8]) -> HmmerResult<Self> {
        crate::fm_search::parse_makehmmerdb_target_database(bytes, &Alphabet::dna(), None)
            .map(|db| Self { db })
            .map_err(HmmerError::Format)
    }

    /// C: none (Rust-only)
    ///
    /// Whether a file starting with `prefix` (its first 8 bytes or more)
    /// looks like a `makehmmerdb` database: the `HMMERDB` container or C's
    /// raw stream. nhmmer uses the same test to pick the target type.
    pub fn detect(prefix: &[u8]) -> bool {
        prefix.starts_with(b"HMMERDB\0")
            || crate::fm_search::is_likely_raw_makehmmerdb_c_stream(prefix)
    }

    /// C: none (Rust-only)
    ///
    /// Number of target sequences before splitting into index blocks.
    pub fn sequence_count(&self) -> usize {
        self.db.fm_totals.map_or(self.db.sequences.len(), |totals| {
            usize::try_from(totals.targets).unwrap_or(usize::MAX)
        })
    }

    /// C: none (Rust-only)
    ///
    /// Total residues of all targets (one strand), excluding block overlaps.
    pub fn residues(&self) -> u64 {
        self.db.fm_totals.map_or_else(
            || self.db.sequences.iter().map(|s| s.n as u64).sum(),
            |totals| totals.residues,
        )
    }

    pub(crate) fn inner(&self) -> &NhmmerTargetDb {
        &self.db
    }
}

/// Scoring state for one calibrated DNA or RNA query model.
///
/// Immutable once built, so one searcher serves all worker threads.
pub struct NucleotideSearcher {
    /// The query with nhmmer's window length (`max_length`) set.
    hmm: Arc<Hmm>,
    alphabet: Alphabet,
    background: Bg,
    profile: Arc<Profile>,
    optimized: OProfile,
    score_data: LongTargetScoreData,
    /// Thresholds (cutoffs loaded) for final thresholding.
    pipeline: Pipeline,
    options: NucleotideSearchOptions,
    pool: Option<Arc<rayon::ThreadPool>>,
    serial: bool,
}

impl NucleotideSearcher {
    /// C: none (Rust-only)
    ///
    /// Prepare a search with `nhmmer` defaults.
    ///
    /// The model must be a calibrated DNA or RNA HMM. Protein models are
    /// rejected; use [`crate::Searcher`] for those.
    pub fn new(hmm: &Hmm) -> HmmerResult<Self> {
        Self::with_options(hmm, NucleotideSearchOptions::default())
    }

    /// C: none (Rust-only)
    ///
    /// Prepare a search with explicit options.
    ///
    /// Errors: invalid options ([`HmmerError::InvalidArg`]), a protein model
    /// ([`HmmerError::Alphabet`]), an uncalibrated model
    /// ([`HmmerError::NotCalibrated`]), a requested model cutoff the model
    /// lacks ([`HmmerError::MissingCutoff`]), or a CPU without the SIMD
    /// support the long-target filters need ([`HmmerError::Unsupported`]).
    pub fn with_options(hmm: &Hmm, options: NucleotideSearchOptions) -> HmmerResult<Self> {
        options.validate()?;
        Self::from_validated_options(hmm, options, false)
    }

    fn from_validated_options(
        hmm: &Hmm,
        options: NucleotideSearchOptions,
        cli: bool,
    ) -> HmmerResult<Self> {
        if !matches!(hmm.abc_type, AlphabetType::Dna | AlphabetType::Rna) {
            return Err(HmmerError::Alphabet(
                "nucleotide search requires a DNA or RNA model; use Searcher for protein".into(),
            ));
        }
        let invalid_stats = hmm
            .evparam
            .iter()
            .any(|v| v.is_nan() || *v == f32::INFINITY || *v == EVPARAM_UNSET)
            || [P7_MLAMBDA, P7_VLAMBDA, P7_FLAMBDA]
                .iter()
                .any(|&i| !(hmm.evparam[i].is_finite() && hmm.evparam[i] > 0.0));
        // C's model reader leaves all six slots unset when STATS is absent.
        // The CLI runs those models with the original sentinel values.
        let absent_cli_stats = cli && hmm.evparam.iter().all(|&value| value == EVPARAM_UNSET);
        if invalid_stats && !absent_cli_stats {
            return Err(HmmerError::NotCalibrated(
                "search requires a calibrated HMM; calibrate the model before constructing a NucleotideSearcher".into(),
            ));
        }
        if !crate::simd::sse::available() {
            return Err(HmmerError::Unsupported(
                "nucleotide search requires x86_64 (SSE2) or aarch64 (NEON)".into(),
            ));
        }

        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();

        let alphabet = Alphabet::new(hmm.abc_type)?;
        let mut background = match &options.background {
            Some(bg) => {
                if bg.f.len() < alphabet.k {
                    return Err(HmmerError::Alphabet(
                        "background does not match the model alphabet".into(),
                    ));
                }
                if bg.f[..alphabet.k]
                    .iter()
                    .any(|f| !f.is_finite() || *f < 0.0)
                    || !bg.p1.is_finite()
                    || !bg.omega.is_finite()
                {
                    return Err(HmmerError::InvalidArg(
                        "background frequencies and parameters must be finite and non-negative"
                            .into(),
                    ));
                }
                bg.clone()
            }
            None => Bg::new(&alphabet),
        };
        let annotated = &hmm.compo[..alphabet.k];
        let average;
        let composition = if cli {
            crate::pressed::filter_composition(&hmm.compo, alphabet.k)
        } else if annotated.iter().all(|&value| value == COMPO_UNSET) {
            average = hmm_average_match_composition(hmm);
            &average
        } else {
            annotated
        };
        // C nhmmer.c: p7_bg_SetFilter(bg, om->M, om->compo).
        background.set_filter(hmm.m, composition);

        // Same setup order as nhmmer.c: profiles come from the model as read,
        // then the search copy gets its window length.
        let mut profile = Profile::new(hmm.m, &alphabet);
        profile::profile_config(hmm, &background, &mut profile, 400, P7_LOCAL)?;
        let optimized = OProfile::convert(&profile)?;

        let max_length = nhmmer_max_length(hmm, options.window_length, options.window_beta);
        let mut search_hmm = hmm.clone();
        search_hmm.max_length = max_length;

        // C nhmmer.c creates the pipeline in long-target mode; this one
        // carries thresholds (the per-window pipelines are long-target). It
        // must be long-target too: p7_tophits_Threshold copies each hit's
        // reported/included flags to its single domain for long targets
        // (p7_tophits.c:944-947, 973) instead of applying domE/incdomE.
        let mut pipeline = Pipeline::from_options(&options.pipeline, true);
        pipeline.new_model(&profile);
        pipeline.new_model_thresholds(&hmm.cutoff)?;
        // nhmmer.c:1020-1029: F1 is the method default even under --max.
        pipeline.f1 = options.pipeline.f1;

        let pool = if options.threads > 0 {
            Some(Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(crate::search::cap_pool_threads(options.threads))
                    .start_handler(|_| crate::util::simd_env::init())
                    .build()
                    .map_err(|e| HmmerError::Internal(format!("thread pool: {e}")))?,
            ))
        } else {
            None
        };

        Ok(Self {
            hmm: Arc::new(search_hmm),
            alphabet,
            background,
            profile: Arc::new(profile),
            optimized,
            score_data: LongTargetScoreData::default(),
            pipeline,
            options,
            pool,
            serial: false,
        })
    }

    /// C: none (Rust-only)
    ///
    /// Alphabet used to digitize every target for this query.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// C: none (Rust-only)
    ///
    /// Window length (residues) used for windowing and E-values.
    pub fn window_length(&self) -> i32 {
        self.hmm.max_length
    }

    /// C: none (Rust-only)
    ///
    /// The query model with its window length (`MAXL`) set, as
    /// `nhmmer --hmmout` saves it.
    pub fn hmm(&self) -> &Hmm {
        &self.hmm
    }

    /// Long-target settings with MSV threshold `f1`.
    fn long_target_config(&self, f1: f64) -> LongTargetConfig {
        let mut cfg = LongTargetConfig::from_pipeline(
            &self.pipeline,
            self.hmm.max_length,
            self.options.pipeline.bias_windows,
        );
        cfg.f1 = f1;
        cfg
    }

    fn model(&self) -> LongTargetModel<'_> {
        LongTargetModel {
            hmm: &self.hmm,
            gm: &self.profile,
            om: &self.optimized,
            bg: &self.background,
            score_data: Some(&self.score_data),
        }
    }

    #[cfg(feature = "cli")]
    pub(crate) fn with_cli_options(
        hmm: &Hmm,
        mut options: NucleotideSearchOptions,
        pool: Option<Arc<rayon::ThreadPool>>,
    ) -> HmmerResult<Self> {
        options.pipeline.validate_for_cli()?;
        options.validate_windows()?;
        if !options.fm_f1.is_finite() {
            return Err(HmmerError::InvalidArg("fm_f1 must be finite".into()));
        }
        // The CLI pipeline caps F1 at 1 before the method-specific
        // default is applied when no explicit option was given.
        options.pipeline.f1 = options.pipeline.f1.min(1.0);
        options.fm_f1 = options.fm_f1.min(1.0);
        options.threads = 0;
        let mut searcher = Self::from_validated_options(hmm, options, true)?;
        searcher.serial = pool.is_none();
        searcher.options.pipeline.database_size =
            searcher.options.pipeline.database_size.map(f64::trunc);
        searcher.pool = pool;
        Ok(searcher)
    }

    fn install<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        match &self.pool {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }

    fn map_ordered<T: Sync, R: Send>(
        &self,
        inputs: &[T],
        f: impl Fn(usize, &T) -> R + Sync + Send,
    ) -> Vec<R> {
        if self.serial {
            inputs
                .iter()
                .enumerate()
                .map(|(i, item)| f(i, item))
                .collect()
        } else {
            self.install(|| {
                inputs
                    .par_iter()
                    .enumerate()
                    .map(|(i, item)| f(i, item))
                    .collect()
            })
        }
    }

    /// C: none (Rust-only)
    ///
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

    /// C: none (Rust-only)
    ///
    /// Begin a streaming search. Add targets, then call
    /// [`NucleotideSearchSession::finish`].
    pub fn begin_search(&self) -> NucleotideSearchSession<'_> {
        // The global Rayon pool stays lazy until there is scoring work.
        let workers = self
            .pool
            .as_ref()
            .map_or(1, |pool| pool.current_num_threads());
        NucleotideSearchSession {
            searcher: self,
            long_target: self.long_target_config(self.options.pipeline.f1),
            pending: Vec::new(),
            batch_targets: LONG_TARGET_BLOCK_RECORDS.saturating_mul(workers),
            pending_residues: 0,
            windows: self.window_reader(),
            hits: Vec::new(),
            stats: NucleotideSearchStats::default(),
        }
    }

    fn window_reader(&self) -> WindowReader {
        WindowReader {
            layout: self.options.window_layout,
            block_length: self
                .options
                .block_length
                .unwrap_or(NHMMER_DEFAULT_BLOCK_LENGTH),
            context: self.hmm.max_length.max(0) as usize,
            block_used: 0,
            block_records: 0,
        }
    }

    /// Search every sequence of an FM-index database (`makehmmerdb`), as
    /// `nhmmer` does with such a target. Uses [`NucleotideSearchOptions::fm_f1`]
    /// as the MSV threshold. Maximum-sensitivity mode is not available for
    /// FM-index targets ([`HmmerError::Unsupported`]), as in nhmmer.
    ///
    /// C: the FM-index branch of `serial_master` (hmmer/src/nhmmer.c).
    pub fn search_fm(&self, db: &FmDatabase) -> HmmerResult<NucleotideSearchResults> {
        self.search_fm_with_seeds(db, self.options.fm_seeds.config())
    }

    pub(crate) fn search_fm_with_seeds(
        &self,
        db: &FmDatabase,
        seeds: NhmmerFmSeedConfig,
    ) -> HmmerResult<NucleotideSearchResults> {
        if self.options.pipeline.max_sensitivity {
            return Err(HmmerError::Unsupported(
                "maximum sensitivity is incompatible with FM-index targets".into(),
            ));
        }
        let db = db.inner();
        // C nhmmer needs both strands' indexes and crashes on a --fwd_only
        // database; refuse it instead of returning no hits.
        if fm_forward_only(db) {
            return Err(HmmerError::Unsupported(
                "FM-index database was built with makehmmerdb --fwd_only; nhmmer needs both strands indexed".into(),
            ));
        }
        let f1 = self.options.fm_f1;
        let cfg = self.long_target_config(f1);
        let max_length = self.hmm.max_length;
        let strands = self.options.strands;
        let wanted = [strands.forward(), strands.reverse()];
        let prepared = PreparedFmSearch::new(
            db,
            &self.hmm,
            &self.alphabet,
            &self.background,
            max_length,
            f1,
            seeds,
        );
        let target_lengths = fm_target_lengths(&db.fm_sequence_meta);
        let outcomes = match prepared.as_ref() {
            // C uses one RNG for FM seeds and domain tracing. Process the
            // ambiguous block stream in order so sampling in a block can
            // affect the following block, regardless of worker scheduling.
            Some(prepared) if prepared.samples_consensus() => {
                vec![self.search_sampled_fm(db, prepared, &cfg, wanted, &target_lengths)]
            }
            Some(prepared) => {
                let model = self.model();
                let blocks = self.install(|| prepared.precompute_windows(wanted, !self.serial));
                // Each block's windows are extended and merged as one list,
                // as C does, then searched run by run in C's order.
                let runs: Vec<FmWindowRun<'_>> = blocks
                    .iter()
                    .flat_map(|block| {
                        fm_block_window_runs(block, &model, &cfg, &db.fm_sequence_meta)
                    })
                    .collect();
                self.map_ordered(&runs, |_, run| {
                    let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
                    let counters = LongTargetCounters::default();
                    let mut out = TargetOutcome {
                        hits: self.search_fm_run(db, &model, &cfg, &counters, run, None)?,
                        ..TargetOutcome::default()
                    };
                    rebase_fm_segment_hits(&mut out.hits, run.seq_idx, db, &target_lengths);
                    out.take_counts(&counters);
                    Ok(out)
                })
            }
            // Every database read from makehmmerdb bytes carries the text
            // the C-faithful seeding needs; without records there is nothing
            // to search.
            None if db.fm_index_records.is_empty() => Vec::new(),
            None => {
                return Err(HmmerError::Format(
                    "FM-index database records lack the sequence text needed for seeding".into(),
                ))
            }
        };
        let mut hits = Vec::new();
        let totals = db.fm_totals.unwrap_or_else(|| FmTotals {
            targets: db.sequences.len() as u64,
            residues: db.sequences.iter().map(|s| s.n as u64).sum(),
        });
        // C reports the E-value database size as the residues searched:
        // with -Z, 1e6*Z per strand searched (doubled only for both
        // strands); otherwise both strands of the index, even for
        // --watson/--crick-only searches.
        let (residues, size_strands) = match self.options.pipeline.database_size {
            Some(z) => (z as u64, strands.count()),
            None => (totals.residues, 2),
        };
        let mut stats = NucleotideSearchStats {
            targets: totals.targets,
            residues,
            ..NucleotideSearchStats::default()
        };
        for outcome in outcomes {
            let o = outcome?;
            stats.add(&o);
            hits.extend(o.hits);
        }
        Ok(self.finish_results(hits, stats, size_strands, f1))
    }

    /// C: the per-window loop of p7_Pipeline_LongTarget for one run of an
    /// FM block's windows; hits come back in forward-strand coordinates of
    /// the run's segment.
    fn search_fm_run(
        &self,
        db: &NhmmerTargetDb,
        model: &LongTargetModel<'_>,
        cfg: &LongTargetConfig,
        counters: &LongTargetCounters,
        run: &FmWindowRun<'_>,
        rng: Option<&mut crate::util::random::MersenneTwister>,
    ) -> HmmerResult<Vec<Hit>> {
        let Some(sq) = db.sequences.get(run.seq_idx) else {
            return Ok(Vec::new());
        };
        let context = NhmmerSearchFmContext {
            record: run.record,
            seq_meta: &db.fm_sequence_meta,
            ambiguities: &db.fm_ambiguities,
            seq_idx: run.seq_idx,
        };
        let mut hits = search_fm_window_run(
            sq,
            model,
            cfg,
            run.is_complement,
            counters,
            &run.windows,
            context,
            rng,
        )
        .map_err(HmmerError::General)?;
        if run.is_complement {
            complement_hits_to_forward(&mut hits, sq.n, 0);
        }
        Ok(hits)
    }

    fn search_sampled_fm(
        &self,
        db: &NhmmerTargetDb,
        prepared: &PreparedFmSearch<'_>,
        cfg: &LongTargetConfig,
        wanted: [bool; 2],
        target_lengths: &HashMap<u32, usize>,
    ) -> HmmerResult<TargetOutcome> {
        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
        let model = self.model();
        let counters = LongTargetCounters::default();
        let mut outcome = TargetOutcome::default();
        let mut rng = crate::util::random::MersenneTwister::new(self.options.pipeline.seed);
        for block_idx in 0..prepared.block_count() {
            let block = prepared.sampled_block(block_idx, wanted, &mut rng);
            for run in fm_block_window_runs(&block, &model, cfg, &db.fm_sequence_meta) {
                let mut hits =
                    self.search_fm_run(db, &model, cfg, &counters, &run, Some(&mut rng))?;
                rebase_fm_segment_hits(&mut hits, run.seq_idx, db, target_lengths);
                outcome.hits.extend(hits);
            }
        }
        outcome.take_counts(&counters);
        Ok(outcome)
    }

    /// Search the requested strands of one sequence target; thread safe.
    fn search_target(
        &self,
        seqidx: i64,
        sq: &mut Sequence,
        windows: &[(usize, usize)],
        cfg: &LongTargetConfig,
    ) -> HmmerResult<TargetOutcome> {
        let (mut hits, counters) = if windows == [(1, sq.n)] {
            // The session owns this copy. Score the complete window in place.
            self.score_window(sq, 0, sq.n, cfg)?
        } else {
            // Independent windows of a split target stay in input order.
            let per_window = self.map_ordered(windows, |_, &(start, len)| {
                self.search_window(sq, start, len, cfg)
            });
            let counters = LongTargetCounters::default();
            let mut hits = Vec::new();
            for result in per_window {
                let (window_hits, window_counters) = result?;
                counters.merge(&window_counters);
                hits.extend(window_hits);
            }
            (hits, counters)
        };
        for hit in &mut hits {
            hit.seqidx = seqidx;
        }
        let mut out = TargetOutcome {
            hits,
            ..TargetOutcome::default()
        };
        out.take_counts(&counters);
        Ok(out)
    }

    /// C: one pass of serial_loop's window loop (hmmer/src/nhmmer.c):
    /// p7_Pipeline_LongTarget on the window, then on its reverse complement
    ///
    /// Search residues `start..start+len` of `sq` (1-based), returning hits
    /// in whole-sequence coordinates (bottom-strand hits with start > end).
    fn search_window(
        &self,
        sq: &Sequence,
        start: usize,
        len: usize,
        cfg: &LongTargetConfig,
    ) -> HmmerResult<(Vec<Hit>, LongTargetCounters)> {
        let mut dsq = Vec::with_capacity(len + 2);
        dsq.push(DSQ_SENTINEL);
        dsq.extend_from_slice(
            sq.dsq
                .get(start..start + len)
                .ok_or_else(|| HmmerError::General("window outside the target sequence".into()))?,
        );
        dsq.push(DSQ_SENTINEL);
        let mut window = Sequence {
            name: sq.name.clone(),
            acc: sq.acc.clone(),
            desc: sq.desc.clone(),
            dsq,
            n: len,
            l: len,
            taxid: sq.taxid,
        };
        self.score_window(&mut window, (start - 1) as i64, sq.n, cfg)
    }

    fn score_window(
        &self,
        window: &mut Sequence,
        offset: i64,
        target_len: usize,
        cfg: &LongTargetConfig,
    ) -> HmmerResult<(Vec<Hit>, LongTargetCounters)> {
        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
        let counters = LongTargetCounters::default();
        let model = self.model();
        let mut hits = Vec::new();
        if self.options.strands.forward() {
            let mut fwd = search_sequence(window, &model, cfg, false, &counters, None, None, None)
                .map_err(HmmerError::General)?;
            shift_hits(&mut fwd, offset, target_len);
            hits.extend(fwd);
        }
        if self.options.strands.reverse() {
            self.alphabet.revcomp(&mut window.dsq, window.n)?;
            let mut rev = search_sequence(window, &model, cfg, true, &counters, None, None, None)
                .map_err(HmmerError::General)?;
            // Back to the window's forward coordinates, then the sequence's;
            // bottom-strand hits keep start > end, as in nhmmer output.
            complement_hits_to_forward(&mut rev, window.n, 0);
            shift_hits(&mut rev, offset, target_len);
            hits.extend(rev);
        }
        Ok((hits, counters))
    }

    /// CLI unaligned sequence path. The parser advances by worker-sized
    /// windows, so buffering stays bounded even for a single large record.
    #[cfg(feature = "cli")]
    pub(crate) fn search_sequence_file(
        &self,
        file: &mut crate::sequence::SeqFile<impl std::io::Read>,
        limit: Option<usize>,
    ) -> HmmerResult<NucleotideSearchResults> {
        let cfg = self.long_target_config(self.options.pipeline.f1);
        let mut windows = self.window_reader();
        let workers = self
            .pool
            .as_ref()
            .map_or(1, |pool| pool.current_num_threads());
        let batch_limit = self
            .options
            .batch_residues
            .min(windows.block_length.saturating_mul(workers));
        let batch_windows = LONG_TARGET_BLOCK_RECORDS.saturating_mul(workers);
        let mut stats = NucleotideSearchStats::default();
        let mut lengths = Vec::new();
        let mut hits = Vec::new();
        let mut pending = Vec::new();
        let mut pending_count = 0;
        let mut pending_residues = 0;
        let mut window = Sequence::new();
        let mut sequence_residues = 0;
        let mut continuation = false;

        while limit.is_none_or(|limit| lengths.len() < limit) {
            let Some((new, complete)) = file.read_search_window(
                &mut window,
                continuation,
                windows.context,
                windows.request(continuation),
            )?
            else {
                break;
            };
            let carry = window.n - new;
            let start = sequence_residues - carry;
            sequence_residues += new;
            windows.accept(new);
            if window.n != 0 {
                if self.serial {
                    // Scoring reverses the buffer in place. Keep the
                    // original only when the parser still needs its tail.
                    let mut copy;
                    let scoring_window = if !complete && self.options.strands.reverse() {
                        copy = window.clone();
                        &mut copy
                    } else {
                        &mut window
                    };
                    let outcome =
                        self.score_file_window(lengths.len(), start, scoring_window, &cfg)?;
                    stats.add(&outcome);
                    hits.extend(outcome.hits);
                } else {
                    pending_residues += window.n;
                    if pending_count == pending.len() {
                        pending.push((0, 0, Sequence::new()));
                    }
                    let (target, offset, queued) = &mut pending[pending_count];
                    *target = lengths.len();
                    *offset = start;
                    if complete {
                        // Transfer the parsed record and reuse this worker
                        // slot's storage for a later record.
                        std::mem::swap(&mut window, queued);
                    } else {
                        *queued = window.clone();
                    }
                    pending_count += 1;
                    if pending_count >= batch_windows || pending_residues >= batch_limit {
                        self.flush_file_windows(
                            &mut pending[..pending_count],
                            &cfg,
                            &mut stats,
                            &mut hits,
                        )?;
                        pending_count = 0;
                        pending_residues = 0;
                    }
                }
            }
            if complete {
                lengths.push(sequence_residues);
                stats.targets += 1;
                stats.residues += sequence_residues as u64;
                sequence_residues = 0;
            }
            continuation = !complete;
        }
        self.flush_file_windows(&mut pending[..pending_count], &cfg, &mut stats, &mut hits)?;
        for hit in &mut hits {
            hit.n = lengths[hit.seqidx as usize - 1];
        }
        Ok(self.finish_results(hits, stats, self.options.strands.count(), cfg.f1))
    }

    #[cfg(feature = "cli")]
    fn score_file_window(
        &self,
        target: usize,
        offset: usize,
        window: &mut Sequence,
        cfg: &LongTargetConfig,
    ) -> HmmerResult<TargetOutcome> {
        let (mut hits, counters) = self.score_window(window, offset as i64, 0, cfg)?;
        for hit in &mut hits {
            hit.seqidx = target as i64 + 1;
        }
        let mut outcome = TargetOutcome {
            hits,
            ..TargetOutcome::default()
        };
        outcome.take_counts(&counters);
        Ok(outcome)
    }

    #[cfg(feature = "cli")]
    fn flush_file_windows(
        &self,
        pending: &mut [(usize, usize, Sequence)],
        cfg: &LongTargetConfig,
        stats: &mut NucleotideSearchStats,
        hits: &mut Vec<Hit>,
    ) -> HmmerResult<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let score = |(target, offset, window): &mut (usize, usize, Sequence)| {
            self.score_file_window(*target, *offset, window, cfg)
        };
        let outcomes: Vec<_> = self.install(|| pending.par_iter_mut().map(score).collect());
        for outcome in outcomes {
            let outcome = outcome?;
            stats.add(&outcome);
            hits.extend(outcome.hits);
        }
        Ok(())
    }

    /// E-values, duplicate removal, thresholds and sorting.
    ///
    /// C: p7_tophits_ComputeNhmmerEvalues, p7_tophits_SortBySeqidxAndAlipos,
    /// p7_tophits_RemoveDuplicates, p7_tophits_SortBySortkey and
    /// p7_tophits_Threshold, as nhmmer.c calls them.
    fn finish_results(
        &self,
        hits: Vec<Hit>,
        stats: NucleotideSearchStats,
        strands: u64,
        f1: f64,
    ) -> NucleotideSearchResults {
        // Convert before accounting for both strands so a large FM header
        // residue count cannot overflow the integer counter.
        let searched = stats.residues as f64 * strands.max(1) as f64;
        let evalue_residues = self
            .options
            .pipeline
            .database_size
            .map_or(searched, |z| z * strands.max(1) as f64);

        // nhmmer E-values: lnP += log(N / W), then E = exp(lnP). Same f32
        // arithmetic as C p7_tophits_ComputeNhmmerEvalues: dcl[0].lnP is set,
        // other domains and pre_lnP/sum_lnP are untouched.
        let ln_nw = c_log_f64(((evalue_residues as f32) / (self.hmm.max_length as f32)) as f64);
        let mut th = TopHits::new();
        th.hits = hits;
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
        th.threshold_ranked_by_evalue(&self.pipeline);

        NucleotideSearchResults {
            hits: th,
            residues_searched: searched,
            stats,
            filters: [f1, self.pipeline.f2, self.pipeline.f3],
            query: Arc::clone(&self.hmm),
            profile: Arc::clone(&self.profile),
        }
    }
}

/// Length of each original sequence of an FM-index database, by target id.
///
/// C: the `id_length_list` that nhmmer's serial_master fills from
/// `seq_data[i].target_start + seq_data[i].length - 1` (nhmmer.c).
fn rebase_fm_segment_hits(
    hits: &mut [Hit],
    seq_idx: usize,
    db: &NhmmerTargetDb,
    target_lengths: &HashMap<u32, usize>,
) {
    if let Some(segment) = db.fm_sequence_meta.get(seq_idx) {
        let target_length = target_lengths
            .get(&segment.target_id)
            .copied()
            .unwrap_or(segment.length);
        segment_hits_to_target(hits, segment, target_length);
    } else {
        for hit in hits {
            hit.seqidx = seq_idx as i64;
        }
    }
}

fn fm_target_lengths(segments: &[NhmmerFmSequenceMeta]) -> HashMap<u32, usize> {
    // Targets present once and starting at one already carry their full
    // lengths. Keep the table for split or otherwise reordered metadata.
    if segments.iter().all(|segment| segment.target_start == 1)
        && segments
            .windows(2)
            .all(|pair| pair[0].target_id < pair[1].target_id)
    {
        return HashMap::new();
    }
    let mut lengths = HashMap::new();
    for seg in segments {
        let end = (seg.target_start + seg.length).saturating_sub(1);
        let len = lengths.entry(seg.target_id).or_insert(0);
        *len = end.max(*len);
    }
    lengths
}

/// Put hits found in one block's segment of a sequence into the coordinates
/// of the whole sequence, with its id and length, as C reports them.
///
/// C: p7_Pipeline_LongTarget's FM branch passes `seq_data.target_start` and
/// `seq_data.target_id` to p7_pli_postSSV_LongTarget (p7_pipeline.c), and
/// assign_Lengths sets the full length (nhmmer.c).
fn segment_hits_to_target(hits: &mut [Hit], segment: &NhmmerFmSequenceMeta, target_len: usize) {
    let offset = segment.target_start.saturating_sub(1);
    let offset_i = offset as i64;
    for hit in hits {
        hit.seqidx = i64::from(segment.target_id);
        hit.n = target_len;
        for dom in &mut hit.dcl {
            dom.iali += offset_i;
            dom.jali += offset_i;
            dom.ienv += offset_i;
            dom.jenv += offset_i;
            if let Some(ad) = dom.ad.as_mut() {
                ad.sqfrom += offset;
                ad.sqto += offset;
            }
        }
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

impl TargetOutcome {
    fn take_counts(&mut self, counters: &LongTargetCounters) {
        self.past_msv = counters.msv.load(Ordering::Relaxed);
        self.past_bias = counters.bias.load(Ordering::Relaxed);
        self.past_viterbi = counters.vit.load(Ordering::Relaxed);
        self.past_forward = counters.fwd.load(Ordering::Relaxed);
    }
}

/// A queued target: its 1-based index, the sequence and its windows.
type PendingTarget = (i64, Sequence, Vec<(usize, usize)>);

/// An unfinished streaming search; obtain results with [`Self::finish`].
///
/// [`Self::add`] copies the target, so the caller's buffer can be reused at
/// once. Targets are searched in parallel batches; `finish` searches the
/// last partial batch.
#[must_use = "add targets and call finish() to obtain search results"]
pub struct NucleotideSearchSession<'s> {
    searcher: &'s NucleotideSearcher,
    long_target: LongTargetConfig,
    pending: Vec<PendingTarget>,
    batch_targets: usize,
    pending_residues: usize,
    windows: WindowReader,
    hits: Vec<Hit>,
    stats: NucleotideSearchStats,
}

impl NucleotideSearchSession<'_> {
    /// C: none (Rust-only)
    ///
    /// Alphabet required by targets added to this session.
    pub fn alphabet(&self) -> &Alphabet {
        self.searcher.alphabet()
    }

    /// C: none (Rust-only)
    ///
    /// Validate one complete target and queue it for searching.
    ///
    /// Invalid targets are rejected immediately and leave the session
    /// unchanged. When the queue reaches the batch size, the whole batch is
    /// searched in parallel before this returns.
    pub fn add(&mut self, target: &Sequence) -> HmmerResult<()> {
        crate::search::validate_target(target, self.alphabet())?;
        self.stats.targets += 1;
        self.stats.residues += target.n as u64;
        if target.n == 0 {
            // Empty records consume a position in the input block, but
            // have no scoring work to queue.
            self.windows.accept(0);
            return Ok(());
        }
        let windows = self.windows.next_sequence(target.n);
        self.pending
            .push((self.stats.targets as i64, target.clone(), windows));
        self.pending_residues += target.n;
        if self.pending.len() >= self.batch_targets
            || self.pending_residues >= self.searcher.options.batch_residues
        {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> HmmerResult<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let s = self.searcher;
        let cfg = &self.long_target;
        let pending = &mut self.pending;
        let score =
            |(idx, sq, windows): &mut PendingTarget| s.search_target(*idx, sq, windows, cfg);
        // Both iterator paths keep input order.
        let outcomes: Vec<_> = if s.serial {
            pending.iter_mut().map(score).collect()
        } else {
            s.install(|| pending.par_iter_mut().map(score).collect())
        };
        pending.clear();
        self.pending_residues = 0;
        for outcome in outcomes {
            let o = outcome?;
            self.stats.add(&o);
            self.hits.extend(o.hits);
        }
        Ok(())
    }

    /// C: none (Rust-only)
    ///
    /// Search any queued targets, compute E-values, remove duplicate hits
    /// from overlapping windows, apply thresholds, and sort.
    pub fn finish(mut self) -> HmmerResult<NucleotideSearchResults> {
        self.flush()?;
        let s = self.searcher;
        Ok(s.finish_results(
            std::mem::take(&mut self.hits),
            self.stats,
            s.options.strands.count(),
            self.long_target.f1,
        ))
    }
}

/// Counts for one search. Filter counts are residues passing each stage,
/// summed over strands, as in nhmmer's statistics block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct NucleotideSearchStats {
    /// Number of targets, including empty ones.
    pub targets: u64,
    /// Residues of all targets (one strand), excluding sentinels.
    pub residues: u64,
    pub past_msv: u64,
    pub past_bias: u64,
    pub past_viterbi: u64,
    pub past_forward: u64,
}

impl NucleotideSearchStats {
    fn add(&mut self, o: &TargetOutcome) {
        self.past_msv += o.past_msv;
        self.past_bias += o.past_bias;
        self.past_viterbi += o.past_viterbi;
        self.past_forward += o.past_forward;
    }
}

/// Final hits of a nucleotide search, and the writers for nhmmer's reports.
pub struct NucleotideSearchResults {
    hits: TopHits,
    residues_searched: f64,
    stats: NucleotideSearchStats,
    /// F1 (as used for this target type), F2, F3, for the statistics.
    filters: [f64; 3],
    /// The query, with its window length.
    query: Arc<Hmm>,
    /// The configured profile, for `--aliscoresout`.
    profile: Arc<Profile>,
}

impl std::fmt::Debug for NucleotideSearchResults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NucleotideSearchResults")
            .field("query", &self.query.name)
            .field("hits", &self.hits.hits.len())
            .field("residues_searched", &self.residues_searched)
            .field("stats", &self.stats)
            .finish()
    }
}

impl NucleotideSearchResults {
    /// C: none (Rust-only)
    ///
    /// Hits passing the reporting threshold, best first.
    pub fn reported_hits(&self) -> impl Iterator<Item = NucleotideHit<'_>> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_REPORTED != 0)
            .filter_map(NucleotideHit::new)
    }

    /// C: none (Rust-only)
    ///
    /// Hits passing the inclusion threshold, best first.
    pub fn included_hits(&self) -> impl Iterator<Item = NucleotideHit<'_>> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_INCLUDED != 0)
            .filter_map(NucleotideHit::new)
    }

    /// C: none (Rust-only)
    ///
    /// Residues searched, over all searched strands (the statistics'
    /// "residues searched"; E-values use this unless a database size is set).
    pub fn residues_searched(&self) -> f64 {
        self.residues_searched
    }

    /// C: none (Rust-only)
    pub fn stats(&self) -> NucleotideSearchStats {
        self.stats
    }

    /// C: none (Rust-only)
    ///
    /// The underlying hit list, for callers that need every field.
    pub fn top_hits(&self) -> &TopHits {
        &self.hits
    }

    /// C: p7_tophits_Targets and p7_tophits_Domains (hmmer/src/p7_tophits.c), between the query header and `//`
    ///
    /// Write this query's complete `nhmmer` text report: the `Query:` header,
    /// the hit list and annotation with alignments, the pipeline statistics,
    /// and the closing `//`. The banner `nhmmer` prints once is not included.
    pub fn write_report<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        report::write_model_query_header(
            out,
            &self.query.name,
            self.query.m,
            self.query.acc.as_deref(),
            self.query.desc.as_deref(),
        )?;
        self.write_report_body(out, options)?;
        writeln!(out, "//")
    }

    /// The hit list, annotation and statistics of [`Self::write_report`].
    pub(crate) fn write_report_body<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        // p7_alidisplay.c:1176: --acc shows the model accession when it has one.
        let model_name = match self.query.acc.as_deref() {
            Some(acc) if options.show_accessions && !acc.is_empty() => acc,
            _ => self.query.name.as_str(),
        };
        report::write_nhmmer_hits_report(
            out,
            &self.hits,
            model_name,
            self.query.m,
            self.query.cs.as_deref(),
            options.textw(),
            options.show_accessions,
            !options.alignments,
        )?;
        writeln!(out)?;
        writeln!(out)?;
        report::write_pipeline_statistics(
            out,
            &report::PipelineStatistics {
                mode: report::StatsMode::SearchSeqs,
                long_targets: true,
                nmodels: 1,
                nnodes: self.query.m as u64,
                nseqs: self.stats.targets,
                nres: self.residues_searched as u64,
                past_msv: self.stats.past_msv,
                past_bias: self.stats.past_bias,
                past_vit: self.stats.past_viterbi,
                past_fwd: self.stats.past_forward,
                n_output: self.hits.nreported as u64,
                pos_output: report::long_target_pos_output(&self.hits),
                f1: self.filters[0],
                f2: self.filters[1],
                f3: self.filters[2],
                z: 0.0,
                domz: 0.0,
                z_set_by_option: false,
                domz_set_by_option: false,
            },
        )
    }

    /// C: p7_tophits_TabularTargets (hmmer/src/p7_tophits.c)
    ///
    /// Write the hit table (`--tblout`) rows, with column headings when
    /// `header` is true (the CLI writes them before the first query only).
    /// End the file with [`report::write_table_footer`].
    pub fn write_tblout<W: Write>(&self, out: &mut W, header: bool) -> io::Result<()> {
        report::write_nhmmer_tblout(
            out,
            &self.query.name,
            self.query.acc.as_deref(),
            &self.hits,
            header,
            None,
            1.0,
            " sq len",
        )
    }

    /// C: p7_tophits_TabularXfam (hmmer/src/p7_tophits.c), nhmmer form
    ///
    /// Write the Dfam-format hit table (`--dfamtblout`).
    pub fn write_dfamtblout<W: Write>(&self, out: &mut W) -> io::Result<()> {
        let qacc = report::search_dfam_query_accession(self.query.acc.as_deref());
        report::write_nhmmer_dfamtblout(
            out,
            &self.query.name,
            Some(qacc),
            "sq-len",
            &self.hits,
            1.0,
        )
    }

    /// C: p7_tophits_AliScores (hmmer/src/p7_tophits.c)
    ///
    /// Write per-position alignment scores (`--aliscoresout`).
    pub fn write_aliscoresout<W: Write>(&self, out: &mut W) -> io::Result<()> {
        report::write_nhmmer_aliscoresout(
            out,
            &self.query.name,
            &self.hits,
            &self.profile,
            &Alphabet::new(self.query.abc_type).map_err(io::Error::other)?,
        )
    }

    /// C: p7_tophits_Alignment (hmmer/src/p7_tophits.c)
    ///
    /// The alignment of every included hit to the model, as `nhmmer -A`
    /// saves it (consensus columns no hit uses are dropped; author
    /// `nhmmer (HMMER 3.4)`), or `None` when no hit is included. Write it
    /// with [`crate::msa::write_msa`]. Returns an error if the query
    /// alphabet is unknown.
    pub fn included_alignment(&self) -> HmmerResult<Option<Msa>> {
        let abc = Alphabet::new(self.query.abc_type)?;
        // p7_DEFAULT (nhmmer.c): unused consensus columns are dropped.
        let Some(mut msa) = crate::tophits::included_alignment(
            &self.hits,
            &abc,
            self.query.m,
            None,
            false,
            &self.query.name,
        )?
        else {
            return Ok(None);
        };
        msa.acc = self.query.acc.clone();
        msa.desc = self.query.desc.clone();
        msa.author = Some("nhmmer (HMMER 3.4)".to_string());
        Ok(Some(msa))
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

    pub(crate) fn from_hit(hit: &'a Hit) -> Option<Self> {
        Self::new(hit)
    }

    /// C: none (Rust-only)
    pub fn target_name(&self) -> &'a str {
        &self.hit.name
    }
    /// C: none (Rust-only)
    pub fn target_accession(&self) -> &'a str {
        &self.hit.acc
    }
    /// C: none (Rust-only)
    pub fn target_description(&self) -> &'a str {
        &self.hit.desc
    }
    /// C: none (Rust-only)
    pub fn target_length(&self) -> usize {
        self.hit.n
    }
    /// C: none (Rust-only)
    pub fn strand(&self) -> Strand {
        if self.domain.iali <= self.domain.jali {
            Strand::Plus
        } else {
            Strand::Minus
        }
    }
    /// C: none (Rust-only)
    ///
    /// Bit score.
    pub fn score(&self) -> f32 {
        self.hit.score
    }
    /// C: none (Rust-only)
    ///
    /// Composition bias correction, bits.
    pub fn bias(&self) -> f32 {
        self.domain.dombias
    }
    /// C: none (Rust-only)
    ///
    /// E-value over all residues searched.
    pub fn evalue(&self) -> f64 {
        c_exp_f64(self.hit.lnp)
    }
    /// C: none (Rust-only)
    pub fn ali_from(&self) -> i64 {
        self.domain.iali
    }
    /// C: none (Rust-only)
    pub fn ali_to(&self) -> i64 {
        self.domain.jali
    }
    /// C: none (Rust-only)
    pub fn env_from(&self) -> i64 {
        self.domain.ienv
    }
    /// C: none (Rust-only)
    pub fn env_to(&self) -> i64 {
        self.domain.jenv
    }
    /// C: none (Rust-only)
    ///
    /// Model coordinates of the alignment, if alignment data is present.
    pub fn hmm_from(&self) -> Option<usize> {
        self.domain.ad.as_ref().map(|ad| ad.hmmfrom)
    }
    /// C: none (Rust-only)
    pub fn hmm_to(&self) -> Option<usize> {
        self.domain.ad.as_ref().map(|ad| ad.hmmto)
    }
    /// C: none (Rust-only)
    ///
    /// The underlying hit record.
    pub fn raw(&self) -> &'a Hit {
        self.hit
    }
}

const LONG_TARGET_BLOCK_RECORDS: usize = 1000;

/// The windows nhmmer reads long targets in, one sequence after another.
struct WindowReader {
    layout: WindowLayout,
    block_length: usize,
    /// Overlap with the previous window: the model's maximum hit length.
    context: usize,
    /// New residues already in the current block ([`WindowLayout::Blocked`]).
    block_used: usize,
    block_records: usize,
}

impl WindowReader {
    /// The windows of the next sequence, of `n` residues, as `(start, len)`
    /// pairs (1-based).
    fn next_sequence(&mut self, n: usize) -> Vec<(usize, usize)> {
        match self.layout {
            WindowLayout::PerSequence => read_windows(n, self.block_length, self.context),
            WindowLayout::Blocked => self.read_block_windows(n),
        }
    }

    /// C requests a full block for a continuation, or at least 5% of
    /// a block for the first window of a new sequence.
    fn request(&self, continuation: bool) -> usize {
        let block = self.block_length.max(1);
        if self.layout == WindowLayout::PerSequence || continuation {
            return block;
        }
        let min_request = ((block as f64 * 0.05) as usize).max(1);
        (block - self.block_used).max(min_request)
    }

    /// Each window, including a continuation or empty sequence, takes
    /// one of C's 1,000 sequence slots in a threaded input block.
    fn accept(&mut self, residues: usize) -> bool {
        if self.layout == WindowLayout::PerSequence {
            return false;
        }
        self.block_used += residues;
        self.block_records += 1;
        let block_full =
            self.block_used >= self.block_length || self.block_records == LONG_TARGET_BLOCK_RECORDS;
        if block_full {
            self.block_used = 0;
            self.block_records = 0;
        }
        block_full
    }

    /// Simulate Easel's threaded reader for a complete in-memory sequence.
    fn read_block_windows(&mut self, n: usize) -> Vec<(usize, usize)> {
        let mut windows = Vec::new();
        let mut consumed = 0usize;
        let mut carry = 0usize;
        loop {
            let new = self.request(consumed != 0).min(n - consumed);
            let start = consumed + 1 - carry;
            let len = carry + new;
            consumed += new;
            let block_full = self.accept(new);
            if consumed == n {
                if len > 0 {
                    windows.push((start, len));
                }
                break;
            }
            debug_assert!(block_full);
            // C scores the queued short window even when the continuation
            // retains all its residues as context.
            windows.push((start, len));
            carry = self.context.min(len);
        }
        windows
    }
}

/// C: the windows esl_sqio_ReadWindow returns for one sequence in nhmmer's
/// serial_loop (hmmer/easel/esl_sqio_ascii.c): `block_length` new residues
/// each, after the first preceded by up to `context` residues of the previous
/// window. Returns `(start, len)` pairs, 1-based.
fn read_windows(n: usize, block_length: usize, context: usize) -> Vec<(usize, usize)> {
    let mut windows = Vec::new();
    let mut next_new = 1usize;
    let mut prev_len = 0usize;
    while next_new <= n {
        let c = context.min(prev_len);
        let w = block_length.max(1).min(n + 1 - next_new);
        windows.push((next_new - c, c + w));
        prev_len = c + w;
        next_new += w;
    }
    windows
}

/// Move hits found in a window starting after `offset` residues into
/// whole-sequence coordinates, with the full target length `n`.
fn shift_hits(hits: &mut [Hit], offset: i64, n: usize) {
    for hit in hits {
        hit.n = n;
        for dom in &mut hit.dcl {
            dom.iali += offset;
            dom.jali += offset;
            dom.ienv += offset;
            dom.jenv += offset;
            if let Some(ad) = dom.ad.as_mut() {
                ad.sqfrom += offset as usize;
                ad.sqto += offset as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(layout: WindowLayout) -> WindowReader {
        WindowReader {
            layout,
            block_length: 100,
            context: 10,
            block_used: 0,
            block_records: 0,
        }
    }

    #[test]
    fn per_sequence_windows_overlap_by_the_context() {
        let mut r = reader(WindowLayout::PerSequence);
        assert_eq!(r.next_sequence(250), vec![(1, 100), (91, 110), (191, 60)]);
        assert_eq!(r.next_sequence(30), vec![(1, 30)]);
        assert!(r.next_sequence(0).is_empty());
    }

    #[test]
    fn blocked_windows_continue_the_block_across_sequences() {
        let mut r = reader(WindowLayout::Blocked);
        // 30 residues leave 70 in the block; the next sequence's first window
        // takes those 70, then continues in fresh blocks with 10 of overlap.
        assert_eq!(r.next_sequence(30), vec![(1, 30)]);
        assert_eq!(r.next_sequence(200), vec![(1, 70), (61, 110), (161, 40)]);
        // 30 used: a sequence of 70 fills the block and ends with it.
        assert_eq!(r.next_sequence(70), vec![(1, 70)]);
        // So the next one starts a new block.
        assert_eq!(r.next_sequence(100), vec![(1, 100)]);
        // The block is full again; a new sequence asks for a whole block.
        assert_eq!(r.next_sequence(150), vec![(1, 100), (91, 60)]);
    }

    #[test]
    fn continuation_and_empty_sequences_consume_threaded_record_slots() {
        let mut r = reader(WindowLayout::Blocked);
        assert_eq!(r.next_sequence(105), vec![(1, 100), (91, 15)]);
        // The continuation occupied the first slot of this block. Consume
        // another 998, even though these empty records add no residues.
        for _ in 0..998 {
            assert!(r.next_sequence(0).is_empty());
        }
        assert_eq!(r.next_sequence(20), vec![(1, 20)]);
        // The 1000th record closed the block, before it used 100 residues.
        assert_eq!(r.next_sequence(100), vec![(1, 100)]);
    }

    #[test]
    fn blocked_short_tail_window_becomes_overlap_of_the_next() {
        let mut r = reader(WindowLayout::Blocked);
        assert_eq!(r.next_sequence(97), vec![(1, 97)]);
        // 3 left in the block, but each request is at least 5 residues; the
        // 5-residue window is searched before it opens the next window.
        assert_eq!(r.next_sequence(50), vec![(1, 5), (1, 50)]);
    }
}
