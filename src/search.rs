//! Profile searches against a sequence database: the library form of
//! `hmmsearch`.
//!
//! [`Searcher`] prepares one calibrated query model; a [`SearchSession`]
//! streams targets through the acceleration pipeline (in parallel unless
//! `threads == 1`); [`SearchResults`] holds the final, thresholded hits and
//! can write every report `hmmsearch` writes (text report, `--tblout`,
//! `--domtblout`, `--pfamtblout`, `-A`). Defaults equal the `hmmsearch`
//! command's, so the same inputs give the same hits, scores and E-values.
//!
//! This API performs ordinary sequence searches. For strand-aware DNA
//! searches of long targets use [`crate::NucleotideSearcher`].

use std::io::{self, Write};

use rayon::prelude::*;

use crate::alphabet::{Alphabet, AlphabetType, DSQ_SENTINEL};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::{Hmm, COMPO_UNSET, EVPARAM_UNSET, P7_FLAMBDA, P7_MLAMBDA, P7_VLAMBDA};
use crate::msa::Msa;
use crate::pipeline::{Pipeline, PipelineOptions, ZSetBy};
use crate::profile::{hmm_average_match_composition, Profile, SearchMode};
use crate::report::{self, ReportOptions};
use crate::sequence::Sequence;
use crate::sequence_query::SequenceModelBuilder;
use crate::simd::oprofile::OProfile;
use crate::tophits::{Domain, Hit, TopHits, P7_IS_INCLUDED, P7_IS_REPORTED};
use crate::util::cmath::c_exp_f64;

/// Settings for [`Searcher`]; `Default` equals the `hmmsearch` command's
/// defaults.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SearchOptions {
    /// Thresholds, filters, search-space sizes and seed
    /// (default [`PipelineOptions::hmmsearch`]).
    pub pipeline: PipelineOptions,
    /// Worker threads. 0 (default) uses rayon's global pool, which has one
    /// thread per core unless `RAYON_NUM_THREADS` says otherwise; 1 scores
    /// each target on the calling thread as it is added, without buffering;
    /// more than 1 gives the searcher its own pool of that size. The thread
    /// count never changes results.
    pub threads: usize,
    /// Targets buffered before a batch is scored in parallel (default 4096,
    /// as in the CLI). Ignored when `threads == 1`.
    pub batch_size: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            pipeline: PipelineOptions::hmmsearch(),
            threads: 0,
            batch_size: 4096,
        }
    }
}

impl SearchOptions {
    /// C: none (Rust-only)
    ///
    /// `phmmer` defaults (the same pipeline defaults as `hmmsearch`).
    pub fn phmmer() -> Self {
        Self {
            pipeline: PipelineOptions::phmmer(),
            ..Self::default()
        }
    }

    /// C: none (Rust-only)
    ///
    /// Check that every value is in its valid range.
    pub fn validate(&self) -> HmmerResult<()> {
        self.pipeline.validate()?;
        if self.batch_size == 0 {
            return Err(HmmerError::InvalidArg("batch_size must be positive".into()));
        }
        Ok(())
    }
}

/// Identifies the query in reports.
#[derive(Debug, Clone)]
struct QueryInfo {
    /// Model name, accession, length and consensus structure, used in the
    /// hit tables.
    name: String,
    acc: Option<String>,
    desc: Option<String>,
    m: usize,
    cs: Option<Vec<u8>>,
    abc_type: AlphabetType,
    /// Set when the model was built from a query sequence (`phmmer`); the
    /// report header, tables and `-A` alignment then describe the sequence.
    sequence: Option<SequenceQueryInfo>,
}

#[derive(Debug, Clone)]
struct SequenceQueryInfo {
    name: String,
    acc: String,
    desc: String,
    len: usize,
}

impl QueryInfo {
    fn from_hmm(hmm: &Hmm) -> Self {
        Self {
            name: hmm.name.clone(),
            acc: hmm.acc.clone(),
            desc: hmm.desc.clone(),
            m: hmm.m,
            cs: hmm.cs.clone(),
            abc_type: hmm.abc_type,
            sequence: None,
        }
    }

    /// Name and accession for table rows (the query sequence's for phmmer).
    fn table_name_acc(&self) -> (&str, Option<&str>) {
        match &self.sequence {
            Some(sq) => (&sq.name, Some(&sq.acc)),
            None => (&self.name, self.acc.as_deref()),
        }
    }

    /// Query length for `--domtblout` (`qlen`): the model length, which
    /// for a phmmer query (one match state per residue) is the sequence
    /// length, and for later jackhmmer rounds the rebuilt model's length.
    fn table_len(&self) -> usize {
        self.m
    }
}

/// Prepared scoring state for one calibrated query model.
///
/// Construction converts the model into scoring profiles, which is the
/// expensive part of setup; reuse a searcher for several target sets. It
/// keeps its own copy of the model.
/// Construction and scoring set HMMER's floating-point mode (flush subnormal
/// numbers to zero) on the calling and worker threads, as the CLI does.
pub struct Searcher {
    hmm: Hmm,
    query: QueryInfo,
    alphabet: Alphabet,
    background: Bg,
    profile: Profile,
    optimized: OProfile,
    /// Configured for this model (thresholds and cutoffs loaded); counters
    /// are per session.
    pipeline: Pipeline,
    options: SearchOptions,
    pool: Option<rayon::ThreadPool>,
}

impl Searcher {
    /// C: none (Rust-only)
    ///
    /// Prepare a search with `hmmsearch` defaults.
    pub fn new(hmm: &Hmm) -> HmmerResult<Self> {
        Self::with_options(hmm, SearchOptions::default())
    }

    /// C: none (Rust-only)
    ///
    /// Prepare a search with explicit options.
    ///
    /// The model must be calibrated (it carries E-value parameters, as models
    /// from `hmmbuild` do); an uncalibrated model returns
    /// [`HmmerError::NotCalibrated`]. A missing composition annotation is
    /// derived from the match emissions. With
    /// [`PipelineOptions::model_cutoff`] set, a model without that cutoff
    /// returns [`HmmerError::MissingCutoff`]. Invalid options return
    /// [`HmmerError::InvalidArg`], and a model with an unknown alphabet
    /// [`HmmerError::Alphabet`].
    pub fn with_options(hmm: &Hmm, options: SearchOptions) -> HmmerResult<Self> {
        Self::prepare(hmm.clone(), QueryInfo::from_hmm(hmm), options, true)
    }

    /// C: none (Rust-only)
    ///
    /// Prepare a search with a protein sequence as the query, as `phmmer`
    /// does: `models` builds and calibrates a model from `query`, which is
    /// then searched like any other. Reports name the query sequence.
    /// Start from [`SearchOptions::phmmer`].
    ///
    /// As in `phmmer`, [`PipelineOptions::model_cutoff`] has nothing to load
    /// (a model built from a sequence has no cutoffs): it makes every
    /// threshold a bit score of 0.
    pub fn for_sequence(
        query: &Sequence,
        models: &SequenceModelBuilder,
        options: SearchOptions,
    ) -> HmmerResult<Self> {
        options.validate()?;
        let hmm = models.build(query)?;
        Self::for_sequence_model(hmm, query, options)
    }

    /// A search with `hmm` as the model of query sequence `query` (phmmer;
    /// jackhmmer rounds): reports describe the sequence; cutoffs are not
    /// loaded.
    pub(crate) fn for_sequence_model(
        hmm: Hmm,
        query: &Sequence,
        options: SearchOptions,
    ) -> HmmerResult<Self> {
        let mut info = QueryInfo::from_hmm(&hmm);
        info.sequence = Some(SequenceQueryInfo {
            name: query.name.clone(),
            acc: query.acc.clone(),
            desc: query.desc.clone(),
            len: query.n,
        });
        // C phmmer.c ignores p7_pli_NewModelThresholds' failure.
        Self::prepare(hmm, info, options, false)
    }

    fn prepare(
        hmm: Hmm,
        query: QueryInfo,
        options: SearchOptions,
        load_cutoffs: bool,
    ) -> HmmerResult<Self> {
        options.validate()?;
        if hmm
            .evparam
            .iter()
            .any(|v| v.is_nan() || *v == f32::INFINITY || *v == EVPARAM_UNSET)
            || [P7_MLAMBDA, P7_VLAMBDA, P7_FLAMBDA]
                .iter()
                .any(|&i| !(hmm.evparam[i].is_finite() && hmm.evparam[i] > 0.0))
        {
            return Err(HmmerError::NotCalibrated(
                "search requires a calibrated HMM; calibrate the model before constructing a Searcher".into(),
            ));
        }
        if hmm.abc_type == AlphabetType::Unknown {
            return Err(HmmerError::Alphabet("model alphabet is unknown".into()));
        }
        let alphabet = Alphabet::new(hmm.abc_type)?;
        let mut background = Bg::new(&alphabet);
        let profile = Profile::from_hmm(&hmm, &background, 0, SearchMode::LocalMultihit)?;
        let composition = if hmm.compo[..alphabet.k].iter().all(|v| *v == COMPO_UNSET) {
            hmm_average_match_composition(&hmm)
        } else {
            hmm.compo[..alphabet.k].to_vec()
        };
        let sum: f64 = composition.iter().map(|&p| p as f64).sum();
        if composition
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
            || (sum - 1.0).abs() > 0.001
        {
            return Err(HmmerError::InvalidArg(
                "model composition must be normalized probabilities".into(),
            ));
        }
        background.set_filter(hmm.m, &composition);
        crate::util::simd_env::init();
        let optimized = OProfile::convert(&profile)?;
        let mut pipeline = Pipeline::from_options(&options.pipeline, false);
        pipeline.new_model(&profile);
        if load_cutoffs {
            pipeline.new_model_thresholds(&hmm.cutoff)?;
        }
        let pool = if options.threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(options.threads)
                    .start_handler(|_| crate::util::simd_env::init())
                    .build()
                    .map_err(|e| HmmerError::Internal(format!("thread pool: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self {
            hmm,
            query,
            alphabet,
            background,
            profile,
            optimized,
            pipeline,
            options,
            pool,
        })
    }

    /// C: none (Rust-only)
    ///
    /// Alphabet used to digitize every target for this query.
    ///
    /// Digital [`Sequence`] values do not retain their source alphabet. Use
    /// this alphabet with [`Sequence::from_text`] or a sequence-file reader;
    /// numeric residue codes alone cannot reveal an alphabet mismatch.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// C: none (Rust-only)
    ///
    /// The query model (for a sequence query, the model built from it).
    pub fn hmm(&self) -> &Hmm {
        &self.hmm
    }

    /// C: none (Rust-only)
    ///
    /// Search borrowed targets, returning sorted hits with final thresholds.
    ///
    /// Each target is validated as in [`SearchSession::add`]. An error
    /// discards this search's partial results; the searcher stays usable.
    pub fn search<'t>(
        &mut self,
        targets: impl IntoIterator<Item = &'t Sequence>,
    ) -> HmmerResult<SearchResults> {
        let mut session = self.begin_search();
        for target in targets {
            session.add(target)?;
        }
        session.finish()
    }

    /// C: none (Rust-only)
    ///
    /// Begin an independent streaming search.
    ///
    /// Only one session can borrow a searcher at a time. Call
    /// [`SearchSession::finish`] after adding all targets to obtain results
    /// with final E-values. Dropping a session discards its partial results.
    pub fn begin_search(&mut self) -> SearchSession<'_> {
        let mut pipeline = self.pipeline.worker();
        pipeline.n_targets = 0;
        SearchSession {
            searcher: self,
            pipeline,
            hits: TopHits::new(),
            batch: Vec::new(),
            targets: 0,
            residues: 0,
        }
    }

    /// C: none (Rust-only); what each hmmpgmd worker computes for its share
    /// of a database (hmmer/src/hmmdaemon worker search)
    ///
    /// Score one shard of a database: `targets` pairs each sequence with its
    /// 1-based position in the whole database. Returns the scored hits
    /// without final E-values, thresholds or sorting, which depend on the
    /// whole database; merge the shards' hits, then apply them (as
    /// hmmpgmd's master does). Targets are validated as in
    /// [`SearchSession::add`] and are not copied.
    pub fn search_shard<'t>(
        &mut self,
        targets: impl IntoIterator<Item = (u64, &'t Sequence)>,
    ) -> HmmerResult<ShardHits<SearchStats>> {
        let mut batch: Vec<(u64, &Sequence)> = Vec::new();
        let mut residues = 0u64;
        for (index, target) in targets {
            validate_target(target, &self.alphabet)?;
            if index == 0 || index > i64::MAX as u64 {
                return Err(HmmerError::Range(
                    "target positions are 1-based and must fit i64".into(),
                ));
            }
            residues = residues.checked_add(target.n as u64).ok_or_else(|| {
                HmmerError::Range("total target residue count overflows u64".into())
            })?;
            batch.push((index, target));
        }
        let template = self.pipeline.worker();
        let scored = self.score_batch(&template, &batch)?;
        let mut hits = TopHits::new();
        let mut past = [0u64; 4];
        for (h, counts) in scored {
            for (total, n) in past.iter_mut().zip(counts) {
                *total += n;
            }
            hits.hits.extend(h);
        }
        Ok(ShardHits {
            hits,
            stats: SearchStats {
                targets: batch.len() as u64,
                residues,
                past_msv: past[0],
                past_bias: past[1],
                past_viterbi: past[2],
                past_forward: past[3],
            },
        })
    }

    /// Score `batch` (1-based database position, target) in parallel with
    /// copies of the profiles and of `template`; results in input order.
    ///
    /// C: part of the worker loop in hmmsearch.c (`pipeline_thread`); each
    /// worker owns copies of the profiles and a pipeline, as there.
    fn score_batch(
        &self,
        template: &Pipeline,
        batch: &[(u64, &Sequence)],
    ) -> HmmerResult<Vec<(Vec<Hit>, [u64; 4])>> {
        let init = || {
            crate::util::simd_env::init();
            (
                self.background.clone(),
                self.profile.clone(),
                self.optimized.clone(),
                template.worker(),
            )
        };
        let run = |(bg, gm, om, pli): &mut (Bg, Profile, OProfile, Pipeline),
                   &(index, sq): &(u64, &Sequence)| {
            pli.n_targets = index - 1;
            pli.reset_counts();
            bg.set_length(sq.n);
            let mut th = TopHits::new();
            pli.run_prechecked(gm, om, bg, &self.hmm, sq, &mut th)?;
            for hit in &mut th.hits {
                hit.seqidx = index as i64;
            }
            Ok((
                th.hits,
                [
                    pli.n_past_msv,
                    pli.n_past_bias,
                    pli.n_past_vit,
                    pli.n_past_fwd,
                ],
            ))
        };
        if self.options.threads == 1 {
            let mut state = init();
            return batch.iter().map(|item| run(&mut state, item)).collect();
        }
        let score = || -> HmmerResult<Vec<(Vec<Hit>, [u64; 4])>> {
            batch.par_iter().map_init(init, run).collect()
        };
        match &self.pool {
            Some(pool) => pool.install(score),
            None => score(),
        }
    }
}

/// Scored hits of one shard of a database, before the E-values and
/// thresholds that depend on the whole database; see
/// [`Searcher::search_shard`] and [`crate::Scanner::scan_shard`].
#[derive(Debug)]
pub struct ShardHits<S> {
    hits: TopHits,
    stats: S,
}

impl<S> ShardHits<S> {
    /// C: none (Rust-only)
    ///
    /// The hits, in database order; `seqidx` is the target's (search) or
    /// model's (scan) position.
    pub fn hits(&self) -> &TopHits {
        &self.hits
    }

    /// C: none (Rust-only)
    ///
    /// Take the hits.
    pub fn into_hits(self) -> TopHits {
        self.hits
    }

    /// C: none (Rust-only)
    ///
    /// The shard's counts.
    pub fn stats(&self) -> &S {
        &self.stats
    }

    pub(crate) fn new(hits: TopHits, stats: S) -> Self {
        Self { hits, stats }
    }
}

/// An unfinished streaming search; obtain final results with [`Self::finish`].
///
/// Targets need not stay in memory after `add`: with `threads == 1` each is
/// scored immediately; otherwise it is copied into the current batch, and a
/// full batch is scored in parallel. An invalid target leaves the session
/// unchanged.
#[must_use = "add targets and call finish() to obtain final search results"]
pub struct SearchSession<'s> {
    searcher: &'s mut Searcher,
    /// Session counters (targets, filter passes) and the serial worker.
    pipeline: Pipeline,
    hits: TopHits,
    /// Buffered `(1-based target index, target)` pairs awaiting a parallel batch.
    batch: Vec<(u64, Sequence)>,
    targets: u64,
    residues: u64,
}

impl SearchSession<'_> {
    /// C: none (Rust-only)
    ///
    /// Alphabet required by targets added to this session.
    pub fn alphabet(&self) -> &Alphabet {
        self.searcher.alphabet()
    }

    /// C: none (Rust-only)
    ///
    /// Validate and score (or buffer) one complete target.
    ///
    /// Requires `n` residues at `dsq[1..=n]` and boundary sentinels, with no
    /// extra bytes, in [`Self::alphabet`]; gaps, missing data and invalid
    /// codes are rejected. The nonresidue marker `*` is accepted, as by
    /// [`Sequence::from_text`]. `l` must equal `n`. Lengths must fit `i32`.
    /// Empty targets count toward the database size but produce no hits.
    pub fn add(&mut self, target: &Sequence) -> HmmerResult<()> {
        validate_target(target, self.alphabet())?;
        let residues = self
            .residues
            .checked_add(target.n as u64)
            .ok_or_else(|| HmmerError::Range("total target residue count overflows u64".into()))?;
        let index = self
            .targets
            .checked_add(1)
            .filter(|&n| n <= i64::MAX as u64)
            .ok_or_else(|| HmmerError::Range("target count exceeds i64::MAX".into()))?;
        self.targets = index;
        self.residues = residues;
        if self.searcher.options.threads == 1 {
            let s = &mut *self.searcher;
            crate::util::simd_env::init();
            // Pipeline::run increments n_targets for nonempty targets; as in
            // the CLI, the running count (used for E-values during domain
            // definition) includes empty targets.
            self.pipeline.n_targets = index - 1;
            s.background.set_length(target.n);
            let before = self.hits.hits.len();
            self.pipeline.run_prechecked(
                &mut s.profile,
                &mut s.optimized,
                &s.background,
                &s.hmm,
                target,
                &mut self.hits,
            )?;
            for hit in &mut self.hits.hits[before..] {
                hit.seqidx = index as i64;
            }
        } else {
            self.batch.push((index, target.clone()));
            if self.batch.len() >= self.searcher.options.batch_size {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Score the buffered batch in parallel, appending hits in target order.
    fn flush(&mut self) -> HmmerResult<()> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let batch: Vec<(u64, &Sequence)> = self.batch.iter().map(|(i, sq)| (*i, sq)).collect();
        let results = self.searcher.score_batch(&self.pipeline, &batch)?;
        for (hits, [msv, bias, vit, fwd]) in results {
            self.pipeline.n_past_msv += msv;
            self.pipeline.n_past_bias += bias;
            self.pipeline.n_past_vit += vit;
            self.pipeline.n_past_fwd += fwd;
            self.hits.hits.extend(hits);
        }
        self.batch.clear();
        Ok(())
    }

    /// Score any buffered targets, finalize database sizes, apply the
    /// sequence and domain thresholds, and sort the hits.
    ///
    /// C: the per-query tail of `serial_master` (hmmer/src/hmmsearch.c):
    /// `p7_tophits_SortBySortkey`, then `p7_tophits_Threshold`. The automatic
    /// sequence search space counts every added target; the automatic domain
    /// search space counts the reported sequences, so thresholding runs twice
    /// when that differs. Explicit sizes in [`PipelineOptions`] override
    /// both counts.
    pub fn finish(mut self) -> HmmerResult<SearchResults> {
        self.flush()?;
        let mut pipeline = self.pipeline;
        pipeline.n_targets = self.targets;
        let z = match pipeline.z_setby {
            ZSetBy::Option => pipeline.z,
            ZSetBy::Ntargets => pipeline.n_targets as f64,
        };
        self.hits.sort_by_sortkey();
        self.hits.threshold(&pipeline, z, z);
        let domz = match pipeline.domz_setby {
            ZSetBy::Option => pipeline.domz,
            ZSetBy::Ntargets => self.hits.nreported as f64,
        };
        if domz != z {
            self.hits.threshold(&pipeline, z, domz);
        }
        Ok(SearchResults {
            hits: self.hits,
            database_size: z,
            domain_database_size: domz,
            stats: SearchStats {
                targets: pipeline.n_targets,
                residues: self.residues,
                past_msv: pipeline.n_past_msv,
                past_bias: pipeline.n_past_bias,
                past_viterbi: pipeline.n_past_vit,
                past_forward: pipeline.n_past_fwd,
            },
            query: self.searcher.query.clone(),
            pipeline,
            hit_status: false,
        })
    }
}

/// C: none (Rust-only). Reject targets the pipeline cannot score.
pub(crate) fn validate_target(target: &Sequence, alphabet: &Alphabet) -> HmmerResult<()> {
    if target.n > i32::MAX as usize {
        return Err(HmmerError::Range(
            "target length exceeds i32::MAX residues".into(),
        ));
    }
    if target.l != target.n
        || target.dsq.len() != target.n + 2
        || target.dsq.first() != Some(&DSQ_SENTINEL)
        || target.dsq.last() != Some(&DSQ_SENTINEL)
    {
        return Err(HmmerError::InvalidArg(
            "target must be a complete sequence with matching lengths and boundary sentinels"
                .into(),
        ));
    }
    // Any code of the alphabet is valid, gap (K) and missing data (Kp-1)
    // included: C's readers keep `-`/`.`/`_`/`~` in a target and search it,
    // the profile scoring them -inf (p7_ProfileConfig). Codes >= Kp would
    // index past the score tables. A branch-free fold so it vectorizes.
    let kp = alphabet.kp;
    if target.dsq[1..=target.n]
        .iter()
        .fold(false, |bad, &code| bad | (code as usize >= kp))
    {
        return Err(HmmerError::Alphabet(
            "target contains an invalid digital residue code".into(),
        ));
    }
    Ok(())
}

/// Counts for one completed search; filter counts exclude empty targets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SearchStats {
    /// Number of added targets, including empty sequences.
    pub targets: u64,
    /// Total number of target residues, excluding sentinels.
    pub residues: u64,
    /// Targets passing the MSV filter stage.
    pub past_msv: u64,
    /// Targets passing the bias filter stage.
    pub past_bias: u64,
    /// Targets passing the Viterbi filter stage.
    pub past_viterbi: u64,
    /// Targets passing the Forward filter stage.
    pub past_forward: u64,
}

/// Final ranked hits and the search-space sizes needed to interpret E-values.
///
/// Returned hits use bit scores, natural-log P-values, and one-based inclusive
/// domain coordinates. Stored candidates may include hits rejected by final
/// thresholds; use [`Self::reported_hits`] or [`Self::included_hits`] to filter.
pub struct SearchResults {
    hits: TopHits,
    database_size: f64,
    domain_database_size: f64,
    stats: SearchStats,
    query: QueryInfo,
    /// The session's pipeline: thresholds (some writers apply them again)
    /// and final counters.
    pipeline: Pipeline,
    /// Mark new and dropped hits in the hit list (jackhmmer rounds).
    hit_status: bool,
}

impl std::fmt::Debug for SearchResults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchResults")
            .field("query", &self.query.name)
            .field("hits", &self.hits.hits.len())
            .field("database_size", &self.database_size)
            .field("domain_database_size", &self.domain_database_size)
            .field("stats", &self.stats)
            .finish()
    }
}

impl SearchResults {
    /// C: none (Rust-only)
    ///
    /// Ranked sequences passing the final reporting thresholds.
    pub fn reported_hits(&self) -> impl Iterator<Item = &Hit> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_REPORTED != 0)
    }

    /// C: none (Rust-only)
    ///
    /// Ranked sequences passing the final inclusion and reporting thresholds.
    pub fn included_hits(&self) -> impl Iterator<Item = &Hit> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_INCLUDED != 0)
    }

    /// C: none (Rust-only)
    ///
    /// Borrow the complete candidate collection, including unreported hits.
    pub fn top_hits(&self) -> &TopHits {
        &self.hits
    }

    /// Hits, for an iterative search to flag new ones.
    pub(crate) fn hits_mut(&mut self) -> &mut TopHits {
        &mut self.hits
    }

    pub(crate) fn set_hit_status(&mut self, on: bool) {
        self.hit_status = on;
    }

    /// C: none (Rust-only)
    ///
    /// Consume the results to recover the underlying hit collection.
    /// Retain the search-space sizes separately if computing E-values later.
    pub fn into_top_hits(self) -> TopHits {
        self.hits
    }

    /// C: none (Rust-only)
    ///
    /// Final sequence E-value for a hit from these results (`Z * P`).
    pub fn sequence_evalue(&self, hit: &Hit) -> f64 {
        self.database_size * c_exp_f64(hit.lnp)
    }

    /// C: none (Rust-only)
    ///
    /// Conditional domain E-value (`domZ * P`) for a domain from these results.
    pub fn conditional_domain_evalue(&self, domain: &Domain) -> f64 {
        self.domain_database_size * c_exp_f64(domain.lnp)
    }

    /// C: none (Rust-only)
    ///
    /// Independent domain E-value (`Z * P`) for a domain from these results.
    pub fn independent_domain_evalue(&self, domain: &Domain) -> f64 {
        self.database_size * c_exp_f64(domain.lnp)
    }

    /// C: none (Rust-only)
    ///
    /// Effective sequence count used for final E-values.
    pub fn database_size(&self) -> f64 {
        self.database_size
    }

    /// C: none (Rust-only)
    ///
    /// Effective conditional-domain search space used for final E-values.
    pub fn domain_database_size(&self) -> f64 {
        self.domain_database_size
    }

    /// C: none (Rust-only)
    ///
    /// Target, residue, and filter counts for this search only.
    pub fn stats(&self) -> &SearchStats {
        &self.stats
    }

    /// C: p7_tophits_Targets and p7_tophits_Domains (hmmer/src/p7_tophits.c), between the query header and `//`
    ///
    /// Write this query's complete `hmmsearch` text report: the `Query:`
    /// header, the hit and domain tables with alignments, the pipeline
    /// statistics, and the closing `//`. The program banner and option
    /// header that `hmmsearch` prints once at the top are not included.
    pub fn write_report<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        self.write_query_header(out)?;
        self.write_report_body(out, options)?;
        writeln!(out, "//")
    }

    /// The `Query:` lines of [`Self::write_report`].
    pub(crate) fn write_query_header<W: Write + ?Sized>(&self, out: &mut W) -> io::Result<()> {
        match &self.query.sequence {
            Some(sq) => report::write_sequence_query_header(
                out,
                &sq.name,
                sq.len,
                Some(&sq.acc),
                Some(&sq.desc),
            ),
            None => report::write_model_query_header(
                out,
                &self.query.name,
                self.query.m,
                self.query.acc.as_deref(),
                self.query.desc.as_deref(),
            ),
        }
    }

    /// The hit tables and statistics of [`Self::write_report`], without the
    /// query header and `//`. The CLI prints the header before searching.
    pub(crate) fn write_report_body<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        // C: p7_tophits_Targets + p7_tophits_Domains + p7_pli_Statistics
        // (hmmsearch.c serial_master).
        report::write_standard_stdout_tables(
            &mut &mut *out,
            &self.hits,
            &self.query.name,
            self.query.acc.as_deref().unwrap_or(""),
            self.query.m,
            self.query.cs.as_deref(),
            self.database_size,
            self.domain_database_size,
            options.textw(),
            options.show_accessions,
            !options.alignments,
            self.hit_status,
        )?;
        report::write_pipeline_statistics(out, &self.pipeline_statistics())
    }

    fn pipeline_statistics(&self) -> report::PipelineStatistics {
        let p = &self.pipeline;
        report::PipelineStatistics {
            mode: report::StatsMode::SearchSeqs,
            long_targets: false,
            nmodels: 1,
            nnodes: self.query.m as u64,
            nseqs: self.stats.targets,
            nres: self.stats.residues,
            past_msv: p.n_past_msv,
            past_bias: p.n_past_bias,
            past_vit: p.n_past_vit,
            past_fwd: p.n_past_fwd,
            n_output: 0,
            pos_output: 0,
            f1: p.f1,
            f2: p.f2,
            f3: p.f3,
            z: self.database_size,
            domz: self.domain_database_size,
            z_set_by_option: p.z_setby == ZSetBy::Option,
            domz_set_by_option: p.domz_setby == ZSetBy::Option,
        }
    }

    /// C: p7_tophits_TabularTargets (hmmer/src/p7_tophits.c)
    ///
    /// Write the per-sequence table (`--tblout`) rows for this query, with
    /// the column headings when `header` is true (the CLI writes them before
    /// the first query only). End the file with [`report::write_table_footer`].
    pub fn write_tblout<W: Write>(&self, out: &mut W, header: bool) -> io::Result<()> {
        let (name, acc) = self.query.table_name_acc();
        report::write_tblout(out, name, acc, &self.hits, self.database_size, header)
    }

    /// C: p7_tophits_TabularDomains (hmmer/src/p7_tophits.c)
    ///
    /// Write the per-domain table (`--domtblout`) rows for this query; see
    /// [`Self::write_tblout`] for `header`.
    pub fn write_domtblout<W: Write>(&self, out: &mut W, header: bool) -> io::Result<()> {
        let (name, acc) = self.query.table_name_acc();
        report::write_domtblout(
            out,
            name,
            acc,
            self.query.table_len(),
            &self.hits,
            self.database_size,
            self.domain_database_size,
            header,
        )
    }

    /// C: p7_tophits_TabularXfam (hmmer/src/p7_tophits.c)
    ///
    /// Write the Pfam-style table (`--pfamtblout`) for this query.
    pub fn write_pfamtblout<W: Write>(&self, out: &mut W) -> io::Result<()> {
        let (name, acc) = self.query.table_name_acc();
        report::write_pfamtblout_with_pipeline(
            out,
            name,
            acc,
            self.query.table_len(),
            &self.hits,
            &self.pipeline,
            self.database_size,
            self.domain_database_size,
        )
    }

    /// The alignment of every included domain to the query model, as
    /// `hmmsearch -A` saves it (all consensus columns, `#=GF` ID/AC/DE from
    /// the model, author `hmmsearch (HMMER 3.4)`; for a sequence query the
    /// accession and description of the sequence and author
    /// `phmmer (HMMER 3.4)`), or `None` when no domain satisfies the
    /// inclusion thresholds. Write it with [`crate::msa::write_msa`].
    /// Returns an error if the query alphabet is unknown.
    ///
    /// C: the `-A` block of `serial_master` (hmmer/src/hmmsearch.c and
    /// phmmer.c), which calls `p7_tophits_Alignment`.
    pub fn included_alignment(&self) -> HmmerResult<Option<Msa>> {
        let abc = Alphabet::new(self.query.abc_type)?;
        let Some(mut msa) = crate::tophits::included_alignment(
            &self.hits,
            &abc,
            self.query.m,
            None,
            true,
            &self.query.name,
        )?
        else {
            return Ok(None);
        };
        let (acc, desc, author) = match &self.query.sequence {
            Some(sq) => (Some(sq.acc.clone()), Some(sq.desc.clone()), "phmmer"),
            None => (self.query.acc.clone(), self.query.desc.clone(), "hmmsearch"),
        };
        msa.acc = acc.filter(|s| !s.is_empty());
        msa.desc = desc.filter(|s| !s.is_empty());
        msa.author = Some(format!("{author} (HMMER 3.4)"));
        Ok(Some(msa))
    }
}
