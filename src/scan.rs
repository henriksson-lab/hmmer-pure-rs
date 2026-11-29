//! Sequence searches against a profile database: the library form of
//! `hmmscan`.
//!
//! A [`Scanner`] holds a pressed [`HmmDatabase`]; [`Scanner::scan`] compares
//! one query sequence with every model and returns [`ScanResults`], which
//! write every report `hmmscan` writes. Defaults equal the `hmmscan`
//! command's.

use std::io::{self, Write};

use rayon::prelude::*;

use crate::alphabet::Alphabet;
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::Hmm;
use crate::hmmdb::HmmDatabase;
use crate::pipeline::{BitCutoff, Pipeline, PipelineOptions, ZSetBy};
use crate::profile::{self, Profile, P7_LOCAL};
use crate::report::{self, ReportOptions};
use crate::sequence::Sequence;
use crate::simd::oprofile::OProfile;
use crate::tophits::{Domain, Hit, TopHits, P7_IS_INCLUDED, P7_IS_REPORTED};
use crate::util::cmath::c_exp_f64;

/// Settings for [`Scanner`]; `Default` equals the `hmmscan` defaults.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ScanOptions {
    /// Thresholds, filters, search-space sizes and seed (default
    /// [`PipelineOptions::hmmscan`]). `database_size` counts models.
    pub pipeline: PipelineOptions,
    /// Worker threads. 0 (default) scores the models of each query in
    /// parallel on rayon's global pool; 1 scores them on the calling thread;
    /// more than 1 gives the scanner its own pool of that size. The thread
    /// count never changes results.
    pub threads: usize,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            pipeline: PipelineOptions::hmmscan(),
            threads: 0,
        }
    }
}

/// A pressed database ready to scan query sequences.
pub struct Scanner {
    db: HmmDatabase,
    alphabet: Alphabet,
    /// The unfiltered background; each model sets its own filter.
    background: Bg,
    /// Generic profiles (C configures them at L=100 for hmmscan).
    profiles: Vec<Profile>,
    pipeline: Pipeline,
    options: ScanOptions,
    pool: Option<rayon::ThreadPool>,
}

impl Scanner {
    /// C: none (Rust-only)
    ///
    /// Prepare a scan with `hmmscan` defaults.
    pub fn new(db: HmmDatabase) -> HmmerResult<Self> {
        Self::with_options(db, ScanOptions::default())
    }

    /// C: none (Rust-only)
    ///
    /// Prepare a scan with explicit options.
    ///
    /// Errors: invalid options ([`HmmerError::InvalidArg`]), an empty
    /// database ([`HmmerError::Format`]), or, when
    /// [`PipelineOptions::model_cutoff`] is set, a model without that cutoff
    /// ([`HmmerError::MissingCutoff`], naming the model).
    pub fn with_options(db: HmmDatabase, options: ScanOptions) -> HmmerResult<Self> {
        options.pipeline.validate()?;
        let Some(first) = db.hmms().first() else {
            return Err(HmmerError::Format(
                "pressed HMM database contains no models".into(),
            ));
        };
        let alphabet = Alphabet::new(first.abc_type)?;
        let pipeline = scan_pipeline(&db, &options.pipeline)?;
        let background = Bg::new(&alphabet);
        // A database from pressed files carries profiles read from them; check
        // once here what the scoring kernels assume (lengths and alphabets
        // agree, tables fit), so `scan` can skip it per model.
        let profiles = db
            .hmms()
            .iter()
            .zip(db.profiles())
            .map(|(hmm, om)| {
                let mut gm = Profile::new(hmm.m, &alphabet);
                profile::profile_config(hmm, &background, &mut gm, 100, P7_LOCAL)?;
                crate::pipeline::check_model_inputs(&gm, om, &background, hmm)?;
                Ok(gm)
            })
            .collect::<HmmerResult<Vec<_>>>()?;
        if profiles.len() != db.len() || db.profiles().len() != db.len() {
            return Err(HmmerError::Internal(
                "pressed database has unequal model and profile counts".into(),
            ));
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
            db,
            alphabet,
            background,
            profiles,
            pipeline,
            options,
            pool,
        })
    }

    /// C: none (Rust-only)
    ///
    /// Alphabet query sequences must be digitized with.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// C: none (Rust-only)
    ///
    /// The database being scanned.
    pub fn database(&self) -> &HmmDatabase {
        &self.db
    }

    /// C: none (Rust-only)
    ///
    /// Give the database back.
    pub fn into_database(self) -> HmmDatabase {
        self.db
    }

    /// C: none (Rust-only)
    ///
    /// Use new thresholds, filters and cutoffs for the following scans (as
    /// hmmpgmd does per request), keeping the prepared profiles. Errors as
    /// [`Self::with_options`].
    pub fn set_pipeline_options(&mut self, pipeline: PipelineOptions) -> HmmerResult<()> {
        pipeline.validate()?;
        self.pipeline = scan_pipeline(&self.db, &pipeline)?;
        self.options.pipeline = pipeline;
        Ok(())
    }

    /// Score `query` against models `models` (positions in the database).
    fn score_models(
        &mut self,
        query: &Sequence,
        models: std::ops::Range<usize>,
    ) -> HmmerResult<(TopHits, [u64; 4])> {
        crate::util::simd_env::init();
        let scored: HmmerResult<Vec<(Option<Hit>, [u64; 4])>> = if self.options.threads == 1 {
            let (hmms, oprofiles) = self.db.parts_mut();
            hmms.iter()
                .zip(oprofiles.iter_mut())
                .zip(self.profiles.iter_mut())
                .enumerate()
                .skip(models.start)
                .take(models.len())
                .map(|(idx, ((hmm, om), gm))| {
                    score_model(hmm, gm, om, &self.background, query, &self.pipeline, idx)
                })
                .collect()
        } else {
            let (hmms, oprofiles) = (self.db.hmms(), self.db.profiles());
            let (profiles, bg, pli) = (&self.profiles, &self.background, &self.pipeline);
            let work = || {
                hmms.par_iter()
                    .zip(oprofiles.par_iter())
                    .zip(profiles.par_iter())
                    .enumerate()
                    .skip(models.start)
                    .take(models.len())
                    .map(|(idx, ((hmm, om), gm))| {
                        crate::util::simd_env::init();
                        let mut gm = gm.clone();
                        let mut om = om.clone();
                        score_model(hmm, &mut gm, &mut om, bg, query, pli, idx)
                    })
                    .collect()
            };
            match &self.pool {
                Some(pool) => pool.install(work),
                None => work(),
            }
        };
        let mut th = TopHits::new();
        let mut past = [0u64; 4];
        th.hits = scored?
            .into_iter()
            .filter_map(|(hit, counts)| {
                for (total, n) in past.iter_mut().zip(counts) {
                    *total += n;
                }
                hit
            })
            .collect();
        Ok((th, past))
    }

    /// C: none (Rust-only); what each hmmpgmd worker computes for its share
    /// of the models (hmmer/src/hmmdaemon worker scan)
    ///
    /// Score `query` against the models at positions `models` only,
    /// returning the scored hits without final E-values, thresholds or
    /// sorting, which depend on the whole database. Hits carry the model's
    /// 0-based position as `seqidx`. A range past the end of the database
    /// is an error ([`HmmerError::Range`]).
    pub fn scan_shard(
        &mut self,
        query: &Sequence,
        models: std::ops::Range<usize>,
    ) -> HmmerResult<crate::search::ShardHits<ScanStats>> {
        crate::search::validate_target(query, &self.alphabet)?;
        if models.start > models.end || models.end > self.db.len() {
            return Err(HmmerError::Range(format!(
                "models {}..{} outside a database of {}",
                models.start,
                models.end,
                self.db.len()
            )));
        }
        let nodes = self.db.hmms()[models.clone()]
            .iter()
            .map(|h| h.m as u64)
            .sum();
        let count = models.len() as u64;
        let (hits, past) = self.score_models(query, models)?;
        Ok(crate::search::ShardHits::new(
            hits,
            ScanStats {
                models: count,
                nodes,
                residues: query.n as u64,
                past_msv: past[0],
                past_bias: past[1],
                past_viterbi: past[2],
                past_forward: past[3],
            },
        ))
    }

    /// Compare `query` with every model; return the thresholded, sorted hits.
    ///
    /// The query is validated as in [`crate::SearchSession::add`].
    ///
    /// C: the per-query body of `serial_master` (hmmer/src/hmmscan.c).
    pub fn scan(&mut self, query: &Sequence) -> HmmerResult<ScanResults> {
        crate::search::validate_target(query, &self.alphabet)?;
        let (mut th, past) = self.score_models(query, 0..self.db.len())?;
        let pipeline = self.pipeline.worker();
        let z = match pipeline.z_setby {
            ZSetBy::Option => pipeline.z,
            ZSetBy::Ntargets => self.db.len() as f64,
        };
        th.sort_by_sortkey();
        th.threshold(&pipeline, z, z);
        let domz = match pipeline.domz_setby {
            ZSetBy::Option => pipeline.domz,
            ZSetBy::Ntargets => th.nreported as f64,
        };
        if domz != z {
            th.threshold(&pipeline, z, domz);
        }
        let model_cs = th
            .hits
            .iter()
            .map(|hit| {
                usize::try_from(hit.seqidx)
                    .ok()
                    .and_then(|i| self.db.hmms().get(i))
                    .and_then(|hmm| hmm.cs.clone())
            })
            .collect();
        Ok(ScanResults {
            hits: th,
            database_size: z,
            domain_database_size: domz,
            stats: ScanStats {
                models: self.db.len() as u64,
                nodes: self.db.hmms().iter().map(|h| h.m as u64).sum(),
                residues: query.n as u64,
                past_msv: past[0],
                past_bias: past[1],
                past_viterbi: past[2],
                past_forward: past[3],
            },
            query: QueryInfo {
                name: query.name.clone(),
                acc: query.acc.clone(),
                desc: query.desc.clone(),
                len: query.n,
            },
            model_cs,
            pipeline,
        })
    }
}

/// C: the per-model body of hmmscan.c `serial_loop`: `p7_pli_NewModel`,
/// `p7_pli_NewModelThresholds`, `p7_bg_SetFilter`, `p7_Pipeline`; the hit
/// is labelled with the model's name, accession, description and length.
/// The scan pipeline for `options`. C hmmscan.c checks each model's cutoffs
/// as it reaches it; check them all up front so a scan cannot fail halfway.
fn scan_pipeline(db: &HmmDatabase, options: &PipelineOptions) -> HmmerResult<Pipeline> {
    let pipeline = Pipeline::from_options(options, false);
    if pipeline.use_bit_cutoffs != BitCutoff::None {
        for hmm in db.hmms() {
            pipeline
                .worker()
                .new_model_thresholds(&hmm.cutoff)
                .map_err(|e| match e {
                    HmmerError::MissingCutoff(m) => {
                        HmmerError::MissingCutoff(format!("{m} for model {}", hmm.name))
                    }
                    e => e,
                })?;
        }
    }
    Ok(pipeline)
}

fn score_model(
    hmm: &Hmm,
    gm: &mut Profile,
    om: &mut OProfile,
    bg: &Bg,
    sq: &Sequence,
    base_pli: &Pipeline,
    model_idx: usize,
) -> HmmerResult<(Option<Hit>, [u64; 4])> {
    let mut local_bg = bg.clone();
    local_bg.set_filter(hmm.m, &hmm.compo);
    local_bg.set_length(sq.n);

    let mut pli = base_pli.worker();
    pli.new_model(gm);
    if pli.use_bit_cutoffs != BitCutoff::None && pli.new_model_thresholds(&hmm.cutoff).is_err() {
        return Ok((None, [0; 4]));
    }
    pli.n_targets = model_idx as u64;

    let mut th = TopHits::new();
    let hit = if pli.run_prechecked(gm, om, &local_bg, hmm, sq, &mut th)? {
        th.hits.into_iter().next().map(|mut hit| {
            hit.name = hmm.name.clone();
            hit.acc = hmm.acc.clone().unwrap_or_default();
            hit.desc = hmm.desc.clone().unwrap_or_default();
            hit.n = hmm.m;
            hit.seqidx = model_idx as i64;
            hit
        })
    } else {
        None
    };
    Ok((
        hit,
        [
            pli.n_past_msv,
            pli.n_past_bias,
            pli.n_past_vit,
            pli.n_past_fwd,
        ],
    ))
}

/// Counts for one scan; filter counts are models passing each stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScanStats {
    /// Models in the database.
    pub models: u64,
    /// Total match states of all models.
    pub nodes: u64,
    /// Query length.
    pub residues: u64,
    pub past_msv: u64,
    pub past_bias: u64,
    pub past_viterbi: u64,
    pub past_forward: u64,
}

#[derive(Debug, Clone)]
struct QueryInfo {
    name: String,
    acc: String,
    desc: String,
    len: usize,
}

/// The models a query sequence hit, ranked, and the writers for hmmscan's
/// reports. Each hit is a model: its name, accession, description and
/// length (`n`) are the model's.
pub struct ScanResults {
    hits: TopHits,
    database_size: f64,
    domain_database_size: f64,
    stats: ScanStats,
    query: QueryInfo,
    /// Consensus structure line of each hit's model, in hit order.
    model_cs: Vec<Option<Vec<u8>>>,
    /// Thresholds (some writers apply them again) and filter settings.
    pipeline: Pipeline,
}

impl std::fmt::Debug for ScanResults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanResults")
            .field("query", &self.query.name)
            .field("hits", &self.hits.hits.len())
            .field("database_size", &self.database_size)
            .field("stats", &self.stats)
            .finish()
    }
}

impl ScanResults {
    /// C: none (Rust-only)
    ///
    /// Ranked models passing the final reporting thresholds.
    pub fn reported_hits(&self) -> impl Iterator<Item = &Hit> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_REPORTED != 0)
    }

    /// C: none (Rust-only)
    ///
    /// Ranked models passing the final inclusion thresholds.
    pub fn included_hits(&self) -> impl Iterator<Item = &Hit> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_INCLUDED != 0)
    }

    /// C: none (Rust-only)
    ///
    /// Every candidate, including unreported ones.
    pub fn top_hits(&self) -> &TopHits {
        &self.hits
    }

    /// C: none (Rust-only)
    ///
    /// Full-sequence E-value of a hit (`Z * P`).
    pub fn evalue(&self, hit: &Hit) -> f64 {
        self.database_size * c_exp_f64(hit.lnp)
    }

    /// C: none (Rust-only)
    ///
    /// Conditional domain E-value (`domZ * P`).
    pub fn conditional_domain_evalue(&self, domain: &Domain) -> f64 {
        self.domain_database_size * c_exp_f64(domain.lnp)
    }

    /// C: none (Rust-only)
    ///
    /// Independent domain E-value (`Z * P`).
    pub fn independent_domain_evalue(&self, domain: &Domain) -> f64 {
        self.database_size * c_exp_f64(domain.lnp)
    }

    /// C: none (Rust-only)
    ///
    /// Effective number of models for E-values.
    pub fn database_size(&self) -> f64 {
        self.database_size
    }

    /// C: none (Rust-only)
    ///
    /// Effective domain search space.
    pub fn domain_database_size(&self) -> f64 {
        self.domain_database_size
    }

    /// C: none (Rust-only)
    pub fn stats(&self) -> &ScanStats {
        &self.stats
    }

    /// C: p7_tophits_Targets and p7_tophits_Domains (hmmer/src/p7_tophits.c), between the query header and `//`
    ///
    /// Write this query's complete `hmmscan` text report: the `Query:`
    /// header, the model and domain tables with alignments, the pipeline
    /// statistics and the closing `//`.
    pub fn write_report<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        report::write_sequence_query_header(
            out,
            &self.query.name,
            self.query.len,
            Some(&self.query.acc),
            Some(&self.query.desc),
        )?;
        self.write_report_body(out, options)?;
        writeln!(out, "//")
    }

    /// The tables and statistics of [`Self::write_report`].
    ///
    /// C: p7_tophits_Targets, p7_tophits_Domains and p7_pli_Statistics, as
    /// hmmscan.c calls them.
    pub(crate) fn write_report_body<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        let textw = options.textw();
        report::write_hmmscan_score_table(
            out,
            &self.hits,
            self.database_size,
            options.show_accessions,
            textw,
        )?;
        report::write_hmmscan_domain_annotation(
            &mut &mut *out,
            &self.hits,
            self.database_size,
            self.domain_database_size,
            &self.query.name,
            &self.query.acc,
            self.query.len,
            &self.model_cs,
            options.show_accessions,
            !options.alignments,
            textw,
        )?;
        writeln!(out)?;
        let p = &self.pipeline;
        report::write_pipeline_statistics(
            out,
            &report::PipelineStatistics {
                mode: report::StatsMode::ScanModels,
                long_targets: false,
                nmodels: self.stats.models,
                nnodes: self.stats.nodes,
                nseqs: 1,
                nres: self.stats.residues,
                past_msv: self.stats.past_msv,
                past_bias: self.stats.past_bias,
                past_vit: self.stats.past_viterbi,
                past_fwd: self.stats.past_forward,
                n_output: 0,
                pos_output: 0,
                f1: p.f1,
                f2: p.f2,
                f3: p.f3,
                z: self.database_size,
                domz: self.domain_database_size,
                z_set_by_option: p.z_setby == ZSetBy::Option,
                domz_set_by_option: p.domz_setby == ZSetBy::Option,
            },
        )
    }

    /// C: p7_tophits_TabularTargets (hmmer/src/p7_tophits.c)
    ///
    /// Write the per-model table (`--tblout`) rows for this query, with
    /// column headings when `header` is true (the CLI writes them before the
    /// first query only). End the file with [`report::write_table_footer`].
    pub fn write_tblout<W: Write>(&self, out: &mut W, header: bool) -> io::Result<()> {
        report::write_tblout(
            out,
            &self.query.name,
            Some(&self.query.acc),
            &self.hits,
            self.database_size,
            header,
        )
    }

    /// C: p7_tophits_TabularDomains (hmmer/src/p7_tophits.c)
    ///
    /// Write the per-domain table (`--domtblout`) rows; see
    /// [`Self::write_tblout`] for `header`.
    pub fn write_domtblout<W: Write>(&self, out: &mut W, header: bool) -> io::Result<()> {
        report::write_domtblout(
            out,
            &self.query.name,
            Some(&self.query.acc),
            self.query.len,
            &self.hits,
            self.database_size,
            self.domain_database_size,
            header,
        )
    }

    /// C: p7_tophits_TabularXfam (hmmer/src/p7_tophits.c)
    ///
    /// Write the Pfam-style table (`--pfamtblout`).
    pub fn write_pfamtblout<W: Write>(&self, out: &mut W) -> io::Result<()> {
        report::write_pfamtblout_with_pipeline(
            out,
            &self.query.name,
            Some(&self.query.acc),
            self.query.len,
            &self.hits,
            &self.pipeline,
            self.database_size,
            self.domain_database_size,
        )
    }
}

/// Settings for [`NucleotideScanner`]; `Default` equals the `nhmmscan`
/// defaults.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NucleotideScanOptions {
    /// Thresholds, filters, seed and bias windows (default
    /// [`PipelineOptions::nhmmscan`]). The database sizes and domain
    /// thresholds are not used: E-values are over the number of models and
    /// the query length, as in nhmmscan.
    pub pipeline: PipelineOptions,
    /// Strands of the query to search (default both; `--watson`, `--crick`).
    pub strands: crate::Strands,
    /// Background residue frequencies (`--bgfile`); `None` uses the default.
    pub background: Option<Bg>,
    /// Worker threads, as in [`ScanOptions::threads`].
    pub threads: usize,
}

impl Default for NucleotideScanOptions {
    fn default() -> Self {
        Self {
            pipeline: PipelineOptions::nhmmscan(),
            strands: crate::Strands::Both,
            background: None,
            threads: 0,
        }
    }
}

/// A pressed DNA/RNA model database ready to scan query sequences, as
/// `nhmmscan` does: each model searches both strands of the query with the
/// long-target pipeline.
pub struct NucleotideScanner {
    db: HmmDatabase,
    alphabet: Alphabet,
    background: Bg,
    /// Long-target mode (C nhmmscan.c creates it so; `--max` sets F1 = 0.3).
    pipeline: Pipeline,
    options: NucleotideScanOptions,
    pool: Option<rayon::ThreadPool>,
}

impl NucleotideScanner {
    /// C: none (Rust-only)
    ///
    /// Prepare a scan with `nhmmscan` defaults.
    pub fn new(db: HmmDatabase) -> HmmerResult<Self> {
        Self::with_options(db, NucleotideScanOptions::default())
    }

    /// C: none (Rust-only)
    ///
    /// Prepare a scan with explicit options.
    ///
    /// Errors as [`Scanner::with_options`], plus a protein database
    /// ([`HmmerError::Alphabet`]) and a database whose first model has no
    /// window length (`MAXL`; models from HMMER before 3.1,
    /// [`HmmerError::Format`]), as nhmmscan.
    pub fn with_options(db: HmmDatabase, options: NucleotideScanOptions) -> HmmerResult<Self> {
        options.pipeline.validate()?;
        let Some(first) = db.hmms().first() else {
            return Err(HmmerError::Format(
                "pressed HMM database contains no models".into(),
            ));
        };
        // nhmmscan.c:360: the first model must carry a window length.
        if first.max_length == -1 {
            return Err(HmmerError::Format(
                "No MAXL field in model(s); is this an old model format?\nnhmmer/hmmscan require HMMER 3.1 models or later.".into(),
            ));
        }
        let alphabet = match first.abc_type {
            crate::alphabet::AlphabetType::Dna => Alphabet::dna(),
            crate::alphabet::AlphabetType::Rna => Alphabet::rna(),
            other => {
                return Err(HmmerError::Alphabet(format!(
                    "nhmmscan requires a DNA or RNA HMM database; found {other:?}"
                )))
            }
        };
        let pipeline = Pipeline::from_options(&options.pipeline, true);
        if pipeline.use_bit_cutoffs != BitCutoff::None {
            for hmm in db.hmms() {
                pipeline
                    .worker()
                    .new_model_thresholds(&hmm.cutoff)
                    .map_err(|e| match e {
                        HmmerError::MissingCutoff(m) => {
                            HmmerError::MissingCutoff(format!("{m} for model {}", hmm.name))
                        }
                        e => e,
                    })?;
            }
        }
        // Pressed profiles feed the SIMD kernels unchecked: check them once.
        for (hmm, om) in db.hmms().iter().zip(db.profiles()) {
            if hmm.abc_type != first.abc_type
                || om.m != hmm.m
                || om.abc_kp != alphabet.kp
                || om.abc_k != alphabet.k
            {
                return Err(HmmerError::Alphabet(format!(
                    "model {} does not match the database's alphabet or its pressed profile",
                    hmm.name
                )));
            }
            om.check_shape()?;
        }
        if db.profiles().len() != db.len() {
            return Err(HmmerError::Internal(
                "pressed database has unequal model and profile counts".into(),
            ));
        }
        let background = match &options.background {
            Some(bg)
                if bg.f.len() != alphabet.k
                    || bg.k != alphabet.k
                    || bg.abc_type != alphabet.abc_type =>
            {
                return Err(HmmerError::Alphabet(
                    "background does not match the database alphabet".into(),
                ))
            }
            Some(bg) => bg.clone(),
            None => Bg::new(&alphabet),
        };
        if !crate::simd::sse::available() {
            return Err(HmmerError::Unsupported(
                "nucleotide scans require x86_64 (SSE2) or aarch64 (NEON)".into(),
            ));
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
            db,
            alphabet,
            background,
            pipeline,
            options,
            pool,
        })
    }

    /// C: none (Rust-only)
    ///
    /// Alphabet query sequences must be digitized with.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// C: none (Rust-only)
    ///
    /// The database being scanned.
    pub fn database(&self) -> &HmmDatabase {
        &self.db
    }

    /// C: none (Rust-only)
    ///
    /// Give the database back.
    pub fn into_database(self) -> HmmDatabase {
        self.db
    }

    /// Search both requested strands of `query` with every model.
    ///
    /// C: the per-query body of `serial_master` (hmmer/src/nhmmscan.c).
    pub fn scan(&self, query: &Sequence) -> HmmerResult<NucleotideScanResults> {
        crate::search::validate_target(query, &self.alphabet)?;
        crate::util::simd_env::init();
        let search_space_ln = crate::util::cmath::c_log_f64(self.db.len() as f64);
        let score = |idx: usize, hmm: &Hmm| self.scan_model(idx, hmm, query, search_space_ln);
        let results: Vec<HmmerResult<(Vec<Hit>, [u64; 4])>> = if self.options.threads == 1 {
            self.db
                .hmms()
                .iter()
                .enumerate()
                .map(|(i, h)| score(i, h))
                .collect()
        } else {
            let work = || {
                self.db
                    .hmms()
                    .par_iter()
                    .enumerate()
                    .map(|(i, h)| score(i, h))
                    .collect()
            };
            match &self.pool {
                Some(pool) => pool.install(work),
                None => work(),
            }
        };
        let mut past = [0u64; 4];
        let mut th = TopHits::new();
        for result in results {
            let (hits, counts) = result?;
            for (total, n) in past.iter_mut().zip(counts) {
                *total += n;
            }
            th.hits.extend(hits);
        }
        // C nhmmscan.c: SortByModelnameAndAlipos, RemoveDuplicates,
        // SortBySortkey, Threshold (E-values already include the search space).
        th.sort_by_modelname_and_alipos();
        th.remove_duplicates();
        th.sort_by_sortkey();
        let pipeline = self.pipeline.worker();
        th.threshold(&pipeline, 1.0, 1.0);
        // nhmmscan counts two strands in the statistics unless --watson.
        let stat_strands = if self.options.strands == crate::Strands::Forward {
            1
        } else {
            2
        };
        Ok(NucleotideScanResults {
            hits: th,
            stats: ScanStats {
                models: self.db.len() as u64,
                nodes: self.db.hmms().iter().map(|h| h.m as u64).sum(),
                residues: (query.n * stat_strands) as u64,
                past_msv: past[0],
                past_bias: past[1],
                past_viterbi: past[2],
                past_forward: past[3],
            },
            query: QueryInfo {
                name: query.name.clone(),
                acc: query.acc.clone(),
                desc: query.desc.clone(),
                len: query.n,
            },
            filters: [pipeline.f1, pipeline.f2, pipeline.f3],
        })
    }

    /// C: the per-model body of nhmmscan.c `serial_loop`: configure the
    /// profile for the query length, run the long-target pipeline on each
    /// strand, add the search-space term to the P-values and label the hits
    /// with the model.
    fn scan_model(
        &self,
        idx: usize,
        hmm: &Hmm,
        sq: &Sequence,
        search_space_ln: f64,
    ) -> HmmerResult<(Vec<Hit>, [u64; 4])> {
        use crate::longtarget::{
            complement_hits_to_forward, search_sequence, LongTargetConfig, LongTargetCounters,
            LongTargetModel,
        };
        crate::util::simd_env::init();
        let abc = &self.alphabet;
        let mut bg = self.background.clone();
        bg.set_filter(hmm.m, &hmm.compo);
        bg.set_length(sq.n);
        let mut gm = Profile::new(hmm.m, abc);
        profile::profile_config(hmm, &bg, &mut gm, sq.n as i32, P7_LOCAL)?;
        let Some(om) = self.db.profiles().get(idx) else {
            return Err(HmmerError::Internal("model without a profile".into()));
        };
        let uses_cutoffs = self.pipeline.use_bit_cutoffs != BitCutoff::None;
        let mut pli = self.pipeline.worker();
        pli.new_model(&gm);
        if uses_cutoffs && pli.new_model_thresholds(&hmm.cutoff).is_err() {
            return Ok((Vec::new(), [0; 4]));
        }
        // C nhmmscan parses --w_length/--w_beta but scans with each pressed
        // model's MAXL.
        let max_length = if hmm.max_length > 0 {
            hmm.max_length
        } else {
            crate::builder::max_length_from_beta(hmm, crate::builder::DEFAULT_WINDOW_BETA)
        };
        let mut search_hmm = hmm.clone();
        search_hmm.max_length = max_length;
        let cfg =
            LongTargetConfig::from_pipeline(&pli, max_length, self.options.pipeline.bias_windows);
        let model = LongTargetModel {
            hmm: &search_hmm,
            gm: &gm,
            om,
            bg: &bg,
        };
        let strands = self.options.strands;
        let counters = LongTargetCounters::default();
        let mut hits = Vec::new();
        if strands != crate::Strands::Forward {
            let mut rc = sq.clone();
            abc.revcomp(&mut rc.dsq, rc.n)?;
            rc.taxid = -1;
            let mut rc_hits = search_sequence(&rc, &model, &cfg, true, &counters, None, None)
                .map_err(HmmerError::General)?;
            complement_hits_to_forward(&mut rc_hits, sq.n, 0);
            hits.extend(rc_hits);
        }
        if strands != crate::Strands::Reverse {
            hits.extend(
                search_sequence(sq, &model, &cfg, false, &counters, None, None)
                    .map_err(HmmerError::General)?,
            );
        }
        let nstrands = usize::from(strands != crate::Strands::Reverse)
            + usize::from(strands != crate::Strands::Forward);
        let seq_len = sq.n * nstrands.max(1);
        let ln_adjust =
            crate::util::cmath::c_log_f64(((seq_len as f32) / (max_length as f32)) as f64)
                + search_space_ln;
        for hit in &mut hits {
            hit.lnp += ln_adjust;
            hit.sortkey = hit.lnp;
            if let Some(dom0) = hit.dcl.first_mut() {
                dom0.lnp = hit.lnp;
            }
            hit.name = hmm.name.clone();
            hit.acc = hmm.acc.clone().unwrap_or_default();
            hit.desc = hmm.desc.clone().unwrap_or_default();
            hit.n = hmm.m;
        }
        if uses_cutoffs {
            let mut local = TopHits::new();
            local.hits = hits;
            let mut tmp = self.pipeline.worker();
            if tmp.new_model_thresholds(&hmm.cutoff).is_ok() {
                local.threshold(&tmp, 1.0, 1.0);
            }
            hits = local.hits;
        }
        let load = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
        Ok((
            hits,
            [
                load(&counters.msv),
                load(&counters.bias),
                load(&counters.vit),
                load(&counters.fwd),
            ],
        ))
    }
}

/// The model hits on one query sequence, and the writers for nhmmscan's
/// reports. E-values already include the search space (number of models
/// and query length), so a hit's E-value is `exp(lnP)`.
pub struct NucleotideScanResults {
    hits: TopHits,
    stats: ScanStats,
    query: QueryInfo,
    filters: [f64; 3],
}

impl std::fmt::Debug for NucleotideScanResults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NucleotideScanResults")
            .field("query", &self.query.name)
            .field("hits", &self.hits.hits.len())
            .field("stats", &self.stats)
            .finish()
    }
}

impl NucleotideScanResults {
    /// C: none (Rust-only)
    ///
    /// Hits (one aligned region of one model each) passing the reporting
    /// threshold, best first. Coordinates are on the query's forward strand;
    /// minus-strand hits have start > end.
    pub fn reported_hits(&self) -> impl Iterator<Item = crate::NucleotideHit<'_>> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_REPORTED != 0)
            .filter_map(crate::nucleotide_search::NucleotideHit::from_hit)
    }

    /// C: none (Rust-only)
    ///
    /// Hits passing the inclusion threshold, best first.
    pub fn included_hits(&self) -> impl Iterator<Item = crate::NucleotideHit<'_>> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_INCLUDED != 0)
            .filter_map(crate::nucleotide_search::NucleotideHit::from_hit)
    }

    /// C: none (Rust-only)
    pub fn top_hits(&self) -> &TopHits {
        &self.hits
    }

    /// C: none (Rust-only)
    pub fn stats(&self) -> &ScanStats {
        &self.stats
    }

    /// C: p7_tophits_Targets and p7_tophits_Domains (hmmer/src/p7_tophits.c), between the query header and `//`
    ///
    /// Write this query's complete `nhmmscan` text report: the `Query:`
    /// line, hits with alignments, the pipeline statistics and `//`.
    pub fn write_report<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        // nhmmscan.c serial_master: the name and length, then the accession
        // and description when the query has them.
        report::write_sequence_query_header(
            out,
            &self.query.name,
            self.query.len,
            Some(&self.query.acc),
            Some(&self.query.desc),
        )?;
        self.write_report_body(out, options)?;
        writeln!(out, "//")
    }

    /// The hits and statistics of [`Self::write_report`].
    pub(crate) fn write_report_body<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        report::write_nhmmscan_stdout_hits(
            &mut &mut *out,
            &self.hits,
            1.0,
            &self.query.name,
            options.show_accessions,
            !options.alignments,
            options.textw(),
        )?;
        writeln!(out)?;
        writeln!(out)?;
        report::write_pipeline_statistics(
            out,
            &report::PipelineStatistics {
                mode: report::StatsMode::ScanModels,
                long_targets: true,
                nmodels: self.stats.models,
                nnodes: self.stats.nodes,
                nseqs: 1,
                nres: self.stats.residues,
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
    /// `header` is true. End the file with [`report::write_table_footer`].
    pub fn write_tblout<W: Write>(&self, out: &mut W, header: bool) -> io::Result<()> {
        report::write_nhmmer_tblout(
            out,
            &self.query.name,
            Some(&self.query.acc),
            &self.hits,
            header,
            None,
            1.0,
            " modlen",
        )
    }

    /// C: p7_tophits_TabularXfam (hmmer/src/p7_tophits.c), nhmmer form
    ///
    /// Write the Dfam-format hit table (`--dfamtblout`).
    pub fn write_dfamtblout<W: Write>(&self, out: &mut W) -> io::Result<()> {
        report::write_nhmmer_dfamtblout(out, &self.query.name, None, "modlen", &self.hits, 1.0)
    }
}
