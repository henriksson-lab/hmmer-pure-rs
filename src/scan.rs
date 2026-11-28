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
    /// Prepare a scan with `hmmscan` defaults.
    pub fn new(db: HmmDatabase) -> HmmerResult<Self> {
        Self::with_options(db, ScanOptions::default())
    }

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
        let alphabet = Alphabet::new(first.abc_type);
        let pipeline = Pipeline::from_options(&options.pipeline, false);
        // C hmmscan.c checks each model's cutoffs as it reaches it; check
        // them all up front so a scan cannot fail halfway.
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
        let background = Bg::new(&alphabet);
        let profiles = db
            .hmms()
            .iter()
            .map(|hmm| {
                let mut gm = Profile::new(hmm.m, &alphabet);
                profile::profile_config(hmm, &background, &mut gm, 100, P7_LOCAL);
                gm
            })
            .collect();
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

    /// Alphabet query sequences must be digitized with.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// The database being scanned.
    pub fn database(&self) -> &HmmDatabase {
        &self.db
    }

    /// Give the database back.
    pub fn into_database(self) -> HmmDatabase {
        self.db
    }

    /// Compare `query` with every model; return the thresholded, sorted hits.
    ///
    /// The query is validated as in [`crate::SearchSession::add`].
    ///
    /// C: the per-query body of `serial_master` (hmmer/src/hmmscan.c).
    pub fn scan(&mut self, query: &Sequence) -> HmmerResult<ScanResults> {
        crate::search::validate_target(query, &self.alphabet)?;
        crate::util::simd_env::init();
        let scored: Vec<(Option<Hit>, [u64; 4])> = if self.options.threads == 1 {
            let (hmms, oprofiles) = self.db.parts_mut();
            hmms.iter()
                .zip(oprofiles.iter_mut())
                .zip(self.profiles.iter_mut())
                .enumerate()
                .map(|(idx, ((hmm, om), gm))| {
                    score_model(hmm, gm, om, &self.background, query, &self.pipeline, idx)
                })
                .collect()
        } else {
            let (hmms, oprofiles) = (self.db.hmms(), self.db.profiles());
            let (profiles, bg, pli) = (&self.profiles, &self.background, &self.pipeline);
            let work = || {
                hmms.par_iter()
                    .enumerate()
                    .map(|(idx, hmm)| {
                        crate::util::simd_env::init();
                        let mut gm = profiles[idx].clone();
                        let mut om = oprofiles[idx].clone();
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
        th.hits = scored
            .into_iter()
            .filter_map(|(hit, counts)| {
                for (total, n) in past.iter_mut().zip(counts) {
                    *total += n;
                }
                hit
            })
            .collect();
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
fn score_model(
    hmm: &Hmm,
    gm: &mut Profile,
    om: &mut OProfile,
    bg: &Bg,
    sq: &Sequence,
    base_pli: &Pipeline,
    model_idx: usize,
) -> (Option<Hit>, [u64; 4]) {
    let mut local_bg = bg.clone();
    local_bg.set_filter(hmm.m, &hmm.compo);
    local_bg.set_length(sq.n);

    let mut pli = base_pli.worker();
    pli.new_model(gm);
    if pli.use_bit_cutoffs != BitCutoff::None && pli.new_model_thresholds(&hmm.cutoff).is_err() {
        return (None, [0; 4]);
    }
    pli.n_targets = model_idx as u64;

    let mut th = TopHits::new();
    let hit = if pli.run(gm, om, &local_bg, hmm, sq, &mut th) {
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
    (
        hit,
        [
            pli.n_past_msv,
            pli.n_past_bias,
            pli.n_past_vit,
            pli.n_past_fwd,
        ],
    )
}

/// Counts for one scan; filter counts are models passing each stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
    /// Ranked models passing the final reporting thresholds.
    pub fn reported_hits(&self) -> impl Iterator<Item = &Hit> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_REPORTED != 0)
    }

    /// Ranked models passing the final inclusion thresholds.
    pub fn included_hits(&self) -> impl Iterator<Item = &Hit> {
        self.hits
            .hits
            .iter()
            .filter(|h| h.flags & P7_IS_INCLUDED != 0)
    }

    /// Every candidate, including unreported ones.
    pub fn top_hits(&self) -> &TopHits {
        &self.hits
    }

    /// Full-sequence E-value of a hit (`Z * P`).
    pub fn evalue(&self, hit: &Hit) -> f64 {
        self.database_size * c_exp_f64(hit.lnp)
    }

    /// Conditional domain E-value (`domZ * P`).
    pub fn conditional_domain_evalue(&self, domain: &Domain) -> f64 {
        self.domain_database_size * c_exp_f64(domain.lnp)
    }

    /// Independent domain E-value (`Z * P`).
    pub fn independent_domain_evalue(&self, domain: &Domain) -> f64 {
        self.database_size * c_exp_f64(domain.lnp)
    }

    /// Effective number of models for E-values.
    pub fn database_size(&self) -> f64 {
        self.database_size
    }

    /// Effective domain search space.
    pub fn domain_database_size(&self) -> f64 {
        self.domain_database_size
    }

    pub fn stats(&self) -> &ScanStats {
        &self.stats
    }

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
