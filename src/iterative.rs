//! Iterative searches of a query sequence against a sequence database: the
//! library form of `jackhmmer`.
//!
//! Round 1 searches with a model built from the query sequence (as
//! `phmmer`). Each later round builds a model from the alignment of the
//! query and every hit included in the previous round, and searches again,
//! until no new hits are included (convergence) or the round limit is
//! reached. Each round streams the whole target database again, as C does.
//!
//! ```no_run
//! # use hmmer_pure_rs::{IterativeSearch, IterativeSearchOptions, Sequence, Alphabet};
//! # fn run(query: &Sequence, targets: &[Sequence]) -> hmmer_pure_rs::errors::HmmerResult<()> {
//! let mut search = IterativeSearch::new(query, IterativeSearchOptions::default())?;
//! while let Some(round) = search.run_round(targets)? {
//!     println!("round {}: {} new", round.number(), round.new_targets());
//! }
//! # Ok(()) }
//! ```

use std::collections::HashSet;
use std::io::{self, Write};
use std::sync::Arc;

use crate::alphabet::{Alphabet, AlphabetType};
use crate::bg::Bg;
use crate::builder::{self, EffectiveSeqNumber, RelativeWeighting};
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::{Hmm, P7H_DESC};
use crate::msa::Msa;
use crate::pipeline::PipelineOptions;
use crate::prior::PriorStrategy;
use crate::report::ReportOptions;
use crate::search::{SearchOptions, SearchResults, SearchSession, Searcher};
use crate::sequence::Sequence;
use crate::sequence_query::{SequenceModelBuilder, SequenceScoring};
use crate::tophits::{P7_IS_DROPPED, P7_IS_INCLUDED, P7_IS_NEW};
use crate::trace::{State, Trace};

/// Settings for [`IterativeSearch`]; `Default` equals the `jackhmmer`
/// defaults.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IterativeSearchOptions {
    /// Each round's search (default: [`PipelineOptions::jackhmmer`]
    /// thresholds, all cores, batches of 256 targets as jackhmmer).
    pub search: SearchOptions,
    /// How round 1 turns the query into a model (`--mx`, `--popen`, ...),
    /// and the calibration settings of every round's model (`--EmL` ...).
    /// The scoring background is shared across construction and search in
    /// every round.
    pub scoring: SequenceScoring,
    /// Relative sequence weighting when rebuilding (`--wpb` default,
    /// `--wgsc`, `--wblosum`, `--wnone`).
    pub weighting: RelativeWeighting,
    /// Effective sequence number when rebuilding (`--eent` default with
    /// sigma 45, `--eentexp`, `--eclust`, `--enone`, `--eset`).
    pub effective_seqs: EffectiveSeqNumber,
    /// Prior when rebuilding (`--pnone`, `--plaplace`).
    pub prior: PriorStrategy,
    /// Fragment threshold when rebuilding (`--fragthresh`, 0.5).
    pub fragment_threshold: f32,
    /// Maximum number of rounds (`-N`, 5).
    pub max_rounds: usize,
}

impl Default for IterativeSearchOptions {
    fn default() -> Self {
        Self {
            search: SearchOptions {
                pipeline: PipelineOptions::jackhmmer(),
                batch_size: 256,
                ..SearchOptions::default()
            },
            scoring: SequenceScoring::protein(),
            weighting: RelativeWeighting::PositionBased,
            effective_seqs: EffectiveSeqNumber::Entropy {
                target_re: None,
                target_sigma: Some(45.0),
            },
            prior: PriorStrategy::Default,
            fragment_threshold: 0.5,
            max_rounds: 5,
        }
    }
}

/// Where an iterative search stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IterationState {
    /// Another round can run.
    Running,
    /// No new hits were included in the given round.
    Converged { rounds: usize },
    /// `max_rounds` rounds ran without converging.
    MaxRounds,
    /// The previous round included nothing to build a model from.
    NoAlignment,
}

/// An iterative search for one query sequence.
pub struct IterativeSearch {
    query: Sequence,
    /// The query aligned to itself (one match per residue), so the query
    /// leads every round's alignment.
    query_trace: Trace,
    options: IterativeSearchOptions,
    cli: bool,
    models: SequenceModelBuilder,
    alphabet: Alphabet,
    background: Bg,
    /// Rounds completed so far. A round counts only once
    /// [`Round::complete`] succeeds, so a round that is dropped or fails
    /// can be begun again.
    round: usize,
    prev_included: HashSet<String>,
    prev_msa_nseq: usize,
    /// The previous round's alignment, from which the next model is built.
    /// Kept until the next round completes, so that round can be retried.
    msa: Option<Arc<Msa>>,
    state: IterationState,
}

impl IterativeSearch {
    /// C: none (Rust-only)
    ///
    /// Prepare an iterative search for a protein `query`.
    ///
    /// Errors: invalid options or score system ([`HmmerError::InvalidArg`]),
    /// a query not valid in the protein alphabet.
    pub fn new(query: &Sequence, options: IterativeSearchOptions) -> HmmerResult<Self> {
        let models = SequenceModelBuilder::new(
            AlphabetType::Amino,
            &options.scoring,
            options.search.pipeline.seed,
        )?;
        Self::with_models(query, &models, options)
    }

    /// C: none (Rust-only)
    ///
    /// As [`Self::new`], with round 1's score system already prepared
    /// (`options.scoring` is then used only for calibration settings).
    /// Reuse one `models` for many queries.
    pub fn with_models(
        query: &Sequence,
        models: &SequenceModelBuilder,
        options: IterativeSearchOptions,
    ) -> HmmerResult<Self> {
        Self::with_models_impl(query, models, options, false)
    }

    #[cfg(feature = "cli")]
    pub(crate) fn with_models_cli(
        query: &Sequence,
        models: &SequenceModelBuilder,
        options: IterativeSearchOptions,
    ) -> HmmerResult<Self> {
        Self::with_models_impl(query, models, options, true)
    }

    fn with_models_impl(
        query: &Sequence,
        models: &SequenceModelBuilder,
        options: IterativeSearchOptions,
        cli: bool,
    ) -> HmmerResult<Self> {
        options.search.validate_for(cli)?;
        if models.alphabet().abc_type != AlphabetType::Amino {
            return Err(HmmerError::Alphabet(
                "iterative search requires a protein score system".into(),
            ));
        }
        if options.max_rounds == 0 {
            return Err(HmmerError::InvalidArg(
                "max_rounds must be at least 1".into(),
            ));
        }
        if !(0.0..=1.0).contains(&options.fragment_threshold) {
            return Err(HmmerError::InvalidArg(
                "fragment_threshold must be in [0, 1]".into(),
            ));
        }
        builder::validate_strategies(options.weighting, options.effective_seqs)?;
        options.scoring.calibration.validate()?;
        if query.n == 0 {
            // C skips zero-length queries "as if they aren't even present"
            // (jackhmmer.c); there is nothing to build a model from.
            return Err(HmmerError::InvalidArg("query sequence is empty".into()));
        }
        let models = models.clone();
        let alphabet = models.alphabet().clone();
        crate::search::validate_target(query, &alphabet)?;
        Ok(Self {
            query: query.clone(),
            query_trace: exact_match_trace(query.n),
            background: models.background().clone(),
            alphabet,
            models,
            options,
            cli,
            round: 0,
            prev_included: HashSet::new(),
            prev_msa_nseq: 1,
            msa: None,
            state: IterationState::Running,
        })
    }

    /// C: none (Rust-only)
    ///
    /// The alphabet targets must be digitized with.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// C: none (Rust-only)
    pub fn state(&self) -> IterationState {
        self.state
    }

    /// Build the next round's model and return the round, ready to search;
    /// `None` once the search has converged, reached `max_rounds`, or has
    /// nothing to build a model from (see [`Self::state`]).
    ///
    /// The search advances only when the round is passed to
    /// [`Round::complete`] and that succeeds: dropping a round, or a failed
    /// search or completion, leaves the search where it was, and the next
    /// call builds the same round again.
    ///
    /// C: the model-building top of the round loop in jackhmmer.c
    /// `serial_master` (`p7_SingleBuilder` for round 1, `p7_Builder` on the
    /// previous round's alignment after that).
    pub fn begin_round(&mut self) -> HmmerResult<Option<Round<'_>>> {
        if self.state != IterationState::Running {
            return Ok(None);
        }
        if self.round >= self.options.max_rounds {
            self.state = IterationState::MaxRounds;
            return Ok(None);
        }
        let number = self.round + 1;
        // hmmbuild and the search run in HMMER's floating point mode.
        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
        let (hmm, built_from) = if number == 1 {
            (self.models.build(&self.query)?, None)
        } else {
            let Some(msa) = self.msa.clone() else {
                self.state = IterationState::NoAlignment;
                return Ok(None);
            };
            let mut hmm = builder::build_hmm_from_msa_with_prior(
                &msa,
                &self.alphabet,
                &self.background,
                0.5,
                self.options.fragment_threshold,
                true,
                self.options.weighting,
                self.options.effective_seqs,
                self.options.prior,
                // One builder serves every round in C, so later rounds
                // calibrate with the same settings as round 1.
                self.options.scoring.calibration,
                self.options.search.pipeline.seed,
            )
            .map_err(HmmerError::General)?;
            if !self.query.desc.is_empty() {
                hmm.desc = Some(self.query.desc.clone());
                hmm.flags |= P7H_DESC;
            }
            (hmm, Some((msa.nseq, self.prev_included.len())))
        };
        let searcher = Searcher::for_sequence_model(
            hmm,
            &self.query,
            self.options.search.clone(),
            &self.background,
            self.cli,
        )?;
        Ok(Some(Round {
            owner: self,
            searcher,
            number,
            built_from,
        }))
    }

    /// C: none (Rust-only)
    ///
    /// Run the next round over `targets`; `None` when no round is left.
    pub fn run_round<'t>(
        &mut self,
        targets: impl IntoIterator<Item = &'t Sequence>,
    ) -> HmmerResult<Option<RoundResults>> {
        let Some(mut round) = self.begin_round()? else {
            return Ok(None);
        };
        let results = round.searcher.search(targets)?;
        round.complete(results).map(Some)
    }
}

/// One round: its model is built; search the targets with
/// [`Self::begin_search`] (or [`Self::search`]) and pass the results to
/// [`Self::complete`].
pub struct Round<'a> {
    owner: &'a mut IterativeSearch,
    searcher: Searcher,
    number: usize,
    /// For rounds after the first: (sequences in the alignment the model was
    /// built from, targets included in the previous round).
    built_from: Option<(usize, usize)>,
}

impl Round<'_> {
    /// C: none (Rust-only)
    ///
    /// Round number, from 1.
    pub fn number(&self) -> usize {
        self.number
    }

    /// C: none (Rust-only)
    ///
    /// This round's model.
    pub fn hmm(&self) -> &Hmm {
        self.searcher.hmm()
    }

    /// C: the round banner in jackhmmer.c serial_master
    ///
    /// Write the `@@ Round:` banner jackhmmer prints before each round
    /// after the first (nothing for round 1).
    pub fn write_banner<W: Write + ?Sized>(&self, out: &mut W) -> io::Result<()> {
        let Some((nseq, ntargets)) = self.built_from else {
            return Ok(());
        };
        writeln!(out, "@@")?;
        writeln!(out, "@@ Round:                  {}", self.number)?;
        writeln!(
            out,
            "@@ Included in MSA:        {} subsequences (query + {} subseqs from {} targets)",
            nseq,
            nseq.saturating_sub(1),
            ntargets
        )?;
        writeln!(out, "@@ Model size:             {} positions", self.hmm().m)?;
        writeln!(out, "@@")?;
        writeln!(out)
    }

    /// C: none (Rust-only)
    ///
    /// Stream this round's targets: add each, then `finish` the session and
    /// pass its results to [`Self::complete`].
    pub fn begin_search(&mut self) -> SearchSession<'_> {
        self.searcher.begin_search()
    }

    /// C: none (Rust-only)
    ///
    /// Search `targets` and complete the round.
    pub fn search<'t>(
        mut self,
        targets: impl IntoIterator<Item = &'t Sequence>,
    ) -> HmmerResult<RoundResults> {
        let results = self.searcher.search(targets)?;
        self.complete(results)
    }

    /// Finish the round with the results of its search: mark newly included
    /// hits, build the alignment for the next round, and test convergence.
    ///
    /// C: the bottom of the round loop in jackhmmer.c `serial_master`
    /// (`p7_tophits_Alignment` with the query, the convergence test
    /// `nnew_targets == 0 && msa->nseq <= prv_msa_nseq`).
    ///
    /// `results` must come from this round's own search ([`Self::begin_search`]
    /// or [`Self::search`]); results from any other searcher are rejected
    /// with [`HmmerError::InvalidArg`] and the round can be begun again.
    pub fn complete(self, mut results: SearchResults) -> HmmerResult<RoundResults> {
        if results.origin() != self.searcher.id() {
            return Err(HmmerError::InvalidArg(
                "search results do not come from this round's search".into(),
            ));
        }
        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
        let owner = self.owner;
        let hmm = self.searcher.into_hmm();
        check_alignments_fit(&results, hmm.m)?;
        results.set_hit_status(true);
        let mut new_targets = 0usize;
        let mut included = HashSet::new();
        let mut msa_nseq = 1usize;
        for hit in &mut results.hits_mut().hits {
            // Counted per hit, as C's name comparison does.
            new_targets += usize::from(compare_hit_rank(
                &mut hit.flags,
                owner.prev_included.contains(&hit.name),
            ));
            if hit.flags & P7_IS_INCLUDED != 0 {
                included.insert(hit.name.clone());
                msa_nseq += hit.dcl.iter().filter(|d| d.is_included).count();
            }
        }
        let msa = crate::tophits::included_alignment(
            results.top_hits(),
            &owner.alphabet,
            hmm.m,
            Some((&owner.query, &owner.query_trace)),
            true, // p7_ALL_CONSENSUS_COLS (jackhmmer.c)
            &format!("{}-i{}", owner.query.name, self.number),
        )?
        .map(|mut msa| {
            if !owner.query.acc.is_empty() {
                msa.acc = Some(owner.query.acc.clone());
            }
            if !owner.query.desc.is_empty() {
                msa.desc = Some(owner.query.desc.clone());
            }
            msa.author = Some("jackhmmer (HMMER 3.4)".to_string());
            Arc::new(msa)
        });
        let prev_msa_nseq = owner.prev_msa_nseq;
        let converged = new_targets == 0 && msa_nseq <= prev_msa_nseq;
        owner.msa = if !converged && self.number < owner.options.max_rounds {
            msa.clone()
        } else {
            None
        };
        owner.prev_included = included;
        owner.prev_msa_nseq = msa_nseq;
        owner.round = self.number;
        if converged {
            owner.state = IterationState::Converged {
                rounds: self.number,
            };
        }
        Ok(RoundResults {
            number: self.number,
            max_rounds: owner.options.max_rounds,
            hmm,
            results,
            msa,
            new_targets,
            msa_nseq,
            prev_msa_nseq,
            converged,
        })
    }
}

/// Update this hit's status relative to the preceding round and return
/// whether it was newly included (C: p7_tophits_CompareRanking).
fn compare_hit_rank(flags: &mut u32, previously_included: bool) -> bool {
    *flags &= !P7_IS_NEW;
    if *flags & P7_IS_INCLUDED != 0 {
        if !previously_included {
            *flags |= P7_IS_NEW;
            return true;
        }
    } else if previously_included {
        *flags |= P7_IS_DROPPED;
    }
    false
}

/// The outcome of one round.
pub struct RoundResults {
    number: usize,
    max_rounds: usize,
    hmm: Hmm,
    results: SearchResults,
    msa: Option<Arc<Msa>>,
    new_targets: usize,
    msa_nseq: usize,
    prev_msa_nseq: usize,
    converged: bool,
}

impl RoundResults {
    /// C: none (Rust-only)
    pub fn number(&self) -> usize {
        self.number
    }

    /// C: none (Rust-only)
    ///
    /// The model searched with in this round.
    pub fn hmm(&self) -> &Hmm {
        &self.hmm
    }

    /// C: none (Rust-only)
    ///
    /// The hits; included hits not included in the previous round carry
    /// [`P7_IS_NEW`]. Tables (`write_tblout` ...) describe the query
    /// sequence.
    pub fn results(&self) -> &SearchResults {
        &self.results
    }

    /// C: none (Rust-only)
    ///
    /// The query plus every included domain, aligned to the model; the
    /// next round's model is built from it.
    pub fn alignment(&self) -> Option<&Msa> {
        self.msa.as_deref()
    }

    /// C: none (Rust-only)
    ///
    /// Included targets not included in the previous round.
    pub fn new_targets(&self) -> usize {
        self.new_targets
    }

    /// C: none (Rust-only)
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// C: p7_tophits_Targets and p7_tophits_Domains (hmmer/src/p7_tophits.c), between the query header and `//`
    ///
    /// Write the round's report as jackhmmer does: hit and domain tables
    /// (with new-hit markers), statistics, and the `@@` round summary.
    /// The `Query:` lines, which jackhmmer prints once per query, and the
    /// banner of [`Round::write_banner`] are not included.
    pub fn write_report<W: Write + ?Sized>(
        &self,
        out: &mut W,
        options: &ReportOptions,
    ) -> io::Result<()> {
        self.results.write_report_body(out, options)?;
        writeln!(out)?;
        writeln!(out, "@@ New targets included:   {}", self.new_targets)?;
        writeln!(
            out,
            "@@ New alignment includes: {} subseqs (was {}), including original query",
            self.msa_nseq, self.prev_msa_nseq
        )?;
        if self.converged {
            writeln!(out, "@@")?;
            writeln!(out, "@@ CONVERGED (in {} rounds). ", self.number)?;
            writeln!(out, "@@")?;
            writeln!(out)?;
        } else if self.number < self.max_rounds {
            writeln!(out, "@@ Continuing to next round.")?;
            writeln!(out)?;
        }
        Ok(())
    }

    /// C: none (Rust-only)
    ///
    /// Write [`Self::alignment`] as `jackhmmer -A` does (Stockholm with
    /// inserts folded; Pfam format when `line_width` is `None`). Writes
    /// nothing when there is no alignment.
    pub fn write_alignment<W: Write + ?Sized>(
        &self,
        out: &mut W,
        line_width: Option<usize>,
    ) -> io::Result<()> {
        match &self.msa {
            Some(msa) => crate::report::write_stockholm_msa_for_textw(
                &mut &mut *out,
                msa,
                line_width.unwrap_or(0),
            ),
            None => Ok(()),
        }
    }
}

/// C: none (Rust-only)
///
/// Check that the included alignments in `results` fit a model of `m`
/// nodes, as they do when they come from this round's search. `complete`
/// accepts any `SearchResults`; results from another model would otherwise
/// be traced back past the end of this one.
fn check_alignments_fit(results: &SearchResults, m: usize) -> HmmerResult<()> {
    let included = results
        .top_hits()
        .hits
        .iter()
        .filter(|hit| hit.flags & P7_IS_INCLUDED != 0)
        .flat_map(|hit| hit.dcl.iter().filter(|dom| dom.is_included));
    for ad in included.filter_map(|dom| dom.ad.as_ref()) {
        let nodes = ad.model.bytes().filter(|&c| c != b'.' && c != b'-').count();
        if ad.model.len() != ad.aseq.len()
            || ad.hmmfrom == 0
            || (ad.hmmfrom - 1).saturating_add(nodes) > m
        {
            return Err(HmmerError::InvalidArg(
                "search results do not come from this round's model".into(),
            ));
        }
    }
    Ok(())
}

/// C: the faux trace jackhmmer.c builds for the query (`p7_trace_FauxFromMSA`
/// equivalent for one ungapped sequence): every residue in a match state.
fn exact_match_trace(len: usize) -> Trace {
    let mut tr = Trace::new();
    tr.append(State::B, 0, 0);
    for i in 1..=len {
        tr.append(State::M, i, i);
    }
    tr.append(State::E, 0, 0);
    tr.m = len;
    tr.l = len;
    tr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tophits::P7_IS_REPORTED;

    #[test]
    fn a_hit_can_drop_below_inclusion_and_still_be_reported() {
        let mut flags = P7_IS_REPORTED | P7_IS_INCLUDED;
        assert!(compare_hit_rank(&mut flags, false));
        assert_ne!(flags & P7_IS_NEW, 0);

        assert!(!compare_hit_rank(&mut flags, true));
        assert_eq!(flags & (P7_IS_NEW | P7_IS_DROPPED), 0);

        flags &= !P7_IS_INCLUDED;
        assert!(!compare_hit_rank(&mut flags, true));
        assert_eq!(flags, P7_IS_REPORTED | P7_IS_DROPPED);
    }

    #[test]
    fn alignment_preserves_the_query_accession() {
        let alphabet = Alphabet::amino();
        let mut query = Sequence::from_text(
            "query",
            b"HYKDNLSTQKDGPCKHVCKVTTMMQMYWRRMDHDKCMAQAKDPFNCCARRASLVVNQNPIG",
            &alphabet,
        )
        .unwrap();
        query.acc = "Q90001".into();
        let mut target = query.clone();
        target.name = "target".into();

        let mut search = IterativeSearch::new(&query, IterativeSearchOptions::default()).unwrap();
        let round = search.run_round(&[target]).unwrap().unwrap();
        assert_eq!(round.alignment().unwrap().acc.as_deref(), Some("Q90001"));
        let mut stockholm = Vec::new();
        round.write_alignment(&mut stockholm, None).unwrap();
        assert!(String::from_utf8(stockholm)
            .unwrap()
            .contains("#=GF AC Q90001\n"));
    }
}
