//! HMMER - Biological sequence analysis using profile hidden Markov models.
//!
//! This is a Rust port of [HMMER 3.4](http://hmmer.org/), a C tool for searching
//! sequence databases for homologous sequences using profile HMMs.
//!
//! # Lengths, modes, and score units
//!
//! An HMM's `m` is its number of match states. A target's length is its
//! number of residues (amino acids or nucleotides). Digital sequences store
//! residues at indices `1..=n`, with sentinels at `0` and `n + 1`; sentinels
//! are excluded from sequence lengths. Use [`Alphabet::digitize_checked`]
//! to reject unsupported symbols in unaligned sequence text.
//!
//! [`profile::profile_config`] converts model probabilities into scoring
//! tables. Its target length configures the unrelated sequence before,
//! between, and after matching domains. [`profile::P7_LOCAL`] allows partial
//! model matches and multiple domains per target; the other mode constants
//! select full-model coverage or a single domain. [`Pipeline::run`] updates
//! profile lengths for each target automatically. Low-level scoring callers
//! must configure lengths themselves as described by their scoring routine.
//!
//! Profile scores and low-level dynamic-programming scores use natural-log
//! units (nats); reported hit and domain bit scores use base-2 units (bits).
//! E-values also depend on the effective search-space size.
//!
//! # Quick Start
//!
//! ```no_run
//! use hmmer_pure_rs::{hmmfile, Searcher, Sequence};
//! use std::path::Path;
//!
//! let hmm = hmmfile::read_first_hmm_file_auto(Path::new("query.hmm"))?;
//! let mut searcher = Searcher::new(&hmm)?;
//! let target = Sequence::from_text(
//!     "target", b"ACDEFGHIKLMNPQRSTVWY", searcher.alphabet(),
//! )?;
//! let results = searcher.search([&target])?;
//! for hit in results.reported_hits() {
//!     println!("{}: {:.1} bits, E={:.2e}",
//!         hit.name, hit.score, results.sequence_evalue(hit));
//! }
//! # Ok::<(), hmmer_pure_rs::errors::HmmerError>(())
//! ```
//!
//! For streaming input, call [`Searcher::begin_search`], add each target with
//! [`SearchSession::add`], then call [`SearchSession::finish`] to obtain final
//! results. Buffers can be reused immediately after `add`. The searcher handles
//! background/profile lengths and final database-size-dependent thresholds.
//! Existing low-level APIs remain available for custom scoring workflows.
//!
//! # Every command as a library call
//!
//! Each `hmmer` subcommand has a library equivalent that works on data in
//! memory and returns the same results; its options struct defaults to the
//! command's defaults. Results write the command's reports and tables
//! byte for byte (`write_report`, `write_tblout`, ...). Runnable examples
//! are in `examples/<command>.rs`.
//!
//! | Command | Library API |
//! |---|---|
//! | `hmmsearch` | [`Searcher`] with [`SearchOptions`]; [`SearchResults`] |
//! | `phmmer` | [`Searcher::for_sequence`] with a [`SequenceModelBuilder`] |
//! | `jackhmmer` | [`IterativeSearch`], one [`Round`] at a time |
//! | `nhmmer` | [`NucleotideSearcher`]: [`NucleotideSearcher::search`] for sequences, [`NucleotideSearcher::search_fm`] for an [`FmDatabase`] |
//! | `hmmscan` | [`Scanner`] over an [`HmmDatabase`] |
//! | `nhmmscan` | [`NucleotideScanner`] over an [`HmmDatabase`] |
//! | `hmmpress` | [`HmmDatabase::press`], [`HmmDatabase::write_pressed`], [`HmmDatabase::read_pressed_from`] |
//! | `makehmmerdb` | [`fm_build::build_fm_database`], [`fm_build::PreparedFmDatabase`] |
//! | `hmmbuild` | [`ModelBuilder`] with [`BuildOptions`] |
//! | `hmmalign` | [`align::align_sequences`], [`align::align_sequences_with_mapali`] |
//! | `hmmemit` | [`emit::Emitter`], [`emit::consensus`] |
//! | `hmmsim` | [`simulate::simulate`] |
//! | `alimask` | [`mask::model_columns`], [`mask::range_mask`] |
//! | `hmmfetch` | [`hmmdb::find_hmm`], [`hmmdb::HmmIndex`] |
//! | `hmmconvert` | [`hmmfile::write_hmms`] with [`hmmfile::HmmOutputFormat`] |
//! | `hmmstat` | [`hmm_stats::hmm_stats`] |
//! | `hmmlogo` | [`hmm_stats::logo_data`] |
//! | `hmmpgmd` | the searches above; the daemon itself is CLI-only |
//!
//! Models are read with [`hmmfile`] (from files, readers or bytes),
//! sequences with [`sequence::SeqFile`] and alignments with [`msa`].
//!
//! # Threads
//!
//! Searchers and scanners take a `threads` option: 0 (default) uses rayon's
//! global pool, 1 runs on the calling thread, and more gives the object its
//! own pool of that size. Results never depend on the thread count. The
//! search kernels set the FTZ/DAZ floating-point flags on the threads they
//! run on, as HMMER does, for identical scores; the flags are not restored.
//!
//! # Features
//!
//! `cli` (on by default) builds the `hmmer` program. Library users can turn
//! it off (`default-features = false`) to drop the command-line dependencies.
//!
//! # Errors
//!
//! Library functions return [`errors::HmmerError`] and do not panic or exit
//! on bad input.

// FFI bindings use non-Rust naming conventions
#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
// The library reports failures as `HmmerError`; it must not panic on any input.
// Only the CLI subcommand modules (`src/subcmd`) may still opt out.
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable,
        clippy::todo,
        clippy::unimplemented
    )
)]
// Ported C keeps C's shape so it can be checked line by line against the
// original (REFACTOR_PLAN.md: 1:1 provenance): its argument lists, index
// loops and literal constants (e.g. the Cephes polynomials) stay as in C.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::excessive_precision,
    clippy::explicit_counter_loop
)]

// Let the crate refer to itself by name, so the CLI subcommand modules (moved
// in from the binary) can keep using their existing `hmmer_pure_rs::` paths.
extern crate self as hmmer_pure_rs;

pub mod align;
pub mod alphabet;
pub mod bg;
pub mod builder;
pub mod calibrate;
pub mod domaindef;
pub mod dp;
pub mod dsqdata;
pub mod emit;
pub mod errors;
pub mod eweight;
pub mod fm_build;
pub mod fm_index;
pub(crate) mod fm_search;
pub mod hmm;
pub mod hmm_stats;
pub mod hmmdb;
pub mod hmmfile;
pub mod hmmfile_binary;
pub mod iterative;
pub mod logsum;
pub(crate) mod longtarget;
pub mod mask;
pub mod model_build;
pub mod msa;
pub mod nucleotide_search;
pub mod output;
pub mod pipeline;
pub mod pressed;
pub mod prior;
pub mod profile;
pub mod report;
pub mod scan;
pub mod search;
pub mod seqmodel;
pub mod sequence;
pub mod sequence_query;
pub mod simd;
pub mod simulate;
pub mod spensemble;
pub mod ssi;
pub mod stats;
#[cfg(feature = "cli")]
#[doc(hidden)]
pub mod subcmd;
pub mod tophits;
pub mod trace;
pub mod util;

// Re-export key types at crate root for convenience
pub use alphabet::Alphabet;
pub use bg::Bg;
pub use hmm::Hmm;
pub use hmmdb::HmmDatabase;
pub use iterative::{IterationState, IterativeSearch, IterativeSearchOptions, Round, RoundResults};
pub use model_build::{Architecture, BuildOptions, ModelBuilder};
pub use nucleotide_search::{
    FmDatabase, FmSeedOptions, NucleotideHit, NucleotideSearchOptions, NucleotideSearchResults,
    NucleotideSearchSession, NucleotideSearcher, Strand, Strands, WindowLayout,
};
pub use pipeline::Pipeline;
pub use profile::{Profile, SearchMode};
pub use scan::{
    NucleotideScanOptions, NucleotideScanResults, NucleotideScanner, ScanOptions, ScanResults,
    ScanStats, Scanner,
};
pub use search::{SearchOptions, SearchResults, SearchSession, SearchStats, Searcher, ShardHits};
pub use sequence::Sequence;
pub use sequence_query::{ScoreMatrixSource, SequenceModelBuilder, SequenceScoring};
pub use simd::oprofile::OProfile;
pub use tophits::TopHits;

// Compile the README's Rust examples as part of cargo test --doc.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_examples {}

// Core model and result types are shared across threads by the parallel
// search APIs; fail the build if any of them stops being Send + Sync.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Alphabet>();
    assert_send_sync::<Bg>();
    assert_send_sync::<Hmm>();
    assert_send_sync::<Profile>();
    assert_send_sync::<OProfile>();
    assert_send_sync::<Pipeline>();
    assert_send_sync::<TopHits>();
    assert_send_sync::<Sequence>();
    assert_send_sync::<msa::Msa>();
    assert_send_sync::<errors::HmmerError>();
    assert_send_sync::<NucleotideSearcher>();
    assert_send_sync::<NucleotideSearchResults>();
    assert_send_sync::<SearchResults>();
};
