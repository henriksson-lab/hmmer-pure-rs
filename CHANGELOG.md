# Changelog

## Unreleased

### Fixes

- **nhmmer on an FM-index database with more than one block** now reports
  what C reports. A sequence split across blocks was counted once per block,
  which inflated "Target sequences", the residues searched and every E-value.
  Hits in the second part of a split sequence had coordinates relative to the
  block and the block's length as the target length. The database size now
  comes from the index metadata (`char_count` and the last `target_id`), and
  hits get the sequence's own coordinates, id and length, as in C's
  `p7_Pipeline_LongTarget` and `assign_Lengths`. With `-Z`, the residues
  searched line shows the `-Z` size, as C's does for FM-index targets.
  Test: `tests/fmindex_parity.rs`.

### Documentation

- README: removed out-of-date gaps (makehmmerdb has written C's FM-index
  format for a while, and hmmalign, hmmsim, hmmpress and fresh model
  calibration match C); benchmarks moved to `BENCHMARKS.md`.

## 0.10.0 (2026-11-29)

Every `hmmer` command is now a library call that works on data in memory.
The CLI became an optional feature and the library no longer panics or exits
on bad input. Output stays byte-identical to C HMMER 3.4 except where noted
under "Behaviour changes" below; those are fixes towards C.

### Breaking changes

- **The CLI is the `cli` feature (on by default).** It holds `clap`,
  `socket2` and the `hmmer` binary. Library users can set
  `default-features = false`. The `subcmd` module exists only with `cli` and
  is no longer part of the documented API. `anyhow` is no longer a
  dependency.
- **Options structs are `#[non_exhaustive]`.** Start from `Default` (each
  equals its command's defaults) or a named constructor, then set fields:
  `let mut o = SearchOptions::default(); o.threads = 4;`.
- **Core data and result types are `#[non_exhaustive]`.** Their fields stay
  public for reading and writing, but they can no longer be built with struct
  literals outside the crate. This covers `Hmm`, `Hit`, `Domain`,
  `AliDisplay`, `TopHits`, `Pipeline`, `Profile`, `OProfile`, `Bg`,
  `Alphabet`, `Sequence`, `Msa` and its Stockholm variants, `Trace`,
  `ScoreMatrix`, `CalibrationConfig`, `TableTail` and the stats types. Use
  the constructors instead: `Sequence::from_text`, the new
  `Sequence::from_digital`, `Msa::from_rows`, `Default`.
- **`Searcher` owns its model.** The lifetime parameter is gone.
  `SearchSession::finish` returns `HmmerResult<SearchResults>`.
- **Missing model cutoffs are errors.**
  `Pipeline::new_model_thresholds` returns `HmmerError::MissingCutoff`. So do
  the searchers and scanners when `--cut_ga`-style cutoffs are requested and
  a model lacks them.
- **Cutoffs moved.** `StockholmMsa::cutoffs` became `Msa::cutoffs`.
- **More functions return errors.** Library functions that used to panic or
  exit on bad input now return `HmmerError`, which has new variants
  (`MissingCutoff`, `Unsupported`, `Range`, `Internal`, ...). These now
  return `HmmerResult`:
  - `Alphabet::new` (unknown alphabet) and `Alphabet::revcomp` (amino);
    `Alphabet::dna/rna/amino` stay infallible;
  - `profile::profile_config` and `Pipeline::run`/`run_cloned`;
  - `ProbMx::new`, `new_full`, `resize_parser` and `resize_full` (size
    overflow), plus new infallible `ProbMx::empty` and `empty_full`;
  - `included_alignment` on `TopHits` and the search results, now
    `HmmerResult<Option<Msa>>`;
  - `builder::tracealigned_post_msa_rows` and
    `seqmodel::build_single_seq_hmm`;
  - `FmIndex::build_sampled` and `build_sampled_with_rate`.

  `ScoreMatrix::blosum62()` and `dna1()` return
  `Result<_, ScoreMatrixError>`.
- **Low-level kernels check their arguments.** The generic DP routines
  validate lengths, residue codes, the profile's `m` against its tables and
  the matrix sizes once on entry, and return `HmmerResult` (inner loops are
  unchanged):
  - `g_msv`, `g_viterbi`, `g_forward`, `g_backward`, `g_hybrid`,
    `g_decoding`, `g_optimal_accuracy` return `HmmerResult<f32>`;
    `g_oa_trace` and `trace::g_trace` return `HmmerResult<Trace>`;
  - `null2_by_expectation` and `null2_by_trace` return
    `HmmerResult<Vec<f32>>`;
  - `OProfile::convert` returns `HmmerResult<OProfile>`;
  - `Gmx::new`, `grow_to`, `grow_to_zeroed` and the cell accessors
    (`mmx`, `set_mmx`, ...) are crate-private: use the new `Gmx::try_new`,
    `Gmx::try_grow_to`, and the checked getters `Gmx::cell` and
    `Gmx::special` (which return `Option<f32>`);
  - `Profile::tsc`, `set_tsc`, `msc` and `isc` are crate-private; read the
    public `tsc`/`rsc` tables instead.
  - new `Profile::try_new` returns `HmmerError::Range` for a node count
    whose tables cannot be allocated; `Profile::from_hmm` uses it.

  These became infallible: `vectorops::d_copy`, `f_copy`, `i_copy` and
  `i_reverse` copy only the shared prefix of mismatched slices;
  `MersenneTwister::roll` clamps `n` to `1..=u32::MAX` (`roll(0)` returns
  0); `sample_discrete` returns 0 for an empty slice; `null2_score` accepts
  any envelope.

  Internal helpers left the public API: `domain_decoding`,
  `domain_occupancy`, `OptAccTDelta`, `g_optimal_accuracy_with_deltas`,
  `get_postprob`, `g_stochastic_trace`, `stochastic_trace_pmx*`, the
  `ProbMx` cell accessors and row helpers, `resize_full_like`, the `p_*`
  decoding/null2 functions and `match_odds_from_rsc` in `simd::probmx`,
  `OProfile::get_fwd_emissions` and `update_fwd_emission_scores`, the safe
  helpers in `simd::ssv_longtarget` (`get_ssv_score_array`,
  `compute_prefix_suffix_lengths*`, `p7_pli_extend_and_merge_windows`,
  `split_long_windows`), `random::esl_rand64_deal`, and the modules
  `simd::{msv_filter, vit_filter, ssv_filter, optacc, fm_ssv, avx2_*,
  neon_*}`. The `unsafe` parsers in `simd::fwd_filter`, `simd::bck_filter`
  and `simd::ssv_longtarget::p7_ssv_filter_longtarget` stay public with
  documented preconditions.
- **Sequence file reading is a port of Easel's `esl_sqio`.**
  `sequence::SeqFile` reports failures as the new `HmmerError::SeqFile`
  variant (a `SeqFileError` with C's message, file, format and line) instead
  of `HmmerError::Format`/`Io`. `open_seq_file` and friends fail at open for a
  missing, empty or unrecognizable file. `SequenceFormat` is
  `#[non_exhaustive]` and gained `Daemon`, `Hmmpgmd`, `Ncbi`, `FmIndex` and
  `Alignment(MsaFormat)`; the `Stockholm` variant became
  `Alignment(MsaFormat::Stockholm)`. Records are parsed as Easel does: an
  EMBL ID line's name keeps a trailing newline when nothing follows it, the
  GenBank description is the DEFINITION line only and the accession comes
  from VERSION, zero-length EMBL/GenBank/alignment records are allowed, and
  lines have no length limit.
- **Report writers return `io::Result`.** They no longer panic on write
  errors.
- **New option fields.** `NucleotideSearchOptions` has new fields
  (`window_layout`, `fm_seeds`, `batch_residues`, ...). `BuildOptions` and
  `SequenceScoring` gained `background`.

### New: one library API per command

| Command | API |
|---|---|
| hmmsearch | `Searcher`, `SearchOptions`, `SearchResults` (report, `--tblout`, `--domtblout`, `--pfamtblout`, `-A`) |
| phmmer | `Searcher::for_sequence`, `SequenceModelBuilder`, `SequenceScoring` |
| jackhmmer | `IterativeSearch`, `Round`, `RoundResults` |
| nhmmer | `NucleotideSearcher` (`search`, `begin_search`, `search_fm`), `FmDatabase` (`open`, `from_bytes`, `detect`) |
| hmmscan / nhmmscan | `Scanner`, `NucleotideScanner` over an `HmmDatabase` |
| hmmpress | `HmmDatabase::{press, write_pressed, read_pressed, read_pressed_from, from_pressed_parts}` |
| makehmmerdb | `fm_build::{build_fm_database, PreparedFmDatabase}` |
| hmmbuild | `ModelBuilder`, `BuildOptions`, `Architecture` |
| hmmalign | `align::{align_sequences, align_sequences_with_mapali}` |
| hmmemit | `emit::{Emitter, consensus, fancy_consensus}` |
| hmmsim | `simulate::simulate` |
| alimask | `mask::{model_columns, range_mask, ...}` |
| hmmfetch / hmmconvert / hmmstat / hmmlogo | `hmmdb::{find_hmm, find_hmms, HmmIndex}`, `hmmfile::write_hmms`, `hmm_stats::{hmm_stats, logo_data}` |

Also new:

- **Sharded search.** `Searcher::search_shard`, `Scanner::scan_shard`,
  `ShardHits` and `Scanner::set_pipeline_options` (hmmpgmd's workers use
  them).
- **Alphabet guessing, as Easel does it.**
  `msa::guess_alignment_file_alphabet` covers every alignment format.
  `sequence::guess_sequence_file_alphabet` handles sequence files, and
  `Msa::guess_alphabet` a parsed alignment.
- **Smaller additions:** `Sequence::residue_text`, a CLUSTAL-like reader,
  `WindowLayout`, and the `report` module (`ReportOptions`,
  `write_table_footer`, ...).
- **Examples.** There is one runnable example per command in `examples/`.
- **Threads.** Searchers and scanners take a `threads` option. Results do
  not depend on the thread count.
- **`sequence::SeqFile::open`/`open_digital`** open a sequence file as
  Easel's `esl_sqfile_Open`/`OpenDigital` do; `guess_alphabet`,
  `set_digital`, `format`, `is_rewindable`, `with_window_reads` and
  `set_alphabet_text_validated` follow Easel. `SeqFileError` carries
  `kind`, `message` (C's `esl_sqfile_GetErrorBuf` text), `file`, `format`,
  `line`, `message_bytes()`, `report()` and `exit_status()`.
  `SequenceFormat::description`/`is_alignment`/`msa_format` and
  `fm_build::PreparedFmDatabase::from_seq_file` are new.
- **`msa::MsaFile`** opens an alignment file as Easel's `esl_msafile_Open`
  does: it guesses the format (`esl_msafile_GuessFileFormat`) and the
  alphabet when they are not given, and reads one alignment at a time with
  C's readers' validation. Failures are the new `HmmerError::MsaFile`
  variant, an `MsaFileError` with C's message, file, format and line, its
  report text and Easel's exit status. `MsaFormat::description` gives
  Easel's format names.

### Behaviour changes (C-parity fixes)

**Sequence file input (all programs)**

- **Sequence files are read as Easel reads them.** The new
  `sequence::SeqFile` ports `esl_sqfile_Open` and the `esl_sqio_ascii`
  readers: the format is guessed from a `.fa`/`.gb` suffix or the first
  nonblank line, otherwise the file is opened as an alignment; every parse
  error has C's message and line (`Line 2: illegal character 1`), including
  non-ASCII characters and `~`/`.`/`_` handling; DAEMON, hmmpgmd and all
  alignment formats can be read as sequences; `.gz` files are decompressed.
  A truncated EMBL/GenBank record (no `//`) used to be accepted and searched;
  it now fails with "Unexpected EOF; file truncated?" as in C.
- **Each program reports open, read and empty failures as C does**
  (hmmsearch, phmmer, jackhmmer, hmmscan, nhmmscan, hmmalign, nhmmer,
  makehmmerdb and hmmpgmd's `--seqdb` loading): C's message ("Failed to
  open sequence file %s for reading", "Target sequence database file %s is
  empty or misformatted", "Parse failed (sequence file %s):", ...), on the
  same stream, after the same stdout (files are opened before the header,
  as in C), with exit status 1. A file with no sequences is searched as an
  empty database instead of failing with "no sequences found"; zero-target
  statistics print C's `-nan`. `--tformat`/`--qformat`/`--informat` accept
  every Easel format name and reject unknown ones with C's message. A
  target on stdin fails only when a second query needs it again ("isn't
  rewindable"), after the first query's output, as in C.
- **nhmmer query detection is a port of nhmmer.c.** HMM, then (except from
  stdin) an alignment through `msa::MsaFile`, then sequences; aligned FASTA
  of several sequences is ambiguous; `--qformat` and `--qsingle_seqs` as in
  C, with C's messages and statuses ("Error reading msa from the
  Stockholm-formatted file %s (26)", "Unable to guess alphabet for the
  query file %s", ...). Queries are read one at a time, so a bad later
  query fails after the earlier queries' output, as in C. The target is
  opened once, its alphabet guessed and checked as C does, and an FM index
  is tried only when the file is not a sequence file.
- **makehmmerdb prints C's header on stdout** and reads any sequence format.
- **hmmscan printed one blank line too few** after "[No targets detected
  that satisfy reporting thresholds]".

**All text output**

- **Byte-width columns.** Names, accessions and descriptions are padded and
  cut by bytes, as C's `printf` does, not by characters. Non-ASCII (UTF-8)
  names now line up exactly as in C in reports, `--tblout`, `--domtblout`,
  `--pfamtblout`, `--dfamtblout`, alignment blocks, `-A` and `hmmalign`
  alignments, `hmmstat`, the `hmmbuild` summary and `hmmsim`. Where C cuts a
  description inside a multibyte character, the same partial bytes are
  written. New helpers `output::pad_left`, `output::pad_right`,
  `output::truncate_bytes` and `output::write_pad_truncated` do this.
- **Long descriptions are cut like C** on the `>>` lines of hmmscan and
  nhmmscan and in the nhmmer and nhmmscan hit lists (they were printed
  whole). nhmmscan's hit list now sizes its name and position columns as C
  does instead of using fixed widths.

**nhmmer**

- **Long-target windows.** nhmmer now reads long targets in C's windows:
  packed blocks with worker threads, and per-sequence windows under
  `--cpu 0`. Reports, filter statistics included, now match C in both
  modes; the residue counts in the statistics used to differ slightly. The
  windows are searched in parallel and FASTA targets are streamed.
- **Query-model fixes.**
  - `--seed` no longer changes the calibration of a query built from an
    alignment.
  - `--dna`/`--rna` on an alignment query builds in that alphabet instead
    of failing.
  - `--singlemx` on a one-sequence alignment names the model after the
    sequence.
- **Option header.** It follows C's order and only lists options set to a
  non-default value.

**hmmbuild and alimask**

- **Alphabet guessing.** They guess the alphabet from the file text with
  each format's Easel scanner. A file that can't be guessed fails with C's
  message and exit status 26 (alimask: even when the alphabet isn't needed,
  as in C).
- **Alignment naming.**
  - An unnamed alignment is named after its file.
  - `-n` renames the `-O` alignment too.
  - `--singlemx` builds alignments of more than one sequence normally.
- **Readers.**
  - The PSI-BLAST reader handles multi-block files.
  - CLUSTAL-like files (MUSCLE, MAFFT) are read.
  - The SELEX reader is a port of Easel's: column layout, spaces as gaps,
    and `#=RF`/`#=CS` annotation.
- **No consensus columns.** An alignment without consensus columns fails
  with C's "has no consensus columns ... can't build a model" error instead
  of producing an empty one-node model.
- **Alignment input as in Easel.** hmmbuild, alimask and `hmmalign --mapali`
  read alignments through `msa::MsaFile`:
  - Without `--informat` the format is guessed, so aligned FASTA, Clustal,
    SELEX, PHYLIP and other files work as in C (they failed with "Expected
    Stockholm header"). alimask accepts every input format.
  - Malformed input fails with C's "Alignment input parse error" report
    (message, format, file, line) and Easel's exit status: 7 for a parse
    error, 25 when the format can't be guessed, 6 for a missing file, 3 for
    an empty alignment file (alimask, `--mapali`).
  - The checks are C's: hmmbuild now rejects a `#=GR` line of the wrong
    length, alimask an invalid residue and an empty file.
  - hmmbuild reads, builds and reports one alignment at a time, so a bad
    later alignment fails after the earlier models are written, as in C's
    serial loop; a file with no alignment ends normally. An unnamed
    non-Stockholm alignment from stdin fails with C's "Failed to set model
    name" (it was named `alignment`).
  - The hmmbuild table shows the alignment's description as C does; a
    one-value `#=GF GA/TC/NC` leaves the second model cutoff unset
    (`-99999.00`) instead of copying the first; `#=GF NC undefined` is
    ignored.
  - alimask's missing-range message is C's.
- **Reversed ranges.** `mask::range_mask` and
  `mask::model_ranges_to_alignment` reject a range whose start is after its
  end with alimask's message instead of panicking.

**hmmalign**

- An asserted alphabet that differs from the model's is an error, as in C.
- `--mapali` reads the alignment before the sequence file, guessing its
  format, and reports a checksum mismatch with the file name, as C does.
- An empty sequence aligns as an all-gap row, as in C, instead of crashing.

**makehmmerdb databases**

- nhmmer reads FM databases built with any `--bin_length`. The reader
  assumed the default of 256: `--bin_length 4096` panicked, and 32 or 128
  silently found no hits.

**No panics on bad input**

A fuzzing audit fed truncated and mutated files to every reader and
degenerate data to every API. These now return `HmmerError` (or, in the
CLI, print an error and exit) where they used to panic, loop forever or
allocate from an unchecked size:

- Stockholm files with ragged rows or annotation lines of the wrong length,
  PHYLIP headers with huge counts, UniProt `AC` lines, corrupt dsqdata
  packets, and `Alphabet::revcomp`/`textize` on short buffers.
- HMM, pressed and SSI files whose header sizes are not backed by data.
  Tables now grow as data arrives. The writers reject models whose fields
  disagree with their size.
- Damaged makehmmerdb databases.
- Alignments whose rows don't match their declared shape, all-gap or empty
  alignments, zero-length queries, and models that are inconsistent or have
  no positions, in the builder, hmmalign, hmmemit (an inescapable insert
  state looped forever), hmmstat, hmmlogo and hmmsim. There is a new
  `CalibrationConfig::validate`.
- `Pipeline::run`, `profile_config` and the searchers and scanners when the
  model, profile, background and target disagree in size or alphabet,
  residue codes are out of range, or tables are short. Hits with NaN scores
  sort last instead of breaking the sort. Alignment output handles
  non-ASCII model annotation and short rows.
- In the CLI: failed writes (full disk, closed pipe) and zero-length queries
  to phmmer or jackhmmer, which are skipped as in C. hmmpgmd answers
  malformed requests with an error instead of dropping the connection,
  checks the query on the master, caps request size, and keeps a worker
  that reports a search error.

**Sequences with gap and missing-data characters**

- Targets and queries containing `.`, `_` or `~` are searched, as in C
  (the profile scores those positions -inf). They used to fail with
  "invalid digital residue code".
- hmmalign keeps a `~` in an insert column instead of treating it as a gap.

**hmmpgmd**

- A `--seqdb` database must start with the `#` header line of the hmmpgmd
  format, as in C; a plain FASTA file fails with status 7.

**Command line**

- Long options can be abbreviated to any unambiguous prefix, as Easel
  allows (`--domtbl` for `--domtblout`). An ambiguous prefix fails with C's
  message and exit status 1.
- The search programs print their option header in C's order and only for
  options set to a non-default value. jackhmmer lists `--chkhmm`/`--chkali`.
- nhmmscan's report prints the query's accession and description, and a
  blank line before the no-hits notice, as C does.

**phmmer and jackhmmer**

- A query containing `*` (such as a translated sequence ending in a stop
  codon) or made only of `X` is searched as in C. The model checks used to
  reject the all-zero emission row and the `-inf` Forward location parameter
  that C produces for them.
- jackhmmer's header lists `-N` only when it is set to a value other than
  the default, as in C.

**hmmpgmd**

- Workers give each model C's bias-filter background.
- Scan hits carry the model's accession and description.
- **Replies are C's, byte for byte** (apart from the timings), whichever
  of C and Rust runs the master and the workers. The master used to send
  every hit unthresholded, with zero filter counts, and so reported none:
  - Like C's `forward_results`, the master sorts the merged hits and applies
    the request's thresholds with the search space the workers report, then
    sends the reported and included counts and flags (in C's bit values).
  - Workers send C's statistics (filter counts, `Z`, `domZ`), keep only the
    hits C's pipeline keeps, and send hits as C does: sort key `-lnP`, no
    window or sequence index, domain bias in nats.
  - The master splits a search over its workers as C does, always with the
    binary `HMMD_SEARCH_CMD` and C's `hmmpgmd <options>` line; the ASCII
    worker requests and the overlapping-range merging are gone.
  - A failed worker's share is retried once on the others, as in C.
- **The sequence database is cached as C does**: sequences are named
  `000000001`, ... and keep the description after the database key word;
  `--seqdb N` searches the sequences with a `1` at place N of the key, and
  the search order is C's shuffle. HMM databases name models `000000001`,
  ... too.
- The master may cache both a `--seqdb` and an `--hmmdb`. A worker gets its
  databases from the master's `HMMD_CMD_INIT` only (checked as C checks
  them); `--seqdb`/`--hmmdb` with `--worker` are rejected, as in C.
- Requests take C's `-Z`, `--domZ`, `--seed`, `--popen`, `--pextend`,
  `--mx`, `--mxfile` and `--EmL` ... `--Eft` options.
- Error replies carry C's status codes and end with a NUL, as C sends them.
- Rust extensions, kept: with no worker connected (or when the workers fail)
  the master searches by itself, giving the same reply as one Rust worker
  with the default 2 threads; and a bare sequence line is answered with a
  plain-text `HITS <n>` list of the reported targets.

**Model calibration (phmmer, jackhmmer, hmmbuild, hmmpgmd)**

- The Forward tail parameter `tau` matches C's to the last bit: the fit uses
  `lambda` in double precision and the length model C's `p7_Tau` sets.
  It could differ in the last bit of the stored `float`.

**Domains with `--nonull2`**

- A protein domain keeps its null2 correction (`domcorrection`), as in C;
  only the score leaves it out.

## 0.9.0 (2026-11-15)

Checked constructors, reusable batch searches and streaming sessions, with
expanded public API documentation.
