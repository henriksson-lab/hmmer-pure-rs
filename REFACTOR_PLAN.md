# High-level API refactor plan

Status: planned (2026-11-28). Line numbers below are from that date and will
drift; search by function name.

## Goal

Everything a CLI subcommand can do must be reachable from Rust through a
convenient, documented API, with all inputs and outputs in memory. Nothing
should need to touch disk. Each subcommand gets an example in `examples/`
showing the equivalent library use.

The CLI becomes a thin layer: parse arguments → options struct → call the
API → write output. CLI output must stay byte-identical to today (C parity).

## Why a refactor

C HMMER keeps its drivers small because the work lives in library files:
`p7_pipeline.c` (including `p7_Pipeline_LongTarget`), `p7_tophits.c` (all
report/table writers), `p7_builder.c`. The Rust port moved much of that into
the subcommand files:

| Command | Rust `run()` lines | C `serial_master` lines |
|---|---|---|
| nhmmer | 1286 | 826 |
| hmmsearch | 1004 | 285 |
| jackhmmer | 865 | 365 |
| phmmer | 760 | 314 |
| hmmbuild | 670 | 169 (`usual_master`) |
| nhmmscan | 493 | 301 |
| hmmscan | 361 | 232 |

Consequences:
- **Long-target code in a CLI file.** The long-target pipeline (`p7_pipeline_longtarget`, about 550 lines) and the FM-index seeding live in `src/subcmd/nhmmer.rs`. `NucleotideSearcher` has to call into the CLI module.
- **Scattered output writers.** tblout/domtblout/pfamtblout are in `subcmd/hmmsearch.rs`, and the nhmmer tables are `pub(crate)` in `nhmmer.rs`. Pipeline-stats and option-header writers are duplicated per command. hmmsearch's main text report is an inline copy (`run()` ≈ :869–1102). Writers `.unwrap()` I/O errors.
- **Duplicated pipeline setup.** Options → `Pipeline` setup is repeated in every `run()`. The most complete version is in hmmpgmd (`configure_hmmpgmd_pipeline`).
- **Unrecoverable failures.** About 233 `process::exit` calls in `subcmd`, plus about 40 `unwrap`/`expect`/`panic!` calls in library modules.

## Principles

1. **No behaviour change in the CLI.** Each step is checked with the existing C-parity tests and goldens. The current output is the specification.
2. **One command at a time.** Each command is moved, made thin, tested and committed before the next one starts. Never leave two diverging copies of the logic.
3. **Fix the structure properly now; no compatibility shims.** This is the moment to pay down technical debt, before the release.
   - Break and rename public APIs where that gives a cleaner design.
   - Replace argument lists such as `search_sequence`'s 22 parameters with config structs.
   - Merge duplicated code instead of moving each copy.
   - Delete old entry points instead of keeping deprecated wrappers. There are no external users of the current API to protect yet.
   - What must not change is CLI output (principle 1) and numerical results.
4. **Keep 1:1 C provenance for ported internals.** Private functions that port a C function keep a recognisable 1:1 correspondence, so any piece of the translation can be traced back to the C it came from and re-checked against it. Rules:
   - **One-to-one functions.** A function that ports a C function stays a single function with the same control flow. Restructuring, such as splitting, merging or moving work between functions, happens in the high-level and driver layers, not inside ported kernels. If a ported function must be split, each part names the C function and the section it covers.
   - **Names.** Keep the C-derived name, or a mechanical snake_case of it (`p7_Pipeline_LongTarget` → `p7_pipeline_longtarget`, `p7_GForward` → `g_forward`). Public high-level types get idiomatic Rust names (`Scanner`, `build_hmm`), and those wrap the C-named internals.
   - **Provenance comment.** Every ported function's doc comment starts with one line in a fixed, greppable form:
     `/// C: p7_Pipeline_LongTarget (hmmer/src/p7_pipeline.c)`
     - Partial ports say so: `/// C: part of serial_master (hmmer/src/hmmsearch.c), threshold setup`.
     - Code with no C counterpart says `/// C: none (Rust-only)`.
     - Existing "Mirrors C `X` (`file:line`)" comments are converted to this form. Drop the line numbers, which drift, but keep the inline comments that cite C lines for specific parity decisions.
   - **Mapping file.** Keep `ccc_mapping.toml` (used by code-complexity-comparator) up to date. Every rename or move of a mapped function updates its entry in the same commit, and new ported functions whose names don't normalise automatically get an entry.
   - **Check.** A small script (CI) verifies that every `rust` name in `ccc_mapping.toml` still exists, and that every function in the kernel/library modules has a `/// C:` line.
   - **Commit hygiene.** A move and a behaviour change are never in the same commit; the move commit must diff as a move.
5. **Errors, not exits or panics.**
   - **No panics through the public API.** No input, file contents or option value may make a public library function panic or abort. Failures come back as a suitable `HmmerError` variant, and the caller decides what to do.
   - **Only the CLI exits.** It prints the error and exits with C's message and exit code.
   - **What counts as a panic:** `unwrap`/`expect`/`panic!`/`unreachable!`/`assert!`, plus implicit panics from slice indexing, integer overflow, failed `as`/`try_into` conversions, and division by zero.
   - **Writers return errors.** A write failure is returned as an error, never unwrapped.

   See "Error handling" below.
6. **In memory first.** Every API takes data (`&[Hmm]`, `&Msa`, `&[Sequence]`, `&[u8]`, `impl Read`) and writes to `impl Write`. Path-based helpers are thin conveniences on top.
7. **API style follows `Searcher`/`NucleotideSearcher`.**
   - Options structs implement `Default` with the CLI defaults, plus `validate()`.
   - Prepared state is reused, and parallelism is internal, controlled by a `threads` option.
   - Results are opaque types with accessors.
   - Reading a sequence file must not require `Sequence::reuse()`.
8. **Every subcommand gets an example** (`examples/<cmd>.rs`) that mirrors what the thin `run()` does, using in-memory input where natural.
9. **Defaults match the CLI.** Each options struct's `Default` equals that command's CLI defaults (e.g. nhmmer F2 = 3e-3, not hmmsearch's 1e-3; hmmemit seed 0, others 42), so that API and CLI results never differ by surprise.
   - Where commands differ, give per-command constructors, e.g. `PipelineOptions::hmmsearch()` and `::nhmmer()`.
   - Test it: for every command, the options built from an empty CLI argument list must equal `Options::default()`.
10. **In memory by default, streaming where C streams.** In-memory inputs are acceptable for the API. But where the C program streams an input that can be large, the API must stream it too: the input could take a large share of the run time to load, or simply not fit in memory (UniProt targets, genomes). Design rule:
   - the streaming form is the core API (session/`add`, or `impl IntoIterator`/`impl Read`);
   - the in-memory form is a convenience on top (iterate a `Vec`, wrap `&[u8]`).

   See "Streaming requirements" below.
11. **The CLI is an optional Cargo feature.** `cli` is on by default, so `cargo install` still gives the binary. Library users can depend on the crate with `default-features = false` and get no clap, socket2 or CLI code.

## Target layout

```
src/
  pipeline.rs            + PipelineOptions (thresholds, cutoffs, F1-3, bias, null2, Z/domZ, seed)
  longtarget.rs          NEW: p7_pipeline_longtarget + window helpers (from subcmd/nhmmer.rs)
  fm_search.rs           NEW: FM database parse + seeding (from subcmd/nhmmer.rs)
  report/                NEW: all text/table writers (from subcmd/*)
    mod.rs               ReportOptions { acc, noali, textw, program, cmdline, date, cwd }
    search.rs            text report, tblout, domtblout, pfamtblout, -A
    nucleotide.rs        nhmmer/nhmmscan tblout, dfamtblout, aliscoresout
    scan.rs              hmmscan/nhmmscan text report
    stats.rs             pipeline statistics block
  msa.rs                 + Msa::from_rows, write_msa(msa, MsaFormat, w), Stockholm/Pfam/A2M writers
  search.rs              Searcher (extended options, threads, report methods)
  nucleotide_search.rs   NucleotideSearcher (extended options, FM targets)
  scan.rs                NEW: HmmDatabase, Scanner, NucleotideScanner
  iterative.rs           NEW: IterativeSearch (jackhmmer)
  build.rs               NEW: build_hmm, BuildOptions, SequenceQuery (phmmer/jackhmmer round 1)
  align.rs               NEW: align, AlignOptions
  emit.rs                NEW: emit, consensus
  simulate.rs            NEW: simulate (hmmsim)
  mask.rs                NEW: alimask
  hmmdb.rs               NEW: press / read_pressed / fetch / index / convert helpers
  fmdb.rs                NEW: makehmmerdb build to Vec<u8>, FmDatabase::from_bytes
  stats.rs               NEW: hmm_stats (hmmstat), logo_heights (hmmlogo)
  subcmd/                thin CLI wrappers only
```

The file names are suggestions. Splitting large new modules is fine.

## Streaming requirements

Which inputs the API must accept incrementally. "C streams" means the C
program reads that input record by record (or block by block) rather than
loading it whole. Before finalising each API, measure: if loading or parsing
an input is a significant fraction of the total run time on realistic data,
streaming it and overlapping it with compute is required, even where the
table says "in memory".

| Command | Input | C | API requirement |
|---|---|---|---|
| hmmsearch, phmmer, jackhmmer | target sequence DB | streams (block reader) | **stream**: session `add` / iterator of `Sequence` (already the `Searcher` design) |
| hmmsearch | query HMMs | streams, one at a time | reuse `Searcher` per query; caller iterates |
| nhmmer | target sequences | streams in windows (`esl_sqio_ReadWindow`, overlapping blocks) | **stream** per sequence now (`NucleotideSearcher::add`). The Rust CLI loads the whole DB today, a known memory gap for very large genomes. Windowed reading of a single huge sequence is a later item. |
| nhmmer | FM-index DB | mmap | `FmDatabase::from_bytes` plus a path/mmap constructor; no copy for mmap |
| hmmscan, nhmmscan | query sequences | streams | **stream**: `scan(&Sequence)` per query |
| hmmscan, nhmmscan | pressed HMM DB | streams models per query from `.h3f/.h3p` | in memory (`HmmDatabase` holds all profiles, as the Rust CLI already does); optional mmap/lazy loading later if Pfam-size memory is a problem |
| hmmbuild | MSAs | streams, one MSA at a time | **stream**: build per `Msa`; the caller iterates an MSA reader |
| hmmalign | target sequences | reads all (needs all to make one MSA) | in memory |
| hmmpress, hmmconvert, hmmfetch, hmmstat | HMM file | streams, model by model | iterator over HMMs from `impl Read` (`HmmReader`), so a Pfam-size file never has to be held whole |
| makehmmerdb | sequences | streams in blocks | stream sequences in; output to `impl Write` |
| hmmemit, hmmsim | HMM | small | in memory |
| hmmpgmd | DB | loads all (daemon cache) | in memory |

Readers needed for this:
- **`HmmReader<R: Read>`:** an iterator over HMMs, with format and gzip auto-detection.
- **MSA readers:** an iterator for each format.
- **Sequence readers:** `SeqFile` already streams.

Writers stream to `impl Write`.

## Error handling

Requirement: the library never panics on any input. Every failure is returned
as an error the caller can match on.

**Baseline (2026-11-28).** Library code, excluding `subcmd/`, `main.rs` and
`#[cfg(test)]` sections, has 68 explicit panic sites in 20 files:
- `.unwrap()` 28, `.expect(` 27, `unreachable!` 7, `panic!` 5, `assert!` 1.
- Worst offenders:
  - `simd/probmx.rs` (13 `expect`s on size overflow);
  - `tophits.rs` (9 `unwrap`s on writes, plus 1 `panic!` and 1 `unreachable!`);
  - `domaindef.rs` (5 `unwrap`s, 2 `unreachable!`);
  - `fm_index.rs` (6);
  - `util/scorematrix.rs` (4);
  - `trace.rs`, `msa.rs`, `dp/generic_stotrace.rs` (3 each);
  - `simd/fm_ssv.rs` (3);
  - `alphabet.rs`, `seqmodel.rs`, `builder.rs` (2 each).

Implicit panics (indexing, overflow, conversions) are not counted and are
likely more numerous.

### Error type
- [ ] **Variants a caller can act on.** Review `HmmerError` (`src/errors.rs`) for variants a caller can tell apart:
  - `Io`
  - `Format` (malformed file or bytes, with record/line context where known)
  - `InvalidArg` (bad options)
  - `Alphabet` (wrong or unknown alphabet, or illegal residue)
  - `NotCalibrated`
  - `MissingCutoff`
  - `Range` (sizes or lengths too large)
  - `NotFound` (key lookup)
  - `Unsupported` (e.g. SIMD unavailable)
  - `Internal` (a broken invariant, reported instead of panicking)
- [ ] **Mark `HmmerError` `#[non_exhaustive]`** so variants can be added later.
- [ ] **Replace `Result<_, String>` in public APIs with `HmmerResult`.** Known cases:
  - `calibrate`, `calibrate_with_config`;
  - `build_hmm_from_msa*`;
  - `Pipeline::new_model_thresholds`;
  - `FmIndex::open`;
  - the nhmmer `search_sequence` family.
- [ ] **Map errors to C's messages in the CLI.** The CLI converts `HmmerError` to the exact C stderr message and exit code, so CLI parity is unaffected.

### Removing panics
- [ ] **Explicit sites.** Each of the 68 becomes one of:
  - a returned error, the usual case;
  - a construction that cannot fail (e.g. a checked size computed once at a validated boundary and carried in the type);
  - in hot SIMD/DP kernels where the invariant is guaranteed by validated inputs, a `debug_assert!` plus a code path that cannot panic in release (`get()` with an error return, or saturating/checked arithmetic).
- [ ] **Validate at the API boundary** so kernels can rely on invariants:
  - model/target alphabet match;
  - sentinels and lengths (as `validate_target` does);
  - model sizes and length limits (`i32` lengths);
  - calibrated parameters;
  - option ranges.
- [ ] **Parsers return errors.** Every reader of external bytes (HMM text/binary, pressed files, SSI, FM index/makehmmerdb streams, all MSA and sequence formats, score matrices) returns `Format`/`Range` errors on malformed, truncated or oversized input, never panicking or allocating unboundedly.
- [ ] **Writers propagate I/O errors** (`tophits.rs` printer, all report writers).
- [ ] **`Alphabet::new(Unknown)` returns an error,** not a panic. Also check `revcomp` on alphabets without a complement.

### Enforcement
- [ ] **Clippy lints in library code** (in `lib.rs`, with `subcmd` and tests exempted via `#[allow]`):
  `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable, clippy::todo, clippy::unimplemented)]`.
  - Track `clippy::indexing_slicing` and `clippy::arithmetic_side_effects` as warnings on the parsers and public-API modules first; they are too noisy for kernels on day one.
  - Any remaining `#[allow]` needs a comment proving why the panic is impossible.
- [ ] **Fuzzing.** Add `cargo-fuzz` targets for every byte parser: HMM ASCII/binary, pressed records, SSI, makehmmerdb stream, Stockholm and the other MSA formats, FASTA/GenBank/EMBL/UniProt, and score matrices. Run them in CI for a short time and locally for longer.
- [ ] **Error-path tests.** One test per error variant through the high-level API, e.g.:
  - truncated HMM;
  - protein model given to `NucleotideSearcher`;
  - uncalibrated model;
  - missing GA cutoff;
  - illegal residue;
  - invalid options;
  - full output buffer (a writer that fails).
- [ ] **Panic profile.** The release profile uses `panic = "abort"`. That applies only to this crate's own binary, not to library users, who must still never see a panic.

## Phase 0: decisions and groundwork

Decisions (see "Open decisions" at the end). Proceed with the recommended
default unless told otherwise.

Groundwork tasks:
- [ ] **Thread-safety check.** Add compile-time `Send + Sync` assertions for `Hmm`, `Profile`, `OProfile`, `Bg`, `Pipeline` and `TopHits`.
- [ ] **logsum table.** `p7_flogsum` must not silently read an uninitialised table. Make initialisation automatic (e.g. a `Once` inside the accessor) or make every public entry point call it.
- [ ] **FTZ/DAZ documentation.** Document that the APIs set FTZ/DAZ on the calling and worker threads.
- [ ] **Provenance groundwork.** Write the provenance check script (all `ccc_mapping.toml` rust names exist; library functions carry a `/// C:` line), report-only at first. Convert existing "Mirrors C ..." comments to the `/// C:` form as each module is touched.
- [ ] **Error groundwork.** Revise the error type and switch on the clippy panic lints with the current sites temporarily allowed, so no new panics get in; see "Error handling".
- [ ] **Remove the existing panic sites module by module** while each area is refactored. All must be gone before the release.
- [ ] **Debug hooks.** Remove the `NHMMER_DEBUG_IN` env hooks (`domaindef.rs:1808, 2495`) or put them behind a cfg.
- [x] **Parity question 1: `Searcher` profile setup.** Resolved 2026-11-28: on 10 Pfam models × 2,000 human Swiss-Prot sequences (3,619 hits), `Searcher` reports exactly the same hits, order, scores, biases and E-values as `hmmsearch`. The per-target length reconfiguration makes the initial L irrelevant; no change needed.
  Original question: `Searcher` builds its profile with `Profile::from_hmm(.., L=0, ..)` and derives a missing composition. hmmsearch uses `profile_config(.., 100, ..)` and `hmm.compo`. Verify that the results are identical; if not, align `Searcher` to the CLI.
- [x] **Parity question 2: hmmbuild gap options.** Resolved 2026-11-28: C does not recalibrate after applying them; Rust did. Fixed, with tests (TODO.md).
  Original question: hmmbuild applies `--popen/--pextend` without `--singlemx` (`apply_fixed_gap_params`, about :944). Check this against C before extracting.

## Phase 1: library layer (mirrors C's library files)

### 1a. `PipelineOptions` — done 2026-11-28
- [x] **Define the struct.** One struct covering every pipeline option used by any command:
  - reporting and inclusion thresholds as `Threshold::{Evalue(f64), Bits(f64)}`, for both sequences and domains;
  - `cutoff: Option<BitCutoff>`;
  - `f1/f2/f3`, `max`, `bias_filter`, `null2`;
  - `z/domz`, `seed`;
  - `alignment_display`;
  - `long_target`, `b1/b2/b3`.
- [x] **Single constructor.** `Pipeline::from_options(&opts, long_target)` (1:1 port of the configuration part of `p7_pipeline_Create`) plus `Pipeline::worker()` for per-thread copies; replaces:
  - `configure_thresholds` / `configure_acceleration` in hmmscan;
  - phmmer `configure_thresholds` / `configure_search_spaces`;
  - jackhmmer `configure_pipeline`;
  - the hmmsearch inline setup (≈ :481-547);
  - nhmmer's inline setup;
  - hmmpgmd `configure_hmmpgmd_pipeline`.
- [ ] **Cutoff errors.** A missing GA/TC/NC cutoff returns `Err` before any search, never a silent skip. (CLI behaviour unchanged so far; do this when `new_model_thresholds` moves to `HmmerError::MissingCutoff`.)
- [x] **Command defaults** live as constructors (each CLI tested to produce exactly its constructor's value with no options; this caught jackhmmer's 0.001 inclusion thresholds), e.g. `PipelineOptions::hmmsearch()` and `::nhmmer_fasta()` (F2 = 3e-3, F3 = 3e-5, F1 = 0.02) and `::nhmmer_fm()` (F1 = 0.03).
- [x] **Parity quirks to preserve:**
  - nhmmscan `--max` sets F1 = 0.3 (`from_options(.., long_target = true)`, as C);
  - nhmmer resets F1 to its method default after creation, also under `--max` (nhmmer.c:1020);
  - phmmer's hidden `--cut_*` behaviour (`from_options` sets the four bit thresholds to 0.0, as C).

### 1b. Long-target pipeline and FM seeding out of `subcmd/nhmmer.rs` — moves done 2026-11-28
- [x] **Move the long-target pipeline** into `src/longtarget.rs`:
  - `p7_pipeline_longtarget`, `search_sequence`, `NhmmerThresholdConfig`, `NhmmerBiasWindowLengths`, `NhmmerCandidateWindow`;
  - `nhmmer_max_length` and `c_style_blocked_msv_residue_count`;
  - the crick coordinate flip (shared by nhmmer, nhmmscan and `NucleotideSearcher`; nhmmscan has `convert_crick_hits_to_forward`).
- [x] **Bundle the arguments.** `search_sequence` / `p7_pipeline_longtarget` take `LongTargetModel`, `LongTargetConfig` (built by `LongTargetConfig::from_pipeline`) and `LongTargetCounters`. The crick flip is one shared `complement_hits_to_forward`.
- [x] **Move the FM code** into `src/fm_search.rs` (the FM unit tests still live in `subcmd/nhmmer.rs`; move them with the `FmDatabase` work):
  - `NhmmerTargetDb`, `NhmmerFmIndexRecord`, `NhmmerFmSequenceMeta`, `NhmmerSearchFmContext`, `NhmmerFmSeedConfig`;
  - `parse_makehmmerdb_target_database`, `precompute_c_faithful_fm_windows`, `fm_seed_candidate_windows_with_config` and their helpers.
- [ ] **In-memory FM storage.** Add a `Vec`/owned-bytes variant to `MmapStorage` (or confirm the existing `mapped = None` path copies), so an `FmDatabase` can come from `&[u8]`.
- [ ] **Optional speed-up.** Avoid the per-strand `OProfile` clone in `p7_pipeline_longtarget` (`om_ssv`) when the profile is already configured for `max_length`. This must leave results identical.

### 1c. `report` module
- [ ] **Move all writers here, generic over `W: Write` and returning `io::Result<()>`:**
  - from hmmsearch: `write_tblout`, `write_domtblout`, `write_pfamtblout(_with_pipeline)`, `write_standard_stdout_tables`, `write_table_footer`, `best_domain`, `write_ali_output`;
  - [x] the hmmsearch inline main report (≈ :869-1102) as a function (done: hmmsearch now calls the shared `write_standard_stdout_tables`; identical to C on Pkinase/Globin/zf_C2H2 × 2,000 sequences);
  - from nhmmer: `write_nhmmer_tblout`, `write_nhmmer_dfamtblout`, `write_nhmmer_aliscoresout`;
  - from hmmscan: `write_hmmscan_score_table`, `write_hmmscan_domain_annotation`;
  - from nhmmscan: `write_nhmmscan_stdout_hits`;
  - [x] one pipeline-stats writer, merging the copies in phmmer :1419, jackhmmer :1480, hmmscan :1128 and nhmmscan :1072 (done: `report::write_pipeline_statistics`, a port of `p7_pli_Statistics`, also replacing the inline hmmsearch and nhmmer blocks);
  - the option-header writers, which take a list of (option, value) pairs rather than `Args`.
- [x] **No environment reads.** (Done for table footers: `report::TableTail` + `write_table_footer`, a port of `p7_tophits_TabularTail`; the CLI fills cwd/date via `subcmd::table_tail`.) The footer and header take `program`, `cmdline`, `date` and `cwd` from `ReportOptions`. The CLI fills them from the environment; library callers can omit them.
- [x] **Alignment display.** Make `tophits.rs` alignment display (`print_alidisplay_blocks*`) return `io::Result`.

### 1d. MSA construction and writing — partly done 2026-11-28
- [x] **`Msa::from_rows`.** Add `Msa::from_rows(name, Vec<(String, Vec<u8>)>)`; it becomes public through the existing private `msa_from_rows`.
- [x] **New writers** (Stockholm unified in Phase 2 row 9). Add a Stockholm/Pfam writer for a plain `Msa`, plus `Msa → FullStockholm`. Move the A2M and Stockholm writers out of hmmalign. (A2M moved to `msa::write_a2m`; `write_msa` uses `report::write_stockholm_msa_inner` for Stockholm/Pfam. Still three Stockholm writers — that one, hmmalign's `TextMsa` writer and `write_stockholm_full`; unify when hmmalign returns a real `Msa` in Phase 2 row 9.)
- [x] **Single entry point.** `msa::write_msa(out, &Msa, MsaFormat, is_amino)` covers Stockholm, Pfam, A2M, PSIBLAST, AFA, Clustal, ClustalLike, SELEX, PHYLIP and PHYLIPS.
- [x] **Alphabet guessing** (done in Phase 2 row 8, except nhmmer's; see TODO.md). `guess_alphabet(&Msa)` and `guess_alphabet_from_sequences` go in `alphabet.rs`. The copies to remove are in hmmbuild :1395, alimask :616, nhmmer and makehmmerdb :400. (Checked 2026-11-28: hmmbuild and alimask are identical, but nhmmer's and makehmmerdb's differ — verify each against C `esl_msa_GuessAlphabet` / `esl_sq_GuessAlphabet` before merging; do it with Phase 2 rows 3 and 8.)

### 1e. In-memory readers — done 2026-11-28
- [x] **HMM files.** (`hmmfile::HmmReader` streams records from a path, any `Read` or bytes, detecting gzip and ASCII/binary from the leading bytes; `read_hmms_from_bytes` / `read_hmms_from_reader` collect them.) `read_hmms_from_bytes(&[u8])` / `read_hmms_from_reader(impl Read)` with format and gzip auto-detection, matching what the path versions do.
- [x] **Sequence files.** `SeqFile::from_bytes(&[u8], abc)` as a convenience.
- [x] **Score matrices.** `ScoreMatrix::read(text, ..)` parses from text and `Builder::set_score_system_from_matrix` takes the parsed matrix; no file needed.

## Phase 2: high-level API, one command at a time

Order: search and scan first (most used), then build/align/emit, then the
utilities, with hmmpgmd last. Each item includes making that command's `run()`
thin, adding its example, and adding an API test.

Progress (Phase 2 done 2026-11-29 except the deferred parts of row 18;
every command has a library API, an `examples/<cmd>.rs` and an API test that
compares with the CLI; the full suite passes after each row).

Outstanding from Phase 2 (all done 2026-11-29, see Phase 3):
- [x] Provenance lines on the new public functions (f5066dc).
- [x] nhmmer: query models from `ModelBuilder`/`SequenceModelBuilder`; FASTA
  targets streamed; long targets searched in C's windows, in parallel
  (18da8df).
- [x] hmmpgmd workers on `Searcher::search_shard`/`Scanner::scan_shard`
  (9e5ced3).
- [x] One `Mt19937` (18da8df).
- [x] Easel's per-format alignment alphabet scanners (18da8df), plus faithful
  PSI-BLAST, CLUSTAL-like and SELEX readers (18da8df, c3ada2e).

- [x] Row 1 hmmsearch (2026-11-28). `SearchOptions { pipeline, threads, batch_size }`
  (`#[non_exhaustive]`); `SearchSession` batches targets in parallel unless
  `threads == 1`; `finish()` returns `HmmerResult`; `SearchResults::{write_report,
  write_tblout, write_domtblout, write_pfamtblout, included_alignment}`;
  public `report::{ReportOptions, TableTail, write_table_footer}`;
  `Pipeline::new_model_thresholds` returns `HmmerError::MissingCutoff`. The CLI
  loop is now `Searcher` + writers. `tests/hmmsearch_api.rs` checks report,
  tables and `-A` byte for byte against the CLI (tutorial globins; 3 Pfam
  models with `--cut_ga`), and thread/batch independence.
  `examples/hmmsearch.rs`. Cost: +0.1% instructions single-threaded
  (target validation, made branch-free in row 2), no wall-time change.
- [x] Row 2 phmmer (2026-11-28). `sequence_query.rs`: `SequenceScoring { matrix:
  ScoreMatrixSource::{Builtin, Matrix, File}, popen, pextend, calibration }`
  (`protein()`, `nucleotide()`), `SequenceModelBuilder::new(alphabet, &scoring,
  seed)` (C: builder + Load/SetScoreSystem) and `.build(&Sequence)` (C:
  p7_SingleBuilder). `Searcher` now owns its model (no lifetime) and has
  `Searcher::for_sequence(&query, &models, options)`: reports, tables and `-A`
  then describe the query sequence as phmmer does; cutoffs are not loaded
  (C ignores the failure). `SearchOptions::phmmer()`. The phmmer CLI loop uses
  it. `tests/phmmer_api.rs` (byte-for-byte vs CLI, incl. `--mx`, `--popen`,
  `--seed`, `--cpu 4`, two queries); `examples/phmmer.rs`. Output identical to
  the baseline binary; +0.3% instructions.
- [x] Row 3 nhmmer (2026-11-29). `NucleotideSearchOptions { pipeline, fm_f1,
  strands, window_length, window_beta, block_length, background, fm_seeds,
  threads, batch_residues }` (`#[non_exhaustive]`; `pipeline.database_size` in
  residues per strand). `FmDatabase::{open (mmap), from_bytes, detect}` and
  `NucleotideSearcher::search_fm`. Model cutoffs load (`MissingCutoff`); the
  statistics use nhmmer's blocked MSV residue counts, so the CLI's statistics
  come from the API too. `NucleotideSearchResults::{write_report, write_tblout,
  write_dfamtblout, write_aliscoresout, included_alignment}`;
  `NucleotideSearcher::hmm()` for `--hmmout`. The nhmmer text report writer
  moved to `report::write_nhmmer_hits_report` (separate move commit). The CLI
  per-query loop is the API. `tests/nhmmer_api.rs`: FASTA (defaults and
  `--watson --w_beta -E --F2 -Z`) and FM-index output byte for byte vs the
  CLI; mmap and in-memory FM give identical results; `--max` with FM is
  `Unsupported`. `examples/nhmmer.rs` (FASTA streaming or FM).
  Follow-ups: the CLI still reads FASTA targets whole (`read_target_database`)
  instead of streaming them through the session; nhmmer query building from
  MSAs stays in the CLI until row 8 (hmmbuild API); within-sequence
  parallelism (C threads over blocks of one long target) is not done, so a
  streamed genome with few large chromosomes uses few cores per batch.
- [x] Row 4 hmmpress (2026-11-29). `hmmdb.rs`: `HmmDatabase::press(Vec<Hmm>)`
  (index-key checks moved from the CLI; one alphabet), `write_pressed(h3m, h3f,
  h3p, h3i, hmm_file)` to any writers (offsets counted, no `Seek` needed),
  `read_pressed(path)` and `read_pressed_from(h3m, h3f, h3p)` over `Read +
  Seek`. Supporting splits: `ssi::write_hmm_ssi_records_to` (writer-generic),
  `hmmfile_binary::read_binary_hmms(reader)`,
  `pressed::read_pressed_oprofiles_from`. The hmmpress CLI is now read → press
  → write. `tests/hmmpress_api.rs`: in-memory bytes equal the CLI's four
  files; files and bytes read back to the same database; key errors.
  `examples/hmmpress.rs`.
- [x] Row 5 hmmscan (2026-11-29). `scan.rs`: `ScanOptions { pipeline, threads }`,
  `Scanner::with_options(HmmDatabase, ..)` (owns the database: the serial
  path reconfigures the pressed profiles in place, as C; `into_database()`
  gives it back), all model cutoffs checked up front (`MissingCutoff` names
  the model), `scan(&Sequence) -> ScanResults` with `write_report`,
  `write_tblout`, `write_domtblout`, `write_pfamtblout`, E-value accessors.
  The domain-annotation writer now takes each hit's model CS line (results
  no longer need the model list). `HmmDatabase::from_pressed_parts` keeps the
  CLI's separate read-error messages. CLI: one behaviour change in an error
  path only: an empty pressed database is now reported before the banner
  rather than after it. Output and instruction counts equal the baseline.
  `tests/hmmscan_api.rs` (in-memory and on-disk pressed DB vs CLI; `--cut_ga`
  with threads 1/0/2); `examples/hmmscan.rs` (presses in memory).
  Perf follow-up (unchanged from before): the parallel path clones each
  model's profiles per query.
- [x] Row 6 nhmmscan (2026-11-29). `NucleotideScanOptions { pipeline, strands,
  background, threads }`, `NucleotideScanner::with_options(HmmDatabase, ..)`
  (MAXL check, then DNA/RNA, then cutoffs, as nhmmscan), `scan(&Sequence) ->
  NucleotideScanResults` (`reported_hits()` as `NucleotideHit`s,
  `write_report`, `write_tblout`, `write_dfamtblout`). Quirks kept: query
  header is the name and length only; `--w_length`/`--w_beta`/`-Z` do not
  affect scanning; statistics count two strands unless `--watson`. CLI:
  `--bgfile` is now read before the banner (error-path order only). Output
  identical to the baseline; 4% fewer instructions. `tests/nhmmscan_api.rs`,
  `examples/nhmmscan.rs`.
- [x] Row 7 jackhmmer (2026-11-29). `iterative.rs`: `IterativeSearchOptions {
  search, scoring, weighting, effective_seqs, prior, fragment_threshold,
  max_rounds }` (jackhmmer defaults: incE 0.001, batches of 256),
  `IterativeSearch::{new, with_models, begin_round, run_round, state}`,
  `Round::{number, hmm, write_banner, begin_search, search, complete}`,
  `RoundResults::{results, alignment, new_targets, converged, write_report,
  write_alignment}`, `IterationState`. Targets are streamed per round through
  the ordinary `SearchSession`. `Searcher::for_sequence_model` (crate) and
  `SearchResults` hit-status marking; domtblout `qlen` is the model length
  (equal to the query length for phmmer). New-hit marking and the
  convergence test are C's (per-hit name comparison;
  `nnew == 0 && nseq <= prev`). The jackhmmer CLI loop uses it; output, tables,
  `-A` and `--chkali` files identical to the baseline; +0.5% instructions.
  `tests/jackhmmer_api.rs`, `examples/jackhmmer.rs`.
- [x] Row 8 hmmbuild (2026-11-29). `model_build.rs`: `BuildOptions {
  architecture: Architecture::{Fast{symfrac}, Hand}, fragment_threshold,
  weighting, effective_seqs, prior, calibration, seed, max_insert_length,
  window_length, window_beta, gap_open, gap_extend, single_sequence_matrix }`,
  `ModelBuilder::{new, build, write_processed_alignment}`,
  `mean_match_relative_entropy`. `Msa` now carries its Stockholm `cutoffs`
  (as `ESL_MSA` does; `StockholmMsa.cutoffs` removed) and gains
  `guess_alphabet()` (C `esl_msa_GuessAlphabet`) and a crate-internal
  file-style guesser; `alphabet::guess_alphabet_from_counts` (C
  `esl_abc_GuessAlphabet`) moved out of makehmmerdb. The CLI keeps file
  concerns: reading, `set_msa_name` (now ported), the summary table.
  C-parity fixes (TODO.md): file-based model naming and the multi-MSA name
  check, `-n` renames the alignment (so `-O` too), `--singlemx` builds
  multi-sequence alignments normally, C's alphabet guess. Duplicates removed:
  hmmbuild/alimask alphabet guessers, the `-O` writer's reliance on a second
  full-Stockholm parse. `tests/hmmbuild_api.rs` (tutorial alignments, an
  in-memory alignment, `--singlemx`, `--hand` error, all vs CLI);
  four new C-parity tests; `examples/hmmbuild.rs`.
  Follow-up: nhmmer's MSA/sequence query building should use
  `ModelBuilder`/`SequenceModelBuilder` and the shared guessers (row 3
  follow-up); the remaining Easel per-format alphabet scanners.
- [x] Row 9 hmmalign (2026-11-29). `align.rs`: `AlignOptions { trim }`,
  `align_sequences(&Hmm, &[Sequence], &AlignOptions) -> Msa` and
  `align_sequences_with_mapali(.., mapped: &Msa, ..)`; the result is a real
  `Msa` with `pp`, `rf` and `pp_cons`. The trace-alignment code moved from the
  CLI (errors instead of exits/panics: mapali checksum/map, J state). The CLI
  writes with `msa::write_msa`; hmmalign's own Stockholm writer is gone (one
  shared Stockholm writer now, plus `write_stockholm_full` for hmmbuild -O).
  The shared Stockholm writer now writes alignment bytes directly (it went
  through `from_utf8_lossy` per slice: -9% on a 1.6 GB alignment), and
  `write_msa` passes empty accessions/descriptions as absent, as Easel.
  CLI change matching C: an asserted alphabet that is not the model's is
  an error ("HMM in .. is not in the expected .. alphabet"); before, Rust
  silently re-digitized. Output identical to the baseline in all ten formats
  and with --trim/--mapali; instructions -0.6%. `tests/hmmalign_api.rs`,
  `examples/hmmalign.rs`.
- [x] Row 10 hmmemit (2026-11-29). `emit.rs`: `EmitSource::{Model, Profile{mode,
  target_length}}`, `Emitter::{new, emit, emit_alignment}` (the caller's
  `MersenneTwister`, so one seeded stream can span models as in the CLI),
  `consensus`, `fancy_consensus`. The emitters and alignment helpers moved
  from the CLI (panics became errors); `-a` now builds an `Msa` and uses the
  shared Stockholm writer (hmmemit's private one removed); the algorithm unit
  tests moved with the code. Output identical to the baseline for every
  mode tested. `tests/hmmemit_api.rs`, `examples/hmmemit.rs`.
- [x] Row 11 alimask (2026-11-29). `mask.rs`: `ModelColumnOptions {
  architecture, fragment_threshold, weighting }`, `model_columns(&Msa,
  alphabet, ..)` (model state -> alignment column), `model_ranges_to_alignment`,
  `alignment_range_to_model`, `range_mask(alen, ranges, base)`; the result goes
  into `msa.mm`. The CLI keeps the full-fidelity Stockholm round trip
  (`FullStockholm`, needed to rewrite the file byte for byte) and its report
  printing, and calls these. `model_columns` validates residues against the
  alphabet: alimask `--dna` on a protein alignment now fails, as C does (exit
  status and message differ: C 7 "Alignment input parse error", Rust 1); one
  test that relied on the old acceptance now uses a DNA alignment.
  `tests/alimask_api.rs`, `examples/alimask.rs`.
- [x] Row 12 hmmsim (2026-11-29). `simulate.rs`: `SimulateOptions { samples,
  length, algorithm: SimAlgorithm, msv_nu, mode: SearchMode, background:
  SimBackground, length_model, calibration }`, `simulate(&Hmm, .., &mut
  Mt19937) -> Simulation { scores, alignment_lengths, expected:
  ExpectedParams }`. The simulation and expected-parameter calibration moved
  from the CLI; the DP matrix is now allocated once rather than per sample
  (-0.6% instructions). The CLI keeps histogram fitting and its reports
  (they read many CLI-only options). Output identical to the baseline for all
  algorithms, modes and backgrounds tested. `tests/hmmsim_api.rs`,
  `examples/hmmsim.rs`.
- [x] Row 13 makehmmerdb (2026-11-29). `fm_build.rs`: `FmBuildOptions {
  alphabet, forward_only, block_size, sa_freq, bin_length }` and
  `build_fm_database(fasta: &[u8], ..) -> Vec<u8>` (C's native stream, byte
  for byte); with `FmDatabase::from_bytes` and `search_fm` a database is
  built and searched without touching disk. The whole builder (block
  windows, suffix arrays, occurrence tables, C records, the Rust container)
  moved from the CLI; the CLI validates, reads the file, prints progress and
  chooses native or `--container` output. Bytes identical to the baseline for
  DNA, protein, `--fwd_only`, 1 Mb blocks, `--container`, stdin; +0.1%
  instructions. `tests/makehmmerdb_api.rs`, `examples/makehmmerdb.rs`.
  Follow-up: fm_build.rs has its own `Mt19937`; check it against
  `util::random::Mt19937` and keep one.
- [x] Rows 14-17 hmmfetch, hmmconvert, hmmstat, hmmlogo (2026-11-29).
  `hmmdb::{find_hmm, find_hmms, HmmIndex}` (name-or-accession lookup; the
  CLI keeps SSI-file handling); `hmmfile::{write_hmms, HmmOutputFormat}`;
  `hmm_stats.rs`: `hmm_stats(&Hmm) -> HmmStats` and `logo_data(&Hmm,
  LogoHeight) -> LogoData` (moved from the CLIs with their unit tests;
  hmmstat's copy of the mean match relative entropy merged with
  `model_build`'s; an unknown alphabet is an error, not a panic). Output
  identical to the baseline for every case tested. `tests/utilities_api.rs`;
  `examples/{hmmfetch,hmmconvert,hmmstat,hmmlogo}.rs`.
- [~] Row 18 hmmpgmd (2026-11-29), in-memory search only as decided:
  `examples/hmmpgmd.rs` serves the daemon's three request kinds from
  databases loaded once (sequence vs sequences: `Searcher::for_sequence`;
  model vs sequences: `Searcher`; sequence vs models: `Scanner`), including a
  database slice with whole-database E-values. Deferred: the daemon's workers
  still use their own per-target pipeline code, because they return
  unthresholded hits that the master merges and encodes in C's wire format;
  moving them onto `Searcher`/`Scanner` needs a "raw hits" mode on those
  types. The wire codec stays private.

| # | Command | API | Effort | Notes / parity risks |
|---|---|---|---|---|
| 1 | hmmsearch | extend `SearchOptions` with `PipelineOptions`; `threads`; multiple queries via a reused `Searcher`; `SearchResults::{write_report, write_tblout, write_domtblout, write_pfamtblout, included_msa}`; per-query pipeline stats | S–M | serial vs rayon batch loops must give identical order; two-pass Z/domZ thresholding is already in `SearchSession::finish` |
| 2 | phmmer | `SequenceQuery::build(&Sequence, ScoreSystem{matrix, popen, pextend}, CalibrationConfig) -> Hmm` (wraps `Builder::single_builder`), then `Searcher` | S | profile L=400 in the CLI; hidden `--cut_*` quirk |
| 3 | nhmmer | extend `NucleotideSearchOptions`: F1-3, B1-3, `-T/--incT`, cutoffs, `w_beta`, bg composition, FM seed config; `FmDatabase` targets; result writers (tblout, dfamtblout, aliscoresout, `-A`) | M–L | F1 0.02 vs 0.03 FM; FM `--max` rejected; dedup/sort sequence; mmap vs owned FM bytes must give identical hits (add a test); `--block_length` affects stats only |
| 4 | hmmpress | `HmmDatabase::press(Vec<Hmm>)` (OProfile = convert(profile_config(hmm, bg L=400, 400, LOCAL))); `write_pressed(h3m,h3f,h3p,h3i: impl Write)`; `HmmDatabase::read_pressed(impl Read + Seek ...)` | S | unique name/acc check (`prevalidate_index_keys`); `validate_pressed_oprofiles_match_hmms` |
| 5 | hmmscan | `Scanner::with_options(&HmmDatabase, ScanOptions)`; `scan(&Sequence) -> ScanResults` (wraps `score_hmmscan_model` + thresholding); own rayon pool | M | profiles at L=100 with unfiltered `Bg`; hit name/acc/desc taken from model; avoid per-model Profile/OProfile clones per query (perf only) |
| 6 | nhmmscan | `NucleotideScanner` over `HmmDatabase` | M | MAXL == -1 check; `--crick` still counts 2 strands in stats; tblout header uses raw cmdline, footer uses normalised |
| 7 | jackhmmer | `IterativeSearch::new(query, IterativeOptions{search, build, max_rounds})`; `next_round(&targets) -> RoundResult{hmm, hits, msa, converged}`; checkpoints are values | M | name-keyed `P7_IS_NEW`; MSA fold-inserts; seed reproducibility across rounds |
| 8 | hmmbuild | `build_hmm(&Msa, &BuildOptions) -> Hmm`, `build_hmms`, `build_hmm_single(&Sequence, ..)`, `processed_msa` (`-O`) | M | `--hand` needs RF; A2M RF semantics (`force_hand_arch`); calibration reseeding; `-n` renaming; Stockholm cutoffs copied into the HMM; **port C `set_msa_name` (unnamed alignment → file name; multi-MSA name check), currently missing (TODO.md 2026-11-28)**; fixed gap params are applied after calibration without recalibrating (C parity, fixed 2026-11-28) |
| 9 | hmmalign | `align(&Hmm, &[Sequence], &AlignOptions{trim, mapali: Option<&Msa>}) -> Msa` (real `Msa` with rf/pp/pp_cons) | M–L | mapali checksum errors become `Err`; SIMD vs generic paths; dedupe the tracealign helpers in builder.rs :836-992 |
| 10 | hmmemit | `emit(&Hmm, &EmitOptions{mode, n}, &mut Rng) -> Vec<Sequence>` (or an alignment), `consensus(&Hmm, Option<(minl, minu)>)` | S | seed 0 = arbitrary (`resolve_seed`) |
| 11 | alimask | `mask(&mut Msa, &MaskOptions)`, `ali_model_map(&Msa, ..)` | S–M | the reports print to stdout today; return values instead |
| 12 | hmmsim | `simulate(&Hmm, &SimOptions, rng) -> SimResult{scores, alilens, histogram, fits}` | M | i32 seed handling; reuse `Gmx` instead of allocating per sample (perf) |
| 13 | makehmmerdb | `FmDatabase::build(&[Sequence] or FASTA bytes, FmBuildOptions) -> FmDatabase` and `to_bytes()`; `--container` stays CLI-only | S | output must match the native C stream byte for byte |
| 14 | hmmfetch | `find_hmm(&[Hmm], key)`, `find_hmms(&[Hmm], keys)` (with duplicate-key check), in-memory `HmmIndex` | S | name-or-accession matching; SSI path keeps file order vs key order behaviour in the CLI |
| 15 | hmmconvert | `write_hmms(w, &[Hmm], HmmOutputFormat)` | S | writers already exist |
| 16 | hmmstat | `hmm_stats(&Hmm) -> HmmStats` and a table writer | S | Unknown-alphabet panic |
| 17 | hmmlogo | `logo_heights(&Hmm, LogoHeightMode) -> LogoData` | S | |
| 18 | hmmpgmd | search parts reuse rows 1, 2 and 5; optional pure codec (`parse_client_command`, `encode_search_payload`) | M | C-ABI-shaped payloads (endianness, pointer sizes); daemon sorts by score without `threshold` |

`NucleotideSearcher` (already added, see `src/nucleotide_search.rs`) is the
template for rows 3 and 6. After 1b it must call `longtarget.rs`, not
`subcmd::nhmmer`.

## Phase 3: public surface and release

- [x] **Make the CLI an optional `cli` feature, on by default.** Done 2026-11-29 (18da8df). CI cannot run the tests (they need the C tree in the git-ignored `hmmer/`), so it builds both ways and lints.
  - In `Cargo.toml`: `cli = ["dep:clap", "dep:socket2"]`, `default = ["cli"]`; mark `clap` and `socket2` `optional = true`; add `required-features = ["cli"]` on the `hmmer` bin.
  - In `lib.rs`: `#[cfg(feature = "cli")] pub mod subcmd;`, also marked `#[doc(hidden)]`.
  - Remove the `anyhow` dependency; it is unused.
  - Nothing outside `subcmd`/`main.rs` may use clap or socket2. Today nothing does; keep it that way.
  - Library code must not depend on `subcmd`. Phase 1b removes the one current dependency (`nucleotide_search.rs` → `subcmd::nhmmer`).
  - CI builds `--no-default-features` (library only) and the default build, and runs the tests in both.
  - Examples use only the library API, so they build without `cli`.
- [x] **Stabilise result types.** Done 2026-11-29 (29a6e8d): options structs and the core data/result/stats types are `#[non_exhaustive]`; `Sequence::from_digital` replaces literals. Results expose accessors (as in `NucleotideHit`). Mark options structs `#[non_exhaustive]`, or give them builder methods, so fields can be added without breaking users. Decide whether `Hit`, `Domain`, `TopHits`, `Pipeline`, `Profile`, `OProfile` and `Hmm` stay as public-field "low-level" types or get `#[non_exhaustive]`.
- [x] **Docs.** Done 2026-11-29: crate docs and README have the table, threads, features and errors; README examples per family.
  - Crate-level docs get a "CLI command → API" table.
  - The README gets the same table plus one short example per family.
- [x] **Release notes.** CHANGELOG.md (0.10.0).

## Phase 4: input/output completeness

### 4a. Compressed files (gzip), parallel where possible

C reads `.gz` sequence, alignment and HMM files through a `gzip -dc` pipe
(esl_sqio.c, esl_msafile.c, p7_hmmfile.c). Today the port is uneven:
`hmmfile` and `sequence::open_seq_file` decode with `flate2` on one thread,
makehmmerdb decodes in memory, and `msa::MsaFile` does not decompress at all.

- [ ] **One shared input layer.** A single `util::compress` (or `io`) module
  opens a path, detects gzip by magic bytes (`1f 8b`) as well as the `.gz`
  suffix, and returns a reader. Every reader uses it: sequences, alignments
  (`MsaFile::open`), HMM files, score matrices, FM/dsqdata inputs where C
  allows it, and stdin. Multi-member gzip (as `cat a.gz b.gz` produces) must
  work.
- [ ] **Parallel decompression when the stream allows it.**
  - BGZF (blocked gzip, as written by `bgzip`) has independent blocks.
    Decompress blocks on worker threads and keep their order.
  - Multi-member files can be split at member boundaries the same way.
  - A plain single-member gzip stream cannot be split. Decompress it on its
    own thread, ahead of the parser, through a bounded channel, so parsing
    and inflating overlap.
  - The thread count follows the command's `--cpu`/`threads` option, and
    decompression never changes results.
- [ ] **Parallel compression for outputs where C or users write gzip.** For
  example `hmmpress`/`makehmmerdb` inputs prepared by tests and any
  `--gzip`-style output a command gains. Compress in independent blocks
  (pigz/BGZF style) on worker threads. The output must be a valid gzip file
  that `gzip -d` reads.
- [ ] **Error reporting as C.** A failed or truncated stream is reported like
  C's pipe failures. The `MsaFileError` and sequence-file errors already name
  the file; add C's "through a pipe" wording where C uses it.
- [ ] **Dependencies.** Prefer `flate2` (already a dependency) with a fast
  backend (`zlib-rs` or `miniz_oxide`). Add a crate for BGZF/parallel blocks
  only if it is small and maintained; otherwise implement the block splitting
  on top of `flate2`.
- [ ] **Tests.** The same inputs plain, gzipped, multi-member and BGZF give
  byte-identical output. A truncated `.gz` file is an error, never a panic.
  The thread count does not change results.

### 4b. CLI options and messages

- **Port every C command-line option.** Each C option should exist with C's
  meaning and defaults. Exceptions should be rare and listed with a reason
  (today: `--mpi`, which needs an MPI build). Where an option is missing,
  add it rather than document it away.
- **Usage texts are not ported.** Command-line syntax errors (unknown option,
  missing or bad value, wrong argument count) keep clap's wording and help
  text. Everything else matches C: option semantics, the option header in
  reports, runtime error messages and exit codes. Easel's long-option
  abbreviations are supported (done 2026-11-29).
- [ ] **Audit.** List every option in every C program's `ESL_OPTIONS` table
  against the clap definitions, and add the missing ones with parity tests.

## Examples (one per subcommand)

`examples/<name>.rs`, each runnable with `cargo run --release --example <name>`:

hmmsearch, phmmer, jackhmmer, nhmmer (FASTA + FM), hmmscan, nhmmscan,
hmmpress, makehmmerdb, hmmbuild, hmmalign, hmmemit, hmmsim, alimask, hmmfetch,
hmmconvert, hmmstat, hmmlogo, hmmpgmd (in-memory search parts only).

Rules:
- **No hidden setup.** Each example is self-contained.
- **Show the in-memory path** (e.g. build an `Msa` from rows, or search a `Vec<Sequence>`) and the file path where both make sense.
- **Fast by default:** use the parallel APIs, and don't call `Sequence::reuse()` after `SeqFile::read`.
- **Accepted defaults.** Default arguments point at `hmmer/tutorial/` or `test_data/` files so `cargo run --example X` works without arguments.
- **Must build in CI** (`cargo build --examples`). Where cheap, add a test that runs the example logic and compares it with the CLI output.

## Testing

- **Existing tests.** The C-parity tests and goldens must stay green after every step. They are the definition of "no behaviour change".
- **Per-command API tests** (`tests/<cmd>_api.rs`): the API result equals the CLI result on fixtures, as `tests/nucleotide_api.rs` does for MADE1.
- **Thread independence.** Thread count must not change results (already tested for `NucleotideSearcher`).
- **In-memory equivalence:**
  - pressed DB from files == pressed DB in memory;
  - mmapped FM index == FM index from bytes;
  - `read_hmms_from_bytes` == the path reader.
- **Error tests.** Bad input returns `Err`, never exits or panics: missing cutoffs, wrong alphabet, uncalibrated model, malformed bytes.

## Working notes

- **Build location.** Build outside `/data` and `/home`:
  `CARGO_TARGET_DIR=/big/temp/hmmer-rs-target cargo build --release -j 8`.
  The machine is shared and often loaded; keep `-j` modest.
- **Fixtures.**
  - Tutorial: `hmmer/tutorial/` (MADE1 + `dna_target.fa`, globins, fn3, Pkinase).
  - Pfam models: `test_data/`.
  - Yeast genome, Rfam tRNA, UniProt yeast: `external/realistic/`.
- **Commits.** One commit per extracted unit, each passing the parity tests.
- **Formatting.** Run `cargo fmt` before each commit; the tree must stay `cargo fmt --check` clean (it was at the start of the refactor).
- **Known flaky tests.** The hmmpgmd TCP tests in `tests/cli_output_parity.rs` pick a free port and release it before the daemon binds it. On a busy shared machine another process can take the port in between ("Address already in use"). Rerun with `cargo test --test cli_output_parity hmmpgmd` before treating such a failure as real. Fixing the race (e.g. passing an already-bound listener, or retrying on bind failure) is a later task.
- **Benchmarks.** Wall-clock timings are unreliable on this machine; compare `perf stat -e instructions:u,cycles:u` against a saved baseline binary, with fixed seeds (`hmmsim` defaults to an arbitrary seed).

## Open decisions (recommended default in bold)

Decided (2026-11-28):
- CLI is an optional, default-on `cli` feature (principle 11, Phase 3).
- Option defaults match each CLI command (principle 9).
- In-memory API is acceptable; stream wherever C streams and loading matters
  (principle 10, "Streaming requirements").

Decided (2026-11-29):
- Compressed input and output use threads where the format allows it
  (Phase 4a).
- C's usage texts are not ported; clap's command-line error messages stay.
  Every C option is ported unless there is a stated reason not to (Phase 4b).

Still open:

1. **Result types:** **accessor-based result types for the high-level API**;
   low-level structs (`Hit`, `Domain`, ...) stay public with `#[non_exhaustive]`
   added before the release.
2. **hmmpgmd:** **in-memory search only for now**; wire codec public later if
   requested.
3. **Thread pools:** **each searcher/scanner may own a pool when `threads > 0`,
   otherwise use rayon's global pool** (as `NucleotideSearcher` does).
4. **FTZ/DAZ:** **keep setting it (needed for C parity), document it**; no
   restore-on-drop.
