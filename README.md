# hmmer-pure-rs 0.10.0

A Rust port of [HMMER 3.4](http://hmmer.org/) for biological sequence analysis using profile hidden Markov models (profile HMMs). Searches sequence databases for homologous sequences.

Original-code snapshot used for translation/parity work and benchmark baselines: vendored upstream HMMER from `https://github.com/EddyRivasLab/hmmer.git`, commit `9acd8b6758a0` (`infernal-1.1.5-dirty`).

* 2026-11-29 (0.10.0): Every command is now a library call on in-memory data (see the table under Library Usage); the CLI is an optional `cli` feature; the library returns errors instead of panicking; nhmmer statistics, query building and several readers now match C. Breaking changes are listed in CHANGELOG.md.
* 2026-11-15 (0.9.0): Added checked constructors, reusable batch searches and streaming sessions, with expanded public API documentation. Existing public APIs remain available.
* 2026-11-14: Apple SIMD optimizations (thanks Sean!)
* 2026-08-01: Fixed a stray use of libc log(). inclusion error. Added CI tests. Updated benchmarks
* 2026-06-01: Stable state, speed on parity or better. **if you find cases where ouput deviates from original, please post an issue**
* 2026-05-29: Further regressions fixed. Expecting more to land
* 2026-05-28: A slur of further edits have landed. More testing to be done but audits have converged for now
* 2026-05-26: Features now appears to be in. Initial testing suggests parity but **further audit is likely needed**
* 2026-05-23: **New audit strategy has uncovered a large number of problems, being fixed.**
* 2026-04-27: The code has passed current methods of testing and **careful use on real data is possible**. Treat performance claims as workload-specific and rerun the real-world benchmark harness before relying on them.


## This is an LLM-mediated faithful (hopefully) translation, not the original code! 

Most users should probably first see if the existing original code works for them, unless they have reason otherwise. The original source
may have newer features and it has had more love in terms of fixing bugs. In fact, we aim to replicate bugs if they are present, for the
sake of reproducibility! (but then we might have added a few more in the process)

There are however cases when you might prefer this Rust version. We generally agree with [this manifesto](https://rewrites.bio/) but more specifically:
* We have had many issues with ensuring that our software works using existing containers (Docker, PodMan, Singularity). One size does not fit all and it eats our resources trying to keep up with every way of delivering software
* Common package managers do not work well. It was great when we had a few Linux distributions with stable procedures, but now there are just too many ecosystems (Homebrew, Conda). Conda has an NP-complete resolver which does not scale. Homebrew is only so-stable. And our dependencies in Python still break. These can no longer be considered professional serious options. Meanwhile, Cargo enables multiple versions of packages to be available, even within the same program(!)
* The future is the web. We deploy software in the web browser, and until now that has meant Javascript. This is a language where even the == operator is broken. Typescript is one step up, but a game changer is the ability to compile Rust code into webassembly, enabling performance and sharing of code with the backend. Translating code to Rust enables new ways of deployment and running code in the browser has especial benefits for science - researchers do not have deep pockets to run servers, so pushing compute to the user enables deployment that otherwise would be impossible
* Old CLI-based utilities are bad for the environment(!). A large amount of compute resources are spent creating and communicating via small files, which we can bypass by using code as libraries. Even better, we can avoid frequent reloading of databases by hoisting this stage, with up to 100x speedups in some cases. Less compute means faster compute and less electricity wasted
* LLM-mediated translations may actually be safer to use than the original code. This article shows that [running the same code on different operating systems can give somewhat different answers](https://doi.org/10.1038/nbt.3820). This is a gap that Rust+Cargo can reduce. Typesafe interfaces also reduce coding mistakes and error handling, as opposed to typical command-line scripting

But:

* **This approach should still be considered experimental**. The LLM technology is immature and has sharp corners. But there are opportunities to reap, and the genie is not going back into the bottle. This translation is as much aimed to learn how to improve the technology and get feedback on the results.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug reports to the original developers**. Use our Github issues page instead.
* **Do not trust the benchmarks on this page**. They are used to help evaluate the translation. If you want improved performance, you generally have to use this code as a library, and use the additional tricks it offers. We generally accept performance losses in order to reduce our dependency issues
* **Check the original Github pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information
* **If you are the author of the original code and wish to move to Rust, you can obtain ownership of this repository and crate**. Until then, our commitment is to offer an as-faithful-as-possible translation of a snapshot of your code. If we find serious bugs, we will report them to you. Otherwise we will just replicate them, to ensure comparability across studies that claim to use package XYZ v.666. Think of this like a fancy Ubuntu .deb-package of your software - that is how we treat it

This blurb might be out of date. Go to [this page](https://github.com/henriksson-lab/rustification) for the latest information and further information about how we approach translation


## Benchmarks

Do not treat static README timing numbers as portable evidence. Benchmarks are
faithful only when they are rerun against realistic fixtures, compared with the
bundled C HMMER snapshot, and checked for output agreement.

The reproducible search benchmark entry point is:

```bash
scripts/benchmark_real_world.sh
```

These harnesses are intended for a source checkout. Release packages include
them for provenance, but the realistic external fixtures must still be prepared
locally, and `C_HMMER_DIR` must point at a built C HMMER tree when `hmmer/src`
is not present.

The script:

- builds `target/release/hmmer` unless `SKIP_BUILD=1` is set
- runs Rust and bundled C HMMER on medium/large UniProt fixtures under
  `external/`
- benchmarks representative `hmmsearch`, `phmmer`, `jackhmmer`, `hmmscan`,
  `nhmmer`, and `nhmmscan` workloads
- records command lines, dataset sizes, wall/user/system time, max RSS, table
  row counts, top-hit ordering, selected cases, run order, generated-query
  source checksums, git commit, git status/diff audit files, `.cargo/config.toml`
  content/checksum or absence, Rust/C executable metadata, and host metadata
- validates `CASES` selectors and fails on unknown or zero selected cases
- alternates Rust/C execution order by round to reduce one-sided warm-cache
  effects, and records the order in `run_order.tsv`
- fails by default if Rust and C disagree on `tblout`/`domtblout` row counts,
  normalized core table rows, normalized full outputs, or top `tblout` target
  ordering
- writes artifacts to `reports/benchmarks/<timestamp>/`

Utility timing claims use a separate checked harness:

```bash
scripts/benchmark_utilities.sh
```

That script runs the README utility cases (`hmmbuild`, `hmmalign`, `hmmstat`,
`hmmconvert`, `hmmlogo`, `hmmemit`, `hmmsim`, `alimask`, `makehmmerdb`,
`hmmpress`, and `hmmfetch`) against bundled C HMMER. It records the same basic
timing/host metadata plus input sizes and SHA-256 checksums, and it compares
normalized outputs for cases where C-equivalent text output is expected.
`hmmsim` and `makehmmerdb` are timed/status-checked but not normalized-output
compared because their remaining formatting/container differences are listed
under Remaining Gaps.

Useful controls:

```bash
THREADS=4 ROUNDS=3 scripts/benchmark_real_world.sh
CASES=hmmsearch_human_pkinase SKIP_BUILD=1 scripts/benchmark_real_world.sh
CASES=hmmsearch_human_pkinase,phmmer_human_cyh3 ALLOW_MISMATCH=1 scripts/benchmark_real_world.sh
SKIP_BUILD=1 OUT_DIR=reports/benchmarks/manual scripts/benchmark_real_world.sh
CASES=hmmstat_gecco_cluster1,hmmfetch_gecco_cluster1_valid scripts/benchmark_utilities.sh
```

To smoke-test every Rust subcommand on a separate set of newly gathered real
fixtures, first download the fixtures and then run the all-tools harness:

```bash
scripts/download_new_real_world_fixtures.sh
scripts/benchmark_new_real_all_tools.sh
```

That workflow uses E. coli K-12 UniProt/RefSeq data plus extracted Pfam/Rfam
seed alignments, keeps large files under ignored `external/new_real/`, and
writes command/status artifacts under `reports/benchmarks/`.

For a heavier, more realistic eukaryotic workload, use:

```bash
scripts/download_realistic_fixtures.sh
scripts/benchmark_realistic_all_tools.sh
scripts/benchmark_realistic_compare_c.sh
```

That workflow uses the S. cerevisiae UniProt proteome, full Ensembl yeast
genome FASTA, a multi-model panel extracted from the current Pfam-A HMM
archive, and Pfam/Rfam seed alignments. It writes fixtures under ignored
`external/realistic/`. The comparison harness runs matching Rust and bundled C
HMMER commands and records wall time, user/system time, and maximum RSS.

See `REAL_WORLD_FIXTURES.md` for dataset sources and fixture layout. Small
checked-in fixtures remain useful for parity tests and smoke tests, but they
are not representative performance evidence.

### Benchmark Results

Static timing numbers are workload- and host-specific. The table below is a
local snapshot from the realistic yeast/Pfam/Rfam harness, included to make the
current translation-performance state visible. Treat it as evidence only
together with the generated report artifacts.

Report: `/tmp/pres_rustification_hmmer_realistic/`

Command:

```bash
OUT_DIR=/tmp/pres_rustification_hmmer_realistic SKIP_BUILD=1 TMPDIR=/tmp/pres_rustification_hmmer_tmp scripts/benchmark_realistic_compare_c.sh
```

Host/toolchain metadata are in the report `metadata.txt`. Fixtures were the
S. cerevisiae UniProt proteome, Ensembl yeast genome FASTA, `Pfam-A.first12`,
`PF00226_DnaJ.seed.sto`, and `RF00005_tRNA.dna.seed.sto`; exact paths, sizes,
and SHA-256 checksums are in `datasets.tsv`. The C baseline is the bundled
HMMER tree under `hmmer/src`. Ratios below are `Rust / C`; values below 1.0 are
faster or lower RSS for Rust. Detailed project-level rows, including exact
Rust and C commands, are staged in `benchmarks/hmmer-rs.tsv` in the presentation repo.

| Case | Rust wall | C wall | Rust/C wall | Rust RSS | C RSS | Rust/C RSS | Parity check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `hmmbuild_pfam_dnaj` | 0.05s | 0.16s | 0.31x | 5.3 MiB | 3.4 MiB | 1.55x | status only |
| `hmmbuild_rfam_trna` | 0.04s | 0.07s | 0.57x | 7.2 MiB | 5.9 MiB | 1.21x | status only |
| `hmmpress_pfam_panel` | 0.02s | 0.08s | 0.25x | 5.0 MiB | 2.8 MiB | 1.78x | status only |
| `hmmpress_rfam` | 0.00s | 0.00s | n/a | 4.1 MiB | 2.5 MiB | 1.62x | status only |
| `hmmfetch_pfam_panel` | 0.01s | 0.02s | 0.50x | 3.8 MiB | 2.2 MiB | 1.71x | status only |
| `hmmstat_pfam_panel` | 0.02s | 0.03s | 0.67x | 4.4 MiB | 2.5 MiB | 1.75x | status only |
| `hmmconvert_pfam_dnaj` | 0.00s | 0.04s | n/a | 3.4 MiB | 2.5 MiB | 1.38x | status only |
| `hmmlogo_pfam_dnaj` | 0.00s | 0.04s | n/a | 3.4 MiB | 2.5 MiB | 1.38x | status only |
| `hmmemit_pfam_dnaj` | 0.00s | 0.03s | n/a | 4.1 MiB | 2.8 MiB | 1.44x | status only |
| `hmmalign_pfam_dnaj_emitted` | 0.01s | 0.05s | 0.20x | 4.4 MiB | 3.1 MiB | 1.40x | status only |
| `hmmsim_pfam_dnaj` | 0.05s | 0.17s | 0.29x | 4.4 MiB | 2.8 MiB | 1.56x | status only |
| `alimask_pfam_dnaj` | 0.02s | 0.03s | 0.67x | 4.1 MiB | 2.5 MiB | 1.62x | status only |
| `makehmmerdb_yeast_genome` | 2.97s | 4.67s | 0.64x | 141.2 MiB | 166.7 MiB | 0.85x | status only |
| `hmmsearch_pfam_panel_yeast` | 1.14s | 1.56s | 0.73x | 18.6 MiB | 15.0 MiB | 1.24x | normalized full `tblout` (14 rows) |
| `hmmscan_pfam_panel_yeast` | 1.02s | 3.43s | 0.30x | 11.1 MiB | 4.9 MiB | 2.27x | normalized full `tblout` (14 rows) |
| `phmmer_query_yeast` | 0.89s | 2.92s | 0.30x | 143.0 MiB | 65.6 MiB | 2.18x | normalized full `tblout` (46 rows) |
| `jackhmmer_query_yeast` | 2.82s | 7.04s | 0.40x | 180.2 MiB | 67.1 MiB | 2.69x | normalized full `tblout` (46 rows) |
| `nhmmer_trna_yeast` | 0.48s | 0.86s | 0.56x | 21.8 MiB | 10.0 MiB | 2.18x | normalized full `tblout` (214 rows) |
| `nhmmer_trna_yeast_fm` | 0.33s | 0.71s | 0.46x | 23.6 MiB | 21.9 MiB | 1.08x | normalized full `tblout` (219 rows) |
| `nhmmscan_trna_yeast` | 0.51s | 1.64s | 0.31x | 9.3 MiB | 8.6 MiB | 1.08x | normalized full `tblout` (226 rows) |


The `status only` utility rows mean both commands exited successfully and were
timed by the harness. Search/scan rows additionally compare normalized full
`tblout` files, with timestamps and intentionally separate Rust/C artifact
paths normalized; normalized diffs make the harness fail. Regenerate this table
after performance-sensitive changes rather than carrying these numbers forward
unexamined.

## Features

- Pure Rust implementation of the HMMER search pipeline
- SSE2-accelerated MSV, Viterbi, and Forward filters, on x86_64 and (via a NEON
  implementation of the same intrinsics) on aarch64 / Apple Silicon
- Full domain definition with posterior decoding (btot/etot/mocc region detection)
- Stochastic traceback clustering for multi-domain sequences
- Null2 bias correction with omega weighting
- Composition bias filter matching C HMMER
- Reads modern HMMER3 ASCII HMM files and C `.h3m` binary model records
- Reads FASTA and gzipped FASTA (.fasta.gz) sequence databases
- Core C HMMER `hmmsearch` flags are implemented (`--cut_ga`, `-Z`,
  `--nobias`, `--acc`, etc.); unsupported options are rejected rather than
  silently ignored
- Search tabular outputs (`--tblout`, `--domtblout`, `--pfamtblout`) are
  covered by parity tests on representative fixtures
- Library API for programmatic use without file I/O

## Build

```bash
cargo build --release
```

For best performance, compile with native CPU optimizations:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

## CLI Usage

All tools are accessed as subcommands of the `hmmer` binary:

```bash
# Search HMM(s) against a sequence database
hmmer search query.hmm sequences.fa
hmmer search --tblout hits.tbl query.hmm sequences.fa
hmmer search --cpu 4 -E 0.001 query.hmm sequences.fa
hmmer search --cut_ga query.hmm sequences.fa       # Pfam gathering cutoffs
hmmer search -Z 10000 query.hmm sequences.fa       # set database size
hmmer search --acc --noali query.hmm sequences.fa   # accession names, no alignments
hmmer search query.hmm sequences.fa.gz              # gzipped FASTA

# Build HMM from alignment
hmmer build output.hmm alignment.sto

# Search sequence against HMM database
hmmer press -f hmm_database.hmm
hmmer scan hmm_database.hmm query.fa

# Protein sequence vs database (builds HMM on the fly)
hmmer phmmer query.fa database.fa

# Iterative search
hmmer jackhmmer -N 3 query.fa database.fa

# DNA/RNA search
hmmer nhmmer query.hmm dna_target.fa

# Utility commands
hmmer stat model.hmm
hmmer emit -c model.hmm
hmmer convert model.hmm
hmmer fetch database.hmm "model_name"
hmmer align model.hmm sequences.fa
hmmer logo model.hmm
hmmer pgmd --hmmdb database.hmm --port 51371
hmmer pgmd --seqdb proteins.fa --port 51371
```

`hmmer convert` reads and writes HMMER3 ASCII/binary profiles, and can write
HMMER2 ASCII output with `-2` for C `hmmconvert` compatibility. Reading HMMER2
input remains unsupported.

### hmmsearch flags

```text
Output:       -o, --tblout, --domtblout, --pfamtblout, -A, --noali, --acc, --notextw, --textw
Thresholds:   -E, -T, --domE, --domT, --incE, --incT, --incdomE, --incdomT
Cutoffs:      --cut_ga, --cut_nc, --cut_tc
Filters:      --max, --F1, --F2, --F3, --nobias
Expert:       --nonull2, -Z, --domZ, --seed, --tformat fasta, --cpu
```

## Library Usage

Every `hmmer` command is also a library call that works on data in memory.
Options structs default to the command's defaults, and results write the
command's reports and tables byte for byte. There is a runnable example per
command in `examples/` (`cargo run --release --example hmmsearch`).

| Command | Library API |
|---|---|
| `hmmsearch` | `Searcher`, `SearchOptions`, `SearchResults` |
| `phmmer` | `Searcher::for_sequence` with a `SequenceModelBuilder` |
| `jackhmmer` | `IterativeSearch`, one `Round` at a time |
| `nhmmer` | `NucleotideSearcher` (`search` for sequences, `search_fm` for an `FmDatabase`) |
| `hmmscan` | `Scanner` over an `HmmDatabase` |
| `nhmmscan` | `NucleotideScanner` over an `HmmDatabase` |
| `hmmpress` | `HmmDatabase::press`, `write_pressed`, `read_pressed_from` |
| `makehmmerdb` | `fm_build::build_fm_database`, `fm_build::PreparedFmDatabase` |
| `hmmbuild` | `ModelBuilder`, `BuildOptions` |
| `hmmalign` | `align::align_sequences`, `align::align_sequences_with_mapali` |
| `hmmemit` | `emit::Emitter`, `emit::consensus` |
| `hmmsim` | `simulate::simulate` |
| `alimask` | `mask::model_columns`, `mask::range_mask` |
| `hmmfetch` | `hmmdb::find_hmm`, `hmmdb::HmmIndex` |
| `hmmconvert` | `hmmfile::write_hmms` |
| `hmmstat` | `hmm_stats::hmm_stats` |
| `hmmlogo` | `hmm_stats::logo_data` |
| `hmmpgmd` | the searches above (the daemon itself is CLI-only) |

The `hmmer` program is behind the `cli` feature, on by default. To use only
the library, without the command-line dependencies:

```toml
hmmer-pure-rs = { version = "0.10", default-features = false }
```

Library functions return `HmmerError` rather than panicking or exiting.
Searchers and scanners take a `threads` option: 0 (default) uses rayon's
global pool, 1 runs on the calling thread, more gives the object its own pool.
Results do not depend on the thread count.

### Search sequences in memory

```rust,no_run
use hmmer_pure_rs::{hmmfile, Searcher, Sequence};
use std::path::Path;

fn main() -> hmmer_pure_rs::errors::HmmerResult<()> {
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new("query.hmm"))?;
    let mut searcher = Searcher::new(&hmm)?;
    let target = Sequence::from_text(
        "my_seq",
        b"ACDEFGHIKLMNPQRSTVWY",
        searcher.alphabet(),
    )?;

    let results = searcher.search([&target])?;
    for hit in results.reported_hits() {
        println!(
            "{}: {:.1} bits, E={:.2e}",
            hit.name, hit.score, results.sequence_evalue(hit),
        );
    }
    Ok(())
}
```

`Sequence::from_text` validates unaligned residue text, adds digital sentinels,
and calculates lengths. Digitize targets using `searcher.alphabet()`; digital
sequence codes do not retain the alphabet that produced them. Repeating
`searcher.search(...)` starts fresh results and counters while keeping scoring
buffers allocated. Uncalibrated models return an error rather than being
calibrated implicitly.

### Stream a sequence database

```rust,no_run
use hmmer_pure_rs::{hmmfile, sequence::open_seq_file, Searcher, Sequence};
use std::path::Path;

fn main() -> hmmer_pure_rs::errors::HmmerResult<()> {
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new("query.hmm"))?;
    let mut searcher = Searcher::new(&hmm)?;
    let mut targets = open_seq_file(Path::new("targets.fasta"), searcher.alphabet())?;
    let mut target = Sequence::new();
    let mut session = searcher.begin_search();

    while targets.read(&mut target)? {
        session.add(&target)?;
    }
    let results = session.finish()?;

    for hit in results.included_hits() {
        println!("{}: E={:.2e}", hit.name, results.sequence_evalue(hit));
    }
    println!("Searched {} targets", results.stats().targets);
    Ok(())
}
```

`add()` copies or scores each target before returning, so the input buffer can
be reused. Targets are scored in parallel batches on rayon's global pool; set
`SearchOptions::threads` to 1 to score each target on the calling thread, or
to a larger number for a dedicated pool. Results do not depend on the thread
count. `finish()` applies final thresholds using the complete database size and the
number of reported sequences for conditional domain E-values. It returns sorted
results and releases the searcher for another session. Dropping an unfinished
session discards its partial results.

Start from `SearchOptions::default()` (the `hmmsearch` defaults) and change
`options.pipeline` to set reporting and inclusion thresholds, model cutoffs
(`--cut_ga`), explicit database sizes for subset searches, filter thresholds or
maximum sensitivity; then call `Searcher::with_options(&hmm, options)`.
`SearchResults` exposes reported/included hit iterators, conditional and
independent domain E-values, search statistics and the underlying `TopHits`,
and writes every `hmmsearch` output: `write_report`, `write_tblout`,
`write_domtblout`, `write_pfamtblout` and `included_alignment` (`-A`). See
`examples/hmmsearch.rs`.

### Search DNA, from FASTA or an FM index built in memory

```rust,no_run
use hmmer_pure_rs::fm_build::{build_fm_database, FmBuildOptions};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{hmmfile, FmDatabase, NucleotideSearcher, Sequence};
use std::path::Path;

fn main() -> hmmer_pure_rs::errors::HmmerResult<()> {
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new("MADE1.hmm"))?;
    let searcher = NucleotideSearcher::new(&hmm)?;

    // Sequences: stream them with begin_search()/add()/finish(), or:
    let target = Sequence::from_text("chr1", b"ACGTACGTTTGACCA", searcher.alphabet())?;
    let results = searcher.search([&target])?;

    // The same target as an FM index (what makehmmerdb writes), never on disk.
    let fm = build_fm_database(b">chr1\nACGTACGTTTGACCA\n", &FmBuildOptions::default())?;
    let fm_results = searcher.search_fm(&FmDatabase::from_bytes(&fm)?)?;

    for hit in results.reported_hits().chain(fm_results.reported_hits()) {
        println!("{} {}..{} E={:.2e}", hit.target_name(), hit.ali_from(), hit.ali_to(), hit.evalue());
    }
    results.write_report(&mut std::io::stdout(), &ReportOptions::default())?;
    Ok(())
}
```

### Build a model from an alignment, press models and scan

```rust,no_run
use hmmer_pure_rs::msa::Msa;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{BuildOptions, HmmDatabase, ModelBuilder, Scanner, Sequence};

fn main() -> hmmer_pure_rs::errors::HmmerResult<()> {
    let alignment = Msa::from_rows(
        "toy",
        [
            ("seq1", "ACDEFGHIKLMNPQRSTVWY-ACDEFGHIK"),
            ("seq2", "ACDEFGHIKLMNPQRSTVWYYACDEFGHIK"),
            ("seq3", "ACDEFGHIKL-NPQRSTVWY-ACDEFGHIK"),
        ],
    )?;
    let alphabet = alignment.guess_alphabet().expect("protein");
    let hmm = ModelBuilder::new(alphabet, BuildOptions::default())?.build(&alignment)?;

    // hmmpress + hmmscan, in memory.
    let mut scanner = Scanner::new(HmmDatabase::press(vec![hmm])?)?;
    let query = Sequence::from_text("q", b"ACDEFGHIKLMNPQRSTVWYACDEFGHIK", scanner.alphabet())?;
    let results = scanner.scan(&query)?;
    results.write_report(&mut std::io::stdout(), &ReportOptions::default())?;
    Ok(())
}
```

For custom low-level scoring, `Profile::from_hmm(&hmm, &bg, target_length, mode)`
allocates and configures a checked profile. `target_length` counts residues;
`SearchMode::{LocalMultihit, GlocalMultihit, LocalUnihit, GlocalUnihit}` supplies
named alternatives to integer modes. The original `Profile::new`,
`profile_config`, `Pipeline::run`, and `P7_*` constants remain available with
their existing signatures.

## Testing

The test suite mixes exact small-fixture parity checks, real-world regression
tests, and broader equivalence sweeps against bundled C outputs.
Source checkouts need the ignored upstream `hmmer/` snapshot prepared locally;
crate packages include only the small upstream tutorial/testsuite data needed
by packaged tests.

```bash
cargo test --release                  # non-ignored tests
cargo test --release -- --ignored     # fixture-heavy tests; requires external data/C HMMER
cargo test --test real_world_regression_tests
cargo test --test pfam_equivalence_tests
cargo test --test jackhmmer_integration_tests
```

Current real-data coverage includes:

- local/generated Pfam golden fixtures against `test_data/human_swissprot_2k.fasta`
- exact and regression-style `jackhmmer` tests on real protein data
- exact `nhmmer` goldens including a no-hit ECORI control
- larger out-of-tree benchmark fixtures documented in `REAL_WORLD_FIXTURES.md`

Benchmark/test policy:

- README performance claims must come from `scripts/benchmark_real_world.sh`
  for search workloads or `scripts/benchmark_utilities.sh` for utility
  workloads.
- Benchmark artifact directories must keep `metadata.txt`, `results.tsv`,
  `run_order.tsv`, command files, git status/diff audit files,
  `.cargo/config.toml` metadata/content or absence, generated-query source
  checksum manifests, and dataset checksum/size manifests with the reported
  numbers.
- Use `ALLOW_MISMATCH=1` only for exploratory timing; do not cite those results
  as parity-checked evidence.
- Fixture-heavy, bundled-C parity, and large Swiss-Prot integration tests are
  excluded from crate packages when their required fixtures or C executables are
  not packaged. Run them from a source checkout after preparing the named
  fixtures and bundled C tools.

## Architecture

- `alphabet` - DNA/RNA/amino acid alphabets with digital encoding
- `hmm` / `hmmfile` - HMM data structures and file I/O
- `bg` - Null/background model with composition bias filter
- `profile` - Scoring profiles and model configuration
- `simd/sse` - The SSE2 intrinsics the kernels use: `std::arch` on x86_64, NEON on aarch64
- `simd/oprofile` - SSE2-optimized profile (byte, word, and float precision layouts)
- `simd/msv_filter` - SSE2 MSV filter (byte precision, first pipeline stage)
- `simd/vit_filter` - SSE2 Viterbi filter (int16 precision, second stage)
- `simd/fwd_filter` - SSE2 Forward parser (float precision, third stage)
- `dp/` - Generic DP algorithms (Viterbi, Forward, Backward, MSV, Decoding)
- `domaindef` - Domain definition via posterior decoding with btot/etot region detection
- `pipeline` - Multi-stage search pipeline (MSV -> bias filter -> Vit -> Fwd -> domain def)
- `tophits` - Hit collection, sorting, thresholding, and output
- `stats/` - Gumbel and exponential distributions for E-value calculation
- `calibrate` - E-value parameter estimation by simulation

## Remaining Gaps

The command surface is broadly present, but a few areas are still incomplete,
not yet fully C-identical, or still need broader validation. Deviations from
upstream that are kept on purpose are listed separately in `BUGS.md`.

- `hmmalign` now reconstructs model-guided alignments and supports Stockholm,
  A2M, `--trim`, `-o`, and strict upstream-style `--mapali` checksum
  validation. The remaining gap is breadth, not core functionality: only the
  implemented output formats are accepted, and parity coverage is still growing
  around legacy fixture edge cases.
- Single-sequence query models (`phmmer`, `jackhmmer`, `nhmmer` with a
  sequence/alignment query, `hmmbuild --singlemx`) are built by a 1:1 port of
  upstream's `p7_builder.c` / `seqmodel.c` score-system path, including a real
  port of Easel's `esl_scorematrix` and its Newton/Raphson lambda solve. The
  resulting models are byte-identical to bundled C for amino, nucleotide, and
  degenerate-residue queries. Remaining work is broader iterative-search score
  parity for `jackhmmer` across more databases and threshold combinations.
- **E-values for freshly built models** (as opposed to models read from a
  C-generated `.hmm`) can still differ from C by roughly 10-30%. Single-sequence
  queries always calibrate fresh, so this applies to them. The cause is
  documented in `SEED_PROBLEM.md` and is unrelated to the builder: SIMD
  byte/word scores can differ by +/-1 at `roundf` boundaries and Gumbel fitting
  amplifies that. Calibration failure is also not yet propagated the way C's
  `p7_Calibrate` propagates it (see `TODO.md`).
- `nhmmer` accepts HMM queries plus nucleotide query models built from
  Stockholm, aligned FASTA, or single-sequence FASTA input, honouring `--mx`,
  `--mxfile` and `--bgfile` on all of them. FM-index target databases from
  `makehmmerdb` are not yet used by `nhmmer` search.
- `makehmmerdb` still writes a Rust `HMMERDB\0` container. It carries
  C-layout metadata and FM-record extensions used for convergence testing, but
  the top-level file is not yet the native C FM-index stream and block
  windowing still differs from C `esl_sqio_ReadBlock()`.
- `hmmsim` writes deterministic score/statistical artifacts and supports the
  current calibration-size and Forward tail-mass controls. The remaining gap is
  exact C main-summary table formatting for Viterbi/MSV/hybrid modes.
- `hmmpgmd` speaks C's client and master/worker protocols: its replies are
  C's byte for byte, with C or Rust masters and workers in any mix. Two Rust
  extensions: with no worker connected the master searches by itself, and a
  bare sequence line (instead of an `@` request block) is answered with a
  plain-text `HITS <n>` list of the reported targets' names and scores.
- `hmmsearch --pfamtblout` now writes both Pfam sections with C-style domain
  ordering and coordinate generation even under `--noali`. Current regressions
  cover exact bundled-C parity on small fixtures plus a real-world GECCO case.
- Performance work is no longer primarily about large-dataset RSS on
  `hmmsearch`; the current remaining performance gap is mostly multi-thread
  scaling and other workload breadth, not the earlier whole-database memory
  retention issue.
- `hmmpress` writes C-compatible `.h3m/.h3f/.h3p/.h3i` sidecars for
  `hmmscan`/`nhmmscan`. Compatibility coverage includes small C-produced
  pressed fixtures and Rust-produced sidecars used by scan parity tests; broader
  database coverage is still growing.

Currently supported programs:
- `hmmsearch` - Search HMM(s) against a sequence database (FASTA/UniProt/gzipped)
- `hmmbuild` - Build profile HMM(s) from Stockholm multiple sequence alignments
- `phmmer` - Search a protein sequence against a protein database
- `jackhmmer` - Iteratively search a protein sequence against a database
- `nhmmer` - Search DNA/RNA HMM(s) against a nucleotide database
- `hmmalign` - Align sequences to a profile HMM
- `hmmstat` - Display summary statistics for each HMM
- `hmmemit` - Emit consensus or sampled sequences from HMM
- `hmmsim` - Simulate score distributions from an HMM
- `hmmconvert` - Convert HMM files (read and rewrite)
- `hmmfetch` - Retrieve HMM from a file by name (with SSI index)
- `hmmlogo` - Generate HMM sequence logo data
- `hmmscan` - Search sequence(s) against a profile HMM database
- `nhmmscan` - Search nucleotide sequence(s) against DNA HMM database
- `hmmpress` - Prepare an HMM database for `hmmscan`/`nhmmscan` by writing
  `.h3m/.h3f/.h3p/.h3i` sidecars
- `alimask` - Add `--alirange` or `--modelmask` mask annotation to Stockholm alignment
- `makehmmerdb` - Create FM-index database for nhmmer
- `hmmpgmd` - Run an HMM or protein sequence database daemon with `--master`,
  `--worker`, `--cport` and `--wport`, speaking C's client and worker
  protocols (plus the line-query extension above)

## How to Cite

Please cite the original software:

> HMMER software and documentation: http://hmmer.org/

> Eddy SR. *Accelerated profile HMM searches.* PLoS Comput Biol. 2011;7(10):e1002195.
>  doi:[10.1371/journal.pcbi.1002195](https://doi.org/10.1371/journal.pcbi.1002195)

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029


## License

BSD-3-Clause (same as HMMER)
