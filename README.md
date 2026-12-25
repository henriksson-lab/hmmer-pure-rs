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

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Benchmarks

Timings against the C programs, and the scripts that produce them, are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Features

- Pure Rust implementation of the HMMER search pipeline, with output matching
  C HMMER 3.4 byte for byte
- SIMD MSV, Viterbi and Forward filters: SSE2 and AVX2 on x86_64, NEON on
  aarch64 / Apple Silicon
- Reads HMMER3 ASCII and binary models, pressed databases, and the sequence
  and alignment formats Easel reads (FASTA, EMBL, GenBank, UniProt, Stockholm,
  A2M, Clustal, PHYLIP, …); sequence files may be gzipped
- `makehmmerdb` writes C's FM-index format, and `nhmmer` searches FM-index
  databases written by either program
- `hmmpgmd` interoperates with C masters, workers and clients
- Library API for every command, on data in memory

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
hmmer pgmd --master --hmmdb database.hmm --cport 51371 --wport 51372
hmmer pgmd --worker 127.0.0.1 --wport 51372
```

`hmmer convert` reads HMMER3 ASCII/binary and HMMER2 ASCII profiles. Use
`-2` to write HMMER2 ASCII.

### hmmsearch flags

```text
Output:       -o, --tblout, --domtblout, --pfamtblout, -A, --noali, --acc, --notextw, --textw
Thresholds:   -E, -T, --domE, --domT, --incE, --incT, --incdomE, --incdomT
Cutoffs:      --cut_ga, --cut_nc, --cut_tc
Filters:      --max, --F1, --F2, --F3, --nobias
Expert:       --nonull2, -Z, --domZ, --seed, --tformat, --cpu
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
- larger out-of-tree benchmark fixtures documented in [docs/REAL_WORLD_FIXTURES.md](docs/REAL_WORLD_FIXTURES.md)

## Architecture

- `alphabet` - DNA/RNA/amino acid alphabets with digital encoding
- `hmm` / `hmmfile` - HMM data structures and file I/O
- `bg` - Null/background model with composition bias filter
- `profile` - Scoring profiles and model configuration
- `simd/sse` - The SSE2 intrinsics the kernels use: `std::arch` on x86_64, NEON on aarch64 (plus AVX2 kernels on x86_64)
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

Deviations from upstream that are kept on purpose are listed in `BUGS.md`;
open work is in `TODO.md` and `REFACTOR_PLAN.md`.

- Every C command-line option is ported (`--mpi` only exists in MPI builds of
  C). Usage and help text use clap's formatting.
- Rust-only additions: an `hmmpgmd` master with no workers searches by
  itself, and it answers a bare sequence line with a plain-text hit list.

Currently supported programs:
- `hmmsearch` - Search HMM(s) against a sequence database
- `hmmbuild` - Build profile HMM(s) from multiple sequence alignments
- `phmmer` - Search a protein sequence against a protein database
- `jackhmmer` - Iteratively search a protein sequence against a database
- `nhmmer` - Search DNA/RNA HMM(s) against a nucleotide database
- `hmmalign` - Align sequences to a profile HMM
- `hmmstat` - Display summary statistics for each HMM
- `hmmemit` - Emit consensus or sampled sequences from HMM
- `hmmsim` - Simulate score distributions from an HMM
- `hmmconvert` - Convert HMM files between ASCII, binary and HMMER2 formats
- `hmmfetch` - Retrieve HMM from a file by name (with SSI index)
- `hmmlogo` - Generate HMM sequence logo data
- `hmmscan` - Search sequence(s) against a profile HMM database
- `nhmmscan` - Search nucleotide sequence(s) against DNA HMM database
- `hmmpress` - Prepare an HMM database for `hmmscan`/`nhmmscan` by writing
  `.h3m/.h3f/.h3p/.h3i` sidecars
- `alimask` - Add mask annotation to an alignment
- `makehmmerdb` - Create FM-index database for nhmmer
- `hmmpgmd` - Search daemon (master and workers) for HMM or sequence
  databases, speaking C's client and worker protocols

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
