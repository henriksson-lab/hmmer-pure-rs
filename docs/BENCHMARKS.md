# Benchmarks

Rust and C timings for hmmer-pure-rs. Do not treat them as portable: they are
specific to the workload and host, and are used to evaluate the translation.

Benchmarks count only when they are rerun against realistic fixtures, compared
with the bundled C HMMER snapshot, and checked for output agreement.

For an optimized comparison, follow [Reproduce](#reproduce) below.
The search benchmark entry point is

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
`hmmsim` compares the seeded statistics row. `makehmmerdb` compares the binary index.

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

See [REAL_WORLD_FIXTURES.md](REAL_WORLD_FIXTURES.md) for dataset sources and fixture layout. Small
checked-in fixtures remain useful for parity tests and smoke tests, but they
are not representative performance evidence.

## Results on 2026-12-21

These are whole-command measurements on Linux 6.8.0-58-generic, Intel Xeon
Gold 6138, GCC 11.4.0 and rustc 1.98.1. The checkout was based on
`0920e70` with local edits. The bundled C checkout at `9acd8b67` includes
local instrumentation edits. TRACEHASH was off in both builds. The existing
C Makefile used `-O0 -g`, so the comparison uses a clean rebuild in a
separate copy. The previous timing table did not establish equivalent
build flags and should not be used to calculate speedups.

### Reproduce

Use the fixtures in [REAL_WORLD_FIXTURES.md](REAL_WORLD_FIXTURES.md) and
the yeast panel `Pfam-A.first12.hmm`. Run from the repository root with a
fresh destination for the C copy. The release profile uses opt-level 3,
fat LTO and one codegen unit. The checkout's `.cargo/config.toml` enables
`target-cpu=native`. C uses native instructions with FP contraction off to
preserve score rounding. CPU 10 was used here. Choose an available idle
logical CPU and run the suites sequentially.

```bash
set -eu
cargo build --release --locked
cp -a hmmer target/bench-native
(
  cd target/bench-native
  make distclean
  ./configure CFLAGS="-O3 -march=native -ffp-contract=off"
  make -j10
)
gcc -Wall -O2 scripts/benchmark_timer.c -o target/bench-time
export C_HMMER_DIR=target/bench-native/src BENCH_TIMER=target/bench-time
export THREADS=1 SKIP_BUILD=1 ROUNDS=3 LC_ALL=C
out=reports/benchmarks/native/final
for suite in realistic_compare_c utilities real_world; do
  OUT_DIR="$out/$suite" taskset -c 10 "scripts/benchmark_$suite.sh"
done
python3 scripts/benchmark_summary.py "$out"/{utilities,real_world}/results.tsv \
  "$out"/realistic_compare_c/round*/results.tsv
```

The Linux timer uses a monotonic clock around process creation through exit
and `wait4` for CPU time and maximum RSS. Without `BENCH_TIMER` the scripts
still use GNU time. The table gives medians of three runs per implementation,
including startup and file I/O. RSS is the median of per-run peaks in MiB,
not a sum over concurrently resident child processes. Ratios divide the wall
medians. Small differences, especially for commands lasting only a few
milliseconds, can reflect startup and scheduling noise. Each pair ran Rust
first, C first, then Rust first. Both programs inherited the same affinity
including decompression subprocesses. No timed jobs overlapped.

The report root was `reports/benchmarks/native/`. That local directory has
since been deleted; the per-run measurements are kept in
[benchmark-rounds.tsv](benchmark-rounds.tsv), and the paths below show where a
rerun writes its artifacts. The original Rust executable
is saved as `target/bench-before`. Its three-round reports are in `utilities/`,
`real_world/` and `before/round*/`. Use `RUST_HMMER=target/bench-before` and
fresh output directories to repeat the baseline. The preliminary
`realistic_compare_c/round1/` run flagged path and option-order differences
and is excluded. The corrected harness aligns option order and normalizes
the executable prefix in the option header. The C checkout diff is saved
as `bundled-c.patch`.

### Output checks

The search harness checks normalized reports, table rows, domain rows where
applicable and top targets. The yeast comparison checks all seven normalized
full target tables each round. The paired counts were 14 for both Pfam panel
commands, 46 for both protein query commands, 214 for nucleotide search,
219 for indexed nucleotide search and 226 for nucleotide scan. The indexed
and unindexed commands are separate workloads.

Utilities compare text or generated models and alignments, omitting volatile
dates and CPU timing. For press, the three profile streams are compared
byte-for-byte. The SSI index embeds different filenames and is exercised by
fetch or scan. The GECCO harness also cross-reads the two implementations'
databases. Both FM databases are compared byte-for-byte. The yeast search
inputs come from a single preparation per round, with seed 42 for emission
and simulation. The harness records source and prepared input checksums.

### Measurements

[Individual rounds](benchmark-rounds.tsv) include user and system CPU time.
The table uses the `after` rows. The complete comparison in `final/` used
the first optimized binary (saved as `target/pre-rank`). After changing
only FM-index occurrence counting, I repeated the entire yeast comparison
in `rerun/`. Those rows replace the earlier yeast measurements. The other
two suites do not search an FM index. To regenerate this table from the
saved reports, use

```bash
base=reports/benchmarks/native
python3 scripts/benchmark_summary.py "$base"/final/{utilities,real_world}/results.tsv \
  "$base"/rerun/round*/results.tsv
```

Rust had the lower median wall time in 16 of 38 cases before rounding.
All 38 passed the described parity checks in all three rounds. The largest
remaining absolute gaps were Swiss-Prot Pkinase search (0.50 s) and yeast
`jackhmmer` (0.25 s). The largest relative gap was DnaJ masking (44%,
or 0.92 ms). Indexed yeast search finished 11% behind C.

| Case | Rust ms | C ms | Rust/C | Rust MiB | C MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hmmbuild_20aa` | 13.17 | 19.68 | 0.67 | 5.3 | 3.1 |
| `hmmalign_20aa` | 2.26 | 1.79 | 1.26 | 4.7 | 2.8 |
| `hmmstat_gecco_cluster1` | 25.28 | 43.94 | 0.58 | 4.4 | 2.5 |
| `hmmconvert_gecco_cluster1` | 48.79 | 87.73 | 0.56 | 4.1 | 2.5 |
| `hmmlogo_pkinase` | 4.90 | 5.02 | 0.98 | 4.1 | 2.5 |
| `hmmemit_pkinase_N100` | 5.51 | 6.06 | 0.91 | 4.4 | 2.8 |
| `hmmsim_pkinase_N10000` | 717.94 | 822.68 | 0.87 | 5.0 | 3.1 |
| `alimask_20aa_modelrange` | 1.93 | 1.37 | 1.41 | 4.4 | 2.2 |
| `makehmmerdb_dna_target` | 64.73 | 136.74 | 0.47 | 7.0 | 78.8 |
| `hmmpress_gecco_cluster1` | 28.32 | 48.55 | 0.58 | 4.7 | 2.8 |
| `hmmfetch_gecco_cluster1_valid` | 5.87 | 8.28 | 0.71 | 4.1 | 2.5 |
| `hmmsearch_human_pkinase` | 1472.66 | 1466.77 | 1.00 | 11.2 | 15.4 |
| `hmmsearch_sprot_pkinase` | 16672.90 | 16173.00 | 1.03 | 17.2 | 39.4 |
| `phmmer_human_cyh3` | 764.33 | 756.24 | 1.01 | 10.0 | 12.8 |
| `jackhmmer_human_cyh3_N2` | 1837.99 | 1787.46 | 1.03 | 13.5 | 15.2 |
| `hmmscan_gecco_cluster1` | 91.38 | 76.48 | 1.19 | 11.2 | 9.5 |
| `nhmmer_3box_dna_target` | 11.61 | 13.17 | 0.88 | 5.9 | 5.6 |
| `nhmmscan_3box_dna_target` | 11.45 | 10.09 | 1.14 | 6.6 | 4.1 |
| `hmmbuild_pfam_dnaj` | 33.32 | 45.15 | 0.74 | 5.3 | 4.1 |
| `hmmbuild_rfam_trna` | 18.83 | 18.55 | 1.02 | 7.2 | 6.6 |
| `hmmpress_pfam_panel` | 16.53 | 25.64 | 0.64 | 4.4 | 2.8 |
| `hmmpress_rfam` | 2.37 | 1.75 | 1.36 | 4.1 | 2.5 |
| `hmmfetch_pfam_panel` | 2.78 | 2.81 | 0.99 | 4.1 | 2.2 |
| `hmmstat_pfam_panel` | 4.36 | 4.02 | 1.08 | 4.1 | 2.5 |
| `hmmconvert_pfam_dnaj` | 2.55 | 2.56 | 1.00 | 3.8 | 2.5 |
| `hmmlogo_pfam_dnaj` | 2.87 | 2.42 | 1.18 | 4.1 | 2.5 |
| `hmmemit_pfam_dnaj` | 2.41 | 2.30 | 1.05 | 4.1 | 2.8 |
| `hmmalign_pfam_dnaj_emitted` | 3.59 | 3.21 | 1.12 | 5.0 | 3.1 |
| `hmmsim_pfam_dnaj` | 23.72 | 29.37 | 0.81 | 4.7 | 2.5 |
| `alimask_pfam_dnaj` | 3.03 | 2.11 | 1.44 | 4.7 | 2.2 |
| `makehmmerdb_yeast_genome` | 3153.29 | 2980.65 | 1.06 | 115.1 | 166.8 |
| `hmmsearch_pfam_panel_yeast` | 571.08 | 521.35 | 1.10 | 7.9 | 9.4 |
| `hmmscan_pfam_panel_yeast` | 1542.72 | 2593.62 | 0.59 | 7.3 | 5.5 |
| `phmmer_query_yeast` | 1138.06 | 1105.40 | 1.03 | 34.4 | 35.3 |
| `jackhmmer_query_yeast` | 3014.37 | 2762.56 | 1.09 | 63.4 | 50.7 |
| `nhmmer_trna_yeast` | 396.04 | 355.09 | 1.12 | 7.8 | 7.2 |
| `nhmmer_trna_yeast_fm` | 316.97 | 284.64 | 1.11 | 25.7 | 21.9 |
| `nhmmscan_trna_yeast` | 390.81 | 353.68 | 1.11 | 9.6 | 8.1 |

### Changes and remaining gaps

The old protein filter used the single-segment Viterbi (SSV) shortcut only
when a model occupied exactly 17 SIMD stripes. None of the 12 yeast panel
models had that width. The new path computes diagonal maxima without a
horizontal reduction at every residue for widths up to 128, retaining the
existing 17-stripe implementation. It falls back to full MSV when the score
is inconclusive. The short nucleotide filter specializes two through eight
stripes so the compiler can unroll the recurrence. No checks were moved
behind a feature. The new regression test compares scores and saturation
against the full MSV recurrence on the GECCO panel.

The following comparisons isolate the first set of edits, before the
subsequent change to indexed search. They use `before` and `before_rank_change`
for yeast and the two complete runs for the human cases.

| Rust command | Before ms | After ms | Wall reduction |
| --- | ---: | ---: | ---: |
| `hmmsearch_pfam_panel_yeast` | 937.67 | 571.06 | 39% |
| `hmmscan_pfam_panel_yeast` | 1859.34 | 1519.44 | 18% |
| `alimask_pfam_dnaj` | 9.82 | 3.55 | 64% |
| `phmmer_human_cyh3` | 915.20 | 764.33 | 16% |
| `jackhmmer_human_cyh3_N2` | 2224.72 | 1837.99 | 17% |
| `nhmmer_trna_yeast` | 438.77 | 389.66 | 11% |

`alimask` was writing small alignment fragments directly to the file. It
now buffers writes and explicitly checks the final flush. On the DnaJ seed
the first optimized run still cost about 1.4 ms more than C. The nucleotide results are mixed.
Yeast `nhmmscan` increased from 430 to 454 ms while C increased from 351 to
400 ms, so the timings do not establish an absolute speedup for that case.
Use the paired C ratios alongside the before/after numbers. Host throughput
varied between runs.

The human query ratios fell from 1.22 to 1.01 for `phmmer` and 1.20 to
1.03 for `jackhmmer`. Swiss-Prot Pkinase timings overlapped across rounds.
The GECCO scan still took 19% longer than C, up from a 10% gap. Small
utilities often had higher Rust peak RSS. The Swiss-Prot search used 17.2
versus 39.4 MiB, while yeast `jackhmmer` used 63.4 versus 50.7 MiB.

I profiled the two yeast FM commands separately with
`perf record -e cycles:u -F 999` and `perf report --stdio --no-children`
using the saved round-one inputs. About 83% of sampled construction cycles
were inside the Rust divsufsort dependency. No expensive optional diagnostic
was evident. The FM search spent about 28% of sampled cycles in `occ` and
`occ_lt`, which count symbol occurrences in a packed index.

The final change counts matching two-bit codes 32 at a time with a bit
mask and population count, retaining the scalar boundaries. Ten interleaved
Rust pairs on the same saved yeast index reduced the median from 347.47 to
326.93 ms (5.9%). Eight of ten pairs improved and all normalized tables
matched. The local replay script is `reports/benchmarks/native/audit/rank.sh`.
The main table uses the separate three-round comparison against C.

Focused correctness runs used these commands. The FM tests include comparisons
against scalar counts on unaligned intervals and across word boundaries.

```bash
cargo test --locked --lib simd::
cargo test --locked --test hmmsearch_api --test hmmscan_api --test hmmsim_api --test alimask_api --test nucleotide_api
cargo test --locked --lib fm_index::
cargo test --locked --test fmindex_parity --test nucleotide_api
```

## Policy

- Performance claims must come from `scripts/benchmark_real_world.sh`
  for search workloads, `scripts/benchmark_utilities.sh` for utilities, or
  `scripts/benchmark_realistic_compare_c.sh` for the checked yeast suite.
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
