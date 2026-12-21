# Benchmarks

Rust and C timings for hmmer-pure-rs. Do not treat them as portable: they are
specific to the workload and host, and are used to evaluate the translation.

Benchmarks count only when they are rerun against realistic fixtures, compared
with the bundled C HMMER snapshot, and checked for output agreement.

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
`hmmsim` and `makehmmerdb` are timed and status-checked only.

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

## Results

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

## Policy

- Performance claims must come from `scripts/benchmark_real_world.sh`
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
