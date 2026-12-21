# Known deviations from upstream HMMER

This file records places where hmmer-pure-rs deliberately does **not**
reproduce the behaviour of the tracked upstream commit
(`EddyRivasLab/hmmer@9acd8b6758a0`). Each entry says what C does, what this
port does, and why the difference is kept. Unintended divergences belong in
`TODO.md`, not here.

## An option given twice is an error

C's esl_getopts lets a repeated option override the earlier one
(`--cpu 1 --cpu 4` uses 4 threads). The Rust command line, parsed with clap,
rejects the second occurrence with an error. A repeated option is more likely
a mistake than an intent, and failing loudly is preferred.

## Sequence database lookup with `BLASTDB`

Easel documents `BLASTDB` as a search path for sequence databases. The bundled
C executable failed to locate an ordinary FASTA file present only on that
path. The Rust search commands follow the documented path order, trying the
requested path first and using the first available environment path when
needed.

## Empty terminal diagonals in nucleotide search

Permissive SSV thresholds can yield a zero-length diagonal at the last model
node. The C prefix table has no entry for that position. Rust uses a zero
prefix contribution and still applies the fixed window extension.

## One-node glocal emission

When a glocal sample deletes the only model node on entry, C's common
delete-state advance goes past the end of the model. Rust ends that domain
at the deleted node.

## SSI indexes for gzipped HMM files

The bundled C `hmmfetch --index` can write an SSI for a gzipped HMM file,
but subsequent indexed fetches fail. The Rust CLI rejects indexing compressed
HMM files and supports sequential fetches from them.

## hmmbuild: `-n` is honoured under `--singlemx`; C ignores it

**Upstream behaviour.** `-n <name>` renames the input alignment before the
build (hmmbuild.c:1361-1363). For a normal multi-sequence build `p7_Builder`
copies the alignment name into the model, so `-n` works. Under `--singlemx`,
hmmbuild instead fetches the single sequence out of the alignment and hands it
to `p7_SingleBuilder`, which names the model after the *sequence*
(seqmodel.c:88). The renamed alignment is never consulted, so `-n` reaches the
summary table (which prints `msa->name`, hmmbuild.c:1294) but not the `NAME`
line of the written model:

```sh
$ hmmbuild -n foo --singlemx out.hmm single.sto   # single.sto's one sequence is "q1"
1     foo   1    22    20     1.00  0.660          # table shows foo ...
$ grep ^NAME out.hmm
NAME  q1                                          # ... but the model is still q1
```

**This port.** The summary table prints `foo`, as C does. The model is also
named `foo`: `-n` is applied to the finished model on every build path, so
`NAME  foo` is written. A model built with `-n --singlemx` therefore differs
from C's by its `NAME` line (and anything derived from it, such as `#=GF ID`
in `-A` output downstream).

**Why it is kept.** The C behaviour looks like an oversight rather than a
design choice: `-n` is documented as "name the HMM", and nothing in upstream
depends on `--singlemx` ignoring it. Reproducing it would make the option
silently do nothing in one mode. Anyone who needs a byte-identical C model
here can rename the sequence in the input instead of using `-n`.

Everything else about `--singlemx` naming matches C, including the sequence
name being used (not the alignment name) when `-n` is absent; see
`hmmbuild_singlemx_builds_one_sequence_model_with_gap_options` in
`tests/cli_output_parity.rs`.

## Written models carry no `DATE` line

**Upstream behaviour.** Every build path calls `p7_hmm_SetCtime()`
(seqmodel.c:91, p7_builder.c) and `p7_hmmfile_WriteASCII` then emits
`DATE  <ctime>`, so two otherwise identical builds differ by their timestamp.

**This port.** `ctime` is never set on any build path, so no `DATE` line is
written. Models read from a file keep whatever `DATE` they came with.

**Why it is kept.** Byte-reproducible output is what the golden-file and
C-parity tests depend on; every C comparison in `tests/` already strips
`DATE`. Adding the line would make each fresh build unique for no analytical
benefit. Decision recorded 2026-09-19.

## Score-system errors are reported before input-file errors

**Upstream behaviour.** hmmbuild, phmmer, jackhmmer and nhmmer open their
input files first and only then call `p7_builder_{Load,Set}ScoreSystem()`
(e.g. nhmmer.c:892-894, hmmbuild.c:595-597). With both a bad `--mx` and a
missing input file, C reports the file error.

**This port.** The score system is validated up front, so the same command
line reports the `--mx`/`--mxfile` error. The message text matches C; only
the precedence differs, and only when two errors are present at once.

**Why it is kept.** Error precedence between independent failures is not
part of the translation's scope. Decision recorded 2026-09-19.

## hmmpress accepts gzipped HMM input

C rejects gzipped inputs to `hmmpress`. The Rust CLI can press a gzip file
because it stores model offsets in its uncompressed `.h3m` output. The
sidecar names append their normal suffixes to the supplied path, so pressing
`models.hmm.gz` creates `models.hmm.gz.h3m` and the other sidecars.

## hmmpress validates staged sidecars before replacing a database

C opens sidecars directly for writing. The Rust CLI stages and validates the
complete set first so a malformed model or index leaves an existing database
usable. Forced replacement requires existing sidecars to be regular files,
since publication replaces their directory entries. C follows symlinks when
opening sidecars for writing.
