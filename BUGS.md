# Known deviations from upstream HMMER

This file records places where hmmer-pure-rs deliberately does **not**
reproduce the behaviour of the tracked upstream commit
(`EddyRivasLab/hmmer@9acd8b6758a0`). Each entry says what C does, what this
port does, and why the difference is kept. Unintended divergences belong in
`TODO.md`, not here.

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

## No `# CPU time:` / `# Mc/sec:` footer

C ends search reports with timing lines. They change on every run, so the
Rust programs leave them out; everything else in the statistics block is
written as C writes it.

## The `# Date:` line is in UTC

C formats the date at the end of tabular output with `ctime`, in the local
time zone. Rust formats the same fields in UTC, so the line does not depend
on the machine's time zone setting.

## A truncated last record is an error

When an HMM file lacks the final `//`, an HMMER2 file is cut short, or a
gzipped input ends mid-stream, C silently drops the incomplete record (or
warns about the gzip stream) and exits 0. Rust reports the truncation and
exits 1, so a damaged database is not mistaken for a smaller one.

## Inputs that crash C are errors

Where C aborts or crashes, Rust returns an ordinary error (exit 1): a
target longer than 100,000 residues, HMMs with impossible sizes, empty
`.h3p` files, Phylip files with zero sequences, writes to a full disk, and
an FM index built with `makehmmerdb --fwd_only`. `hmmbuild --eentexp` and
`hmmsim --fwd` on a one-node model, which C aborts on, produce a result.

## nhmmer `--qsingle_seqs`: rare one-step PP differences

When the query is built from single sequences, a posterior-probability
character in an alignment's PP line can differ by one step at the `*`/`9`
boundary (2 of about 22,000 lines in an audit). This is floating-point
noise in building the single-sequence model; hits, scores and coordinates
are identical.

## hmmpgmd: error replies and request framing

- C answers "Incorrect number of command line arguments." and "A HMM cannot
  be used to search a hmm database" with status 0, because the status
  variable still holds an earlier result, so a client reads the message as
  search results. Rust sends the same text with status 1 (eslFAIL).
- When a client's search options fail to parse, the C master reads the
  error buffer through a NULL pointer and crashes. Rust replies with status
  15 (eslESYNTAX) and "Failed to parse options string: <message>", the
  message Easel's getopts produces.
- C treats whatever one `read()` returns as one request when it ends in
  `//`, so two requests sent without waiting get one reply. Rust answers
  each request in order.
- Rust refuses a request larger than 64 MiB (C has no limit) with status 1,
  then reads and discards the rest so the client receives the error.

## Non-UTF-8 text in HMM files

C reads the text fields of an HMM file (NAME, DESC, COM, ...) as bytes.
The Rust reader accepts non-UTF-8 bytes there but stores the fields as
Unicode, replacing each invalid byte with U+FFFD, so `hmmconvert` and
`hmmfetch` write `EF BF BD` where C copies the original byte.

## HMM file error details

- A non-empty HMM file holding only blank or comment lines is reported as
  "File exists, but appears to be empty?"; C reports an internal
  fileparser error.
- hmmemit and hmmalign show the parser's own reason after "Bad file format
  in HMM file X:"; the Rust wording of that reason differs from C's.
- When `hmmpress` or `hmmfetch --index` fails on a malformed file, C leaves
  an empty `.h3i` or `.ssi` behind; Rust leaves nothing (except for the
  mixed-alphabet `hmmfetch --index` case, which copies C).

## `# Option settings:` starts with the program name

The provenance line at the end of tabular output starts with the program
name (`hmmsearch`), not the full path the program was run as. The options
follow in C's option-table order, as `esl_opt_SpoofCmdline` writes them.
