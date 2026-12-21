# TODO

Open work only. Deliberate deviations from C are in `BUGS.md`; the larger
planned work is in `REFACTOR_PLAN.md` (Phase 4). The earlier audit log, speed
snapshots, tracehash notes and rejected optimization experiments are in git:
`git show 1edc05e:TODO.md`.

## Parity with C

- **Gzipped alignments** are not decompressed by `msa::MsaFile` (sequence
  files and alignments read as sequence files are). Part of REFACTOR_PLAN 4a.
- **Command-line options** (REFACTOR_PLAN 4b): not every C option is ported
  yet, and an option given twice (`--cpu 1 --cpu 4`) is rejected by clap where
  esl_getopts takes the last value.
- **hmmconvert cannot read HMMER2 model files**; C's `p7_hmmfile` reads them
  (writing them with `-2` works).
- **`BLASTDB` environment path** (`p7_SEQDBENV`): C looks for sequence
  databases there; the port does not.
- **Built models: last-digit COMPO differences** on rare inputs, e.g.
  `hmmer/testsuite/Caudal_act.sto` (one value, `2.84162` vs `2.84163`).
  Calibration (STATS) is identical.
- **All-X sequence queries**: the score-system lambda differs from C in the
  4th decimal (ill-conditioned Newton/Raphson solve).
- **hmmpgmd**: the search reply's user and system CPU times are sent as 0
  (C fills them; elapsed time is sent).

## Not ported

- `p7_GForwardCheckpointed` / `p7_GBackwardCheckpointed` (memory-bounded
  full Forward/Backward). Port them if a long-sequence case makes RSS a
  problem.

## Test coverage

- nhmmer FM-index search: no fixture has a weak reverse-strand hit that only
  C's SSV-FM Crick sweep finds, so that path is checked for "matches C, no
  spurious hits" but not for recovering a Crick-only hit.

## Performance ideas (not tried)

- Split the `make_alignment_display` branch out of `score_domain_envelope`;
  it is dead under `--noali` but compiled into the hot function.
- Have the SIMD `*_with_scratch` parser variants share the `_direct` body
  instead of duplicating it.
- Pass a single borrowed context struct into hoisted pipeline functions;
  earlier `#[inline(never)]` splits with 9-14 arguments lost their I-cache
  gain to register spills.
