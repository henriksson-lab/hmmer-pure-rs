# TODO

Open work only. Deliberate deviations from C are in `BUGS.md`; the larger
planned work is in `REFACTOR_PLAN.md` (Phase 4). The earlier audit log, speed
snapshots, tracehash notes and rejected optimization experiments are in git:
`git show 1edc05e:TODO.md`.

## Parity with C

- **All-X sequence queries**: the score-system lambda differs from C in the
  4th decimal (ill-conditioned Newton/Raphson solve).
- **hmmpgmd: a request starting with a blank line** is taken as an empty
  line of the Rust-only one-line text protocol and answered "BYE"; C skips
  leading white space and parses the request.
- **hmmpgmd `!shutdown`** waits at most 30 s for each worker to stop; C
  waits indefinitely.
- **hmmpgmd on non-Unix**: CPU times in search replies are zero. Unix
  replies use Easel's process CPU timing.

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

## Candidates for a future breaking release

- Let the public scanner constructors defer missing model cutoffs until a
  model reaches the cutoff check, as the C command-line programs do. Today
  constructors and option setters promise eager validation, so callers can
  detect a missing cutoff before scanning.
- Consider explicitly exposing a disk-backed profile database for library
  callers with large pressed databases. Keep the owned `HmmDatabase`
  available for callers that need direct access to every model and profile.
- Consider a strict C-compatible ASCII HMM reader mode, including requiring
  two GA, TC and NC values for amino-acid models. The existing public reader
  accepts a single value and uses it for both cutoffs.
- Consider adding a choice of scoring kernel and optional alignment lengths
  to the library simulation options. Existing callers can construct
  `SimulateOptions` with a struct literal.
