//! Command-line entry points for HMMER subcommands.
//!
//! Each `run`/`run_os` function expects an argument vector including the
//! program name. These entry points can terminate the process and perform
//! file and standard-stream I/O; use the other crate modules for library calls.

// CLI code: these modules are rewritten as thin wrappers during the refactor
// (REFACTOR_PLAN.md); until then they are exempt from the library no-panic lints.
#![allow(
    // Options structs are #[non_exhaustive]: the CLI sets fields on a default
    // value, as library users must.
    clippy::field_reassign_with_default,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented
)]

pub mod alimask;
pub mod hmmalign;
pub mod hmmbuild;
pub mod hmmconvert;
pub mod hmmemit;
pub mod hmmfetch;
pub mod hmmlogo;
pub mod hmmpgmd;
pub mod hmmpress;
pub mod hmmscan;
pub mod hmmsearch;
pub mod hmmsim;
pub mod hmmstat;
pub mod jackhmmer;
pub mod makehmmerdb;
pub mod nhmmer;
pub mod nhmmscan;
pub mod phmmer;

/// HMMER prefers a pressed model file over its ASCII source, even when the
/// source has been removed. Keep that CLI lookup separate from library
/// readers that open the exact path given by their caller.
pub(crate) fn resolve_hmm_cli_path(
    path: &std::path::Path,
) -> crate::errors::HmmerResult<std::borrow::Cow<'_, std::path::Path>> {
    use std::borrow::Cow;
    use std::fs::File;

    if path == std::path::Path::new("-") || path.extension().is_some_and(|ext| ext == "gz") {
        return Ok(Cow::Borrowed(path));
    }

    let [h3f, h3p, h3i, h3m] = crate::pressed::pressed_sidecar_paths(path);
    if !h3m.try_exists()? {
        return Ok(Cow::Borrowed(path));
    }
    for sidecar in [h3f, h3p] {
        File::open(&sidecar).map_err(|error| {
            crate::errors::HmmerError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "Opened pressed HMM file {}, but could not read {}: {error}",
                    h3m.display(),
                    sidecar.display()
                ),
            ))
        })?;
    }
    crate::ssi::check_ssi_header(&h3i)?;
    Ok(Cow::Owned(h3m))
}

pub(crate) fn open_hmm_models(
    path: &std::path::Path,
) -> crate::errors::HmmerResult<crate::hmmfile::HmmReader<'static>> {
    let reader = if path == std::path::Path::new("-") {
        crate::hmmfile::HmmReader::new(std::io::stdin().lock())
    } else {
        crate::hmmfile::HmmReader::open(&resolve_hmm_cli_path(path)?)
    }?;
    Ok(reader.require_uniform_binary_format())
}

/// Locate the unsuffixed database used by C's scan commands. Search the
/// source paths first and look for a pressed-only database if none opens.
pub(crate) fn resolve_scan_database_path(
    path: &std::path::Path,
) -> std::borrow::Cow<'_, std::path::Path> {
    use std::borrow::Cow;

    let Some(search) = std::env::var_os("PFAMDB") else {
        return Cow::Borrowed(path);
    };
    if path == std::path::Path::new("-")
        || path.extension().is_some_and(|ext| ext == "gz")
        || can_open_database(path)
    {
        return Cow::Borrowed(path);
    }

    let candidates = || database_paths_from_env(path, &search);
    if let Some(source) = candidates().find(|candidate| can_open_database(candidate)) {
        return Cow::Owned(source);
    }
    let pressed = |candidate: &std::path::Path| {
        can_open_database(&crate::pressed::pressed_h3m_path(candidate))
    };
    if pressed(path) {
        return Cow::Borrowed(path);
    }
    let candidate = candidates().find(|candidate| pressed(candidate));
    candidate.map_or(Cow::Borrowed(path), Cow::Owned)
}

/// Sequence database lookup used by the search CLIs. An openable local file
/// takes precedence even if parsing later rejects its contents.
pub(crate) fn resolve_sequence_database_path(
    path: &std::path::Path,
) -> std::borrow::Cow<'_, std::path::Path> {
    use std::{borrow::Cow, path::Path};

    let Some(search) = std::env::var_os("BLASTDB") else {
        return Cow::Borrowed(path);
    };
    if path == Path::new("-") || can_open_database(path) {
        return Cow::Borrowed(path);
    }
    let candidate =
        database_paths_from_env(path, &search).find(|candidate| can_open_database(candidate));
    candidate.map_or(Cow::Borrowed(path), Cow::Owned)
}

fn database_paths_from_env<'a>(
    path: &'a std::path::Path,
    search: &'a std::ffi::OsStr,
) -> impl Iterator<Item = std::path::PathBuf> + 'a {
    std::env::split_paths(search).map(move |dir| {
        // Easel concatenates the parts with a separator even for an empty
        // directory or an absolute filename.
        let mut candidate = dir.into_os_string();
        candidate.push(std::path::MAIN_SEPARATOR_STR);
        candidate.push(path);
        std::path::PathBuf::from(candidate)
    })
}

fn can_open_database(path: &std::path::Path) -> bool {
    // Let the real reader open special files. Probing a pipe would consume
    // its first writer connection.
    std::fs::metadata(path).is_ok_and(|info| !info.is_file() || std::fs::File::open(path).is_ok())
}

/// `println!` that reports a failed write to stdout (a full disk, a closed
/// pipe) with [`exit_on_write_error`] instead of panicking.
macro_rules! outln {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        if let Err(e) = writeln!(std::io::stdout(), $($arg)*) {
            $crate::subcmd::exit_on_write_error(e);
        }
    }};
}
pub(crate) use outln;

/// `print!` that reports a failed write to stdout with
/// [`exit_on_write_error`] instead of panicking.
macro_rules! outp {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        if let Err(e) = write!(std::io::stdout(), $($arg)*) {
            $crate::subcmd::exit_on_write_error(e);
        }
    }};
}
pub(crate) use outp;

/// Report a failed write to an output file or stream and exit, as C's
/// `ESL_EXCEPTION_SYS(eslEWRITE, "write failed")` does.
pub(crate) fn exit_on_write_error(e: std::io::Error) -> ! {
    eprintln!("Error: write failed: {e}");
    std::process::exit(1);
}

/// Report a library error and exit, as the subcommands do for failures that
/// valid input cannot cause.
pub(crate) fn exit_on_error(e: hmmer_pure_rs::errors::HmmerError) -> ! {
    eprintln!("Error: {e}");
    std::process::exit(1);
}

/// The message of a library error without its category prefix, for CLI
/// messages that predate `HmmerError` (e.g. "GA cutoff not set in model").
pub(crate) fn error_detail(e: &hmmer_pure_rs::errors::HmmerError) -> String {
    use hmmer_pure_rs::errors::HmmerError;
    match e {
        HmmerError::MissingCutoff(m)
        | HmmerError::General(m)
        | HmmerError::Format(m)
        | HmmerError::InvalidArg(m) => m.clone(),
        other => other.to_string(),
    }
}

/// The provenance footer for tabular output files, with the working directory
/// and date of this run (C `p7_tophits_TabularTail` looks them up itself).
pub(crate) fn table_tail(
    program: &str,
    pipeline_mode: &str,
    query_file: &std::path::Path,
    target_file: &std::path::Path,
    cmdline: &str,
) -> crate::report::TableTail {
    crate::report::TableTail {
        program: program.to_string(),
        pipeline_mode: pipeline_mode.to_string(),
        query_file: query_file.display().to_string(),
        target_file: target_file.display().to_string(),
        cmdline: cmdline.to_string(),
        current_dir: std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        date: crate::output::format_hmmer_date(std::time::SystemTime::now()),
    }
}

/// C: esl_msafile_OpenFailure, esl_msafile_ReadFailure
/// (hmmer/easel/esl_msafile.c)
///
/// Report a failure to open or read an alignment file as C does and exit
/// with Easel's status: 6 (file not found), 25 (format not guessed), 26
/// (alphabet not guessed), 7 (parse error) or 3 (no alignment).
pub(crate) fn exit_msafile_error(e: &hmmer_pure_rs::msa::MsaFileError) -> ! {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    eprint!("{}", e.report());
    std::process::exit(e.exit_status())
}

/// Report an error from opening or reading an alignment file: an
/// [`HmmerError::MsaFile`](hmmer_pure_rs::errors::HmmerError::MsaFile) as C
/// does ([`exit_msafile_error`]), anything else as [`exit_on_error`] does.
pub(crate) fn exit_on_msa_error(e: hmmer_pure_rs::errors::HmmerError) -> ! {
    match e {
        hmmer_pure_rs::errors::HmmerError::MsaFile(m) => exit_msafile_error(&m),
        other => exit_on_error(other),
    }
}

/// C: p7_Fail (hmmer/src/errors.c)
///
/// Print `msg` as HMMER's user-error handler does (`"\nError: "`, the
/// message, a newline, on stderr) and exit with status 1. Stdout is flushed
/// first, as C's exit() flushes it; callers holding their own buffered
/// writer must flush it before calling.
pub(crate) fn p7_fail(msg: impl AsRef<[u8]>) -> ! {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(b"\nError: ");
    let _ = err.write_all(msg.as_ref());
    let _ = err.write_all(b"\n");
    let _ = err.flush();
    std::process::exit(1)
}

/// C: esl_fatal (hmmer/easel/easel.c)
///
/// Print `msg` and a newline on stderr and exit with status 1, flushing
/// stdout first as [`p7_fail`] does.
pub(crate) fn esl_fatal(msg: impl AsRef<[u8]>) -> ! {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(msg.as_ref());
    let _ = err.write_all(b"\n");
    let _ = err.flush();
    std::process::exit(1)
}

/// C: none (Rust-only).
///
/// How a program words a failure to open a sequence file: the two sets of
/// messages HMMER's programs use after `esl_sqfile_Open`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeqOpenWording {
    /// "Failed to open sequence file %s for reading" / "Sequence file %s is
    /// empty or misformatted" (queries, and hmmsearch's targets).
    Sequence,
    /// "Failed to open target sequence database %s for reading" / "Target
    /// sequence database file %s is empty or misformatted" (phmmer,
    /// jackhmmer and nhmmer targets).
    TargetDatabase,
}

/// C: the `esl_sqfile_Open` failure checks of hmmsearch.c, phmmer.c,
/// jackhmmer.c, hmmscan.c, nhmmscan.c and hmmalign.c
///
/// Report a failure to open the sequence file `file` as those programs do
/// (with [`p7_fail`]) and exit 1.
pub(crate) fn exit_seqfile_open_error(
    e: hmmer_pure_rs::errors::HmmerError,
    file: &str,
    wording: SeqOpenWording,
) -> ! {
    use hmmer_pure_rs::sequence::SeqFileErrorKind;
    let hmmer_pure_rs::errors::HmmerError::SeqFile(se) = e else {
        exit_on_error(e)
    };
    let target = wording == SeqOpenWording::TargetDatabase;
    match se.kind {
        SeqFileErrorKind::NotFound if target => p7_fail(format!(
            "Failed to open target sequence database {file} for reading\n"
        )),
        SeqFileErrorKind::NotFound => {
            p7_fail(format!("Failed to open sequence file {file} for reading\n"))
        }
        SeqFileErrorKind::BadFormat if target => p7_fail(format!(
            "Target sequence database file {file} is empty or misformatted\n"
        )),
        SeqFileErrorKind::BadFormat => {
            p7_fail(format!("Sequence file {file} is empty or misformatted\n"))
        }
        _ if target => p7_fail(format!(
            "Unexpected error {} opening target sequence database file {file}\n",
            se.exit_status()
        )),
        _ => p7_fail(format!(
            "Unexpected error {} opening sequence file {file}\n",
            se.exit_status()
        )),
    }
}

/// C: the "Parse failed (sequence file %s):\n%s\n" messages of the HMMER programs
///
/// The text of C's `"Parse failed (sequence file %s):\n%s\n"` for a read
/// error, with the message's bytes as C prints them.
pub(crate) fn seqfile_parse_failed_text(se: &hmmer_pure_rs::sequence::SeqFileError) -> Vec<u8> {
    let mut msg = format!("Parse failed (sequence file {}):\n", se.file).into_bytes();
    msg.extend_from_slice(se.message_bytes());
    msg.push(b'\n');
    msg
}

/// C: the `esl_sqio_Read` failure checks of the HMMER programs
///
/// Report a failure to read a sequence file as C does: a parse error as
/// `"Parse failed (sequence file %s):\n%s\n"`, through [`p7_fail`] when
/// `p7` or else [`esl_fatal`]; anything else as "Unexpected error %d
/// reading sequence file %s". Exits 1.
pub(crate) fn exit_seqfile_read_error(
    e: hmmer_pure_rs::errors::HmmerError,
    file: &str,
    p7: bool,
) -> ! {
    let text = match &e {
        hmmer_pure_rs::errors::HmmerError::SeqFile(se)
            if se.kind == hmmer_pure_rs::sequence::SeqFileErrorKind::Parse =>
        {
            seqfile_parse_failed_text(se)
        }
        hmmer_pure_rs::errors::HmmerError::SeqFile(se) => format!(
            "Unexpected error {} reading sequence file {file}",
            se.exit_status()
        )
        .into_bytes(),
        _ => exit_on_error(e),
    };
    if p7 {
        p7_fail(text)
    } else {
        esl_fatal(text)
    }
}

/// An option as given on the command line.
#[derive(Clone, Copy)]
pub(crate) enum RawOption<'a> {
    /// An option that takes no value.
    Flag,
    /// An option with its value string, as typed.
    Value(&'a str),
}

/// C: process_longopt / get_optidx_abbrev (esl_getopts.c)
///
/// Easel accepts any unambiguous prefix of a long option (`--domtbl` for
/// `--domtblout`) and an exact name even when it is also a prefix of another.
/// Rewrites each abbreviated long option in `raw` (program name first) to its
/// full name, so clap and [`GivenOptions`] see what C sees. Values of options
/// that take one are skipped, never taken for options. Hidden options (Rust's
/// emulations of C rejections) and clap's own `--help`/`--version` match only
/// exactly. An ambiguous prefix fails as in C: the message, then exit 1. An
/// unknown option is left for clap to reject.
pub(crate) fn expand_long_option_abbrevs(cmd: &clap::Command, raw: Vec<String>) -> Vec<String> {
    expand_long_option_abbrevs_os(cmd, raw.into_iter().map(Into::into).collect())
        .into_iter()
        .map(|a| a.into_string().unwrap_or_default())
        .collect()
}

/// C: none (Rust-only). [`expand_long_option_abbrevs`] for arguments that
/// need not be UTF-8 (file names); non-UTF-8 arguments pass through as is.
pub(crate) fn expand_long_option_abbrevs_os(
    cmd: &clap::Command,
    raw: Vec<std::ffi::OsString>,
) -> Vec<std::ffi::OsString> {
    let mut long: Vec<(&str, bool, bool)> = Vec::new(); // (name, takes value, abbreviable)
    let mut short: Vec<(char, bool)> = Vec::new();
    for arg in cmd.get_arguments() {
        let takes_value = arg.get_action().takes_values();
        if let Some(l) = arg.get_long() {
            let abbreviable = !arg.is_hide_set() && l != "help" && l != "version";
            long.push((l, takes_value, abbreviable));
        }
        if let Some(c) = arg.get_short() {
            short.push((c, takes_value));
        }
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut iter = raw.into_iter();
    if let Some(program) = iter.next() {
        out.push(program);
    }
    while let Some(arg) = iter.next() {
        let Some(text) = arg.to_str() else {
            out.push(arg);
            continue;
        };
        if text == "--" {
            out.push(arg);
            out.extend(iter);
            break;
        }
        if let Some(body) = text.strip_prefix("--") {
            let (name, inline) = match body.split_once('=') {
                Some((n, v)) => (n, Some(v)),
                None => (body, None),
            };
            let exact = long.iter().find(|(l, _, _)| *l == name);
            let matched = match exact {
                Some(&(l, takes_value, _)) => Some((l, takes_value)),
                None => {
                    let mut hits = long
                        .iter()
                        .filter(|(l, _, abbreviable)| *abbreviable && l.starts_with(name));
                    match (hits.next(), hits.next()) {
                        (Some(&(l, takes_value, _)), None) => Some((l, takes_value)),
                        (Some(_), Some(_)) => {
                            let shown: String = text.chars().take(24).collect();
                            // C prints command-line errors on stdout.
                            println!(
                                "Failed to parse command line: Abbreviated option \"{shown}\" is ambiguous."
                            );
                            std::process::exit(1);
                        }
                        _ => None,
                    }
                }
            };
            match matched {
                Some((full, takes_value)) => {
                    out.push(
                        match inline {
                            Some(v) => format!("--{full}={v}"),
                            None => format!("--{full}"),
                        }
                        .into(),
                    );
                    if takes_value && inline.is_none() {
                        out.extend(iter.next());
                    }
                }
                None => out.push(arg),
            }
            continue;
        }
        // A short option (or a cluster): skip a separate value if its last
        // option takes one and none is attached.
        let separate_value = text.strip_prefix('-').is_some_and(|body| {
            let mut chars = body.chars();
            match chars
                .next()
                .and_then(|c| short.iter().find(|(s, _)| *s == c))
            {
                Some(&(_, true)) => chars.as_str().is_empty(),
                _ => false,
            }
        });
        out.push(arg);
        if separate_value {
            out.extend(iter.next());
        }
    }
    out
}

/// The options given on a command line, as text, for the ports of C's
/// `output_header()` functions, which print one line per option that
/// `esl_opt_IsUsed` reports.
pub(crate) struct GivenOptions<'a> {
    /// `(name, value)` for each option occurrence, in command-line order.
    given: Vec<(String, RawOption<'a>)>,
}

impl<'a> GivenOptions<'a> {
    /// C: none (Rust-only). Collects the options in `raw` (the program name,
    /// then the arguments) that `cmd` knows: `--name value`, `--name=value`,
    /// `-X value`, `-Xvalue` and `-X=value`. `cmd` tells which options take a
    /// value, so an option's value is never mistaken for an option.
    pub(crate) fn new(cmd: &clap::Command, raw: &'a [String]) -> Self {
        let mut long: Vec<(&str, bool)> = Vec::new();
        let mut short: Vec<(char, bool)> = Vec::new();
        for arg in cmd.get_arguments() {
            let takes_value = arg.get_action().takes_values();
            if let Some(l) = arg.get_long() {
                long.push((l, takes_value));
            }
            if let Some(s) = arg.get_short() {
                short.push((s, takes_value));
            }
        }
        let mut given = Vec::new();
        let mut i = 1;
        while i < raw.len() {
            let arg = raw[i].as_str();
            i += 1;
            if arg == "--" {
                break;
            }
            let (name, takes_value, inline) = if let Some(body) = arg.strip_prefix("--") {
                let (name, inline) = match body.split_once('=') {
                    Some((n, v)) => (n, Some(v)),
                    None => (body, None),
                };
                let Some(&(_, takes_value)) = long.iter().find(|(l, _)| *l == name) else {
                    continue;
                };
                (format!("--{name}"), takes_value, inline)
            } else if let Some(body) = arg.strip_prefix('-') {
                let mut chars = body.chars();
                let Some(c) = chars.next() else { continue };
                let Some(&(_, takes_value)) = short.iter().find(|(s, _)| *s == c) else {
                    continue;
                };
                let rest = chars.as_str();
                let inline = (!rest.is_empty()).then(|| rest.strip_prefix('=').unwrap_or(rest));
                (format!("-{c}"), takes_value, inline)
            } else {
                continue;
            };
            let value = if !takes_value {
                RawOption::Flag
            } else if let Some(v) = inline {
                RawOption::Value(v)
            } else if let Some(v) = raw.get(i) {
                i += 1;
                RawOption::Value(v.as_str())
            } else {
                continue;
            };
            given.push((name, value));
        }
        Self { given }
    }

    /// C: none (Rust-only). The last occurrence of option `name`.
    fn get(&self, name: &str) -> Option<RawOption<'a>> {
        self.given
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|&(_, v)| v)
    }

    /// C: esl_opt_IsUsed (easel/esl_getopts.c). Whether option `name` was
    /// given with a value other than its default string `default` (compared
    /// as text, so `-E 10` counts as used against a default of `"10.0"`).
    /// A flag counts as used unless it is on by default (`Some(..)`).
    pub(crate) fn is_used(&self, name: &str, default: Option<&str>) -> bool {
        match self.get(name) {
            Some(RawOption::Flag) => default.is_none(),
            Some(RawOption::Value(v)) => default != Some(v),
            None => false,
        }
    }

    /// C: esl_opt_GetString (easel/esl_getopts.c), for an option given on
    /// the command line; empty if it was not.
    pub(crate) fn string(&self, name: &str) -> &'a str {
        match self.get(name) {
            Some(RawOption::Value(v)) => v,
            _ => "",
        }
    }

    /// C: esl_opt_GetReal (easel/esl_getopts.c): the value as a double
    /// (clap has already rejected values that are not numbers).
    pub(crate) fn real(&self, name: &str) -> f64 {
        self.string(name).trim().parse().unwrap_or(0.0)
    }

    /// C: esl_opt_GetInteger (easel/esl_getopts.c): the value as an integer.
    pub(crate) fn integer(&self, name: &str) -> i64 {
        self.string(name).trim().parse().unwrap_or(0)
    }

    /// C: the `--seed` lines of every search program's output_header (e.g.
    /// hmmer/src/hmmsearch.c). C writes `if (seed == 0 && fprintf(..) < 0)
    /// ...; else if (fprintf(..) < 0)`: the first fprintf succeeds, so for
    /// seed 0 the "set to" line follows the "one-time arbitrary" line.
    pub(crate) fn write_seed_lines(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        if self.is_used("--seed", Some("42")) {
            let seed = self.integer("--seed");
            if seed == 0 {
                writeln!(out, "# random number seed:              one-time arbitrary")?;
            }
            writeln!(out, "# random number seed set to:       {seed}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum CpuArgError {
    NotInteger,
    OutOfRange,
}

fn cpu_count(input: &str) -> Result<usize, CpuArgError> {
    use std::num::IntErrorKind;
    let value = input.trim_matches(|c: char| c.is_ascii_whitespace());
    let count = value.parse::<i32>().map_err(|error| match error.kind() {
        IntErrorKind::PosOverflow | IntErrorKind::NegOverflow => CpuArgError::OutOfRange,
        _ => CpuArgError::NotInteger,
    })?;
    usize::try_from(count).map_err(|_| CpuArgError::OutOfRange)
}

pub(crate) fn parse_cpu(input: &str) -> Result<usize, String> {
    cpu_count(input).map_err(|error| match error {
        CpuArgError::NotInteger => "expected an integer CPU count".into(),
        CpuArgError::OutOfRange => "CPU count must be between 0 and 2147483647".into(),
    })
}

/// Cap a CLI request like Easel's esl_threads_GetCPUCount. On Unix this is
/// the system's online logical CPU count, independent of process affinity.
pub(crate) fn cap_worker_threads(requested: usize) -> usize {
    if requested == 0 {
        return 0;
    }
    // sysconf queries the configured CPU count and borrows no memory.
    #[cfg(unix)]
    let online = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(1) as usize;
    #[cfg(not(unix))]
    let online = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    requested.min(online)
}

/// Easel validates environment options first, then lets an explicit option
/// override them. Resolve command-line abbreviations before looking for a
/// CPU override so a single `--cp` behaves the same as `--cpu`.
pub(crate) fn prepare_cpu_args(cmd: &clap::Command, raw: Vec<String>) -> Vec<String> {
    let env = std::env::var_os("HMMER_NCPU");
    if let Some(value) = &env {
        if let Err(error) = cpu_count(&value.to_string_lossy()) {
            cpu_environment_error(
                cmd,
                raw.first().map_or(cmd.get_name(), String::as_str),
                value,
                error,
            );
        }
    }
    let mut args = expand_long_option_abbrevs(cmd, raw);
    if let Some(value) = env {
        if GivenOptions::new(cmd, &args).get("--cpu").is_none() {
            args.insert(
                usize::from(!args.is_empty()),
                format!("--cpu={}", value.to_string_lossy()),
            );
        }
    }
    args
}

fn cpu_environment_error(
    cmd: &clap::Command,
    invocation: &str,
    value: &std::ffi::OsStr,
    error: CpuArgError,
) -> ! {
    let name = cmd.get_name();
    let value = value.as_encoded_bytes();
    let value = String::from_utf8_lossy(&value[..value.len().min(24)]);
    let message = match error {
        CpuArgError::NotInteger => format!("Option --cpu takes integer arg; got {value} in env"),
        CpuArgError::OutOfRange => {
            format!("option --cpu takes integer arg in range n>=0; got {value} in env")
        }
    };
    let message = if name == "hmmbuild" {
        format!("Failed to process environment:\n{message}")
    } else {
        format!("Failed to process environment: {message}")
    };
    exit_with_cli_usage(name, invocation, &message)
}

pub(crate) fn exit_with_cli_usage(name: &str, invocation: &str, message: &str) -> ! {
    let usage = match name {
        "hmmbuild" => "[-options] <hmmfile_out> <msafile>",
        "hmmsearch" => "[options] <hmmfile> <seqdb>",
        "hmmscan" | "nhmmscan" => "[-options] <hmmdb> <seqfile>",
        "nhmmer" => "[options] <query hmmfile|alignfile|seqfile> <target seqfile>",
        _ => "[-options] <seqfile> <seqdb>",
    };
    outln!("{message}");
    outln!("Usage: {name} {usage}\n");
    match name {
        "hmmbuild" => {
            outln!("where basic options are:\n  -h     : show brief help on version and usage\n  -n <s> : name the HMM <s>\n  -o <f> : direct summary output to file <f>, not stdout\n  -O <f> : resave annotated, possibly modified MSA to file <f>\n");
            outln!("To see more help on other available options, do:\n  {invocation} -h\n");
        }
        "jackhmmer" => {
            outln!("where basic options are:\n  -h     : show brief help on version and usage\n  -N <n> : set maximum number of iterations to <n>  [5]  (n>0)\n");
            outln!("To see more help on available options, do {invocation} -h\n");
        }
        _ => {
            let category = if matches!(name, "hmmsearch" | "hmmscan" | "nhmmscan") {
                "most common"
            } else {
                "basic"
            };
            outln!("where {category} options are:\n  -h : show brief help on version and usage\n");
            outln!("To see more help on available options, do {invocation} -h\n");
        }
    }
    std::process::exit(1)
}

/// The rule that closes the banner and the option header of every search
/// program (C: p7_banner and output_header).
pub(crate) const HEADER_RULE: &str =
    "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -";
