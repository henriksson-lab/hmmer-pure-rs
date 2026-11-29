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
#[cfg(unix)]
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

/// C: esl_msafile_DecodeFormat (hmmer/easel/esl_msafile.c)
pub(crate) fn decode_msa_format(format: hmmer_pure_rs::msa::MsaFormat) -> &'static str {
    use hmmer_pure_rs::msa::MsaFormat;
    match format {
        MsaFormat::Stockholm => "Stockholm",
        MsaFormat::Pfam => "Pfam",
        MsaFormat::A2m => "UCSC A2M",
        MsaFormat::Psiblast => "PSI-BLAST",
        MsaFormat::Selex => "SELEX",
        MsaFormat::Afa => "aligned FASTA",
        MsaFormat::Clustal => "Clustal",
        MsaFormat::ClustalLike => "Clustal-like",
        MsaFormat::Phylip => "PHYLIP (interleaved)",
        MsaFormat::Phylips => "PHYLIP (sequential)",
    }
}

/// C: esl_msafile_OpenFailure for eslENOALPHABET (hmmer/easel/esl_msafile.c):
/// the alignment file's alphabet could not be guessed. Exits with Easel's
/// status code 26.
pub(crate) fn exit_alphabet_guess_failure(
    file: &std::path::Path,
    format: hmmer_pure_rs::msa::MsaFormat,
) -> ! {
    eprintln!("Alignment input open failed.");
    eprintln!("   couldn't guess alphabet (maybe try --dna/--rna/--amino if available)");
    eprintln!("   while reading file {}", file.display());
    eprintln!("   while parsing for {} format", decode_msa_format(format));
    std::process::exit(26)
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

/// The rule that closes the banner and the option header of every search
/// program (C: p7_banner and output_header).
pub(crate) const HEADER_RULE: &str =
    "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -";
