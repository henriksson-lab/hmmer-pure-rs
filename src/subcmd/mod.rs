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
