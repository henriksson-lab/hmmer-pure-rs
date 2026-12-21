//! hmmconvert — convert HMM files between formats.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::{ArgAction, Parser};

use hmmer_pure_rs::hmmfile::{self, HmmAsciiFormat, HmmOutputFormat};

#[derive(Parser)]
#[command(
    name = "hmmconvert",
    about = "Convert profile HMM file to HMMER3 format"
)]
struct Args {
    /// Output HMMER3 ASCII format
    #[arg(short = 'a', action = ArgAction::SetTrue, conflicts_with_all = ["binary", "hmmer2"])]
    ascii: bool,

    /// Output HMMER3 binary format
    #[arg(short = 'b', action = ArgAction::SetTrue, conflicts_with_all = ["ascii", "hmmer2"])]
    binary: bool,

    /// HMMER2: output backward-compatible HMMER2 ASCII format (ls mode)
    #[arg(short = '2', action = ArgAction::SetTrue, conflicts_with_all = ["ascii", "binary"])]
    hmmer2: bool,

    /// Choose output legacy 3.x file format by name
    #[arg(long = "outfmt", conflicts_with = "hmmer2")]
    outfmt: Option<String>,

    /// HMM file
    hmmfile: PathBuf,
}

/// Entry point for `hmmconvert`: re-emit each HMM in the input file as HMMER3
/// ASCII by default, as a selected legacy HMMER3 format with `--outfmt`,
/// or HMMER3 binary with `-b`.
/// Mirrors the default and binary output paths of `main()` in hmmer/src/hmmconvert.c.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = Args::parse_from(&args);

    // -a/-b/-2 mutual exclusion (C: "-a,-b,-2" toggle group) is enforced at
    // parse time by clap.
    let ascii_format = match args.outfmt.as_deref() {
        Some(outfmt) => HmmAsciiFormat::parse(outfmt).unwrap_or_else(|| {
            // Match C's p7_Fail (hmmer/src/errors.c:48-52): leading "\nError: ",
            // the format string "No such 3.x output format code %s.\n", then a
            // trailing "\n". Net bytes: "\nError: No such 3.x output format code <fmt>.\n\n".
            eprint!("\nError: No such 3.x output format code {outfmt}.\n\n");
            std::process::exit(1);
        }),
        None => HmmAsciiFormat::Hmmer3f,
    };

    let input = crate::subcmd::open_hmm_models(&args.hmmfile).unwrap_or_else(|e| {
        eprintln!("Error reading HMM file: {}", e);
        std::process::exit(1);
    });

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let format = if args.hmmer2 {
        HmmOutputFormat::Hmmer2
    } else if args.binary {
        HmmOutputFormat::Binary(ascii_format)
    } else {
        HmmOutputFormat::Ascii(ascii_format)
    };
    for hmm in input {
        let hmm = match hmm {
            Ok(hmm) => hmm,
            Err(e) => {
                eprintln!("Error reading HMM file: {e}");
                out.flush()
                    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                return std::process::ExitCode::FAILURE;
            }
        };
        if let Err(e) = hmmfile::write_hmms(&mut out, std::slice::from_ref(&hmm), format) {
            let what = match format {
                HmmOutputFormat::Hmmer2 => "HMMER2 HMM",
                HmmOutputFormat::Binary(_) => "binary HMM",
                HmmOutputFormat::Ascii(_) => "HMM",
            };
            eprintln!("Error writing {what}: {e}");
            return std::process::ExitCode::FAILURE;
        }
    }
    out.flush().unwrap_or_else(|e| {
        eprintln!("Error writing HMM: {}", e);
        std::process::exit(1);
    });
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmconvert_parses_c_format_options() {
        let args = Args::try_parse_from(["hmmconvert", "-a", "models.hmm"]).unwrap();
        assert!(args.ascii);
        assert!(!args.binary);

        let args = Args::try_parse_from(["hmmconvert", "-b", "models.hmm"]).unwrap();
        assert!(args.binary);

        let args = Args::try_parse_from(["hmmconvert", "--outfmt", "3/f", "models.hmm"]).unwrap();
        assert_eq!(args.outfmt.as_deref(), Some("3/f"));

        let args = Args::try_parse_from(["hmmconvert", "--outfmt", "3/b", "models.hmm"]).unwrap();
        assert_eq!(args.outfmt.as_deref(), Some("3/b"));
    }

    #[test]
    fn hmmconvert_rejects_format_toggle_conflicts() {
        // C: -a/-b/-2 share toggle group "-a,-b,-2" -> mutually exclusive.
        assert!(Args::try_parse_from(["hmmconvert", "-a", "-b", "models.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmconvert", "-a", "-2", "models.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmconvert", "-b", "-2", "models.hmm"]).is_err());
        // C: --outfmt incompatible with -2.
        assert!(
            Args::try_parse_from(["hmmconvert", "-2", "--outfmt", "3/a", "models.hmm"]).is_err()
        );
    }
}
