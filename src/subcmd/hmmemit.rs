//! hmmemit — sample or emit sequences from an HMM.

#![allow(clippy::if_same_then_else, clippy::needless_range_loop)]

use std::io::Write;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{ArgAction, FromArgMatches, Parser};

use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::emit::{consensus, fancy_consensus, EmitSource, Emitter};
use hmmer_pure_rs::msa;
use hmmer_pure_rs::profile::SearchMode;
use hmmer_pure_rs::util::random::MersenneTwister;

#[derive(Parser)]
#[command(
    name = "hmmemit",
    about = "Sample or emit sequences from a profile HMM"
)]
struct Args {
    /// Direct output to file, not stdout
    #[arg(short = 'o')]
    outfile: Option<PathBuf>,

    /// HMM file
    hmmfile: PathBuf,

    /// Emit alignment
    #[arg(short = 'a', action = ArgAction::SetTrue,
          conflicts_with_all = ["consensus", "fancy_consensus", "profile"])]
    alignment: bool,

    /// Emit consensus sequence
    // C (hmmemit.c:32): -c is short-only (no long form). Do NOT add `long`.
    #[arg(short = 'c', action = ArgAction::SetTrue,
          conflicts_with_all = ["alignment", "fancy_consensus", "profile"])]
    consensus: bool,

    /// Emit fancy consensus sequence
    #[arg(short = 'C', action = ArgAction::SetTrue,
          conflicts_with_all = ["alignment", "consensus", "profile"])]
    fancy_consensus: bool,

    /// Sample sequences from profile, not core model
    #[arg(short = 'p', action = ArgAction::SetTrue,
          conflicts_with_all = ["alignment", "consensus", "fancy_consensus"])]
    profile: bool,

    /// Expected sequence length for profile emission
    /// (requires -p; enforced in run() so the default value alone does not trip it)
    #[arg(short = 'L', default_value = "400")]
    length: usize,

    /// Configure profile in multihit local mode
    #[arg(long = "local", action = ArgAction::SetTrue, requires = "profile",
          conflicts_with_all = ["unilocal", "glocal", "uniglocal"])]
    local: bool,

    /// Configure profile in unihit local mode
    #[arg(long = "unilocal", action = ArgAction::SetTrue, requires = "profile",
          conflicts_with_all = ["local", "glocal", "uniglocal"])]
    unilocal: bool,

    /// Configure profile in multihit glocal mode
    #[arg(long = "glocal", action = ArgAction::SetTrue, requires = "profile",
          conflicts_with_all = ["local", "unilocal", "uniglocal"])]
    glocal: bool,

    /// Configure profile in unihit glocal mode
    #[arg(long = "uniglocal", action = ArgAction::SetTrue, requires = "profile",
          conflicts_with_all = ["local", "unilocal", "glocal"])]
    uniglocal: bool,

    /// Fancy consensus: use any-residue unless best residue probability is at least this
    /// (range 0<=x<=1; requires -C, enforced in run())
    #[arg(long = "minl", default_value = "0.0", value_parser = parse_unit_interval)]
    minl: f32,

    /// Fancy consensus: uppercase best residue when probability is at least this
    /// (range 0<=x<=1; requires -C, enforced in run())
    #[arg(long = "minu", default_value = "0.0", value_parser = parse_unit_interval)]
    minu: f32,

    /// Number of sequences to emit
    #[arg(short = 'N', conflicts_with_all = ["consensus", "fancy_consensus"])]
    n: Option<NonZeroUsize>,

    /// Random number seed
    #[arg(long = "seed", default_value = "0")]
    seed: u64,
}

/// clap value parser for `--minl`/`--minu`: a real number in the closed range
/// `0 <= x <= 1`, matching C's `eslARG_REAL` range `"0<=x<=1"`.
fn parse_unit_interval(s: &str) -> Result<f32, String> {
    let v: f32 = s
        .parse()
        .map_err(|_| format!("takes real-valued arg in range 0<=x<=1; got {s}"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("takes real-valued arg in range 0<=x<=1; got {s}"))
    }
}

/// Entry point for `hmmemit`: emit consensus or sampled sequences from each HMM
/// in the input file.
///
/// With `-c`/`-C`, writes one consensus record per HMM. Otherwise samples
/// `-N` independent sequences from the core or configured profile model.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    use clap::parser::ValueSource;
    use clap::CommandFactory;

    let args = crate::subcmd::expand_long_option_abbrevs(&Args::command(), args);
    // Parse once via ArgMatches so we can tell apart values that were given on
    // the command line from those that came from a clap `default_value`. This is
    // needed to faithfully reproduce C's `reqs` semantics on `-L`/`--minl`/`--minu`,
    // which have non-NULL defaults but whose `reqs` (esl_opt_IsOn) fire on
    // *presence*, not value. The toggle groups (-a/-c/-C/-p, the four mode flags)
    // and `-N` incompatibilities are enforced by clap attributes on `Args`.
    let matches = match Args::command().try_get_matches_from(&args) {
        Ok(m) => m,
        Err(e) => {
            e.print().ok();
            std::process::exit(2);
        }
    };
    let given = |id: &str| matches.value_source(id) == Some(ValueSource::CommandLine);
    let args = match Args::from_arg_matches(&matches) {
        Ok(a) => a,
        Err(e) => {
            e.print().ok();
            std::process::exit(2);
        }
    };

    // C: `-L` reqs `-p`; `--minl`/`--minu` reqs `-C`. Enforced on presence.
    if given("length") && !args.profile {
        eprintln!("Error: option -L requires (or has no effect without) option -p");
        std::process::exit(1);
    }
    if (given("minl") || given("minu")) && !args.fancy_consensus {
        eprintln!("Error: options --minl and --minu require (or have no effect without) option -C");
        std::process::exit(1);
    }

    let hmms = crate::subcmd::open_hmm_models(&args.hmmfile).unwrap_or_else(|e| {
        eprintln!("Error reading HMM file: {}", e);
        std::process::exit(1);
    });
    let mut hmms = hmms.peekable();
    if hmms.peek().is_none() {
        eprintln!(
            "Empty HMM file {}? No HMM data found.",
            args.hmmfile.display()
        );
        std::process::exit(1);
    }

    let mut outfile = args.outfile.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating output file: {}", e);
            std::process::exit(1);
        })
    });
    let stdout = std::io::stdout();
    let mut stdout_lock = stdout.lock();
    let out: &mut dyn Write = match outfile {
        Some(ref mut file) => file,
        None => &mut stdout_lock,
    };

    let n = args.n.map(NonZeroUsize::get).unwrap_or(1);
    let mut rng = MersenneTwister::new(args.seed as u32);

    let source = if args.profile {
        EmitSource::Profile {
            mode: profile_mode(&args),
            target_length: args.length,
        }
    } else {
        EmitSource::Model
    };
    let fail = |e: hmmer_pure_rs::errors::HmmerError| -> ! {
        eprintln!("Error: {}", crate::subcmd::error_detail(&e));
        std::process::exit(1);
    };
    for hmm in hmms {
        let h = match hmm {
            Ok(h) => h,
            Err(error) => {
                eprintln!("Error reading HMM file: {error}");
                return std::process::ExitCode::FAILURE;
            }
        };
        if args.consensus {
            let seq = consensus(&h).unwrap_or_else(|e| fail(e));
            write_fasta(out, &format!("{}-consensus", h.name), &seq);
        } else if args.fancy_consensus {
            let seq = fancy_consensus(&h, args.minl, args.minu).unwrap_or_else(|e| fail(e));
            write_fasta(out, &format!("{}-consensus", h.name), &seq);
        } else {
            let emitter = Emitter::new(&h, source).unwrap_or_else(|e| fail(e));
            if args.alignment {
                let msa = emitter
                    .emit_alignment(n, &mut rng)
                    .unwrap_or_else(|e| fail(e));
                msa::write_msa(
                    out,
                    &msa,
                    msa::MsaFormat::Stockholm,
                    h.abc_type == AlphabetType::Amino,
                )
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
            } else {
                let mut seq = crate::sequence::Sequence::new();
                let mut text = Vec::new();
                for i in 0..n {
                    emitter
                        .emit_into(&mut rng, &mut seq)
                        .unwrap_or_else(|e| fail(e));
                    text.clear();
                    text.extend(
                        seq.dsq[1..=seq.n]
                            .iter()
                            .map(|&x| emitter.alphabet().sym[x as usize]),
                    );
                    write_fasta(out, &format!("{}-sample{}", h.name, i + 1), &text);
                }
            }
        }
    }
    std::process::ExitCode::SUCCESS
}

fn profile_mode(args: &Args) -> SearchMode {
    if args.unilocal {
        SearchMode::LocalUnihit
    } else if args.glocal {
        SearchMode::GlocalMultihit
    } else if args.uniglocal {
        SearchMode::GlocalUnihit
    } else {
        SearchMode::LocalMultihit
    }
}

fn write_fasta(out: &mut dyn Write, name: &str, seq: &[u8]) {
    writeln!(out, ">{}", name).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    for chunk in seq.chunks(60) {
        writeln!(out, "{}", std::str::from_utf8(chunk).unwrap())
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmemit_accepts_c_mode_options_but_rejects_incompatible_pairs() {
        assert!(Args::try_parse_from(["hmmemit", "-c", "model.hmm"]).is_ok());
        assert!(Args::try_parse_from(["hmmemit", "-C", "--minl", "0.4", "model.hmm"]).is_ok());
        assert!(Args::try_parse_from(["hmmemit", "-a", "-N", "3", "model.hmm"]).is_ok());
        assert!(
            Args::try_parse_from(["hmmemit", "-p", "-L", "20", "--unilocal", "model.hmm"]).is_ok()
        );
        let args = Args::try_parse_from(["hmmemit", "-N", "3", "model.hmm"]).unwrap();
        assert_eq!(args.n.map(NonZeroUsize::get), Some(3));
    }

    #[test]
    fn hmmemit_c_is_short_only_no_consensus_alias() {
        // C (hmmemit.c:32): -c is short-only. The short form works; the
        // previously-erroneous --consensus long alias must be rejected.
        assert!(Args::try_parse_from(["hmmemit", "-c", "model.hmm"]).is_ok());
        assert!(Args::try_parse_from(["hmmemit", "--consensus", "model.hmm"]).is_err());
    }

    #[test]
    fn hmmemit_rejects_nonpositive_n() {
        assert!(Args::try_parse_from(["hmmemit", "-N", "0", "model.hmm"]).is_err());
    }

    #[test]
    fn hmmemit_emit_mode_toggle_is_mutually_exclusive() {
        // C EMITOPTS "-a,-c,-C,-p": all pairs conflict at parse time.
        assert!(Args::try_parse_from(["hmmemit", "-a", "-c", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-a", "-C", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-a", "-p", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-c", "-C", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-c", "-p", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-C", "-p", "model.hmm"]).is_err());
    }

    #[test]
    fn hmmemit_n_incompatible_with_consensus_modes() {
        // C: -N incomp "-c,-C". -N with -a / -p / alone is allowed.
        assert!(Args::try_parse_from(["hmmemit", "-N", "3", "-c", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-N", "3", "-C", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-N", "3", "-a", "model.hmm"]).is_ok());
        assert!(Args::try_parse_from(["hmmemit", "-N", "3", "-p", "model.hmm"]).is_ok());
    }

    #[test]
    fn hmmemit_mode_flags_toggle_and_require_profile() {
        // C MODEOPTS: the four mode flags are mutually exclusive...
        assert!(
            Args::try_parse_from(["hmmemit", "-p", "--local", "--glocal", "model.hmm"]).is_err()
        );
        assert!(
            Args::try_parse_from(["hmmemit", "-p", "--unilocal", "--uniglocal", "model.hmm"])
                .is_err()
        );
        // ...and require -p.
        assert!(Args::try_parse_from(["hmmemit", "--local", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "--glocal", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-p", "--glocal", "model.hmm"]).is_ok());
    }

    #[test]
    fn hmmemit_minl_minu_range_is_validated() {
        // C range "0<=x<=1".
        assert!(Args::try_parse_from(["hmmemit", "-C", "--minl", "5", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-C", "--minu", "-0.1", "model.hmm"]).is_err());
        assert!(Args::try_parse_from(["hmmemit", "-C", "--minl", "0.0", "model.hmm"]).is_ok());
        assert!(Args::try_parse_from(["hmmemit", "-C", "--minu", "1.0", "model.hmm"]).is_ok());
    }
}
