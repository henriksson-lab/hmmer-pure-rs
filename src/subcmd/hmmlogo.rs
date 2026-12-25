//! hmmlogo — generate data for HMM sequence logo visualization.
//! Outputs C-style residue-height and indel-value tables.

#![allow(clippy::needless_range_loop)]

use std::io::Write;
use std::path::PathBuf;

use clap::Parser;

use hmmer_pure_rs::hmm_stats::{logo_data, LogoHeight};
use hmmer_pure_rs::output::{fmt_fixed2, fmt_width6_3};

#[derive(Parser)]
#[command(name = "hmmlogo", about = "Generate HMM logo data for visualization")]
struct Args {
    /// Total height = relative entropy; all letters shown
    #[arg(long = "height_relent_all")]
    height_relent_all: bool,

    /// Total height = relative entropy; only letters above background shown
    #[arg(long = "height_relent_abovebg")]
    height_relent_abovebg: bool,

    /// Total height = sums of scores; residue height = score
    #[arg(long = "height_score")]
    height_score: bool,

    /// Do not provide indel rate values
    #[arg(long = "no_indel")]
    no_indel: bool,

    /// HMM file
    hmmfile: PathBuf,
}

/// Entry point for `hmmlogo`: dump C HMMER logo residue heights and,
/// by default, per-position insert probability / expected insert length /
/// match occupancy values. Mirrors the default branch of `main()` in
/// hmmer/src/hmmlogo.c.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = crate::subcmd::parse_cli::<Args, _, _>(&args);

    let mode_count = [
        args.height_relent_all,
        args.height_relent_abovebg,
        args.height_score,
    ]
    .into_iter()
    .filter(|v| *v)
    .count();
    if mode_count > 1 {
        eprintln!(
            "Error: options --height_relent_all, --height_relent_abovebg, and --height_score are mutually exclusive"
        );
        std::process::exit(1);
    }
    let mode = if args.height_score {
        LogoHeight::Score
    } else if args.height_relent_abovebg {
        LogoHeight::RelentAboveBg
    } else {
        LogoHeight::RelentAll
    };

    let mut models =
        crate::subcmd::open_hmm_models(&args.hmmfile).unwrap_or_else(|e| e.fail(&args.hmmfile));
    // hmmlogo.c does not check this read (a bad record crashes it); report
    // it as hmmalign.c does.
    let hmm = match models.read() {
        Ok(Some(hmm)) => hmm,
        Ok(None) => crate::subcmd::p7_fail(format!(
            "Empty HMM file {}? No HMM data found.\n",
            args.hmmfile.display()
        )),
        Err(e) => crate::subcmd::p7_fail(crate::subcmd::hmm_read_error_detailed(
            &e,
            &args.hmmfile,
            None,
        )),
    };

    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    let logo = logo_data(&hmm, mode).unwrap_or_else(|e| {
        eprintln!("Error: {}", crate::subcmd::error_detail(&e));
        std::process::exit(1);
    });
    let write = |out: &mut dyn Write| -> std::io::Result<()> {
        if mode != LogoHeight::Score {
            writeln!(
                out,
                "max expected height = {}",
                fmt_fixed2(logo.max_height as f64)
            )?;
        }
        writeln!(out, "Residue heights")?;
        for (i, pos) in logo.positions.iter().enumerate() {
            write!(out, "{}: ", i + 1)?;
            for height in &pos.heights {
                write!(out, "{} ", fmt_width6_3(*height as f64))?;
            }
            if mode != LogoHeight::Score {
                write!(out, " ({})", fmt_width6_3(pos.relative_entropy as f64))?;
            }
            writeln!(out)?;
        }
        if !args.no_indel {
            writeln!(out, "Indel values")?;
            for (i, pos) in logo.positions.iter().enumerate() {
                writeln!(
                    out,
                    "{}: {} {} {}",
                    i + 1,
                    fmt_width6_3(pos.insert_probability as f64),
                    fmt_width6_3(pos.insert_length as f64),
                    fmt_width6_3(pos.occupancy as f64)
                )?;
            }
        }
        Ok(())
    };
    write(&mut out).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmlogo_parses_c_output_modes() {
        let args = Args::try_parse_from(["hmmlogo", "--height_score", "--no_indel", "models.hmm"])
            .unwrap();
        assert!(args.height_score);
        assert!(args.no_indel);
        assert_eq!(args.hmmfile, PathBuf::from("models.hmm"));

        let err = Args::try_parse_from([
            "hmmlogo",
            "--height_score",
            "--height_relent_abovebg",
            "models.hmm",
        ])
        .unwrap();
        let count = [
            err.height_relent_all,
            err.height_relent_abovebg,
            err.height_score,
        ]
        .into_iter()
        .filter(|v| *v)
        .count();
        assert_eq!(count, 2);
    }
}
