//! hmmstat — display summary statistics for each HMM in a file.

use std::io::Write;
use std::path::PathBuf;

use clap::Parser;

use hmmer_pure_rs::hmm_stats::hmm_stats_for_cli;

#[derive(Parser)]
#[command(name = "hmmstat", about = "Display summary statistics for each HMM")]
struct Args {
    /// HMM file
    hmmfile: PathBuf,
}

/// Entry point for `hmmstat`: print one summary row per HMM in the input file.
///
/// Columns: idx, name, accession, nseq, eff_nseq, M (model length), mean match
/// relative entropy, mean information content, mean position-wise relative
/// entropy, and composition-vs-background KL divergence. Mirrors the default
/// (`-h` aside) tabular path of `main()` in hmmer/src/hmmstat.c.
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

    let hmms = crate::subcmd::open_hmm_models(&args.hmmfile).unwrap_or_else(|e| {
        eprintln!("Error reading HMM file: {}", e);
        std::process::exit(1);
    });

    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    writeln!(
        out,
        "# hmmstat :: display summary statistics for a profile file"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(out, "# HMMER 3.4 (Aug 2023); http://hmmer.org/")
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(out, "# Copyright (C) 2023 Howard Hughes Medical Institute.")
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        out,
        "# Freely distributed under the BSD open source license."
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        out,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(out, "#").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

    writeln!(
        out,
        "# idx  name                 accession        nseq eff_nseq      M relent   info p relE compKL"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        out,
        "# ---- -------------------- ------------ -------- -------- ------ ------ ------ ------ ------"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

    for (idx, h) in hmms.enumerate() {
        let h = match h {
            Ok(h) => h,
            Err(error) => {
                eprintln!("Error reading HMM file: {error}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let (st, position_relative_entropy) = hmm_stats_for_cli(&h).unwrap_or_else(|e| {
            eprintln!("Error: {}", crate::subcmd::error_detail(&e));
            std::process::exit(1);
        });
        write_stat_row(
            &mut out,
            idx + 1,
            &h.name,
            h.acc.as_deref().unwrap_or("-"),
            st.nseq,
            st.eff_nseq,
            st.m,
            st.relative_entropy,
            st.information,
            position_relative_entropy,
            st.composition_kl,
        );
    }

    std::process::ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn write_stat_row<W: Write>(
    out: &mut W,
    idx: usize,
    name: &str,
    acc: &str,
    nseq: i32,
    eff_nseq: f32,
    m: usize,
    relent: f32,
    info: f32,
    p_rele: f64,
    comp_kl: f32,
) {
    let position_entropy = if p_rele.is_nan() {
        "  -nan".to_string()
    } else {
        hmmer_pure_rs::output::fmt_width6_2(p_rele)
    };
    writeln!(
        out,
        "{:<6} {} {} {:>8} {} {:>6} {} {} {} {}",
        idx,
        hmmer_pure_rs::output::pad_right(name, 20),
        hmmer_pure_rs::output::pad_right(acc, 12),
        nseq,
        hmmer_pure_rs::output::fmt_width8_2(eff_nseq as f64),
        m,
        hmmer_pure_rs::output::fmt_width6_2(relent as f64),
        hmmer_pure_rs::output::fmt_width6_2(info as f64),
        position_entropy,
        hmmer_pure_rs::output::fmt_width6_2(comp_kl as f64)
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_row_uses_c_hmmstat_spacing_and_precision() {
        let mut out = Vec::new();
        write_stat_row(
            &mut out,
            1,
            "fn3",
            "PF00041.13",
            106,
            11.42,
            86,
            0.6613,
            0.6341,
            0.5718,
            0.0392,
        );

        assert_eq!(
            String::from_utf8(out).unwrap(),
            "1      fn3                  PF00041.13        106    11.42     86   0.66   0.63   0.57   0.04\n"
        );
    }

    #[test]
    fn stat_row_idx_uses_c_minus_6d_field_width_for_large_indices() {
        // C body format is "%-6d %-20s ...": the idx is left-justified in a
        // fixed width-6 field followed by a single space. For idx >= 10000 the
        // 5-digit value still occupies the 6-wide field, so it is "10000 "
        // (5 digits + 1 pad + the separating space => "10000  "), not the
        // old Rust "{:<4}   " which produced "10000   " (5 + 3 spaces).
        let mut out = Vec::new();
        write_stat_row(&mut out, 10000, "fn3", "-", 1, 1.0, 1, 0.0, 0.0, 0.0, 0.0);
        let s = String::from_utf8(out).unwrap();
        // idx field + name field start: "10000 " (6-wide left-just) + " " sep.
        assert!(
            s.starts_with("10000  fn3"),
            "idx field must match C %-6d (width 6, left-justified): got {s:?}"
        );
        // And a 7-digit index simply overflows the field, same as C %-6d.
        let mut out2 = Vec::new();
        write_stat_row(
            &mut out2, 1234567, "fn3", "-", 1, 1.0, 1, 0.0, 0.0, 0.0, 0.0,
        );
        let s2 = String::from_utf8(out2).unwrap();
        assert!(
            s2.starts_with("1234567 fn3"),
            "over-wide idx must overflow like C %-6d: got {s2:?}"
        );
    }
}
