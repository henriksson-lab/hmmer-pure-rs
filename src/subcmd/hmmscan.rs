//! hmmscan — search sequence(s) against an HMM database.
//! Reverses hmmsearch: query=sequences, targets=HMMs.

#![allow(clippy::too_many_arguments)]

use std::io::Write;
use std::path::PathBuf;

use clap::Parser;

use hmmer_pure_rs::alphabet::Alphabet;
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::hmmfile_binary;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::output::fmt_g;
use hmmer_pure_rs::pipeline::{ModelCutoff, PipelineOptions, Threshold};
use hmmer_pure_rs::pressed;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::{self, Sequence, SequenceFormat};
use hmmer_pure_rs::{HmmDatabase, ScanOptions, Scanner};

#[derive(Parser)]
#[command(
    name = "hmmscan",
    about = "Search sequence(s) against a profile HMM database"
)]
struct Args {
    /// Direct output to file <f>, not stdout
    #[arg(short = 'o')]
    output: Option<PathBuf>,

    /// HMM database file
    hmmdb: PathBuf,
    /// Query sequence file (FASTA)
    seqfile: PathBuf,

    /// Assert query sequence file format
    #[arg(long = "qformat")]
    qformat: Option<String>,

    /// Report profiles <= this E-value threshold
    #[arg(
        short = 'E',
        default_value = "10.0",
        value_parser = parse_positive_f64,
        conflicts_with = "score_threshold"
    )]
    e_value: f64,

    /// Report profiles >= this score threshold
    #[arg(short = 'T', conflicts_with = "e_value", allow_hyphen_values = true)]
    score_threshold: Option<f64>,

    /// Report domains <= this E-value threshold
    #[arg(
        long = "domE",
        default_value = "10.0",
        value_parser = parse_positive_f64,
        conflicts_with = "dom_t"
    )]
    dom_e: f64,

    /// Report domains >= this score threshold
    #[arg(long = "domT", conflicts_with = "dom_e", allow_hyphen_values = true)]
    dom_t: Option<f64>,

    /// Include profiles <= this E-value threshold
    #[arg(
        long = "incE",
        default_value = "0.01",
        value_parser = parse_positive_f64,
        conflicts_with = "inc_t"
    )]
    inc_e: f64,

    /// Include profiles >= this score threshold
    #[arg(long = "incT", conflicts_with = "inc_e", allow_hyphen_values = true)]
    inc_t: Option<f64>,

    /// Include domains <= this E-value threshold
    #[arg(
        long = "incdomE",
        default_value = "0.01",
        value_parser = parse_positive_f64,
        conflicts_with = "inc_dom_t"
    )]
    inc_dome: f64,

    /// Include domains >= this score threshold
    #[arg(
        long = "incdomT",
        conflicts_with = "inc_dome",
        allow_hyphen_values = true
    )]
    inc_dom_t: Option<f64>,

    /// Use model's GA gathering cutoffs to set all thresholding
    #[arg(
        long = "cut_ga",
        conflicts_with_all = [
            "cut_tc",
            "cut_nc",
            "e_value",
            "score_threshold",
            "dom_e",
            "dom_t",
            "inc_e",
            "inc_t",
            "inc_dome",
            "inc_dom_t"
        ]
    )]
    cut_ga: bool,

    /// Use model's NC noise cutoffs to set all thresholding
    #[arg(
        long = "cut_nc",
        conflicts_with_all = [
            "cut_ga",
            "cut_tc",
            "e_value",
            "score_threshold",
            "dom_e",
            "dom_t",
            "inc_e",
            "inc_t",
            "inc_dome",
            "inc_dom_t"
        ]
    )]
    cut_nc: bool,

    /// Use model's TC trusted cutoffs to set all thresholding
    #[arg(
        long = "cut_tc",
        conflicts_with_all = [
            "cut_ga",
            "cut_nc",
            "e_value",
            "score_threshold",
            "dom_e",
            "dom_t",
            "inc_e",
            "inc_t",
            "inc_dome",
            "inc_dom_t"
        ]
    )]
    cut_tc: bool,

    /// Turn all heuristic filters off
    #[arg(long = "max", conflicts_with_all = ["f1", "f2", "f3", "nobias"])]
    max: bool,

    /// MSV filter threshold
    #[arg(long = "F1", default_value = "0.02", allow_hyphen_values = true)]
    f1: f64,

    /// Viterbi filter threshold
    #[arg(long = "F2", default_value = "0.001", allow_hyphen_values = true)]
    f2: f64,

    /// Forward filter threshold
    #[arg(long = "F3", default_value = "1e-5", allow_hyphen_values = true)]
    f3: f64,

    /// Turn off composition bias filter
    #[arg(long = "nobias")]
    nobias: bool,

    /// Turn off biased composition score corrections
    #[arg(long = "nonull2")]
    nonull2: bool,

    /// Random number seed
    #[arg(long = "seed", default_value = "42")]
    seed: u32,

    /// Number of CPU threads
    #[arg(long = "cpu", default_value = "0")]
    cpu: usize,

    /// Save per-sequence hits to tabular file
    #[arg(long = "tblout")]
    tblout: Option<PathBuf>,

    /// Save per-domain hits to tabular file
    #[arg(long = "domtblout")]
    domtblout: Option<PathBuf>,

    /// Save Pfam-style table of hits and domains
    #[arg(long = "pfamtblout")]
    pfamtblout: Option<PathBuf>,

    /// Prefer accessions over names in output
    #[arg(long = "acc")]
    acc: bool,

    /// Do not output alignments
    #[arg(long = "noali")]
    noali: bool,

    /// Unlimit ASCII text output line width
    #[arg(long = "notextw", conflicts_with = "textw")]
    notextw: bool,

    /// Set max width of ASCII text output lines
    #[arg(long = "textw", value_parser = parse_textw)]
    textw: Option<usize>,

    /// Set number of comparisons for E-value calculation
    #[arg(short = 'Z', value_parser = parse_positive_f64)]
    z_value: Option<f64>,

    /// Set number of significant seqs for domain E-value calculation
    #[arg(long = "domZ", value_parser = parse_positive_f64)]
    domz_value: Option<f64>,
}

fn parse_textw(s: &str) -> Result<usize, String> {
    let value = s
        .parse::<usize>()
        .map_err(|e| format!("invalid text width: {e}"))?;
    if value < 120 {
        Err("--textw must be >= 120".to_string())
    } else {
        Ok(value)
    }
}

fn parse_positive_f64(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid positive number: {e}"))?;
    if value > 0.0 {
        Ok(value)
    } else {
        Err("value must be > 0".to_string())
    }
}

/// Entry point for `hmmscan`: scan each query sequence against every HMM in a
/// database and report a ranked, E-value-thresholded hit table.
///
/// Per-query, profiles are built once-per-HMM in parallel via rayon, the
/// pipeline (MSV -> Viterbi -> Forward + domain decoding) is run, the best
/// hit per HMM is collected, and the top-hits list is sorted, thresholded, and
/// printed in the canonical HMMER per-sequence tabular layout. Corresponds to
/// `serial_master()` in hmmer/src/hmmscan.c. MPI is omitted; pressed HMM
/// databases are required and read through the `.h3*` sidecar path.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let cmdline = args.join(" ");
    let table_cmdline = normalize_hmmscan_table_cmdline(&cmdline);
    let args = hmmer_pure_rs::util::apply_hmmer_ncpu_env_default(args);
    let args = Args::parse_from(&args);

    validate_sequence_format("hmmscan --qformat", args.qformat.as_deref());

    logsum::p7_flogsuminit();

    let use_parallel = args.cpu > 1;
    if use_parallel {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.cpu)
            .start_handler(|_| hmmer_pure_rs::util::simd_env::init())
            .build_global()
            .ok();
    }

    // C hmmscan requires a pressed HMM database and refuses plain ASCII HMMs.
    let pressed_available =
        pressed::pressed_db_sidecars_complete(&args.hmmdb).unwrap_or_else(|e| {
            eprintln!("Error opening pressed HMM database: {}", e);
            std::process::exit(1);
        });
    if !pressed_available {
        eprintln!(
            "Error opening pressed HMM database: {} is not pressed; use hmmpress first",
            args.hmmdb.display()
        );
        std::process::exit(1);
    }
    let h3m_path = pressed::pressed_h3m_path(&args.hmmdb);
    let hmms = hmmfile_binary::read_binary_hmm_file(&h3m_path).unwrap_or_else(|e| {
        eprintln!("Error reading HMM database: {}", e);
        std::process::exit(1);
    });
    let pressed_oprofiles = pressed::read_pressed_oprofiles(&args.hmmdb).unwrap_or_else(|e| {
        eprintln!("Error reading pressed optimized profiles: {}", e);
        std::process::exit(1);
    });
    let db = HmmDatabase::from_pressed_parts(hmms, pressed_oprofiles).unwrap_or_else(|e| {
        eprintln!("Error reading pressed optimized profiles: {}", e);
        std::process::exit(1);
    });
    let options = ScanOptions {
        pipeline: pipeline_options(&args),
        // `--cpu 0/1` scores the models on this thread; otherwise on the
        // global pool built above.
        threads: if use_parallel { 0 } else { 1 },
        ..ScanOptions::default()
    };
    let mut scanner = Scanner::with_options(db, options).unwrap_or_else(|e| {
        match e {
            HmmerError::MissingCutoff(_) => {
                eprintln!("Error: {}", crate::subcmd::error_detail(&e))
            }
            e => eprintln!(
                "Error reading HMM database: {}",
                crate::subcmd::error_detail(&e)
            ),
        }
        std::process::exit(1);
    });

    let mut tblout_file = args.tblout.as_ref().map(|p| {
        crate::subcmd::hmmsearch::create_output_file_or_exit(
            p,
            "Failed to open tabular per-seq output file {path} for writing",
        )
    });
    let mut domtblout_file = args.domtblout.as_ref().map(|p| {
        crate::subcmd::hmmsearch::create_output_file_or_exit(
            p,
            "Failed to open tabular per-dom output file {path} for writing",
        )
    });
    let mut pfamtblout_file = args.pfamtblout.as_ref().map(|p| {
        crate::subcmd::hmmsearch::create_output_file_or_exit(
            p,
            "Failed to open pfam-style tabular output file {path} for writing",
        )
    });

    let mut output_file = args.output.as_ref().map(|p| {
        crate::subcmd::hmmsearch::create_output_file_or_exit(
            p,
            "Failed to open output file {path} for writing",
        )
    });
    let stdout = std::io::stdout();
    let mut stdout_lock = stdout.lock();
    let out: &mut dyn Write = match output_file {
        Some(ref mut file) => file,
        None => &mut stdout_lock,
    };

    writeln!(
        out,
        "# hmmscan :: search sequence(s) against a profile database"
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
    writeln!(
        out,
        "# query sequence file:             {}",
        args.seqfile.display()
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    if let Some(format) = args.qformat.as_deref() {
        writeln!(out, "# input seqfile format asserted:   {format}")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    writeln!(
        out,
        "# target HMM database:             {}",
        args.hmmdb.display()
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    if let Some(ref path) = args.output {
        writeln!(out, "# output directed to file:         {}", path.display())
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref path) = args.tblout {
        writeln!(out, "# per-seq hits tabular output:     {}", path.display())
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref path) = args.domtblout {
        writeln!(out, "# per-dom hits tabular output:     {}", path.display())
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref path) = args.pfamtblout {
        writeln!(out, "# pfam-style tabular hit output:   {}", path.display())
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.acc {
        writeln!(out, "# prefer accessions over names:    yes")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.noali {
        writeln!(out, "# show alignments in output:       no")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(&cmdline, "--cpu") || std::env::var_os("HMMER_NCPU").is_some() {
        if args.cpu == 0 {
            writeln!(out, "# multithread parallelization:     off")
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        } else {
            writeln!(
                out,
                "# multithread parallelization:     {} workers",
                args.cpu
            )
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
    }
    if args.notextw {
        writeln!(out, "# max ASCII text line length:      unlimited")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(textw) = args.textw {
        writeln!(out, "# max ASCII text line length:      {}", textw)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    write_hmmscan_option_header(out, &args, &cmdline);
    writeln!(
        out,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(out).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

    let report_options = ReportOptions {
        show_accessions: args.acc,
        alignments: !args.noali,
        line_width: (!args.notextw).then(|| args.textw.unwrap_or(120)),
        ..ReportOptions::default()
    };
    let abc = scanner.alphabet().clone();
    let mut sqf =
        open_query_seq_file(&args.seqfile, &abc, args.qformat.as_deref()).unwrap_or_else(|e| {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        });

    let mut sq = Sequence::new();
    let mut query_idx = 0usize;
    while sqf.read(&mut sq).unwrap_or_else(|e| {
        eprintln!("Error reading sequence file: {}", e);
        std::process::exit(1);
    }) {
        query_idx += 1;
        crate::report::write_sequence_query_header(
            out,
            &sq.name,
            sq.n,
            Some(&sq.acc),
            Some(&sq.desc),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

        let results = scanner.scan(&sq).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        });

        if let Some(ref mut f) = tblout_file {
            results
                .write_tblout(f, query_idx == 1)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = domtblout_file {
            results
                .write_domtblout(f, query_idx == 1)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = pfamtblout_file {
            results
                .write_pfamtblout(f)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        results
            .write_report_body(out, &report_options)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        writeln!(out, "//").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    if let Some(ref mut f) = tblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "hmmscan",
                "SCAN",
                &args.seqfile,
                &args.hmmdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = domtblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "hmmscan",
                "SCAN",
                &args.seqfile,
                &args.hmmdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = pfamtblout_file {
        // C hmmscan deliberately passes p7_SEARCH_SEQS -> "SEARCH" for the
        // pfam-style (TabularXfam) tail (hmmscan.c:519,971), unlike the
        // tblout/domtblout tails above which use p7_SCAN_MODELS -> "SCAN".
        // Verified byte-for-byte against the bundled C binary. Do NOT "fix"
        // this to SCAN — that would break C parity.
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "hmmscan",
                "SEARCH",
                &args.seqfile,
                &args.hmmdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    writeln!(out, "[ok]").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    std::process::ExitCode::SUCCESS
}

/// Strip the leading `hmmer` wrapper token so the tabular footer's
/// "Option settings" reads `hmmscan ...` instead of `hmmer hmmscan ...`,
/// mirroring the phmmer/jackhmmer `normalize_*_table_cmdline` helpers.
fn normalize_hmmscan_table_cmdline(cmdline: &str) -> String {
    let mut tokens = cmdline.split_whitespace();
    match (tokens.next(), tokens.next()) {
        // The single-binary dispatch records the wrapper token (`hmmer`) plus the
        // subcommand the user typed (`hmmscan` or its `scan` alias). Strip the
        // wrapper and normalize to the canonical `hmmscan` program name.
        (Some(_wrapper), Some("hmmscan" | "scan")) => {
            let rest = tokens.collect::<Vec<_>>();
            if rest.is_empty() {
                "hmmscan".to_string()
            } else {
                format!("hmmscan {}", rest.join(" "))
            }
        }
        _ => cmdline.to_string(),
    }
}

fn write_hmmscan_option_header(out: &mut dyn Write, args: &Args, cmdline: &str) {
    if command_line_has_option(cmdline, "-E") {
        writeln!(
            out,
            "# profile reporting threshold:     E-value <= {}",
            fmt_g(args.e_value)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(score) = args.score_threshold {
        writeln!(
            out,
            "# profile reporting threshold:     score >= {}",
            fmt_g(score)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(cmdline, "--domE") {
        writeln!(
            out,
            "# domain reporting threshold:      E-value <= {}",
            fmt_g(args.dom_e)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(score) = args.dom_t {
        writeln!(
            out,
            "# domain reporting threshold:      score >= {}",
            fmt_g(score)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(cmdline, "--incE") {
        writeln!(
            out,
            "# profile inclusion threshold:     E-value <= {}",
            fmt_g(args.inc_e)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(score) = args.inc_t {
        writeln!(
            out,
            "# profile inclusion threshold:     score >= {}",
            fmt_g(score)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(cmdline, "--incdomE") {
        writeln!(
            out,
            "# domain inclusion threshold:      E-value <= {}",
            fmt_g(args.inc_dome)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(score) = args.inc_dom_t {
        writeln!(
            out,
            "# domain inclusion threshold:      score >= {}",
            fmt_g(score)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.cut_ga {
        writeln!(out, "# model-specific thresholding:     GA cutoffs")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.cut_nc {
        writeln!(out, "# model-specific thresholding:     NC cutoffs")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.cut_tc {
        writeln!(out, "# model-specific thresholding:     TC cutoffs")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.max {
        writeln!(
            out,
            "# Max sensitivity mode:            on [all heuristic filters off]"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(cmdline, "--F1") {
        writeln!(out, "# MSV filter P threshold:       <= {}", fmt_g(args.f1))
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(cmdline, "--F2") {
        writeln!(out, "# Vit filter P threshold:       <= {}", fmt_g(args.f2))
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(cmdline, "--F3") {
        writeln!(out, "# Fwd filter P threshold:       <= {}", fmt_g(args.f3))
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.nobias {
        writeln!(out, "# biased composition HMM filter:   off")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.nonull2 {
        writeln!(out, "# null2 bias corrections:          off")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(z) = args.z_value {
        writeln!(
            out,
            "# sequence search space set to:    {}",
            hmmer_pure_rs::output::fmt_fixed0(z)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(domz) = args.domz_value {
        writeln!(
            out,
            "# domain search space set to:      {}",
            hmmer_pure_rs::output::fmt_fixed0(domz)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if command_line_has_option(cmdline, "--seed") {
        if args.seed == 0 {
            writeln!(out, "# random number seed:              one-time arbitrary")
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        } else {
            writeln!(out, "# random number seed set to:       {}", args.seed)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
    }
}

fn command_line_has_option(cmdline: &str, option: &str) -> bool {
    let compact_short = option
        .strip_prefix('-')
        .filter(|rest| !rest.starts_with('-') && rest.chars().count() == 1)
        .map(|_| option);
    cmdline.split_whitespace().any(|token| {
        token == option
            || token.starts_with(&format!("{option}="))
            || compact_short
                .is_some_and(|short| token.starts_with(short) && token.len() > short.len())
    })
}

fn validate_sequence_format(label: &str, format: Option<&str>) {
    if let Some(format) = format {
        if SequenceFormat::from_name(format).is_none() {
            eprintln!("{label}={format} is not a recognized input sequence file format");
            std::process::exit(1);
        }
    }
}

fn open_query_seq_file(
    path: &std::path::Path,
    abc: &Alphabet,
    format: Option<&str>,
) -> hmmer_pure_rs::errors::HmmerResult<sequence::SeqFile<Box<dyn std::io::Read>>> {
    if let Some(format) = format {
        sequence::open_seq_file_with_format(path, abc, SequenceFormat::from_name(format).unwrap())
    } else {
        sequence::open_seq_file(path, abc)
    }
}

/// Pipeline options from the hmmscan command line (C: the `go` options read by
/// `p7_pipeline_Create`).
fn pipeline_options(args: &Args) -> PipelineOptions {
    let threshold = |bits: Option<f64>, evalue: f64| match bits {
        Some(t) => Threshold::Bits(t),
        None => Threshold::Evalue(evalue),
    };
    let mut opts = PipelineOptions::hmmscan();
    opts.report = threshold(args.score_threshold, args.e_value);
    opts.domain_report = threshold(args.dom_t, args.dom_e);
    opts.include = threshold(args.inc_t, args.inc_e);
    opts.domain_include = threshold(args.inc_dom_t, args.inc_dome);
    opts.model_cutoff = if args.cut_ga {
        Some(ModelCutoff::Gathering)
    } else if args.cut_tc {
        Some(ModelCutoff::Trusted)
    } else if args.cut_nc {
        Some(ModelCutoff::Noise)
    } else {
        None
    };
    opts.database_size = args.z_value;
    opts.domain_database_size = args.domz_value;
    opts.f1 = args.f1;
    opts.f2 = args.f2;
    opts.f3 = args.f3;
    opts.max_sensitivity = args.max;
    opts.bias_filter = !args.nobias;
    opts.null2 = !args.nonull2;
    opts.seed = args.seed;
    opts.alignment_display = !args.noali;
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no options given, the command's pipeline options must equal the
    /// library defaults for this command (REFACTOR_PLAN.md principle 9).
    #[test]
    fn hmmscan_default_pipeline_options_match_library_defaults() {
        let args = Args::try_parse_from(["hmmscan", "db.hmm", "q.fa"]).unwrap();
        assert_eq!(pipeline_options(&args), PipelineOptions::hmmscan());
    }

    #[test]
    fn hmmscan_positionals_match_c_order() {
        let args = Args::try_parse_from(["hmmscan", "models.hmm", "queries.fa"]).unwrap();

        assert_eq!(args.hmmdb, PathBuf::from("models.hmm"));
        assert_eq!(args.seqfile, PathBuf::from("queries.fa"));
    }

    #[test]
    fn hmmscan_parses_c_output_options() {
        let args = Args::try_parse_from([
            "hmmscan",
            "-o",
            "out.txt",
            "--tblout",
            "hits.tbl",
            "--domtblout",
            "domains.tbl",
            "--pfamtblout",
            "pfam.tbl",
            "--acc",
            "--noali",
            "--textw",
            "140",
            "models.hmm",
            "queries.fa",
        ])
        .unwrap();

        assert_eq!(args.output, Some(PathBuf::from("out.txt")));
        assert_eq!(args.tblout, Some(PathBuf::from("hits.tbl")));
        assert_eq!(args.domtblout, Some(PathBuf::from("domains.tbl")));
        assert_eq!(args.pfamtblout, Some(PathBuf::from("pfam.tbl")));
        assert!(args.acc);
        assert!(args.noali);
        assert_eq!(args.textw, Some(140));
    }

    #[test]
    fn hmmscan_parses_model_specific_cutoff_options() {
        let args =
            Args::try_parse_from(["hmmscan", "--cut_ga", "models.hmm", "queries.fa"]).unwrap();
        assert!(args.cut_ga);
        assert_eq!(
            pipeline_options(&args).model_cutoff,
            Some(ModelCutoff::Gathering)
        );

        let args =
            Args::try_parse_from(["hmmscan", "--cut_tc", "models.hmm", "queries.fa"]).unwrap();
        assert!(args.cut_tc);
        assert_eq!(
            pipeline_options(&args).model_cutoff,
            Some(ModelCutoff::Trusted)
        );

        let args =
            Args::try_parse_from(["hmmscan", "--cut_nc", "models.hmm", "queries.fa"]).unwrap();
        assert!(args.cut_nc);
        assert_eq!(
            pipeline_options(&args).model_cutoff,
            Some(ModelCutoff::Noise)
        );
    }

    #[test]
    fn hmmscan_parses_c_threshold_options() {
        let args = Args::try_parse_from([
            "hmmscan",
            "-T",
            "42",
            "--domT",
            "3",
            "--incT",
            "40",
            "--incdomT",
            "2",
            "-Z",
            "99",
            "--domZ",
            "7",
            "models.hmm",
            "queries.fa",
        ])
        .unwrap();
        assert_eq!(args.score_threshold, Some(42.0));
        assert_eq!(args.dom_t, Some(3.0));
        assert_eq!(args.inc_t, Some(40.0));
        assert_eq!(args.inc_dom_t, Some(2.0));
        assert_eq!(args.z_value, Some(99.0));
        assert_eq!(args.domz_value, Some(7.0));
    }

    #[test]
    fn hmmscan_parses_c_acceleration_options() {
        let args = Args::try_parse_from([
            "hmmscan",
            "--max",
            "--nonull2",
            "--seed",
            "7",
            "models.hmm",
            "queries.fa",
        ])
        .unwrap();
        assert!(args.max);
        assert!(args.nonull2);
        assert_eq!(args.seed, 7);

        let args = Args::try_parse_from([
            "hmmscan",
            "--F1",
            "0.1",
            "--F2",
            "0.2",
            "--F3",
            "0.3",
            "--nobias",
            "models.hmm",
            "queries.fa",
        ])
        .unwrap();
        assert_eq!(args.f1, 0.1);
        assert_eq!(args.f2, 0.2);
        assert_eq!(args.f3, 0.3);
        assert!(args.nobias);
    }

    #[test]
    fn hmmscan_accepts_negative_space_separated_f_values() {
        // C --F1/--F2/--F3 are eslARG_REAL with no range, so the
        // space-separated negative form is accepted (parses past arg handling).
        // allow_hyphen_values lets clap match C instead of treating "-0.5" as
        // an unknown flag.
        let args = Args::try_parse_from([
            "hmmscan",
            "--F1",
            "-0.5",
            "--F2",
            "-1e-3",
            "--F3",
            "-2",
            "models.hmm",
            "queries.fa",
        ])
        .unwrap();
        assert_eq!(args.f1, -0.5);
        assert_eq!(args.f2, -1e-3);
        assert_eq!(args.f3, -2.0);
    }
}
