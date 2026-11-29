//! nhmmscan — search sequence(s) against an HMM database.
//! Reverses hmmsearch: query=sequences, targets=HMMs.

use std::io::Write;
use std::path::PathBuf;

use clap::Parser;

use crate::subcmd::{GivenOptions, HEADER_RULE};
use hmmer_pure_rs::alphabet::Alphabet;
use hmmer_pure_rs::bg::Bg;
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::hmmfile_binary;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::output::{fmt_fixed0, fmt_g};
use hmmer_pure_rs::pipeline::{ModelCutoff, PipelineOptions, Threshold};
use hmmer_pure_rs::pressed;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::{self, Sequence, SequenceFormat};
use hmmer_pure_rs::{HmmDatabase, NucleotideScanOptions, NucleotideScanner, Strands};

#[derive(Parser)]
#[command(
    name = "nhmmscan",
    about = "Search nucleotide sequence(s) against a DNA HMM database"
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

    /// Report models <= this E-value threshold
    #[arg(
        short = 'E',
        default_value = "10.0",
        value_parser = parse_positive_f64,
        conflicts_with = "score_threshold"
    )]
    e_value: f64,

    /// Report models >= this score threshold
    #[arg(short = 'T', conflicts_with = "e_value", allow_hyphen_values = true)]
    score_threshold: Option<f64>,

    /// Include models <= this E-value threshold
    #[arg(
        long = "incE",
        default_value = "0.01",
        value_parser = parse_positive_f64,
        conflicts_with = "inc_t"
    )]
    inc_e: f64,

    /// Include models >= this score threshold
    #[arg(long = "incT", conflicts_with = "inc_e", allow_hyphen_values = true)]
    inc_t: Option<f64>,

    /// Use model's GA gathering cutoffs to set all thresholding
    #[arg(
        long = "cut_ga",
        conflicts_with_all = ["cut_tc", "cut_nc", "e_value", "score_threshold", "inc_e", "inc_t"]
    )]
    cut_ga: bool,

    /// Use model's NC noise cutoffs to set all thresholding
    #[arg(
        long = "cut_nc",
        conflicts_with_all = ["cut_ga", "cut_tc", "e_value", "score_threshold", "inc_e", "inc_t"]
    )]
    cut_nc: bool,

    /// Use model's TC trusted cutoffs to set all thresholding
    #[arg(
        long = "cut_tc",
        conflicts_with_all = ["cut_ga", "cut_nc", "e_value", "score_threshold", "inc_e", "inc_t"]
    )]
    cut_tc: bool,

    /// Turn all heuristic filters off (less speed, more power)
    #[arg(long = "max", conflicts_with_all = ["f1", "f2", "f3", "nobias"])]
    max: bool,

    /// Stage 1 (SSV) threshold
    #[arg(long = "F1", default_value = "0.02", allow_hyphen_values = true)]
    f1: f64,

    /// Stage 2 (Vit) threshold
    #[arg(long = "F2", default_value = "3e-3", allow_hyphen_values = true)]
    f2: f64,

    /// Stage 3 (Fwd) threshold
    #[arg(long = "F3", default_value = "3e-5", allow_hyphen_values = true)]
    f3: f64,

    /// Turn off composition bias filter
    #[arg(long = "nobias")]
    nobias: bool,

    /// Turn off biased composition score corrections
    #[arg(long = "nonull2")]
    nonull2: bool,

    /// Set number of comparisons done for E-value calculation
    #[arg(short = 'Z', value_parser = parse_positive_f64)]
    z_value: Option<f64>,

    /// Random number seed
    #[arg(long = "seed", default_value = "42")]
    seed: u32,

    /// Only search the top strand
    #[arg(long = "watson", conflicts_with = "crick")]
    watson: bool,

    /// Only search the bottom strand
    #[arg(long = "crick", conflicts_with = "watson")]
    crick: bool,

    /// Window length (max expected hit length)
    #[arg(long = "w_length", value_parser = parse_window_length)]
    w_length: Option<i32>,

    /// Tail mass for deriving window length
    #[arg(long = "w_beta", value_parser = parse_window_beta)]
    w_beta: Option<f64>,

    /// Window length for biased-composition modifier at MSV stage
    #[arg(long = "B1", default_value = "110", conflicts_with_all = ["max", "nobias"], hide = true)]
    b1: usize,

    /// Window length for biased-composition modifier at Viterbi stage
    #[arg(long = "B2", default_value = "240", conflicts_with_all = ["max", "nobias"], hide = true)]
    b2: usize,

    /// Window length for biased-composition modifier at Forward stage
    #[arg(long = "B3", default_value = "1000", conflicts_with_all = ["max", "nobias"], hide = true)]
    b3: usize,

    /// Override default background probabilities; accepted for compatibility
    #[arg(long = "bgfile", hide = true)]
    bgfile: Option<PathBuf>,

    /// Number of CPU threads
    #[arg(long = "cpu", default_value = "0")]
    cpu: usize,

    /// Save per-sequence hits to tabular file
    #[arg(long = "tblout")]
    tblout: Option<PathBuf>,

    /// Save Dfam-style table of hits and domains
    #[arg(long = "dfamtblout")]
    dfamtblout: Option<PathBuf>,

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

fn parse_window_length(s: &str) -> Result<i32, String> {
    let value = s
        .parse::<i32>()
        .map_err(|e| format!("invalid window length: {e}"))?;
    if value > 0 {
        Ok(value)
    } else {
        Err("--w_length must be > 0 and fit in a 32-bit signed integer".to_string())
    }
}

fn parse_window_beta(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid window-length beta value: {e}"))?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("Invalid window-length beta value".to_string())
    }
}

/// Entry point for `nhmmscan`: scan each nucleotide query against every HMM in
/// a DNA HMM database and report a ranked, E-value-thresholded hit table.
///
/// Per-query, profiles are built once-per-HMM in parallel via rayon and scored
/// through the nhmmer long-target path on the requested strand(s). Hits are
/// adjusted into scan E-value space, deduplicated by model/alignment position,
/// thresholded, and printed with HMM names in the target column. Corresponds
/// to `serial_master()`/`serial_loop()` in `hmmer/src/nhmmscan.c`.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let cmdline = args.join(" ");
    let table_cmdline = normalize_nhmmscan_table_cmdline(&cmdline);
    let raw_args = hmmer_pure_rs::util::apply_hmmer_ncpu_env_default(args);
    let raw_args = crate::subcmd::expand_long_option_abbrevs(
        &<Args as clap::CommandFactory>::command(),
        raw_args,
    );
    let args = Args::parse_from(&raw_args);
    let given = GivenOptions::new(&<Args as clap::CommandFactory>::command(), &raw_args);
    // nhmmscan.c: decode --qformat.
    let qformat = args.qformat.as_deref().map(|f| {
        SequenceFormat::from_name(f).unwrap_or_else(|| {
            crate::subcmd::p7_fail(format!(
                "{f} is not a recognized input sequence file format\n"
            ))
        })
    });
    if matches!(args.w_length, Some(0..=3)) {
        eprintln!("Invalid window length value");
        std::process::exit(1);
    }

    logsum::p7_flogsuminit();

    if args.cpu > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.cpu)
            .start_handler(|_| hmmer_pure_rs::util::simd_env::init())
            .build_global()
            .ok();
    }

    // C nhmmscan requires a pressed HMM database and refuses plain ASCII HMMs.
    let pressed_available = pressed::pressed_db_available(&args.hmmdb).unwrap_or_else(|e| {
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
    // --bgfile is read with the database's alphabet.
    let background = args.bgfile.as_ref().and_then(|path| {
        let abc_type = db.hmms().first()?.abc_type;
        let abc = Alphabet::new(abc_type).unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
        let mut bg = Bg::new(&abc);
        if let Err(e) = bg.read_file(&abc, path) {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
        Some(bg)
    });
    let mut options = NucleotideScanOptions::default();
    options.pipeline = pipeline_options(&args);
    options.strands = match (args.watson, args.crick) {
        (true, false) => Strands::Forward,
        (false, true) => Strands::Reverse,
        _ => Strands::Both,
    };
    options.background = background;
    // `--cpu 0` scores the models on this thread; otherwise on the global
    // pool built above.
    options.threads = if args.cpu == 0 { 1 } else { 0 };
    let scanner = NucleotideScanner::with_options(db, options).unwrap_or_else(|e| {
        let detail = crate::subcmd::error_detail(&e);
        match e {
            HmmerError::MissingCutoff(_) => eprintln!("Error: {detail}"),
            // nhmmscan.c:360: the MAXL check.
            HmmerError::Format(_) if detail.starts_with("No MAXL") => {
                eprintln!("\nError: {detail}")
            }
            _ => eprintln!("Error reading HMM database: {detail}"),
        }
        std::process::exit(1);
    });

    // nhmmscan.c: open the query sequence file once the database's alphabet is
    // known, before the output files and the header.
    let seqfile_name = args.seqfile.display().to_string();
    let mut sqf = sequence::SeqFile::open_digital(&args.seqfile, qformat, scanner.alphabet())
        .unwrap_or_else(|e| {
            crate::subcmd::exit_seqfile_open_error(
                e,
                &seqfile_name,
                crate::subcmd::SeqOpenWording::Sequence,
            )
        });
    // nhmmscan.c:372-373: the query must be unaligned.
    if sqf.format().is_some_and(SequenceFormat::is_alignment) {
        crate::subcmd::p7_fail(format!(
            "{seqfile_name} contains a multiple sequence alignment; expect unaligned sequences, like FASTA\n"
        ));
    }

    let mut tblout_file = args.tblout.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating tblout file: {}", e);
            std::process::exit(1);
        })
    });
    let mut dfamtblout_file = args.dfamtblout.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating dfamtblout file: {}", e);
            std::process::exit(1);
        })
    });

    let mut output_file = args.output.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating output file: {}", e);
            std::process::exit(1);
        })
    });
    let stdout = std::io::stdout();
    let mut stdout_lock = stdout.lock();
    let out: &mut dyn Write = match output_file {
        Some(ref mut file) => file,
        None => &mut stdout_lock,
    };

    writeln!(
        out,
        "# nhmmscan :: search DNA sequence(s) against a DNA profile database"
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
    write_option_header(out, &args, &given)
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

    let report_options = ReportOptions {
        show_accessions: args.acc,
        alignments: !args.noali,
        line_width: (!args.notextw).then(|| args.textw.unwrap_or(120)),
        ..ReportOptions::default()
    };

    let mut sq = Sequence::new();
    let mut query_idx = 0usize;
    while sqf.read(&mut sq).unwrap_or_else(|e| {
        out.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        crate::subcmd::exit_seqfile_read_error(e, &seqfile_name, false)
    }) {
        query_idx += 1;
        // C prints the header before searching (nhmmscan.c serial_master).
        crate::report::write_sequence_query_header(
            out,
            &sq.name,
            sq.n,
            Some(&sq.acc),
            Some(&sq.desc),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        let results = scanner.scan(&sq).unwrap_or_else(|e| {
            eprintln!("Error: {}", crate::subcmd::error_detail(&e));
            std::process::exit(1);
        });
        if let Some(ref mut f) = tblout_file {
            results
                .write_tblout(f, query_idx == 1)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = dfamtblout_file {
            results
                .write_dfamtblout(f)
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
                "nhmmscan",
                "SCAN",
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

/// C: output_header (nhmmscan.c), after the banner: one line per option
/// that `esl_opt_IsUsed` reports, in C's order. `--cpu` defaults to "0" here.
fn write_option_header(out: &mut dyn Write, args: &Args, o: &GivenOptions) -> std::io::Result<()> {
    writeln!(
        out,
        "# query sequence file:             {}",
        args.seqfile.display()
    )?;
    writeln!(
        out,
        "# target HMM database:             {}",
        args.hmmdb.display()
    )?;
    if o.is_used("-o", None) {
        writeln!(out, "# output directed to file:         {}", o.string("-o"))?;
    }
    if o.is_used("--tblout", None) {
        writeln!(
            out,
            "# per-seq hits tabular output:     {}",
            o.string("--tblout")
        )?;
    }
    if o.is_used("--dfamtblout", None) {
        writeln!(
            out,
            "# hits output in Dfam format:      {}",
            o.string("--dfamtblout")
        )?;
    }
    if o.is_used("--acc", None) {
        writeln!(out, "# prefer accessions over names:    yes")?;
    }
    if o.is_used("--noali", None) {
        writeln!(out, "# show alignments in output:       no")?;
    }
    if o.is_used("--notextw", None) {
        writeln!(out, "# max ASCII text line length:      unlimited")?;
    }
    if o.is_used("--textw", Some("120")) {
        writeln!(
            out,
            "# max ASCII text line length:      {}",
            o.integer("--textw")
        )?;
    }
    if o.is_used("-E", Some("10.0")) {
        writeln!(
            out,
            "# profile reporting threshold:     E-value <= {}",
            fmt_g(o.real("-E"))
        )?;
    }
    if o.is_used("-T", None) {
        writeln!(
            out,
            "# profile reporting threshold:     score >= {}",
            fmt_g(o.real("-T"))
        )?;
    }
    if o.is_used("--incE", Some("0.01")) {
        writeln!(
            out,
            "# profile inclusion threshold:     E-value <= {}",
            fmt_g(o.real("--incE"))
        )?;
    }
    if o.is_used("--incT", None) {
        writeln!(
            out,
            "# profile inclusion threshold:     score >= {}",
            fmt_g(o.real("--incT"))
        )?;
    }
    if o.is_used("--cut_ga", None) {
        writeln!(out, "# model-specific thresholding:     GA cutoffs")?;
    }
    if o.is_used("--cut_nc", None) {
        writeln!(out, "# model-specific thresholding:     NC cutoffs")?;
    }
    if o.is_used("--cut_tc", None) {
        writeln!(out, "# model-specific thresholding:     TC cutoffs")?;
    }
    if o.is_used("--max", None) {
        writeln!(
            out,
            "# Max sensitivity mode:            on [all heuristic filters off]"
        )?;
    }
    if o.is_used("--F1", Some("0.02")) {
        writeln!(
            out,
            "# MSV filter P threshold:       <= {}",
            fmt_g(o.real("--F1"))
        )?;
    }
    if o.is_used("--F2", Some("3e-3")) {
        writeln!(
            out,
            "# Vit filter P threshold:       <= {}",
            fmt_g(o.real("--F2"))
        )?;
    }
    if o.is_used("--F3", Some("3e-5")) {
        writeln!(
            out,
            "# Fwd filter P threshold:       <= {}",
            fmt_g(o.real("--F3"))
        )?;
    }
    if o.is_used("--nobias", None) {
        writeln!(out, "# biased composition HMM filter:   off")?;
    }
    if o.is_used("--B1", Some("110")) {
        writeln!(
            out,
            "# biased comp MSV window len:      {}",
            o.integer("--B1")
        )?;
    }
    if o.is_used("--B2", Some("240")) {
        writeln!(
            out,
            "# biased comp Viterbi window len:  {}",
            o.integer("--B2")
        )?;
    }
    if o.is_used("--B3", Some("1000")) {
        writeln!(
            out,
            "# biased comp Forward window len:  {}",
            o.integer("--B3")
        )?;
    }
    if o.is_used("--bgfile", None) {
        writeln!(
            out,
            "# file with custom bg probs:       {}",
            o.string("--bgfile")
        )?;
    }
    if o.is_used("--nonull2", None) {
        writeln!(out, "# null2 bias corrections:          off")?;
    }
    if o.is_used("--watson", None) {
        writeln!(out, "# search only top strand:          on")?;
    }
    if o.is_used("--crick", None) {
        writeln!(out, "# search only bottom strand:       on")?;
    }
    if o.is_used("-Z", None) {
        writeln!(
            out,
            "# sequence search space set to:    {}",
            fmt_fixed0(o.real("-Z"))
        )?;
    }
    o.write_seed_lines(out)?;
    if o.is_used("--qformat", None) {
        writeln!(
            out,
            "# input seqfile format asserted:   {}",
            o.string("--qformat")
        )?;
    }
    if o.is_used("--w_beta", None) {
        writeln!(
            out,
            "# window length beta value:        {}",
            fmt_g(o.real("--w_beta"))
        )?;
    }
    if o.is_used("--w_length", None) {
        writeln!(
            out,
            "# window length :                  {}",
            o.integer("--w_length")
        )?;
    }
    if o.is_used("--cpu", Some("0")) {
        match o.integer("--cpu") {
            0 => writeln!(out, "# multithread parallelization:     off")?,
            n => writeln!(out, "# multithread parallelization:     {n} workers")?,
        }
    }
    writeln!(out, "{HEADER_RULE}")?;
    writeln!(out)
}

fn normalize_nhmmscan_table_cmdline(cmdline: &str) -> String {
    let mut tokens = cmdline.split_whitespace();
    match (tokens.next(), tokens.next()) {
        (Some(_wrapper), Some("nhmmscan")) => {
            let rest = tokens.collect::<Vec<_>>();
            if rest.is_empty() {
                "nhmmscan".to_string()
            } else {
                format!("nhmmscan {}", rest.join(" "))
            }
        }
        _ => cmdline.to_string(),
    }
}

/// Pipeline options from the nhmmscan command line (C: the `go` options read by
/// `p7_pipeline_Create`).
fn pipeline_options(args: &Args) -> PipelineOptions {
    let mut opts = PipelineOptions::nhmmscan();
    opts.report = match args.score_threshold {
        Some(t) => Threshold::Bits(t),
        None => Threshold::Evalue(args.e_value),
    };
    opts.include = match args.inc_t {
        Some(t) => Threshold::Bits(t),
        None => Threshold::Evalue(args.inc_e),
    };
    opts.model_cutoff = if args.cut_ga {
        Some(ModelCutoff::Gathering)
    } else if args.cut_tc {
        Some(ModelCutoff::Trusted)
    } else if args.cut_nc {
        Some(ModelCutoff::Noise)
    } else {
        None
    };
    opts.f1 = args.f1;
    opts.f2 = args.f2;
    opts.f3 = args.f3;
    opts.max_sensitivity = args.max;
    opts.bias_filter = !args.nobias;
    opts.null2 = !args.nonull2;
    opts.seed = args.seed;
    opts.bias_windows = [args.b1, args.b2, args.b3];
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no options given, the command's pipeline options must equal the
    /// library defaults for this command (REFACTOR_PLAN.md principle 9).
    #[test]
    fn nhmmscan_default_pipeline_options_match_library_defaults() {
        let args = Args::try_parse_from(["nhmmscan", "db.hmm", "q.fa"]).unwrap();
        assert_eq!(pipeline_options(&args), PipelineOptions::nhmmscan());
    }

    #[test]
    fn nhmmscan_positionals_match_c_order() {
        let args = Args::try_parse_from(["nhmmscan", "models.hmm", "queries.fa"]).unwrap();

        assert_eq!(args.hmmdb, PathBuf::from("models.hmm"));
        assert_eq!(args.seqfile, PathBuf::from("queries.fa"));
    }

    #[test]
    fn nhmmscan_parses_c_output_options() {
        let args = Args::try_parse_from([
            "nhmmscan",
            "-o",
            "out.txt",
            "--tblout",
            "hits.tbl",
            "--dfamtblout",
            "dfam.tbl",
            "--acc",
            "--noali",
            "--notextw",
            "models.hmm",
            "queries.fa",
        ])
        .unwrap();

        assert_eq!(args.output, Some(PathBuf::from("out.txt")));
        assert_eq!(args.tblout, Some(PathBuf::from("hits.tbl")));
        assert_eq!(args.dfamtblout, Some(PathBuf::from("dfam.tbl")));
        assert!(args.acc);
        assert!(args.noali);
        assert!(args.notextw);
    }

    #[test]
    fn nhmmscan_parses_c_threshold_options() {
        let args = Args::try_parse_from([
            "nhmmscan",
            "-T",
            "42",
            "--incT",
            "40",
            "-Z",
            "45000000",
            "--seed",
            "7",
            "models.hmm",
            "queries.fa",
        ])
        .unwrap();
        assert_eq!(args.score_threshold, Some(42.0));
        assert_eq!(args.inc_t, Some(40.0));
        assert_eq!(args.z_value, Some(45_000_000.0));
        assert_eq!(args.seed, 7);

        let args =
            Args::try_parse_from(["nhmmscan", "--cut_ga", "models.hmm", "queries.fa"]).unwrap();
        assert_eq!(
            pipeline_options(&args).model_cutoff,
            Some(ModelCutoff::Gathering)
        );

        assert!(
            Args::try_parse_from(["nhmmscan", "--domZ", "1", "models.hmm", "queries.fa"]).is_err()
        );
        assert!(
            Args::try_parse_from(["nhmmscan", "--domE", "1", "models.hmm", "queries.fa"]).is_err()
        );
    }

    #[test]
    fn nhmmscan_accepts_negative_space_separated_f_values() {
        // C --F1/--F2/--F3 are eslARG_REAL with no range; the space-separated
        // negative form is accepted. allow_hyphen_values matches C instead of
        // treating "-0.5" as an unknown flag.
        let args = Args::try_parse_from([
            "nhmmscan",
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
