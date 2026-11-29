//! hmmbuild — build profile HMM(s) from multiple sequence alignment(s).

use std::io::{BufReader, Read, Write};
use std::path::PathBuf;

use clap::{ArgAction, Parser};

use hmmer_pure_rs::alphabet::{Alphabet, AlphabetType};
use hmmer_pure_rs::bg::Bg;
use hmmer_pure_rs::builder;
use hmmer_pure_rs::calibrate::CalibrationConfig;
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::model_build::mean_match_relative_entropy;
use hmmer_pure_rs::msa;
use hmmer_pure_rs::output::{fmt_fixed3, fmt_width6_3, fmt_width8_2};
use hmmer_pure_rs::prior::PriorStrategy;
use hmmer_pure_rs::seqmodel;
use hmmer_pure_rs::{Architecture, BuildOptions, ModelBuilder, ScoreMatrixSource};

#[derive(Parser)]
#[command(
    name = "hmmbuild",
    about = "Build profile HMM(s) from multiple sequence alignment(s)"
)]
struct Args {
    /// Output HMM file
    hmmfile: PathBuf,
    /// Input alignment file (Stockholm format)
    msafile: PathBuf,

    /// Name the HMM
    #[arg(short = 'n')]
    name: Option<String>,

    /// Direct summary output to file, not stdout
    #[arg(short = 'o')]
    summary_out: Option<PathBuf>,

    /// Resave processed input alignment to file
    #[arg(short = 'O')]
    msa_out: Option<PathBuf>,

    /// Assert input alignment file format
    #[arg(long = "informat")]
    informat: Option<String>,

    /// Use DNA alphabet
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["rna", "amino"])]
    dna: bool,

    /// Use RNA alphabet
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["dna", "amino"])]
    rna: bool,

    /// Use protein alphabet
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["dna", "rna"])]
    amino: bool,

    /// Assign consensus columns from RF annotation
    #[arg(long, action = ArgAction::SetTrue, conflicts_with = "fast")]
    hand: bool,

    /// Assign consensus columns by residue fraction
    #[arg(long, action = ArgAction::SetTrue)]
    fast: bool,

    /// Henikoff position-based weights (default; accepted for C compatibility)
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wgsc", "wblosum", "wnone", "wgiven"])]
    wpb: bool,

    /// Gerstein/Sonnhammer/Chothia tree weights
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wblosum", "wnone", "wgiven"])]
    wgsc: bool,

    /// Henikoff simple filter weights
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wnone", "wgiven"])]
    wblosum: bool,

    /// No relative sequence weighting; set all weights to 1
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wblosum", "wgiven"])]
    wnone: bool,

    /// Use weights as given in MSA file
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wblosum", "wnone"])]
    wgiven: bool,

    /// For --wblosum: set identity cutoff
    #[arg(long = "wid", default_value = "0.62", value_parser = parse_unit_f64)]
    wid: f64,

    /// Entropy effective sequence weighting (default; accepted for C compatibility)
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["eentexp", "eclust", "enone", "eset"])]
    eent: bool,

    /// Entropy effective sequence weighting with exponent-based scaling
    #[arg(long = "eentexp", action = ArgAction::SetTrue, conflicts_with_all = ["eent", "eclust", "enone", "eset"])]
    eentexp: bool,

    /// Set effective sequence number to single-linkage cluster count
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["eent", "eentexp", "enone", "eset"])]
    eclust: bool,

    /// For --eclust: set identity cutoff
    #[arg(long = "eid", default_value = "0.62", value_parser = parse_unit_f64)]
    eid: f64,

    /// No effective sequence weighting; use the raw sequence count
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["eent", "eentexp", "eclust", "eset"])]
    enone: bool,

    /// Set effective sequence number for all models
    #[arg(long = "eset", conflicts_with_all = ["eent", "eentexp", "eclust", "enone"])]
    eset: Option<f32>,

    /// No prior; use observed counts only
    #[arg(long, action = ArgAction::SetTrue, conflicts_with = "plaplace")]
    pnone: bool,

    /// Use a Laplace +1 prior
    #[arg(long, action = ArgAction::SetTrue, conflicts_with = "pnone")]
    plaplace: bool,

    /// Minimum relative entropy target for entropy effective sequence weighting
    #[arg(long = "ere", value_parser = parse_positive_f64)]
    ere: Option<f64>,

    /// Entropy target sigma parameter
    #[arg(long = "esigma", default_value = "45.0", value_parser = parse_positive_f64)]
    esigma: f64,

    /// Random number seed for E-value calibration
    #[arg(long = "seed", default_value = "42")]
    seed: u32,

    /// Number of parallel CPU workers (accepted for C compatibility)
    #[arg(long = "cpu", default_value = "2")]
    cpu: usize,

    #[arg(
        long = "stall",
        action = ArgAction::SetTrue,
        help = "arrest after start: for attaching debugger to process"
    )]
    stall: bool,

    /// Sym fraction threshold for match/insert (default 0.5)
    #[arg(long = "symfrac", default_value = "0.5", value_parser = parse_unit_f32, conflicts_with = "hand")]
    symfrac: f32,

    /// Sequence is called a fragment if L <= x*alignment_length
    #[arg(long = "fragthresh", default_value = "0.5", value_parser = parse_unit_f32)]
    fragthresh: f32,

    /// Use single-sequence builder path for one-sequence alignments
    #[arg(long = "singlemx", action = ArgAction::SetTrue)]
    singlemx: bool,

    /// Substitution score matrix choice for --singlemx
    #[arg(long = "mx", default_value = "BLOSUM62", conflicts_with = "mxfile")]
    matrix: String,

    /// Read substitution score matrix from file
    #[arg(long = "mxfile", conflicts_with = "matrix")]
    mxfile: Option<PathBuf>,

    /// Gap open probability for --singlemx
    #[arg(long = "popen", default_value = "0.02", value_parser = parse_popen)]
    popen: f64,

    /// Gap extend probability for --singlemx
    #[arg(long = "pextend", default_value = "0.4", value_parser = parse_pextend)]
    pextend: f64,

    /// Length of sequences for MSV Gumbel mu fit
    #[arg(long = "EmL", default_value = "200", value_parser = parse_positive_usize)]
    em_l: usize,

    /// Number of sequences for MSV Gumbel mu fit
    #[arg(long = "EmN", default_value = "200", value_parser = parse_positive_usize)]
    em_n: usize,

    /// Length of sequences for Viterbi Gumbel mu fit
    #[arg(long = "EvL", default_value = "200", value_parser = parse_positive_usize)]
    ev_l: usize,

    /// Number of sequences for Viterbi Gumbel mu fit
    #[arg(long = "EvN", default_value = "200", value_parser = parse_positive_usize)]
    ev_n: usize,

    /// Length of sequences for Forward exp tail tau fit
    #[arg(long = "EfL", default_value = "100", value_parser = parse_positive_usize)]
    ef_l: usize,

    /// Number of sequences for Forward exp tail tau fit
    #[arg(long = "EfN", default_value = "200", value_parser = parse_positive_usize)]
    ef_n: usize,

    /// Tail mass for Forward exponential tail tau fit
    #[arg(long = "Eft", default_value = "0.04", value_parser = parse_open_unit_f64)]
    eft: f64,

    /// Tail mass for deriving nucleotide model window length
    #[arg(long = "w_beta", value_parser = parse_window_beta)]
    w_beta: Option<f64>,

    /// Nucleotide model window length
    #[arg(long = "w_length", value_parser = parse_window_length)]
    w_length: Option<usize>,

    /// Pretend all inserts are length <= n
    #[arg(long = "maxinsertlen", value_parser = parse_maxinsertlen)]
    max_insert_len: Option<usize>,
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

fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let value = s
        .parse::<usize>()
        .map_err(|e| format!("invalid positive integer: {e}"))?;
    if value > 0 {
        Ok(value)
    } else {
        Err("value must be > 0".to_string())
    }
}

fn parse_open_unit_f64(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid probability: {e}"))?;
    if value > 0.0 && value < 1.0 {
        Ok(value)
    } else {
        Err("value must be > 0 and < 1".to_string())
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

fn parse_window_length(s: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|e| format!("invalid window length: {e}"))
}

fn parse_maxinsertlen(s: &str) -> Result<usize, String> {
    let value = s
        .parse::<usize>()
        .map_err(|e| format!("invalid max insert length: {e}"))?;
    if value >= 5 {
        Ok(value)
    } else {
        Err("value must be >= 5".to_string())
    }
}

fn parse_unit_f64(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid probability: {e}"))?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("value must be >= 0 and <= 1".to_string())
    }
}

/// Parse an f32 in C's `0<=x<=1` range (used for --symfrac and --fragthresh).
fn parse_unit_f32(s: &str) -> Result<f32, String> {
    let value = s
        .parse::<f32>()
        .map_err(|e| format!("invalid real value: {e}"))?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("value must be >= 0 and <= 1".to_string())
    }
}

fn parse_popen(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid gap open probability: {e}"))?;
    if (0.0..0.5).contains(&value) {
        Ok(value)
    } else {
        Err("--popen must be >= 0 and < 0.5".to_string())
    }
}

fn parse_pextend(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid gap extend probability: {e}"))?;
    if (0.0..1.0).contains(&value) {
        Ok(value)
    } else {
        Err("--pextend must be >= 0 and < 1".to_string())
    }
}

/// Entry point for `hmmbuild`: build profile HMM(s) from MSA(s) and write them
/// to a single output file.
///
/// Streams a Stockholm input, calls the builder pipeline per alignment, applies
/// optional name/alphabet overrides, and prints HMMER 3.4's per-MSA summary line
/// (`idx`, name, nodes, nseq, eff_nseq). Corresponds to `main()` /
/// `output_result()` in hmmer/src/hmmbuild.c (single-threaded path only).
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let seed_was_requested = args
        .iter()
        .any(|arg| arg == "--seed" || arg.starts_with("--seed="));
    let cpu_was_requested = args
        .iter()
        .any(|arg| arg == "--cpu" || arg.starts_with("--cpu="));
    let wid_was_requested = args
        .iter()
        .any(|arg| arg == "--wid" || arg.starts_with("--wid="));
    let eid_was_requested = args
        .iter()
        .any(|arg| arg == "--eid" || arg.starts_with("--eid="));
    let em_l_was_requested = args
        .iter()
        .any(|arg| arg == "--EmL" || arg.starts_with("--EmL="));
    let em_n_was_requested = args
        .iter()
        .any(|arg| arg == "--EmN" || arg.starts_with("--EmN="));
    let ev_l_was_requested = args
        .iter()
        .any(|arg| arg == "--EvL" || arg.starts_with("--EvL="));
    let ev_n_was_requested = args
        .iter()
        .any(|arg| arg == "--EvN" || arg.starts_with("--EvN="));
    let ef_l_was_requested = args
        .iter()
        .any(|arg| arg == "--EfL" || arg.starts_with("--EfL="));
    let ef_n_was_requested = args
        .iter()
        .any(|arg| arg == "--EfN" || arg.starts_with("--EfN="));
    let eft_was_requested = args
        .iter()
        .any(|arg| arg == "--Eft" || arg.starts_with("--Eft="));
    let popen_was_requested = args
        .iter()
        .any(|arg| arg == "--popen" || arg.starts_with("--popen="));
    let pextend_was_requested = args
        .iter()
        .any(|arg| arg == "--pextend" || arg.starts_with("--pextend="));
    let mx_was_requested = args
        .iter()
        .any(|arg| arg == "--mx" || arg.starts_with("--mx="));
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = Args::parse_from(&args);
    let _stall_compat = args.stall;

    // Alphabet (--amino/--dna/--rna) and construction (--fast/--hand) mutual
    // exclusion, the --symfrac/--fragthresh 0<=x<=1 range, and "--symfrac
    // requires --fast" (clap: conflicts_with --hand) are all enforced at parse
    // time by clap, matching C's ALPHOPTS/CONOPTS toggles, range columns, and
    // --symfrac reqs --fast in hmmbuild.c.
    if wid_was_requested && !args.wblosum {
        eprintln!("Error: --wid only works in combination with --wblosum");
        std::process::exit(1);
    }
    if eid_was_requested && !args.eclust {
        eprintln!("Error: --eid only works in combination with --eclust");
        std::process::exit(1);
    }
    if matches!(args.w_length, Some(1..=3)) {
        eprintln!("Invalid window length value");
        std::process::exit(1);
    }
    if args.hmmfile == std::path::Path::new("-") {
        eprintln!("Error: hmmbuild cannot write <hmmfile_out> to stdout; use a file path");
        std::process::exit(1);
    }
    if !args.singlemx && (mx_was_requested || args.mxfile.is_some()) {
        eprintln!("Error: hmmbuild --mx and --mxfile currently require --singlemx");
        std::process::exit(1);
    }
    if args.singlemx {
        if let Some(path) = args.mxfile.as_ref() {
            std::fs::File::open(path).unwrap_or_else(|_| {
                // p7_builder_SetScoreSystem (p7_builder.c:307). C's hmmbuild
                // opens the alignment file before reaching this check, so it
                // reports a missing alignment first; this port validates the
                // score system up front. See TODO.md.
                eprintln!(
                    "\nError: Failed to set single query seq score system:\nFailed to find or open matrix file {}\n",
                    path.display()
                );
                std::process::exit(1);
            });
        } else if mx_was_requested && !seqmodel::is_known_builtin_score_matrix_name(&args.matrix) {
            // p7_builder_LoadScoreSystem (p7_builder.c:213).
            eprintln!(
                "\nError: Failed to set single query seq score system:\nno matrix named {} is available as a built-in\n",
                args.matrix
            );
            std::process::exit(1);
        }
    }
    if args.msafile == std::path::Path::new("-") && args.informat.is_none() {
        crate::subcmd::outln!("Must specify --informat to read <alifile> from stdin ('-')");
        std::process::exit(1);
    }
    if let Some(ref informat) = args.informat {
        if !is_supported_msa_format(informat) {
            eprintln!("{informat} is not a recognized input alignment file format");
            std::process::exit(1);
        }
    }

    // C opens the file (guessing its alphabet unless one is asserted) before
    // reading any alignment.
    let input_text = read_input_text(&args.msafile).unwrap_or_else(|e| {
        eprintln!("Error reading MSA file: {}", e);
        std::process::exit(1);
    });
    let format = msa_format(args.informat.as_deref());
    let abc = if args.dna {
        Alphabet::dna()
    } else if args.rna {
        Alphabet::rna()
    } else if args.amino {
        Alphabet::amino()
    } else {
        match msa::guess_alignment_file_alphabet(&input_text, format) {
            Some(t) => Alphabet::new(t).unwrap_or_else(|_| {
                crate::subcmd::exit_alphabet_guess_failure(&args.msafile, format)
            }),
            None => crate::subcmd::exit_alphabet_guess_failure(&args.msafile, format),
        }
    };
    let mut alignments =
        parse_build_alignments(&input_text, &args.msafile, format).unwrap_or_else(|e| {
            eprintln!("Error reading MSA file: {}", e);
            std::process::exit(1);
        });
    if args.name.is_some() && alignments.len() > 1 {
        eprintln!("Error: You can't use -n with an alignment database");
        std::process::exit(1);
    }
    if alignments.is_empty() {
        eprintln!("Error: no alignments found in {}", args.msafile.display());
        std::process::exit(1);
    }
    for alignment in &alignments {
        if let Err(e) = alignment.validate_digitizable(&abc) {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    }
    let bg = Bg::new(&abc);
    let nucleotide_singlemx =
        args.singlemx && matches!(abc.abc_type, AlphabetType::Dna | AlphabetType::Rna);
    // The label hmmbuild echoes for --singlemx. C prints the --mxfile path
    // (hmmbuild.c, "# subst score matrix (file)") when one is given, otherwise
    // the --mx value, with DNA1 substituted for nucleotide input
    // (hmmbuild.c:592).
    let singlemx_matrix_label: String = match args.mxfile.as_ref() {
        Some(path) => path.display().to_string(),
        None if nucleotide_singlemx && !mx_was_requested => "DNA1".to_string(),
        None => args.matrix.clone(),
    };
    let score_matrix = if args.singlemx {
        Some(if let Some(path) = args.mxfile.as_ref() {
            seqmodel::ScoreMatrix::from_file_for_alphabet(path, &abc).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            })
        } else {
            let matrix_name = if nucleotide_singlemx && !mx_was_requested {
                "DNA1"
            } else {
                args.matrix.as_str()
            };
            seqmodel::ScoreMatrix::builtin_for_alphabet(matrix_name, &abc).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            })
        })
    } else {
        None
    };

    let mut summary_file = args.summary_out.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating summary output file: {}", e);
            std::process::exit(1);
        })
    });
    let stdout = std::io::stdout();
    let mut stdout_lock = stdout.lock();
    let summary: &mut dyn Write = match summary_file {
        Some(ref mut file) => file,
        None => &mut stdout_lock,
    };

    // Build output file
    let mut out_file = std::fs::File::create(&args.hmmfile).unwrap_or_else(|e| {
        eprintln!("Error creating HMM file: {}", e);
        std::process::exit(1);
    });

    writeln!(
        summary,
        "# hmmbuild :: profile HMM construction from multiple sequence alignments"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(summary, "# HMMER 3.4 (Aug 2023); http://hmmer.org/")
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        summary,
        "# Copyright (C) 2023 Howard Hughes Medical Institute."
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        summary,
        "# Freely distributed under the BSD open source license."
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        summary,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        summary,
        "# input alignment file:             {}",
        args.msafile.display()
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(
        summary,
        "# output HMM file:                  {}",
        args.hmmfile.display()
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    if let Some(ref name) = args.name {
        writeln!(summary, "# name (the single) HMM:            {name}")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref path) = args.summary_out {
        writeln!(
            summary,
            "# output directed to file:          {}",
            path.display()
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref path) = args.msa_out {
        writeln!(
            summary,
            "# processed alignment resaved to:   {}",
            path.display()
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.amino {
        writeln!(summary, "# input alignment is asserted as:   protein")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.dna {
        writeln!(summary, "# input alignment is asserted as:   DNA")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.rna {
        writeln!(summary, "# input alignment is asserted as:   RNA")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.hand {
        writeln!(
            summary,
            "# model architecture construction:  hand-specified by RF annotation"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.symfrac != 0.5 {
        writeln!(
            summary,
            "# sym fraction for model structure: {}",
            fmt_fixed3(args.symfrac as f64)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.fragthresh != 0.5 {
        writeln!(
            summary,
            "# seq called frag if L <= x*alen:  {}",
            fmt_fixed3(args.fragthresh as f64)
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.singlemx {
        writeln!(
            summary,
            "# single sequence builder:          substitution matrix"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        writeln!(summary, "# use score matrix for 1-seq MSAs:  on")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        writeln!(
            summary,
            "# substitution score matrix:        {}",
            singlemx_matrix_label
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if popen_was_requested {
        writeln!(
            summary,
            "# gap open probability:             {:.6}",
            args.popen
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if pextend_was_requested {
        writeln!(
            summary,
            "# gap extend probability:           {:.6}",
            args.pextend
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.wnone {
        writeln!(summary, "# relative weighting scheme:        none")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.wgsc {
        writeln!(summary, "# relative weighting scheme:        G/S/C")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.wblosum {
        writeln!(summary, "# relative weighting scheme:        BLOSUM filter")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.wgiven {
        writeln!(summary, "# relative weighting scheme:        given")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.wblosum {
        writeln!(
            summary,
            "# frac id cutoff for BLOSUM wgts:   {:.6}",
            args.wid
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.enone {
        writeln!(summary, "# effective seq number scheme:      none")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.eentexp {
        writeln!(
            summary,
            "# effective seq number scheme:      entropy weighting using exponent-based scaling"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.eclust {
        writeln!(
            summary,
            "# effective seq number scheme:      single linkage clusters"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(eset) = args.eset {
        writeln!(
            summary,
            "# effective seq number:             set to {:.6}",
            eset
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.eclust {
        writeln!(
            summary,
            "# frac id cutoff for --eclust:      {:.6}",
            args.eid
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.pnone {
        writeln!(summary, "# prior scheme:                     none")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.plaplace {
        writeln!(summary, "# prior scheme:                     Laplace")
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ere) = args.ere {
        writeln!(
            summary,
            "# minimum rel entropy target:       {:.6} bits",
            ere
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if args.esigma != 45.0 {
        writeln!(
            summary,
            "# entropy target sigma parameter:   {:.6} bits",
            args.esigma
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if seed_was_requested {
        if args.seed == 0 {
            writeln!(
                summary,
                "# random number seed:               one-time arbitrary"
            )
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        } else {
            writeln!(summary, "# random number seed set to:        {}", args.seed)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
    }
    if cpu_was_requested {
        writeln!(summary, "# number of worker threads:         {}", args.cpu)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if em_l_was_requested {
        writeln!(summary, "# seq length for MSV Gumbel mu fit: {}", args.em_l)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if em_n_was_requested {
        writeln!(summary, "# seq number for MSV Gumbel mu fit: {}", args.em_n)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if ev_l_was_requested {
        writeln!(summary, "# seq length for Vit Gumbel mu fit: {}", args.ev_l)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if ev_n_was_requested {
        writeln!(summary, "# seq number for Vit Gumbel mu fit: {}", args.ev_n)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if ef_l_was_requested {
        writeln!(summary, "# seq length for Fwd exp tau fit:   {}", args.ef_l)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if ef_n_was_requested {
        writeln!(summary, "# seq number for Fwd exp tau fit:   {}", args.ef_n)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if eft_was_requested {
        writeln!(
            summary,
            "# tail mass for Fwd exp tau fit:    {:.6}",
            args.eft
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(max_insert_len) = args.max_insert_len {
        writeln!(
            summary,
            "# max insert length:                {}",
            max_insert_len
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(w_beta) = args.w_beta {
        writeln!(
            summary,
            "# window length tail mass:          {} bits",
            w_beta
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(w_length) = args.w_length {
        writeln!(summary, "# window length :                   {}", w_length)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    writeln!(
        summary,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    writeln!(summary).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    if abc.abc_type == AlphabetType::Amino {
        writeln!(
            summary,
            "# idx name                  nseq  alen  mlen eff_nseq re/pos description"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        writeln!(
            summary,
            "#---- -------------------- ----- ----- ----- -------- ------ -----------"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    } else {
        writeln!(
            summary,
            "# idx name                  nseq  alen  mlen     W eff_nseq re/pos description"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        writeln!(
            summary,
            "#---- -------------------- ----- ----- ----- ----- -------- ------ -----------"
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    let mut msa_out = args.msa_out.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating processed alignment output file: {}", e);
            std::process::exit(1);
        })
    });
    let mut options = BuildOptions::default();
    options.architecture = if args.hand {
        Architecture::Hand
    } else {
        Architecture::Fast {
            symfrac: args.symfrac,
        }
    };
    options.fragment_threshold = args.fragthresh;
    options.weighting = if args.wnone {
        builder::RelativeWeighting::None
    } else if args.wgsc {
        builder::RelativeWeighting::Gsc
    } else if args.wblosum {
        builder::RelativeWeighting::Blosum {
            identity_cutoff: args.wid,
        }
    } else if args.wgiven {
        builder::RelativeWeighting::Given
    } else {
        builder::RelativeWeighting::PositionBased
    };
    options.effective_seqs = if args.enone {
        builder::EffectiveSeqNumber::None
    } else if args.eclust {
        builder::EffectiveSeqNumber::Cluster {
            identity_cutoff: args.eid,
        }
    } else if let Some(eset) = args.eset {
        builder::EffectiveSeqNumber::Set(eset)
    } else if args.eentexp {
        builder::EffectiveSeqNumber::EntropyExp {
            target_re: args.ere,
            target_sigma: Some(args.esigma),
        }
    } else {
        builder::EffectiveSeqNumber::Entropy {
            target_re: args.ere,
            target_sigma: Some(args.esigma),
        }
    };
    options.prior = if args.pnone {
        PriorStrategy::None
    } else if args.plaplace {
        PriorStrategy::Laplace
    } else {
        PriorStrategy::Default
    };
    options.calibration = CalibrationConfig {
        em_l: args.em_l,
        em_n: args.em_n,
        ev_l: args.ev_l,
        ev_n: args.ev_n,
        ef_l: args.ef_l,
        ef_n: args.ef_n,
        eft: args.eft,
    };
    options.seed = args.seed;
    options.max_insert_length = args.max_insert_len;
    options.window_length = args.w_length;
    options.window_beta = args.w_beta;
    options.gap_open = popen_was_requested.then_some(args.popen);
    options.gap_extend = pextend_was_requested.then_some(args.pextend);
    options.single_sequence_matrix = score_matrix.map(ScoreMatrixSource::Matrix);
    let model_builder = ModelBuilder::new(abc.abc_type, options).unwrap_or_else(|e| {
        eprintln!(
            "\nError: Failed to set single query seq score system:\n{}\n",
            crate::subcmd::error_detail(&e)
        );
        std::process::exit(1);
    });

    let mut nnamed = 0usize;
    for (idx, alignment) in alignments.iter_mut().enumerate() {
        if let Err(msg) = set_msa_name(
            alignment,
            idx + 1,
            &mut nnamed,
            args.name.as_deref(),
            &args.msafile,
        ) {
            // p7_Fail("%s\n", errmsg)
            eprintln!("\nError: {msg}\n");
            std::process::exit(1);
        }
        let alignment = &*alignment;
        if args.hand && alignment.rf.is_none() {
            eprintln!("Model file does not contain an RF line, required for --hand.");
            std::process::exit(1);
        }
        if let Some(ref mut out) = msa_out {
            model_builder
                .write_processed_alignment(out, alignment)
                .unwrap_or_else(|e| {
                    eprintln!("Error writing processed alignment: {e}");
                    std::process::exit(1);
                });
        }
        let hmm = model_builder.build(alignment).unwrap_or_else(|e| {
            let detail = crate::subcmd::error_detail(&e);
            // build.c:191: p7_Fastmodelmaker reports a failed matassign2hmm
            // (here: no consensus columns) on stderr before the builder's
            // own message; p7_Handmodelmaker does not.
            if !args.hand && detail.contains("has no consensus columns w/") {
                eprintln!("hmm construction error during trace counting");
            }
            // hmmbuild.c:1045: p7_Fail("build failed: %s", bld->errbuf).
            eprintln!("\nError: build failed: {detail}");
            std::process::exit(1);
        });

        let rel_entropy = mean_match_relative_entropy(&hmm, &bg);
        let description = hmm.desc.as_deref().unwrap_or("");
        // hmmbuild.c:1291-1311 prints msa->name here, not hmm->name. The two
        // differ under --singlemx, where p7_SingleBuilder names the model after
        // the sequence (seqmodel.c:88) while the table still shows the
        // alignment's name (set by set_msa_name, including -n).
        let table_name: &str = &alignment.name;
        if abc.abc_type == AlphabetType::Amino {
            writeln!(
                summary,
                "{:<5} {} {:>5} {:>5} {:>5} {} {} {}",
                idx + 1,
                hmmer_pure_rs::output::pad_right(table_name, 20),
                alignment.nseq,
                alignment.alen,
                hmm.m,
                fmt_width8_2(hmm.eff_nseq as f64),
                fmt_width6_3(rel_entropy as f64),
                description,
            )
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        } else {
            writeln!(
                summary,
                "{:<5} {} {:>5} {:>5} {:>5} {:>5} {} {} {}",
                idx + 1,
                hmmer_pure_rs::output::pad_right(table_name, 20),
                alignment.nseq,
                alignment.alen,
                hmm.m,
                hmm.max_length,
                fmt_width8_2(hmm.eff_nseq as f64),
                fmt_width6_3(rel_entropy as f64),
                description,
            )
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }

        hmmfile::write_hmm(&mut out_file, &hmm).unwrap_or_else(|e| {
            eprintln!("Error writing HMM: {}", e);
            std::process::exit(1);
        });
    }
    writeln!(summary).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

    std::process::ExitCode::SUCCESS
}

/// The whole alignment input, from the file or stdin (`-`). C reads it
/// through a rewindable buffer, guessing the alphabet before parsing.
fn read_input_text(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    if path == std::path::Path::new("-") {
        let mut bytes = Vec::new();
        std::io::stdin().lock().read_to_end(&mut bytes)?;
        Ok(bytes)
    } else {
        std::fs::read(path)
    }
}

/// The alignments in `text`, read from `path` in `format`.
fn parse_build_alignments(
    text: &[u8],
    path: &std::path::Path,
    format: msa::MsaFormat,
) -> hmmer_pure_rs::errors::HmmerResult<Vec<msa::Msa>> {
    let name = if path == std::path::Path::new("-") {
        "alignment".to_string()
    } else {
        msa::alignment_name_from_path(path)
    };
    // Easel's A2M reader sets an implied RF line (x for consensus columns,
    // . for inserts; esl_msafile_a2m.c:522-528), but C hmmbuild only consults
    // RF under --hand; the RF line is carried into the model either way.
    let mut reader = text;
    Ok(match format {
        msa::MsaFormat::A2m => msa::read_a2m_from_reader(&mut reader, name)?,
        msa::MsaFormat::Afa => msa::read_afa_from_reader(&mut reader, name)?,
        msa::MsaFormat::Psiblast => msa::read_psiblast_from_reader(&mut reader, name)?,
        msa::MsaFormat::Clustal => msa::read_clustal_from_reader(&mut reader, name)?,
        msa::MsaFormat::ClustalLike => msa::read_clustal_like_from_reader(&mut reader, name)?,
        msa::MsaFormat::Selex => msa::read_selex_from_reader(&mut reader, name)?,
        msa::MsaFormat::Phylip => msa::read_phylip_from_reader(&mut reader, name)?,
        msa::MsaFormat::Phylips => msa::read_phylips_from_reader(&mut reader, name)?,
        _ => msa::read_stockholm_preserved_from_reader(BufReader::new(reader))?
            .into_iter()
            .map(|record| record.msa)
            .collect(),
    })
}

/// The alignment format named by `--informat` (Stockholm without one).
fn msa_format(format: Option<&str>) -> msa::MsaFormat {
    match format {
        Some(f) if is_a2m_msa_format(f) => msa::MsaFormat::A2m,
        Some(f) if is_afa_msa_format(f) => msa::MsaFormat::Afa,
        Some(f) if is_psiblast_msa_format(f) => msa::MsaFormat::Psiblast,
        Some(f) if f.eq_ignore_ascii_case("clustallike") => msa::MsaFormat::ClustalLike,
        Some(f) if is_clustal_msa_format(f) => msa::MsaFormat::Clustal,
        Some(f) if is_selex_msa_format(f) => msa::MsaFormat::Selex,
        Some(f) if is_phylip_msa_format(f) => msa::MsaFormat::Phylip,
        Some(f) if is_phylips_msa_format(f) => msa::MsaFormat::Phylips,
        Some(f) if f.eq_ignore_ascii_case("pfam") => msa::MsaFormat::Pfam,
        _ => msa::MsaFormat::Stockholm,
    }
}

/// C: set_msa_name (hmmer/src/hmmbuild.c)
///
/// Name alignment number `nali` (from 1) before it is built: `-n`, else its
/// own name, else (first alignment only) the file name without suffix. In a
/// file of several alignments every one must be named. `nnamed` counts the
/// alignments that came with a name.
fn set_msa_name(
    msa: &mut msa::Msa,
    nali: usize,
    nnamed: &mut usize,
    hmm_name: Option<&str>,
    path: &std::path::Path,
) -> Result<(), String> {
    if nali == 1 {
        if let Some(name) = hmm_name {
            msa.name = name.to_string();
        } else if !msa.name.is_empty() {
            *nnamed += 1;
        } else if path != std::path::Path::new("-") {
            // esl_FileTail(filename, nosuffix=TRUE)
            msa.name = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
        } else {
            return Err(
                "Failed to set model name: msa has no name, no msa filename, and no -n".into(),
            );
        }
    } else {
        if hmm_name.is_some() {
            return Err("Oops. Wait. You can't use -n with an alignment database.".into());
        } else if !msa.name.is_empty() {
            *nnamed += 1;
        } else {
            // C prints cfg->nali + 1 after nali was already incremented
            // for this alignment, so the number is one past it.
            return Err(format!(
                "Oops. Wait. I need name annotation on each alignment in a multi MSA file; failed on #{}",
                nali + 1
            ));
        }
        if *nnamed != nali {
            return Err("Oops. Wait. I need name annotation on each alignment in a multi MSA file; first MSA didn't have one".into());
        }
    }
    Ok(())
}

fn is_supported_msa_format(format: &str) -> bool {
    is_stockholm_msa_format(format)
        || is_a2m_msa_format(format)
        || is_afa_msa_format(format)
        || is_psiblast_msa_format(format)
        || is_clustal_msa_format(format)
        || is_selex_msa_format(format)
        || is_phylip_msa_format(format)
        || is_phylips_msa_format(format)
}

fn is_stockholm_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("stockholm")
        || format.eq_ignore_ascii_case("sto")
        || format.eq_ignore_ascii_case("pfam")
}

fn is_a2m_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("a2m")
}

fn is_afa_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("afa")
        || format.eq_ignore_ascii_case("afasta")
        || format.eq_ignore_ascii_case("alignedfasta")
        || format.eq_ignore_ascii_case("aligned-fasta")
}

fn is_psiblast_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("psiblast")
}

fn is_clustal_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("clustal") || format.eq_ignore_ascii_case("clustallike")
}

fn is_selex_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("selex")
}

fn is_phylip_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("phylip")
}

fn is_phylips_msa_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("phylips")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmbuild_parses_summary_output_and_alphabet_assertions() {
        let args = Args::try_parse_from([
            "hmmbuild",
            "-o",
            "summary.txt",
            "--amino",
            "out.hmm",
            "in.sto",
        ])
        .unwrap();

        assert_eq!(args.summary_out, Some(PathBuf::from("summary.txt")));
        assert!(args.amino);
        assert_eq!(args.hmmfile, PathBuf::from("out.hmm"));
        assert_eq!(args.msafile, PathBuf::from("in.sto"));
    }

    #[test]
    fn hmmbuild_rejects_conflicting_alphabet_flags() {
        // C: ALPHOPTS toggle group -> "Options --amino and --dna conflict".
        assert!(
            Args::try_parse_from(["hmmbuild", "--amino", "--dna", "out.hmm", "in.sto"]).is_err()
        );
        assert!(Args::try_parse_from(["hmmbuild", "--dna", "--rna", "out.hmm", "in.sto"]).is_err());
        assert!(
            Args::try_parse_from(["hmmbuild", "--amino", "--rna", "out.hmm", "in.sto"]).is_err()
        );
    }

    #[test]
    fn hmmbuild_rejects_fast_and_hand_together() {
        // C: CONOPTS toggle group -> "Options --fast and --hand conflict".
        assert!(
            Args::try_parse_from(["hmmbuild", "--fast", "--hand", "out.hmm", "in.sto"]).is_err()
        );
    }

    #[test]
    fn hmmbuild_rejects_out_of_range_symfrac_and_fragthresh() {
        // C: --symfrac/--fragthresh range "0<=x<=1".
        assert!(Args::try_parse_from(["hmmbuild", "--symfrac", "2", "out.hmm", "in.sto"]).is_err());
        assert!(
            Args::try_parse_from(["hmmbuild", "--symfrac", "-0.1", "out.hmm", "in.sto"]).is_err()
        );
        assert!(
            Args::try_parse_from(["hmmbuild", "--fragthresh", "2", "out.hmm", "in.sto"]).is_err()
        );
        assert!(
            Args::try_parse_from(["hmmbuild", "--fragthresh", "-1", "out.hmm", "in.sto"]).is_err()
        );
        // Boundary values are accepted (0<=x<=1 is inclusive).
        assert!(Args::try_parse_from(["hmmbuild", "--symfrac", "0", "out.hmm", "in.sto"]).is_ok());
        assert!(Args::try_parse_from(["hmmbuild", "--symfrac", "1", "out.hmm", "in.sto"]).is_ok());
    }

    #[test]
    fn hmmbuild_symfrac_requires_fast_not_hand() {
        // C: --symfrac reqs --fast; with --hand (which toggles --fast off) it errors.
        assert!(Args::try_parse_from([
            "hmmbuild",
            "--hand",
            "--symfrac",
            "0.6",
            "out.hmm",
            "in.sto"
        ])
        .is_err());
        // --symfrac alone (fast is default-on) is fine.
        assert!(
            Args::try_parse_from(["hmmbuild", "--symfrac", "0.6", "out.hmm", "in.sto"]).is_ok()
        );
    }
}
