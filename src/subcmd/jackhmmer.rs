//! jackhmmer — iteratively search a protein sequence against a protein database.
//! Builds single-seq HMM, searches, collects hits into MSA, rebuilds, repeats.

use crate::report::*;
use crate::subcmd::{GivenOptions, HEADER_RULE};
use hmmer_pure_rs::output::{fmt_fixed0, fmt_g};
use std::io::Write;
use std::path::{Path, PathBuf};

use clap::{ArgAction, Parser};

use hmmer_pure_rs::alphabet::Alphabet;

use hmmer_pure_rs::builder;
use hmmer_pure_rs::calibrate::CalibrationConfig;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::msa::Msa;
use hmmer_pure_rs::pipeline::{PipelineOptions, Threshold};
use hmmer_pure_rs::prior::PriorStrategy;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::{self, Sequence, SequenceFormat};
use hmmer_pure_rs::{
    IterationState, IterativeSearch, IterativeSearchOptions, RoundResults, ScoreMatrixSource,
    SequenceModelBuilder, SequenceScoring,
};

const TARGET_BATCH_SIZE: usize = 256;

/// C's option table order (jackhmmer.c `options[]`), for the spoofed command
/// line of the tabular output's "# Option settings:" line.
const C_OPTION_ORDER: &[&str] = &[
    "-h",
    "-N",
    "-o",
    "-A",
    "--tblout",
    "--domtblout",
    "--chkhmm",
    "--chkali",
    "--acc",
    "--noali",
    "--notextw",
    "--textw",
    "--popen",
    "--pextend",
    "--mx",
    "--mxfile",
    "-E",
    "-T",
    "--domE",
    "--domT",
    "--incE",
    "--incT",
    "--incdomE",
    "--incdomT",
    "--cut_ga",
    "--cut_nc",
    "--cut_tc",
    "--max",
    "--F1",
    "--F2",
    "--F3",
    "--nobias",
    "--fast",
    "--hand",
    "--symfrac",
    "--fragthresh",
    "--wpb",
    "--wgsc",
    "--wblosum",
    "--wnone",
    "--wgiven",
    "--wid",
    "--eent",
    "--eentexp",
    "--eclust",
    "--enone",
    "--eset",
    "--ere",
    "--esigma",
    "--eid",
    "--pnone",
    "--plaplace",
    "--EmL",
    "--EmN",
    "--EvL",
    "--EvN",
    "--EfL",
    "--EfN",
    "--Eft",
    "--nonull2",
    "-Z",
    "--domZ",
    "--seed",
    "--qformat",
    "--tformat",
    "--cpu",
    "--stall",
    "--mpi",
];

#[derive(Parser)]
#[command(
    name = "jackhmmer",
    about = "Iteratively search a protein sequence against a protein database"
)]
struct Args {
    /// Direct output to file <f>, not stdout
    #[arg(short = 'o')]
    output: Option<PathBuf>,

    /// Query sequence file (FASTA)
    seqfile: PathBuf,
    /// Target sequence database (FASTA)
    seqdb: PathBuf,

    /// Assert query sequence file format
    #[arg(long = "qformat")]
    qformat: Option<String>,

    /// Assert target sequence database format
    #[arg(long = "tformat")]
    tformat: Option<String>,

    /// Maximum number of iterations
    #[arg(short = 'N', default_value = "5", value_parser = parse_nonzero_usize)]
    max_iterations: usize,

    /// Report sequences <= this E-value threshold
    #[arg(
        short = 'E',
        default_value = "10.0",
        value_parser = parse_positive_f64,
        conflicts_with = "score_threshold"
    )]
    e_value: f64,

    /// Report sequences >= this score threshold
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

    /// Include sequences <= this E-value threshold
    #[arg(
        long = "incE",
        default_value = "0.001",
        value_parser = parse_positive_f64,
        conflicts_with = "inc_t"
    )]
    inc_e: f64,

    /// Include sequences >= this score threshold
    #[arg(long = "incT", conflicts_with = "inc_e", allow_hyphen_values = true)]
    inc_t: Option<f64>,

    /// Include domains <= this E-value threshold
    #[arg(
        long = "incdomE",
        default_value = "0.001",
        value_parser = parse_positive_f64,
        conflicts_with = "incdom_t"
    )]
    incdom_e: f64,

    /// Include domains >= this score threshold
    #[arg(
        long = "incdomT",
        conflicts_with = "incdom_e",
        allow_hyphen_values = true
    )]
    incdom_t: Option<f64>,

    /// Hidden C-compatible model gathering cutoff flag
    #[arg(long = "cut_ga", hide = true)]
    cut_ga: bool,

    /// Hidden C-compatible model noise cutoff flag
    #[arg(long = "cut_nc", hide = true)]
    cut_nc: bool,

    /// Hidden C-compatible model trusted cutoff flag
    #[arg(long = "cut_tc", hide = true)]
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

    /// Gap open probability for the single-sequence query model
    #[arg(long = "popen", default_value = "0.02", value_parser = parse_popen)]
    popen: f64,

    /// Gap extend probability for the single-sequence query model
    #[arg(long = "pextend", default_value = "0.4", value_parser = parse_pextend)]
    pextend: f64,

    /// Substitution score matrix choice
    #[arg(long = "mx", default_value = "BLOSUM62", conflicts_with = "mxfile")]
    matrix: String,

    /// Read substitution score matrix from file
    #[arg(long = "mxfile")]
    mxfile: Option<PathBuf>,

    /// Hidden C-compatible fast architecture option, prohibited by jackhmmer
    #[arg(long = "fast", hide = true)]
    fast: bool,

    /// Hidden C-compatible hand architecture option, prohibited by jackhmmer
    #[arg(long = "hand", hide = true)]
    hand: bool,

    /// Hidden C-compatible fast architecture threshold, prohibited by jackhmmer
    #[arg(long = "symfrac", hide = true)]
    symfrac: Option<f64>,

    /// Henikoff position-based weights for post-round rebuilds (default)
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wgsc", "wblosum", "wnone"])]
    wpb: bool,

    /// Gerstein/Sonnhammer/Chothia tree weights for post-round rebuilds
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wblosum", "wnone"])]
    wgsc: bool,

    /// Henikoff simple filter weights for post-round rebuilds
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wnone"])]
    wblosum: bool,

    /// No relative sequence weighting in post-round rebuilds
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wblosum"])]
    wnone: bool,

    /// Hidden C-compatible given-weight option, prohibited by jackhmmer
    #[arg(long = "wgiven", hide = true)]
    wgiven: bool,

    /// For --wblosum: set identity cutoff
    #[arg(long = "wid", default_value = "0.62", value_parser = parse_unit_f64)]
    wid: f64,

    /// Entropy effective sequence weighting for post-round rebuilds (default)
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["eentexp", "eclust", "enone", "eset"])]
    eent: bool,

    /// Entropy effective sequence weighting with exponent-based scaling
    #[arg(long = "eentexp", action = ArgAction::SetTrue, conflicts_with_all = ["eent", "eclust", "enone", "eset"])]
    eentexp: bool,

    /// Set post-round effective sequence number to single-linkage cluster count
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["eent", "eentexp", "enone", "eset"])]
    eclust: bool,

    /// For --eclust: set identity cutoff
    #[arg(long = "eid", default_value = "0.62", value_parser = parse_unit_f64)]
    eid: f64,

    /// No post-round effective sequence weighting; use the raw sequence count
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["eent", "eentexp", "eclust", "eset"])]
    enone: bool,

    /// Set post-round effective sequence number for all models
    #[arg(long = "eset", conflicts_with_all = ["eent", "eentexp", "eclust", "enone"])]
    eset: Option<f32>,

    /// No post-round prior; use observed counts only
    #[arg(long, action = ArgAction::SetTrue, conflicts_with = "plaplace")]
    pnone: bool,

    /// Use a post-round Laplace +1 prior
    #[arg(long, action = ArgAction::SetTrue, conflicts_with = "pnone")]
    plaplace: bool,

    /// Minimum relative entropy target for post-round entropy weighting
    #[arg(long = "ere", value_parser = parse_positive_f64)]
    ere: Option<f64>,

    /// Entropy target sigma parameter for post-round entropy weighting
    #[arg(long = "esigma", default_value = "45.0", value_parser = parse_positive_f64)]
    esigma: f64,

    /// Sequence is called a fragment if L <= x*alignment_length
    #[arg(long = "fragthresh", default_value = "0.5", value_parser = parse_unit_f32)]
    fragthresh: f32,

    /// Number of CPU threads
    #[arg(long = "cpu", value_parser = crate::subcmd::parse_cpu, allow_negative_numbers = true, default_value = "2")]
    cpu: usize,

    /// Turn off composition bias filter
    #[arg(long = "nobias")]
    nobias: bool,

    /// Turn off biased composition score corrections
    #[arg(long = "nonull2")]
    nonull2: bool,

    /// Set number of comparisons for E-value calculation
    #[arg(short = 'Z', value_parser = parse_positive_f64)]
    z_value: Option<f64>,

    /// Set number of significant seqs for domain E-value calculation
    #[arg(long = "domZ", value_parser = parse_positive_f64)]
    domz_value: Option<f64>,

    /// Random number seed
    #[arg(long = "seed", default_value = "42")]
    seed: u32,

    /// Length of sequences for MSV Gumbel mu fit
    #[arg(long = "EmL", default_value = "200", value_parser = parse_nonzero_usize)]
    em_l: usize,

    /// Number of sequences for MSV Gumbel mu fit
    #[arg(long = "EmN", default_value = "200", value_parser = parse_nonzero_usize)]
    em_n: usize,

    /// Length of sequences for Viterbi Gumbel mu fit
    #[arg(long = "EvL", default_value = "200", value_parser = parse_nonzero_usize)]
    ev_l: usize,

    /// Number of sequences for Viterbi Gumbel mu fit
    #[arg(long = "EvN", default_value = "200", value_parser = parse_nonzero_usize)]
    ev_n: usize,

    /// Length of sequences for Forward exp tail tau fit
    #[arg(long = "EfL", default_value = "100", value_parser = parse_nonzero_usize)]
    ef_l: usize,

    /// Number of sequences for Forward exp tail tau fit
    #[arg(long = "EfN", default_value = "200", value_parser = parse_nonzero_usize)]
    ef_n: usize,

    /// Tail mass for Forward exponential tail tau fit
    #[arg(long = "Eft", default_value = "0.04", value_parser = parse_open_unit_f64)]
    eft: f64,

    /// Save per-sequence hits to tabular file
    #[arg(long = "tblout")]
    tblout: Option<PathBuf>,

    /// Save per-domain hits to tabular file
    #[arg(long = "domtblout")]
    domtblout: Option<PathBuf>,

    /// Save multiple alignment of hits to file
    #[arg(short = 'A')]
    ali_outfile: Option<PathBuf>,

    /// Prefer accessions over names in output
    #[arg(long = "acc")]
    show_acc: bool,

    /// Omit alignments from the main output
    #[arg(long = "noali")]
    noali: bool,

    /// Do not line-wrap the main text output
    #[arg(long = "notextw", conflicts_with = "textw")]
    notextw: bool,

    /// Set the target line width for the main text output
    #[arg(long = "textw", default_value = "120", value_parser = parse_textw)]
    textw: usize,

    /// Save HMM checkpoints to files <f>-<iteration>.hmm
    #[arg(long = "chkhmm")]
    chkhmm: Option<PathBuf>,

    /// Save alignment checkpoints to files <f>-<iteration>.sto
    #[arg(long = "chkali")]
    chkali: Option<PathBuf>,
}

fn parse_nonzero_usize(s: &str) -> Result<usize, String> {
    let value = s
        .parse::<usize>()
        .map_err(|e| format!("invalid positive integer: {e}"))?;
    if value > 0 {
        Ok(value)
    } else {
        Err("value must be > 0".to_string())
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

fn parse_unit_f32(s: &str) -> Result<f32, String> {
    let value = s
        .parse::<f32>()
        .map_err(|e| format!("invalid probability: {e}"))?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("value must be >= 0 and <= 1".to_string())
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

fn parse_textw(s: &str) -> Result<usize, String> {
    let value = s
        .parse::<usize>()
        .map_err(|e| format!("invalid text width: {e}"))?;
    if value >= 120 {
        Ok(value)
    } else {
        Err("--textw must be >= 120".to_string())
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

/// Entry point for `jackhmmer`: iteratively search a protein query against a
/// protein database, rebuilding the HMM each round from included hits until
/// convergence or `-N` iterations.
///
/// Round 1 builds a single-sequence HMM (phmmer-style); subsequent rounds
/// reuse the previous round's included-hit MSA augmented with the original
/// query to rebuild the model. Each round runs the standard pipeline against
/// the target DB in bounded parallel batches, applies E/incE thresholds,
/// reports the canonical per-sequence tabular block, and optionally writes
/// `--chkhmm`/`--chkali`/`--tblout`/`--domtblout` checkpoints. Corresponds to
/// `serial_master()` in hmmer/src/jackhmmer.c.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let wid_was_requested = args
        .iter()
        .any(|arg| arg == "--wid" || arg.starts_with("--wid="));
    let eid_was_requested = args
        .iter()
        .any(|arg| arg == "--eid" || arg.starts_with("--eid="));
    let raw_args =
        crate::subcmd::prepare_cpu_args(&<Args as clap::CommandFactory>::command(), args);
    let args = crate::subcmd::parse_cli::<Args, _, _>(&raw_args);
    let given = GivenOptions::new(&<Args as clap::CommandFactory>::command(), &raw_args);
    let table_cmdline = given.spoof_cmdline("jackhmmer", C_OPTION_ORDER);
    let pipeline_opts = pipeline_options(&args);
    // Filter thresholds as the pipeline applies them, for the statistics block.
    if args.cut_ga {
        crate::subcmd::outln!(
            "Failed to parse command line: jackhmmer does not accept a --cut-ga option"
        );
        std::process::exit(1);
    }
    if args.cut_nc {
        crate::subcmd::outln!(
            "Failed to parse command line: jackhmmer does not accept a --cut-nc option"
        );
        std::process::exit(1);
    }
    if args.cut_tc {
        crate::subcmd::outln!(
            "Failed to parse command line: jackhmmer does not accept a --cut-tc option"
        );
        std::process::exit(1);
    }
    if args.fast {
        crate::subcmd::outln!(
            "Failed to parse command line: jackhmmer does not accept a --fast option"
        );
        std::process::exit(1);
    }
    if args.hand {
        crate::subcmd::outln!(
            "Failed to parse command line: jackhmmer does not accept a --hand option"
        );
        std::process::exit(1);
    }
    if args.symfrac.is_some() {
        crate::subcmd::outln!(
            "Failed to parse command line: jackhmmer does not accept a --symfrac option"
        );
        std::process::exit(1);
    }
    if args.wgiven {
        crate::subcmd::outln!(
            "Failed to parse command line: jackhmmer does not accept a --wgiven option"
        );
        std::process::exit(1);
    }
    if wid_was_requested && !args.wblosum {
        eprintln!("Error: --wid only works in combination with --wblosum");
        std::process::exit(1);
    }
    if eid_was_requested && !args.eclust {
        eprintln!("Error: --eid only works in combination with --eclust");
        std::process::exit(1);
    }
    // jackhmmer.c:475-482: decode --qformat and --tformat.
    let qformat = decode_format(args.qformat.as_deref(), "input sequence file");
    let tformat = decode_format(args.tformat.as_deref(), "sequence database file");
    let rebuild_weighting = if args.wnone {
        builder::RelativeWeighting::None
    } else if args.wgsc {
        builder::RelativeWeighting::Gsc
    } else if args.wblosum {
        builder::RelativeWeighting::Blosum {
            identity_cutoff: args.wid,
        }
    } else {
        builder::RelativeWeighting::PositionBased
    };
    let rebuild_effn = if args.enone {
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
    let rebuild_prior = if args.pnone {
        PriorStrategy::None
    } else if args.plaplace {
        PriorStrategy::Laplace
    } else {
        PriorStrategy::Default
    };
    logsum::p7_flogsuminit();

    let workers = crate::subcmd::cap_worker_threads(args.cpu);
    if workers > 1 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .start_handler(|_| hmmer_pure_rs::util::simd_env::init())
            .build_global()
            .ok();
    }

    let abc = Alphabet::amino();

    // p7_builder_Create() + p7_builder_{Set,Load}ScoreSystem(),
    // jackhmmer.c:938-939.
    let mut scoring = SequenceScoring::protein();
    scoring.matrix = match args.mxfile.as_ref() {
        Some(mxfile) => ScoreMatrixSource::File(mxfile.clone()),
        None => ScoreMatrixSource::Builtin(args.matrix.clone()),
    };
    scoring.popen = args.popen;
    scoring.pextend = args.pextend;
    // bld->EmL .. bld->Eft (p7_builder.c:113-119).
    scoring.calibration = CalibrationConfig {
        em_l: args.em_l,
        em_n: args.em_n,
        ev_l: args.ev_l,
        ev_n: args.ev_n,
        ef_l: args.ef_l,
        ef_n: args.ef_n,
        eft: args.eft,
    };
    let models = SequenceModelBuilder::new(abc.abc_type, &scoring, args.seed).unwrap_or_else(|e| {
        eprintln!(
            "\nError: Failed to set single query seq score system:\n{}\n",
            crate::subcmd::error_detail(&e)
        );
        std::process::exit(1);
    });
    // jackhmmer.c:509-523: open the target database (which must be
    // rewindable), then the query file.
    let database = crate::subcmd::resolve_sequence_database_path(&args.seqdb);
    let seqdb_name = args.seqdb.display().to_string();
    let seqfile_name = args.seqfile.display().to_string();
    let open_db = || {
        sequence::SeqFile::open_digital(&database, tformat, &abc).unwrap_or_else(|e| {
            crate::subcmd::exit_seqfile_open_error(
                e,
                &seqdb_name,
                crate::subcmd::SeqOpenWording::TargetDatabase,
            )
        })
    };
    let mut first_db = Some(open_db());
    if !first_db.as_ref().is_some_and(|f| f.is_rewindable()) {
        crate::subcmd::p7_fail(format!(
            "Target sequence file {seqdb_name} isn't rewindable; jackhmmer requires that it is"
        ));
    }
    let mut query_sqf = sequence::SeqFile::open_digital(&args.seqfile, qformat, &abc)
        .unwrap_or_else(|e| {
            crate::subcmd::exit_seqfile_open_error(
                e,
                &seqfile_name,
                crate::subcmd::SeqOpenWording::Sequence,
            )
        });
    let mut search_options = IterativeSearchOptions::default();
    search_options.search.pipeline = pipeline_opts.clone();
    // As in the other protein tools, 0/1 streams on this thread; otherwise
    // the global pool sized above scores batches.
    search_options.search.threads = if workers <= 1 { 1 } else { 0 };
    search_options.search.batch_size = TARGET_BATCH_SIZE;
    search_options.scoring = scoring;
    search_options.weighting = rebuild_weighting;
    search_options.effective_seqs = rebuild_effn;
    search_options.prior = rebuild_prior;
    search_options.fragment_threshold = args.fragthresh;
    search_options.max_rounds = args.max_iterations;

    let mut output_file = args.output.as_ref().map(|p| {
        crate::subcmd::hmmsearch::create_output_file_or_exit(
            p,
            "Failed to open output file {path} for writing",
        )
    });
    let stdout = std::io::stdout();
    let mut stdout_lock = stdout.lock();
    let mut out: &mut dyn Write = match output_file {
        Some(ref mut file) => file,
        None => &mut stdout_lock,
    };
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
    let mut ali_file = args.ali_outfile.as_ref().map(|p| {
        crate::subcmd::hmmsearch::create_output_file_or_exit(
            p,
            "Failed to open alignment output file {path} for writing",
        )
    });

    writeln!(
        out,
        "# jackhmmer :: iteratively search a protein sequence against a protein database"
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
    write_option_header(&mut out, &args, &given)
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    let report_options = ReportOptions {
        show_accessions: args.show_acc,
        alignments: !args.noali,
        line_width: (!args.notextw).then_some(args.textw),
        ..ReportOptions::default()
    };

    // Read query sequences. C jackhmmer runs the full iterative search once
    // for each FASTA record and keeps the outer report/footer shared.
    let mut query_sq = Sequence::new();
    let mut query_number = 0;
    loop {
        query_sq.reuse();
        if !query_sqf.read(&mut query_sq).unwrap_or_else(|e| {
            // jackhmmer.c:745-748.
            out.flush()
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
            crate::subcmd::exit_seqfile_read_error(e, &seqfile_name, true)
        }) {
            break;
        }
        query_number += 1;
        let first_query = query_number == 1;
        // jackhmmer.c:582: skip zero length queries as if they aren't even
        // present.
        if query_sq.n == 0 {
            continue;
        }

        writeln!(out, "Query:       {}  [L={}]", query_sq.name, query_sq.n)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        if !query_sq.acc.is_empty() {
            writeln!(out, "Accession:   {}", query_sq.acc)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if !query_sq.desc.is_empty() {
            writeln!(out, "Description: {}", query_sq.desc)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        writeln!(out).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

        let mut search =
            IterativeSearch::with_models_cli(&query_sq, &models, search_options.clone())
                .unwrap_or_else(|e| {
                    eprintln!("Error: {}", crate::subcmd::error_detail(&e));
                    std::process::exit(1);
                });
        let mut last: Option<RoundResults> = None;
        loop {
            let mut round = match search.begin_round() {
                Ok(Some(round)) => round,
                Ok(None) => {
                    if search.state() == IterationState::NoAlignment {
                        // C frees the previous round's hits before finding
                        // there is nothing to build from.
                        last = None;
                        writeln!(out, "@@ No hits to build MSA from. Stopping.")
                            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                    }
                    break;
                }
                Err(e) => {
                    eprintln!("\nError: build failed: {}", crate::subcmd::error_detail(&e));
                    std::process::exit(1);
                }
            };
            // jackhmmer.c:595: the previous round's hits are freed here.
            drop(last.take());
            round
                .write_banner(&mut out)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
            if let Some(prefix) = &args.chkhmm {
                write_hmm_checkpoint(prefix, round.number(), round.hmm(), first_query);
            }

            let mut sqf = first_db.take().unwrap_or_else(open_db);
            let mut session = round.begin_search();
            let mut sq = Sequence::new();
            loop {
                match sqf.read(&mut sq) {
                    Ok(true) => session.add_reusing(&mut sq).unwrap_or_else(|e| {
                        eprintln!("Error: {e}");
                        std::process::exit(1);
                    }),
                    Ok(false) => break,
                    Err(e) => {
                        // jackhmmer.c:649-659.
                        out.flush()
                            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                        crate::subcmd::exit_seqfile_read_error(e, &seqdb_name, true)
                    }
                }
            }
            let results = session
                .finish()
                .and_then(|r| round.complete(r))
                .unwrap_or_else(|e| {
                    eprintln!("Error: {}", crate::subcmd::error_detail(&e));
                    std::process::exit(1);
                });
            results
                .write_report(&mut out, &report_options)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
            if let (Some(prefix), Some(msa)) = (&args.chkali, results.alignment()) {
                write_msa_checkpoint(prefix, results.number(), msa, first_query);
            }
            last = Some(results);
        }

        if let (Some(f), Some(last)) = (tblout_file.as_mut(), last.as_ref()) {
            last.results()
                .write_tblout(f, first_query)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let (Some(f), Some(last)) = (domtblout_file.as_mut(), last.as_ref()) {
            last.results()
                .write_domtblout(f, first_query)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = ali_file {
            // jackhmmer.c:723-724: the final round's alignment, Stockholm if
            // textw > 0, else Pfam.
            if let Some(msa) = last.as_ref().and_then(|l| l.alignment()) {
                last.as_ref()
                    .map_or(Ok(()), |l| l.write_alignment(f, report_options.line_width))
                    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                writeln!(
                    out,
                    "# Alignment of {} hits satisfying inclusion thresholds saved to: {}",
                    msa.nseq,
                    args.ali_outfile
                        .as_ref()
                        .map_or_else(String::new, |p| p.display().to_string())
                )
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
            }
            f.flush()
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }

        writeln!(out, "//").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    if let Some(ref mut f) = tblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "jackhmmer",
                "SEARCH",
                &args.seqfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        f.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = domtblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "jackhmmer",
                "SEARCH",
                &args.seqfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        f.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    writeln!(out, "[ok]").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    std::process::ExitCode::SUCCESS
}

/// C: output_header (jackhmmer.c), after the banner: one line per option
/// that `esl_opt_IsUsed` reports, in C's order. Flags that are on by default
/// (`--hand`, `--wpb`, `--eent`) never count as used.
fn write_option_header(out: &mut dyn Write, args: &Args, o: &GivenOptions) -> std::io::Result<()> {
    writeln!(
        out,
        "# query sequence file:             {}",
        args.seqfile.display()
    )?;
    writeln!(
        out,
        "# target sequence database:        {}",
        args.seqdb.display()
    )?;
    if o.is_used("-N", Some("5")) {
        writeln!(
            out,
            "# maximum iterations set to:       {}",
            o.integer("-N")
        )?;
    }
    if o.is_used("-o", None) {
        writeln!(out, "# output directed to file:         {}", o.string("-o"))?;
    }
    if o.is_used("-A", None) {
        writeln!(out, "# MSA of hits saved to file:       {}", o.string("-A"))?;
    }
    if o.is_used("--tblout", None) {
        writeln!(
            out,
            "# per-seq hits tabular output:     {}",
            o.string("--tblout")
        )?;
    }
    if o.is_used("--domtblout", None) {
        writeln!(
            out,
            "# per-dom hits tabular output:     {}",
            o.string("--domtblout")
        )?;
    }
    if o.is_used("--chkhmm", None) {
        writeln!(
            out,
            "# HMM checkpoint files output:     {}-<i>.hmm",
            o.string("--chkhmm")
        )?;
    }
    if o.is_used("--chkali", None) {
        writeln!(
            out,
            "# MSA checkpoint files output:     {}-<i>.sto",
            o.string("--chkali")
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
    if o.is_used("--popen", Some("0.02")) {
        writeln!(
            out,
            "# gap open probability:            {:.6}",
            o.real("--popen")
        )?;
    }
    if o.is_used("--pextend", Some("0.4")) {
        writeln!(
            out,
            "# gap extend probability:          {:.6}",
            o.real("--pextend")
        )?;
    }
    if o.is_used("--mx", Some("BLOSUM62")) {
        writeln!(
            out,
            "# subst score matrix (built-in):   {}",
            o.string("--mx")
        )?;
    }
    if o.is_used("--mxfile", None) {
        writeln!(
            out,
            "# subst score matrix (file):       {}",
            o.string("--mxfile")
        )?;
    }
    if o.is_used("-E", Some("10.0")) {
        writeln!(
            out,
            "# sequence reporting threshold:    E-value <= {}",
            fmt_g(o.real("-E"))
        )?;
    }
    // C prints "score <=" for -T and --domT here (jackhmmer.c only).
    if o.is_used("-T", None) {
        writeln!(
            out,
            "# sequence reporting threshold:    score <= {}",
            fmt_g(o.real("-T"))
        )?;
    }
    if o.is_used("--domE", Some("10.0")) {
        writeln!(
            out,
            "# domain reporting threshold:      E-value <= {}",
            fmt_g(o.real("--domE"))
        )?;
    }
    if o.is_used("--domT", None) {
        writeln!(
            out,
            "# domain reporting threshold:      score <= {}",
            fmt_g(o.real("--domT"))
        )?;
    }
    if o.is_used("--incE", Some("0.001")) {
        writeln!(
            out,
            "# sequence inclusion threshold:    E-value <= {}",
            fmt_g(o.real("--incE"))
        )?;
    }
    if o.is_used("--incT", None) {
        writeln!(
            out,
            "# sequence inclusion threshold:    score >= {}",
            fmt_g(o.real("--incT"))
        )?;
    }
    if o.is_used("--incdomE", Some("0.001")) {
        writeln!(
            out,
            "# domain inclusion threshold:      E-value <= {}",
            fmt_g(o.real("--incdomE"))
        )?;
    }
    if o.is_used("--incdomT", None) {
        writeln!(
            out,
            "# domain inclusion threshold:      score >= {}",
            fmt_g(o.real("--incdomT"))
        )?;
    }
    // C has the --cut_ga/--cut_nc/--cut_tc lines commented out.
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
    if o.is_used("--F2", Some("1e-3")) {
        writeln!(
            out,
            "# Vit filter P threshold:       <= {}",
            fmt_g(o.real("--F2"))
        )?;
    }
    if o.is_used("--F3", Some("1e-5")) {
        writeln!(
            out,
            "# Fwd filter P threshold:       <= {}",
            fmt_g(o.real("--F3"))
        )?;
    }
    if o.is_used("--nobias", None) {
        writeln!(out, "# biased composition HMM filter:   off")?;
    }
    if o.is_used("--fast", None) {
        writeln!(out, "# model architecture construction: fast/heuristic")?;
    }
    if o.is_used("--hand", Some("default")) {
        writeln!(
            out,
            "# model architecture construction: hand-specified by RF annotation"
        )?;
    }
    if o.is_used("--symfrac", Some("0.5")) {
        writeln!(
            out,
            "# sym frac for model structure:    {:.3}",
            o.real("--symfrac")
        )?;
    }
    if o.is_used("--fragthresh", Some("0.5")) {
        writeln!(
            out,
            "# define fragments if <= x*alen:   {:.3}",
            o.real("--fragthresh")
        )?;
    }
    if o.is_used("--wpb", Some("default")) {
        writeln!(out, "# relative weighting scheme:       Henikoff PB")?;
    }
    if o.is_used("--wgsc", None) {
        writeln!(out, "# relative weighting scheme:       G/S/C")?;
    }
    if o.is_used("--wblosum", None) {
        writeln!(out, "# relative weighting scheme:       BLOSUM filter")?;
    }
    if o.is_used("--wnone", None) {
        writeln!(out, "# relative weighting scheme:       none")?;
    }
    if o.is_used("--wid", Some("0.62")) {
        writeln!(
            out,
            "# frac id cutoff for BLOSUM wgts:  {:.6}",
            o.real("--wid")
        )?;
    }
    if o.is_used("--eent", Some("default")) {
        writeln!(out, "# effective seq number scheme:     entropy weighting")?;
    }
    if o.is_used("--eclust", None) {
        writeln!(
            out,
            "# effective seq number scheme:     single linkage clusters"
        )?;
    }
    if o.is_used("--enone", None) {
        writeln!(out, "# effective seq number scheme:     none")?;
    }
    if o.is_used("--eset", None) {
        writeln!(
            out,
            "# effective seq number:            set to {:.6}",
            o.real("--eset")
        )?;
    }
    if o.is_used("--ere", None) {
        writeln!(
            out,
            "# minimum rel entropy target:      {:.6} bits",
            o.real("--ere")
        )?;
    }
    if o.is_used("--esigma", Some("45.0")) {
        writeln!(
            out,
            "# entropy target sigma parameter:  {:.6} bits",
            o.real("--esigma")
        )?;
    }
    if o.is_used("--eid", Some("0.62")) {
        writeln!(
            out,
            "# frac id cutoff for --eclust:     {:.6}",
            o.real("--eid")
        )?;
    }
    if o.is_used("--pnone", None) {
        writeln!(out, "# prior scheme:                    none")?;
    }
    if o.is_used("--plaplace", None) {
        writeln!(out, "# prior scheme:                    Laplace +1")?;
    }
    if o.is_used("--EmL", Some("200")) {
        writeln!(
            out,
            "# seq length, MSV Gumbel mu fit:   {}",
            o.integer("--EmL")
        )?;
    }
    if o.is_used("--EmN", Some("200")) {
        writeln!(
            out,
            "# seq number, MSV Gumbel mu fit:   {}",
            o.integer("--EmN")
        )?;
    }
    if o.is_used("--EvL", Some("200")) {
        writeln!(
            out,
            "# seq length, Vit Gumbel mu fit:   {}",
            o.integer("--EvL")
        )?;
    }
    if o.is_used("--EvN", Some("200")) {
        writeln!(
            out,
            "# seq number, Vit Gumbel mu fit:   {}",
            o.integer("--EvN")
        )?;
    }
    if o.is_used("--EfL", Some("100")) {
        writeln!(
            out,
            "# seq length, Fwd exp tau fit:     {}",
            o.integer("--EfL")
        )?;
    }
    if o.is_used("--EfN", Some("200")) {
        writeln!(
            out,
            "# seq number, Fwd exp tau fit:     {}",
            o.integer("--EfN")
        )?;
    }
    if o.is_used("--Eft", Some("0.04")) {
        writeln!(
            out,
            "# tail mass for Fwd exp tau fit:   {:.6}",
            o.real("--Eft")
        )?;
    }
    if o.is_used("--nonull2", None) {
        writeln!(out, "# null2 bias corrections:          off")?;
    }
    if o.is_used("-Z", None) {
        writeln!(
            out,
            "# sequence search space set to:    {}",
            fmt_fixed0(o.real("-Z"))
        )?;
    }
    if o.is_used("--domZ", None) {
        writeln!(
            out,
            "# domain search space set to:      {}",
            fmt_fixed0(o.real("--domZ"))
        )?;
    }
    o.write_seed_lines(out)?;
    if o.is_used("--qformat", None) {
        writeln!(
            out,
            "# query <seqfile> format asserted: {}",
            o.string("--qformat")
        )?;
    }
    if o.is_used("--tformat", None) {
        writeln!(
            out,
            "# target <seqdb> format asserted:  {}",
            o.string("--tformat")
        )?;
    }
    if o.is_used("--cpu", Some("2")) {
        writeln!(
            out,
            "# number of worker threads:        {}",
            o.integer("--cpu")
        )?;
    }
    writeln!(out, "{HEADER_RULE}")?;
    writeln!(out)
}

/// C: the --qformat/--tformat decoding of jackhmmer.c
/// (esl_sqio_EncodeFormat): an unknown name fails with "%s is not a
/// recognized <what> format".
fn decode_format(format: Option<&str>, what: &str) -> Option<SequenceFormat> {
    format.map(|f| {
        SequenceFormat::from_name(f).unwrap_or_else(|| {
            crate::subcmd::p7_fail(format!("{f} is not a recognized {what} format\n"))
        })
    })
}

/// Write the HMM produced at `iteration` to `<prefix>-<iteration>.hmm`.
fn write_hmm_checkpoint(
    prefix: &Path,
    iteration: usize,
    hmm: &hmmer_pure_rs::hmm::Hmm,
    first_query: bool,
) {
    let path = checkpoint_path(prefix, iteration, "hmm");
    let mut file = open_checkpoint(&path, "HMM", first_query);
    let checkpoint_hmm;
    let hmm = if iteration == 1 {
        // C's round-1 single-sequence checkpoint omits EFFN; round 2+ builder
        // checkpoints keep it.
        checkpoint_hmm = {
            let mut h = hmm.clone();
            h.eff_nseq = -1.0;
            h
        };
        &checkpoint_hmm
    } else {
        hmm
    };
    hmmer_pure_rs::hmmfile::write_hmm(&mut file, hmm).unwrap_or_else(|e| {
        eprintln!("Error writing HMM checkpoint {}: {}", path.display(), e);
        std::process::exit(1);
    });
}

/// Write the included-hit alignment for `iteration` to `<prefix>-<iteration>.sto`.
fn write_msa_checkpoint(prefix: &Path, iteration: usize, msa: &Msa, first_query: bool) {
    let path = checkpoint_path(prefix, iteration, "sto");
    let mut file = open_checkpoint(&path, "MSA", first_query);
    write_stockholm_msa(&mut file, msa).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
}

/// C's first query starts each checkpoint; subsequent queries append.
fn open_checkpoint(path: &Path, kind: &str, first_query: bool) -> std::fs::File {
    std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(first_query)
        .append(!first_query)
        .open(path)
        .unwrap_or_else(|_| {
            let mode = if first_query { "writing" } else { "append" };
            crate::subcmd::p7_fail(format!(
                "Failed to open {kind} checkpoint file {} for {mode}\n",
                path.display(),
            ));
        })
}

/// Compose a checkpoint filename of the form `<prefix>-<iteration>.<ext>`.
fn checkpoint_path(prefix: &Path, iteration: usize, ext: &str) -> PathBuf {
    let mut os = prefix.as_os_str().to_os_string();
    os.push(format!("-{}.{}", iteration, ext));
    PathBuf::from(os)
}

/// Pipeline options from the jackhmmer command line (C: the `go` options read
/// by `p7_pipeline_Create`). jackhmmer has no model-cutoff options.
fn pipeline_options(args: &Args) -> PipelineOptions {
    let threshold = |bits: Option<f64>, evalue: f64| match bits {
        Some(t) => Threshold::Bits(t),
        None => Threshold::Evalue(evalue),
    };
    let mut opts = PipelineOptions::jackhmmer();
    opts.report = threshold(args.score_threshold, args.e_value);
    opts.domain_report = threshold(args.dom_t, args.dom_e);
    opts.include = threshold(args.inc_t, args.inc_e);
    opts.domain_include = threshold(args.incdom_t, args.incdom_e);
    opts.database_size = args.z_value;
    opts.domain_database_size = args.domz_value;
    opts.f1 = args.f1;
    opts.f2 = args.f2;
    opts.f3 = args.f3;
    opts.max_sensitivity = args.max;
    opts.bias_filter = !args.nobias;
    opts.null2 = !args.nonull2;
    opts.seed = args.seed;
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no options given, the command's pipeline options must equal the
    /// library defaults for this command (REFACTOR_PLAN.md principle 9).
    #[test]
    fn jackhmmer_default_pipeline_options_match_library_defaults() {
        let args = Args::try_parse_from(["jackhmmer", "q.fa", "t.fa"]).unwrap();
        assert_eq!(pipeline_options(&args), PipelineOptions::jackhmmer());
    }

    #[test]
    fn jackhmmer_parses_c_output_file_option() {
        let args =
            Args::try_parse_from(["jackhmmer", "-o", "out.txt", "query.fa", "targets.fa"]).unwrap();
        assert_eq!(args.output, Some(PathBuf::from("out.txt")));
        assert_eq!(args.seqfile, PathBuf::from("query.fa"));
        assert_eq!(args.seqdb, PathBuf::from("targets.fa"));
    }

    #[test]
    fn jackhmmer_parses_c_alignment_output_option() {
        let args = Args::try_parse_from(["jackhmmer", "-A", "hits.sto", "query.fa", "targets.fa"])
            .unwrap();
        assert_eq!(args.ali_outfile, Some(PathBuf::from("hits.sto")));
        assert_eq!(args.seqfile, PathBuf::from("query.fa"));
        assert_eq!(args.seqdb, PathBuf::from("targets.fa"));
    }

    #[test]
    fn jackhmmer_parses_c_threshold_and_acceleration_options() {
        let args = Args::try_parse_from([
            "jackhmmer",
            "-T",
            "25",
            "--domT",
            "3",
            "--incT",
            "20",
            "--incdomT",
            "4",
            "-Z",
            "99",
            "--domZ",
            "7",
            "--seed",
            "5",
            "query.fa",
            "targets.fa",
        ])
        .unwrap();
        assert_eq!(args.score_threshold, Some(25.0));
        assert_eq!(args.dom_t, Some(3.0));
        assert_eq!(args.inc_t, Some(20.0));
        assert_eq!(args.incdom_t, Some(4.0));
        assert_eq!(args.z_value, Some(99.0));
        assert_eq!(args.domz_value, Some(7.0));
        assert_eq!(args.seed, 5);
        assert_eq!(args.em_l, 200);

        let args = Args::try_parse_from([
            "jackhmmer",
            "--F1",
            "0.1",
            "--F2",
            "0.2",
            "--F3",
            "0.3",
            "query.fa",
            "targets.fa",
        ])
        .unwrap();
        assert_eq!(args.f1, 0.1);
        assert_eq!(args.f2, 0.2);
        assert_eq!(args.f3, 0.3);
    }

    #[test]
    fn jackhmmer_accepts_negative_space_separated_f_values() {
        // C --F1/--F2/--F3 have no range; the space-separated negative form is
        // accepted. allow_hyphen_values matches that instead of rejecting
        // "-0.5" as an unknown flag.
        let args = Args::try_parse_from([
            "jackhmmer",
            "--F1",
            "-0.5",
            "--F2",
            "-1e-3",
            "--F3",
            "-2",
            "query.fa",
            "targets.fa",
        ])
        .unwrap();
        assert_eq!(args.f1, -0.5);
        assert_eq!(args.f2, -1e-3);
        assert_eq!(args.f3, -2.0);
    }

    #[test]
    fn jackhmmer_parses_single_sequence_calibration_options() {
        let args = Args::try_parse_from([
            "jackhmmer",
            "--seed",
            "7",
            "--EmL",
            "101",
            "--EmN",
            "20",
            "--EvL",
            "102",
            "--EvN",
            "21",
            "--EfL",
            "103",
            "--EfN",
            "22",
            "--Eft",
            "0.03",
            "query.fa",
            "targets.fa",
        ])
        .unwrap();

        assert_eq!(args.seed, 7);
        assert_eq!(args.em_l, 101);
        assert_eq!(args.em_n, 20);
        assert_eq!(args.ev_l, 102);
        assert_eq!(args.ev_n, 21);
        assert_eq!(args.ef_l, 103);
        assert_eq!(args.ef_n, 22);
        assert_eq!(args.eft, 0.03);
    }
}
