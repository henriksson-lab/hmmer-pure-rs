//! nhmmer — search DNA/RNA HMMs, alignments, or sequences against nucleotide
//! sequence databases.
//!
//! Uses the SSV long-target filter for genome-scale FASTA targets, matching C
//! HMMER's nhmmer. HMM query files, Stockholm/Pfam/AFA/A2M/PSIBLAST/CLUSTAL nucleotide MSAs, and
//! FASTA/UniProt/GenBank single-sequence queries are supported; current
//! makehmmerdb FM-index containers are loaded by reconstructing targets for the
//! long-target path, with container FM records used to seed candidate windows
//! when exact consensus seeds can be mapped back to sequence coordinates.
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, unused_variables)
)]

use std::io::{BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::fm_search::NhmmerFmSeedConfig;
use clap::Parser;

use hmmer_pure_rs::alphabet::{Alphabet, AlphabetType};
use hmmer_pure_rs::bg::Bg;
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::hmm::Hmm;
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::msa;
use hmmer_pure_rs::output::fmt_g;
use hmmer_pure_rs::pipeline::{ModelCutoff, PipelineOptions, Threshold};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::{self, Sequence, SequenceFormat};
use hmmer_pure_rs::{
    BuildOptions, FmDatabase, ModelBuilder, NucleotideSearchOptions, NucleotideSearcher,
    ScoreMatrixSource, SequenceModelBuilder, SequenceScoring, Strands, WindowLayout,
};

use crate::subcmd::{GivenOptions, HEADER_RULE};

/// C's option table order (nhmmer.c `options[]`), for the spoofed command
/// line of the tabular output's "# Option settings:" line.
const C_OPTION_ORDER: &[&str] = &[
    "-h",
    "-o",
    "-A",
    "--tblout",
    "--dfamtblout",
    "--aliscoresout",
    "--hmmout",
    "--acc",
    "--noali",
    "--notextw",
    "--textw",
    "--singlemx",
    "--popen",
    "--pextend",
    "--mx",
    "--mxfile",
    "-E",
    "-T",
    "--incE",
    "--incT",
    "--cut_ga",
    "--cut_nc",
    "--cut_tc",
    "--max",
    "--F1",
    "--F2",
    "--F3",
    "--nobias",
    "--dna",
    "--rna",
    "--seed_max_depth",
    "--seed_sc_thresh",
    "--seed_sc_density",
    "--seed_drop_max_len",
    "--seed_drop_lim",
    "--seed_req_pos",
    "--seed_consens_match",
    "--seed_ssv_length",
    "--qformat",
    "--qsingle_seqs",
    "--tformat",
    "--nonull2",
    "-Z",
    "--seed",
    "--w_beta",
    "--w_length",
    "--block_length",
    "--watson",
    "--crick",
    "--restrictdb_stkey",
    "--restrictdb_n",
    "--ssifile",
    "--B1",
    "--B2",
    "--B3",
    "--bgfile",
    "--domZ",
    "--domE",
    "--domT",
    "--incdomE",
    "--incdomT",
    "--cpu",
];

#[derive(Parser)]
#[command(
    name = "nhmmer",
    about = "Search DNA/RNA HMM(s) against a nucleotide sequence database"
)]
struct Args {
    /// HMM file, alignment file, or query sequence
    hmmfile: PathBuf,
    /// Target sequence database (FASTA or makehmmerdb FM-index)
    seqdb: PathBuf,

    // --- Output options ---
    /// Direct output to file, not stdout
    #[arg(short = 'o')]
    outfile: Option<PathBuf>,

    /// Save multiple alignment of all hits to file
    #[arg(short = 'A')]
    ali_outfile: Option<PathBuf>,

    /// Save per-sequence hits to tabular file
    #[arg(long = "tblout")]
    tblout: Option<PathBuf>,

    /// Save hits to Dfam-style tabular file
    #[arg(long = "dfamtblout")]
    dfamtblout: Option<PathBuf>,

    /// Save scores for each position in each alignment to file
    #[arg(long = "aliscoresout")]
    aliscoresout: Option<PathBuf>,

    /// Write models built from query sequences or alignments
    #[arg(long = "hmmout")]
    hmmout: Option<PathBuf>,

    /// Don't output alignments
    #[arg(long = "noali")]
    noali: bool,

    /// Prefer accessions over names in output
    #[arg(long = "acc")]
    show_acc: bool,

    /// Unlimit ASCII text output line width
    #[arg(long = "notextw", conflicts_with = "textw")]
    notextw: bool,

    /// Set max width of ASCII text output lines
    #[arg(long = "textw", default_value = "120", value_parser = parse_textw)]
    textw: usize,

    // --- Reporting thresholds ---
    /// Report sequences <= this E-value threshold
    #[arg(
        short = 'E',
        default_value = "10.0",
        value_parser = parse_positive_f64,
        conflicts_with = "score_threshold"
    )]
    e_value: f64,

    /// Report sequences >= this score threshold
    // `allow_hyphen_values` so negative bit-score thresholds parse in the
    // space-separated form C/Easel uses (e.g. `-T -20`); clap otherwise treats
    // `-20` as flags. The `-T=-20` form also still works.
    #[arg(short = 'T', conflicts_with = "e_value", allow_hyphen_values = true)]
    score_threshold: Option<f64>,

    /// Include sequences <= this E-value threshold
    #[arg(
        long = "incE",
        default_value = "0.01",
        value_parser = parse_positive_f64,
        conflicts_with = "inc_t"
    )]
    inc_e: f64,

    /// Include sequences >= this score threshold
    #[arg(long = "incT", conflicts_with = "inc_e", allow_hyphen_values = true)]
    inc_t: Option<f64>,

    // --- Model-specific cutoffs ---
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

    // --- Acceleration heuristics ---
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

    /// Gap open probability for single-sequence query models
    #[arg(long = "popen", default_value = "0.03125", value_parser = parse_gap_open)]
    popen: f64,

    /// Gap extend probability for single-sequence query models
    #[arg(long = "pextend", default_value = "0.75", value_parser = parse_gap_extend)]
    pextend: f64,

    /// Use substitution score matrix for single-sequence MSA-format inputs
    #[arg(long = "singlemx")]
    singlemx: bool,

    /// Substitution score matrix choice for --singlemx-compatible inputs
    #[arg(
        long = "mx",
        default_value = "DNA1",
        conflicts_with = "mxfile",
        hide = true
    )]
    matrix: String,

    /// Read substitution score matrix from file
    #[arg(long = "mxfile", conflicts_with = "matrix")]
    mxfile: Option<PathBuf>,

    // --- Alphabet selection ---
    /// Use DNA alphabet
    #[arg(long)]
    dna: bool,

    /// Use RNA alphabet
    #[arg(long)]
    rna: bool,

    // --- Expert options ---
    /// Turn off biased composition score corrections
    #[arg(long = "nonull2")]
    nonull2: bool,

    /// Set database size (Megabases) for E-value calculation
    #[arg(short = 'Z', value_parser = parse_positive_f64)]
    z_value: Option<f64>,

    #[command(flatten)]
    _domain_options: IgnoredDomainOptions,

    /// Set RNG seed (0: one-time arbitrary seed)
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

    /// Length of blocks read from target database in threaded C nhmmer
    #[arg(long = "block_length", value_parser = parse_block_length)]
    block_length: Option<usize>,

    /// Tail mass for deriving window length
    #[arg(long = "w_beta", value_parser = parse_window_beta)]
    w_beta: Option<f64>,

    /// Assert target sequence file format (FASTA or FM-index)
    #[arg(long = "tformat")]
    tformat: Option<String>,

    /// Assert query file format (HMM auto-detected; Stockholm/AFA MSA supported)
    #[arg(long = "qformat")]
    qformat: Option<String>,

    /// Force query to be read as individual sequences, even if MSA-looking
    #[arg(long = "qsingle_seqs")]
    qsingle_seqs: bool,

    /// Window length for biased-composition modifier at SSV stage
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

    /// FM seed length at which bit threshold must be met
    #[arg(long = "seed_max_depth", default_value = "15")]
    seed_max_depth: usize,

    /// Required FM seed score in bits
    #[arg(
        long = "seed_sc_thresh",
        default_value = "14",
        allow_hyphen_values = true
    )]
    seed_sc_thresh: f64,

    /// Required FM seed score density in bits per position
    #[arg(
        long = "seed_sc_density",
        default_value = "0.75",
        allow_hyphen_values = true
    )]
    seed_sc_density: f64,

    /// Maximum run length with score under max minus drop limit
    #[arg(
        long = "seed_drop_max_len",
        default_value = "4",
        allow_negative_numbers = true
    )]
    seed_drop_max_len: i32,

    /// Maximum drop in a low-growth FM seed run
    #[arg(
        long = "seed_drop_lim",
        default_value = "0.3",
        allow_hyphen_values = true
    )]
    seed_drop_lim: f64,

    /// Minimum consecutive positive scores in FM seed
    #[arg(
        long = "seed_req_pos",
        default_value = "5",
        allow_negative_numbers = true
    )]
    seed_req_pos: i32,

    /// Consecutive consensus matches that override FM score threshold
    #[arg(
        long = "seed_consens_match",
        default_value = "11",
        allow_negative_numbers = true
    )]
    seed_consens_match: i32,

    /// Window length around FM seed for full SSV diagonal
    #[arg(
        long = "seed_ssv_length",
        default_value = "100",
        allow_negative_numbers = true
    )]
    seed_ssv_length: i32,

    /// Number of CPU threads
    #[arg(long = "cpu", value_parser = crate::subcmd::parse_cpu, allow_negative_numbers = true, default_value = "2")]
    cpu: usize,

    /// Start restricted target search at this sequence key
    #[arg(long = "restrictdb_stkey", hide = true)]
    restrictdb_stkey: Option<String>,

    /// Search only this many target sequences from the restricted start
    #[arg(long = "restrictdb_n", value_parser = crate::subcmd::hmmsearch::parse_restricted_count, allow_negative_numbers = true, hide = true)]
    restrictdb_n: Option<i32>,

    /// SSI index file for C-compatible restricted database options
    #[arg(long = "ssifile", hide = true)]
    ssifile: Option<PathBuf>,
}

/// Easel accepts these protein-pipeline controls on both nucleotide CLIs
/// for compatibility. Their thresholds are independent of nucleotide output.
#[derive(clap::Args)]
pub(crate) struct IgnoredDomainOptions {
    #[arg(long = "domZ", value_parser = parse_positive_f64, hide = true)]
    domz_value: Option<f64>,

    #[arg(long = "domE", default_value = "10.0", value_parser = parse_positive_f64, conflicts_with_all = ["dom_t", "cut_ga", "cut_nc", "cut_tc"], hide = true)]
    dom_e: f64,

    #[arg(
        long = "domT",
        conflicts_with_all = ["dom_e", "cut_ga", "cut_nc", "cut_tc"],
        hide = true,
        allow_hyphen_values = true
    )]
    dom_t: Option<f64>,

    #[arg(long = "incdomE", default_value = "0.01", value_parser = parse_positive_f64, conflicts_with_all = ["inc_dom_t", "cut_ga", "cut_nc", "cut_tc"], hide = true)]
    inc_dome: f64,

    #[arg(
        long = "incdomT",
        conflicts_with_all = ["inc_dome", "cut_ga", "cut_nc", "cut_tc"],
        hide = true,
        allow_hyphen_values = true
    )]
    inc_dom_t: Option<f64>,
}

fn fm_seed_config(args: &Args) -> NhmmerFmSeedConfig {
    NhmmerFmSeedConfig {
        max_depth: args.seed_max_depth,
        score_threshold_bits: args.seed_sc_thresh,
        score_density_bits: args.seed_sc_density,
        // A nonpositive run limit disables the corresponding C check.
        drop_max_len: args.seed_drop_max_len.max(0) as usize,
        drop_lim_bits: args.seed_drop_lim,
        consec_pos_req: args.seed_req_pos.max(0) as usize,
        consensus_match_req: args.seed_consens_match.max(0) as usize,
        ssv_length: args.seed_ssv_length,
    }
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

fn parse_block_length(s: &str) -> Result<usize, String> {
    let value = s
        .parse::<usize>()
        .map_err(|e| format!("invalid block length: {e}"))?;
    if value >= 50_000 {
        Ok(value)
    } else {
        Err("value must be >= 50000".to_string())
    }
}

fn parse_gap_open(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid gap open probability: {e}"))?;
    if (0.0..0.5).contains(&value) {
        Ok(value)
    } else {
        Err("--popen must be >= 0 and < 0.5".to_string())
    }
}

fn parse_gap_extend(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid gap extend probability: {e}"))?;
    if (0.0..1.0).contains(&value) {
        Ok(value)
    } else {
        Err("--pextend must be >= 0 and < 1".to_string())
    }
}

/// Entry point for `nhmmer`: search nucleotide HMM(s) against a DNA/RNA
/// sequence database using the long-target SSV pipeline.
///
/// Equivalent to the C `main` + `serial_master` + `output_header` in
/// `hmmer/src/nhmmer.c`. Parses CLI args, reads HMM(s), configures the
/// pipeline (filter thresholds, reporting/inclusion thresholds, model-specific
/// cutoffs, Z override in Megabases), then for each HMM scans every target
/// sequence (rayon-parallel) on watson and/or crick strands via
/// `search_sequence`. Adjusts hit lnP for nhmmer's residue-based E-value
/// space (lnP += ln(N/W)), deduplicates, thresholds, and emits the
/// long_target text report plus optional `--tblout`.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let raw_args =
        crate::subcmd::prepare_cpu_args(&<Args as clap::CommandFactory>::command(), args);
    let args = crate::subcmd::parse_cli::<Args, _, _>(&raw_args);
    let given = GivenOptions::new(&<Args as clap::CommandFactory>::command(), &raw_args);
    let table_cmdline = given.spoof_cmdline("nhmmer", C_OPTION_ORDER);
    let workers = crate::subcmd::cap_worker_threads(args.cpu);

    // Both restriction switches default to an active sentinel in Easel, so
    // either may be specified on its own with an explicit SSI file.
    if args.ssifile.is_none() {
        if args.restrictdb_stkey.is_some() {
            crate::subcmd::p7_fail("--restrictdb_stkey requires --ssifile");
        }
        if args.restrictdb_n.is_some() {
            crate::subcmd::p7_fail("--restrictdb_n requires --ssifile");
        }
    }

    // nhmmer.c:408-418: decode --qformat; target-only formats are refused.
    let qformat = args.qformat.as_deref().map(|f| {
        let fmt = SequenceFormat::from_name(f).unwrap_or_else(|| {
            crate::subcmd::p7_fail(format!("{f} is not a recognized input file format\n"))
        });
        if matches!(
            fmt,
            SequenceFormat::Ncbi
                | SequenceFormat::Daemon
                | SequenceFormat::Hmmpgmd
                | SequenceFormat::FmIndex
        ) {
            crate::subcmd::p7_fail(format!("{f} is not a valid query format\n"));
        }
        fmt
    });
    if args.dna && args.rna {
        eprintln!("Error: options --dna and --rna are mutually exclusive");
        std::process::exit(1);
    }
    if matches!(args.w_length, Some(0..=3)) {
        eprintln!("Invalid window length value");
        std::process::exit(1);
    }

    logsum::p7_flogsuminit();

    if args.hmmfile.as_path() == Path::new("-") && args.seqdb.as_path() == Path::new("-") {
        eprintln!("Error: Either <query file> or <seqdb> may be '-' but not both");
        std::process::exit(1);
    }

    // nhmmer.c:576-655: the query is an HMM file, an alignment file or a
    // sequence file, as --qformat says or as detected.
    let (mut queries, abc) = open_query(&args, qformat);
    // nhmmer.c:657-658.
    if !matches!(abc.abc_type, AlphabetType::Dna | AlphabetType::Rna) {
        crate::subcmd::p7_fail("Invalid alphabet type in query for nhmmer. Expect DNA or RNA.\n");
    }
    // nhmmer.c:665-780: the target database.
    let seqdb_name = args.seqdb.display().to_string();
    let mut target_db = open_target(&args, &abc);

    // Output destination
    let outfile_handle;
    let stdout;
    let mut out: Box<dyn std::io::Write> = if let Some(ref path) = args.outfile {
        outfile_handle = std::fs::File::create(path).unwrap_or_else(|e| {
            eprintln!("Error creating output file: {}", e);
            std::process::exit(1);
        });
        Box::new(std::io::BufWriter::new(outfile_handle))
    } else {
        stdout = std::io::stdout();
        Box::new(stdout.lock())
    };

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
    let mut ali_file = args.ali_outfile.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating alignment output file: {}", e);
            std::process::exit(1);
        })
    });
    let mut aliscores_file = args.aliscoresout.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating alignment scores output file: {}", e);
            std::process::exit(1);
        })
    });
    let mut hmmout_file = args
        .hmmout
        .as_ref()
        .filter(|_| !matches!(queries.input, QueryInput::Hmms(_)))
        .map(|p| {
            std::fs::File::create(p).unwrap_or_else(|e| {
                eprintln!("Error creating hmm output file: {}", e);
                std::process::exit(1);
            })
        });

    let background = args.bgfile.as_ref().map(|path| {
        let mut bg = Bg::new(&abc);
        if let Err(e) = bg.read_file(&abc, path) {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
        bg
    });

    writeln!(
        out,
        "# nhmmer :: search a DNA model, alignment, or sequence against a DNA database"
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
    write_option_header(&mut out, &args, &given, workers)
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

    // Alignment display line width. Mirrors C nhmmer.c:571-572:
    // `textw=0` means unlimited (single-block display), otherwise --textw.
    let report_options = ReportOptions {
        show_accessions: args.show_acc,
        alignments: !args.noali,
        line_width: (!args.notextw).then_some(args.textw),
        ..ReportOptions::default()
    };
    let linewidth = report_options.textw();

    // nhmmer.c:874-895: the builders for alignment and sequence queries.
    let builders = queries.builders(&args, &abc, &mut out);

    // Keep the worker pool local to this invocation and reuse it across
    // models. A zero worker count keeps both FM preparation and scoring serial.
    let pool = (workers > 0).then(|| {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .start_handler(|_| hmmer_pure_rs::util::simd_env::init())
                .build()
                .unwrap_or_else(|error| {
                    crate::subcmd::exit_on_error(HmmerError::Internal(format!(
                        "thread pool: {error}"
                    )))
                }),
        )
    });
    let mut query_idx = 0usize;
    let mut item = queries.first.take();
    while let Some(query) = item {
        let hmm = queries
            .build(query, &builders, &args, &abc)
            .unwrap_or_else(|e| {
                out.flush()
                    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                crate::subcmd::p7_fail(e)
            });
        let searcher = NucleotideSearcher::with_cli_options(
            &hmm,
            search_options(&args, given.is_used("--F1", None), background.clone()),
            pool.clone(),
        )
        .unwrap_or_else(|e| {
            let cutoff = crate::subcmd::cutoff_name(args.cut_ga, args.cut_tc, args.cut_nc);
            if let (HmmerError::MissingCutoff(_), Some(cutoff)) = (&e, cutoff) {
                // nhmmer.c:1018-1034: the query block is out before the
                // thresholds are set.
                crate::report::write_model_query_header(
                    &mut out,
                    &hmm.name,
                    hmm.m,
                    hmm.acc.as_deref(),
                    hmm.desc.as_deref(),
                )
                .and_then(|()| out.flush())
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                crate::subcmd::fail_missing_cutoff(cutoff, &hmm.name);
            }
            eprintln!("Error: {}", crate::subcmd::error_detail(&e));
            std::process::exit(1);
        });
        // nhmmer.c:945-947: --hmmout, as soon as the model is built.
        if let Some(f) = hmmout_file.as_mut() {
            hmmer_pure_rs::hmmfile::write_hmm(f, searcher.hmm()).unwrap_or_else(|e| {
                eprintln!("Error writing hmm output: {}", e);
                std::process::exit(1);
            });
        }
        // nhmmer.c:953-967: rewind the target for each query after the first.
        if query_idx > 0 {
            if let TargetDatabase::Sequences {
                rewindable: false, ..
            } = target_db
            {
                out.flush()
                    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                crate::subcmd::esl_fatal(format!(
                    "Target sequence file {seqdb_name} isn't rewindable; can't search it with multiple queries"
                ));
            }
        }

        crate::report::write_model_query_header(
            &mut out,
            &hmm.name,
            hmm.m,
            hmm.acc.as_deref(),
            hmm.desc.as_deref(),
        )
        .and_then(|()| out.flush())
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

        let results = match &mut target_db {
            TargetDatabase::Fm(db) => {
                if db.sequence_count() == 0 {
                    eprintln!("Error: no sequences found in {}", args.seqdb.display());
                    std::process::exit(1);
                }
                searcher.search_fm_with_seeds(db, fm_seed_config(&args))
            }
            TargetDatabase::Sequences { first, limit, .. } => {
                let mut file = match first.take() {
                    Some(f) => f,
                    None => reopen_target(&args, &abc),
                };
                if file.format().is_some_and(|format| !format.is_alignment()) {
                    match searcher.search_sequence_file(&mut file, *limit) {
                        Err(e @ HmmerError::SeqFile(_)) => {
                            out.flush()
                                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                            crate::subcmd::exit_seqfile_read_error(e, &seqdb_name, false)
                        }
                        result => result,
                    }
                } else {
                    let mut session = searcher.begin_search();
                    let mut sq = Sequence::new();
                    let mut read = 0usize;
                    let mut status = Ok(());
                    loop {
                        if limit.is_some_and(|n| read >= n) {
                            break;
                        }
                        match file.read(&mut sq) {
                            Ok(true) => {}
                            Ok(false) => break,
                            Err(e) => {
                                // nhmmer.c:1085-1095: esl_fatal("Parse failed ...").
                                out.flush()
                                    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                                crate::subcmd::exit_seqfile_read_error(e, &seqdb_name, false)
                            }
                        }
                        if let Err(e) = session.add(&sq) {
                            status = Err(e);
                            break;
                        }
                        read += 1;
                    }
                    status.and_then(|()| session.finish())
                }
            }
        }
        .unwrap_or_else(|e| {
            eprintln!("Error: {}", crate::subcmd::error_detail(&e));
            std::process::exit(1);
        });

        results
            .write_report_body(&mut out, &report_options)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        // Run-time footer (`# CPU time:` / `# Mc/sec:`) is intentionally
        // suppressed for determinism, as in the other Rust programs.

        if let Some(ref mut f) = tblout_file {
            results
                .write_tblout(f, query_idx == 0)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = dfamtblout_file {
            results
                .write_dfamtblout(f)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = aliscores_file {
            results
                .write_aliscoresout(f)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        writeln!(out, "//").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        if let (Some(f), Some(path)) = (ali_file.as_mut(), args.ali_outfile.as_ref()) {
            // nhmmer.c:1181-1182: Stockholm (200-column blocks) when textw > 0,
            // Pfam (one unwrapped block) under --notextw.
            let line = match results
                .included_alignment()
                .unwrap_or_else(|e| crate::subcmd::exit_on_error(e))
            {
                Some(msa) => {
                    crate::report::write_tophits_alignment_msa_stockholm(f, &msa, linewidth)
                        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                    format!(
                        "# Alignment of {} hits satisfying inclusion thresholds saved to: {}",
                        msa.nseq,
                        path.display()
                    )
                }
                None => "# No hits satisfy inclusion thresholds; no alignment saved".to_string(),
            };
            writeln!(out, "{line}").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        query_idx += 1;

        // nhmmer.c:1205-1214: read the next query.
        item = queries.read_next().unwrap_or_else(|status| {
            out.flush()
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
            crate::subcmd::p7_fail(format!(
                "reading from query file {} ({status})\n",
                args.hmmfile.display()
            ))
        });
    }

    if let Some(ref mut f) = tblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "nhmmer",
                "SEARCH",
                &args.hmmfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    writeln!(out, "[ok]").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    std::process::ExitCode::SUCCESS
}

/// C: output_header (nhmmer.c), after the banner: one line per option that
/// `esl_opt_IsUsed` reports, in C's order.
fn write_option_header(
    out: &mut dyn Write,
    args: &Args,
    o: &GivenOptions,
    ncpus: usize,
) -> std::io::Result<()> {
    writeln!(
        out,
        "# query file:                      {}",
        args.hmmfile.display()
    )?;
    writeln!(
        out,
        "# target sequence database:        {}",
        args.seqdb.display()
    )?;
    if o.is_used("-o", None) {
        writeln!(out, "# output directed to file:         {}", o.string("-o"))?;
    }
    if o.is_used("-A", None) {
        writeln!(out, "# MSA of all hits saved to file:   {}", o.string("-A"))?;
    }
    if o.is_used("--tblout", None) {
        writeln!(
            out,
            "# hits tabular output:             {}",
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
    if o.is_used("--aliscoresout", None) {
        writeln!(
            out,
            "# alignment scores output:         {}",
            o.string("--aliscoresout")
        )?;
    }
    if o.is_used("--hmmout", None) {
        writeln!(
            out,
            "# hmm output:                      {}",
            o.string("--hmmout")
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
    if o.is_used("--singlemx", None) {
        writeln!(out, "# Use score matrix for 1-seq MSAs:  on")?;
    }
    if o.is_used("--popen", Some("0.03125")) {
        writeln!(
            out,
            "# gap open probability:            {:.6}",
            o.real("--popen")
        )?;
    }
    if o.is_used("--pextend", Some("0.75")) {
        writeln!(
            out,
            "# gap extend probability:          {:.6}",
            o.real("--pextend")
        )?;
    }
    if o.is_used("--mx", Some("DNA1")) {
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
    if o.is_used("-T", None) {
        writeln!(
            out,
            "# sequence reporting threshold:    score >= {}",
            fmt_g(o.real("-T"))
        )?;
    }
    if o.is_used("--incE", Some("0.01")) {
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
    if o.is_used("--F1", None) {
        writeln!(
            out,
            "# SSV filter P threshold:       <= {}",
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
            "# biased comp SSV window len:      {}",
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
    if o.is_used("--dna", None) {
        writeln!(out, "# input query is asserted as:      DNA")?;
    }
    if o.is_used("--rna", None) {
        writeln!(out, "# input query is asserted as:      RNA")?;
    }
    // C prints the FM seed lines only `#if defined (eslENABLE_SSE)`.
    if cfg!(target_arch = "x86_64") {
        if o.is_used("--seed_max_depth", Some("15")) {
            writeln!(
                out,
                "# FM Seed length:                  {}",
                o.integer("--seed_max_depth")
            )?;
        }
        if o.is_used("--seed_sc_thresh", Some("14")) {
            writeln!(
                out,
                "# FM score threshold (bits):       {}",
                fmt_g(o.real("--seed_sc_thresh"))
            )?;
        }
        if o.is_used("--seed_sc_density", Some("0.75")) {
            writeln!(
                out,
                "# FM score density (bits/pos):     {}",
                fmt_g(o.real("--seed_sc_density"))
            )?;
        }
        if o.is_used("--seed_drop_max_len", Some("4")) {
            writeln!(
                out,
                "# FM max neg-growth length:        {}",
                o.integer("--seed_drop_max_len")
            )?;
        }
        if o.is_used("--seed_drop_lim", Some("0.3")) {
            writeln!(
                out,
                "# FM max run drop:                 {}",
                fmt_g(o.real("--seed_drop_lim"))
            )?;
        }
        if o.is_used("--seed_req_pos", Some("5")) {
            writeln!(
                out,
                "# FM req positive run length:      {}",
                o.integer("--seed_req_pos")
            )?;
        }
        if o.is_used("--seed_consens_match", Some("11")) {
            writeln!(
                out,
                "# FM consec consensus match req:   {}",
                o.integer("--seed_consens_match")
            )?;
        }
        if o.is_used("--seed_ssv_length", Some("100")) {
            writeln!(
                out,
                "# FM len used for Vit window:      {}",
                o.integer("--seed_ssv_length")
            )?;
        }
    }
    if o.is_used("--restrictdb_stkey", Some("0")) {
        writeln!(
            out,
            "# Restrict db to start at seq key: {}",
            o.string("--restrictdb_stkey")
        )?;
    }
    if o.is_used("--restrictdb_n", Some("-1")) {
        writeln!(
            out,
            "# Restrict db to # target seqs:    {}",
            o.integer("--restrictdb_n")
        )?;
    }
    if o.is_used("--ssifile", None) {
        writeln!(
            out,
            "# Override ssi file to:            {}",
            o.string("--ssifile")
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
            "# database size is set to:         {:.1} Mb",
            o.real("-Z")
        )?;
    }
    o.write_seed_lines(out)?;
    if o.is_used("--qformat", None) {
        writeln!(
            out,
            "# query format asserted:           {}",
            o.string("--qformat")
        )?;
    }
    if o.is_used("--qsingle_seqs", None) {
        writeln!(out, "# query contains individual seqs:  on")?;
    }
    if o.is_used("--tformat", None) {
        writeln!(
            out,
            "# target format asserted:          {}",
            o.string("--tformat")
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
    if o.is_used("--block_length", None) {
        writeln!(
            out,
            "# block length :                   {}",
            o.integer("--block_length")
        )?;
    }
    writeln!(out, "# number of worker threads:        {ncpus}")?;
    writeln!(out, "{HEADER_RULE}")?;
    writeln!(out)
}

#[cfg(test)]
fn read_hmms(
    path: &std::path::Path,
) -> hmmer_pure_rs::errors::HmmerResult<Vec<hmmer_pure_rs::Hmm>> {
    crate::subcmd::open_hmm_models(path)?.collect()
}

/// C: none (Rust-only).
///
/// One query read from the query file, before it is made a model.
enum QueryItem {
    Hmm(Hmm),
    Msa(msa::Msa),
    Seq(Sequence),
}

/// C: none (Rust-only).
///
/// The open query file (C: `hfp`, `qfp_msa` or `qfp_sq` in serial_master),
/// with the query read last.
struct QuerySource {
    input: QueryInput,
    /// The first query, read when the file was opened.
    first: Option<QueryItem>,
    /// Alignments named after the file so far (C: `msas_named`).
    msas_named: usize,
    /// Queries made into models so far (C: `nquery`).
    nquery: usize,
}

/// C: none (Rust-only).
enum QueryInput {
    Hmms(hmmfile::HmmReader<'static>),
    Msa(Box<msa::MsaFile>),
    Seqs(Box<sequence::SeqFile<Box<dyn Read>>>),
}

/// C: none (Rust-only).
///
/// The builders an alignment or sequence query needs (nhmmer.c:874-895).
struct QueryBuilders {
    msa: Option<ModelBuilder>,
    single: Option<SequenceModelBuilder>,
}

impl QuerySource {
    /// C: the builder set-up of serial_master (nhmmer.c:874-895), after the
    /// output header: a model builder for alignments, and the single-sequence
    /// score system for sequence queries (or one-sequence alignments under
    /// --singlemx). A score system failure is fatal.
    fn builders(&self, args: &Args, abc: &Alphabet, out: &mut dyn Write) -> QueryBuilders {
        let bg = nhmmer_query_bg(args, abc).unwrap_or_else(|e| {
            let _ = out.flush();
            eprintln!("{e}");
            std::process::exit(1);
        });
        let is_seq = matches!(self.input, QueryInput::Seqs(_));
        let is_msa = matches!(self.input, QueryInput::Msa(_));
        let single = (is_seq || (is_msa && args.singlemx)).then(|| {
            sequence_model_builder(args, abc.abc_type, &bg).unwrap_or_else(|e| {
                let _ = out.flush();
                eprintln!("{e}");
                std::process::exit(1);
            })
        });
        let msa = is_msa.then(|| {
            // C: p7_builder_Create(NULL, abc) (nhmmer.c:878): fast
            // architecture, default weighting, prior and calibration, and seed
            // 42 whatever --seed says.
            let mut options = BuildOptions::default();
            options.background = Some(bg.clone());
            options.window_length = args.w_length.map(|w| w.max(0) as usize);
            options.window_beta = args.w_beta;
            ModelBuilder::new(abc.abc_type, options).unwrap_or_else(|e| {
                let _ = out.flush();
                eprintln!("Error: build failed: {}", crate::subcmd::error_detail(&e));
                std::process::exit(1);
            })
        });
        QueryBuilders { msa, single }
    }

    /// C: the top of serial_master's query loop (nhmmer.c:900-935): make the
    /// query a model. An error is the message for p7_Fail.
    fn build(
        &mut self,
        item: QueryItem,
        builders: &QueryBuilders,
        args: &Args,
        abc: &Alphabet,
    ) -> Result<Hmm, String> {
        self.nquery += 1;
        let strip_error = |e: String| e.strip_prefix("Error: ").unwrap_or(&e).to_string();
        match item {
            QueryItem::Hmm(hmm) => Ok(hmm),
            QueryItem::Seq(sq) => {
                let single = builders
                    .single
                    .as_ref()
                    .ok_or_else(|| "build failed: no score system".to_string())?;
                build_single(single, &sq).map_err(strip_error)
            }
            QueryItem::Msa(mut alignment) => {
                if alignment.name.is_empty() {
                    if self.msas_named > 0 {
                        return Err(format!(
                            "Name annotation is required for each alignment in a multi MSA file; failed on #{}",
                            self.nquery
                        ));
                    }
                    alignment.name = file_tail_nosuffix(&args.hmmfile.display().to_string());
                    self.msas_named += 1;
                }
                match (&builders.single, &builders.msa) {
                    // nhmmer.c:925-931: the alignment's one sequence, dealigned.
                    (Some(single), _) if alignment.nseq == 1 && args.singlemx => {
                        let sq = first_sequence(&alignment, abc).map_err(strip_error)?;
                        build_single(single, &sq).map_err(strip_error)
                    }
                    (_, Some(builder)) => builder
                        .build(&alignment)
                        .map_err(|e| format!("build failed: {}", crate::subcmd::error_detail(&e))),
                    _ => Err("build failed: no model builder".to_string()),
                }
            }
        }
    }

    /// C: the end of serial_master's query loop (nhmmer.c:1205-1214): the
    /// next query, `None` at the end. An error is Easel's status.
    fn read_next(&mut self) -> Result<Option<QueryItem>, i32> {
        match &mut self.input {
            QueryInput::Hmms(reader) => reader
                .read()
                .map(|model| model.map(QueryItem::Hmm))
                .map_err(hmm_read_status),
            QueryInput::Msa(afp) => match afp.read() {
                Ok(m) => Ok(m.map(QueryItem::Msa)),
                Err(HmmerError::MsaFile(e)) => Err(e.exit_status()),
                Err(e) => crate::subcmd::exit_on_error(e),
            },
            QueryInput::Seqs(sqf) => {
                let mut sq = Sequence::new();
                match sqf.read(&mut sq) {
                    Ok(true) => Ok(Some(QueryItem::Seq(sq))),
                    Ok(false) => Ok(None),
                    Err(HmmerError::SeqFile(e)) => Err(e.exit_status()),
                    Err(e) => crate::subcmd::exit_on_error(e),
                }
            }
        }
    }
}

/// C: esl_FileTail(path, TRUE) (hmmer/easel/easel.c): the file name without
/// its directory and its last suffix.
fn file_tail_nosuffix(path: &str) -> String {
    let tail = path.rsplit('/').next().unwrap_or(path);
    match tail.rfind('.') {
        Some(i) => tail[..i].to_string(),
        None => tail.to_string(),
    }
}

/// C: nhmmer_open_hmm_file (nhmmer.c:439-450)
///
/// Read the query as an HMM file. `Err` (the file is not an HMM file) lets
/// the caller try other formats; a missing file or a bad HMM is fatal.
fn open_hmm_query(
    args: &Args,
    abc: &mut Option<Alphabet>,
) -> Result<(hmmfile::HmmReader<'static>, Hmm), ()> {
    let name = args.hmmfile.display().to_string();
    let raw: Box<dyn Read> = if args.hmmfile == Path::new("-") {
        Box::new(std::io::stdin().lock())
    } else {
        let model_path = crate::subcmd::resolve_hmm_cli_path_c(&args.hmmfile).unwrap_or_else(|e| {
            crate::subcmd::p7_fail(format!(
                "File existence/permissions problem in trying to open query file {name}.\n{}\n",
                e.errbuf()
            ))
        });
        Box::new(std::fs::File::open(model_path).unwrap_or_else(|_| {
            crate::subcmd::p7_fail(format!(
                "File existence/permissions problem in trying to open query file {name}.\nHMM file {name} not found (nor an .h3m binary of it)\n"
            ))
        }))
    };

    let decoded = recognize_hmm_query(raw)?;

    let fail = |status| -> ! {
        crate::subcmd::p7_fail(format!("Error reading hmm from file {name} ({status})\n"))
    };
    let mut models = hmmfile::HmmReader::new(decoded)
        .unwrap_or_else(|e| fail(hmm_read_status(e)))
        .require_uniform_binary_format();
    let first = models
        .read()
        .unwrap_or_else(|e| fail(hmm_read_status(e)))
        .unwrap_or_else(|| fail(3));
    if abc.as_ref().is_some_and(|a| a.abc_type != first.abc_type) {
        fail(10);
    }
    *abc = Some(Alphabet::new(first.abc_type).unwrap_or_else(|e| crate::subcmd::exit_on_error(e)));
    Ok((models, first))
}

fn recognize_hmm_query(raw: Box<dyn Read>) -> Result<Box<dyn Read>, ()> {
    let (source, binary_magic) = hmmfile::sniff_hmm_stream(raw).map_err(|_| ())?;
    if binary_magic.is_some() {
        return Ok(source);
    }
    let mut source = BufReader::new(source);
    loop {
        let line = hmmfile::read_capped_text_line(&mut source, hmmfile::MAX_ASCII_HMM_LINE_LEN)
            .map_err(|_| ())?
            .ok_or(())?;
        let significant = line.trim();
        if significant.is_empty() || significant.starts_with('#') {
            continue;
        }
        if !significant.starts_with("HMMER") {
            return Err(());
        }
        return Ok(Box::new(Cursor::new(line.into_bytes()).chain(source)));
    }
}

fn hmm_read_status(error: HmmerError) -> i32 {
    if matches!(error, HmmerError::Alphabet(_)) {
        10
    } else {
        7
    }
}

/// C: nhmmer_open_msa_file (nhmmer.c:452-460)
///
/// Open the query as an alignment file (guessing the format with `None`,
/// and the alphabet unless set) and read the first alignment. `Err` is
/// Easel's status.
fn open_msa_query(
    args: &Args,
    format: Option<msa::MsaFormat>,
    abc: &mut Option<Alphabet>,
) -> Result<(msa::MsaFile, msa::Msa), i32> {
    let name = args.hmmfile.display().to_string();
    let mut afp = match msa::MsaFile::open(&args.hmmfile, format, abc.as_ref().map(|a| a.abc_type))
    {
        Ok(a) => a,
        Err(HmmerError::MsaFile(e)) if e.kind == msa::MsaFileErrorKind::NotFound => {
            crate::subcmd::p7_fail(format!(
                "File existence/permissions problem in trying to open query file {name}.\n"
            ))
        }
        Err(HmmerError::MsaFile(e)) => return Err(e.exit_status()),
        Err(e) => crate::subcmd::exit_on_error(e),
    };
    *abc = Some(afp.alphabet().clone());
    match afp.read() {
        Ok(Some(m)) => Ok((afp, m)),
        Ok(None) => Err(3),
        Err(HmmerError::MsaFile(e)) => Err(e.exit_status()),
        Err(e) => crate::subcmd::exit_on_error(e),
    }
}

/// C: nhmmer_open_seq_file (nhmmer.c:463-492)
///
/// Open the query as a sequence file, guess its alphabet unless set, and
/// read the first sequence. `Err` is Easel's status from opening.
fn open_seq_query(
    args: &Args,
    format: Option<SequenceFormat>,
    abc: &mut Option<Alphabet>,
) -> Result<(sequence::SeqFile<Box<dyn Read>>, Sequence), i32> {
    use hmmer_pure_rs::sequence::{SeqFile, SeqFileErrorKind};
    let name = args.hmmfile.display().to_string();
    let open = |format| match SeqFile::open(&args.hmmfile, format) {
        Ok(f) => Ok(f),
        Err(HmmerError::SeqFile(e)) if e.kind == SeqFileErrorKind::NotFound => {
            crate::subcmd::p7_fail(format!(
                "File existence/permissions problem in trying to open query file {name}.\n"
            ))
        }
        Err(HmmerError::SeqFile(e)) => Err(e.exit_status()),
        Err(e) => crate::subcmd::exit_on_error(e),
    };
    let mut sqf = open(format)?;
    let (fmt_name, formatted) = match format {
        Some(f) => (f.description(), "-formatted"),
        None => ("", ""),
    };
    if abc.is_none() {
        let mut guess = sqf.guess_alphabet();
        // nhmmer.c:468-476: a gap character in a FASTA file under
        // --qsingle_seqs: read it as aligned FASTA instead.
        let parse_error =
            matches!(&guess, Err(HmmerError::SeqFile(e)) if e.kind == SeqFileErrorKind::Parse);
        if sqf.format() == Some(SequenceFormat::Fasta) && parse_error && args.qsingle_seqs {
            match open(Some(SequenceFormat::Alignment(msa::MsaFormat::Afa))) {
                Ok(f) => {
                    sqf = f;
                    guess = sqf.guess_alphabet();
                }
                Err(_) => guess = Err(HmmerError::NoResult),
            }
        }
        match guess {
            Ok(t) => {
                *abc = Some(Alphabet::new(t).unwrap_or_else(|e| crate::subcmd::exit_on_error(e)))
            }
            Err(HmmerError::SeqFile(e)) if e.kind == SeqFileErrorKind::Parse => {
                crate::subcmd::p7_fail(crate::subcmd::seqfile_parse_failed_text(&e))
            }
            Err(_) => crate::subcmd::p7_fail(format!(
                "Unable to guess alphabet for the {fmt_name}{formatted} query file {name}\n"
            )),
        }
    }
    let Some(a) = abc.clone() else {
        crate::subcmd::p7_fail(format!(
            "Unable to guess alphabet for the {fmt_name}{formatted} query file {name}\n"
        ))
    };
    if !matches!(a.abc_type, AlphabetType::Dna | AlphabetType::Rna) {
        let formatted = if format.is_some() { "-formatted " } else { "" };
        crate::subcmd::p7_fail(format!(
            "Invalid alphabet type in the {fmt_name}{formatted}query file {name}. Expect DNA or RNA\n"
        ));
    }
    sqf.set_digital(&a)
        .unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
    let mut sq = Sequence::new();
    match sqf.read(&mut sq) {
        Ok(true) => Ok((sqf, sq)),
        Ok(false) => crate::subcmd::p7_fail(format!("reading sequence from file {name} (3): \n\n")),
        Err(HmmerError::SeqFile(e)) => {
            let mut msg = format!(
                "reading sequence from file {name} ({}): \n",
                e.exit_status()
            )
            .into_bytes();
            msg.extend_from_slice(e.message_bytes());
            msg.push(b'\n');
            crate::subcmd::p7_fail(msg)
        }
        Err(e) => crate::subcmd::exit_on_error(e),
    }
}

/// C: serial_master's query detection (nhmmer.c:576-655)
///
/// With --qformat an alignment format (and no --qsingle_seqs), read
/// alignments; with any other --qformat, sequences. Without --qformat, try
/// an HMM file; then fail on stdin; then (unless --qsingle_seqs) try an
/// alignment, where aligned FASTA of more than one sequence is ambiguous;
/// otherwise read sequences.
fn open_query(args: &Args, qformat: Option<SequenceFormat>) -> (QuerySource, Alphabet) {
    let name = args.hmmfile.display().to_string();
    let mut abc = if args.dna {
        Some(Alphabet::dna())
    } else if args.rna {
        Some(Alphabet::rna())
    } else {
        None
    };
    let source = |input, first| QuerySource {
        input,
        first: Some(first),
        msas_named: 0,
        nquery: 0,
    };
    let from_msa = |(afp, m): (msa::MsaFile, msa::Msa)| {
        source(QueryInput::Msa(Box::new(afp)), QueryItem::Msa(m))
    };
    let from_seq = |(sqf, sq): (sequence::SeqFile<Box<dyn Read>>, Sequence)| {
        source(QueryInput::Seqs(Box::new(sqf)), QueryItem::Seq(sq))
    };
    let finish = |src: QuerySource, abc: Option<Alphabet>| {
        let abc = abc.unwrap_or_else(|| {
            crate::subcmd::p7_fail(
                "Invalid alphabet type in query for nhmmer. Expect DNA or RNA.\n",
            )
        });
        (src, abc)
    };

    // (1) The format was given.
    match qformat {
        Some(SequenceFormat::Alignment(f)) if !args.qsingle_seqs => {
            let r = open_msa_query(args, Some(f), &mut abc).unwrap_or_else(|status| {
                crate::subcmd::p7_fail(format!(
                    "Error reading msa from the {}-formatted file {name} ({status})\n",
                    f.description()
                ))
            });
            return finish(from_msa(r), abc);
        }
        Some(f) => {
            let r = open_seq_query(args, Some(f), &mut abc).unwrap_or_else(|status| {
                crate::subcmd::p7_fail(format!(
                    "Error reading sequence from the {}-formatted file {name} ({status})\n",
                    f.description()
                ))
            });
            return finish(from_seq(r), abc);
        }
        None => {}
    }

    // (2) Guess: an HMM file first.
    if let Ok((models, first)) = open_hmm_query(args, &mut abc) {
        if args.qsingle_seqs {
            crate::subcmd::p7_fail(
                "--qsingle_seqs flag is incompatible with an hmm-formatted query file\n",
            );
        }
        let src = QuerySource {
            input: QueryInput::Hmms(models),
            first: Some(QueryItem::Hmm(first)),
            msas_named: 0,
            nquery: 0,
        };
        return finish(src, abc);
    }
    if args.hmmfile == Path::new("-") {
        crate::subcmd::p7_fail(
            "Must specify query file format (--qformat) to read <query file> from stdin ('-')",
        );
    }
    let read_seqs = |abc: &mut Option<Alphabet>| {
        open_seq_query(args, None, abc).unwrap_or_else(|status| {
            crate::subcmd::p7_fail(format!("Error reading query file {name} ({status})\n"))
        })
    };
    if args.qsingle_seqs {
        let r = read_seqs(&mut abc);
        return finish(from_seq(r), abc);
    }
    if let Ok((afp, m)) = open_msa_query(args, None, &mut abc) {
        if afp.format() != msa::MsaFormat::Afa {
            return finish(from_msa((afp, m)), abc);
        }
        if m.nseq > 1 {
            crate::subcmd::p7_fail(
                "Query file type could be either aligned or unaligned; please specify (--qformat [afa|fasta])",
            );
        }
    }
    let r = read_seqs(&mut abc);
    finish(from_seq(r), abc)
}

/// The target database: an FM index (`makehmmerdb`), or a sequence file read
/// one sequence at a time.
// One per run; the size difference does not matter.
/// C: none (Rust-only).
#[allow(clippy::large_enum_variant)]
enum TargetDatabase {
    Fm(FmDatabase),
    Sequences {
        /// The file as opened, for the first query.
        first: Option<sequence::SeqFile<Box<dyn std::io::Read>>>,
        /// Whether the file can be read again for later queries.
        rewindable: bool,
        /// `--restrictdb_n`: search at most this many sequences.
        limit: Option<usize>,
    },
}

/// C: esl_sqio_EncodeFormat of --tformat (nhmmer.c:669-673)
///
/// The asserted target format (C: esl_sqio_EncodeFormat of --tformat).
fn target_format(args: &Args) -> Option<SequenceFormat> {
    args.tformat.as_deref().map(|f| {
        SequenceFormat::from_name(f).unwrap_or_else(|| {
            crate::subcmd::p7_fail(format!(
                "{f} is not a recognized sequence database file format\n"
            ))
        })
    })
}

/// C: serial_master's target opening (nhmmer.c:665-780): a sequence file
/// (its alphabet guessed and checked unless --dna/--rna), else, without
/// --tformat, an FM index.
fn open_target(args: &Args, abc: &Alphabet) -> TargetDatabase {
    let path = &args.seqdb;
    let name = path.display().to_string();
    let tformat = target_format(args);
    let restricted = args
        .restrictdb_stkey
        .as_deref()
        .is_some_and(|key| key != "0")
        || args.restrictdb_n.is_some_and(|limit| limit >= 1);

    // The crate's own HMMERDB container (makehmmerdb --container).
    // Stream targets must be opened only once, by SeqFile.
    let mut magic = [0u8; 8];
    let is_container = tformat.is_none()
        && path != Path::new("-")
        && path.is_file()
        && std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok()
        && magic == *b"HMMERDB\0";

    if tformat != Some(SequenceFormat::FmIndex) && !is_container {
        let sequence_path = crate::subcmd::resolve_sequence_database_path(path);
        match sequence::SeqFile::open(&sequence_path, tformat) {
            Ok(mut sqf) => {
                let q_type = if args.dna {
                    AlphabetType::Dna
                } else if args.rna {
                    AlphabetType::Rna
                } else {
                    sqf.guess_alphabet().unwrap_or_else(|_| {
                        crate::subcmd::p7_fail(format!(
                            "Unable to guess alphabet for target sequence database file {name}\n"
                        ))
                    })
                };
                if !matches!(q_type, AlphabetType::Dna | AlphabetType::Rna) {
                    crate::subcmd::p7_fail(
                        "Invalid alphabet type in target for nhmmer. Expect DNA or RNA.\n",
                    );
                }
                if restricted && sqf.format() != Some(SequenceFormat::Fasta) {
                    crate::subcmd::p7_fail(
                        "--restrictdb_stkey and --restrictdb_n flags only allowed for fasta formatted files\n",
                    );
                }
                let rewindable = sqf.is_rewindable() && sequence_path.is_file();
                let first = if args
                    .restrictdb_stkey
                    .as_deref()
                    .is_some_and(|key| key != "0")
                {
                    None
                } else {
                    sqf.set_alphabet_text_validated(abc)
                        .unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
                    Some(sqf.with_window_reads())
                };
                return TargetDatabase::Sequences {
                    first,
                    rewindable,
                    limit: args.restrictdb_n.and_then(|n| usize::try_from(n).ok()),
                };
            }
            Err(HmmerError::SeqFile(e)) => match e.kind {
                sequence::SeqFileErrorKind::BadFormat if tformat.is_none() => {}
                sequence::SeqFileErrorKind::BadFormat => crate::subcmd::p7_fail(format!(
                    "Target sequence database file {name} is empty or misformatted\n"
                )),
                sequence::SeqFileErrorKind::NotFound => crate::subcmd::p7_fail(format!(
                    "Failed to open target sequence database {name} for reading\n"
                )),
                _ => crate::subcmd::p7_fail(format!(
                    "Unexpected error {} opening target sequence database file {name}\n",
                    e.exit_status()
                )),
            },
            Err(e) => crate::subcmd::exit_on_error(e),
        }
    }

    // An FM index, as given or as the fallback of format detection.
    let is_fm = tformat == Some(SequenceFormat::FmIndex);
    if !is_fm && path == Path::new("-") {
        crate::subcmd::p7_fail(
            "Must specify target file type (fmindex, or a sequence file format) to read <dbfile> from stdin ('-')",
        );
    }
    if args.max {
        if is_fm {
            crate::subcmd::p7_fail("--max flag is incompatible with the fmindex target type\n");
        }
        crate::subcmd::p7_fail(
            "Failed to autodetect target sequence format; --max flag is compatible only with sequence formats\n",
        );
    }
    if restricted {
        eprintln!("Error: restricted database options require FASTA targets");
        std::process::exit(1);
    }
    if std::fs::File::open(path).is_err() {
        crate::subcmd::p7_fail(format!(
            "Failed to open target sequence database {name} for reading\n"
        ));
    }
    match FmDatabase::open(path) {
        Ok(db) => TargetDatabase::Fm(db),
        Err(_) if is_fm => crate::subcmd::p7_fail(format!(
            "Failed to read FM meta data from target sequence database {name}\n"
        )),
        Err(_) => crate::subcmd::p7_fail(format!(
            "Failed to autodetect format for target sequence database {name}\n"
        )),
    }
}

/// The target sequence file again, for a query after the first (C:
/// esl_sqfile_Position(dbfp, 0)), or positioned by --restrictdb_stkey.
fn reopen_target(args: &Args, abc: &Alphabet) -> sequence::SeqFile<Box<dyn Read>> {
    let name = args.seqdb.display().to_string();
    let path = crate::subcmd::resolve_sequence_database_path(&args.seqdb);
    if let Some(stkey) = args.restrictdb_stkey.as_deref().filter(|&key| key != "0") {
        return crate::subcmd::hmmsearch::open_restricted_target_seq_file(
            &path,
            abc,
            Some("fasta"),
            stkey,
            args.ssifile.as_deref(),
        )
        .unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        })
        .with_window_reads();
    }
    let mut sqf = sequence::SeqFile::open(&path, target_format(args)).unwrap_or_else(|_| {
        crate::subcmd::p7_fail(format!(
            "Failed to open target sequence database {name} for reading\n"
        ))
    });
    sqf.set_alphabet_text_validated(abc)
        .unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
    sqf.with_window_reads()
}

/// The single-sequence score system (nhmmer.c:877-894): `--mxfile` or the
/// `--mx` built-in, with `--popen`/`--pextend` and the query background.
///
/// The builder is `p7_builder_Create(NULL, abc)` (nhmmer.c:878): `go` is
/// NULL, so it keeps seed 42 and the default calibration; nhmmer's `--seed`
/// does not reach the query model.
fn sequence_model_builder(
    args: &Args,
    abc_type: AlphabetType,
    bg: &Bg,
) -> Result<SequenceModelBuilder, String> {
    let mut scoring = SequenceScoring::nucleotide();
    scoring.matrix = match &args.mxfile {
        Some(path) => ScoreMatrixSource::File(path.clone()),
        None => ScoreMatrixSource::Builtin(args.matrix.clone()),
    };
    scoring.popen = args.popen;
    scoring.pextend = args.pextend;
    scoring.background = Some(bg.clone());
    SequenceModelBuilder::new(abc_type, &scoring, 42)
        .map(|b| b.with_window(args.w_length, args.w_beta))
        .map_err(|e| {
            format!(
                "\nError: Failed to set single query seq score system:\n{}\n",
                crate::subcmd::error_detail(&e)
            )
        })
}

/// C: p7_SingleBuilder for one query sequence (nhmmer.c:905, 931).
fn build_single(builder: &SequenceModelBuilder, seq: &Sequence) -> Result<Hmm, String> {
    builder
        .build(seq)
        .map_err(|e| format!("Error: build failed: {}", crate::subcmd::error_detail(&e)))
}

/// The first sequence of an alignment, dealigned, as nhmmer.c:928-929 makes
/// it (`esl_sq_CreateDigitalFrom` + `esl_abc_XDealign`): named after the
/// sequence, not the alignment.
fn first_sequence(alignment: &msa::Msa, abc: &Alphabet) -> Result<Sequence, String> {
    let (Some(name), Some(row)) = (alignment.sqname.first(), alignment.aseq.first()) else {
        return Err("Error: build failed: empty alignment".to_string());
    };
    let residues: Vec<u8> = row
        .iter()
        .copied()
        .filter(|&c| !matches!(c, b'-' | b'.' | b'_' | b'~') && !c.is_ascii_whitespace())
        .collect();
    if residues.is_empty() {
        return Err("Error: nhmmer --singlemx requires at least one residue".to_string());
    }
    Sequence::from_text(name.clone(), &residues, abc).map_err(|e| {
        format!(
            "Error: nhmmer --singlemx sequence: {}",
            crate::subcmd::error_detail(&e)
        )
    })
}

/// The background model the query builder must use.
///
/// C's nhmmer reads `--bgfile` into `bg_manual` (nhmmer.c:817-821), clones it
/// into `info[i].bg` (nhmmer.c:837-840), and hands *that* to both
/// `p7_builder_LoadScoreSystem()` (nhmmer.c:893) and `p7_SingleBuilder()`
/// (nhmmer.c:905). So a custom background changes the query model's match
/// emissions and insert emissions, not just the search null model.
fn nhmmer_query_bg(args: &Args, abc: &Alphabet) -> Result<Bg, String> {
    let mut bg = Bg::new(abc);
    if let Some(path) = &args.bgfile {
        bg.read_file(abc, path).map_err(|e| format!("Error: {e}"))?;
    }
    Ok(bg)
}

// FM-index candidate-window generation. Two complementary mechanisms produce
// the candidate windows handed to `p7_pipeline_longtarget`:
//
//   1. A seed-then-rescore stage (the consensus/score-threshold tries below):
//      enumerates candidate model k-mers, locates them in the FM index, extends
//      and merges. Fast but only finds windows around *exact* high-scoring
//      model k-mers.
//   2. `fm_ssv_augment_windows`: the faithful two-sweep port of C
//      `p7_SSVFM_longlarget` / `FM_Recurse` (`src/simd/fm_ssv.rs`), which walks
//      the FM trie scoring SSV diagonals directly over FM intervals and so
//      recovers weak diagonals with no exact k-mer match — closing the
//      sensitivity gap vs C. Its extended diagonals are filtered by C's
//      Gumbel-derived `sc_thresh` (matching `p7_SSVFM_longlarget`) before
//      windowing. Both strands are covered.
//

/// Port of nhmmer.c:938-940, the "Assign HMM max_length" block.
///
/// `w_length`/`w_beta` are `None` when the user did not pass `--w_length` /
/// `--w_beta`; C represents that as -1, which is what the comparisons below
/// rely on. Note the order: an explicit window length wins, then an explicit
/// beta, and only a model that still carries the -1 sentinel is computed at the
/// default tail mass. A model that already has a window length — from
/// `p7_SingleBuilder()` or from a file's `MAXL` — keeps it.
/// Search options from the nhmmer command line. As nhmmer.c:1020-1029, F1
/// is the method default (0.02 for sequence targets, 0.03 for FM-index
/// targets) unless `--F1` is given, and `--max` does not raise it.
fn search_options(
    args: &Args,
    explicit_f1: bool,
    background: Option<Bg>,
) -> NucleotideSearchOptions {
    let mut opts = NucleotideSearchOptions::default();
    opts.pipeline = pipeline_options(args);
    if explicit_f1 {
        opts.fm_f1 = args.f1;
    } else {
        opts.pipeline.f1 = PipelineOptions::nhmmer().f1;
    }
    opts.strands = match (args.watson, args.crick) {
        (true, false) => Strands::Forward,
        (false, true) => Strands::Reverse,
        _ => Strands::Both,
    };
    opts.window_length = args.w_length;
    opts.window_beta = args.w_beta;
    opts.block_length = args.block_length;
    // C reads targets differently with and without worker threads.
    opts.window_layout = if args.cpu == 0 {
        WindowLayout::PerSequence
    } else {
        WindowLayout::Blocked
    };
    opts.background = background;
    opts
}

/// Pipeline options from the nhmmer command line (C: the `go` options read by
/// `p7_pipeline_Create`). `-Z` is given in megabases. The hidden `--domE`,
/// `--domT`, `--incdomE`, `--incdomT` and `--domZ` options are accepted for
/// C compatibility but do not affect nhmmer output, so they are not used.
fn pipeline_options(args: &Args) -> PipelineOptions {
    let mut opts = PipelineOptions::nhmmer();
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
    opts.database_size = args.z_value.map(|mb| mb * 1_000_000.0);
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
    use crate::fm_search::*;
    use crate::longtarget::*;
    use crate::report::*;
    use hmmer_pure_rs::fm_index::FmIndex;
    use hmmer_pure_rs::pipeline::Pipeline;
    use hmmer_pure_rs::profile::{self, Profile, P7_LOCAL};
    use hmmer_pure_rs::simd::oprofile::OProfile;
    use std::io::Cursor;
    use std::sync::Arc;

    /// With no options given, the command's pipeline options must equal the
    /// library defaults for this command (REFACTOR_PLAN.md principle 9).
    #[test]
    fn nhmmer_default_pipeline_options_match_library_defaults() {
        let args = Args::try_parse_from(["nhmmer", "q.hmm", "t.fa"]).unwrap();
        assert_eq!(pipeline_options(&args), PipelineOptions::nhmmer());
    }

    fn test_raw_fm_record(text: &[u8], freq_sa: usize, freq_cnt_b: usize) -> NhmmerFmRecord {
        test_raw_fm_record_with_target_text(text, text, freq_sa, freq_cnt_b)
    }

    fn test_raw_fm_record_with_target_text(
        fm_text: &[u8],
        target_text: &[u8],
        freq_sa: usize,
        freq_cnt_b: usize,
    ) -> NhmmerFmRecord {
        let fm = FmIndex::build(fm_text);
        let raw_bwt = fm.bwt.clone();
        let term_loc = raw_bwt
            .iter()
            .position(|&ch| ch == 0)
            .expect("test FM index must contain sentinel");
        let raw_sa_samples: Vec<i32> = fm
            .sa
            .iter()
            .enumerate()
            .filter_map(|(row, &pos)| {
                (row % freq_sa == 0).then_some(if pos as usize == fm_text.len() {
                    -1
                } else {
                    pos
                })
            })
            .collect();

        let mut occ_b_codes = Vec::new();
        let nb = raw_bwt.len().div_ceil(freq_cnt_b) + 1;
        for row in 0..nb {
            let pos = (row * freq_cnt_b).min(raw_bwt.len());
            let sb_start = (pos / 65_536) * 65_536;
            occ_b_codes.extend(test_raw_fm_counts(&raw_bwt[sb_start..pos]));
        }
        let mut occ_sb_codes = Vec::new();
        let nsb = raw_bwt.len().div_ceil(65_536) + 1;
        for row in 0..nsb {
            let pos = (row * 65_536).min(raw_bwt.len());
            occ_sb_codes.extend(
                test_raw_fm_counts(&raw_bwt[..pos])
                    .into_iter()
                    .map(|count| count as u32),
            );
        }

        NhmmerFmRecord {
            term_loc,
            seq_offset: 0,
            seq_count: 1,
            ambig_offset: 0,
            ambig_count: 0,
            overlap_bases: 0,
            text_bases_len: target_text.len(),
            occ_b_offset: 0,
            occ_b_count: occ_b_codes.len(),
            occ_sb_offset: 0,
            occ_sb_count: occ_sb_codes.len(),
            freq_sa,
            freq_cnt_b,
            bwt_len: raw_bwt.len(),
            packed_bwt_offset: 0,
            packed_bwt_bytes: raw_bwt.len().div_ceil(4),
            packed_bwt: test_pack_raw_bwt(&raw_bwt),
            packed_text_offset: 0,
            packed_text_bytes: target_text.len().div_ceil(4),
            packed_text: test_pack_raw_bwt(target_text),
            raw_sa_offset: 0,
            raw_sa_count: raw_sa_samples.len(),
            raw_sa_samples,
            occ_b_codes,
            occ_sb_codes,
            text: target_text.to_vec(),
        }
    }

    fn test_raw_fm_counts(bytes: &[u8]) -> [u16; 4] {
        let mut counts = [0u16; 4];
        for &byte in bytes {
            match byte {
                0 | b'A' => counts[0] += 1,
                b'C' => counts[1] += 1,
                b'G' => counts[2] += 1,
                b'T' => counts[3] += 1,
                _ => {}
            }
        }
        counts
    }

    fn test_pack_raw_bwt(raw_bwt: &[u8]) -> Vec<u8> {
        let mut packed = vec![0u8; raw_bwt.len().div_ceil(4)];
        for (idx, &byte) in raw_bwt.iter().enumerate() {
            let code = match byte {
                0 | b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'T' => 3,
                _ => unreachable!(),
            };
            packed[idx / 4] |= code << (6 - ((idx & 0x3) * 2));
        }
        packed
    }

    #[test]
    fn search_dfam_query_accession_uses_dash_when_absent() {
        assert_eq!(search_dfam_query_accession(None), "-");
        assert_eq!(search_dfam_query_accession(Some("")), "-");
        assert_eq!(
            search_dfam_query_accession(Some("DF0000629.2")),
            "DF0000629.2"
        );
    }

    #[test]
    fn makehmmerdb_c_string_rejects_embedded_nul() {
        let err = read_nul_string(&mut &b"ab\0cd\0"[..], 5).unwrap_err();
        assert!(err.contains("embedded NUL"));
    }

    #[test]
    fn dfamtblout_uses_dynamic_name_and_position_widths() {
        use hmmer_pure_rs::tophits::{AliDisplay, Domain, Hit, TopHits, P7_IS_REPORTED};

        let mut th = TopHits::new();
        th.hits.push(Hit {
            name: "very-long-target-name-for-dfam-width".to_string(),
            acc: "very-long-model-accession".to_string(),
            desc: "description".to_string(),
            n: 1_234_567,
            sortkey: -10.0,
            score: 42.0,
            bias: 0.0,
            pre_score: 42.0,
            sum_score: 42.0,
            lnp: (1.0e-12_f64).ln(),
            pre_lnp: (1.0e-12_f64).ln(),
            sum_lnp: (1.0e-12_f64).ln(),
            nexpected: 1.0,
            nregions: 1,
            nclustered: 1,
            noverlaps: 0,
            nenvelopes: 1,
            ndom: 1,
            nreported: 1,
            nincluded: 1,
            dcl: vec![Domain {
                iali: 1_234_560,
                jali: 1_234_500,
                ienv: 1_234_490,
                jenv: 1_234_567,
                bitscore: 42.0,
                lnp: (1.0e-12_f64).ln(),
                dombias: 0.5,
                oasc: 0.0,
                envsc: 0.0,
                domcorrection: 0.0,
                is_reported: true,
                is_included: true,
                ad: Some(AliDisplay {
                    hmmfrom: 12,
                    hmmto: 345,
                    sqfrom: 1_234_560,
                    sqto: 1_234_500,
                    ..Default::default()
                }),
            }],
            flags: P7_IS_REPORTED,
            seqidx: 0,
            subseq_start: 0,
        });

        let mut out = Vec::new();
        write_nhmmer_dfamtblout(
            &mut out,
            "very-long-query-name-for-dfam-width",
            Some("DF0000001.1"),
            "sq-len",
            &th,
            1.0,
        )
        .unwrap();
        let out = String::from_utf8(out).unwrap();

        assert!(out.contains("very-long-target-name-for-dfam-width  DF0000001.1"));
        assert!(out.contains("very-long-query-name-for-dfam-width"));
        let row = out
            .lines()
            .find(|line| !line.starts_with('#') && !line.trim().is_empty())
            .unwrap();
        let fields: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(
            &fields[9..14],
            &["1234560", "1234500", "1234490", "1234567", "1234567"]
        );
    }

    #[test]
    fn nhmmer_rejects_domtblout_like_c() {
        let err = match Args::try_parse_from([
            "nhmmer",
            "--domtblout",
            "domains.tbl",
            "query.hmm",
            "targets.fa",
        ]) {
            Ok(_) => panic!("nhmmer unexpectedly accepted --domtblout"),
            Err(err) => err,
        };

        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);
    }

    #[test]
    fn nhmmer_parses_window_length_override() {
        let args = Args::try_parse_from(["nhmmer", "--w_length", "50", "query.hmm", "targets.fa"])
            .unwrap();

        assert_eq!(args.w_length, Some(50));
    }

    #[test]
    fn nhmmer_reads_binary_h3m_query_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("query.h3m");
        let mut hmm = hmmer_pure_rs::Hmm::new(4, hmmer_pure_rs::alphabet::AlphabetType::Dna, 4);
        hmm.name = "dna_query".to_string();
        {
            let mut file = std::fs::File::create(&path).unwrap();
            hmmer_pure_rs::hmmfile_binary::write_binary_hmm(&mut file, &hmm).unwrap();
        }

        let hmms = read_hmms(&path).unwrap();
        assert_eq!(hmms.len(), 1);
        assert_eq!(hmms[0].name, "dna_query");
        assert_eq!(hmms[0].abc_type, hmmer_pure_rs::alphabet::AlphabetType::Dna);
    }

    #[test]
    fn nhmmer_detects_binary_queries_across_short_reads() {
        struct ShortReads<R>(R);
        impl<R: Read> Read for ShortReads<R> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = buf.len().min(1);
                self.0.read(&mut buf[..n])
            }
        }

        let mut hmm = Hmm::new(4, AlphabetType::Dna, 4);
        hmm.name = "dna_query".to_string();
        let mut binary = Vec::new();
        hmmer_pure_rs::hmmfile_binary::write_binary_hmm(&mut binary, &hmm).unwrap();
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all(&binary).unwrap();
        for bytes in [binary, gz.finish().unwrap()] {
            let input = recognize_hmm_query(Box::new(ShortReads(Cursor::new(bytes)))).unwrap();
            let mut reader = hmmfile::HmmReader::new(input).unwrap();
            assert_eq!(reader.read().unwrap().unwrap().name, "dna_query");
            assert!(reader.read().unwrap().is_none());
        }
    }

    #[test]
    fn nhmmer_loads_makehmmerdb_container_index_records_for_seed_lookup() {
        let reversed_text = b"TGCATGCA";
        let fm = FmIndex::build(reversed_text);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"HMMERDB\0");
        bytes.extend_from_slice(MAKEHMMERDB_INDEX_MAGIC);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        for value in [0u64, 0, fm.n as u64, 0, 1, 0, 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(fm.bwt.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(fm.sa.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&256u64.to_le_bytes());
        bytes.extend_from_slice(&fm.bwt);
        for &pos in &fm.sa {
            bytes.extend_from_slice(&pos.to_le_bytes());
        }
        for &value in &fm.c {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }

        let records = parse_makehmmerdb_index_extension(&bytes).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].block_id, 0);
        assert_eq!(records[0].kind, 0);
        assert_eq!(records[0].text_start, 0);
        assert_eq!(records[0].text_len, 8);
        assert_eq!(records[0].seq_offset, 0);
        assert_eq!(records[0].seq_count, 1);
        assert_eq!(records[0].ambig_offset, 0);
        assert_eq!(records[0].ambig_count, 0);
        assert_eq!(records[0].overlap_bases, 0);
        let mut positions = records[0].fm.locate(b"TGC");
        positions.sort();
        assert_eq!(positions, vec![0, 4]);
        let blocks = vec![test_raw_fm_record(b"ACGTACGT", 4, 8)];
        validate_makehmmerdb_index_records(&records, &blocks, true, 0).unwrap();
    }

    #[test]
    fn makehmmerdb_index_rejects_huge_record_count_before_allocation() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"HMMERDB\0");
        bytes.extend_from_slice(MAKEHMMERDB_INDEX_MAGIC);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());

        let err = parse_makehmmerdb_index_extension(&bytes).unwrap_err();
        assert!(
            err.contains("makehmmerdb FM-index record table"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn makehmmerdb_index_rejects_huge_bwt_before_allocation() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"HMMERDB\0");
        bytes.extend_from_slice(MAKEHMMERDB_INDEX_MAGIC);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        for value in [0u64, 0, 8, 0, 1, 0, 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&4096u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&256u64.to_le_bytes());
        bytes.extend(std::iter::repeat_n(0, 256 * 8));

        let err = parse_makehmmerdb_index_extension(&bytes).unwrap_err();
        assert!(
            err.contains("makehmmerdb FM-index record payload"),
            "unexpected error: {err}"
        );
    }

    fn makehmmerdb_c_metadata_header(freq_sa: u32, freq_cnt_b: u32, seq_count: u32) -> Vec<u8> {
        let mut bytes = vec![1, 0, 4, 2];
        bytes.extend_from_slice(&freq_sa.to_le_bytes());
        bytes.extend_from_slice(&64u32.to_le_bytes());
        bytes.extend_from_slice(&freq_cnt_b.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&seq_count.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes
    }

    #[test]
    fn makehmmerdb_c_metadata_preserves_target_start() {
        let mut bytes = makehmmerdb_c_metadata_header(4, 8, 1);
        bytes.extend_from_slice(&7u32.to_le_bytes());
        bytes.extend_from_slice(&123u64.to_le_bytes());
        bytes.extend_from_slice(&11u32.to_le_bytes());
        bytes.extend_from_slice(&17u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&3u16.to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes());
        bytes.extend_from_slice(b"s0\0");
        bytes.extend_from_slice(b"a\0");
        bytes.extend_from_slice(b"src\0");
        bytes.extend_from_slice(b"desc\0");
        let mut cursor = Cursor::new(bytes.as_slice());

        let meta = read_makehmmerdb_c_metadata_payload(&mut cursor).unwrap();
        let (seq_meta, ambiguities) = (meta.sequences, meta.ambiguities);

        assert!(ambiguities.is_empty());
        assert_eq!(seq_meta.len(), 1);
        assert_eq!(seq_meta[0].name, "s0");
        assert_eq!(seq_meta[0].target_start, 123);
        assert_eq!(seq_meta[0].fm_start, 11);
        assert_eq!(seq_meta[0].length, 17);
    }

    #[test]
    fn makehmmerdb_c_metadata_rejects_zero_sampling_frequencies() {
        let zero_sa_bytes = makehmmerdb_c_metadata_header(0, 8, 0);
        let mut zero_sa = Cursor::new(zero_sa_bytes.as_slice());
        let err = read_makehmmerdb_c_metadata_payload(&mut zero_sa).unwrap_err();
        assert!(
            err.contains("suffix-array sampling frequency is zero"),
            "unexpected error: {err}"
        );

        let zero_cnt_bytes = makehmmerdb_c_metadata_header(4, 0, 0);
        let mut zero_cnt = Cursor::new(zero_cnt_bytes.as_slice());
        let err = read_makehmmerdb_c_metadata_payload(&mut zero_cnt).unwrap_err();
        assert!(
            err.contains("occurrence sampling frequency is zero"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn makehmmerdb_c_metadata_rejects_short_huge_sequence_payload_before_allocation() {
        let bytes = makehmmerdb_c_metadata_header(4, 8, u32::MAX);
        let mut cursor = Cursor::new(bytes.as_slice());

        let err = read_makehmmerdb_c_metadata_payload(&mut cursor).unwrap_err();
        assert!(
            err.contains("makehmmerdb metadata payload is truncated"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn makehmmerdb_c_metadata_rejects_invalid_ambiguity_coordinates() {
        let mut bytes = makehmmerdb_c_metadata_header(4, 8, 0);
        let ambig_count_offset = 4 + 4 + 4 + 4 + 2 + 4;
        bytes[ambig_count_offset..ambig_count_offset + 4].copy_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(-1i32).to_le_bytes());
        bytes.extend_from_slice(&2i32.to_le_bytes());
        let mut cursor = Cursor::new(bytes.as_slice());

        let err = read_makehmmerdb_c_metadata_payload(&mut cursor).unwrap_err();
        assert!(
            err.contains("invalid coordinates"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn makehmmerdb_c_fm_record_rejects_zero_sampling_frequencies() {
        let mut empty = Cursor::new([].as_slice());
        let err = read_makehmmerdb_c_fm_record(&mut empty, 0, 8, true, 0, true).unwrap_err();
        assert!(
            err.contains("suffix-array sampling frequency is zero"),
            "unexpected error: {err}"
        );

        let mut empty = Cursor::new([].as_slice());
        let err = read_makehmmerdb_c_fm_record(&mut empty, 4, 0, true, 0, true).unwrap_err();
        assert!(
            err.contains("occurrence sampling frequency is zero"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn makehmmerdb_c_fm_record_tracks_terminal_symbol_separately_from_bases() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&5u64.to_le_bytes());
        for value in [0u32, 0, 0, 0, 1, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&[0b00011011, 0]);
        bytes.extend_from_slice(&[0, 0]);
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend(std::iter::repeat_n(0u8, 8 * 2));
        bytes.extend(std::iter::repeat_n(0u8, 8 * 4));
        let mut cursor = Cursor::new(bytes.as_slice());

        let record = read_makehmmerdb_c_fm_record(&mut cursor, 4, 8, true, 0, true).unwrap();
        assert_eq!(record.text_bases_len, 5);
        assert_eq!(record.text, Vec::<u8>::new());
        assert_eq!(record.packed_text, vec![0b00011011, 0]);
    }

    #[test]
    fn makehmmerdb_c_fm_record_rejects_short_huge_payload_before_allocation() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1024u64.to_le_bytes());
        for value in [0u32, 0, 0, 0, 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut cursor = Cursor::new(bytes.as_slice());

        let err = read_makehmmerdb_c_fm_record(&mut cursor, 4, 8, true, 0, true).unwrap_err();
        assert!(
            err.contains("makehmmerdb FM-index record payload"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn nhmmer_fm_seed_hits_create_candidate_windows() {
        let abc = Alphabet::dna();
        let text = b"TTACGTACAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 6, false).unwrap();
        assert_eq!(
            windows,
            vec![NhmmerCandidateWindow {
                n: 3,
                length: 4,
                k: 4,
                fm_frame: None,
            }]
        );
    }

    #[test]
    fn nhmmer_fm_c_mapping_helpers_convert_and_map_block_coordinates() {
        let text = b"AAAACCCCGGGGTTTT";
        let record = NhmmerFmIndexRecord {
            block_id: 0,
            kind: 0,
            text_start: 0,
            text_len: text.len(),
            text: Arc::from(text.to_vec()),
            packed_text: Arc::from([]),
            mapped_packed_text: None,
            seq_offset: 0,
            seq_count: 2,
            ambig_offset: 0,
            ambig_count: 1,
            overlap_bases: 0,
            fm: FmIndex::build(&text.iter().rev().copied().collect::<Vec<_>>()),
        };
        let seq_meta = vec![
            NhmmerFmSequenceMeta {
                name: "s0".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: 8,
            },
            NhmmerFmSequenceMeta {
                name: "s1".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 1,
                target_start: 1,
                fm_start: 8,
                length: 8,
            },
        ];
        let ambiguities = vec![(5, 6)];

        let watson = fm_convert_range_to_dsq(&record, &ambiguities, 4, 4, false, true).unwrap();
        assert_eq!(&watson[1..=4], &[1, 15, 15, 1]);

        let crick = fm_convert_range_to_dsq(&record, &ambiguities, 0, 4, true, false).unwrap();
        assert_eq!(&crick[1..=4], &[0, 0, 0, 0]);

        let pos = fm_get_original_position(&record, &seq_meta, 4, false, 10).unwrap();
        assert_eq!(
            pos,
            NhmmerFmOriginalPosition {
                segment_id: 1,
                seg_pos: 3,
                crosses_segment: false,
            }
        );

        let crossing = fm_get_original_position(&record, &seq_meta, 4, false, 6).unwrap();
        assert_eq!(crossing.segment_id, 0);
        assert_eq!(crossing.seg_pos, 7);
        assert!(crossing.crosses_segment);
    }

    #[test]
    fn nhmmer_fm_window_from_diag_preserves_original_segment_id() {
        let text = b"AAAACCCCGGGGTTTT";
        let record = NhmmerFmIndexRecord {
            block_id: 0,
            kind: 0,
            text_start: 0,
            text_len: text.len(),
            text: Arc::from(text.to_vec()),
            packed_text: Arc::from([]),
            mapped_packed_text: None,
            seq_offset: 0,
            seq_count: 2,
            ambig_offset: 0,
            ambig_count: 0,
            overlap_bases: 0,
            fm: FmIndex::build(&text.iter().rev().copied().collect::<Vec<_>>()),
        };
        let seq_meta = vec![
            NhmmerFmSequenceMeta {
                name: "s0".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: 8,
            },
            NhmmerFmSequenceMeta {
                name: "s1".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 1,
                target_start: 1,
                fm_start: 8,
                length: 8,
            },
        ];
        let diag = crate::simd::fm_ssv::FmDiag {
            n: 10,
            k: 2,
            length: 3,
            score: 7.0,
            complementarity: crate::simd::fm_ssv::Complementarity::NoComplement,
        };

        let window = fm_window_from_diag(&record, &seq_meta, 1, 8, &diag).unwrap();

        assert_eq!(window.window.n, 3);
        assert_eq!(window.window.length, 3);
        assert_eq!(
            window.window.fm_frame.unwrap(),
            NhmmerCandidateFmFrame {
                fm_n: 10,
                id: 1,
                target_len: 8,
                fm_start: 8,
                fm_bwt_len: record.fm.bwt_len() as i64,
            }
        );
    }

    #[test]
    fn nhmmer_fm_seed_ssv_length_changes_candidate_window_span() {
        let abc = Alphabet::dna();
        let text = b"ACGTTGCAACGATCGTACGAGTCCATGCTAGGATCCGTAACGTTG";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(text.len(), AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'N'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let ch = text[node - 1];
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
            if (16..=30).contains(&node) {
                hmm.consensus.as_mut().unwrap()[node] = ch;
            }
        }

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let base_config = NhmmerFmSeedConfig {
            score_threshold_bits: 999.0,
            consensus_match_req: 0,
            ..NhmmerFmSeedConfig::default()
        };
        let short_windows = fm_seed_candidate_windows_with_config(
            &target_db,
            0,
            &hmm,
            &Bg::new(&abc),
            100,
            0.02,
            false,
            NhmmerFmSeedConfig {
                ssv_length: 16,
                ..base_config
            },
        )
        .unwrap();
        let long_windows = fm_seed_candidate_windows_with_config(
            &target_db,
            0,
            &hmm,
            &Bg::new(&abc),
            100,
            0.02,
            false,
            NhmmerFmSeedConfig {
                ssv_length: text.len() as i32,
                ..base_config
            },
        )
        .unwrap();

        assert_eq!(short_windows.len(), 1);
        assert_eq!(long_windows.len(), 1);
        assert!(
            short_windows[0].length < long_windows[0].length,
            "seed_ssv_length should bound FM seed extension before window creation: short={short_windows:?} long={long_windows:?}"
        );
    }

    #[test]
    fn nhmmer_fm_seed_hits_use_configured_consensus_match_run() {
        let abc = Alphabet::dna();
        let text = b"TTACGTACGTACAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(13, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![
            b' ', b'A', b'C', b'G', b'T', b'A', b'C', b'G', b'T', b'A', b'C', b'G', b'G', b'G',
            b' ',
        ]);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows = fm_seed_candidate_windows_with_config(
            &target_db,
            0,
            &hmm,
            &Bg::new(&abc),
            10,
            0.02,
            false,
            NhmmerFmSeedConfig {
                consensus_match_req: 10,
                ..NhmmerFmSeedConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            windows,
            vec![NhmmerCandidateWindow {
                n: 3,
                length: 10,
                k: 10,
                fm_frame: None,
            }]
        );
    }

    #[test]
    fn nhmmer_fm_model_consensus_trie_reaches_late_capped_seed() {
        let abc = Alphabet::dna();
        let motif = b"CCGTAACGTTAC";
        let text = [b"GG".as_slice(), motif, b"GG".as_slice()].concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(&text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(180, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'A'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for (offset, &ch) in motif.iter().enumerate() {
            hmm.consensus.as_mut().unwrap()[150 + offset] = ch;
        }

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.clone()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 20, false).unwrap();
        assert!(
            windows
                .iter()
                .any(|window| window.n == 3 && window.length == motif.len() && window.k == 161),
            "FM-pruned consensus recursion should reach a late materialized-seed-capped motif: {windows:?}"
        );
    }

    #[test]
    fn nhmmer_fm_model_consensus_trie_augments_materialized_seed_hits() {
        let abc = Alphabet::dna();
        let early_motif = b"CCCCCCCCCCCC";
        let late_motif = b"CCGTAACGTTAC";
        let text = [
            b"GG".as_slice(),
            early_motif,
            b"GG".as_slice(),
            late_motif,
            b"GG".as_slice(),
        ]
        .concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(&text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(180, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'A'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for (offset, &ch) in early_motif.iter().enumerate() {
            hmm.consensus.as_mut().unwrap()[1 + offset] = ch;
        }
        for (offset, &ch) in late_motif.iter().enumerate() {
            hmm.consensus.as_mut().unwrap()[150 + offset] = ch;
        }

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.clone()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 24, false).unwrap();
        assert!(
            windows.iter().any(|window| window.n == 3
                && window.length == early_motif.len()
                && window.k == 12),
            "materialized consensus seed should still create the early window: {windows:?}"
        );
        assert!(
            windows.iter().any(|window| {
                window.n == 17 && window.length == late_motif.len() && window.k == 161
            }),
            "recursive consensus traversal should augment, not wait for an empty materialized result: {windows:?}"
        );
    }

    #[test]
    fn nhmmer_fm_model_consensus_trie_ranks_before_source_cap() {
        let abc = Alphabet::dna();
        let low_motif = b"AAAAAAAAAAAA";
        let high_motif = b"CCGTAACGTTAC";
        let text = [b"GG".as_slice(), low_motif, b"GG".as_slice(), high_motif].concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();

        let mut hmm = Hmm::new(32, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'A'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.24;
            }
        }
        for (offset, &ch) in high_motif.iter().enumerate() {
            let node = 21 + offset;
            hmm.consensus.as_mut().unwrap()[node] = ch;
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let hits = fm_locate_model_consensus_seeds(
            &FmIndex::build(&reversed_text),
            &hmm,
            &Bg::new(&abc),
            false,
            text.len(),
            text.len(),
            1,
            NhmmerFmSeedConfig {
                consensus_match_req: 10,
                ..NhmmerFmSeedConfig::default()
            },
        );
        assert_eq!(hits.len(), 1);
        assert!(
            hits[0].0.model_end >= 30,
            "consensus trie should spend a tight source cap on the strongest target-supported seed first: {hits:?}"
        );
    }

    #[test]
    fn nhmmer_fm_seed_extension_scores_diagonal_flanks() {
        let abc = Alphabet::dna();
        let text = b"TTACGTAA";
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(6, AlphabetType::Dna, abc.k);
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
        }
        for (node, ch) in [
            (1, b'A'),
            (2, b'C'),
            (3, b'G'),
            (4, b'T'),
            (5, b'A'),
            (6, b'C'),
        ] {
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let seed = NhmmerConsensusSeed {
            bases: b"CGT".to_vec(),
            model_end: 4,
        };
        let (start, len, model_end, score_bits) =
            fm_extend_seed_diagonal(&seq, &hmm, &Bg::new(&abc), &seed, 3, 6);
        assert_eq!((start, len, model_end), (2, 5, 5));
        assert!(
            (score_bits - 9.780284).abs() < 1e-5,
            "unexpected extended diagonal score: {score_bits}"
        );
    }

    #[test]
    fn nhmmer_fm_seed_extension_selects_best_bounded_subdiagonal_like_c() {
        let abc = Alphabet::dna();
        let text = b"ACGT";
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
        }
        for (node, ch, p) in [
            (1, b'A', 0.97),
            (2, b'C', 0.01),
            (3, b'G', 0.97),
            (4, b'T', 0.97),
        ] {
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = p;
        }

        let seed = NhmmerConsensusSeed {
            bases: text.to_vec(),
            model_end: 4,
        };
        let (start, len, model_end, score_bits) =
            fm_extend_seed_diagonal(&seq, &hmm, &Bg::new(&abc), &seed, 0, 6);
        assert_eq!(
            (start, len, model_end),
            (2, 2, 4),
            "C FM_extendSeed keeps the highest-scoring clipped sub-diagonal before FM_window_from_diag derives k+length-1"
        );
        assert!(score_bits > 0.0);
    }

    #[test]
    fn nhmmer_fm_seed_window_emission_filters_nonpositive_extended_diagonal() {
        let abc = Alphabet::dna();
        let text = b"ACGT";
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let seq_meta = NhmmerFmSequenceMeta {
            name: "target".to_string(),
            acc: String::new(),
            desc: String::new(),
            target_id: 0,
            target_start: 1,
            fm_start: 0,
            length: text.len(),
        };
        let record = NhmmerFmIndexRecord {
            block_id: 0,
            kind: 0,
            text_start: 0,
            text_len: text.len(),
            text: Arc::from(text.to_vec()),
            packed_text: Arc::from([]),
            mapped_packed_text: None,
            seq_offset: 0,
            seq_count: 1,
            ambig_offset: 0,
            ambig_count: 0,
            overlap_bases: 0,
            fm: FmIndex::build(&text.iter().rev().copied().collect::<Vec<_>>()),
        };
        let seed = NhmmerConsensusSeed {
            bases: text.to_vec(),
            model_end: text.len(),
        };

        let mut low_hmm = Hmm::new(text.len(), AlphabetType::Dna, abc.k);
        low_hmm.name = "query".to_string();
        for node in 1..=low_hmm.m {
            for x in 0..abc.k {
                low_hmm.mat[node][x] = 0.25;
            }
        }

        let bg = Bg::new(&abc);
        let mut windows = Vec::new();
        fm_push_seed_window(
            &mut windows,
            &[],
            &seq_meta,
            &seq,
            &record,
            &low_hmm,
            &bg,
            false,
            &seed,
            0,
            text.len(),
        );
        assert!(
            windows.is_empty(),
            "C FM_extendSeed only sends SSV-passing positive diagonals to FM_window_from_diag: {windows:?}"
        );

        let mut high_hmm = low_hmm;
        for (offset, &ch) in text.iter().enumerate() {
            let node = offset + 1;
            for x in 0..abc.k {
                high_hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[ch as usize] as usize;
            high_hmm.mat[node][code] = 0.97;
        }

        fm_push_seed_window(
            &mut windows,
            &[],
            &seq_meta,
            &seq,
            &record,
            &high_hmm,
            &bg,
            false,
            &seed,
            0,
            text.len(),
        );
        assert_eq!(windows.len(), 1);
        assert_eq!(
            windows[0].window,
            NhmmerCandidateWindow {
                n: 1,
                length: text.len(),
                k: text.len(),
                fm_frame: None,
            }
        );
        assert!(windows[0].score_bits > 0.0);
    }

    #[test]
    fn nhmmer_fm_seed_windows_merge_close_same_diagonal_runs() {
        let abc = Alphabet::dna();
        let text = b"TTACGTAC";
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(6, AlphabetType::Dna, abc.k);
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
        }
        for (node, ch) in [
            (1, b'A'),
            (2, b'C'),
            (3, b'G'),
            (4, b'T'),
            (5, b'A'),
            (6, b'C'),
        ] {
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let windows = fm_merge_seed_windows(
            vec![
                NhmmerScoredCandidateWindow {
                    window: NhmmerCandidateWindow {
                        n: 3,
                        length: 4,
                        k: 4,
                        fm_frame: None,
                    },
                    score_bits: 0.0,
                },
                NhmmerScoredCandidateWindow {
                    window: NhmmerCandidateWindow {
                        n: 5,
                        length: 4,
                        k: 6,
                        fm_frame: None,
                    },
                    score_bits: 0.0,
                },
            ],
            6,
            &seq,
            &hmm,
            &Bg::new(&abc),
        );

        assert_eq!(windows.len(), 1);
        assert_eq!(
            windows[0].window,
            NhmmerCandidateWindow {
                n: 3,
                length: 6,
                k: 6,
                fm_frame: None,
            }
        );
        assert!(
            (windows[0].score_bits - 11.736341).abs() < 1e-5,
            "merged diagonal should be rescored over its full span: {windows:?}"
        );
    }

    #[test]
    fn nhmmer_fm_seed_hits_use_score_threshold_seed_strings() {
        let abc = Alphabet::dna();
        let seed_text = b"ACGTACGTACGTACG";
        let text = b"TTACGTACGTACGTACGAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(seed_text.len(), AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'T'; seed_text.len() + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[seed_text.len() + 1] = b' ';
        for (node, &ch) in seed_text.iter().enumerate() {
            let node = node + 1;
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 15, false).unwrap();
        assert!(
            windows
                .iter()
                .any(|window| window.n == 3 && window.length == seed_text.len() && window.k >= 8),
            "score-threshold seed should create a bounded FM candidate window: {windows:?}"
        );
    }

    #[test]
    fn nhmmer_fm_model_score_trie_reaches_target_pruned_late_model_seed() {
        let abc = Alphabet::dna();
        let motif = b"CCGTAACGTTACGTA";
        let text = [b"GG".as_slice(), motif, b"GG".as_slice()].concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(&text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(290, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'T'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let ch = if (270..270 + motif.len()).contains(&node) {
                motif[node - 270]
            } else {
                b'A'
            };
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.clone()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 20, false).unwrap();
        assert!(
            windows.iter().any(|window| {
                let window_start0 = window.n - 1;
                let window_end0 = window_start0 + window.length;
                window_start0 <= 2 && window_end0 >= 2 + motif.len() && window.k >= 277
            }),
            "FM-pruned model score recursion should reach a late target-supported seed: {windows:?}"
        );
    }

    #[test]
    fn nhmmer_fm_model_score_trie_augments_existing_consensus_windows() {
        let abc = Alphabet::dna();
        let early_motif = b"ACGTACGTACGT";
        let late_motif = b"CCGTAACGTTACGTA";
        let text = [
            b"GG".as_slice(),
            early_motif.as_slice(),
            b"GG".as_slice(),
            late_motif.as_slice(),
            b"GG".as_slice(),
        ]
        .concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(&text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(300, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'T'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[b'A' as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }
        for (offset, &ch) in early_motif.iter().enumerate() {
            let node = 1 + offset;
            hmm.consensus.as_mut().unwrap()[node] = ch;
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }
        for (offset, &ch) in late_motif.iter().enumerate() {
            let node = 280 + offset;
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.clone()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 20, false).unwrap();
        assert!(
            windows.iter().any(|window| window.n == 3
                && window.length >= early_motif.len()
                && window.k <= 20),
            "consensus tier should still create the early FM window: {windows:?}"
        );
        assert!(
            windows.iter().any(|window| {
                let window_start0 = window.n - 1;
                let window_end0 = window_start0 + window.length;
                window_start0 <= 16 && window_end0 >= 16 + late_motif.len() && window.k >= 294
            }),
            "normal score-trie tier should add the late score-only FM window without waiting for empty earlier tiers: {windows:?}"
        );
    }

    #[test]
    fn nhmmer_fm_model_score_trie_ranks_starts_before_source_cap() {
        let abc = Alphabet::dna();
        let weak_motif = b"ACGTACGTACGTACG";
        let strong_motif = b"CCGTAACGTTACGTA";
        let text = [
            b"GG".as_slice(),
            weak_motif,
            b"GG".as_slice(),
            strong_motif,
            b"GG".as_slice(),
        ]
        .concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();

        let mut hmm = Hmm::new(45, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'A'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.25;
            }
        }
        for (offset, &ch) in weak_motif.iter().enumerate() {
            let node = 1 + offset;
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.75;
        }
        for (offset, &ch) in strong_motif.iter().enumerate() {
            let node = 25 + offset;
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let hits = fm_locate_model_score_seeds(
            &FmIndex::build(&reversed_text),
            &hmm,
            &Bg::new(&abc),
            false,
            text.len(),
            text.len(),
            1,
        );
        assert_eq!(hits.len(), 1);
        assert!(
            hits[0].0.model_end >= 32,
            "tight score-trie source cap should prefer the stronger late seed: {hits:?}"
        );
    }

    #[test]
    fn nhmmer_fm_final_windows_keep_more_than_4096_plausible_seed_windows() {
        let abc = Alphabet::dna();
        let window_count = NHMMER_FM_WINDOW_LIMIT_REGRESSION_SIZE + 2;
        let text = vec![b'A'; window_count];
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(&text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(1, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b' ']);
        let bg = Bg::new(&abc);

        let scored_windows: Vec<NhmmerScoredCandidateWindow> = (0..window_count)
            .map(|idx| NhmmerScoredCandidateWindow {
                window: NhmmerCandidateWindow {
                    n: idx + 1,
                    length: 1,
                    k: 1,
                    fm_frame: None,
                },
                score_bits: (window_count - idx) as f32,
            })
            .collect();

        let windows = fm_finalize_seed_windows(scored_windows, 1, &seq, &hmm, &bg, false).unwrap();
        assert_eq!(windows.len(), window_count);
        assert_eq!(windows.first().unwrap().n, 1);
        assert_eq!(windows.last().unwrap().n, window_count);
        assert!(
            windows
                .iter()
                .any(|window| window.n == NHMMER_FM_WINDOW_LIMIT_REGRESSION_SIZE + 1),
            "late plausible FM seed windows must not be dropped before long-target scanning"
        );
    }

    #[test]
    fn nhmmer_fm_consensus_trie_ranks_short_suffix_starts_before_source_cap() {
        let abc = Alphabet::dna();
        let bg = Bg::new(&abc);
        let early_seed = b"ACGTACGTAC";
        let late_seed = b"CCGTAACGTT";
        let consensus = [early_seed.as_slice(), b"A".as_slice(), late_seed.as_slice()].concat();
        let text = [
            early_seed.as_slice(),
            b"GG".as_slice(),
            late_seed.as_slice(),
        ]
        .concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();

        let mut hmm = Hmm::new(consensus.len(), AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' '; hmm.m + 2]);
        for (offset, &ch) in consensus.iter().enumerate() {
            hmm.consensus.as_mut().unwrap()[offset + 1] = ch;
        }
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[consensus[node - 1] as usize] as usize;
            hmm.mat[node][code] = if node <= early_seed.len() { 0.35 } else { 0.97 };
        }

        let hits = fm_locate_model_consensus_seeds(
            &FmIndex::build(&reversed_text),
            &hmm,
            &bg,
            false,
            text.len(),
            text.len(),
            1,
            NhmmerFmSeedConfig {
                consensus_match_req: 10,
                ..NhmmerFmSeedConfig::default()
            },
        );

        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].0.model_end,
            consensus.len(),
            "tight consensus-trie source cap should rank the high-scoring 10-mer suffix before an earlier weaker seed: {hits:?}"
        );
        assert_eq!(hits[0].0.bases, late_seed);
    }

    #[test]
    fn nhmmer_fm_model_score_reverse_trie_locates_target_supported_seed() {
        let abc = Alphabet::dna();
        let motif = b"CCGTAACGTTACGTA";
        let text = [b"GG".as_slice(), motif, b"TT".as_slice()].concat();
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();

        let mut hmm = Hmm::new(motif.len(), AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b'A'; hmm.m + 2]);
        hmm.consensus.as_mut().unwrap()[0] = b' ';
        hmm.consensus.as_mut().unwrap()[hmm.m + 1] = b' ';
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[motif[node - 1] as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let bg = Bg::new(&abc);
        let (abc, max_depth, lod_bits, _best_suffix, best_prefix, consensus_codes) =
            nhmmer_fm_lod_tables(&hmm, &bg, NhmmerFmSeedConfig::default()).unwrap();
        let fm = FmIndex::build(&reversed_text);
        let mut hits = Vec::new();
        let mut current_rev = Vec::new();
        fm_model_score_seed_reverse_dfs(
            &fm,
            hmm.m,
            hmm.m,
            max_depth,
            false,
            &mut current_rev,
            &lod_bits,
            &best_prefix,
            &consensus_codes,
            &abc,
            &mut hits,
            64,
            NhmmerFmScoreState::new(),
            NhmmerFmSeedConfig::default(),
        );

        assert!(
            hits.iter().any(|(seed, fm_pos)| {
                seed.model_end == motif.len()
                    && seed.bases == motif
                    && *fm_pos == text.len() - 2 - motif.len()
            }),
            "reverse model-direction score trie should locate the full target-supported seed: {hits:?}"
        );
    }

    #[test]
    fn nhmmer_fm_reverse_score_trie_prefix_interval_matches_seed_orientation() {
        let text = b"TTACGTAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let fm = FmIndex::build(&reversed_text);

        let full_seed_interval = fm_interval_for_model_seed(&fm, b"ACGT", false).unwrap();
        let reverse_prefix_interval =
            fm_interval_for_reverse_model_prefix(&fm, b"TGCA", false).unwrap();
        let mut full_positions = fm.locate_interval(full_seed_interval);
        let mut reverse_prefix_positions = fm.locate_interval(reverse_prefix_interval);
        full_positions.sort();
        reverse_prefix_positions.sort();
        assert_eq!(reverse_prefix_positions, full_positions);

        assert!(
            fm_interval_for_reverse_model_prefix(&fm, b"TC", false).is_none(),
            "reverse score recursion should prune a target-absent suffix before deeper model traversal"
        );
    }

    #[test]
    fn nhmmer_score_threshold_seed_strings_include_reverse_model_direction() {
        let abc = Alphabet::dna();
        let motif = b"CCGTAACGTTACGTA";
        let mut hmm = Hmm::new(motif.len(), AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[motif[node - 1] as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let bg = Bg::new(&abc);
        let (abc, max_depth, lod_bits, _best_suffix, best_prefix, consensus_codes) =
            nhmmer_fm_lod_tables(&hmm, &bg, NhmmerFmSeedConfig::default()).unwrap();
        let mut seeds = Vec::new();
        let mut current_rev = Vec::new();
        nhmmer_score_seed_reverse_dfs(
            hmm.m,
            hmm.m,
            max_depth,
            &mut current_rev,
            &lod_bits,
            &best_prefix,
            &consensus_codes,
            &abc,
            &mut seeds,
            NHMMER_FM_SCORE_SEED_LIMIT,
            NhmmerFmScoreState::new(),
            NhmmerFmSeedConfig::default(),
        );

        assert!(
            seeds
                .iter()
                .any(|seed| seed.model_end == motif.len() && seed.bases == motif),
            "materialized reverse model-direction score seeds should include the full motif: {seeds:?}"
        );
    }

    #[test]
    fn nhmmer_fm_score_trie_prunes_nonpositive_prefixes_like_c() {
        let abc = Alphabet::dna();
        let motif = b"ACCGTAACGTTACGT";
        let mut hmm = Hmm::new(motif.len(), AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        for x in 0..abc.k {
            hmm.mat[1][x] = 0.25;
        }
        for (offset, &ch) in motif[1..].iter().enumerate() {
            let node = offset + 2;
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let bg = Bg::new(&abc);
        let (abc, max_depth, lod_bits, best_suffix, _best_prefix, consensus_codes) =
            nhmmer_fm_lod_tables(&hmm, &bg, NhmmerFmSeedConfig::default()).unwrap();

        let mut materialized = Vec::new();
        let mut current = Vec::new();
        nhmmer_score_seed_dfs(
            1,
            1,
            max_depth,
            &mut current,
            &lod_bits,
            &best_suffix,
            &consensus_codes,
            &abc,
            &mut materialized,
            NHMMER_FM_SCORE_SEED_LIMIT,
            NhmmerFmScoreState::new(),
            NhmmerFmSeedConfig::default(),
        );
        assert!(
            materialized.is_empty(),
            "C FM_Recurse prunes branches whose accumulated score is <= 0: {materialized:?}"
        );

        let text = motif;
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let fm = FmIndex::build(&reversed_text);
        let mut located = Vec::new();
        let mut current = Vec::new();
        fm_model_score_seed_dfs(
            &fm,
            1,
            1,
            max_depth,
            fm.root_interval(),
            false,
            &mut current,
            &lod_bits,
            &best_suffix,
            &consensus_codes,
            &abc,
            &mut located,
            NHMMER_FM_SCORE_SEED_LIMIT,
            NhmmerFmScoreState::new(),
            NhmmerFmSeedConfig::default(),
        );
        assert!(
            located.is_empty(),
            "FM-backed score recursion should apply the same nonpositive-score pruning: {located:?}"
        );
    }

    #[test]
    fn nhmmer_fm_score_trie_prunes_low_density_unless_consensus_supported() {
        let abc = Alphabet::dna();
        let motif = b"ACGTAACGTTACGTA";

        let mut low_density_hmm = Hmm::new(motif.len(), AlphabetType::Dna, abc.k);
        low_density_hmm.name = "query".to_string();
        low_density_hmm.consensus = Some(vec![b'T'; low_density_hmm.m + 2]);
        low_density_hmm.consensus.as_mut().unwrap()[0] = b' ';
        low_density_hmm.consensus.as_mut().unwrap()[low_density_hmm.m + 1] = b' ';
        for (offset, &ch) in motif.iter().enumerate() {
            let node = offset + 1;
            for x in 0..abc.k {
                low_density_hmm.mat[node][x] = 0.01;
            }
            let code = abc.inmap[ch as usize] as usize;
            low_density_hmm.mat[node][code] = if node <= 5 { 0.36 } else { 0.97 };
        }

        let bg = Bg::new(&abc);
        let (abc, max_depth, lod_bits, best_suffix, _best_prefix, consensus_codes) =
            nhmmer_fm_lod_tables(&low_density_hmm, &bg, NhmmerFmSeedConfig::default()).unwrap();
        let reversed_text: Vec<u8> = motif.iter().rev().copied().collect();
        let fm = FmIndex::build(&reversed_text);

        let mut materialized = Vec::new();
        let mut current = Vec::new();
        nhmmer_score_seed_dfs(
            1,
            1,
            max_depth,
            &mut current,
            &lod_bits,
            &best_suffix,
            &consensus_codes,
            &abc,
            &mut materialized,
            NHMMER_FM_SCORE_SEED_LIMIT,
            NhmmerFmScoreState::new(),
            NhmmerFmSeedConfig::default(),
        );
        assert!(
            materialized.is_empty(),
            "C FM_Recurse prunes non-consensus branches whose score density falls too low: {materialized:?}"
        );

        let mut located = Vec::new();
        let mut current = Vec::new();
        fm_model_score_seed_dfs(
            &fm,
            1,
            1,
            max_depth,
            fm.root_interval(),
            false,
            &mut current,
            &lod_bits,
            &best_suffix,
            &consensus_codes,
            &abc,
            &mut located,
            NHMMER_FM_SCORE_SEED_LIMIT,
            NhmmerFmScoreState::new(),
            NhmmerFmSeedConfig::default(),
        );
        assert!(
            located.is_empty(),
            "FM-backed recursion should apply the same C score-density prune: {located:?}"
        );

        let mut consensus_hmm = low_density_hmm;
        consensus_hmm.consensus = Some(vec![b' '; consensus_hmm.m + 2]);
        for (offset, &ch) in motif.iter().enumerate() {
            consensus_hmm.consensus.as_mut().unwrap()[offset + 1] = ch;
        }
        let (abc, max_depth, lod_bits, best_suffix, _best_prefix, consensus_codes) =
            nhmmer_fm_lod_tables(&consensus_hmm, &bg, NhmmerFmSeedConfig::default()).unwrap();
        let mut located = Vec::new();
        let mut current = Vec::new();
        fm_model_score_seed_dfs(
            &fm,
            1,
            1,
            max_depth,
            fm.root_interval(),
            false,
            &mut current,
            &lod_bits,
            &best_suffix,
            &consensus_codes,
            &abc,
            &mut located,
            NHMMER_FM_SCORE_SEED_LIMIT,
            NhmmerFmScoreState::new(),
            NhmmerFmSeedConfig::default(),
        );
        assert!(
            located
                .iter()
                .any(|(seed, _)| seed.model_end == motif.len() && seed.bases == motif),
            "a continuous consensus-supported path should bypass the C density prune and remain extendable: {located:?}"
        );
    }

    #[test]
    fn nhmmer_fm_seed_queries_share_intervals_and_prune_missing_branches() {
        let text = b"ACGTACGTAAAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let fm = FmIndex::build(&reversed_text);
        let seed_a = NhmmerConsensusSeed {
            bases: b"ACGT".to_vec(),
            model_end: 4,
        };
        let seed_b = NhmmerConsensusSeed {
            bases: b"TCGT".to_vec(),
            model_end: 4,
        };
        let seed_c = NhmmerConsensusSeed {
            bases: b"AAAA".to_vec(),
            model_end: 4,
        };
        let seeds = vec![seed_a, seed_b, seed_c];
        let abc = Alphabet::dna();
        let hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        let bg = Bg::new(&abc);
        let record = NhmmerFmIndexRecord {
            block_id: 0,
            kind: 0,
            text_start: 0,
            text_len: 12,
            text: Arc::from(b"ACGTACGTACGT".to_vec()),
            packed_text: Arc::from([]),
            mapped_packed_text: None,
            seq_offset: 0,
            seq_count: 1,
            ambig_offset: 0,
            ambig_count: 0,
            overlap_bases: 0,
            fm,
        };
        let queries = fm_seed_queries_for_record(&seeds, &record, 12, false, &hmm, &bg);
        let mut located: Vec<(Vec<u8>, usize)> =
            fm_locate_seed_queries(&record.fm, &queries, usize::MAX)
                .into_iter()
                .map(|(seed, pos)| (seed.bases.clone(), pos))
                .collect();
        located.sort();

        assert_eq!(
            located,
            vec![
                (b"AAAA".to_vec(), 0),
                (b"ACGT".to_vec(), 4),
                (b"ACGT".to_vec(), 8)
            ]
        );
    }

    #[test]
    fn nhmmer_fm_seed_queries_rank_identical_terminal_seeds_before_source_cap() {
        let text = b"ACGTACGT";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let fm = FmIndex::build(&reversed_text);
        let abc = Alphabet::dna();
        let bg = Bg::new(&abc);
        let mut hmm = Hmm::new(8, AlphabetType::Dna, abc.k);
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.24;
            }
        }
        for (node, ch, p) in [
            (1, b'A', 0.35),
            (2, b'C', 0.35),
            (3, b'G', 0.35),
            (4, b'T', 0.35),
            (5, b'A', 0.97),
            (6, b'C', 0.97),
            (7, b'G', 0.97),
            (8, b'T', 0.97),
        ] {
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = p;
        }

        let low_seed = NhmmerConsensusSeed {
            bases: b"ACGT".to_vec(),
            model_end: 4,
        };
        let high_seed = NhmmerConsensusSeed {
            bases: b"ACGT".to_vec(),
            model_end: 8,
        };
        let record = NhmmerFmIndexRecord {
            block_id: 0,
            kind: 0,
            text_start: 0,
            text_len: text.len(),
            text: Arc::from(text.to_vec()),
            packed_text: Arc::from([]),
            mapped_packed_text: None,
            seq_offset: 0,
            seq_count: 1,
            ambig_offset: 0,
            ambig_count: 0,
            overlap_bases: 0,
            fm,
        };
        let seeds = vec![low_seed, high_seed];
        let queries = fm_seed_queries_for_record(&seeds, &record, text.len(), false, &hmm, &bg);

        let located = fm_locate_seed_queries(&record.fm, &queries, 1);
        assert_eq!(located.len(), 1);
        assert_eq!(
            located[0].0.model_end, 8,
            "tight FM source cap should prefer the higher-scoring model coordinate"
        );
    }

    #[test]
    fn nhmmer_fm_seed_hits_skip_ambiguous_spans() {
        let abc = Alphabet::dna();
        let text = b"TTACGTACAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: vec![(3, 4)],
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 0,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 1,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        assert!(fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 6, false).is_none());
    }

    #[test]
    fn nhmmer_fm_seed_hits_include_block_text_start() {
        let abc = Alphabet::dna();
        let text = b"TTACGTACAA";
        let block_text = &text[2..];
        let reversed_block_text: Vec<u8> = block_text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 1,
                kind: 0,
                text_start: 2,
                text_len: block_text.len(),
                text: Arc::from(block_text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_block_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 6, false).unwrap();
        assert_eq!(
            windows,
            vec![NhmmerCandidateWindow {
                n: 1,
                length: 4,
                k: 4,
                fm_frame: None,
            }]
        );
    }

    #[test]
    fn nhmmer_fm_seed_hits_use_block_local_ambiguity_coordinates() {
        let abc = Alphabet::dna();
        let text = b"TTACGTACAA";
        let block_text = &text[2..];
        let reversed_block_text: Vec<u8> = block_text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(block_text);
        seq.n = block_text.len();
        seq.l = block_text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: block_text.len(),
            }],
            fm_ambiguities: vec![(1, 2)],
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 1,
                kind: 0,
                text_start: 2,
                text_len: block_text.len(),
                text: Arc::from(block_text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 1,
                overlap_bases: 0,
                fm: FmIndex::build(&reversed_block_text),
            }],
        };

        assert!(fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 6, false).is_none());
    }

    #[test]
    fn nhmmer_fm_seed_hits_skip_wholly_overlapped_block_prefix() {
        let abc = Alphabet::dna();
        let text = b"ACGTACAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 1,
                kind: 0,
                text_start: 7,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 4,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        assert!(fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 6, false).is_none());
    }

    #[test]
    fn nhmmer_fm_seed_hits_keep_boundary_spanning_overlap_hits() {
        let abc = Alphabet::dna();
        let text = b"TACGTCAA";
        let reversed_text: Vec<u8> = text.iter().rev().copied().collect();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 1,
                kind: 0,
                text_start: 7,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 2,
                fm: FmIndex::build(&reversed_text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 6, false).unwrap();
        assert_eq!(
            windows,
            vec![NhmmerCandidateWindow {
                n: 2,
                length: 4,
                k: 4,
                fm_frame: None,
            }]
        );
    }

    #[test]
    fn nhmmer_fm_reverse_seed_hits_create_crick_candidate_windows() {
        let abc = Alphabet::dna();
        let text = b"AACCTTAC";
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(3, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'A', b'G', b' ']);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records: vec![NhmmerFmIndexRecord {
                block_id: 0,
                kind: 1,
                text_start: 0,
                text_len: text.len(),
                text: Arc::from(text.to_vec()),
                packed_text: Arc::from([]),
                mapped_packed_text: None,
                seq_offset: 0,
                seq_count: 1,
                ambig_offset: 0,
                ambig_count: 0,
                overlap_bases: 0,
                fm: FmIndex::build(text),
            }],
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 5, true).unwrap();
        assert_eq!(
            windows,
            vec![NhmmerCandidateWindow {
                n: 3,
                length: 3,
                k: 3,
                fm_frame: None,
            }]
        );
        assert!(fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 5, false).is_none());
    }

    #[test]
    fn nhmmer_raw_c_stream_records_create_seed_indexes() {
        let abc = Alphabet::dna();
        let text = b"TTACGTACAA";
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);

        let mut reversed_text = text.to_vec();
        reversed_text.reverse();
        let mut records_by_block = vec![test_raw_fm_record_with_target_text(
            &reversed_text,
            text,
            4,
            8,
        )];
        let mut reverse_records_by_block = vec![Some(test_raw_fm_record(text, 4, 8))];
        let (fm_index_records, _) = build_raw_c_stream_fm_index_records(
            &mut records_by_block,
            &mut reverse_records_by_block,
            false,
            None,
        )
        .unwrap();
        assert_eq!(fm_index_records.len(), 2);
        assert_eq!(fm_index_records[0].kind, 0);
        assert_eq!(fm_index_records[1].kind, 1);

        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records,
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 6, false).unwrap();
        assert_eq!(
            windows,
            vec![NhmmerCandidateWindow {
                n: 3,
                length: 4,
                k: 4,
                fm_frame: None,
            }]
        );
    }

    #[test]
    fn nhmmer_raw_c_stream_reverse_record_creates_crick_seed_windows() {
        let abc = Alphabet::dna();
        let text = b"AACCTTAC";
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(text);
        seq.n = text.len();
        seq.l = text.len();

        let mut hmm = Hmm::new(3, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'A', b'G', b' ']);

        let mut reversed_text = text.to_vec();
        reversed_text.reverse();
        let mut records_by_block = vec![test_raw_fm_record_with_target_text(
            &reversed_text,
            text,
            4,
            8,
        )];
        let mut reverse_records_by_block = vec![Some(test_raw_fm_record(text, 4, 8))];
        let (fm_index_records, _) = build_raw_c_stream_fm_index_records(
            &mut records_by_block,
            &mut reverse_records_by_block,
            false,
            None,
        )
        .unwrap();
        let target_db = NhmmerTargetDb {
            fm_totals: None,
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
                target_id: 0,
                target_start: 1,
                fm_start: 0,
                length: text.len(),
            }],
            fm_ambiguities: Vec::new(),
            fm_index_records,
        };

        let windows =
            fm_seed_candidate_windows(&target_db, 0, &hmm, &Bg::new(&abc), 5, true).unwrap();
        assert_eq!(
            windows,
            vec![NhmmerCandidateWindow {
                n: 3,
                length: 3,
                k: 3,
                fm_frame: None,
            }]
        );
    }

    #[test]
    fn nhmmer_reverse_complements_dna_seed() {
        assert_eq!(reverse_complement_dna_seed(b"AAGT"), b"ACTT");
    }

    #[test]
    fn nhmmer_threshold_config_preserves_model_cutoff_thresholds() {
        let mut outer = Pipeline::new();
        outer.use_bit_cutoffs = hmmer_pure_rs::pipeline::BitCutoff::GA;
        outer.by_e = false;
        outer.dom_by_e = false;
        outer.inc_by_e = false;
        outer.incdom_by_e = false;
        outer.t = Some(10.0);
        outer.dom_t = Some(8.0);
        outer.inc_t = Some(10.0);
        outer.inc_dom_t = Some(8.0);

        let mut window = Pipeline::new();
        NhmmerThresholdConfig::from_pipeline(&outer).apply_to(&mut window);

        assert_eq!(
            window.use_bit_cutoffs,
            hmmer_pure_rs::pipeline::BitCutoff::GA
        );
        assert!(!window.by_e);
        assert!(!window.dom_by_e);
        assert!(!window.inc_by_e);
        assert!(!window.incdom_by_e);
        assert_eq!(window.t, Some(10.0));
        assert_eq!(window.dom_t, Some(8.0));
        assert_eq!(window.inc_t, Some(10.0));
        assert_eq!(window.inc_dom_t, Some(8.0));
    }

    fn test_longtarget_domain(reported: bool, included: bool) -> hmmer_pure_rs::tophits::Domain {
        hmmer_pure_rs::tophits::Domain {
            iali: 1,
            jali: 8,
            ienv: 1,
            jenv: 8,
            bitscore: 10.0,
            lnp: -10.0,
            dombias: 1.0,
            oasc: 0.0,
            envsc: 0.0,
            domcorrection: 0.0,
            is_reported: reported,
            is_included: included,
            ad: None,
        }
    }

    #[test]
    fn nhmmer_longtarget_split_keeps_hit_and_domain_cutoff_flags_independent() {
        use hmmer_pure_rs::tophits::{Hit, P7_IS_DROPPED, P7_IS_INCLUDED, P7_IS_REPORTED};

        let mut sq = Sequence::new();
        sq.name = "target".to_string();
        sq.n = 100;
        sq.l = 100;

        let src_hit = Hit {
            name: "target".to_string(),
            acc: String::new(),
            desc: String::new(),
            n: 80,
            sortkey: -1.0,
            score: 20.0,
            bias: 0.0,
            pre_score: 20.0,
            sum_score: 20.0,
            lnp: -20.0,
            pre_lnp: -20.0,
            sum_lnp: -20.0,
            nexpected: 2.0,
            nregions: 1,
            nclustered: 1,
            noverlaps: 0,
            nenvelopes: 2,
            ndom: 2,
            nreported: 1,
            nincluded: 1,
            dcl: Vec::new(),
            flags: P7_IS_REPORTED | P7_IS_INCLUDED,
            seqidx: 7,
            subseq_start: 0,
        };
        let mut cutoff_config = NhmmerThresholdConfig::from_pipeline(&Pipeline::new());
        cutoff_config.use_bit_cutoffs = hmmer_pure_rs::pipeline::BitCutoff::GA;
        cutoff_config.t = Some(10.0);
        cutoff_config.inc_t = Some(10.0);

        let failed_domain_hit = longtarget_domain_hit(
            &sq,
            &src_hit,
            test_longtarget_domain(false, false),
            cutoff_config,
        );

        assert!(failed_domain_hit.flags & P7_IS_REPORTED != 0);
        assert!(failed_domain_hit.flags & P7_IS_INCLUDED != 0);
        assert_eq!(failed_domain_hit.flags & P7_IS_DROPPED, 0);
        assert_eq!(failed_domain_hit.nreported, 0);
        assert_eq!(failed_domain_hit.nincluded, 0);

        let included_domain_hit = longtarget_domain_hit(
            &sq,
            &src_hit,
            test_longtarget_domain(true, true),
            cutoff_config,
        );

        assert!(included_domain_hit.flags & P7_IS_REPORTED != 0);
        assert!(included_domain_hit.flags & P7_IS_INCLUDED != 0);
        assert_eq!(included_domain_hit.flags & P7_IS_DROPPED, 0);
        assert_eq!(included_domain_hit.nreported, 1);
        assert_eq!(included_domain_hit.nincluded, 1);

        cutoff_config.t = Some(11.0);
        cutoff_config.inc_t = Some(11.0);
        let target_cutoff_failed_hit = longtarget_domain_hit(
            &sq,
            &src_hit,
            test_longtarget_domain(true, true),
            cutoff_config,
        );
        assert_eq!(target_cutoff_failed_hit.flags & P7_IS_REPORTED, 0);
        assert_eq!(target_cutoff_failed_hit.flags & P7_IS_INCLUDED, 0);
        assert!(target_cutoff_failed_hit.flags & P7_IS_DROPPED != 0);
        assert_eq!(target_cutoff_failed_hit.nreported, 1);
        assert_eq!(target_cutoff_failed_hit.nincluded, 1);
    }

    #[test]
    fn nhmmer_fm_empty_window_list_does_not_fallback_to_full_sequence_scan() {
        let abc = Alphabet::dna();
        let mut seq = Sequence::new();
        seq.name = "target".to_string();
        seq.dsq = abc.digitize(b"ACGTACGTACGT");
        seq.n = 12;
        seq.l = 12;

        let mut hmm = Hmm::new(4, AlphabetType::Dna, abc.k);
        hmm.name = "query".to_string();
        hmm.consensus = Some(vec![b' ', b'A', b'C', b'G', b'T', b' ']);
        for node in 1..=hmm.m {
            for x in 0..abc.k {
                hmm.mat[node][x] = 0.01;
            }
            let ch = hmm.consensus.as_ref().unwrap()[node];
            let code = abc.inmap[ch as usize] as usize;
            hmm.mat[node][code] = 0.97;
        }

        let mut bg = Bg::new(&abc);
        bg.set_filter(hmm.m, &hmm.compo);
        let mut gm = Profile::new(hmm.m, &abc);
        profile::profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL).unwrap();
        let om = OProfile::convert_unchecked(&gm);
        let cfg = LongTargetConfig {
            max_length: 20,
            f1: 0.02,
            f2: 0.003,
            f3: 0.00003,
            do_max: false,
            nobias: false,
            nonull2: false,
            check_candidate_cutoff: false,
            seed: 42,
            bias_windows: NhmmerBiasWindowLengths::default(),
            thresholds: NhmmerThresholdConfig::from_pipeline(&Pipeline::new()),
        };
        let model = LongTargetModel {
            hmm: &hmm,
            gm: &gm,
            om: &om,
            bg: &bg,
            score_data: None,
        };
        let counters = LongTargetCounters::default();

        let hits =
            p7_pipeline_longtarget(&seq, &model, &cfg, false, &counters, Some(&[]), None, None)
                .unwrap();

        assert!(
            hits.is_empty(),
            "an explicit empty FM window list should not trigger reconstructed full-sequence scanning"
        );
    }

    #[test]
    fn nhmmer_longtarget_dispatch_fails_loudly_without_sse2_acceleration() {
        let err = ensure_nhmmer_longtarget_accel_available_with(false).unwrap_err();

        assert!(err.contains("x86_64 (SSE2) or aarch64 (NEON)"));
    }
}
