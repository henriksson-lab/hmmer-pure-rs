//! Pure Rust hmmsearch — uses generic DP algorithms.
//! Progressively replacing C hmmsearch functionality.

#![allow(clippy::if_same_then_else, clippy::too_many_arguments)]

use crate::report::*;
use crate::subcmd::{GivenOptions, HEADER_RULE};
use hmmer_pure_rs::output::{fmt_fixed0, fmt_g};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use clap::Parser;

use hmmer_pure_rs::alphabet::Alphabet;
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::pipeline::{ModelCutoff, PipelineOptions, Threshold};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::{self, Sequence, SequenceFormat};
use hmmer_pure_rs::{SearchOptions, Searcher};

const TARGET_BATCH_SIZE: usize = 4096;

/// C's option table order (hmmsearch.c `options[]`), for the spoofed command
/// line of the tabular output's "# Option settings:" line.
const C_OPTION_ORDER: &[&str] = &[
    "-h",
    "-o",
    "-A",
    "--tblout",
    "--domtblout",
    "--pfamtblout",
    "--acc",
    "--noali",
    "--notextw",
    "--textw",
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
    "--nonull2",
    "-Z",
    "--domZ",
    "--seed",
    "--tformat",
    "--cpu",
    "--stall",
    "--mpi",
    "--restrictdb_stkey",
    "--restrictdb_n",
    "--ssifile",
];

#[derive(Parser)]
#[command(
    name = "hmmsearch",
    about = "Search profile(s) against a sequence database"
)]
struct Args {
    /// HMM file
    hmmfile: PathBuf,
    /// Sequence database (FASTA format)
    seqdb: PathBuf,

    // --- Output options ---
    /// Direct output to file, not stdout
    #[arg(short = 'o')]
    outfile: Option<PathBuf>,

    /// Save per-sequence hits to tabular file
    #[arg(long = "tblout")]
    tblout: Option<PathBuf>,

    /// Save per-domain hits to tabular file
    #[arg(long = "domtblout")]
    domtblout: Option<PathBuf>,

    /// Don't output alignments
    #[arg(long = "noali")]
    noali: bool,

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

    // --- Inclusion thresholds ---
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

    // --- Model-specific cutoffs ---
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

    // --- Acceleration heuristics ---
    /// Skip all filters (run everything through Forward)
    #[arg(long = "max", conflicts_with_all = ["f1", "f2", "f3", "nobias"])]
    max: bool,

    /// MSV threshold
    #[arg(long = "F1", default_value = "0.02", allow_hyphen_values = true)]
    f1: f64,

    /// Viterbi threshold
    #[arg(long = "F2", default_value = "0.001", allow_hyphen_values = true)]
    f2: f64,

    /// Forward threshold
    #[arg(long = "F3", default_value = "1e-5", allow_hyphen_values = true)]
    f3: f64,

    /// Turn off composition bias filter
    #[arg(long = "nobias")]
    nobias: bool,

    // --- Other expert options ---
    /// Turn off biased composition score corrections
    #[arg(long = "nonull2")]
    nonull2: bool,

    /// Set number of comparisons for E-value calculation
    #[arg(short = 'Z', value_parser = parse_positive_f64)]
    z_value: Option<f64>,

    /// Set number of significant seqs for domain E-value calculation
    #[arg(long = "domZ", value_parser = parse_positive_f64)]
    domz_value: Option<f64>,

    /// Set RNG seed (0: one-time arbitrary seed)
    #[arg(long = "seed", default_value = "42")]
    seed: u32,

    /// Number of CPU threads
    #[arg(long = "cpu", value_parser = crate::subcmd::parse_cpu, allow_negative_numbers = true, default_value = "2")]
    cpu: usize,

    /// Start restricted target search at this sequence key
    #[arg(long = "restrictdb_stkey", hide = true)]
    restrictdb_stkey: Option<String>,

    /// Search only this many target sequences from the restricted start
    #[arg(long = "restrictdb_n", value_parser = parse_restricted_count, allow_negative_numbers = true, hide = true)]
    restrictdb_n: Option<i32>,

    /// SSI index file for C-compatible restricted database options
    #[arg(long = "ssifile", hide = true)]
    ssifile: Option<PathBuf>,

    // --- Output formatting ---
    /// Prefer accessions over names in output
    #[arg(long = "acc")]
    show_acc: bool,

    /// Unlimit ASCII text output line width
    #[arg(long = "notextw", conflicts_with = "textw")]
    notextw: bool,

    /// Set max width of ASCII text output lines
    #[arg(long = "textw", default_value = "120", value_parser = parse_textw)]
    textw: usize,

    /// Save table of hits in Pfam format
    #[arg(long = "pfamtblout")]
    pfamtblout: Option<PathBuf>,

    /// Save multiple alignment of all hits to file
    #[arg(short = 'A')]
    ali_outfile: Option<PathBuf>,

    /// Assert target sequence file format (currently FASTA only)
    #[arg(long = "tformat")]
    tformat: Option<String>,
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

pub(crate) fn parse_restricted_count(s: &str) -> Result<i32, String> {
    let count = s.parse::<i32>().map_err(|error| error.to_string())?;
    if count == -1 || count >= 1 {
        Ok(count)
    } else {
        Err("sequence count must be -1 or at least 1".into())
    }
}

/// Pipeline options from the hmmsearch command line (C: the `go` options read
/// by `p7_pipeline_Create`).
fn pipeline_options(args: &Args) -> PipelineOptions {
    let threshold = |bits: Option<f64>, evalue: f64| match bits {
        Some(t) => Threshold::Bits(t),
        None => Threshold::Evalue(evalue),
    };
    let mut opts = PipelineOptions::hmmsearch();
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
    opts.alignment_display = !args.noali || args.ali_outfile.is_some();
    opts
}

/// Entry point for `hmmsearch`: search profile(s) against a sequence database.
///
/// Equivalent to the C `main` + `serial_master` + `output_header` in
/// `hmmer/src/hmmsearch.c`. Parses CLI args, reads HMM(s), initializes the
/// pipeline (filter thresholds, reporting/inclusion thresholds, model-specific
/// cutoffs, Z/domZ overrides), iterates target sequences (serial when
/// `--cpu` is 0 or 1, otherwise rayon-parallel over a target batch), thresholds
/// and emits the standard hmmsearch text report plus optional --tblout,
/// --domtblout, --pfamtblout, and -A (Stockholm) outputs.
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
    if args.hmmfile.as_path() == Path::new("-") && args.seqdb.as_path() == Path::new("-") {
        crate::subcmd::exit_with_cli_usage(
            "hmmsearch",
            &raw_args[0],
            "Either <hmmfile> or <seqdb> may be '-' (to read from stdin), but not both.",
        );
    }
    let given = GivenOptions::new(&<Args as clap::CommandFactory>::command(), &raw_args);
    let table_cmdline = given.spoof_cmdline("hmmsearch", C_OPTION_ORDER);
    // C: serial_master decodes --tformat, then opens the target database
    // before the HMM file (hmmsearch.c:386-396).
    let tformat = args.tformat.as_deref().map(|format| {
        SequenceFormat::from_name(format).unwrap_or_else(|| {
            crate::subcmd::p7_fail(format!(
                "{format} is not a recognized sequence database file format\n"
            ))
        })
    });
    let database = crate::subcmd::resolve_sequence_database_path(&args.seqdb);
    let seqdb_name = args.seqdb.display().to_string();
    let mut first_sqf = Some(
        sequence::SeqFile::open(&database, tformat).unwrap_or_else(|e| {
            crate::subcmd::exit_seqfile_open_error(
                e,
                &seqdb_name,
                crate::subcmd::SeqOpenWording::Sequence,
            )
        }),
    );
    let db_rewindable = first_sqf.as_ref().is_some_and(|f| f.is_rewindable());

    let workers = crate::subcmd::cap_worker_threads(args.cpu);
    if workers > 1 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .start_handler(|_| hmmer_pure_rs::util::simd_env::init())
            .build_global()
            .ok();
    }

    logsum::p7_flogsuminit();

    let hmms =
        crate::subcmd::open_hmm_models(&args.hmmfile).unwrap_or_else(|e| e.fail(&args.hmmfile));

    // Output destination: -o file or stdout
    let outfile_handle;
    let stdout;
    let mut out: Box<dyn std::io::Write> = if let Some(ref path) = args.outfile {
        outfile_handle =
            create_output_file_or_exit(path, "Failed to open output file {path} for writing");
        Box::new(BufWriter::new(outfile_handle))
    } else {
        stdout = std::io::stdout();
        Box::new(BufWriter::new(stdout.lock()))
    };

    // C reads the first HMM before printing the header (hmmsearch.c:435-439).
    let mut hmms = hmms.peekable();
    if let Some(Err(e)) = hmms.peek() {
        crate::subcmd::fail_hmm_read(e, &args.hmmfile);
    }

    // Print header
    writeln!(
        out,
        "# hmmsearch :: search profile(s) against a sequence database"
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
    out.flush().unwrap_or_else(|e| {
        eprintln!("Error writing output: {}", e);
        std::process::exit(1);
    });

    // Open tblout/domtblout files if requested
    let mut tblout_file = args.tblout.as_ref().map(|p| {
        let file = create_output_file_or_exit(
            p,
            "Failed to open tabular per-seq output file {path} for writing",
        );
        BufWriter::new(file)
    });
    let mut domtblout_file = args.domtblout.as_ref().map(|p| {
        let file = create_output_file_or_exit(
            p,
            "Failed to open tabular per-dom output file {path} for writing",
        );
        BufWriter::new(file)
    });
    let mut pfamtblout_file = args.pfamtblout.as_ref().map(|p| {
        let file = create_output_file_or_exit(
            p,
            "Failed to open pfam-style tabular output file {path} for writing",
        );
        BufWriter::new(file)
    });
    let mut ali_outfile = args.ali_outfile.as_ref().map(|p| {
        let file =
            create_output_file_or_exit(p, "Failed to open alignment file {path} for writing");
        BufWriter::new(file)
    });

    let report_options = ReportOptions {
        show_accessions: args.show_acc,
        alignments: !args.noali,
        line_width: (!args.notextw).then_some(args.textw),
        ..ReportOptions::default()
    };
    let textw = report_options.textw();

    let mut restricted_start = None;
    for (query_idx, hmm) in hmms.enumerate() {
        let hmm = hmm.unwrap_or_else(|e| {
            let _ = out.flush();
            crate::subcmd::fail_hmm_read(&e, &args.hmmfile)
        });

        // C rewinds the database for each query after the first
        // (hmmsearch.c:471-479); stdin and .gz input cannot be rewound.
        let first = first_sqf.take();
        if query_idx > 0 && !db_rewindable {
            crate::subcmd::esl_fatal(format!(
                "Target sequence file {seqdb_name} isn't rewindable; can't search it with multiple queries"
            ));
        }
        let restricted_targets = args
            .restrictdb_stkey
            .as_deref()
            .filter(|&key| key != "0")
            .map(|stkey| {
                let abc =
                    Alphabet::new(hmm.abc_type).unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
                open_restricted_target_seq_file_with_cached_start(
                    &database,
                    &abc,
                    args.tformat.as_deref(),
                    stkey,
                    args.ssifile.as_deref(),
                    &mut restricted_start,
                )
                .unwrap_or_else(|e| {
                    eprintln!("Error opening restricted sequence file: {}", e);
                    std::process::exit(1);
                })
            });
        // C prints the query header before configuring model cutoffs.
        crate::report::write_model_query_header(
            &mut out,
            &hmm.name,
            hmm.m,
            hmm.acc.as_deref(),
            hmm.desc.as_deref(),
        )
        .and_then(|()| out.flush())
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

        let options = SearchOptions {
            pipeline: pipeline_options(&args),
            // `--cpu 0/1` streams targets on this thread, as C's serial
            // mode does; otherwise the global pool built above is used.
            threads: if workers <= 1 { 1 } else { 0 },
            batch_size: TARGET_BATCH_SIZE,
            ..SearchOptions::default()
        };
        let cutoff_name = options.pipeline.model_cutoff.map(|cutoff| match cutoff {
            ModelCutoff::Gathering => "GA",
            ModelCutoff::Trusted => "TC",
            ModelCutoff::Noise => "NC",
        });
        let model_name = hmm.name.clone();
        let mut searcher = Searcher::for_cli(hmm, options).unwrap_or_else(|e| {
            if let (HmmerError::MissingCutoff(_), Some(cutoff)) = (&e, cutoff_name) {
                crate::subcmd::p7_fail(format!(
                    "{cutoff} bit thresholds unavailable on model {model_name}\n"
                ));
            }
            crate::subcmd::exit_on_error(e);
        });
        let mut sqf = match restricted_targets {
            Some(sqf) => sqf,
            None => {
                let mut sqf = match first {
                    Some(f) => f,
                    None => sequence::SeqFile::open(&database, tformat).unwrap_or_else(|e| {
                        crate::subcmd::exit_seqfile_open_error(
                            e,
                            &seqdb_name,
                            crate::subcmd::SeqOpenWording::Sequence,
                        )
                    }),
                };
                sqf.set_digital(searcher.alphabet())
                    .unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
                sqf
            }
        };
        let mut session = searcher.begin_search();
        let mut sq = Sequence::new();
        let mut seen = 0usize;
        while args
            .restrictdb_n
            .is_none_or(|limit| limit < 0 || seen < limit as usize)
        {
            match sqf.read(&mut sq) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    // hmmsearch.c:517-528: esl_fatal("Parse failed ...").
                    out.flush()
                        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                    crate::subcmd::exit_seqfile_read_error(e, &seqdb_name, false)
                }
            }
            seen += 1;
            session.add_reusing(&mut sq).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
        }
        let results = session.finish().unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        });

        results
            .write_report_body(&mut out, &report_options)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

        if let Some(ref mut f) = tblout_file {
            results
                .write_tblout(f, query_idx == 0)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = domtblout_file {
            results
                .write_domtblout(f, query_idx == 0)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = pfamtblout_file {
            results
                .write_pfamtblout(f)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        writeln!(out, "//").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        if let (Some(f), Some(path)) = (ali_outfile.as_mut(), args.ali_outfile.as_ref()) {
            // C hmmsearch.c:554-572: after the "//" line, build the
            // included-domain MSA, write it, then echo the confirmation line
            // (carrying the MSA's nseq) to stdout.
            let line = match results
                .included_alignment()
                .unwrap_or_else(|e| crate::subcmd::exit_on_error(e))
            {
                Some(msa) => {
                    crate::report::write_tophits_alignment_msa_stockholm(f, &msa, textw)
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

        // Other queries can fail through exit(), which skips BufWriter drops.
        // Publish this query's complete reports before advancing either input.
        out.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        for file in [
            &mut tblout_file,
            &mut domtblout_file,
            &mut pfamtblout_file,
            &mut ali_outfile,
        ]
        .into_iter()
        .flatten()
        {
            file.flush()
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
    }

    if let Some(ref mut f) = tblout_file {
        write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "hmmsearch",
                "SEARCH",
                &args.hmmfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = domtblout_file {
        write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "hmmsearch",
                "SEARCH",
                &args.hmmfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = pfamtblout_file {
        write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "hmmsearch",
                "SEARCH",
                &args.hmmfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    writeln!(out, "[ok]").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    out.flush()
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    if let Some(ref mut f) = tblout_file {
        f.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = domtblout_file {
        f.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = pfamtblout_file {
        f.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = pfamtblout_file {
        f.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    std::process::ExitCode::SUCCESS
}

pub(crate) fn create_output_file_or_exit(
    path: &std::path::Path,
    message_template: &str,
) -> std::fs::File {
    std::fs::File::create(path).unwrap_or_else(|_| {
        eprintln!(
            "{}",
            message_template.replace("{path}", &path.display().to_string())
        );
        std::process::exit(1);
    })
}

/// C: output_header (hmmsearch.c), after the banner: one line per option
/// that `esl_opt_IsUsed` reports, in C's order.
fn write_option_header(out: &mut dyn Write, args: &Args, o: &GivenOptions) -> std::io::Result<()> {
    writeln!(
        out,
        "# query HMM file:                  {}",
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
    if o.is_used("--pfamtblout", None) {
        writeln!(
            out,
            "# pfam-style tabular hit output:   {}",
            o.string("--pfamtblout")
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
            "# domain reporting threshold:      score >= {}",
            fmt_g(o.real("--domT"))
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
    if o.is_used("--incdomE", Some("0.01")) {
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
    if o.is_used("--tformat", None) {
        writeln!(
            out,
            "# targ <seqfile> format asserted:  {}",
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

pub(crate) fn open_restricted_target_seq_file(
    path: &Path,
    abc: &Alphabet,
    tformat: Option<&str>,
    stkey: &str,
    ssifile: Option<&Path>,
) -> Result<sequence::SeqFile<Box<dyn std::io::Read>>, String> {
    open_restricted_target_seq_file_with_cached_start(path, abc, tformat, stkey, ssifile, &mut None)
}

pub(crate) fn open_restricted_target_seq_file_with_cached_start(
    path: &Path,
    abc: &Alphabet,
    tformat: Option<&str>,
    stkey: &str,
    ssifile: Option<&Path>,
    restricted_start: &mut Option<(PathBuf, u64)>,
) -> Result<sequence::SeqFile<Box<dyn std::io::Read>>, String> {
    if path == Path::new("-") {
        return Err("can't open an SSI index for standard input".to_string());
    }
    if path.extension().is_some_and(|ext| ext == "gz") {
        return Err("can't open an SSI index for a .gz compressed seq file".to_string());
    }
    // The target file, SSI index, and key stay fixed across the query loop.
    // Resolve the start on first use and reopen the same byte position for
    // each query, checking that the position still lies within the file.
    let (ssi_path, offset) = match restricted_start {
        Some(start) => start,
        None => {
            let ssi_path = ssifile
                .map(Path::to_path_buf)
                .unwrap_or_else(|| hmmer_pure_rs::ssi::path_with_appended_suffix(path, ".ssi"));
            let read_error = |e| format!("failed to read SSI index {}: {e}", ssi_path.display());
            let mut index =
                crate::ssi::SparseIndex::open_sequence(&ssi_path).map_err(read_error)?;
            let offset = index.lookup(stkey).map_err(read_error)?.ok_or_else(|| {
                format!(
                    "sequence {stkey} not found in SSI index {}",
                    ssi_path.display()
                )
            })?;
            drop(index);
            restricted_start.insert((ssi_path, offset))
        }
    };
    let offset = *offset;
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("failed to open sequence file {}: {e}", path.display()))?;
    let size = file
        .metadata()
        .map_err(|e| {
            format!(
                "failed to read sequence file metadata {}: {e}",
                path.display()
            )
        })?
        .len();
    if offset >= size {
        return Err(format!(
            "SSI index {} points outside sequence file {} for {stkey}",
            ssi_path.display(),
            path.display()
        ));
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("failed to seek sequence file {}: {e}", path.display()))?;
    let reader: Box<dyn Read> = Box::new(file);
    let sqf = sequence::SeqFile::new(reader, abc.clone());
    Ok(if let Some(format) = tformat {
        sqf.with_format(SequenceFormat::from_name(format).unwrap())
    } else {
        sqf
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hmmer_pure_rs::pipeline::Pipeline;
    use hmmer_pure_rs::tophits::{Domain, Hit, TopHits};

    /// With no options given, the command's pipeline options must equal the
    /// library defaults for this command (REFACTOR_PLAN.md principle 9).
    #[test]
    fn hmmsearch_default_pipeline_options_match_library_defaults() {
        let args = Args::try_parse_from(["hmmsearch", "q.hmm", "t.fa"]).unwrap();
        assert_eq!(pipeline_options(&args), PipelineOptions::hmmsearch());
    }
    use hmmer_pure_rs::tophits::{P7_IS_INCLUDED, P7_IS_REPORTED};

    fn domain(bitscore: f32, reported: bool) -> Domain {
        Domain {
            iali: 1,
            jali: 10,
            ienv: 1,
            jenv: 10,
            bitscore,
            lnp: -1.0,
            dombias: 0.0,
            oasc: 0.0,
            envsc: 0.0,
            domcorrection: 0.0,
            is_reported: reported,
            is_included: reported,
            ad: None,
        }
    }

    fn domain_with_alignment(bitscore: f32, reported: bool, iali: i64, jali: i64) -> Domain {
        let mut dom = domain(bitscore, reported);
        dom.iali = iali;
        dom.jali = jali;
        dom.ienv = iali.min(jali);
        dom.jenv = iali.max(jali);
        dom
    }

    fn hit_with_name(name: &str, domains: Vec<Domain>, flags: u32) -> Hit {
        Hit {
            name: name.to_string(),
            acc: String::new(),
            desc: String::new(),
            n: 100,
            sortkey: -10.0,
            score: 10.0,
            bias: 0.0,
            pre_score: 10.0,
            sum_score: 10.0,
            lnp: -1.0,
            pre_lnp: -1.0,
            sum_lnp: -1.0,
            nexpected: 1.0,
            nregions: 0,
            nclustered: 0,
            noverlaps: 0,
            nenvelopes: domains.len(),
            ndom: domains.len(),
            nreported: domains.iter().filter(|dom| dom.is_reported).count(),
            nincluded: domains.iter().filter(|dom| dom.is_included).count(),
            dcl: domains,
            flags,
            seqidx: 0,
            subseq_start: 0,
        }
    }

    fn hit(domains: Vec<Domain>) -> Hit {
        hit_with_name("target", domains, P7_IS_REPORTED | P7_IS_INCLUDED)
    }

    #[test]
    fn best_domain_summary_uses_true_best_domain_even_if_unreported() {
        let hit = hit(vec![domain(40.0, false), domain(12.0, true)]);

        let best = best_domain(&hit).expect("domain");

        assert_eq!(best.bitscore, 40.0);
    }

    #[test]
    fn tblout_width_includes_unreported_hits() {
        let mut th = TopHits::new();
        th.hits.push(hit_with_name(
            "reported",
            vec![domain(12.0, true)],
            P7_IS_REPORTED | P7_IS_INCLUDED,
        ));
        th.hits.push(hit_with_name(
            "unreported-target-name-widens-columns",
            vec![domain(10.0, false)],
            0,
        ));

        let mut out = Vec::new();
        write_tblout(&mut out, "query", None, &th, 1.0, true).unwrap();
        let out = String::from_utf8(out).unwrap();

        assert!(out.contains("reported                              -"));
    }

    #[test]
    fn pfamtblout_uses_dynamic_name_width_and_ndom_count() {
        let mut th = TopHits::new();
        th.hits.push(hit_with_name(
            "long-reported-target-name",
            vec![domain(20.0, true), domain(10.0, false)],
            P7_IS_REPORTED | P7_IS_INCLUDED,
        ));

        let mut out = Vec::new();
        let pli = Pipeline::new();
        write_pfamtblout_with_pipeline(&mut out, "query", None, 42, &th, &pli, 1.0, 1.0).unwrap();
        let out = String::from_utf8(out).unwrap();

        assert!(out.contains("long-reported-target-name    10.0"));
        assert!(out.contains("long-reported-target-name    20.0"));
        assert!(out.lines().any(|line| {
            line.starts_with("long-reported-target-name")
                && line.split_whitespace().nth(3) == Some("2")
        }));
    }

    #[test]
    fn pfamtblout_domain_pseudo_hits_use_c_tie_breakers() {
        let mut th = TopHits::new();
        th.hits.push(hit_with_name(
            "target",
            vec![
                domain_with_alignment(20.0, true, 30, 20),
                domain_with_alignment(20.0, true, 5, 15),
            ],
            P7_IS_REPORTED | P7_IS_INCLUDED,
        ));

        let mut out = Vec::new();
        let pli = Pipeline::new();
        write_pfamtblout_with_pipeline(&mut out, "query", None, 42, &th, &pli, 1.0, 1.0).unwrap();
        let out = String::from_utf8(out).unwrap();
        let rows: Vec<&str> = out
            .lines()
            .filter(|line| line.starts_with("target"))
            .collect();

        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].split_whitespace().nth(3), Some("2"));
        assert_eq!(rows[2].split_whitespace().nth(3), Some("1"));
    }

    #[test]
    fn pfamtblout_domain_pseudo_hits_use_live_score_sort_mode() {
        let mut low_lnp_high_score = domain(50.0, true);
        low_lnp_high_score.lnp = -1.0;
        let mut high_lnp_low_score = domain(10.0, true);
        high_lnp_low_score.lnp = -100.0;

        let mut th = TopHits::new();
        th.hits.push(hit_with_name(
            "target",
            vec![low_lnp_high_score, high_lnp_low_score],
            P7_IS_REPORTED | P7_IS_INCLUDED,
        ));

        let mut out = Vec::new();
        let mut pli = Pipeline::new();
        pli.inc_t = Some(20.0);
        pli.inc_by_e = false;
        write_pfamtblout_with_pipeline(&mut out, "query", None, 42, &th, &pli, 1.0, 1.0).unwrap();
        let out = String::from_utf8(out).unwrap();
        let rows: Vec<&str> = out
            .lines()
            .filter(|line| line.starts_with("target"))
            .collect();

        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].split_whitespace().nth(1), Some("50.0"));
        assert_eq!(rows[2].split_whitespace().nth(1), Some("10.0"));
    }

    #[test]
    fn hmmsearch_accepts_negative_space_separated_f_values() {
        // C --F1/--F2/--F3 are eslARG_REAL with no range, so C accepts the
        // space-separated negative form. allow_hyphen_values keeps clap from
        // treating "-0.5" as an unknown flag.
        let args = Args::try_parse_from([
            "hmmsearch",
            "--F1",
            "-0.5",
            "--F2",
            "-1e-3",
            "--F3",
            "-2",
            "model.hmm",
            "targets.fa",
        ])
        .unwrap();
        assert_eq!(args.f1, -0.5);
        assert_eq!(args.f2, -1e-3);
        assert_eq!(args.f3, -2.0);
    }

    #[test]
    fn hmmsearch_threshold_preserves_f64_precision() {
        // C's -T/--domT/--incT/--incdomT are eslARG_REAL (double). Rust stores
        // them as f64 too, so a value with >7 significant digits must NOT be
        // rounded to f32. 12.3456789 is not exactly representable in f32; the
        // f32-rounded value differs from the exact f64 parse, so this asserts
        // the parsed threshold kept full double precision (matching C).
        let val = "12.3456789";
        let exact: f64 = val.parse().unwrap();
        let args = Args::try_parse_from([
            "hmmsearch",
            "-T",
            val,
            "--domT",
            val,
            "--incT",
            val,
            "--incdomT",
            val,
            "model.hmm",
            "targets.fa",
        ])
        .unwrap();
        // Round-trip at f64: the parsed values equal the exact f64 parse.
        assert_eq!(args.score_threshold, Some(exact));
        assert_eq!(args.dom_t, Some(exact));
        assert_eq!(args.inc_t, Some(exact));
        assert_eq!(args.inc_dom_t, Some(exact));
        // And the f64 parse is strictly more precise than the f32 round-trip
        // would have been (proving precision is not lost to f32).
        assert_ne!(exact, (val.parse::<f32>().unwrap()) as f64);
    }
}
