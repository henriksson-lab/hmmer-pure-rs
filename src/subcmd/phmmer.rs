//! phmmer — search a protein sequence against a protein database.
//! Builds a single-sequence HMM and searches with the hmmsearch pipeline.

use std::io::Write;

use crate::subcmd::{GivenOptions, HEADER_RULE};
use hmmer_pure_rs::output::{fmt_fixed0, fmt_g};
use std::path::{Path, PathBuf};

use clap::Parser;

use hmmer_pure_rs::alphabet::Alphabet;
use hmmer_pure_rs::calibrate::CalibrationConfig;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::pipeline::{ModelCutoff, PipelineOptions, Threshold};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::{self, Sequence, SequenceFormat};
use hmmer_pure_rs::{
    ScoreMatrixSource, SearchOptions, Searcher, SequenceModelBuilder, SequenceScoring,
};

/// Number of target sequences read into memory per batch in the multi-threaded
/// search loop. Mirrors `hmmsearch::TARGET_BATCH_SIZE` so phmmer's peak resident
/// set is bounded by the batch rather than the entire target database.
const TARGET_BATCH_SIZE: usize = 4096;

/// C's option table order (phmmer.c `options[]`), for the spoofed command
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
    "--restrictdb_stkey",
    "--restrictdb_n",
    "--ssifile",
];

#[derive(Parser)]
#[command(
    name = "phmmer",
    about = "Search a protein sequence against a protein database"
)]
struct Args {
    /// Query sequence file (FASTA)
    seqfile: PathBuf,
    /// Target sequence database (FASTA)
    seqdb: PathBuf,

    /// Direct output to file, not stdout
    #[arg(short = 'o')]
    output: Option<PathBuf>,

    /// Assert query sequence file format
    #[arg(long = "qformat")]
    qformat: Option<String>,

    /// Assert target sequence file format
    #[arg(long = "tformat")]
    tformat: Option<String>,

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

    /// Hidden C-compatible model gathering cutoff flag
    #[arg(
        long = "cut_ga",
        hide = true,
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

    /// Hidden C-compatible model noise cutoff flag
    #[arg(
        long = "cut_nc",
        hide = true,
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

    /// Hidden C-compatible model trusted cutoff flag
    #[arg(
        long = "cut_tc",
        hide = true,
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

    /// Gap open probability
    #[arg(long = "popen", default_value = "0.02", value_parser = parse_popen)]
    popen: f64,

    /// Gap extend probability
    #[arg(long = "pextend", default_value = "0.4", value_parser = parse_pextend)]
    pextend: f64,

    /// Substitution score matrix choice
    #[arg(long = "mx", default_value = "BLOSUM62", conflicts_with = "mxfile")]
    matrix: String,

    /// Read substitution score matrix from file
    #[arg(long = "mxfile")]
    mxfile: Option<PathBuf>,

    /// Number of CPU threads
    #[arg(long = "cpu", value_parser = crate::subcmd::parse_cpu, allow_negative_numbers = true, default_value = "2")]
    cpu: usize,

    /// Turn all heuristic filters off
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

    /// Turn off biased composition score corrections
    #[arg(long = "nonull2")]
    nonull2: bool,

    /// Save per-sequence hits to tabular file
    #[arg(long = "tblout")]
    tblout: Option<PathBuf>,

    /// Save per-domain hits to tabular file
    #[arg(long = "domtblout")]
    domtblout: Option<PathBuf>,

    /// Save Pfam-style table of hits and domains
    #[arg(long = "pfamtblout")]
    pfamtblout: Option<PathBuf>,

    /// Save multiple alignment of hits to file
    #[arg(short = 'A')]
    ali_outfile: Option<PathBuf>,

    /// Omit alignments from the main output
    #[arg(long = "noali")]
    noali: bool,

    /// Prefer accessions over names in output
    #[arg(long = "acc")]
    show_acc: bool,

    /// Do not line-wrap the main text output
    #[arg(long = "notextw", conflicts_with = "textw")]
    notextw: bool,

    /// Set the target line width for the main text output
    #[arg(long = "textw", default_value = "120", value_parser = parse_textw)]
    textw: usize,

    /// Set number of comparisons for E-value calculation
    #[arg(short = 'Z', value_parser = parse_positive_f64)]
    z_value: Option<f64>,

    /// Set number of significant seqs for domain E-value calculation
    #[arg(long = "domZ", value_parser = parse_positive_f64)]
    domz_value: Option<f64>,

    /// Set RNG seed
    #[arg(long = "seed", default_value = "42")]
    seed: u32,

    /// Start restricted target search at this sequence key
    #[arg(long = "restrictdb_stkey", hide = true)]
    restrictdb_stkey: Option<String>,

    /// Search only this many target sequences from the restricted start
    #[arg(long = "restrictdb_n", value_parser = crate::subcmd::hmmsearch::parse_restricted_count, allow_negative_numbers = true, hide = true)]
    restrictdb_n: Option<i32>,

    /// SSI index file for C-compatible restricted database options
    #[arg(long = "ssifile", hide = true)]
    ssifile: Option<PathBuf>,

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

/// Entry point for `phmmer`: search each query protein against a protein
/// database via a single-sequence HMM (no iteration, no MSA).
///
/// For each query: builds a length-1 HMM with `seqmodel::build_single_seq_hmm`
/// using the supplied gap-open/extend probabilities, configures local profile,
/// runs the standard pipeline against the full target DB in parallel (rayon),
/// then sorts/thresholds and prints the canonical per-sequence tabular block.
/// Optional `--tblout` is delegated to `hmmsearch::write_tblout`. Corresponds
/// to `serial_master()` in hmmer/src/phmmer.c.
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
    if args.seqfile.as_path() == Path::new("-") && args.seqdb.as_path() == Path::new("-") {
        crate::subcmd::exit_with_cli_usage(
            "phmmer",
            &raw_args[0],
            "Either <seqfile> or <seqdb> may be '-' (to read from stdin), but not both.",
        );
    }
    let given = GivenOptions::new(&<Args as clap::CommandFactory>::command(), &raw_args);
    let table_cmdline = given.spoof_cmdline("phmmer", C_OPTION_ORDER);
    // phmmer.c:419-426: decode --qformat and --tformat.
    let qformat = decode_format(args.qformat.as_deref(), "input sequence file");
    let tformat = decode_format(args.tformat.as_deref(), "sequence database file");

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

    // p7_builder_Create() + p7_builder_{Set,Load}ScoreSystem(), phmmer.c:446-447:
    // --mxfile takes precedence, else the --mx built-in (default BLOSUM62).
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
    // phmmer.c:458-477: open the target database, then the query file.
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
    let db_rewindable = first_db.as_ref().is_some_and(|f| f.is_rewindable());
    let mut query_sqf = sequence::SeqFile::open_digital(&args.seqfile, qformat, &abc)
        .unwrap_or_else(|e| {
            crate::subcmd::exit_seqfile_open_error(
                e,
                &seqfile_name,
                crate::subcmd::SeqOpenWording::Sequence,
            )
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
    let mut ali_file = args.ali_outfile.as_ref().map(|p| {
        crate::subcmd::hmmsearch::create_output_file_or_exit(
            p,
            "Failed to open alignment output file {path} for writing",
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
    let mut out: &mut dyn Write = match output_file {
        Some(ref mut file) => file,
        None => &mut stdout_lock,
    };

    writeln!(
        out,
        "# phmmer :: search a protein sequence against a protein database"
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
        show_accessions: args.show_acc,
        alignments: !args.noali,
        line_width: (!args.notextw).then_some(args.textw),
        ..ReportOptions::default()
    };
    let textw = report_options.textw();
    out.flush().unwrap_or_else(|e| {
        eprintln!("Error writing output: {}", e);
        std::process::exit(1);
    });

    let mut query_sq = Sequence::new();
    let mut n_queries = 0usize;
    let mut restricted_start = None;
    while query_sqf.read(&mut query_sq).unwrap_or_else(|e| {
        // phmmer.c:646-649.
        out.flush()
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        crate::subcmd::exit_seqfile_read_error(e, &seqfile_name, true)
    }) {
        n_queries += 1;
        // phmmer.c:531: skip zero length seqs as if they aren't even present.
        if query_sq.n == 0 {
            query_sq.reuse();
            continue;
        }
        // phmmer.c:536-540: rewind the database for each query after the
        // first; stdin and .gz input cannot be rewound.
        if n_queries > 1 && !db_rewindable {
            out.flush()
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
            crate::subcmd::p7_fail(format!(
                "Target sequence file {seqdb_name} isn't rewindable; can't search it with multiple queries"
            ));
        }
        let mut sqf = match args.restrictdb_stkey.as_deref().filter(|&key| key != "0") {
            Some(stkey) => {
                crate::subcmd::hmmsearch::open_restricted_target_seq_file_with_cached_start(
                    &database,
                    &abc,
                    args.tformat.as_deref(),
                    stkey,
                    args.ssifile.as_deref(),
                    &mut restricted_start,
                )
                .unwrap_or_else(|e| {
                    eprintln!("Error opening restricted target database: {}", e);
                    std::process::exit(1);
                })
            }
            None => first_db.take().unwrap_or_else(open_db),
        };
        // p7_SingleBuilder(), phmmer.c:557, inside Searcher::for_sequence.
        let options = SearchOptions {
            pipeline: pipeline_options(&args),
            // `--cpu 0/1` streams targets on this thread, as C's serial
            // mode does; otherwise the global pool built above is used.
            threads: if workers <= 1 { 1 } else { 0 },
            batch_size: TARGET_BATCH_SIZE,
            ..SearchOptions::phmmer()
        };
        let mut searcher =
            Searcher::for_sequence_cli(&query_sq, &models, options).unwrap_or_else(|e| {
                eprintln!("\nError: build failed: {}", crate::subcmd::error_detail(&e));
                std::process::exit(1);
            });

        crate::report::write_sequence_query_header(
            &mut out,
            &query_sq.name,
            query_sq.n,
            Some(&query_sq.acc),
            Some(&query_sq.desc),
        )
        .and_then(|()| out.flush())
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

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
                    // phmmer.c:578-588: p7_Fail("Parse failed ...").
                    out.flush()
                        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
                    crate::subcmd::exit_seqfile_read_error(e, &seqdb_name, true)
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
        writeln!(out, "//").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

        if let Some(ref mut f) = tblout_file {
            results
                .write_tblout(f, n_queries == 1)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = domtblout_file {
            results
                .write_domtblout(f, n_queries == 1)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let Some(ref mut f) = pfamtblout_file {
            results
                .write_pfamtblout(f)
                .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        }
        if let (Some(f), Some(path)) = (ali_file.as_mut(), args.ali_outfile.as_ref()) {
            // C phmmer.c:620-638: build the included-domain MSA (named after the
            // model/query, with the query's acc/desc when present), write it,
            // then echo the confirmation line carrying the MSA's nseq.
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

        query_sq.reuse();
    }

    if let Some(ref mut f) = tblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "phmmer",
                "SEARCH",
                &args.seqfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = domtblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "phmmer",
                "SEARCH",
                &args.seqfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }
    if let Some(ref mut f) = pfamtblout_file {
        crate::report::write_table_footer(
            f,
            &crate::subcmd::table_tail(
                "phmmer",
                "SEARCH",
                &args.seqfile,
                &args.seqdb,
                &table_cmdline,
            ),
        )
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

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

    writeln!(out, "[ok]").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    std::process::ExitCode::SUCCESS
}

/// C: output_header (phmmer.c), after the banner: one line per option that
/// `esl_opt_IsUsed` reports, in C's order.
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

/// Pipeline options from the phmmer command line (C: the `go` options read by
/// `p7_pipeline_Create`).
///
/// `--cut_ga/--cut_tc/--cut_nc` are accepted but useless here: the query model
/// is built from a single sequence and never carries GA/TC/NC cutoffs. C still
/// configures the pipeline for them (p7_pipeline.c:293-316: by_E = FALSE,
/// T = domT = incT = incdomT = 0.0) and phmmer ignores the failing
/// p7_pli_NewModelThresholds (phmmer.c:565), so the effect is "report and
/// include by score >= 0". `Pipeline::from_options` sets exactly that state,
/// and phmmer never calls `new_model_thresholds`.
fn pipeline_options(args: &Args) -> PipelineOptions {
    let threshold = |bits: Option<f64>, evalue: f64| match bits {
        Some(t) => Threshold::Bits(t),
        None => Threshold::Evalue(evalue),
    };
    let mut opts = PipelineOptions::phmmer();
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

/// C: the --qformat/--tformat decoding of phmmer.c (esl_sqio_EncodeFormat):
/// an unknown name fails with "%s is not a recognized <what> format".
fn decode_format(format: Option<&str>, what: &str) -> Option<SequenceFormat> {
    format.map(|f| {
        SequenceFormat::from_name(f).unwrap_or_else(|| {
            crate::subcmd::p7_fail(format!("{f} is not a recognized {what} format\n"))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no options given, the command's pipeline options must equal the
    /// library defaults for this command (REFACTOR_PLAN.md principle 9).
    #[test]
    fn phmmer_default_pipeline_options_match_library_defaults() {
        let args = Args::try_parse_from(["phmmer", "q.fa", "t.fa"]).unwrap();
        assert_eq!(pipeline_options(&args), PipelineOptions::phmmer());
    }

    #[test]
    fn phmmer_parses_single_sequence_calibration_options() {
        let args = Args::try_parse_from([
            "phmmer",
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

    #[test]
    fn phmmer_accepts_negative_space_separated_f_values() {
        // C --F1/--F2/--F3 have no range; C accepts the space-separated
        // negative form. allow_hyphen_values matches that.
        let args = Args::try_parse_from([
            "phmmer",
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
}
