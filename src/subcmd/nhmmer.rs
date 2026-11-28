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

use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use clap::Parser;

use hmmer_pure_rs::alphabet::{Alphabet, AlphabetType, DSQ_SENTINEL};
use hmmer_pure_rs::bg::Bg;
use hmmer_pure_rs::builder::Builder;
use hmmer_pure_rs::builder;
use hmmer_pure_rs::calibrate::CalibrationConfig;
use hmmer_pure_rs::hmm::{self as p7hmm, Hmm};
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::msa;
use hmmer_pure_rs::output::{fmt_evalue, fmt_g, fmt_g3};
use hmmer_pure_rs::pipeline::{ModelCutoff, Pipeline, PipelineOptions, Threshold};
use hmmer_pure_rs::prior::PriorStrategy;
use hmmer_pure_rs::profile::{self, Profile, P7_LOCAL};
use hmmer_pure_rs::sequence::{self, Sequence};
use hmmer_pure_rs::simd::oprofile::OProfile;
use hmmer_pure_rs::tophits::TopHits;
use hmmer_pure_rs::util::cmath::{c_exp_f64, c_log_f64};

use crate::fm_search::*;
use crate::longtarget::*;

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

    /// Write query HMMs to file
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

    /// Retained for C command-line compatibility; not used by nhmmer output
    #[arg(long = "domZ", value_parser = parse_positive_f64, hide = true)]
    domz_value: Option<f64>,

    /// Retained for C command-line compatibility; not used by nhmmer output
    #[arg(long = "domE", default_value = "10.0", value_parser = parse_positive_f64, conflicts_with = "dom_t", hide = true)]
    dom_e: f64,

    /// Retained for C command-line compatibility; not used by nhmmer output
    #[arg(
        long = "domT",
        conflicts_with = "dom_e",
        hide = true,
        allow_hyphen_values = true
    )]
    dom_t: Option<f64>,

    /// Retained for C command-line compatibility; not used by nhmmer output
    #[arg(long = "incdomE", default_value = "0.01", value_parser = parse_positive_f64, conflicts_with = "inc_dom_t", hide = true)]
    inc_dome: f64,

    /// Retained for C command-line compatibility; not used by nhmmer output
    #[arg(
        long = "incdomT",
        conflicts_with = "inc_dome",
        hide = true,
        allow_hyphen_values = true
    )]
    inc_dom_t: Option<f64>,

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
    #[arg(long = "seed_sc_thresh", default_value = "14")]
    seed_sc_thresh: f32,

    /// Required FM seed score density in bits per position
    #[arg(long = "seed_sc_density", default_value = "0.75")]
    seed_sc_density: f32,

    /// Maximum run length with score under max minus drop limit
    #[arg(long = "seed_drop_max_len", default_value = "4")]
    seed_drop_max_len: usize,

    /// Maximum drop in a low-growth FM seed run
    #[arg(long = "seed_drop_lim", default_value = "0.3")]
    seed_drop_lim: f32,

    /// Minimum consecutive positive scores in FM seed
    #[arg(long = "seed_req_pos", default_value = "5")]
    seed_req_pos: usize,

    /// Consecutive consensus matches that override FM score threshold
    #[arg(long = "seed_consens_match", default_value = "11")]
    seed_consens_match: usize,

    /// Window length around FM seed for full SSV diagonal
    #[arg(long = "seed_ssv_length", default_value = "100")]
    seed_ssv_length: usize,

    /// Number of CPU threads
    #[arg(long = "cpu", default_value = "2")]
    cpu: usize,

    /// Start restricted target search at this sequence key
    #[arg(long = "restrictdb_stkey", hide = true)]
    restrictdb_stkey: Option<String>,

    /// Search only this many target sequences from the restricted start
    #[arg(long = "restrictdb_n", value_parser = parse_positive_usize, hide = true)]
    restrictdb_n: Option<usize>,

    /// SSI index file for C-compatible restricted database options
    #[arg(long = "ssifile", hide = true)]
    ssifile: Option<PathBuf>,
}

impl NhmmerFmSeedConfig {
    fn from_args(args: &Args) -> Self {
        Self {
            max_depth: args.seed_max_depth,
            score_threshold_bits: args.seed_sc_thresh,
            score_density_bits: args.seed_sc_density,
            drop_max_len: args.seed_drop_max_len,
            drop_lim_bits: args.seed_drop_lim,
            consec_pos_req: args.seed_req_pos,
            consensus_match_req: args.seed_consens_match,
            ssv_length: args.seed_ssv_length,
        }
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

/// Write C-nhmmer-style per-hit tabular output (`--tblout`).
///
/// Mirrors the `long_targets=TRUE` branch of `p7_tophits_TabularTargets` in
/// `hmmer/src/p7_tophits.c:1610`. Emits the header trio, one row per reported
/// hit (target/query name+acc, hmm/ali/env coords, seq length, strand,
/// E-value, score, bias, description), then a footer block with program /
/// version / query file / target file / option settings / cwd / date.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_nhmmer_tblout<W: std::io::Write>(
    f: &mut W,
    program: &str,
    pipeline_mode: &str,
    qname: &str,
    qacc: Option<&str>,
    th: &hmmer_pure_rs::tophits::TopHits,
    hmmfile: &std::path::Path,
    seqdb: &std::path::Path,
    cmdline: &str,
    show_header: bool,
    write_footer: bool,
    evalue_scale: f64,
    length_header: &str,
) {
    use hmmer_pure_rs::tophits::P7_IS_REPORTED;
    // Column widths sized dynamically to mirror C p7_tophits.c:1612-1616:
    //   tnamew = ESL_MAX(20, GetMaxNameLength)
    //   qnamew = ESL_MAX(20, strlen(qname))
    //   qaccw  = (qacc != NULL) ? ESL_MAX(10, strlen(qacc)) : 10
    //   taccw  = ESL_MAX(10, GetMaxAccessionLength)
    //   posw   = ESL_MAX(7, GetMaxPositionLength)   (long_targets always true here)
    // All GetMax* helpers iterate over *all* hits (h->unsrt), not just reported.
    let namew = th
        .hits
        .iter()
        .map(|h| h.name.len())
        .max()
        .unwrap_or(0)
        .max(20);
    let qw = qname.len().max(20);
    let qaccw = qacc.map(|s| s.len()).unwrap_or(0).max(10);
    let taccw = th
        .hits
        .iter()
        .map(|h| h.acc.len())
        .max()
        .unwrap_or(0)
        .max(10);
    // p7_tophits_GetMaxPositionLength: max decimal-digit length of iali/jali
    // over hits with dcl[0].iali > 0, min 7.
    let posw = th
        .hits
        .iter()
        .filter_map(|h| h.dcl.first())
        .filter(|d| d.iali > 0)
        .map(|d| {
            let a = d.iali.to_string().len();
            let b = d.jali.to_string().len();
            a.max(b)
        })
        .max()
        .unwrap_or(0)
        .max(7);

    // Mirror C p7_tophits.c:1623: `#%-*s ...` where width=namew-1, value has
    // leading space (` target name`). Net effect: `#` + 19-char field = 20.
    if show_header {
        // C p7_tophits.c:1623 long_targets header:
        //   "#%-*s %-*s %-*s %-*s %s %s %*s %*s %*s %*s %*s %6s %9s %6s %5s  %s\n"
        // widths: tnamew-1, taccw, qnamew, qaccw, then "hmmfrom"/"hmm to" plain,
        // then posw x5, then %6s strand, %9s E-value, %6s score, %5s bias.
        writeln!(
            f,
            "#{tname:<tnw$} {tacc:<taccw$} {qn:<qnw$} {qacc:<qaccw$} hmmfrom hmm to {af:>posw$} {at:>posw$} {ef:>posw$} {et:>posw$} {sl:>posw$} {strand:>6} {ev:>9} {sc:>6} {bi:>5}  description of target",
            tname = " target name",
            tacc = "accession",
            qn = "query name",
            qacc = "accession",
            af = "alifrom",
            at = " ali to",
            ef = "envfrom",
            et = " env to",
            sl = length_header,
            strand = "strand",
            ev = "  E-value",
            sc = " score",
            bi = " bias",
            tnw = namew - 1,
            qnw = qw,
            taccw = taccw,
            qaccw = qaccw,
            posw = posw,
        )
        .unwrap();
        // C p7_tophits.c:1626 long_targets dash line:
        //   "#%*s %*s %*s %*s %s %s %*s %*s %*s %*s %*s %6s %9s %6s %5s %s\n"
        // Right-justified (%*s) FIXED-LENGTH dash literals padded with spaces to
        // the column width; NOT fill-character dashes. The literals are:
        //   tnamew-1 -> 19 dashes, taccw -> 10, qnamew -> 20, qaccw -> 10,
        //   hmmfrom/hmm to (%s) -> 7 each (plain), posw x5 -> 7 each,
        //   %6s -> 6, %9s -> 9, %6s -> 6, %5s -> 5, %s -> 21.
        writeln!(
            f,
            "#{tname:>tnw$} {tacc:>taccw$} {qn:>qnw$} {qacc:>qaccw$} ------- ------- {af:>posw$} {at:>posw$} {ef:>posw$} {et:>posw$} {sl:>posw$} {strand:>6} {ev:>9} {sc:>6} {bi:>5} ---------------------",
            tname = "-------------------",
            tacc = "----------",
            qn = "--------------------",
            qacc = "----------",
            af = "-------",
            at = "-------",
            ef = "-------",
            et = "-------",
            sl = "-------",
            strand = "------",
            ev = "---------",
            sc = "------",
            bi = "-----",
            tnw = namew - 1,
            qnw = qw,
            taccw = taccw,
            qaccw = qaccw,
            posw = posw,
        )
        .unwrap();
    }

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        let best = match hit.dcl.first() {
            Some(d) => d,
            None => continue,
        };
        let (hmmfrom, hmm_to, alifrom, ali_to) = if let Some(ref ad) = best.ad {
            (ad.hmmfrom, ad.hmmto, ad.sqfrom, ad.sqto)
        } else {
            (0, 0, 0, 0)
        };
        // C passes the 6-char literal "   +  " / "   -  " to %6s.
        let strand_field = if best.iali <= best.jali {
            "   +  "
        } else {
            "   -  "
        };
        let acc_s = hit.acc.as_str();
        let acc_display: &str = if acc_s.is_empty() { "-" } else { acc_s };
        let qacc_display = qacc.filter(|s| !s.is_empty()).unwrap_or("-");
        let desc_display = if hit.desc.is_empty() {
            "-"
        } else {
            hit.desc.as_str()
        };
        let ev_str = fmt_evalue(evalue_scale * c_exp_f64(hit.lnp));
        // C p7_tophits.c:1649 long_targets row:
        //   "%-*s %-*s %-*s %-*s %7d %7d %*PRId64 x5 %6s %9.2g %6.1f %5.1f  %s"
        writeln!(
            f,
            "{tname:<namew$} {tacc:<taccw$} {qn:<qw$} {qacc:<qaccw$} {hf:>7} {ht:>7} {af:>posw$} {at:>posw$} {ef:>posw$} {et:>posw$} {sl:>posw$} {strand} {ev:>9} {sc} {bi}  {desc}",
            tname = hit.name,
            tacc = acc_display,
            qn = qname,
            qacc = qacc_display,
            hf = hmmfrom,
            ht = hmm_to,
            af = alifrom,
            at = ali_to,
            ef = best.ienv,
            et = best.jenv,
            sl = hit.n,
            strand = strand_field,
            ev = ev_str,
            sc = hmmer_pure_rs::output::fmt_score(hit.score),
            bi = hmmer_pure_rs::output::fmt_bias(best.dombias),
            desc = desc_display,
            namew = namew,
            qw = qw,
            taccw = taccw,
            qaccw = qaccw,
            posw = posw,
        )
        .unwrap();
    }
    if !write_footer {
        return;
    }

    // Footer
    writeln!(f, "#").unwrap();
    writeln!(f, "# Program:         {}", program).unwrap();
    writeln!(f, "# Version:         3.4 (Aug 2023)").unwrap();
    writeln!(f, "# Pipeline mode:   {}", pipeline_mode).unwrap();
    writeln!(f, "# Query file:      {}", hmmfile.display()).unwrap();
    writeln!(f, "# Target file:     {}", seqdb.display()).unwrap();
    writeln!(f, "# Option settings: {} ", cmdline).unwrap();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| String::new());
    writeln!(f, "# Current dir:     {}", cwd).unwrap();
    let date_str = hmmer_pure_rs::output::format_hmmer_date(std::time::SystemTime::now());
    writeln!(f, "# Date:            {}", date_str).unwrap();
    writeln!(f, "# [ok]").unwrap();
}

/// Write C-nhmmscan-style Dfam tabular output (`--dfamtblout`).
///
/// This is the long-target/DNA table used by C `nhmmscan`, not the protein
/// Pfam-style two-section table used by `hmmscan --pfamtblout`.
pub(crate) fn write_nhmmer_dfamtblout<W: std::io::Write>(
    f: &mut W,
    qname: &str,
    qacc: Option<&str>,
    length_header: &str,
    th: &hmmer_pure_rs::tophits::TopHits,
    evalue_scale: f64,
) {
    use hmmer_pure_rs::tophits::P7_IS_REPORTED;

    let tnamew = th
        .hits
        .iter()
        .map(|h| h.name.len())
        .max()
        .unwrap_or(0)
        .max(20);
    let taccw = th
        .hits
        .iter()
        .map(|h| if h.acc.is_empty() { 1 } else { h.acc.len() })
        .max()
        .unwrap_or(0)
        .max(20);
    let qnamew = qname.len().max(20);
    let posw = th
        .hits
        .iter()
        .flat_map(|hit| {
            hit.dcl.iter().flat_map(|dom| {
                [
                    dom.iali.unsigned_abs() as usize,
                    dom.jali.unsigned_abs() as usize,
                    dom.ienv.unsigned_abs() as usize,
                    dom.jenv.unsigned_abs() as usize,
                    hit.n,
                ]
            })
        })
        .map(|pos| pos.to_string().len())
        .max()
        .unwrap_or(0)
        .max(7);
    let tname_hdrw = tnamew - 1;

    writeln!(f, "# hit scores").unwrap();
    writeln!(f, "# ----------").unwrap();
    writeln!(f, "#").unwrap();
    writeln!(
        f,
        "# {:<tname_hdrw$} {:<taccw$} {:<qnamew$} {:>6} {:>9} {:>5}  hmm-st  hmm-en {:>6} {:>posw$} {:>posw$} {:>posw$} {:>posw$} {:>posw$}   description of target",
        "target name",
        "acc",
        "query name",
        "bits",
        "  e-value",
        " bias",
        "strand",
        "ali-st",
        "ali-en",
        "env-st",
        "env-en",
        length_header
    )
    .unwrap();
    writeln!(
        f,
        "# {:<tname_hdrw$} {:<taccw$} {:<qnamew$} {:>6} {:>9} {:>5} ------- ------- {:>6} {:>posw$} {:>posw$} {:>posw$} {:>posw$} {:>posw$}   ---------------------",
        "-------------------",
        "-------------------",
        "-------------------",
        "------",
        "---------",
        "-----",
        "------",
        "-------",
        "-------",
        "-------",
        "-------",
        "-------"
    )
    .unwrap();

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        let Some(dom) = hit.dcl.first() else {
            continue;
        };
        let (hmmfrom, hmmto, alifrom, alito) = if let Some(ref ad) = dom.ad {
            (ad.hmmfrom, ad.hmmto, ad.sqfrom, ad.sqto)
        } else {
            (0, 0, dom.iali as usize, dom.jali as usize)
        };
        let strand = if dom.iali <= dom.jali {
            "   +  "
        } else {
            "   -  "
        };
        let acc = qacc
            .filter(|acc| !acc.is_empty())
            .or_else(|| (!hit.acc.is_empty()).then_some(hit.acc.as_str()))
            .unwrap_or("-");
        let desc = if hit.desc.is_empty() {
            "-"
        } else {
            hit.desc.as_str()
        };
        writeln!(
            f,
            "{:<tnamew$}  {:<taccw$} {:<qnamew$} {} {:>9} {} {:>7} {:>7} {} {:>posw$} {:>posw$} {:>posw$} {:>posw$} {:>posw$}   {}",
            hit.name,
            acc,
            qname,
            hmmer_pure_rs::output::fmt_score(hit.score),
            fmt_evalue(evalue_scale * c_exp_f64(hit.lnp)),
            hmmer_pure_rs::output::fmt_bias(dom.dombias),
            hmmfrom,
            hmmto,
            strand,
            alifrom,
            alito,
            dom.ienv,
            dom.jenv,
            hit.n,
            desc,
        )
        .unwrap();
    }
}

fn search_dfam_query_accession(qacc: Option<&str>) -> &str {
    qacc.filter(|acc| !acc.is_empty()).unwrap_or("-")
}

/// Write nhmmer `--aliscoresout` rows.
///
/// C stores these values in `Domain::scores_per_pos`; keep nhmmer's side-channel
/// local by recomputing the same displayed-column contribution from the
/// alignment display and configured profile when the artifact is written.
fn write_nhmmer_aliscoresout<W: std::io::Write>(
    f: &mut W,
    qname: &str,
    th: &hmmer_pure_rs::tophits::TopHits,
    gm: &Profile,
    abc: &Alphabet,
) {
    use hmmer_pure_rs::tophits::P7_IS_REPORTED;

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        let Some(dom) = hit.dcl.first() else {
            continue;
        };
        let Some(ad) = dom.ad.as_ref() else {
            continue;
        };
        write!(f, "{} {} {} {} :", qname, hit.name, dom.iali, dom.jali).unwrap();
        for score in nhmmer_alignment_scores_per_pos(ad, gm, abc) {
            match score {
                Some(score) => write!(f, " {:.3}", score).unwrap(),
                None => write!(f, " >").unwrap(),
            }
        }
        writeln!(f).unwrap();
    }
}

fn nhmmer_alignment_scores_per_pos(
    ad: &hmmer_pure_rs::tophits::AliDisplay,
    gm: &Profile,
    abc: &Alphabet,
) -> Vec<Option<f32>> {
    use hmmer_pure_rs::profile::{P7P_DD, P7P_DM, P7P_II, P7P_IM, P7P_MD, P7P_MI, P7P_MM};

    let model = ad.model.as_bytes();
    let aseq = ad.aseq.as_bytes();
    let n = model.len().min(aseq.len());
    let mut scores = vec![Some(0.0_f32); n];
    let mut j = ad.hmmfrom.saturating_sub(1);
    let mut k = 0usize;

    while k < n {
        if model[k] != b'.' && aseq[k] != b'-' {
            j += 1;
            let x = residue_code_for_alignment_score(abc, aseq[k]) as usize;
            let emission = gm.msc(j, x);
            let mm = if j == 1 { 0.0 } else { gm.tsc(j - 1, P7P_MM) };
            scores[k] = finite_aliscore_bits(emission + mm);
            k += 1;
        } else if model[k] == b'.' {
            scores[k] = None;
            let mut sc = gm.tsc(j, P7P_MI);
            k += 1;
            while k < n && model[k] == b'.' {
                scores[k] = None;
                sc += gm.tsc(j, P7P_II);
                k += 1;
            }
            sc += gm.tsc(j, P7P_IM) - gm.tsc(j, P7P_MM);
            scores[k - 1] = finite_aliscore_bits(sc);
        } else if aseq[k] == b'-' {
            scores[k] = None;
            let mut sc = gm.tsc(j, P7P_MD);
            j += 1;
            k += 1;
            while k < n && aseq[k] == b'-' {
                scores[k] = None;
                sc += gm.tsc(j, P7P_DD);
                j += 1;
                k += 1;
            }
            sc += gm.tsc(j, P7P_DM) - gm.tsc(j, P7P_MM);
            scores[k - 1] = finite_aliscore_bits(sc);
        } else {
            scores[k] = None;
            k += 1;
        }
    }

    scores
}

fn finite_aliscore_bits(score_nats: f32) -> Option<f32> {
    use hmmer_pure_rs::util::cmath::ESL_CONST_LOG2R;

    if score_nats.is_finite() {
        Some(score_nats * ESL_CONST_LOG2R as f32)
    } else {
        None
    }
}

fn residue_code_for_alignment_score(abc: &Alphabet, residue: u8) -> u8 {
    let code = abc.digitize_symbol(residue);
    if (code as usize) < abc.kp {
        code
    } else {
        abc.unknown_code()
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
    let cmdline = args.join(" ");
    let table_cmdline = normalize_nhmmer_table_cmdline(&cmdline);
    let matrix_was_requested = args
        .iter()
        .any(|arg| arg == "--mx" || arg.starts_with("--mx="));
    let mxfile_was_requested = args
        .iter()
        .any(|arg| arg == "--mxfile" || arg.starts_with("--mxfile="));
    let seed_max_depth_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_max_depth" || arg.starts_with("--seed_max_depth="));
    let seed_sc_thresh_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_sc_thresh" || arg.starts_with("--seed_sc_thresh="));
    let seed_sc_density_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_sc_density" || arg.starts_with("--seed_sc_density="));
    let seed_drop_max_len_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_drop_max_len" || arg.starts_with("--seed_drop_max_len="));
    let seed_drop_lim_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_drop_lim" || arg.starts_with("--seed_drop_lim="));
    let seed_req_pos_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_req_pos" || arg.starts_with("--seed_req_pos="));
    let seed_consens_match_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_consens_match" || arg.starts_with("--seed_consens_match="));
    let seed_ssv_length_was_requested = args
        .iter()
        .any(|arg| arg == "--seed_ssv_length" || arg.starts_with("--seed_ssv_length="));
    let args = hmmer_pure_rs::util::apply_hmmer_ncpu_env_default(args);
    let args = Args::parse_from(&args);

    if let Some(ref format) = args.tformat {
        if format.eq_ignore_ascii_case("fasta") || is_fmindex_target_format(format) {
            // FASTA is already accepted by the sequence reader's auto-detection.
        } else {
            eprintln!(
                "nhmmer --tformat={} is not implemented: supported target format assertions are fasta and fmindex",
            format
        );
            std::process::exit(1);
        }
    }
    if let Some(ref format) = args.qformat {
        if is_stockholm_query_format(format) || is_text_msa_query_format(format) {
            // Supported below by the query loader.
        } else if query_sequence_format(format).is_some() {
            // Supported below by the single-sequence query loader.
        } else {
            eprintln!(
                "nhmmer --qformat={} is not implemented: supported query format assertions are fasta, uniprot, genbank, embl, ddbj, afa, a2m, psiblast, clustal, clustallike, selex, phylip, phylips, stockholm, and pfam",
                format
            );
            std::process::exit(1);
        }
    }
    if args.dna && args.rna {
        eprintln!("Error: options --dna and --rna are mutually exclusive");
        std::process::exit(1);
    }
    if args.qsingle_seqs
        && args
            .qformat
            .as_deref()
            .is_some_and(|f| f.eq_ignore_ascii_case("hmm"))
    {
        eprintln!("--qsingle_seqs flag is incompatible with an hmm-formatted query file");
        std::process::exit(1);
    }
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

    if args.hmmfile.as_path() == Path::new("-") && args.seqdb.as_path() == Path::new("-") {
        eprintln!("Error: Either <query file> or <seqdb> may be '-' but not both");
        std::process::exit(1);
    }

    let hmms = read_query_hmms(&args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    if hmms.len() > 1 && args.seqdb.as_path() == Path::new("-") {
        eprintln!(
            "Error: target sequence file - isn't rewindable; can't search it with multiple queries"
        );
        std::process::exit(1);
    }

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

    writeln!(
        out,
        "# nhmmer :: search a DNA model, alignment, or sequence against a DNA database"
    )
    .unwrap();
    writeln!(out, "# HMMER 3.4 (Aug 2023); http://hmmer.org/").unwrap();
    writeln!(out, "# Copyright (C) 2023 Howard Hughes Medical Institute.").unwrap();
    writeln!(
        out,
        "# Freely distributed under the BSD open source license."
    )
    .unwrap();
    writeln!(
        out,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )
    .unwrap();
    writeln!(
        out,
        "# query file:                      {}",
        args.hmmfile.display()
    )
    .unwrap();
    writeln!(
        out,
        "# target sequence database:        {}",
        args.seqdb.display()
    )
    .unwrap();
    if args
        .tformat
        .as_deref()
        .is_some_and(|format| format.eq_ignore_ascii_case("fasta"))
    {
        writeln!(out, "# target format asserted:          fasta").unwrap();
    }
    if args
        .tformat
        .as_deref()
        .is_some_and(is_fmindex_target_format)
    {
        writeln!(out, "# target format asserted:          fmindex").unwrap();
    }
    if args.tblout.is_some() {
        writeln!(
            out,
            "# hits tabular output:             {}",
            args.tblout.as_ref().unwrap().display()
        )
        .unwrap();
    }
    if args.dfamtblout.is_some() {
        writeln!(
            out,
            "# hits output in Dfam format:      {}",
            args.dfamtblout.as_ref().unwrap().display()
        )
        .unwrap();
    }
    if let Some(path) = &args.ali_outfile {
        writeln!(out, "# MSA of all hits saved to file:   {}", path.display()).unwrap();
    }
    if let Some(path) = &args.aliscoresout {
        writeln!(out, "# alignment scores output:         {}", path.display()).unwrap();
    }
    if let Some(path) = &args.hmmout {
        writeln!(out, "# hmm output:                      {}", path.display()).unwrap();
    }
    if args.show_acc {
        writeln!(out, "# prefer accessions over names:    yes").unwrap();
    }
    if args.noali {
        writeln!(out, "# show alignments in output:       no").unwrap();
    }
    write_nhmmer_option_header(&mut out, &args, &cmdline);
    if args.notextw {
        writeln!(out, "# max ASCII text line length:      unlimited").unwrap();
    } else if args.textw != 120 {
        writeln!(out, "# max ASCII text line length:      {}", args.textw).unwrap();
    }
    if args.singlemx {
        writeln!(out, "# Use score matrix for 1-seq MSAs:  on").unwrap();
    }
    if matrix_was_requested {
        writeln!(out, "# subst score matrix (built-in):   {}", args.matrix).unwrap();
    }
    if mxfile_was_requested {
        writeln!(
            out,
            "# subst score matrix (file):       {}",
            args.mxfile.as_ref().unwrap().display()
        )
        .unwrap();
    }
    // Mirror C nhmmer.c:341-342 — emit alphabet assertion when flag is used.
    if args.dna {
        writeln!(out, "# input query is asserted as:      DNA").unwrap();
    }
    if args.rna {
        writeln!(out, "# input query is asserted as:      RNA").unwrap();
    }
    if let Some(format) = &args.qformat {
        writeln!(out, "# query format asserted:           {}", format).unwrap();
    }
    if let Some(w_beta) = args.w_beta {
        writeln!(out, "# window length beta value:        {}", w_beta).unwrap();
    }
    if let Some(w_length) = args.w_length {
        writeln!(out, "# window length :                  {}", w_length).unwrap();
    }
    if let Some(block_length) = args.block_length {
        writeln!(out, "# block length :                   {}", block_length).unwrap();
    }
    if args.qsingle_seqs {
        writeln!(out, "# query contains individual seqs:  on").unwrap();
    }
    if args.b1 != 110 {
        writeln!(out, "# biased comp SSV window len:      {}", args.b1).unwrap();
    }
    if args.b2 != 240 {
        writeln!(out, "# biased comp Viterbi window len:  {}", args.b2).unwrap();
    }
    if args.b3 != 1000 {
        writeln!(out, "# biased comp Forward window len:  {}", args.b3).unwrap();
    }
    if let Some(path) = &args.bgfile {
        writeln!(out, "# file with custom bg probs:       {}", path.display()).unwrap();
    }
    if seed_max_depth_was_requested {
        writeln!(
            out,
            "# FM Seed length:                  {}",
            args.seed_max_depth
        )
        .unwrap();
    }
    if seed_sc_thresh_was_requested {
        writeln!(
            out,
            "# FM score threshold (bits):       {}",
            args.seed_sc_thresh
        )
        .unwrap();
    }
    if seed_sc_density_was_requested {
        writeln!(
            out,
            "# FM score density (bits/pos):     {}",
            args.seed_sc_density
        )
        .unwrap();
    }
    if seed_drop_max_len_was_requested {
        writeln!(
            out,
            "# FM max neg-growth length:        {}",
            args.seed_drop_max_len
        )
        .unwrap();
    }
    if seed_drop_lim_was_requested {
        writeln!(
            out,
            "# FM max run drop:                 {}",
            args.seed_drop_lim
        )
        .unwrap();
    }
    if seed_req_pos_was_requested {
        writeln!(
            out,
            "# FM req positive run length:      {}",
            args.seed_req_pos
        )
        .unwrap();
    }
    if seed_consens_match_was_requested {
        writeln!(
            out,
            "# FM consec consensus match req:   {}",
            args.seed_consens_match
        )
        .unwrap();
    }
    if seed_ssv_length_was_requested {
        writeln!(
            out,
            "# FM len used for Vit window:      {}",
            args.seed_ssv_length
        )
        .unwrap();
    }
    writeln!(out, "# number of worker threads:        {}", args.cpu).unwrap();
    if let Some(stkey) = &args.restrictdb_stkey {
        writeln!(out, "# Restrict db to start at seq key: {}", stkey).unwrap();
    }
    if let Some(n) = args.restrictdb_n {
        writeln!(out, "# Restrict db to # target seqs:    {}", n).unwrap();
    }
    if let Some(ssifile) = &args.ssifile {
        writeln!(
            out,
            "# Override ssi file to:            {}",
            ssifile.display()
        )
        .unwrap();
    }
    writeln!(
        out,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )
    .unwrap();
    writeln!(out).unwrap();

    // Alignment display line width. Mirrors C nhmmer.c:571-572:
    // `textw=0` means unlimited (single-block display), otherwise --textw.
    let linewidth: usize = if args.notextw { 0 } else { args.textw };

    // Strand selection
    let do_watson = !args.crick; // top strand unless --crick only
    let do_crick = !args.watson; // bottom strand unless --watson only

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
    let mut hmmout_file = args.hmmout.as_ref().map(|p| {
        std::fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("Error creating hmm output file: {}", e);
            std::process::exit(1);
        })
    });
    for (query_idx, hmm) in hmms.iter().enumerate() {
        let abc = match (args.dna, args.rna, hmm.abc_type) {
            (true, _, hmmer_pure_rs::alphabet::AlphabetType::Dna) => Alphabet::dna(),
            (_, true, hmmer_pure_rs::alphabet::AlphabetType::Rna) => Alphabet::rna(),
            (true, _, _) => {
                eprintln!(
                    "Error reading hmm from file {}: expected DNA query HMM",
                    args.hmmfile.display()
                );
                std::process::exit(1);
            }
            (_, true, _) => {
                eprintln!(
                    "Error reading hmm from file {}: expected RNA query HMM",
                    args.hmmfile.display()
                );
                std::process::exit(1);
            }
            (_, _, hmmer_pure_rs::alphabet::AlphabetType::Dna) => Alphabet::dna(),
            (_, _, hmmer_pure_rs::alphabet::AlphabetType::Rna) => Alphabet::rna(),
            _ => {
                eprintln!("Error: Invalid alphabet type in query for nhmmer. Expect DNA or RNA.");
                std::process::exit(1);
            }
        };
        let mut bg = Bg::new(&abc);
        if let Some(path) = &args.bgfile {
            if let Err(e) = bg.read_file(&abc, path) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        // Configure bias filter HMM with model composition — matches C
        // nhmmer.c which calls p7_bg_SetFilter(bg, om->M, om->compo).
        // Without this, bg.fhmm_* are default values and filter_score
        // produces nonsense for long_target bias calculations.
        bg.set_filter(hmm.m, &hmm.compo);

        let mut gm = Profile::new(hmm.m, &abc);
        profile::profile_config(hmm, &bg, &mut gm, 400, P7_LOCAL);
        let om = OProfile::convert(&gm);

        // C nhmmer.c:1018 creates the pipeline in long-target mode. This
        // top-level pipeline only carries thresholds and counters (the
        // per-window pipelines run in long-target mode), so it is created with
        // long_target = false, as before. F1 is resolved below, after the
        // target DB is read: per C nhmmer.c:1020-1029 it is 0.03 (FM-index) /
        // 0.02 (FASTA) unless --F1 is given, and --max (exclusive with --F1)
        // never raises it.
        let mut pli = Pipeline::from_options(&pipeline_options(&args), false);
        pli.new_model(&gm);
        if let Err(e) = pli.new_model_thresholds(&hmm.cutoff) {
            eprintln!("Error: {} for model {}", e, hmm.name);
            std::process::exit(1);
        }

        writeln!(out, "Query:       {}  [M={}]", hmm.name, hmm.m).unwrap();
        if let Some(acc) = hmm.acc.as_deref() {
            if !acc.is_empty() {
                writeln!(out, "Accession:   {}", acc).unwrap();
            }
        }
        if let Some(desc) = hmm.desc.as_deref() {
            if !desc.is_empty() {
                writeln!(out, "Description: {}", desc).unwrap();
            }
        }
        out.flush().unwrap_or_else(|e| {
            eprintln!("Error writing output: {}", e);
            std::process::exit(1);
        });

        let target_db = read_target_database(&args, &abc).unwrap_or_else(|e| {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        });
        let sequences = &target_db.sequences;
        if sequences.is_empty() {
            eprintln!("Error: no sequences found in {}", args.seqdb.display());
            std::process::exit(1);
        }

        use rayon::prelude::*;

        let max_length = nhmmer_max_length(hmm, args.w_length, args.w_beta);
        let mut search_hmm = hmm.clone();
        search_hmm.max_length = max_length;
        let hmm = &search_hmm;
        if let Some(ref mut f) = hmmout_file {
            hmmer_pure_rs::hmmfile::write_hmm(f, hmm).unwrap_or_else(|e| {
                eprintln!("Error writing hmm output: {}", e);
                std::process::exit(1);
            });
        }
        // C `nhmmer.c:1020-1029`: when --F1 isn't on the command line, F1 is the
        // method default (0.03 for FM-index targets, 0.02 for FASTA), regardless
        // of --max.
        let f1 = if command_line_has_option(&cmdline, "--F1") {
            args.f1
        } else if !target_db.fm_index_records.is_empty() {
            0.03
        } else {
            0.02
        };
        pli.f1 = f1;
        let f2 = pli.f2;
        let f3 = pli.f3;
        let do_max = pli.do_max;
        let nobias = !pli.do_biasfilter;
        let nonull2 = !pli.do_null2;
        let seed = pli.seed;
        let bias_windows = NhmmerBiasWindowLengths {
            b1: args.b1,
            b2: args.b2,
            b3: args.b3,
        };
        let threshold_config = NhmmerThresholdConfig::from_pipeline(&pli);
        let fm_seed_config = NhmmerFmSeedConfig::from_args(&args);
        let effective_block_length = args.block_length.unwrap_or(NHMMER_DEFAULT_BLOCK_LENGTH);
        let fm_window_cache = precompute_c_faithful_fm_windows(
            &target_db,
            &sequences,
            hmm,
            &bg,
            max_length,
            f1,
            fm_seed_config,
        );

        // Atomic counters for pipeline filter residues, aggregated across
        // threads and per-window sub-pipelines.
        use std::sync::atomic::AtomicU64;
        let msv_counter = AtomicU64::new(0);
        let bias_counter = AtomicU64::new(0);
        let vit_counter = AtomicU64::new(0);
        let fwd_counter = AtomicU64::new(0);

        let all_hits: Vec<Result<Vec<hmmer_pure_rs::tophits::Hit>, String>> = sequences
            .par_iter()
            .enumerate()
            .map(|(seq_idx, sq)| {
                let mut hits = Vec::new();

                // Search top strand (watson)
                if do_watson {
                    let strand_msv_counter = AtomicU64::new(0);
                    let fm_windows = if let Some(cache) = fm_window_cache.as_ref() {
                        cache[seq_idx][0].clone()
                    } else {
                        fm_seed_candidate_windows_with_config(
                            &target_db,
                            seq_idx,
                            hmm,
                            &bg,
                            max_length,
                            f1,
                            false,
                            fm_seed_config,
                        )
                    };
                    let initial_windows = if target_db.fm_index_records.is_empty() {
                        fm_windows.as_deref()
                    } else {
                        Some(fm_windows.as_deref().unwrap_or(&[]))
                    };
                    let fm_context = target_db
                        .fm_index_records
                        .iter()
                        .find(|record| {
                            record.kind == 0
                                && seq_idx >= record.seq_offset
                                && seq_idx < record.seq_offset + record.seq_count
                        })
                        .map(|record| NhmmerSearchFmContext {
                            record,
                            seq_meta: &target_db.fm_sequence_meta,
                            ambiguities: &target_db.fm_ambiguities,
                            seq_idx,
                        });
                    hits.extend(search_sequence(
                        sq,
                        hmm,
                        &gm,
                        &om,
                        &bg,
                        max_length,
                        f1,
                        f2,
                        f3,
                        do_max,
                        nobias,
                        nonull2,
                        seed,
                        bias_windows,
                        threshold_config,
                        false,
                        &strand_msv_counter,
                        &bias_counter,
                        &vit_counter,
                        &fwd_counter,
                        initial_windows,
                        fm_context,
                    )?);
                    let strand_msv_count =
                        strand_msv_counter.load(std::sync::atomic::Ordering::Relaxed);
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    let strand_msv_count = if target_db.fm_index_records.is_empty()
                        && !do_max
                        && sq.n > effective_block_length
                    {
                        c_style_blocked_msv_residue_count(
                            sq,
                            hmm,
                            &om,
                            &bg,
                            max_length,
                            f1,
                            effective_block_length,
                        )
                    } else {
                        strand_msv_count
                    };
                    msv_counter.fetch_add(strand_msv_count, std::sync::atomic::Ordering::Relaxed);
                }

                // Search complement strand (crick)
                if do_crick && abc.complement.is_some() {
                    let strand_msv_counter = AtomicU64::new(0);
                    let rc_dsq = if target_db.fm_index_records.is_empty() {
                        let mut rc_dsq = sq.dsq.clone();
                        abc.revcomp(&mut rc_dsq, sq.n);
                        rc_dsq
                    } else {
                        vec![DSQ_SENTINEL, DSQ_SENTINEL]
                    };
                    let rc_sq = Sequence {
                        name: sq.name.clone(),
                        acc: sq.acc.clone(),
                        desc: sq.desc.clone(),
                        dsq: rc_dsq,
                        n: sq.n,
                        l: sq.l,
                        taxid: -1,
                    };
                    let fm_windows = if let Some(cache) = fm_window_cache.as_ref() {
                        cache[seq_idx][1].clone()
                    } else {
                        fm_seed_candidate_windows_with_config(
                            &target_db,
                            seq_idx,
                            hmm,
                            &bg,
                            max_length,
                            f1,
                            true,
                            fm_seed_config,
                        )
                    };
                    let initial_windows = if target_db.fm_index_records.is_empty() {
                        fm_windows.as_deref()
                    } else {
                        Some(fm_windows.as_deref().unwrap_or(&[]))
                    };
                    let fm_context = target_db
                        .fm_index_records
                        .iter()
                        .find(|record| {
                            record.kind == 1
                                && seq_idx >= record.seq_offset
                                && seq_idx < record.seq_offset + record.seq_count
                        })
                        .map(|record| NhmmerSearchFmContext {
                            record,
                            seq_meta: &target_db.fm_sequence_meta,
                            ambiguities: &target_db.fm_ambiguities,
                            seq_idx,
                        });
                    let mut rc_hits = search_sequence(
                        &rc_sq,
                        hmm,
                        &gm,
                        &om,
                        &bg,
                        max_length,
                        f1,
                        f2,
                        f3,
                        do_max,
                        nobias,
                        nonull2,
                        seed,
                        bias_windows,
                        threshold_config,
                        true,
                        &strand_msv_counter,
                        &bias_counter,
                        &vit_counter,
                        &fwd_counter,
                        initial_windows,
                        fm_context,
                    )?;
                    let strand_msv_count =
                        strand_msv_counter.load(std::sync::atomic::Ordering::Relaxed);
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    let strand_msv_count = if target_db.fm_index_records.is_empty()
                        && !do_max
                        && rc_sq.n > effective_block_length
                    {
                        c_style_blocked_msv_residue_count(
                            &rc_sq,
                            hmm,
                            &om,
                            &bg,
                            max_length,
                            f1,
                            effective_block_length,
                        )
                    } else {
                        strand_msv_count
                    };
                    msv_counter.fetch_add(strand_msv_count, std::sync::atomic::Ordering::Relaxed);
                    // Convert complement-strand coordinates back to forward
                    // strand. nhmmer convention (C p7_pipeline.c:1449-1456):
                    // for minus-strand hits, iali/jali and ienv/jenv are
                    // emitted in reverse order (iali > jali) so the `strand`
                    // column can be derived as iali < jali ? '+' : '-'.
                    //
                    // LOW-2 (audit 02-nhmmer-longtarget): C folds the strand
                    // flip, `seq_start`, and `window_start` into one expression
                    //   iali = seq_start - (window_start + iali) + 2
                    // inside p7_pli_postViterbi_LongTarget (p7_pipeline.c:1445).
                    // The Rust driver instead reverse-complements the target up
                    // front, applies the window->sequence offset inside
                    // `p7_pipeline_longtarget` (`+= win_start - 1`), then does the
                    // whole-sequence `sq.n - x + 1` flip here. These are
                    // algebraically identical to C precisely when
                    // `seq_start == sq.start == 1`, which is ALWAYS true for the
                    // Rust driver: it reads whole sequences (no blocked
                    // `esl_sqio_ReadWindow` streaming — see LOW-3 below), so
                    // `seq_start` never differs from 1. Verified bit-identical
                    // to C on MADE1/3box and on multi-segment FM DBs, both
                    // strands. Adopting C's single expression here would change
                    // nothing observable (seq_start is constant 1) while risking
                    // the currently-green crick coordinate parity, so the
                    // verified-equivalent two-step form is kept deliberately.
                    let fm_complement_adjust = i64::from(!target_db.fm_index_records.is_empty());
                    for hit in &mut rc_hits {
                        for dom in &mut hit.dcl {
                            // Both forward coords; ali higher first, lower second.
                            let ali_hi = sq.n as i64 - dom.iali + 1 - fm_complement_adjust;
                            let ali_lo = sq.n as i64 - dom.jali + 1 - fm_complement_adjust;
                            dom.iali = ali_hi;
                            dom.jali = ali_lo;
                            let env_hi = sq.n as i64 - dom.ienv + 1 - fm_complement_adjust;
                            let env_lo = sq.n as i64 - dom.jenv + 1 - fm_complement_adjust;
                            dom.ienv = env_hi;
                            dom.jenv = env_lo;
                            if let Some(ref mut ad) = dom.ad {
                                let ad_hi = sq.n.saturating_sub(ad.sqfrom) + 1
                                    - fm_complement_adjust as usize;
                                let ad_lo = sq.n.saturating_sub(ad.sqto) + 1
                                    - fm_complement_adjust as usize;
                                ad.sqfrom = ad_hi;
                                ad.sqto = ad_lo;
                            }
                        }
                    }
                    hits.extend(rc_hits);
                }

                for hit in &mut hits {
                    hit.seqidx = seq_idx as i64;
                }
                Ok(hits)
            })
            .collect();
        let all_hits: Vec<hmmer_pure_rs::tophits::Hit> = all_hits
            .into_iter()
            .flat_map(|result: Result<Vec<_>, String>| {
                result.unwrap_or_else(|err| {
                    eprintln!("Error: {err}");
                    std::process::exit(1);
                })
            })
            .collect();

        let mut th = TopHits::new();
        th.hits = all_hits;
        pli.n_targets = sequences.len() as u64;

        // nhmmer E-value space is in residues, not sequences. Count each strand
        // searched once (C HMMER reports this as "residues searched").
        let total_residues: usize = sequences.iter().map(|s| s.n).sum();
        let strand_multiplier = if target_db.fm_index_records.is_empty() {
            (do_watson as usize) + (do_crick as usize)
        } else {
            // C's FM-index path keeps the full top+bottom database-size
            // denominator even for --watson/--crick-only searches.
            2
        };
        let residues_searched = (total_residues * strand_multiplier.max(1)) as f64;
        let evalue_residues = args
            .z_value
            .map(|z_mb| {
                let strands = if !target_db.fm_index_records.is_empty() || (do_watson && do_crick) {
                    2.0
                } else {
                    1.0
                };
                z_mb * 1_000_000.0 * strands
            })
            .unwrap_or(residues_searched);

        // C p7_tophits_ComputeNhmmerEvalues: lnP += log(N/W) per hit, where
        // N = total residues searched (or -Z megabases, strand-adjusted) and W = window length
        // (= om->max_length). After this, evalue = exp(lnP) directly — the
        // database size is folded into lnP.
        let window_length = max_length as f64;
        // Match C p7_tophits_ComputeNhmmerEvalues exactly (hmmer/src/p7_tophits.c:796):
        //   hit.lnP += log((float)N / (float)W);  // note (float) casts before divide
        //   hit.dcl[0].lnP = hit.lnP;             // SET (not +=) dcl[0]
        //   hit.sortkey    = -1.0 * hit.lnP;      // sortkey is negative lnP
        // pre_lnP, sum_lnP, and dcl[1..] are NOT touched in C.
        //
        // Rust's sort_by_sortkey sorts ascending; C's hit_sorter_by_sortkey
        // sorts descending. Since we use sortkey = hit.lnp (not -lnp) so the
        // ascending sort puts most-significant first, we preserve that here
        // but still skip pre_lnp/sum_lnp/dcl[1..] to match C semantics.
        let nw_ratio = (evalue_residues as f32) / (window_length as f32);
        let nhmmer_ln_nw = c_log_f64(nw_ratio as f64);
        for hit in &mut th.hits {
            hit.lnp += nhmmer_ln_nw;
            hit.sortkey = hit.lnp;
            if let Some(dom0) = hit.dcl.first_mut() {
                dom0.lnp = hit.lnp;
            }
        }

        // After nhmmer adjustment, evalue = exp(lnp) directly (no × Z).
        let z = 1.0_f64;
        pli.z = residues_searched; // preserve residue count for stats output

        // Mirror C nhmmer.c flow: SortBySeqidxAndAlipos → RemoveDuplicates
        // → sort by sortkey → threshold. The positional sort lets
        // RemoveDuplicates detect adjacent-duplicate pairs.
        th.sort_by_seqidx_and_alipos();
        th.remove_duplicates();
        th.sort_by_sortkey();
        th.threshold(&pli, z, z);

        // Output — nhmmer-specific long_target format (C p7_tophits_Targets
        // with pli->long_targets = TRUE).
        let namew = th
            .hits
            .iter()
            .filter(|h| h.flags & hmmer_pure_rs::tophits::P7_IS_REPORTED != 0)
            .map(|h| h.name.len())
            .max()
            .unwrap_or(8)
            .max(8);
        let posw = th
            .hits
            .iter()
            .filter(|h| h.flags & hmmer_pure_rs::tophits::P7_IS_REPORTED != 0)
            .flat_map(|h| {
                h.dcl.iter().flat_map(|d| {
                    [d.iali, d.jali, d.ienv, d.jenv]
                        .into_iter()
                        .map(|v| v.abs().to_string().len())
                })
            })
            .max()
            .unwrap_or(6)
            .max(6);

        writeln!(out, "Scores for complete hits:").unwrap();
        writeln!(
            out,
            "  {:>9} {:>6} {:>5}  {:<namew$} {:>posw$} {:>posw$}  Description",
            "E-value",
            " score",
            " bias",
            "Sequence",
            "start",
            "end",
            namew = namew,
            posw = posw,
        )
        .unwrap();
        writeln!(
            out,
            "  {:>9} {:>6} {:>5}  {:<namew$} {:>posw$} {:>posw$}  -----------",
            "-------",
            "------",
            "-----",
            "--------",
            "-----",
            "-----",
            namew = namew,
            posw = posw,
        )
        .unwrap();

        let mut have_printed_incthresh = false;
        for hit in &th.hits {
            if hit.flags & hmmer_pure_rs::tophits::P7_IS_REPORTED == 0 {
                continue;
            }
            // Print "inclusion threshold" separator when transitioning from
            // included to reported-but-not-included hits (match C
            // p7_tophits.c:1181).
            if hit.flags & hmmer_pure_rs::tophits::P7_IS_INCLUDED == 0 && !have_printed_incthresh {
                writeln!(out, "  ------ inclusion threshold ------").unwrap();
                have_printed_incthresh = true;
            }
            let best_dom = hit.dcl.first();
            let (iali, jali) = best_dom.map(|d| (d.iali, d.jali)).unwrap_or((0, 0));
            let dom_bias_bits = best_dom.map(|d| d.dombias).unwrap_or(hit.bias);
            // Match C's "%c %9.2g %6.1f %5.1f  %-*s %*ld %*ld" — newness,
            // then E-value in %g format.
            writeln!(
                out,
                "  {} {} {}  {:<namew$} {:>posw$} {:>posw$} {}",
                fmt_evalue(c_exp_f64(hit.lnp)),
                hmmer_pure_rs::output::fmt_score(hit.score),
                hmmer_pure_rs::output::fmt_bias(dom_bias_bits),
                if args.show_acc && !hit.acc.is_empty() {
                    &hit.acc
                } else {
                    &hit.name
                },
                iali,
                jali,
                if hit.desc.is_empty() { "" } else { &hit.desc },
                namew = namew,
                posw = posw,
            )
            .unwrap();
        }

        if th.nreported == 0 {
            // C p7_tophits_Targets (p7_tophits.c:1245) writes "No hits".
            // The separate "No targets detected" message is emitted later
            // after the Annotation section header (p7_tophits.c:1471).
            writeln!(
                out,
                "\n   [No hits detected that satisfy reporting thresholds]"
            )
            .unwrap();
        }

        // Per-hit annotation block (C p7_tophits_Domains with long_targets).
        writeln!(out).unwrap();
        writeln!(out).unwrap();
        writeln!(
            out,
            // C p7_tophits.c:1277: "Annotation for each hit %s:\n" where %s is
            // " (and alignments)" or "". The literal space after "hit" stays, so
            // the --noali line is "...hit :" (space before colon) and the
            // alignment line is "...hit  (and alignments):" (colon, no space).
            "Annotation for each hit {}:",
            if args.noali { "" } else { " (and alignments)" }
        )
        .unwrap();
        // C p7_tophits.c:1471: emit "No targets detected" when nothing was
        // reported. Matches C's separate no-targets message in the Domains
        // section (distinct from the "No hits detected" message in the
        // Scores/Targets section above).
        if th.nreported == 0 {
            writeln!(
                out,
                "\n   [No targets detected that satisfy reporting thresholds]"
            )
            .unwrap();
        }
        for hit in &th.hits {
            if hit.flags & hmmer_pure_rs::tophits::P7_IS_REPORTED == 0 {
                continue;
            }
            writeln!(
                out,
                ">> {}  {}",
                if args.show_acc && !hit.acc.is_empty() {
                    &hit.acc
                } else {
                    &hit.name
                },
                if hit.desc.is_empty() { "" } else { &hit.desc }
            )
            .unwrap();
            if hit.nreported == 0 {
                writeln!(
                    out,
                    "   [No individual domains that satisfy reporting thresholds (although complete target did)]"
                )
                .unwrap();
                writeln!(out).unwrap();
                continue;
            }
            writeln!(
                out,
                "   {:>6} {:>5} {:>9} {:>9} {:>9} {:>2} {:>9} {:>9} {:>2} {:>9} {:>9}    {:>9} {:>2} {:>4}",
                "score",
                "bias",
                "  Evalue",
                "hmmfrom",
                "hmm to",
                "  ",
                " alifrom ",
                " ali to ",
                "  ",
                " envfrom ",
                " env to ",
                "  sq len ",
                "  ",
                "acc"
            )
            .unwrap();
            writeln!(
                out,
                "   {:>6} {:>5} {:>9} {:>9} {:>9} {:>2} {:>9} {:>9} {:>2} {:>9} {:>9}    {:>9} {:>2} {:>4}",
                "------",
                "-----",
                "---------",
                "-------",
                "-------",
                "  ",
                "---------",
                "---------",
                "  ",
                "---------",
                "---------",
                "---------",
                "  ",
                "----"
            )
            .unwrap();

            for dom in &hit.dcl {
                if !dom.is_reported {
                    continue;
                }
                let (hmmfrom, hmmto, sqfrom, sqto) = if let Some(ref ad) = dom.ad {
                    (ad.hmmfrom, ad.hmmto, ad.sqfrom, ad.sqto)
                } else {
                    (0, 0, 0, 0)
                };
                let hmmfrom_bracket = if hmmfrom == 1 { '[' } else { '.' };
                let hmmto_bracket = if hmmto == hmm.m { ']' } else { '.' };
                let sqfrom_bracket = if sqfrom == 1 { '[' } else { '.' };
                let sqto_bracket = if sqto as i64 == hit.n as i64 {
                    ']'
                } else {
                    '.'
                };
                let envfrom_bracket = if dom.ienv == 1 { '[' } else { '.' };
                let envto_bracket = if dom.jenv == hit.n as i64 { ']' } else { '.' };
                let env_span = (dom.jenv - dom.ienv).abs() as f32;
                let acc_val = dom.oasc / (1.0 + env_span);
                writeln!(
                    out,
                    " {} {} {} {} {:>9} {:>9} {}{} {:>9} {:>9} {}{} {:>9} {:>9} {}{} {:>9}    {}",
                    if dom.is_included { '!' } else { '?' },
                    hmmer_pure_rs::output::fmt_score(dom.bitscore),
                    hmmer_pure_rs::output::fmt_bias(dom.dombias),
                    fmt_evalue(c_exp_f64(dom.lnp)),
                    hmmfrom,
                    hmmto,
                    hmmfrom_bracket,
                    hmmto_bracket,
                    sqfrom,
                    sqto,
                    sqfrom_bracket,
                    sqto_bracket,
                    dom.ienv,
                    dom.jenv,
                    envfrom_bracket,
                    envto_bracket,
                    hit.n,
                    hmmer_pure_rs::output::fmt_width4_2(acc_val as f64),
                )
                .unwrap();
            }

            // Alignment block.
            if !args.noali {
                for dom in &hit.dcl {
                    if !dom.is_reported {
                        continue;
                    }
                    if let Some(ref ad) = dom.ad {
                        if !ad.model.is_empty() {
                            writeln!(out).unwrap();
                            writeln!(out, "  Alignment:").unwrap();
                            writeln!(
                                out,
                                "  score: {} bits",
                                hmmer_pure_rs::output::fmt_fixed1(dom.bitscore as f64)
                            )
                            .unwrap();
                            // Build CS line from hmm.cs over positions hmmfrom..=hmmto.
                            let cs_line = hmm.cs.as_deref().map(|cs: &[u8]| {
                                let mut s = String::with_capacity(ad.model.len());
                                let mut cs_idx = ad.hmmfrom;
                                for ch in ad.model.chars() {
                                    if ch == '.' {
                                        s.push('.');
                                    } else {
                                        s.push(if cs_idx < cs.len() {
                                            cs[cs_idx] as char
                                        } else {
                                            ' '
                                        });
                                        cs_idx += 1;
                                    }
                                }
                                s
                            });
                            hmmer_pure_rs::tophits::print_alidisplay_blocks(
                                &mut out,
                                &hmm.name,
                                if args.show_acc && !hit.acc.is_empty() {
                                    &hit.acc
                                } else {
                                    &hit.name
                                },
                                ad,
                                cs_line.as_deref(),
                                linewidth,
                            );
                        }
                    }
                }
            }
            writeln!(out).unwrap();
        }

        // Internal pipeline statistics summary.
        writeln!(out).unwrap();
        writeln!(out).unwrap();
        writeln!(out, "Internal pipeline statistics summary:").unwrap();
        writeln!(out, "-------------------------------------").unwrap();
        writeln!(
            out,
            "Query model(s):                            {}  ({} nodes)",
            1, hmm.m
        )
        .unwrap();
        writeln!(
            out,
            "Target sequences:                          {}  ({} residues searched)",
            sequences.len(),
            residues_searched as u64
        )
        .unwrap();
        let msv_count = msv_counter.load(std::sync::atomic::Ordering::Relaxed);
        let bias_count = bias_counter.load(std::sync::atomic::Ordering::Relaxed);
        let vit_count = vit_counter.load(std::sync::atomic::Ordering::Relaxed);
        let fwd_count = fwd_counter.load(std::sync::atomic::Ordering::Relaxed);
        // pos_output = sum of aligned residues across reported domains
        // (matches C p7_pipeline.c:1985 `pli->pos_output / nres`).
        let mut pos_output: u64 = 0;
        for hit in &th.hits {
            if hit.flags & hmmer_pure_rs::tophits::P7_IS_REPORTED == 0 {
                continue;
            }
            for dom in &hit.dcl {
                if dom.is_reported {
                    pos_output += ((dom.jali - dom.iali).abs() + 1) as u64;
                }
            }
        }
        let denom = residues_searched.max(1.0);
        let g3 = |v: f64| -> String { fmt_g3(v) };
        writeln!(
            out,
            "Residues passing SSV filter: {:>15}  ({}); expected ({})",
            msv_count,
            g3(msv_count as f64 / denom),
            g3(pli.f1)
        )
        .unwrap();
        writeln!(
            out,
            "Residues passing bias filter:{:>15}  ({}); expected ({})",
            bias_count,
            g3(bias_count as f64 / denom),
            g3(pli.f1)
        )
        .unwrap();
        writeln!(
            out,
            "Residues passing Vit filter: {:>15}  ({}); expected ({})",
            vit_count,
            g3(vit_count as f64 / denom),
            g3(pli.f2)
        )
        .unwrap();
        writeln!(
            out,
            "Residues passing Fwd filter: {:>15}  ({}); expected ({})",
            fwd_count,
            g3(fwd_count as f64 / denom),
            g3(pli.f3)
        )
        .unwrap();
        writeln!(
            out,
            "Total number of hits:        {:>15}  ({})",
            th.nreported,
            g3(pos_output as f64 / denom)
        )
        .unwrap();
        // Run-time footer (`# CPU time:` / `# Mc/sec:`) is intentionally
        // suppressed for determinism, matching the hmmsearch/phmmer/hmmscan/
        // jackhmmer Rust programs (which also omit these non-deterministic
        // timing lines). C HMMER prints them, but the Rust ports do not.

        // Tblout
        if let Some(ref mut f) = tblout_file {
            write_nhmmer_tblout(
                f,
                "nhmmer",
                "SEARCH",
                &hmm.name,
                hmm.acc.as_deref(),
                &th,
                &args.hmmfile,
                &args.seqdb,
                &table_cmdline,
                query_idx == 0,
                query_idx + 1 == hmms.len(),
                1.0,
                " sq len",
            );
        }
        if let Some(ref mut f) = dfamtblout_file {
            let qacc = search_dfam_query_accession(hmm.acc.as_deref());
            write_nhmmer_dfamtblout(f, &hmm.name, Some(qacc), "sq-len", &th, 1.0);
        }
        if let Some(ref mut f) = aliscores_file {
            write_nhmmer_aliscoresout(f, &hmm.name, &th, &gm, &abc);
        }
        if let Some(ref mut f) = ali_file {
            if let Some(mut msa) =
                // p7_DEFAULT (nhmmer.c:1174): unused consensus columns are dropped.
                hmmer_pure_rs::tophits::included_alignment(
                    &th, &abc, hmm.m, None, false, &hmm.name,
                )
            {
                msa.acc = hmm.acc.clone();
                msa.desc = hmm.desc.clone();
                msa.author = Some("nhmmer (HMMER 3.4)".to_string());
                // nhmmer.c:1181-1182: Stockholm (200-column blocks) when
                // textw > 0, Pfam (one unwrapped block) under --notextw.
                let textw = if args.notextw { 0 } else { args.textw };
                crate::subcmd::jackhmmer::write_tophits_alignment_msa_stockholm(f, &msa, textw);
                writeln!(
                    out,
                    "# Alignment of {} hits satisfying inclusion thresholds saved to: {}",
                    msa.nseq,
                    args.ali_outfile.as_ref().unwrap().display()
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "# No hits satisfy inclusion thresholds; no alignment saved"
                )
                .unwrap();
            }
        }
        writeln!(out, "//").unwrap();
    }

    writeln!(out, "[ok]").unwrap();
    std::process::ExitCode::SUCCESS
}

fn write_nhmmer_option_header(out: &mut dyn Write, args: &Args, cmdline: &str) {
    if command_line_has_option(cmdline, "-E") {
        writeln!(
            out,
            "# sequence reporting threshold:    E-value <= {}",
            fmt_g(args.e_value)
        )
        .unwrap();
    }
    if let Some(score) = args.score_threshold {
        writeln!(
            out,
            "# sequence reporting threshold:    score >= {}",
            fmt_g(score)
        )
        .unwrap();
    }
    if command_line_has_option(cmdline, "--incE") {
        writeln!(
            out,
            "# sequence inclusion threshold:    E-value <= {}",
            fmt_g(args.inc_e)
        )
        .unwrap();
    }
    if let Some(score) = args.inc_t {
        writeln!(
            out,
            "# sequence inclusion threshold:    score >= {}",
            fmt_g(score)
        )
        .unwrap();
    }
    if args.cut_ga {
        writeln!(out, "# model-specific thresholding:     GA cutoffs").unwrap();
    }
    if args.cut_nc {
        writeln!(out, "# model-specific thresholding:     NC cutoffs").unwrap();
    }
    if args.cut_tc {
        writeln!(out, "# model-specific thresholding:     TC cutoffs").unwrap();
    }
    if args.max {
        writeln!(
            out,
            "# Max sensitivity mode:            on [all heuristic filters off]"
        )
        .unwrap();
    }
    if command_line_has_option(cmdline, "--F1") {
        writeln!(out, "# SSV filter P threshold:       <= {}", fmt_g(args.f1)).unwrap();
    }
    if command_line_has_option(cmdline, "--F2") {
        writeln!(out, "# Vit filter P threshold:       <= {}", fmt_g(args.f2)).unwrap();
    }
    if command_line_has_option(cmdline, "--F3") {
        writeln!(out, "# Fwd filter P threshold:       <= {}", fmt_g(args.f3)).unwrap();
    }
    if args.nobias {
        writeln!(out, "# biased composition HMM filter:   off").unwrap();
    }
    if args.nonull2 {
        writeln!(out, "# null2 bias corrections:          off").unwrap();
    }
    if args.watson {
        writeln!(out, "# search only top strand:          on").unwrap();
    }
    if args.crick {
        writeln!(out, "# search only bottom strand:       on").unwrap();
    }
    if let Some(z) = args.z_value {
        writeln!(out, "# database size is set to:         {:.1} Mb", z).unwrap();
    }
    if command_line_has_option(cmdline, "--seed") {
        if args.seed == 0 {
            writeln!(out, "# random number seed:              one-time arbitrary").unwrap();
        }
        writeln!(out, "# random number seed set to:       {}", args.seed).unwrap();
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

fn normalize_nhmmer_table_cmdline(cmdline: &str) -> String {
    let mut tokens = cmdline.split_whitespace();
    match (tokens.next(), tokens.next()) {
        (Some(_wrapper), Some("nhmmer")) => {
            let rest = tokens.collect::<Vec<_>>();
            if rest.is_empty() {
                "nhmmer".to_string()
            } else {
                format!("nhmmer {}", rest.join(" "))
            }
        }
        _ => cmdline.to_string(),
    }
}

fn read_hmms(
    path: &std::path::Path,
) -> hmmer_pure_rs::errors::HmmerResult<Vec<hmmer_pure_rs::Hmm>> {
    if path == std::path::Path::new("-") {
        hmmfile::read_hmms_auto(BufReader::new(std::io::stdin().lock()))
    } else {
        hmmfile::read_hmm_file_auto(path)
    }
}

fn read_query_hmms(args: &Args) -> Result<Vec<hmmer_pure_rs::Hmm>, String> {
    if args.qsingle_seqs {
        return match read_query_sequence_hmms(
            args,
            args.qformat.as_deref().and_then(query_sequence_format),
            true,
        ) {
            Ok(hmms) => Ok(hmms),
            Err(seq_err) => match read_hmms(&args.hmmfile) {
                Ok(_) => Err(
                    "--qsingle_seqs flag is incompatible with an hmm-formatted query file"
                        .to_string(),
                ),
                Err(_) => Err(seq_err),
            },
        };
    }

    match args.qformat.as_deref() {
        Some(format) if is_stockholm_query_format(format) => read_query_msa_hmms(args),
        Some(format) if is_text_msa_query_format(format) => read_query_msa_hmms(args),
        Some(format) if query_sequence_format(format).is_some() => {
            read_query_sequence_hmms(args, query_sequence_format(format), true)
        }
        Some(format) => Err(format!(
            "nhmmer --qformat={} is not implemented: supported query format assertions are fasta, uniprot, genbank, embl, ddbj, afa, a2m, psiblast, clustal, clustallike, selex, phylip, phylips, stockholm, and pfam",
            format
        )),
        None => match read_hmms(&args.hmmfile) {
            Ok(hmms) => Ok(hmms),
            Err(hmm_err) => {
                if args.hmmfile == std::path::Path::new("-") {
                    Err(
                        "Must specify query file format (--qformat) to read <query file> from stdin ('-')"
                            .to_string(),
                    )
                } else {
                    match read_query_msa_hmms(args) {
                        Ok(hmms) => Ok(hmms),
                        Err(msa_err) => read_query_sequence_hmms(args, None, false).map_err(
                            |seq_err| {
                                format!("Error reading query file: {hmm_err}; {msa_err}; {seq_err}")
                            },
                        ),
                    }
                }
            }
        },
    }
}

fn read_query_sequence_hmms(
    args: &Args,
    format: Option<sequence::SequenceFormat>,
    explicit_format: bool,
) -> Result<Vec<Hmm>, String> {
    let bytes = read_query_file_bytes(&args.hmmfile)
        .map_err(|e| format!("Error reading query sequence file: {e}"))?;
    let abc_type = if args.dna {
        AlphabetType::Dna
    } else if args.rna {
        AlphabetType::Rna
    } else if format == Some(sequence::SequenceFormat::Fasta) || format.is_none() {
        guess_fasta_alphabet(&bytes)?
    } else {
        return Err(
            "Unable to guess alphabet for query sequence file; please specify --dna or --rna"
                .to_string(),
        );
    };
    if abc_type != AlphabetType::Dna && abc_type != AlphabetType::Rna {
        return Err(
            "Error: Invalid alphabet type in query for nhmmer. Expect DNA or RNA.".to_string(),
        );
    }

    let abc = Alphabet::new(abc_type);
    let mut sqf = sequence::SeqFile::new(std::io::Cursor::new(bytes), abc.clone());
    if let Some(format) = format {
        sqf = sqf.with_format(format);
    } else {
        sqf = sqf.with_fasta_only();
    }
    let format_name = format.map_or("FASTA", |format| match format {
        sequence::SequenceFormat::Fasta => "FASTA",
        sequence::SequenceFormat::UniProt => "UniProt",
        sequence::SequenceFormat::GenBank => "GenBank",
        sequence::SequenceFormat::Embl => "EMBL",
        sequence::SequenceFormat::Ddbj => "DDBJ",
        sequence::SequenceFormat::Stockholm => "Stockholm",
    });
    let mut sequences = Vec::new();
    let mut sq = Sequence::new();
    while sqf
        .read(&mut sq)
        .map_err(|e| format!("Error reading {format_name} query file: {e}"))?
    {
        sequences.push(sq.clone());
        sq.reuse();
    }
    if sequences.is_empty() {
        return Err(format!(
            "Error reading {format_name} query file: no sequences found in {}",
            args.hmmfile.display()
        ));
    }
    if !explicit_format && fasta_queries_are_alignment_ambiguous(&sequences) {
        return Err(
            "Query file type could be either aligned or unaligned; please specify (--qformat [afa|fasta])"
                .to_string(),
        );
    }

    let bg = nhmmer_query_bg(args, &abc)?;
    let builder = nhmmer_builder(args, &abc, &bg)?;
    sequences
        .iter()
        .map(|seq| {
            // p7_SingleBuilder(), nhmmer.c:905.
            let hmm = builder
                .single_builder(&seq.name, &seq.dsq, seq.n, &abc, &bg)
                .map_err(|e| format!("Error: build failed: {e}"))?;
            // Note: unlike hmmbuild.c:966, nhmmer never sets eff_nseq after
            // p7_SingleBuilder, so the written model carries no EFFN line.
            Ok(hmm)
        })
        .collect()
}

fn read_query_file_bytes(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    if path == std::path::Path::new("-") {
        std::io::stdin().lock().read_to_end(&mut bytes)?;
    } else {
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    }
    Ok(bytes)
}

fn fasta_queries_are_alignment_ambiguous(sequences: &[Sequence]) -> bool {
    sequences.len() > 1
        && sequences
            .first()
            .is_some_and(|first| sequences.iter().all(|seq| seq.n == first.n))
}

fn guess_fasta_alphabet(bytes: &[u8]) -> Result<AlphabetType, String> {
    let mut counts = [0usize; 256];
    let mut total = 0usize;
    let mut in_header = false;
    let mut at_line_start = true;

    for &raw in bytes {
        if at_line_start && raw == b'>' {
            in_header = true;
            at_line_start = false;
            continue;
        }
        if raw == b'\n' || raw == b'\r' {
            in_header = false;
            at_line_start = true;
            continue;
        }
        if in_header {
            at_line_start = false;
            continue;
        }
        at_line_start = false;
        if raw.is_ascii_whitespace() {
            continue;
        }
        if raw == b'-' || raw == b'.' || raw == b'_' || raw == b'~' {
            continue;
        }
        if raw.is_ascii_alphabetic() {
            let ch = raw.to_ascii_uppercase();
            counts[ch as usize] += 1;
            total += 1;
        }
    }

    if total == 0 {
        return Err("Unable to guess alphabet for empty query sequence file".to_string());
    }

    let idx = |ch: u8| ch as usize;
    let a = counts[idx(b'A')];
    let c = counts[idx(b'C')];
    let g = counts[idx(b'G')];
    let t = counts[idx(b'T')];
    let u = counts[idx(b'U')];
    let n = counts[idx(b'N')] + counts[idx(b'X')];
    let dna_iupac = b"RYMKSWHBVD"
        .iter()
        .map(|&ch| counts[idx(ch)])
        .sum::<usize>();
    let dna_core = a + c + g + t + n + dna_iupac;
    let rna_core = a + c + g + u + n + dna_iupac;
    let frac = |count: usize| count as f64 / total as f64;

    if frac(dna_core) >= 0.98 && u == 0 {
        return Ok(AlphabetType::Dna);
    }
    if frac(rna_core) >= 0.98 && t == 0 {
        return Ok(AlphabetType::Rna);
    }
    Err(
        "Unable to guess alphabet for query sequence file; please specify --dna or --rna"
            .to_string(),
    )
}

fn is_stockholm_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("stockholm")
        || format.eq_ignore_ascii_case("sto")
        || format.eq_ignore_ascii_case("pfam")
}

fn query_sequence_format(format: &str) -> Option<sequence::SequenceFormat> {
    sequence::SequenceFormat::from_name(format)
}

fn read_query_msa_hmms(args: &Args) -> Result<Vec<hmmer_pure_rs::Hmm>, String> {
    let mut msas = match args.qformat.as_deref() {
        Some(format) if is_text_msa_query_format(format) => {
            read_text_msa_query(format, &args.hmmfile)
                .map_err(|e| format!("Error reading MSA query file: {e}"))?
        }
        _ => read_stockholm_query(&args.hmmfile)
            .map_err(|e| format!("Error reading MSA query file: {e}"))?,
    };
    if msas.is_empty() {
        return Err(format!(
            "Error reading MSA query file: no alignments found in {}",
            args.hmmfile.display()
        ));
    }

    let msa_count = msas.len();
    let mut unnamed = 0usize;
    for (idx, alignment) in msas.iter_mut().enumerate() {
        if alignment.name.is_empty() {
            if msa_count > 1 {
                return Err(format!(
                    "Name annotation is required for each alignment in a multi MSA query file; failed on #{}",
                    idx + 1
                ));
            }
            alignment.name = query_name_from_path(&args.hmmfile);
            unnamed += 1;
        }
    }
    if unnamed > 1 {
        return Err("Error assigning names to query alignments".to_string());
    }

    let first_abc_type = if args.dna {
        AlphabetType::Dna
    } else if args.rna {
        AlphabetType::Rna
    } else {
        guess_msa_alphabet(&msas[0])?
    };
    if first_abc_type != AlphabetType::Dna && first_abc_type != AlphabetType::Rna {
        return Err(
            "Error: Invalid alphabet type in query for nhmmer. Expect DNA or RNA.".to_string(),
        );
    }
    let abc = Alphabet::new(first_abc_type);
    let bg = nhmmer_query_bg(args, &abc)?;
    // nhmmer.c:887-894 sets the score system whenever a single sequence may
    // need it: --qsingle_seqs, or an MSA of one sequence under --singlemx.
    let single_builder = if args.singlemx || args.mxfile.is_some() {
        Some(nhmmer_builder(args, &abc, &bg)?)
    } else {
        None
    };

    let mut hmms = Vec::with_capacity(msas.len());
    for alignment in &msas {
        if args.dna && guess_msa_alphabet(alignment)? != AlphabetType::Dna {
            return Err(format!(
                "Error reading alignment from file {}: expected DNA query alignment",
                args.hmmfile.display()
            ));
        }
        if args.rna && guess_msa_alphabet(alignment)? != AlphabetType::Rna {
            return Err(format!(
                "Error reading alignment from file {}: expected RNA query alignment",
                args.hmmfile.display()
            ));
        }
        let hmm = if args.singlemx && alignment.nseq == 1 {
            build_nhmmer_singlemx_msa_hmm(alignment, &abc, &bg, single_builder.as_ref().unwrap())?
        } else {
            builder::build_hmm_from_msa_with_prior(
                alignment,
                &abc,
                &bg,
                0.5,
                0.5,
                // nhmmer has no --hand: p7_Builder always uses the fast
                // (--symfrac) architecture, even for A2M queries whose reader
                // supplies an implied RF line.
                false,
                builder::RelativeWeighting::PositionBased,
                builder::EffectiveSeqNumber::Entropy {
                    target_re: None,
                    target_sigma: Some(45.0),
                },
                PriorStrategy::Default,
                CalibrationConfig::default(),
                args.seed,
            )
            // nhmmer.c:933: p7_Fail("build failed: %s", builder->errbuf).
            .map_err(|e| format!("Error: build failed: {e}"))?
        };
        hmms.push(hmm);
    }
    Ok(hmms)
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

/// Port of nhmmer.c:877-894: create the builder, give it the window settings,
/// and set its score system from `--mxfile` or the `--mx` built-in.
///
/// Note the builder is `p7_builder_Create(NULL, abc)` (nhmmer.c:878), i.e. `go`
/// is NULL, so it keeps the default seed 42 and the default EmL..Eft
/// calibration config. nhmmer's own `--seed` is *not* threaded into the query
/// model builder in C, and must not be here either.
fn nhmmer_builder(args: &Args, abc: &Alphabet, bg: &Bg) -> Result<Builder, String> {
    let mut builder = Builder::new(abc.abc_type).with_window(args.w_length, args.w_beta);
    let result = if args.mxfile.is_some() {
        builder.set_score_system(args.mxfile.as_deref(), args.popen, args.pextend, bg, abc)
    } else {
        builder.load_score_system(&args.matrix, args.popen, args.pextend, bg, abc)
    };
    result.map_err(|e| format!("\nError: Failed to set single query seq score system:\n{e}\n"))?;
    Ok(builder)
}

fn build_nhmmer_singlemx_msa_hmm(
    alignment: &msa::Msa,
    abc: &Alphabet,
    bg: &Bg,
    builder: &Builder,
) -> Result<Hmm, String> {
    let mut dsq = vec![DSQ_SENTINEL];
    for &sym in &alignment.aseq[0] {
        if matches!(sym, b'-' | b'.' | b'_' | b'~') || sym.is_ascii_whitespace() {
            continue;
        }
        let code = abc.digitize_symbol(sym);
        if !abc.is_residue(code) {
            return Err(format!(
                "Error: nhmmer --singlemx sequence contains non-residue '{}'",
                sym as char
            ));
        }
        dsq.push(code);
    }
    if dsq.len() == 1 {
        return Err("Error: nhmmer --singlemx requires at least one residue".to_string());
    }
    dsq.push(DSQ_SENTINEL);
    let name = if !alignment.name.is_empty() {
        alignment.name.as_str()
    } else {
        alignment.sqname[0].as_str()
    };
    // p7_SingleBuilder(), nhmmer.c:931.
    let mut hmm = builder
        .single_builder(name, &dsq, dsq.len() - 2, abc, bg)
        .map_err(|e| format!("Error: build failed: {e}"))?;
    if let Some(ref acc) = alignment.acc {
        hmm.acc = Some(acc.clone());
        hmm.flags |= p7hmm::P7H_ACC;
    }
    if let Some(ref desc) = alignment.desc {
        hmm.desc = Some(desc.clone());
        hmm.flags |= p7hmm::P7H_DESC;
    }
    Ok(hmm)
}

fn is_afa_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("afa")
        || format.eq_ignore_ascii_case("afasta")
        || format.eq_ignore_ascii_case("alignedfasta")
        || format.eq_ignore_ascii_case("aligned-fasta")
}

fn is_a2m_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("a2m")
}

fn is_psiblast_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("psiblast")
}

fn is_clustal_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("clustal") || format.eq_ignore_ascii_case("clustallike")
}

fn is_selex_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("selex")
}

fn is_phylip_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("phylip")
}

fn is_phylips_query_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("phylips")
}

fn is_text_msa_query_format(format: &str) -> bool {
    is_afa_query_format(format)
        || is_a2m_query_format(format)
        || is_psiblast_query_format(format)
        || is_clustal_query_format(format)
        || is_selex_query_format(format)
        || is_phylip_query_format(format)
        || is_phylips_query_format(format)
}

fn read_stockholm_query(
    path: &std::path::Path,
) -> hmmer_pure_rs::errors::HmmerResult<Vec<msa::Msa>> {
    if path == std::path::Path::new("-") {
        msa::read_stockholm_from_reader(BufReader::new(std::io::stdin().lock()))
    } else {
        msa::read_stockholm(path)
    }
}

fn read_text_msa_query(format: &str, path: &std::path::Path) -> Result<Vec<msa::Msa>, String> {
    let bytes = read_query_file_bytes(path)
        .map_err(|e| format!("Error reading {} file: {e}", format.to_ascii_uppercase()))?;
    let mut reader = std::io::Cursor::new(bytes);
    let name = query_name_from_path(path);
    let result = if is_a2m_query_format(format) {
        msa::read_a2m_from_reader(&mut reader, name)
    } else if is_afa_query_format(format) {
        msa::read_afa_from_reader(&mut reader, name)
    } else if is_psiblast_query_format(format) {
        msa::read_psiblast_from_reader(&mut reader, name)
    } else if is_clustal_query_format(format) {
        msa::read_clustal_from_reader(&mut reader, name)
    } else if is_selex_query_format(format) {
        msa::read_selex_from_reader(&mut reader, name)
    } else if is_phylip_query_format(format) {
        msa::read_phylip_from_reader(&mut reader, name)
    } else if is_phylips_query_format(format) {
        msa::read_phylips_from_reader(&mut reader, name)
    } else {
        unreachable!("unsupported text MSA query format {format}")
    };
    result.map_err(|e| e.to_string())
}

fn query_name_from_path(path: &std::path::Path) -> String {
    if path == std::path::Path::new("-") {
        return "Query".to_string();
    }
    path.file_stem()
        .or_else(|| path.file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "Query".to_string())
}

fn guess_msa_alphabet(msa: &msa::Msa) -> Result<AlphabetType, String> {
    let mut counts = [0usize; 256];
    let mut total = 0usize;
    for row in &msa.aseq {
        for &raw in row {
            if matches!(raw, b'-' | b'.' | b'_' | b'~') || raw.is_ascii_whitespace() {
                continue;
            }
            let ch = raw.to_ascii_uppercase();
            counts[ch as usize] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return Err("Unable to guess alphabet for empty query alignment".to_string());
    }

    let idx = |ch: u8| ch as usize;
    let a = counts[idx(b'A')];
    let c = counts[idx(b'C')];
    let g = counts[idx(b'G')];
    let t = counts[idx(b'T')];
    let u = counts[idx(b'U')];
    let n = counts[idx(b'N')] + counts[idx(b'X')];
    let dna_iupac = b"RYMKSWHBVD"
        .iter()
        .map(|&ch| counts[idx(ch)])
        .sum::<usize>();
    let dna_core = a + c + g + t + n + dna_iupac;
    let rna_core = a + c + g + u + n + dna_iupac;
    let frac = |count: usize| count as f64 / total as f64;

    if frac(dna_core) >= 0.98 && u == 0 {
        return Ok(AlphabetType::Dna);
    }
    if frac(rna_core) >= 0.98 && t == 0 {
        return Ok(AlphabetType::Rna);
    }
    Err("Unable to guess alphabet for query alignment; please specify --dna or --rna".to_string())
}

fn open_target_seq_file(
    path: &Path,
    abc: &Alphabet,
    tformat: Option<&str>,
) -> hmmer_pure_rs::errors::HmmerResult<sequence::SeqFile<Box<dyn std::io::Read>>> {
    if tformat.is_some_and(|format| format.eq_ignore_ascii_case("fasta")) {
        sequence::open_fasta_seq_file(path, abc)
    } else {
        sequence::open_seq_file(path, abc)
    }
}

fn read_target_database(args: &Args, abc: &Alphabet) -> Result<NhmmerTargetDb, String> {
    let path = &args.seqdb;
    let tformat = args.tformat.as_deref();
    if tformat.is_some_and(|format| format.eq_ignore_ascii_case("fasta"))
        && path != Path::new("-")
        && path_looks_like_makehmmerdb_target(path)
    {
        return Err(format!(
            "Unable to guess alphabet for target sequence database file {}",
            path.display()
        ));
    }
    if tformat.is_some_and(is_fmindex_target_format) {
        if args.restrictdb_stkey.is_some() || args.restrictdb_n.is_some() || args.ssifile.is_some()
        {
            return Err("restricted database options require FASTA targets".to_string());
        }
        reject_fmindex_max(args.max)?;
        return read_makehmmerdb_target_database(path, abc);
    }

    let restrict_requested =
        args.restrictdb_stkey.is_some() || args.restrictdb_n.is_some() || args.ssifile.is_some();
    if !restrict_requested && tformat.is_none() && path != Path::new("-") {
        let mut magic = [0u8; 8];
        if std::fs::File::open(path)
            .and_then(|mut file| file.read_exact(&mut magic))
            .is_ok()
            && magic == *b"HMMERDB\0"
        {
            reject_fmindex_max(args.max)?;
            return read_makehmmerdb_target_database(path, abc);
        }

        if is_likely_raw_makehmmerdb_c_stream(&magic) {
            reject_fmindex_max(args.max)?;
            return read_makehmmerdb_target_database(path, abc);
        }
    }

    let mut sqf = if let Some(stkey) = args.restrictdb_stkey.as_deref() {
        crate::subcmd::hmmsearch::open_restricted_target_seq_file(
            path,
            abc,
            tformat,
            stkey,
            args.ssifile.as_deref(),
        )?
    } else {
        open_target_seq_file(path, abc, tformat).map_err(|e| e.to_string())?
    };
    let mut sequences = Vec::new();
    let mut sq = Sequence::new();
    let mut restrict_seen = 0usize;
    while sqf.read(&mut sq).map_err(|e| e.to_string())? {
        if args
            .restrictdb_n
            .is_some_and(|limit| restrict_seen >= limit)
        {
            break;
        }
        restrict_seen += 1;
        sequences.push(sq.clone());
        sq.reuse();
    }
    Ok(NhmmerTargetDb {
        sequences,
        fm_sequence_meta: Vec::new(),
        fm_ambiguities: Vec::new(),
        fm_index_records: Vec::new(),
    })
}

fn path_looks_like_makehmmerdb_target(path: &Path) -> bool {
    let mut magic = [0u8; 8];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && (magic == *b"HMMERDB\0" || is_likely_raw_makehmmerdb_c_stream(&magic))
}

fn reject_fmindex_max(do_max: bool) -> Result<(), String> {
    if do_max {
        Err("--max flag is incompatible with the fmindex target type".to_string())
    } else {
        Ok(())
    }
}

fn is_fmindex_target_format(format: &str) -> bool {
    format.eq_ignore_ascii_case("fmindex")
        || format.eq_ignore_ascii_case("fm")
        || format.eq_ignore_ascii_case("hmmerdb")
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
    use hmmer_pure_rs::fm_index::FmIndex;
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
        );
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

        let (_, _, _, _, seq_meta, ambiguities) =
            read_makehmmerdb_c_metadata_payload(&mut cursor).unwrap();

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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
                target_start: 1,
                fm_start: 0,
                length: 8,
            },
            NhmmerFmSequenceMeta {
                name: "s1".to_string(),
                acc: String::new(),
                desc: String::new(),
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
                target_start: 1,
                fm_start: 0,
                length: 8,
            },
            NhmmerFmSequenceMeta {
                name: "s1".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
                ssv_length: text.len(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
        let abc = Alphabet::new(AlphabetType::Dna);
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
            sequences: vec![seq],
            fm_sequence_meta: vec![NhmmerFmSequenceMeta {
                name: "target".to_string(),
                acc: String::new(),
                desc: String::new(),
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
    fn nhmmer_longtarget_split_uses_per_domain_bit_cutoff_flags() {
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

        assert_eq!(failed_domain_hit.flags & P7_IS_REPORTED, 0);
        assert_eq!(failed_domain_hit.flags & P7_IS_INCLUDED, 0);
        assert!(failed_domain_hit.flags & P7_IS_DROPPED != 0);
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
        assert_eq!(target_cutoff_failed_hit.nreported, 0);
        assert_eq!(target_cutoff_failed_hit.nincluded, 0);
    }

    #[test]
    fn nhmmer_fm_empty_window_list_does_not_fallback_to_full_sequence_scan() {
        let abc = Alphabet::new(AlphabetType::Dna);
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
        profile::profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL);
        let om = OProfile::convert(&gm);
        let threshold_config = NhmmerThresholdConfig::from_pipeline(&Pipeline::new());
        let msv_counter = std::sync::atomic::AtomicU64::new(0);
        let bias_counter = std::sync::atomic::AtomicU64::new(0);
        let vit_counter = std::sync::atomic::AtomicU64::new(0);
        let fwd_counter = std::sync::atomic::AtomicU64::new(0);

        let hits = p7_pipeline_longtarget(
            &seq,
            &hmm,
            &gm,
            &om,
            &bg,
            20,
            0.02,
            0.003,
            0.00003,
            false,
            false,
            false,
            42,
            NhmmerBiasWindowLengths::default(),
            threshold_config,
            false,
            &msv_counter,
            &bias_counter,
            &vit_counter,
            &fwd_counter,
            Some(&[]),
            None,
        );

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
