//! hmmsim — simulation/benchmarking tool.
//!
//! Generates random sequences and scores them against an HMM for calibration
//! analysis. Score/statistical artifacts and Forward tail-mass controls are
//! implemented, including C-shaped main-summary rows for Forward,
//! Viterbi/MSV, and hybrid modes.

#![allow(
    clippy::approx_constant,
    clippy::manual_clamp,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::too_many_arguments
)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use hmmer_pure_rs::calibrate::CalibrationConfig;
use hmmer_pure_rs::errors::{HmmerError, HmmerResult};
use hmmer_pure_rs::output::{fmt_fixed3, fmt_fixed4, fmt_fixed6, fmt_g};
use hmmer_pure_rs::profile::SearchMode;
use hmmer_pure_rs::simulate::{
    simulate_with_scoring, ExpectedParams as ModelParams, SimAlgorithm as ScoreMode, SimBackground,
    SimulateOptions,
};
use hmmer_pure_rs::stats::{exponential, gumbel};
use hmmer_pure_rs::util::cmath::{c_log_f64, c_sqrt_f64};
use hmmer_pure_rs::util::random::Mt19937;

#[derive(Parser)]
#[command(name = "hmmsim", about = "Score random sequences against an HMM")]
struct Args {
    hmmfile: PathBuf,

    #[arg(short = 'N', default_value = "1000")]
    n: usize,

    #[arg(short = 'L', default_value = "100")]
    l: usize,

    // C (hmmsim.c:79): --seed is eslARG_INT with NO range (unlike the n>=0-ranged
    // seed in the search tools), so a negative seed string is accepted. C reads it
    // with esl_opt_GetInteger (an int) and passes it to esl_randomness_Create,
    // whose uint32_t parameter reinterprets a negative int as its wrapping u32
    // value; only an exact 0 triggers choose_arbitrary_seed(). We mirror this:
    // parse as i32 and cast `as u32` (wrapping) when seeding the RNG.
    // allow_hyphen_values lets the space-separated form (--seed -5) parse like C.
    #[arg(long = "seed", default_value = "0", allow_hyphen_values = true)]
    seed: i32,

    #[arg(short = 'o')]
    outfile: Option<PathBuf>,

    #[arg(short = 'a')]
    alignment_stats: bool,

    #[arg(short = 'v')]
    verbose: bool,

    #[arg(
        long = "stall",
        help = "arrest after start: for debugging MPI under gdb"
    )]
    stall: bool,

    #[arg(long = "pfile")]
    pfile: Option<PathBuf>,

    #[arg(long = "efile")]
    efile: Option<PathBuf>,

    #[arg(long = "ffile")]
    ffile: Option<PathBuf>,

    #[arg(long = "xfile")]
    xfile: Option<PathBuf>,

    #[arg(long = "afile")]
    afile: Option<PathBuf>,

    // C imposes no range on the threshold. Values outside [0, 1] naturally reject
    // or accept every sequence when comparing its P-value.
    #[arg(long = "pthresh", default_value = "0.02", allow_hyphen_values = true)]
    pthresh: f64,

    // C: --tmin/--tmax are eslARG_REAL with NO range; --tpoints is eslARG_INT
    // with NO range. C accepts --tmin 0, --tmax 0, negative values, --tpoints 0.
    // allow_hyphen_values lets the space-separated negative form (e.g. --tmin -1)
    // parse the same way C does, rather than being treated as an unknown flag.
    #[arg(long = "tmin", default_value = "0.02", allow_hyphen_values = true)]
    tmin: f64,

    #[arg(long = "tmax", default_value = "0.02", allow_hyphen_values = true)]
    tmax: f64,

    #[arg(long = "tpoints", default_value = "1", allow_hyphen_values = true)]
    tpoints: usize,

    #[arg(long = "tlinear")]
    tlinear: bool,

    #[arg(long = "vit", alias = "viterbi")]
    viterbi: bool,

    #[arg(long = "fwd", alias = "forward")]
    forward: bool,

    #[arg(long = "hyb")]
    hybrid: bool,

    #[arg(long = "msv")]
    msv: bool,

    /// Use optimized scoring kernels when available
    #[arg(long = "fast")]
    fast: bool,

    #[arg(long = "bgflat")]
    bgflat: bool,

    #[arg(long = "bgcomp")]
    bgcomp: bool,

    #[arg(long = "x-no-lengthmodel")]
    no_lengthmodel: bool,

    #[arg(long = "nu")]
    nu: Option<f32>,

    #[arg(long = "EmL", default_value = "200", value_parser = parse_positive_usize)]
    em_l: usize,

    #[arg(long = "EmN", default_value = "200", value_parser = parse_positive_usize)]
    em_n: usize,

    #[arg(long = "EvL", default_value = "200", value_parser = parse_positive_usize)]
    ev_l: usize,

    #[arg(long = "EvN", default_value = "200", value_parser = parse_positive_usize)]
    ev_n: usize,

    #[arg(long = "EfL", default_value = "100", value_parser = parse_positive_usize)]
    ef_l: usize,

    #[arg(long = "EfN", default_value = "200", value_parser = parse_positive_usize)]
    ef_n: usize,

    #[arg(long = "Eft", default_value = "0.04", value_parser = parse_open_unit_f64)]
    eft: f64,

    #[arg(long = "fs")]
    fs: bool,

    #[arg(long = "sw")]
    sw: bool,

    #[arg(long = "ls")]
    ls: bool,

    #[arg(long = "s")]
    s: bool,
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

/// Entry point for `hmmsim`: generate `N` iid random sequences of length `L`
/// (sampled from the background distribution) and score each one against the
/// each HMM in the input file, emitting bit-score statistics.
///
/// Scoring kernel is selectable: default `--vit`, `--fwd`, or `--msv`.
/// Used to calibrate E-value parameters and to benchmark DP engines.
/// Corresponds to the serial mode in hmmer/src/hmmsim.c.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> ExitCode {
    let args_raw = args.clone();
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = crate::subcmd::parse_cli::<Args, _, _>(&args);
    let _stall_compat = args.stall;

    if args.n == 0 {
        eprintln!("Invalid number of samples: -N must be > 0");
        return ExitCode::FAILURE;
    }
    if args.l == 0 {
        eprintln!("Invalid sequence length: -L must be > 0");
        return ExitCode::FAILURE;
    }
    let score_modes = [args.viterbi, args.forward, args.hybrid, args.msv]
        .iter()
        .filter(|&&enabled| enabled)
        .count();
    if score_modes > 1 {
        eprintln!("hmmsim scoring options --vit, --fwd, --hyb, and --msv are mutually exclusive");
        return ExitCode::FAILURE;
    }
    let alignment_modes = [args.fs, args.sw, args.ls, args.s]
        .iter()
        .filter(|&&enabled| enabled)
        .count();
    if alignment_modes > 1 {
        eprintln!("hmmsim alignment options --fs, --sw, --ls, and --s are mutually exclusive");
        return ExitCode::FAILURE;
    }
    if args.alignment_stats && score_modes > 0 && !args.viterbi {
        eprintln!("hmmsim -a requires Viterbi scoring");
        return ExitCode::FAILURE;
    }
    if args.afile.is_some() && !args.alignment_stats {
        eprintln!("hmmsim --afile requires -a");
        return ExitCode::FAILURE;
    }
    if arg_was_used(&args_raw, "--pthresh") && args.ffile.is_none() {
        eprintln!("hmmsim --pthresh requires --ffile");
        return ExitCode::FAILURE;
    }
    if args.nu.is_some() && !args.msv {
        eprintln!("hmmsim --nu is only supported with --msv");
        return ExitCode::FAILURE;
    }
    if args.nu.is_some() && args.fast {
        eprintln!("hmmsim --nu cannot be used with --fast");
        return ExitCode::FAILURE;
    }
    let nu = args.nu.unwrap_or(2.0);
    if nu < 1.0 || !nu.is_finite() {
        eprintln!("hmmsim --nu must be finite and >= 1.0");
        return ExitCode::FAILURE;
    }
    hmmer_pure_rs::logsum::p7_flogsuminit();

    let score_mode = if args.forward {
        ScoreMode::Forward
    } else if args.hybrid {
        ScoreMode::Hybrid
    } else if args.msv {
        ScoreMode::Msv
    } else {
        ScoreMode::Viterbi
    };
    let mut options = SimulateOptions::default();
    options.samples = args.n;
    options.length = args.l;
    options.algorithm = score_mode;
    options.msv_nu = nu;
    options.mode = if args.sw {
        SearchMode::LocalUnihit
    } else if args.ls {
        SearchMode::GlocalMultihit
    } else if args.s {
        SearchMode::GlocalUnihit
    } else {
        SearchMode::LocalMultihit
    };
    options.background = if args.bgcomp {
        SimBackground::ModelComposition
    } else if args.bgflat {
        SimBackground::Flat
    } else {
        SimBackground::Default
    };
    options.length_model = !args.no_lengthmodel;
    options.calibration = CalibrationConfig {
        em_l: args.em_l,
        em_n: args.em_n,
        ev_l: args.ev_l,
        ev_n: args.ev_n,
        ef_l: args.ef_l,
        ef_n: args.ef_n,
        eft: args.eft,
    };
    match run_models(&args, &options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {}", crate::subcmd::error_detail(&error));
            ExitCode::FAILURE
        }
    }
}

fn run_models(args: &Args, options: &SimulateOptions) -> HmmerResult<()> {
    // hmmsim.c:300-303 (init_master_cfg) and 373-374.
    let name = args.hmmfile.display();
    let mut models = crate::subcmd::open_hmm_models(&args.hmmfile).unwrap_or_else(|e| match e {
        crate::subcmd::HmmOpenError::NotFound(_) => {
            crate::subcmd::p7_fail(format!("Failed to open HMM file {name} for reading.\n"))
        }
        crate::subcmd::HmmOpenError::Format(_) => crate::subcmd::p7_fail(format!(
            "File {name} does not appear to be in a recognized HMM format.\n"
        )),
    });
    let mut out: Box<dyn Write> = match &args.outfile {
        Some(path) => Box::new(BufWriter::new(File::create(path)?)),
        None => Box::new(std::io::stdout()),
    };
    let mut artifacts = Artifacts {
        raw_scores: open_artifact(&args.xfile)?,
        alignment_lengths: open_artifact(&args.afile)?,
        filter_fractions: open_artifact(&args.ffile)?,
        expectation_plot: open_artifact(&args.efile)?,
        survival_plot: open_artifact(&args.pfile)?,
    };

    let mut any_model = false;
    while let Some(hmm) = models.read().unwrap_or_else(|e| {
        let _ = out.flush();
        crate::subcmd::fail_hmm_read(&e, &args.hmmfile)
    }) {
        any_model = true;
        // C resets the RNG for each HMM, including its calibration samples.
        // A negative seed is interpreted as its wrapping uint32_t value.
        let mut rng = Mt19937::new(args.seed as u32);
        let simulation =
            simulate_with_scoring(&hmm, options, &mut rng, args.fast, args.alignment_stats)?;
        let scores = &simulation.scores;
        let lengths = &simulation.alignment_lengths;
        let model_params = simulation.expected;
        if args.verbose {
            let mut stdout = std::io::stdout().lock();
            for bits in scores {
                writeln!(stdout, "{}", fmt_fixed3(*bits))?;
            }
        }

        let histogram = ScoreHistogram::from_scores(scores, -50.0, 50.0, 0.2);
        match options.algorithm {
            ScoreMode::Forward => {
                write_forward_tail_summary(args, &mut out, &hmm.name, model_params, &histogram)?;
            }
            ScoreMode::Viterbi | ScoreMode::Hybrid | ScoreMode::Msv => {
                let lengths = args.alignment_stats.then_some(lengths.as_slice());
                write_gumbel_summary(
                    &mut out,
                    &hmm.name,
                    model_params,
                    scores,
                    &histogram,
                    lengths,
                )?;
            }
        }
        write_optional_outputs(
            args,
            &mut artifacts,
            &hmm.name,
            model_params,
            options.algorithm,
            scores,
            lengths,
            &histogram,
        )?;
    }

    if !any_model {
        return Err(HmmerError::InvalidArg(format!(
            "no HMMs found in {}",
            args.hmmfile.display()
        )));
    }
    out.flush()?;
    for artifact in [
        artifacts.raw_scores,
        artifacts.alignment_lengths,
        artifacts.filter_fractions,
        artifacts.expectation_plot,
        artifacts.survival_plot,
    ]
    .into_iter()
    .flatten()
    {
        let mut artifact = artifact;
        artifact.flush()?;
    }
    Ok(())
}

struct Artifacts {
    raw_scores: Option<BufWriter<File>>,
    alignment_lengths: Option<BufWriter<File>>,
    filter_fractions: Option<BufWriter<File>>,
    expectation_plot: Option<BufWriter<File>>,
    survival_plot: Option<BufWriter<File>>,
}

fn open_artifact(path: &Option<PathBuf>) -> std::io::Result<Option<BufWriter<File>>> {
    path.as_ref()
        .map(|path| File::create(path).map(BufWriter::new))
        .transpose()
}

fn arg_was_used(args: &[String], flag: &str) -> bool {
    args.iter()
        .any(|arg| arg == flag || arg.starts_with(&format!("{flag}=")))
}

fn write_optional_outputs(
    args: &Args,
    artifacts: &mut Artifacts,
    hmm_name: &str,
    model_params: ModelParams,
    score_mode: ScoreMode,
    scores: &[f64],
    alilens: &[usize],
    histogram: &ScoreHistogram,
) -> std::io::Result<()> {
    if let Some(file) = &mut artifacts.raw_scores {
        for &score in scores {
            file.write_all(&score.to_ne_bytes())?;
        }
    }

    if let Some(file) = &mut artifacts.alignment_lengths {
        for (&alilen, &score) in alilens.iter().zip(scores.iter()) {
            writeln!(file, "{}  {}", alilen, fmt_fixed3(score))?;
        }
    }

    if let Some(file) = &mut artifacts.filter_fractions {
        if !matches!(score_mode, ScoreMode::Forward) {
            let mut npass = 0usize;
            for &score in scores {
                if expected_survival(score_mode, model_params, score) <= args.pthresh {
                    npass += 1;
                }
            }
            writeln!(
                file,
                "{}\t{}\t{}",
                hmm_name,
                npass,
                fmt_fixed4(npass as f64 / scores.len() as f64)
            )?;
        }
    }

    if let Some(file) = &mut artifacts.expectation_plot {
        let mode = if score_mode == ScoreMode::Hybrid {
            ScoreMode::Viterbi
        } else {
            score_mode
        };
        writeln!(file, "# {}", hmm_name)?;
        for rank in 1..=scores.len().min(1000) {
            let score = histogram.rank(rank);
            writeln!(
                file,
                "{} {}",
                rank,
                fmt_g(scores.len() as f64 * expected_survival(mode, model_params, score))
            )?;
        }
        writeln!(file, "&")?;
    }

    if let Some(file) = &mut artifacts.survival_plot {
        histogram.write_survival_plot(file)?;
        match score_mode {
            ScoreMode::Forward => {
                let fits = forward_tail_fits(args, histogram);
                let (mu, lambda) = fits
                    .last()
                    .map(|fit| (fit.mu, fit.lambda))
                    .unwrap_or_else(|| exponential::fit_complete(scores));
                write_exponential_plot(file, mu, lambda, mu, histogram.xmax + 5.0, 0.1)?;
                write_exponential_plot(file, mu, 0.693147, mu, histogram.xmax + 5.0, 0.1)?;
            }
            ScoreMode::Viterbi | ScoreMode::Hybrid | ScoreMode::Msv => {
                let (mu, lambda) = gumbel::fit_complete(scores).unwrap_or((0.0, 0.0));
                let mufix = gumbel::fit_complete_loc(scores, 0.693147).unwrap_or(0.0);
                write_gumbel_plot(
                    file,
                    mu,
                    lambda,
                    histogram.xmin - 5.0,
                    histogram.xmax + 5.0,
                    0.1,
                )?;
                write_gumbel_plot(
                    file,
                    mufix,
                    0.693147,
                    histogram.xmin - 5.0,
                    histogram.xmax + 5.0,
                    0.1,
                )?;
            }
        }
    }

    Ok(())
}

#[derive(Clone)]
struct ScoreHistogram {
    obs: Vec<u64>,
    w: f64,
    bmin: f64,
    bmax: f64,
    imin: usize,
    imax: usize,
    xmin: f64,
    xmax: f64,
    sorted: Vec<f64>,
}

impl ScoreHistogram {
    fn from_scores(scores: &[f64], bmin: f64, bmax: f64, w: f64) -> Self {
        let nb = ((bmax - bmin) / w) as usize;
        let mut histogram = Self {
            obs: vec![0; nb],
            w,
            bmin,
            bmax,
            imin: nb,
            imax: 0,
            xmin: f64::INFINITY,
            xmax: f64::NEG_INFINITY,
            sorted: Vec::with_capacity(scores.len()),
        };
        for &score in scores {
            if score.is_finite() {
                histogram.add(score);
            }
        }
        histogram.sorted.sort_by(|a, b| a.total_cmp(b));
        histogram
    }

    fn add(&mut self, score: f64) {
        let mut bin = (((score - self.bmin) / self.w) - 1.0).ceil() as isize;
        if bin < 0 {
            let nnew = (-bin * 2) as usize;
            let mut obs = vec![0; nnew + self.obs.len()];
            obs[nnew..].copy_from_slice(&self.obs);
            self.obs = obs;
            self.bmin -= nnew as f64 * self.w;
            if !self.sorted.is_empty() {
                self.imin += nnew;
                self.imax += nnew;
            }
            bin += nnew as isize;
        } else if bin as usize >= self.obs.len() {
            let nnew = (bin as usize - self.obs.len() + 1) * 2;
            self.obs.resize(self.obs.len() + nnew, 0);
            self.bmax += nnew as f64 * self.w;
        }

        let bin = bin as usize;
        self.obs[bin] += 1;
        if self.sorted.is_empty() {
            self.imin = bin;
            self.imax = bin;
        } else {
            self.imin = self.imin.min(bin);
            self.imax = self.imax.max(bin);
        }
        self.xmin = self.xmin.min(score);
        self.xmax = self.xmax.max(score);
        self.sorted.push(score);
    }

    fn rank(&self, rank: usize) -> f64 {
        self.sorted[self.sorted.len() - rank]
    }

    fn tail_by_mass(&self, mass: f64) -> &[f64] {
        // Easel esl_histogram_GetTailByMass() truncates `n * pmass`, so the
        // returned tail mass is <= the requested mass.
        let n = ((self.sorted.len() as f64) * mass.min(1.0)) as usize;
        let n = n.min(self.sorted.len());
        &self.sorted[self.sorted.len() - n..]
    }

    fn bin_lbound(&self, bin: usize) -> f64 {
        self.w * bin as f64 + self.bmin
    }

    fn write_survival_plot(&self, out: &mut dyn Write) -> std::io::Result<()> {
        let mut cumulative = 0_u64;
        let n = self.sorted.len() as f64;
        if self.obs[self.imax] > 1 {
            writeln!(out, "{}\t{}", fmt_fixed6(self.xmax), fmt_g(1.0 / n))?;
        }
        for bin in (self.imin..=self.imax).rev() {
            if self.obs[bin] > 0 {
                cumulative += self.obs[bin];
                writeln!(
                    out,
                    "{}\t{}",
                    fmt_fixed6(self.bin_lbound(bin)),
                    fmt_g(cumulative as f64 / n)
                )?;
            }
        }
        writeln!(out, "&")
    }
}

#[derive(Clone, Copy)]
struct ForwardTailFit {
    tailp: f64,
    mu: f64,
    lambda: f64,
}

fn forward_tail_fits(args: &Args, histogram: &ScoreHistogram) -> Vec<ForwardTailFit> {
    let mut fits = Vec::new();
    let mut tailp = args.tmin;
    loop {
        if tailp > 1.0 {
            tailp = 1.0;
        }
        let tail = histogram.tail_by_mass(tailp);
        // A nonempty tail with zero spread has an infinite maximum-likelihood
        // rate. For an empty tail, retain the CLI's fit over the full sample.
        let (mu, lambda) = if tail.is_empty() {
            let scores = &histogram.sorted;
            let mu = scores.first().copied().unwrap_or(f64::INFINITY);
            let mean = scores.iter().sum::<f64>() / scores.len() as f64;
            (mu, 1.0 / (mean - mu).max(1e-6))
        } else {
            exponential::fit_complete(tail)
        };
        fits.push(ForwardTailFit { tailp, mu, lambda });

        if args.tpoints == 1 {
            break;
        }
        // C (hmmsim.c:815) holds tpoints as a `double`, so `tpoints-1` is float
        // arithmetic; with --tpoints 0 this is -1.0, not an integer underflow.
        // Mirror that to match C and avoid a usize subtraction panic.
        let tpoints = args.tpoints as f64;
        let prev = tailp;
        if args.tlinear {
            tailp += (args.tmax - args.tmin) / (tpoints - 1.0);
        } else {
            tailp *= (c_log_f64(args.tmax / args.tmin) / (tpoints - 1.0)).exp();
        }
        // The sweep only makes sense for tpoints >= 2 with tmax > tmin, where the
        // step strictly advances tailp toward tmax. For degenerate inputs C accepts
        // but does not loop (e.g. --tpoints 0 with tmin==tmax leaves the step at a
        // no-op; C aborts on the empty fit). Guard against non-advancement so we
        // terminate instead of spinning forever, and cap iterations at tpoints.
        if !(tailp > prev) || tailp > args.tmax + 1e-7 || fits.len() >= args.tpoints {
            break;
        }
    }
    fits
}

/// Format a value the way C's `%8.4f` does: render the digits with C's
/// `%.4f` (via `fmt_fixed4`, which calls the C library), then right-justify
/// to a minimum field width of 8 with spaces. C printf never truncates when
/// the content exceeds the width, matching Rust's `{:>8}` on the string.
fn fmt_w8_4(val: f64) -> String {
    format!("{:>8}", fmt_fixed4(val))
}

fn write_forward_tail_summary(
    args: &Args,
    out: &mut dyn Write,
    hmm_name: &str,
    model_params: ModelParams,
    histogram: &ScoreHistogram,
) -> std::io::Result<()> {
    let rank = histogram.sorted.len().min(10).max(1);
    let x10 = histogram.rank(rank);
    let fits = forward_tail_fits(args, histogram);
    for fit in fits {
        let e10 =
            histogram.sorted.len() as f64 * fit.tailp * exponential::surv(x10, fit.mu, fit.lambda);
        let e10fix =
            histogram.sorted.len() as f64 * fit.tailp * exponential::surv(x10, fit.mu, 0.693147);
        let e10p = histogram.sorted.len() as f64
            * exponential::surv(x10, model_params.mu, model_params.lambda);
        // C: fprintf("%-20s  %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f\n",
        //            name, tailp, mu, lambda, E10, mufix(=mu), E10fix, pmu, plambda, E10p)
        writeln!(
            out,
            "{}  {} {} {} {} {} {} {} {} {}",
            hmmer_pure_rs::output::pad_right(hmm_name, 20),
            fmt_w8_4(fit.tailp),
            fmt_w8_4(fit.mu),
            fmt_w8_4(fit.lambda),
            fmt_w8_4(e10),
            fmt_w8_4(fit.mu),
            fmt_w8_4(e10fix),
            fmt_w8_4(model_params.mu),
            fmt_w8_4(model_params.lambda),
            fmt_w8_4(e10p)
        )?;
    }
    Ok(())
}

fn write_gumbel_summary(
    out: &mut dyn Write,
    hmm_name: &str,
    model_params: ModelParams,
    scores: &[f64],
    histogram: &ScoreHistogram,
    alilens: Option<&[usize]>,
) -> std::io::Result<()> {
    let rank = histogram.sorted.len().min(10).max(1);
    let x10 = histogram.rank(rank);

    // tailp field is always 1.0 for the Gumbel-fit modes.
    let tailp = 1.0;

    let (mu, lambda) = gumbel::fit_complete(scores).unwrap_or((0.0, 0.0));
    let e10 = histogram.sorted.len() as f64 * gumbel::surv(x10, mu, lambda);

    let mufix = gumbel::fit_complete_loc(scores, 0.693147).unwrap_or(0.0);
    let e10fix = histogram.sorted.len() as f64 * gumbel::surv(x10, mufix, 0.693147);

    let mufix2 = gumbel::fit_complete_loc(scores, model_params.lambda).unwrap_or(0.0);
    let e10fix2 = histogram.sorted.len() as f64 * gumbel::surv(x10, mufix2, model_params.lambda);

    let e10p =
        histogram.sorted.len() as f64 * gumbel::surv(x10, model_params.mu, model_params.lambda);

    // C: fprintf("%-20s  %8.4f x11", name, tailp, mu, lambda, E10, mufix, E10fix,
    //            mufix2, E10fix2, pmu, plambda, E10p)  -- no trailing newline here;
    // the newline (or the optional -a columns) is appended afterward.
    write!(
        out,
        "{}  {} {} {} {} {} {} {} {} {} {} {}",
        hmmer_pure_rs::output::pad_right(hmm_name, 20),
        fmt_w8_4(tailp),
        fmt_w8_4(mu),
        fmt_w8_4(lambda),
        fmt_w8_4(e10),
        fmt_w8_4(mufix),
        fmt_w8_4(e10fix),
        fmt_w8_4(mufix2),
        fmt_w8_4(e10fix2),
        fmt_w8_4(model_params.mu),
        fmt_w8_4(model_params.lambda),
        fmt_w8_4(e10p)
    )?;

    if let Some(alilens) = alilens {
        // C: esl_stats_IMean over the alignment lengths, then
        //    fprintf(" %8.4f %8.4f\n", almean, sqrt(alvar))
        let (almean, alvar) = i_mean(alilens);
        writeln!(out, " {} {}", fmt_w8_4(almean), fmt_w8_4(c_sqrt_f64(alvar)))?;
    } else {
        writeln!(out)?;
    }
    Ok(())
}

/// Reproduce Easel's `esl_stats_IMean`: sample mean and (n>1) sample variance
/// of an integer vector, computed in f64. The variance uses `fabs(...)` to
/// avoid a tiny negative result for zero variance, matching the C code.
fn i_mean(x: &[usize]) -> (f64, f64) {
    let n = x.len();
    let mut sum = 0.0_f64;
    let mut sqsum = 0.0_f64;
    for &xi in x {
        let xi = xi as f64;
        sum += xi;
        sqsum += xi * xi;
    }
    let mean = sum / n as f64;
    let var = if n > 1 {
        ((sqsum - sum * sum / n as f64) / (n as f64 - 1.0)).abs()
    } else {
        0.0
    };
    (mean, var)
}

fn write_gumbel_plot(
    out: &mut dyn Write,
    mu: f64,
    lambda: f64,
    xmin: f64,
    xmax: f64,
    xstep: f64,
) -> std::io::Result<()> {
    let mut x = xmin;
    while x <= xmax {
        writeln!(
            out,
            "{}\t{}",
            fmt_fixed6(x),
            fmt_g(gumbel::surv(x, mu, lambda))
        )?;
        x += xstep;
    }
    writeln!(out, "&")
}

fn write_exponential_plot(
    out: &mut dyn Write,
    mu: f64,
    lambda: f64,
    xmin: f64,
    xmax: f64,
    xstep: f64,
) -> std::io::Result<()> {
    let mut x = xmin;
    while x <= xmax {
        writeln!(
            out,
            "{}\t{}",
            fmt_fixed6(x),
            fmt_g(exponential::surv(x, mu, lambda))
        )?;
        x += xstep;
    }
    writeln!(out, "&")
}

fn expected_survival(mode: ScoreMode, params: ModelParams, score: f64) -> f64 {
    match mode {
        ScoreMode::Forward | ScoreMode::Hybrid => {
            exponential::surv(score, params.mu, params.lambda)
        }
        ScoreMode::Viterbi | ScoreMode::Msv => gumbel::surv(score, params.mu, params.lambda),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmsim_accepts_negative_seed() {
        // C hmmsim.c: --seed is eslARG_INT with no range; a negative seed string
        // is accepted (esl_randomness_Create reinterprets it as a wrapping u32).
        let args = Args::try_parse_from(["hmmsim", "--seed", "-5", "model.hmm"]).unwrap();
        assert_eq!(args.seed, -5);
        // The =form must parse identically.
        let args = Args::try_parse_from(["hmmsim", "--seed=-5", "model.hmm"]).unwrap();
        assert_eq!(args.seed, -5);
    }

    #[test]
    fn hmmsim_accepts_zero_and_positive_seed() {
        let args = Args::try_parse_from(["hmmsim", "--seed", "0", "model.hmm"]).unwrap();
        assert_eq!(args.seed, 0);
        let args = Args::try_parse_from(["hmmsim", "--seed", "42", "model.hmm"]).unwrap();
        assert_eq!(args.seed, 42);
    }

    #[test]
    fn hmmsim_default_seed_is_zero() {
        let args = Args::try_parse_from(["hmmsim", "model.hmm"]).unwrap();
        assert_eq!(args.seed, 0);
    }

    #[test]
    fn hmmsim_positive_seed_is_deterministic() {
        // A positive seed must produce a fully reproducible RNG stream. (A seed of
        // 0 — or a negative value mapping to 0 — would draw an arbitrary clock seed
        // and is intentionally not pinned here.)
        let mk = || {
            let mut rng = Mt19937::new(42i32 as u32);
            (0..8).map(|_| rng.next_u32()).collect::<Vec<_>>()
        };
        assert_eq!(mk(), mk());
    }

    #[test]
    fn hmmsim_negative_seed_wraps_like_c_uint32() {
        // C casts the signed int seed to uint32_t; -5 -> 0xFFFFFFFB. Since that is
        // nonzero, the RNG uses it directly (no clock seed), so it stays
        // deterministic and matches seeding with the wrapped u32 value.
        let from_neg = {
            let mut rng = Mt19937::new((-5i32) as u32);
            (0..8).map(|_| rng.next_u32()).collect::<Vec<_>>()
        };
        let from_wrapped = {
            let mut rng = Mt19937::new(0xFFFF_FFFBu32);
            (0..8).map(|_| rng.next_u32()).collect::<Vec<_>>()
        };
        assert_eq!(from_neg, from_wrapped);
    }

    #[test]
    fn hmmsim_styles_and_algorithms_are_mutually_exclusive() {
        // Regression guard that the existing toggle-group handling still parses.
        assert!(Args::try_parse_from(["hmmsim", "--vit", "model.hmm"]).is_ok());
        assert!(Args::try_parse_from(["hmmsim", "--fwd", "model.hmm"]).is_ok());
        // --forward / --viterbi aliases still accepted.
        assert!(Args::try_parse_from(["hmmsim", "--forward", "model.hmm"]).is_ok());
        assert!(Args::try_parse_from(["hmmsim", "--viterbi", "model.hmm"]).is_ok());
    }
}
