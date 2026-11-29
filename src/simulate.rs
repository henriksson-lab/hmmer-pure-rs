//! Score distributions of random sequences against a model: the library
//! form of `hmmsim`.
//!
//! [`simulate`] scores `samples` i.i.d. random sequences of `length` residues
//! against a model with one of HMMER's algorithms and returns the bit scores
//! (and, for Viterbi, alignment lengths), plus the location and scale the
//! model's own calibration predicts for that distribution, for comparison
//! (`hmmsim` fits and reports both). Results are reproducible for a seeded
//! generator (`Mt19937::new(seed)`; seed 0 picks one, as `hmmsim`).
//!
//! C: the simulation part of hmmsim.c `serial_master`/`process_workunit`.
//! Moved from `subcmd/hmmsim.rs`.
#![allow(clippy::too_many_arguments)]

use crate::alphabet::Alphabet;
use crate::bg::Bg;
use crate::calibrate::{p7_lambda, CalibrationConfig};
use crate::dp::generic_fwdback::{g_forward_unchecked, g_hybrid_unchecked};
use crate::dp::generic_msv::g_msv_unchecked;
use crate::dp::generic_viterbi::g_viterbi_unchecked;
use crate::dp::gmx::Gmx;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::Hmm;
use crate::profile::{
    self, Profile, SearchMode, P7P_C, P7P_J, P7P_LOOP, P7P_MOVE, P7P_N, P7_LOCAL,
};
use crate::simd::oprofile::OProfile;
use crate::stats::gumbel;
use crate::trace::{g_trace_unchecked, State};
use crate::util::cmath::{c_log_f64, c_logf_to_f32, c_sqrt_f64, ESL_CONST_LOG2};
use crate::util::random::Mt19937;

/// The scoring algorithm (hmmsim `--vit` default, `--fwd`, `--hyb`, `--msv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimAlgorithm {
    #[default]
    Viterbi,
    Forward,
    Hybrid,
    Msv,
}

/// The random sequences' residue frequencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimBackground {
    /// HMMER's default background (hmmsim default).
    #[default]
    Default,
    /// Uniform frequencies (`--bgflat`).
    Flat,
    /// The model's mean match composition (`--bgcomp`).
    ModelComposition,
}

/// Settings for [`simulate`]; `Default` equals the `hmmsim` defaults.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SimulateOptions {
    /// Number of random sequences (`-N`, 1000).
    pub samples: usize,
    /// Length of each (`-L`, 100).
    pub length: usize,
    pub algorithm: SimAlgorithm,
    /// MSV's `nu` (expected hits per pass; `--nu`, 2.0).
    pub msv_nu: f32,
    /// Alignment mode (`--fs` local default, `--sw` unilocal, `--ls` glocal,
    /// `--s` uniglocal).
    pub mode: SearchMode,
    pub background: SimBackground,
    /// Score with the length model (`--x-no-lengthmodel` turns it off).
    pub length_model: bool,
    /// Sizes for the model's own calibration (`--EmL` ... `--Eft`).
    pub calibration: CalibrationConfig,
}

impl Default for SimulateOptions {
    fn default() -> Self {
        Self {
            samples: 1000,
            length: 100,
            algorithm: SimAlgorithm::Viterbi,
            msv_nu: 2.0,
            mode: SearchMode::LocalMultihit,
            background: SimBackground::Default,
            length_model: true,
            calibration: CalibrationConfig::default(),
        }
    }
}

/// Location (`mu`, or `tau` for Forward) and scale (`lambda`) of the score
/// distribution as the model's calibration predicts it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ExpectedParams {
    pub mu: f64,
    pub lambda: f64,
}

/// The scores of one simulation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Simulation {
    /// Bit score of each random sequence.
    pub scores: Vec<f64>,
    /// Viterbi only: number of M, D and I states in each optimal alignment
    /// (otherwise the sequence length).
    pub alignment_lengths: Vec<usize>,
    /// What the model's calibration predicts.
    pub expected: ExpectedParams,
}

/// Score `options.samples` random sequences against `hmm`.
///
/// C: hmmsim.c (`p7_ProfileConfig`, the expected-parameter calibration, then
/// one `p7_GViterbi`/`p7_GForward`/`p7_GHybrid`/`p7_GMSV` per sample).
pub fn simulate(
    hmm: &Hmm,
    options: &SimulateOptions,
    rng: &mut Mt19937,
) -> HmmerResult<Simulation> {
    if options.samples == 0 || options.length == 0 || options.samples > i32::MAX as usize {
        return Err(HmmerError::InvalidArg(
            "samples and length must be positive (samples at most i32::MAX)".into(),
        ));
    }
    if !(options.msv_nu > 1.0 && options.msv_nu.is_finite()) {
        return Err(HmmerError::InvalidArg(
            "msv_nu must be finite and > 1.0".into(),
        ));
    }
    options.calibration.validate()?;
    let abc = hmm.check_shape()?;
    let l = options.length;
    let l_i32 =
        i32::try_from(l).map_err(|_| HmmerError::InvalidArg("length must fit in i32".into()))?;
    let mut bg = match options.background {
        SimBackground::Flat => Bg::new_uniform(&abc),
        _ => Bg::new(&abc),
    };
    if options.background == SimBackground::ModelComposition {
        bg.f = profile::hmm_average_match_composition(hmm);
        bg.fhmm_e0 = bg.f.clone();
        bg.fhmm_e1 = bg.f.clone();
    }
    let mut gm = Profile::new(hmm.m, &abc);
    profile::profile_config(hmm, &bg, &mut gm, l_i32, options.mode.into())?;
    let expected = calibrated_model_params(options, hmm, &abc, &bg, rng)?;
    if !options.length_model {
        elide_length_model(&mut gm, &mut bg);
    }
    bg.set_length(l);

    let mut scores = Vec::with_capacity(options.samples.min(1 << 16));
    let mut alignment_lengths = Vec::with_capacity(options.samples.min(1 << 16));
    // One DP matrix for every sample (C reuses its matrix the same way).
    let mut gx = Gmx::new(gm.m, l);
    let mut dsq = Vec::with_capacity(l + 2);
    for _ in 0..options.samples {
        dsq.clear();
        dsq.push(crate::alphabet::DSQ_SENTINEL);
        for _ in 0..l {
            dsq.push(rng.sample_residue(&bg.f));
        }
        dsq.push(crate::alphabet::DSQ_SENTINEL);

        let null_sc = bg.null_one(l);
        let sc = match options.algorithm {
            SimAlgorithm::Forward => g_forward_unchecked(&dsq, l, &gm, &mut gx),
            SimAlgorithm::Hybrid => g_hybrid_unchecked(&dsq, l, &gm, &mut gx),
            SimAlgorithm::Msv => g_msv_unchecked(&dsq, l, &gm, &mut gx, options.msv_nu),
            SimAlgorithm::Viterbi => g_viterbi_unchecked(&dsq, l, &gm, &mut gx),
        };
        let bits = ((sc - null_sc) as f64 / ESL_CONST_LOG2) as f32;
        let alilen = if options.algorithm == SimAlgorithm::Viterbi {
            g_trace_unchecked(&dsq, l, &gm, &gx)
                .st
                .iter()
                .filter(|&&state| matches!(state, State::M | State::D | State::I))
                .count()
        } else {
            l
        };
        scores.push(bits as f64);
        alignment_lengths.push(alilen);
    }
    Ok(Simulation {
        scores,
        alignment_lengths,
        expected,
    })
}

/// C: the expected-parameter part of hmmsim.c: the model's lambda
/// (`p7_Lambda`) and a location calibrated as `p7_Calibrate` would
/// (`p7_MSVMu`, `p7_ViterbiMu`, `p7_Tau`).
fn calibrated_model_params(
    options: &SimulateOptions,
    hmm: &Hmm,
    abc: &Alphabet,
    bg: &Bg,
    rng: &mut Mt19937,
) -> HmmerResult<ExpectedParams> {
    let lambda = p7_lambda(hmm, bg) as f64;
    let c = &options.calibration;
    let l = options.length;
    let mu = match options.algorithm {
        SimAlgorithm::Msv => calibrate_msv_mu(hmm, abc, bg, l, c.em_l, c.em_n, lambda, rng)?,
        SimAlgorithm::Viterbi => {
            calibrate_viterbi_mu(hmm, abc, bg, l, c.ev_l, c.ev_n, lambda, rng)?
        }
        SimAlgorithm::Forward => {
            calibrate_forward_tau(hmm, abc, bg, l, c.ef_l, c.ef_n, c.eft, lambda, rng)?
        }
        SimAlgorithm::Hybrid => 0.0,
    };
    Ok(ExpectedParams { mu, lambda })
}

fn calibrate_msv_mu(
    hmm: &Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sim_l: usize,
    l: usize,
    n: usize,
    lambda: f64,
    rng: &mut Mt19937,
) -> HmmerResult<f64> {
    let scores = simulate_optimized_calibration_scores(
        hmm,
        abc,
        bg,
        sim_l,
        l,
        n,
        rng,
        OptimizedCalibrationMode::Msv,
    )?;
    Ok(gumbel::fit_complete_loc(&scores, lambda).unwrap_or_else(|_| fallback_gumbel(&scores).0))
}

fn calibrate_viterbi_mu(
    hmm: &Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sim_l: usize,
    l: usize,
    n: usize,
    lambda: f64,
    rng: &mut Mt19937,
) -> HmmerResult<f64> {
    let scores = simulate_optimized_calibration_scores(
        hmm,
        abc,
        bg,
        sim_l,
        l,
        n,
        rng,
        OptimizedCalibrationMode::Viterbi,
    )?;
    Ok(gumbel::fit_complete_loc(&scores, lambda).unwrap_or_else(|_| fallback_gumbel(&scores).0))
}

fn calibrate_forward_tau(
    hmm: &Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sim_l: usize,
    l: usize,
    n: usize,
    tailp: f64,
    lambda: f64,
    rng: &mut Mt19937,
) -> HmmerResult<f64> {
    let scores = simulate_optimized_calibration_scores(
        hmm,
        abc,
        bg,
        sim_l,
        l,
        n,
        rng,
        OptimizedCalibrationMode::Forward,
    )?;
    let (gmu, glam) = gumbel::fit_complete(&scores).unwrap_or_else(|_| fallback_gumbel(&scores));
    let tau = gumbel::invcdf(1.0 - tailp, gmu, glam) + c_log_f64(tailp) / lambda;
    if tau.is_finite() {
        Ok(tau)
    } else {
        Ok(fallback_exponential(&scores).0)
    }
}

enum OptimizedCalibrationMode {
    Msv,
    Viterbi,
    Forward,
}

fn simulate_optimized_calibration_scores(
    hmm: &Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sim_l: usize,
    l: usize,
    n: usize,
    rng: &mut Mt19937,
    mode: OptimizedCalibrationMode,
) -> HmmerResult<Vec<f64>> {
    let mut bg = bg.clone();
    bg.set_length(sim_l);
    let mut gm = Profile::new(hmm.m, abc);
    profile::profile_config(hmm, &bg, &mut gm, sim_l as i32, P7_LOCAL)?;
    let mut om = OProfile::convert_unchecked(&gm);
    om.reconfig_length(l as i32);
    bg.set_length(l);
    let msv_maxsc = (255.0 - om.base_b as f32) / om.scale_b;
    let vit_maxsc = (32767.0 - om.base_w as f32) / om.scale_w;
    let mut scores = Vec::with_capacity(n);

    for _ in 0..n {
        let mut dsq = Vec::with_capacity(l + 2);
        dsq.push(crate::alphabet::DSQ_SENTINEL);
        for _ in 0..l {
            dsq.push(rng.sample_residue(&bg.f));
        }
        dsq.push(crate::alphabet::DSQ_SENTINEL);

        let sc = match mode {
            OptimizedCalibrationMode::Msv => optimized_msv_filter_score(&dsq, l, &om, msv_maxsc),
            OptimizedCalibrationMode::Viterbi => {
                optimized_viterbi_filter_score(&dsq, l, &om, vit_maxsc)
            }
            OptimizedCalibrationMode::Forward => optimized_forward_parser_score(&dsq, l, &om),
        };
        let null_sc = bg.null_one(l);
        let bits = (sc as f64 - null_sc as f64) / ESL_CONST_LOG2;
        if bits.is_finite() {
            scores.push(bits);
        }
    }

    if scores.is_empty() {
        scores.push(0.0);
    }
    Ok(scores)
}

fn optimized_msv_filter_score(dsq: &[u8], l: usize, om: &OProfile, maxsc: f32) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        match unsafe { crate::simd::msv_filter::p7_msv_filter(dsq, l, om) } {
            crate::simd::msv_filter::MsvResult::Ok(s) => s,
            crate::simd::msv_filter::MsvResult::Overflow => maxsc,
        }
    }
}

fn optimized_viterbi_filter_score(dsq: &[u8], l: usize, om: &OProfile, maxsc: f32) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        match unsafe { crate::simd::vit_filter::p7_viterbi_filter(dsq, l, om) } {
            crate::simd::vit_filter::VitResult::Ok(s) => s,
            crate::simd::vit_filter::VitResult::Overflow => maxsc,
        }
    }
}

fn optimized_forward_parser_score(dsq: &[u8], l: usize, om: &OProfile) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        unsafe { crate::simd::fwd_filter::forward_parser(dsq, l, om) }
    }
}

pub(crate) fn fallback_gumbel(scores: &[f64]) -> (f64, f64) {
    let mean = scores.iter().sum::<f64>() / scores.len() as f64;
    let var = sample_variance(scores, mean).max(1e-6);
    let lambda = std::f64::consts::PI / c_sqrt_f64(6.0 * var);
    let euler_gamma = std::f64::consts::EULER_GAMMA;
    (mean - euler_gamma / lambda, lambda)
}

pub(crate) fn fallback_exponential(scores: &[f64]) -> (f64, f64) {
    let mu = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let mean = scores.iter().sum::<f64>() / scores.len() as f64;
    let lambda = 1.0 / (mean - mu).max(1e-6);
    (mu, lambda)
}

pub(crate) fn sample_variance(scores: &[f64], mean: f64) -> f64 {
    if scores.len() < 2 {
        return 0.0;
    }
    scores
        .iter()
        .map(|score| {
            let delta = score - mean;
            delta * delta
        })
        .sum::<f64>()
        / (scores.len() - 1) as f64
}

fn elide_length_model(gm: &mut Profile, bg: &mut Bg) {
    bg.p1 = 350.0 / 351.0;
    let loop_sc = c_logf_to_f32(bg.p1);
    let move_sc = c_logf_to_f32(1.0 - bg.p1);
    gm.xsc[P7P_N][P7P_LOOP] = loop_sc;
    gm.xsc[P7P_C][P7P_LOOP] = loop_sc;
    gm.xsc[P7P_J][P7P_LOOP] = loop_sc;
    gm.xsc[P7P_N][P7P_MOVE] = move_sc;
    gm.xsc[P7P_C][P7P_MOVE] = move_sc;
    gm.xsc[P7P_J][P7P_MOVE] = move_sc;
}
