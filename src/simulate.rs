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
use crate::calibrate::{
    msv_overflow_maxsc, p7_lambda_f64, simulated_bitscore, viterbi_overflow_maxsc,
    CalibrationConfig, IidSampler, SimdScoreScratch,
};
use crate::dp::generic_fwdback::{g_forward_score_only, g_hybrid_score_only};
use crate::dp::generic_msv::g_msv_score_only;
use crate::dp::generic_viterbi::{g_viterbi_score_only, g_viterbi_unchecked};
use crate::dp::gmx::Gmx;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::Hmm;
use crate::profile::{
    self, Profile, SearchMode, P7P_C, P7P_J, P7P_LOOP, P7P_MOVE, P7P_N, P7_LOCAL,
};
use crate::simd::oprofile::OProfile;
use crate::stats::gumbel;
use crate::trace::viterbi_alignment_length;
use crate::util::cmath::{c_log_f64, c_logf_to_f32};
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
    simulate_with_scoring(hmm, options, rng, false, true)
}

pub(crate) fn simulate_with_scoring(
    hmm: &Hmm,
    options: &SimulateOptions,
    rng: &mut Mt19937,
    fast: bool,
    alignment_lengths: bool,
) -> HmmerResult<Simulation> {
    if options.samples == 0 || options.length == 0 || options.samples > i32::MAX as usize {
        return Err(HmmerError::InvalidArg(
            "samples and length must be positive (samples at most i32::MAX)".into(),
        ));
    }
    if !(options.msv_nu >= 1.0 && options.msv_nu.is_finite()) {
        return Err(HmmerError::InvalidArg(
            "msv_nu must be finite and >= 1.0".into(),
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
    let sampler = IidSampler::new(&bg.f);
    let expected = calibrated_model_params(options, hmm, &abc, &bg, &sampler, rng)?;
    if !options.length_model {
        elide_length_model(&mut gm, &mut bg);
    }
    bg.set_length(l);

    let mut scores = Vec::with_capacity(options.samples.min(1 << 16));
    let mut lengths = Vec::new();
    let needs_trace = alignment_lengths && options.algorithm == SimAlgorithm::Viterbi;
    if alignment_lengths {
        lengths.reserve(options.samples.min(1 << 16));
        if !needs_trace {
            lengths.resize(options.samples, l);
        }
    }
    let supports_fast = match options.algorithm {
        // MSV uses local ungapped scores even with a glocal profile.
        SimAlgorithm::Msv => true,
        SimAlgorithm::Viterbi | SimAlgorithm::Forward => matches!(
            options.mode,
            SearchMode::LocalMultihit | SearchMode::LocalUnihit
        ),
        SimAlgorithm::Hybrid => false,
    };
    let om = (fast && supports_fast).then(|| OProfile::convert_unchecked(&gm));
    let mut scratch = SimdScoreScratch::default();
    // Keep only the active two rows unless Viterbi traceback needs the matrix.
    let matrix_length = if needs_trace { l } else { 1 };
    let mut gx = None;
    let mut msv_row = Vec::new();
    let mut dsq = Vec::with_capacity(l + 2);
    let null = bg.null_one(l);
    for _ in 0..options.samples {
        sampler.draw(&mut dsq, l, || rng.next_f64());

        let optimized_score = om.as_ref().and_then(|om| {
            let score = match options.algorithm {
                SimAlgorithm::Msv => scratch.msv(&dsq, l, om),
                SimAlgorithm::Viterbi => scratch.viterbi(&dsq, l, om),
                SimAlgorithm::Forward => scratch.forward(&dsq, l, om),
                SimAlgorithm::Hybrid => return None,
            };
            score.is_finite().then_some(score)
        });
        let score = match (optimized_score, needs_trace) {
            (Some(score), false) => score,
            (optimized_score, _) => {
                let generic_score = match options.algorithm {
                    SimAlgorithm::Msv => {
                        g_msv_score_only(&dsq, l, &gm, &mut msv_row, options.msv_nu)
                    }
                    SimAlgorithm::Forward => g_forward_score_only(
                        &dsq,
                        l,
                        &gm,
                        gx.get_or_insert_with(|| Gmx::new(gm.m, matrix_length)),
                    ),
                    SimAlgorithm::Hybrid => g_hybrid_score_only(
                        &dsq,
                        l,
                        &gm,
                        gx.get_or_insert_with(|| Gmx::new(gm.m, matrix_length)),
                    ),
                    SimAlgorithm::Viterbi => {
                        let matrix = gx.get_or_insert_with(|| Gmx::new(gm.m, matrix_length));
                        if needs_trace {
                            let score = g_viterbi_unchecked(&dsq, l, &gm, matrix);
                            lengths.push(viterbi_alignment_length(&dsq, l, &gm, matrix));
                            score
                        } else {
                            g_viterbi_score_only(&dsq, l, &gm, matrix)
                        }
                    }
                };
                optimized_score.unwrap_or(generic_score)
            }
        };
        scores.push(simulated_bitscore(score, null));
    }
    Ok(Simulation {
        scores,
        alignment_lengths: lengths,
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
    sampler: &IidSampler,
    rng: &mut Mt19937,
) -> HmmerResult<ExpectedParams> {
    let lambda = p7_lambda_f64(hmm, bg);
    let config = &options.calibration;
    let (length, count, mode) = match options.algorithm {
        SimAlgorithm::Msv => (config.em_l, config.em_n, OptimizedCalibrationMode::Msv),
        SimAlgorithm::Viterbi => (config.ev_l, config.ev_n, OptimizedCalibrationMode::Viterbi),
        SimAlgorithm::Forward => (config.ef_l, config.ef_n, OptimizedCalibrationMode::Forward),
        SimAlgorithm::Hybrid => return Ok(ExpectedParams { mu: 0.0, lambda }),
    };
    let scores = simulate_optimized_calibration_scores(
        hmm,
        abc,
        bg,
        sampler,
        options.length,
        length,
        count,
        rng,
        mode,
    )?;

    // evalues.c sets the predicted location to zero on error. hmmsim
    // uses that location and proceeds with scoring.
    let mu = match mode {
        OptimizedCalibrationMode::Msv | OptimizedCalibrationMode::Viterbi => {
            gumbel::fit_complete_loc(&scores, lambda).unwrap_or(0.0)
        }
        OptimizedCalibrationMode::Forward => gumbel::fit_complete(&scores)
            .map(|(gmu, glam)| {
                gumbel::invcdf(1.0 - config.eft, gmu, glam) + c_log_f64(config.eft) / lambda
            })
            .unwrap_or(0.0),
    };
    Ok(ExpectedParams { mu, lambda })
}

#[derive(Clone, Copy)]
enum OptimizedCalibrationMode {
    Msv,
    Viterbi,
    Forward,
}

fn simulate_optimized_calibration_scores(
    hmm: &Hmm,
    abc: &Alphabet,
    bg: &Bg,
    sampler: &IidSampler,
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
    let msv_maxsc = msv_overflow_maxsc(om.base_b, om.scale_b);
    let vit_maxsc = viterbi_overflow_maxsc(om.base_w, om.scale_w);
    let mut scores = Vec::with_capacity(n);
    let mut dsq = Vec::with_capacity(l + 2);
    let mut scratch = SimdScoreScratch::default();
    let null = bg.null_one(l);

    for _ in 0..n {
        sampler.draw(&mut dsq, l, || rng.next_f64());

        let (sc, overflow) = match mode {
            OptimizedCalibrationMode::Msv => (scratch.msv(&dsq, l, &om), msv_maxsc),
            OptimizedCalibrationMode::Viterbi => (scratch.viterbi(&dsq, l, &om), vit_maxsc),
            OptimizedCalibrationMode::Forward => (scratch.forward(&dsq, l, &om), f32::INFINITY),
        };
        if matches!(mode, OptimizedCalibrationMode::Forward) && !sc.is_finite() {
            // Forward's range error aborts calibration before any more draws.
            scores.clear();
            break;
        }
        let sc = if sc == f32::INFINITY { overflow } else { sc };
        scores.push(simulated_bitscore(sc, null));
    }
    Ok(scores)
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
