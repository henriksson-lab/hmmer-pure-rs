//! E-value calibration by simulation.
//! Port of evalues.c p7_Calibrate().

use crate::alphabet::{Alphabet, Dsq, DSQ_SENTINEL};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::*;
use crate::profile::*;
use crate::simd::oprofile::OProfile;
use crate::stats;

use crate::util::cmath::{c_log_f64, ESL_CONST_LOG2};
use crate::util::random::MersenneTwister;
use crate::util::vectorops::f_rel_entropy_c;

/// Monte Carlo sample sizes and lengths used to calibrate model E-values.
///
/// Lengths count residues; sample counts must permit statistical fitting.
/// Defaults use 200 samples per stage, lengths 200/200/100, and a 4% Forward tail.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CalibrationConfig {
    /// Length in residues of each MSV calibration sequence.
    pub em_l: usize,
    /// Number of independent MSV calibration sequences.
    pub em_n: usize,
    /// Length in residues of each Viterbi calibration sequence.
    pub ev_l: usize,
    /// Number of independent Viterbi calibration sequences.
    pub ev_n: usize,
    /// Length in residues of each Forward calibration sequence.
    pub ef_l: usize,
    /// Number of independent Forward calibration sequences.
    pub ef_n: usize,
    /// Fraction of the Forward score distribution fitted as an exponential tail, in `(0, 1)`.
    pub eft: f64,
}

impl CalibrationConfig {
    /// C: none (Rust-only; C's option parser enforces `--EmL` .. `--Eft`)
    ///
    /// Check that every simulation length and count is in `1..=i32::MAX`
    /// (C keeps them in `int`s) and that `eft` is in `(0, 1)`.
    pub fn validate(&self) -> HmmerResult<()> {
        for (label, v) in [
            ("EmL", self.em_l),
            ("EmN", self.em_n),
            ("EvL", self.ev_l),
            ("EvN", self.ev_n),
            ("EfL", self.ef_l),
            ("EfN", self.ef_n),
        ] {
            if v == 0 || v > i32::MAX as usize {
                return Err(HmmerError::InvalidArg(format!(
                    "calibration {label} must be in 1..={}",
                    i32::MAX
                )));
            }
        }
        if !(self.eft > 0.0 && self.eft < 1.0) {
            return Err(HmmerError::InvalidArg(
                "calibration Eft must be in (0, 1)".into(),
            ));
        }
        Ok(())
    }
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            em_l: 200,
            em_n: 200,
            ev_l: 200,
            ev_n: 200,
            ef_l: 100,
            ef_n: 200,
            eft: 0.04,
        }
    }
}

/// Reuse Easel's double-precision sampling thresholds for a fixed background.
pub(crate) struct IidSampler {
    thresholds: Vec<f64>,
    ordered: bool,
}

impl IidSampler {
    pub(crate) fn new(weights: &[f32]) -> Self {
        let norm: f64 = weights.iter().copied().map(f64::from).sum();
        let mut sum = 0.0;
        let thresholds = weights
            .iter()
            .map(|&weight| {
                sum += f64::from(weight);
                sum / norm
            })
            .collect();
        let ordered = norm > 0.0 && norm.is_finite() && weights.iter().all(|&weight| weight >= 0.0);
        Self {
            thresholds,
            ordered,
        }
    }

    fn sample(&self, roll: f64) -> Dsq {
        let index = if self.ordered {
            self.thresholds
                .partition_point(|&threshold| threshold <= roll)
        } else {
            // Preserve the existing linear selection for malformed weights.
            self.thresholds
                .iter()
                .position(|&threshold| roll < threshold)
                .unwrap_or(self.thresholds.len())
        };
        index.min(self.thresholds.len().saturating_sub(1)) as Dsq
    }

    pub(crate) fn draw(&self, dsq: &mut Vec<Dsq>, l: usize, mut roll: impl FnMut() -> f64) {
        dsq.clear();
        dsq.push(DSQ_SENTINEL);
        dsq.extend((0..l).map(|_| self.sample(roll())));
        dsq.push(DSQ_SENTINEL);
    }
}

/// C's float null subtraction followed by division by the double log of 2.
pub(crate) fn simulated_bitscore(sc: f32, null_sc: f32) -> f64 {
    (sc - null_sc) as f64 / ESL_CONST_LOG2
}

pub(crate) fn msv_overflow_maxsc(base_b: u8, scale_b: f32) -> f32 {
    (255.0 - base_b as f32) / scale_b
}

pub(crate) fn viterbi_overflow_maxsc(base_w: i16, scale_w: f32) -> f32 {
    (32767.0 - base_w as f32) / scale_w
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::sse::{__m128, __m128i};

/// Reusable SIMD rows for scoring i.i.d. sequences. Scores are in nats;
/// optimized MSV/Viterbi overflow is represented as positive infinity.
#[derive(Default)]
pub(crate) struct SimdScoreScratch {
    #[cfg(not(feature = "tracehash"))]
    msv: Vec<__m128i>,
    viterbi: Vec<__m128i>,
    forward: Vec<__m128>,
}

impl SimdScoreScratch {
    pub(crate) fn msv(&mut self, dsq: &[Dsq], l: usize, om: &OProfile) -> f32 {
        use crate::simd::msv_filter::{self, MsvResult};
        #[cfg(not(feature = "tracehash"))]
        let result = unsafe {
            msv_filter::p7_msv_filter_with_scratch_rust_helper(dsq, l, om, &mut self.msv)
        };
        #[cfg(feature = "tracehash")]
        let result = unsafe { msv_filter::p7_msv_filter(dsq, l, om) };
        match result {
            MsvResult::Ok(score) => score,
            MsvResult::Overflow => f32::INFINITY,
        }
    }

    pub(crate) fn viterbi(&mut self, dsq: &[Dsq], l: usize, om: &OProfile) -> f32 {
        use crate::simd::vit_filter::{self, VitResult};
        match unsafe { vit_filter::p7_viterbi_filter_with_scratch(dsq, l, om, &mut self.viterbi) } {
            VitResult::Ok(score) => score,
            VitResult::Overflow => f32::INFINITY,
        }
    }

    pub(crate) fn forward(&mut self, dsq: &[Dsq], l: usize, om: &OProfile) -> f32 {
        unsafe {
            crate::simd::fwd_filter::forward_parser_score_with_scratch(
                dsq,
                0,
                l,
                om,
                &mut self.forward,
            )
        }
    }
}

/// Determine the length-corrected local lambda for an HMM.
///
/// The true lambda is `log(2)`; this returns the edge-corrected estimate
/// `log(2) + 1.44 / (M * H)`, where H is the mean match-state relative
/// entropy in bits. Used for both Viterbi Gumbel and Forward exponential
/// tails. Counterpart to C's `p7_Lambda()`.
/// `hmm` must contain normalized emission probabilities for a nonempty
/// model; `bg` must use the same alphabet. The result is the positive
/// rate parameter used with bit-score distributions. Zero relative entropy
/// makes the correction infinite.
pub fn p7_lambda(hmm: &Hmm, bg: &Bg) -> f32 {
    p7_lambda_f64(hmm, bg) as f32
}

/// C: p7_Lambda (hmmer/src/evalues.c)
///
/// [`p7_lambda`] in double precision, as C computes it: the calibration
/// fits use this value; only the stored parameters are rounded to `float`.
pub(crate) fn p7_lambda_f64(hmm: &Hmm, bg: &Bg) -> f64 {
    let background = &bg.f[..bg.f.len().min(hmm.abc_k)];
    let h = hmm
        .mat
        .iter()
        .take(hmm.m + 1)
        .skip(1)
        .map(|row| f_rel_entropy_c(row, background) as f64)
        .sum::<f64>()
        / hmm.m as f64;

    // lambda with edge-correction: log(2) + 1.44 / (M * H)
    ESL_CONST_LOG2 + 1.44 / (hmm.m as f64 * h)
}

/// Calibrate E-value parameters for an HMM by simulation.
///
/// Computes lambda analytically, then runs short Monte Carlo simulations to
/// fit MSV Gumbel mu, Viterbi Gumbel mu, and Forward exponential-tail tau.
/// Stores results in `hmm.evparam[]` and sets P7H_STATS.
/// Counterpart to C's `p7_Calibrate()`.
///
/// Like C's `p7_Calibrate()`, this fails when one of the fits fails; the error
/// string is C's `errbuf` text (`failed to determine msv mu` / `vit mu` /
/// `fwd tau`, evalues.c:105-107), which the drivers wrap as `build failed: %s`.
/// On failure `hmm.evparam` may be partially written and `P7H_STATS` is not
/// raised, as in C.
/// `abc`, `bg`, and `hmm` must use the same alphabet, and `hmm` must already
/// contain model probabilities rather than training counts. Uses seed 42
/// and [`CalibrationConfig::default`] for reproducible simulations.
pub fn calibrate(hmm: &mut Hmm, abc: &Alphabet, bg: &Bg) -> Result<(), String> {
    calibrate_with_seed(hmm, abc, bg, 42)
}

/// Calibrate E-value parameters with a caller-selected Easel fast RNG seed.
/// Uses the same model/alphabet prerequisites, mutation, and fit errors as
/// [`calibrate`], with default simulation settings and the supplied `seed`.
/// See [`crate::util::random::MersenneTwister::new`] for seed-zero behavior.
pub fn calibrate_with_seed(
    hmm: &mut Hmm,
    abc: &Alphabet,
    bg: &Bg,
    seed: u32,
) -> Result<(), String> {
    calibrate_with_config(hmm, abc, bg, seed, CalibrationConfig::default())
}

/// Calibrate E-value parameters with caller-selected simulation lengths,
/// counts, Forward tail mass, and Easel fast RNG seed.
/// `hmm` must be a probabilistic model, and `abc` and `bg` must match its
/// alphabet. Simulation lengths count residues, counts specify the number
/// of independently sampled sequences, and `config.eft` is the fraction
/// of the Forward score distribution fitted as a tail (between 0 and 1).
/// Use positive lengths and counts large enough for distribution fitting.
///
/// Writes `hmm.evparam` and sets `P7H_STATS` on success. Returns a string
/// identifying the failed fit; earlier fit parameters may already have
/// been written when an error is returned.
pub fn calibrate_with_config(
    hmm: &mut Hmm,
    abc: &Alphabet,
    bg: &Bg,
    seed: u32,
    config: CalibrationConfig,
) -> Result<(), String> {
    config.validate().map_err(|e| e.to_string())?;
    check_calibration_inputs(hmm, abc, bg).map_err(|e| e.to_string())?;
    let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();

    // C keeps lambda in a double for the fits (evalues.c:104-107) and
    // rounds it to float only when storing it.
    let lambda = p7_lambda_f64(hmm, bg);
    let mut rng = MersenneTwister::new(seed);
    let mut gm = Profile::new(hmm.m, abc);
    profile_config(hmm, bg, &mut gm, config.ev_l as i32, P7_LOCAL)
        .map_err(|_| "failed to determine msv mu".to_string())?;
    let mut om = OProfile::convert_unchecked(&gm);
    let mut bg = bg.clone();
    let sampler = IidSampler::new(&bg.f);
    let mut dsq = Vec::new();
    let mut scratch = SimdScoreScratch::default();

    let msv_maxsc = msv_overflow_maxsc(om.base_b, om.scale_b);
    let vit_maxsc = viterbi_overflow_maxsc(om.base_w, om.scale_w);
    let mut collect_scores =
        |l, n, kernel: fn(&mut SimdScoreScratch, &[Dsq], usize, &OProfile) -> f32, overflow| {
            om.reconfig_length(l as i32);
            bg.set_length(l);
            let null = bg.null_one(l);
            (0..n)
                .map(|_| {
                    sampler.draw(&mut dsq, l, || rng.next_f64());
                    let score = kernel(&mut scratch, &dsq, l, &om);
                    let score = if score == f32::INFINITY {
                        overflow
                    } else {
                        score
                    };
                    simulated_bitscore(score, null)
                })
                .collect::<Vec<_>>()
        };

    let mmu = {
        let scores = collect_scores(config.em_l, config.em_n, SimdScoreScratch::msv, msv_maxsc);
        stats::gumbel::fit_complete_loc(&scores, lambda)
            .map_err(|_| "failed to determine msv mu".to_string())?
    };
    hmm.evparam[P7_MMU] = mmu as f32;
    hmm.evparam[P7_MLAMBDA] = lambda as f32;

    let vmu = {
        let scores = collect_scores(
            config.ev_l,
            config.ev_n,
            SimdScoreScratch::viterbi,
            vit_maxsc,
        );
        stats::gumbel::fit_complete_loc(&scores, lambda)
            .map_err(|_| "failed to determine vit mu".to_string())?
    };
    hmm.evparam[P7_VMU] = vmu as f32;
    hmm.evparam[P7_VLAMBDA] = lambda as f32;

    let fwd_scores = collect_scores(
        config.ef_l,
        config.ef_n,
        SimdScoreScratch::forward,
        f32::INFINITY,
    );
    let (gmu, glam) = stats::gumbel::fit_complete(&fwd_scores)
        .map_err(|_| "failed to determine fwd tau".to_string())?;
    let ftau = stats::gumbel::invcdf(1.0 - config.eft, gmu, glam) + c_log_f64(config.eft) / lambda;
    hmm.evparam[P7_FTAU] = ftau as f32;
    hmm.evparam[P7_FLAMBDA] = lambda as f32;

    hmm.flags |= P7H_STATS;
    Ok(())
}

/// C: none (Rust-only)
///
/// Check that `hmm`, `abc` and `bg` agree on the alphabet and that the
/// model's tables have the dimensions its length says, so the simulations
/// below cannot index past them.
pub(crate) fn check_calibration_inputs(hmm: &Hmm, abc: &Alphabet, bg: &Bg) -> HmmerResult<()> {
    let model_abc = hmm.check_shape()?;
    if model_abc.abc_type != abc.abc_type || bg.f.len() != abc.k {
        return Err(HmmerError::Alphabet(
            "model, alphabet and background must use the same alphabet".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::random::Mt19937;
    use std::path::Path;

    #[test]
    fn prepared_sampler_matches_both_random_streams() {
        let amino = Bg::new(&Alphabet::amino());
        let dna = Bg::new(&Alphabet::dna());
        for weights in [amino.f.as_slice(), dna.f.as_slice(), &[0.0, 0.4, 0.6, 0.0]] {
            let sampler = IidSampler::new(weights);
            let mut mt = Mt19937::new(23);
            let mut mt_reference = Mt19937::new(23);
            let mut fast = MersenneTwister::new(23);
            let mut fast_reference = MersenneTwister::new(23);
            for _ in 0..10_000 {
                assert_eq!(
                    sampler.sample(mt.next_f64()),
                    mt_reference.sample_residue(weights)
                );
                assert_eq!(
                    sampler.sample(fast.next_f64()),
                    fast_reference.sample_residue(weights)
                );
            }
        }
    }

    #[test]
    fn simulated_bitscore_uses_float_subtraction_and_double_log2() {
        let sc = 16.0_f32;
        let null_sc = 1e-7_f32;
        let expected = sc as f64 / ESL_CONST_LOG2;

        assert_eq!(
            simulated_bitscore(sc, null_sc).to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn simd_overflow_max_scores_match_c_calibration_limits() {
        assert_eq!(
            msv_overflow_maxsc(190, (3.0 / ESL_CONST_LOG2) as f32).to_bits(),
            ((255.0_f32 - 190.0_f32) / ((3.0 / ESL_CONST_LOG2) as f32)).to_bits()
        );
        assert_eq!(
            viterbi_overflow_maxsc(12000, (500.0 / ESL_CONST_LOG2) as f32).to_bits(),
            ((32767.0_f32 - 12000.0_f32) / ((500.0 / ESL_CONST_LOG2) as f32)).to_bits()
        );
    }

    #[test]
    fn test_calibrate() {
        let mut hmm = crate::hmmfile::read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();

        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);

        // Save original params
        let orig_mmu = hmm.evparam[P7_MMU];

        // Re-calibrate
        calibrate(&mut hmm, &abc, &bg).unwrap();

        // Params should be in reasonable range
        assert!(hmm.evparam[P7_MMU].is_finite());
        assert!(hmm.evparam[P7_MLAMBDA] > 0.0);
        assert!(hmm.evparam[P7_VMU].is_finite());
        assert!(hmm.evparam[P7_FTAU].is_finite());

        // Should be in the same ballpark as original (within ~5)
        assert!(
            (hmm.evparam[P7_MMU] - orig_mmu).abs() < 5.0,
            "Calibrated MSV mu={} vs original={}, too different",
            hmm.evparam[P7_MMU],
            orig_mmu
        );
    }
}

#[cfg(test)]
mod lambda_test {
    use super::p7_lambda_f64;
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use std::path::Path;

    #[test]
    fn check_lambda_directly() {
        let hmm = crate::hmmfile::read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);

        let lambda = p7_lambda_f64(&hmm, &bg);
        assert!(
            (lambda - 0.72049).abs() < 0.001,
            "lambda={} too far from C's 0.72049",
            lambda
        );
    }
}
