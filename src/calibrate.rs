//! E-value calibration by simulation.
//! Port of evalues.c p7_Calibrate().

use crate::alphabet::{Alphabet, Dsq, DSQ_SENTINEL};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::*;
use crate::profile::*;
use crate::simd::oprofile::OProfile;
use crate::stats;

use crate::util::cmath::{c_log_f64, ESL_CONST_LOG2, ESL_CONST_LOG2R};
use crate::util::random::MersenneTwister;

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

/// Sample an iid digital sequence of length `l` from background frequencies `bg_f`.
/// Sentinels are added at positions 0 and l+1 so the result is 1-based.
fn random_seq(rng: &mut MersenneTwister, l: usize, bg_f: &[f32]) -> Vec<Dsq> {
    let mut dsq = Vec::with_capacity(l + 2);
    dsq.push(DSQ_SENTINEL);
    for _ in 0..l {
        dsq.push(rng.sample_residue(bg_f));
    }
    dsq.push(DSQ_SENTINEL);
    dsq
}

fn simulated_bitscore(sc: f32, null_sc: f32) -> f64 {
    (sc as f64 - null_sc as f64) / ESL_CONST_LOG2
}

fn msv_overflow_maxsc(base_b: u8, scale_b: f32) -> f32 {
    (255.0 - base_b as f32) / scale_b
}

fn viterbi_overflow_maxsc(base_w: i16, scale_w: f32) -> f32 {
    (32767.0 - base_w as f32) / scale_w
}

/// Score a simulated sequence with the optimized (quantized) MSV filter, mirroring
/// C's `p7_MSVMu`, which always calls `p7_MSVFilter`. Uses the SSE2 filter, which
/// runs over NEON on aarch64 (`simd::sse`); `maxsc` is the
/// quantized overflow cap `(255 - base_b)/scale_b`. There is intentionally no generic
/// DP fallback, so the byte-quantized scores match C on every supported target.
fn msv_filter_score(dsq: &[Dsq], l: usize, om: &OProfile, maxsc: f32) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        match unsafe { crate::simd::msv_filter::p7_msv_filter(dsq, l, om) } {
            crate::simd::msv_filter::MsvResult::Ok(s) => s,
            crate::simd::msv_filter::MsvResult::Overflow => maxsc,
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (dsq, l, om, maxsc);
        compile_error!(
            "calibration has no optimized MSV filter for this target; C always uses p7_MSVFilter"
        );
    }
}

/// Score a simulated sequence with the optimized (quantized) Viterbi filter, mirroring
/// C's `p7_ViterbiMu`, which always calls `p7_ViterbiFilter`. `maxsc` is the quantized
/// overflow cap `(32767 - base_w)/scale_w`.
fn viterbi_filter_score(dsq: &[Dsq], l: usize, om: &OProfile, maxsc: f32) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        match unsafe { crate::simd::vit_filter::p7_viterbi_filter(dsq, l, om) } {
            crate::simd::vit_filter::VitResult::Ok(s) => s,
            crate::simd::vit_filter::VitResult::Overflow => maxsc,
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (dsq, l, om, maxsc);
        compile_error!(
            "calibration has no optimized Viterbi filter for this target; C always uses p7_ViterbiFilter"
        );
    }
}

/// Score a simulated sequence with the optimized Forward parser, mirroring C's
/// `p7_Tau`, which always calls `p7_ForwardParser`.
fn forward_filter_score(dsq: &[Dsq], l: usize, om: &OProfile) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        unsafe { crate::simd::fwd_filter::forward_parser(dsq, l, om) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (dsq, l, om);
        compile_error!(
            "calibration has no optimized Forward parser for this target; C always uses p7_ForwardParser"
        );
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
    let k = hmm.abc_k;
    // Use f64 precision for entropy computation in bits (log2), matching C's double
    let mut h = 0.0_f64;

    for row in hmm.mat.iter().take(hmm.m + 1).skip(1) {
        let mut node_h = 0.0_f64;
        for (&p, &f) in row.iter().zip(&bg.f).take(k) {
            let (p, f) = (p as f64, f as f64);
            if p > 0.0 && f > 0.0 {
                node_h += p * c_log_f64(p / f) * ESL_CONST_LOG2R;
            }
        }
        h += node_h;
    }
    h /= hmm.m as f64;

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
    crate::logsum::p7_flogsuminit();

    // C keeps lambda in a double for the fits (evalues.c:104-107) and
    // rounds it to float only when storing it.
    let lambda = p7_lambda_f64(hmm, bg);
    let mut rng = MersenneTwister::new(seed);

    // MSV calibration (evalues.c:105)
    let mmu = calibrate_msv(hmm, abc, bg, lambda, config.em_l, config.em_n, &mut rng)
        .map_err(|_| "failed to determine msv mu".to_string())?;
    hmm.evparam[P7_MMU] = mmu;
    hmm.evparam[P7_MLAMBDA] = lambda as f32;

    // Viterbi calibration (evalues.c:106)
    let vmu = calibrate_viterbi(hmm, abc, bg, lambda, config.ev_l, config.ev_n, &mut rng)
        .map_err(|_| "failed to determine vit mu".to_string())?;
    hmm.evparam[P7_VMU] = vmu;
    hmm.evparam[P7_VLAMBDA] = lambda as f32;

    // Forward calibration (evalues.c:107)
    let (ftau, flambda) = calibrate_forward(
        hmm,
        abc,
        bg,
        lambda,
        config.ef_l,
        config.ef_n,
        config.eft,
        &mut rng,
    )
    .map_err(|_| "failed to determine fwd tau".to_string())?;
    hmm.evparam[P7_FTAU] = ftau;
    hmm.evparam[P7_FLAMBDA] = flambda as f32;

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

/// Estimate the MSV Gumbel location parameter mu by simulating random
/// sequences and ML-fitting their MSV bit scores at fixed `lambda`.
/// Counterpart to C's `p7_MSVMu()`.
fn calibrate_msv(
    hmm: &Hmm,
    abc: &crate::alphabet::Alphabet,
    bg: &Bg,
    lambda: f64,
    l: usize,
    n: usize,
    rng: &mut MersenneTwister,
) -> Result<f32, String> {
    let mut bg = bg.clone();
    bg.set_length(l);

    let mut gm = Profile::new(hmm.m, abc);
    profile_config(hmm, &bg, &mut gm, l as i32, P7_LOCAL).map_err(|e| e.to_string())?;
    let om = OProfile::convert_unchecked(&gm);
    let maxsc = msv_overflow_maxsc(om.base_b, om.scale_b);

    let mut scores = Vec::with_capacity(n);

    for _ in 0..n {
        // Match C p7_MSVMu loop order: xfIID, then NullOne, then MSVFilter.
        let dsq = random_seq(rng, l, &bg.f);
        let null_sc = bg.null_one(l);
        let sc = msv_filter_score(&dsq, l, &om, maxsc);
        let bits = simulated_bitscore(sc, null_sc);
        scores.push(bits);
    }

    // esl_gumbel_FitCompleteLoc (evalues.c:267 / :336); its failure is C's
    // "failed to determine msv mu" / "vit mu". C feeds every score to the
    // fit; there is no finiteness filtering or minimum-count fallback.
    let mu = stats::gumbel::fit_complete_loc(&scores, lambda).map_err(|e| e.to_string())?;
    Ok(mu as f32)
}

/// Estimate the Viterbi Gumbel location parameter mu by simulation and ML
/// fitting at fixed `lambda`. Counterpart to C's `p7_ViterbiMu()`.
fn calibrate_viterbi(
    hmm: &Hmm,
    abc: &crate::alphabet::Alphabet,
    bg: &Bg,
    lambda: f64,
    l: usize,
    n: usize,
    rng: &mut MersenneTwister,
) -> Result<f32, String> {
    let mut bg = bg.clone();
    bg.set_length(l);

    let mut gm = Profile::new(hmm.m, abc);
    profile_config(hmm, &bg, &mut gm, l as i32, P7_LOCAL).map_err(|e| e.to_string())?;
    let om = OProfile::convert_unchecked(&gm);
    let maxsc = viterbi_overflow_maxsc(om.base_w, om.scale_w);

    let mut scores = Vec::with_capacity(n);

    for _ in 0..n {
        // Match C p7_ViterbiMu loop order: xfIID, then NullOne, then ViterbiFilter.
        let dsq = random_seq(rng, l, &bg.f);
        let null_sc = bg.null_one(l);
        let sc = viterbi_filter_score(&dsq, l, &om, maxsc);
        let bits = simulated_bitscore(sc, null_sc);
        scores.push(bits);
    }

    // esl_gumbel_FitCompleteLoc (evalues.c:267 / :336); its failure is C's
    // "failed to determine msv mu" / "vit mu". C feeds every score to the
    // fit; there is no finiteness filtering or minimum-count fallback.
    let mu = stats::gumbel::fit_complete_loc(&scores, lambda).map_err(|e| e.to_string())?;
    Ok(mu as f32)
}

/// Estimate the Forward exponential-tail location `tau` by simulation:
/// fit a Gumbel to the simulated Forward scores, then back the origin off by
/// `log(tailp)/lambda` so the right tail of mass `tailp` has origin 1.0.
/// Returns `(tau, lambda)`. Counterpart to C's `p7_Tau()`.
#[allow(clippy::too_many_arguments)]
fn calibrate_forward(
    hmm: &Hmm,
    abc: &crate::alphabet::Alphabet,
    bg: &Bg,
    lambda: f64,
    l: usize,
    n: usize,
    tailp: f64,
    rng: &mut MersenneTwister,
) -> Result<(f32, f64), String> {
    let mut bg = bg.clone();
    bg.set_length(l);

    let mut gm = Profile::new(hmm.m, abc);
    profile_config(hmm, &bg, &mut gm, l as i32, P7_LOCAL).map_err(|e| e.to_string())?;
    let mut om = OProfile::convert_unchecked(&gm);
    // C: p7_Tau calls p7_oprofile_ReconfigLength(om, L), which sets the
    // N/C/J transition probabilities directly; converted from the profile's
    // log scores they can differ in the last bit and shift tau.
    om.reconfig_length(l as i32);

    let mut scores = Vec::with_capacity(n);

    for _ in 0..n {
        // Match C p7_Tau loop order: xfIID, then ForwardParser, then NullOne.
        let dsq = random_seq(rng, l, &bg.f);
        let sc = forward_filter_score(&dsq, l, &om);
        // p7_ForwardParser throws eslERANGE on a NaN score (fwdback.c:1191),
        // which p7_Tau propagates (evalues.c:433).
        if sc.is_nan() {
            return Err("forward score is NaN".to_string());
        }
        let null_sc = bg.null_one(l);
        let bits = simulated_bitscore(sc, null_sc);
        scores.push(bits);
    }

    // Fit Gumbel to Forward scores; esl_gumbel_FitComplete's eslENORESULT
    // (evalues.c:437) is C's "failed to determine fwd tau". No finiteness
    // filtering or minimum-count fallback, as in C.
    let (gmu, glam) = stats::gumbel::fit_complete(&scores).map_err(|e| e.to_string())?;

    // C code: tau = esl_gumbel_invcdf(1.0-tailp, gmu, glam) + (log(tailp) / lambda)
    // First find x where Gumbel tail mass = tailp, then back up by log(tailp)/lambda
    // to set the origin of the exponential tail to 1.0 instead of tailp.
    let tau = stats::gumbel::invcdf(1.0 - tailp, gmu, glam) + (c_log_f64(tailp) / lambda);

    Ok((tau as f32, lambda))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn simulated_bitscore_uses_double_log2() {
        let sc = 12.75_f32;
        let null_sc = -3.125_f32;
        let expected = (sc as f64 - null_sc as f64) / ESL_CONST_LOG2;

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
    use crate::alphabet::Alphabet;
    use crate::bg::Bg;
    use crate::util::cmath::{c_log_f64, ESL_CONST_LOG2, ESL_CONST_LOG2R};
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

        // Compute H (mean relative entropy) in bits (log2) to match C
        let mut h = 0.0_f64;
        for node in 1..=hmm.m {
            for x in 0..hmm.abc_k {
                let p = hmm.mat[node][x] as f64;
                let f = bg.f[x] as f64;
                if p > 0.0 && f > 0.0 {
                    h += p * c_log_f64(p / f) * ESL_CONST_LOG2R;
                }
            }
        }
        h /= hmm.m as f64;
        let lambda = ESL_CONST_LOG2 + 1.44 / (hmm.m as f64 * h);
        eprintln!("H={:.6} bits, lambda={:.5} (C expects 0.72049)", h, lambda);

        // Lambda should be close to C's 0.72049
        assert!(
            (lambda - 0.72049).abs() < 0.001,
            "lambda={} too far from C's 0.72049",
            lambda
        );
    }
}
