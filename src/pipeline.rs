//! Search pipeline using SIMD MSV + Viterbi + Forward filters.

use crate::bg::Bg;
use crate::dp::gmx::Gmx;
use crate::errors::HmmerResult;
use crate::profile::*;
use crate::sequence::Sequence;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::msv_filter::MsvResult;
use crate::simd::oprofile::OProfile;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::vit_filter::{p7_viterbi_filter_with_scratch, VitResult};
use crate::stats;
use crate::tophits::*;
use crate::util::cmath::{c_exp_f64, c_log_f64, ESL_CONST_LOG2};

/// Tracehash hook: record a single MSV/bias/Viterbi filter decision for cross-impl validation.
#[cfg(feature = "tracehash")]
fn trace_pipeline_decision(
    function: &'static str,
    dsq: &[u8],
    l: usize,
    m: usize,
    score: f32,
    baseline: f32,
    pvalue: f64,
    ran: bool,
    passed: bool,
) {
    let mut th = match function {
        "pipeline_msv_decision" => tracehash::th_call!("pipeline_msv_decision"),
        "pipeline_bias_decision" => tracehash::th_call!("pipeline_bias_decision"),
        _ => tracehash::th_call!("pipeline_vit_decision"),
    };
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_u64(ran as u64);
    th.output_f32(score);
    th.output_f32(baseline);
    th.output_f32(pvalue as f32);
    th.output_u64(passed as u64);
    th.finish();
}

/// Tracehash hook: dump the full-sequence bias correction inputs and result.
#[cfg(feature = "tracehash")]
fn trace_pipeline_full_seq_bias_detail(
    dsq: &[u8],
    l: usize,
    m: usize,
    do_null2: bool,
    seq_correction_sum: f32,
    seq_correction_fsum: f32,
    omega: f32,
    log_omega: f64,
    bias_arg: f32,
    flogsum_index: u64,
    seqbias: f32,
) {
    let mut th = tracehash::th_call!("pipeline_full_seq_bias_detail");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_u64(do_null2 as u64);
    th.output_f32(seq_correction_sum);
    th.output_f32(seq_correction_fsum);
    th.output_f32(omega);
    th.output_u64(log_omega.to_bits());
    th.output_f32(bias_arg);
    th.output_u64(flogsum_index);
    th.output_f32(seqbias);
    th.finish();
}

/// Tracehash hook: dump intermediate per-sequence score components and emit per-field traces.
#[cfg(feature = "tracehash")]
#[allow(clippy::too_many_arguments)]
fn trace_pipeline_score_components(
    dsq: &[u8],
    l: usize,
    m: usize,
    fwd_sc: f32,
    null_sc: f32,
    full_seq_bias: f32,
    pre_score: f32,
    direct_seq_score: f32,
    sum_score_nats: f32,
    sum_bias: f32,
    pre2_score: f32,
    sum_score: f32,
    final_pre_score: f32,
    final_seq_score: f32,
    ld: usize,
    ndom: usize,
) {
    let mut th = tracehash::th_call!("pipeline_score_components");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_f32(fwd_sc);
    th.output_f32(null_sc);
    th.output_f32(full_seq_bias);
    th.output_f32(pre_score);
    th.output_f32(direct_seq_score);
    th.output_f32(sum_score_nats);
    th.output_f32(sum_bias);
    th.output_f32(pre2_score);
    th.output_f32(sum_score);
    th.output_f32(final_pre_score);
    th.output_f32(final_seq_score);
    th.output_u64(ld as u64);
    th.output_u64(ndom as u64);
    th.finish();

    macro_rules! emit_f32 {
        ($name:literal, $value:expr) => {{
            let mut th = tracehash::th_call!($name);
            th.input_usize(l);
            th.input_usize(m);
            th.input_bytes(&dsq[1..=l]);
            th.output_f32($value);
            th.output_f32_quant($value, 1.0e-5);
            th.finish();
        }};
    }
    emit_f32!("pipeline_score_fwd_sc", fwd_sc);
    emit_f32!("pipeline_score_full_seq_bias", full_seq_bias);
    emit_f32!("pipeline_score_direct_seq", direct_seq_score);
    emit_f32!("pipeline_score_sum_nats", sum_score_nats);
    emit_f32!("pipeline_score_sum_bias", sum_bias);
    emit_f32!("pipeline_score_sum_bits", sum_score);
    emit_f32!("pipeline_score_final_seq", final_seq_score);

    let mut th = tracehash::th_call!("pipeline_score_lengths");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_u64(ld as u64);
    th.output_u64(ndom as u64);
    th.finish();
}

/// Tracehash helper: bucket a flogsum() input that should round to 0, for hash stability.
#[cfg(feature = "tracehash")]
fn flogsum_index_for_zero_arg(value: f32) -> u64 {
    if value == f32::NEG_INFINITY || value.abs() >= 15.7 {
        u64::MAX
    } else {
        (value.abs() * 1000.0) as u64
    }
}

/// Tracehash hook: dump one candidate domain's envelope and bias correction.
#[cfg(feature = "tracehash")]
fn trace_pipeline_domain_score_candidate(
    dsq: &[u8],
    l: usize,
    m: usize,
    domain_idx: usize,
    ienv: i64,
    jenv: i64,
    envsc: f32,
    domcorrection: f32,
    use_domain: bool,
) {
    let mut th = tracehash::th_call!("pipeline_domain_score_candidate");
    th.input_usize(l);
    th.input_usize(m);
    th.input_usize(domain_idx);
    th.input_bytes(&dsq[1..=l]);
    th.output_u64(ienv as u64);
    th.output_u64(jenv as u64);
    th.output_f32(envsc);
    th.output_f32(domcorrection);
    th.output_u64(use_domain as u64);
    th.finish();
}

/// How Z/domZ was set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZSetBy {
    /// Automatically counted from number of targets.
    Ntargets,
    /// Explicitly set by user via -Z / --domZ.
    Option,
}

/// Model-specific bit-score cutoff mode (--cut_ga, --cut_nc, --cut_tc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BitCutoff {
    None,
    GA,
    TC,
    NC,
}

/// A reporting or inclusion threshold: by E-value or by bit score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Threshold {
    /// Accept hits with E-value at or below this value (`-E`, `--incE`, ...).
    Evalue(f64),
    /// Accept hits with bit score at or above this value (`-T`, `--incT`, ...).
    Bits(f64),
}

/// A model-specific bit-score cutoff from the model's annotation
/// (`--cut_ga`, `--cut_tc`, `--cut_nc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCutoff {
    /// Pfam gathering threshold (`GA`).
    Gathering,
    /// Trusted cutoff (`TC`).
    Trusted,
    /// Noise cutoff (`NC`).
    Noise,
}

impl ModelCutoff {
    fn bit_cutoff(self) -> BitCutoff {
        match self {
            ModelCutoff::Gathering => BitCutoff::GA,
            ModelCutoff::Trusted => BitCutoff::TC,
            ModelCutoff::Noise => BitCutoff::NC,
        }
    }
}

/// Every setting of the comparison pipeline that a search command exposes.
///
/// One field per option read by C `p7_pipeline_Create` (the `-E`, `-T`,
/// `--domE`, `--incE`, `--cut_ga`, `-Z`, `--F1`, `--max`, `--nobias`,
/// `--nonull2`, `--seed`, `--B1` ... options). Build a [`Pipeline`] from it with
/// [`Pipeline::from_options`].
///
/// Defaults differ between commands, so start from the constructor for the
/// command whose behaviour you want ([`Self::hmmsearch`],
/// [`Self::nhmmer`], ...); `Default` equals [`Self::hmmsearch`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PipelineOptions {
    /// Per-sequence reporting threshold (`-E` / `-T`; default E-value 10).
    pub report: Threshold,
    /// Per-domain reporting threshold (`--domE` / `--domT`; default E-value 10).
    pub domain_report: Threshold,
    /// Per-sequence inclusion threshold (`--incE` / `--incT`; default E-value 0.01).
    pub include: Threshold,
    /// Per-domain inclusion threshold (`--incdomE` / `--incdomT`; default E-value 0.01).
    pub domain_include: Threshold,
    /// Use the model's own GA/TC/NC cutoffs for all four thresholds instead
    /// (`--cut_ga` / `--cut_tc` / `--cut_nc`). The model must carry them.
    pub model_cutoff: Option<ModelCutoff>,
    /// Effective database size for E-values (`-Z`); `None` counts targets.
    pub database_size: Option<f64>,
    /// Effective domain search space (`--domZ`); `None` uses the number of
    /// reported sequences.
    pub domain_database_size: Option<f64>,
    /// MSV filter P-value threshold (`--F1`).
    pub f1: f64,
    /// Viterbi filter P-value threshold (`--F2`).
    pub f2: f64,
    /// Forward filter P-value threshold (`--F3`).
    pub f3: f64,
    /// Turn off all filters (`--max`): F2 = F3 = 1, no bias filter, and F1 = 1
    /// (0.3 for long-target searches).
    pub max_sensitivity: bool,
    /// Composition bias filter (`--nobias` turns it off).
    pub bias_filter: bool,
    /// Null2 biased-composition score correction (`--nonull2` turns it off).
    pub null2: bool,
    /// Random seed for stochastic traceback; 0 picks an arbitrary seed
    /// (`--seed`).
    pub seed: u32,
    /// Long-target bias-filter window lengths (`--B1`, `--B2`, `--B3`); used
    /// only by nucleotide (long-target) searches.
    pub bias_windows: [usize; 3],
    /// Compute alignment display data for hits (`--noali` only suppresses
    /// printing; this is needed for any alignment output).
    pub alignment_display: bool,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self::hmmsearch()
    }
}

impl PipelineOptions {
    /// `hmmsearch` defaults (also `hmmscan` and `phmmer`).
    pub fn hmmsearch() -> Self {
        Self {
            report: Threshold::Evalue(10.0),
            domain_report: Threshold::Evalue(10.0),
            include: Threshold::Evalue(0.01),
            domain_include: Threshold::Evalue(0.01),
            model_cutoff: None,
            database_size: None,
            domain_database_size: None,
            f1: 0.02,
            f2: 1e-3,
            f3: 1e-5,
            max_sensitivity: false,
            bias_filter: true,
            null2: true,
            seed: 42,
            bias_windows: [110, 240, 1000],
            alignment_display: true,
        }
    }

    /// `hmmscan` defaults (same as `hmmsearch`).
    pub fn hmmscan() -> Self {
        Self::hmmsearch()
    }

    /// `phmmer` defaults (same as `hmmsearch`).
    pub fn phmmer() -> Self {
        Self::hmmsearch()
    }

    /// `jackhmmer` defaults: as `hmmsearch`, but stricter inclusion
    /// thresholds (`--incE`/`--incdomE` 0.001, jackhmmer.c option table), since
    /// included hits are fed into the next iteration's model.
    pub fn jackhmmer() -> Self {
        Self {
            include: Threshold::Evalue(0.001),
            domain_include: Threshold::Evalue(0.001),
            ..Self::hmmsearch()
        }
    }

    /// `nhmmer` defaults for sequence-file targets: F2 = 3e-3, F3 = 3e-5
    /// (nhmmer.c option table). FM-index targets use F1 = 0.03 instead; see
    /// [`Self::nhmmer_fm`].
    pub fn nhmmer() -> Self {
        Self {
            f2: 3e-3,
            f3: 3e-5,
            ..Self::hmmsearch()
        }
    }

    /// `nhmmer` defaults for FM-index (`makehmmerdb`) targets: as
    /// [`Self::nhmmer`] with F1 = 0.03 (nhmmer.c:1020).
    pub fn nhmmer_fm() -> Self {
        Self {
            f1: 0.03,
            ..Self::nhmmer()
        }
    }

    /// `nhmmscan` defaults (same filter thresholds as `nhmmer`).
    pub fn nhmmscan() -> Self {
        Self::nhmmer()
    }

    /// Check that every value is in its valid range.
    pub fn validate(&self) -> crate::errors::HmmerResult<()> {
        self.validate_impl(false)
    }

    /// Easel's filter cutoffs accept any finite real and bias windows can be zero.
    pub(crate) fn validate_for_cli(&self) -> crate::errors::HmmerResult<()> {
        self.validate_impl(true)
    }

    fn validate_impl(&self, cli: bool) -> crate::errors::HmmerResult<()> {
        use crate::errors::HmmerError;
        for (label, t) in [
            ("report", self.report),
            ("domain_report", self.domain_report),
            ("include", self.include),
            ("domain_include", self.domain_include),
        ] {
            match t {
                Threshold::Evalue(e) if !e.is_finite() || e <= 0.0 => {
                    return Err(HmmerError::InvalidArg(format!(
                        "{label} E-value threshold must be finite and positive"
                    )));
                }
                Threshold::Bits(b) if !b.is_finite() => {
                    return Err(HmmerError::InvalidArg(format!(
                        "{label} bit-score threshold must be finite"
                    )));
                }
                _ => {}
            }
        }
        for (label, z) in [
            ("database_size", self.database_size),
            ("domain_database_size", self.domain_database_size),
        ] {
            if z.is_some_and(|z| !z.is_finite() || z <= 0.0) {
                return Err(HmmerError::InvalidArg(format!(
                    "{label} must be finite and positive"
                )));
            }
        }
        for (label, f) in [("f1", self.f1), ("f2", self.f2), ("f3", self.f3)] {
            if !f.is_finite() || (!cli && f <= 0.0) {
                let validity = if cli { "finite" } else { "finite and positive" };
                return Err(HmmerError::InvalidArg(format!(
                    "{label} filter threshold must be {validity}"
                )));
            }
        }
        if !cli && self.bias_windows.contains(&0) {
            return Err(HmmerError::InvalidArg(
                "bias window lengths must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Pipeline configuration and state.
#[non_exhaustive]
pub struct Pipeline {
    // Thresholds
    pub f1: f64, // MSV filter threshold (default 0.02)
    pub f2: f64, // Viterbi filter threshold (default 1e-3)
    pub f3: f64, // Forward filter threshold (default 1e-5)

    // Reporting thresholds (E-value based)
    pub e_value_threshold: f64,     // per-sequence E-value (default 10.0)
    pub dom_e_value_threshold: f64, // per-domain E-value (default 10.0)
    pub inc_e: f64,                 // inclusion E-value (default 0.01)
    pub inc_dome: f64,              // domain inclusion E-value (default 0.01)

    // Reporting thresholds (score based, set by -T/--domT/--incT/--incdomT or --cut_*)
    pub t: Option<f64>,         // per-sequence score threshold
    pub dom_t: Option<f64>,     // per-domain score threshold
    pub inc_t: Option<f64>,     // inclusion score threshold
    pub inc_dom_t: Option<f64>, // domain inclusion score threshold

    // Whether to use E-value or score thresholds
    pub by_e: bool,        // report by E-value (default true)
    pub dom_by_e: bool,    // report domains by E-value (default true)
    pub inc_by_e: bool,    // include by E-value (default true)
    pub incdom_by_e: bool, // include domains by E-value (default true)

    // Model-specific bit cutoffs
    pub use_bit_cutoffs: BitCutoff,

    // Flags
    pub do_biasfilter: bool,
    pub do_null2: bool,
    pub do_max: bool, // if true, skip MSV/Viterbi filters
    pub do_alignment: bool,
    pub do_alignment_display: bool,
    pub seed: u32, // RNG seed for stochastic traceback (default 42, 0 = arbitrary)
    // long_target = nhmmer-style DNA genome search. Switches domain-scoring to
    // reconfigure the profile's rest-length per envelope, matching C
    // `rescore_isolated_domain()`'s `if (long_target) ReconfigRestLength(om, j-i+1)`.
    pub long_target: bool,
    pub long_target_b3: usize,

    // Statistics
    pub n_past_msv: u64,
    pub n_past_bias: u64,
    pub n_past_vit: u64,
    pub n_past_fwd: u64,
    pub n_targets: u64,
    pub z: f64,    // database size (number of sequences) for E-value
    pub domz: f64, // domain database size
    pub z_setby: ZSetBy,
    pub domz_setby: ZSetBy,

    // E-value parameters (from HMM)
    pub evparam: [f32; 6],

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "aarch64"),
        not(feature = "tracehash")
    ))]
    msv_dp: Vec<crate::simd::sse::__m128i>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    vit_dp: Vec<crate::simd::sse::__m128i>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fwd_dp: Vec<crate::simd::sse::__m128>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fwd_pmx: crate::simd::probmx::ProbMx,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    domain_scratch: crate::domaindef::DomainSimdScratch,
}

impl Pipeline {
    /// Create a new accelerated comparison pipeline with default thresholds.
    /// Port of `p7_pipeline_Create()`: sets reporting/inclusion E-values, F1/F2/F3
    /// filter thresholds, RNG seed, and bias/null2 flags to HMMER 3 defaults.
    pub fn new() -> Self {
        Pipeline {
            f1: 0.02,
            f2: 1e-3,
            f3: 1e-5,
            e_value_threshold: 10.0,
            dom_e_value_threshold: 10.0,
            inc_e: 0.01,
            inc_dome: 0.01,
            t: None,
            dom_t: None,
            inc_t: None,
            inc_dom_t: None,
            by_e: true,
            dom_by_e: true,
            inc_by_e: true,
            incdom_by_e: true,
            use_bit_cutoffs: BitCutoff::None,
            do_biasfilter: true,
            do_null2: true,
            do_max: false,
            do_alignment: true,
            do_alignment_display: true,
            seed: 42,
            long_target: false,
            long_target_b3: 1000,
            n_past_msv: 0,
            n_past_bias: 0,
            n_past_vit: 0,
            n_past_fwd: 0,
            n_targets: 0,
            z: 0.0,
            domz: 0.0,
            z_setby: ZSetBy::Ntargets,
            domz_setby: ZSetBy::Ntargets,
            evparam: [0.0; 6],
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "aarch64"),
                not(feature = "tracehash")
            ))]
            msv_dp: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            vit_dp: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            fwd_dp: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            fwd_pmx: crate::simd::probmx::ProbMx::empty(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            domain_scratch: crate::domaindef::DomainSimdScratch::new(),
        }
    }

    /// C: p7_pipeline_Create (hmmer/src/p7_pipeline.c), configuration part
    ///
    /// Create a pipeline configured from `opts`. `long_target` selects the
    /// nucleotide long-target behaviour (`--max` then sets F1 = 0.3, as C
    /// does). Call [`Self::new_model`] (and, with a model cutoff,
    /// [`Self::new_model_thresholds`]) before running it.
    pub fn from_options(opts: &PipelineOptions, long_target: bool) -> Self {
        let mut pli = Self::new();
        pli.seed = opts.seed;
        pli.long_target = long_target;

        // Reporting thresholds.
        match opts.report {
            Threshold::Evalue(e) => pli.e_value_threshold = e,
            Threshold::Bits(t) => {
                pli.t = Some(t);
                pli.by_e = false;
            }
        }
        match opts.domain_report {
            Threshold::Evalue(e) => pli.dom_e_value_threshold = e,
            Threshold::Bits(t) => {
                pli.dom_t = Some(t);
                pli.dom_by_e = false;
            }
        }

        // Inclusion thresholds.
        match opts.include {
            Threshold::Evalue(e) => pli.inc_e = e,
            Threshold::Bits(t) => {
                pli.inc_t = Some(t);
                pli.inc_by_e = false;
            }
        }
        match opts.domain_include {
            Threshold::Evalue(e) => pli.inc_dome = e,
            Threshold::Bits(t) => {
                pli.inc_dom_t = Some(t);
                pli.incdom_by_e = false;
            }
        }

        // Model-specific thresholds; values are loaded per model by
        // `new_model_thresholds`.
        // As in C, the four bit thresholds are 0.0 until a model's cutoffs are
        // loaded; phmmer relies on that (its query model has no cutoffs).
        if let Some(cutoff) = opts.model_cutoff {
            pli.use_bit_cutoffs = cutoff.bit_cutoff();
            pli.by_e = false;
            pli.dom_by_e = false;
            pli.inc_by_e = false;
            pli.incdom_by_e = false;
            pli.t = Some(0.0);
            pli.dom_t = Some(0.0);
            pli.inc_t = Some(0.0);
            pli.inc_dom_t = Some(0.0);
        }

        // Search space sizes for E-value calculations.
        if let Some(z) = opts.database_size {
            pli.z = z;
            pli.z_setby = ZSetBy::Option;
        }
        if let Some(domz) = opts.domain_database_size {
            pli.domz = domz;
            pli.domz_setby = ZSetBy::Option;
        }

        // Acceleration thresholds.
        pli.f1 = opts.f1.min(1.0);
        pli.f2 = opts.f2.min(1.0);
        pli.f3 = opts.f3.min(1.0);
        pli.long_target_b3 = opts.bias_windows[2];
        if opts.max_sensitivity {
            pli.do_max = true;
            pli.do_biasfilter = false;
            pli.f2 = 1.0;
            pli.f3 = 1.0;
            pli.f1 = if long_target { 0.3 } else { 1.0 };
        }
        if !opts.null2 {
            pli.do_null2 = false;
        }
        if !opts.bias_filter {
            pli.do_biasfilter = false;
        }
        pli.do_alignment_display = opts.alignment_display;
        pli
    }

    /// A fresh pipeline with this pipeline's configuration and model
    /// parameters, empty scratch space and zeroed counters, for scoring
    /// targets on another thread. Its counters are added back with
    /// [`Self::merge_counts`].
    pub fn worker(&self) -> Self {
        let mut w = Self::new();
        w.f1 = self.f1;
        w.f2 = self.f2;
        w.f3 = self.f3;
        w.e_value_threshold = self.e_value_threshold;
        w.dom_e_value_threshold = self.dom_e_value_threshold;
        w.inc_e = self.inc_e;
        w.inc_dome = self.inc_dome;
        w.t = self.t;
        w.dom_t = self.dom_t;
        w.inc_t = self.inc_t;
        w.inc_dom_t = self.inc_dom_t;
        w.by_e = self.by_e;
        w.dom_by_e = self.dom_by_e;
        w.inc_by_e = self.inc_by_e;
        w.incdom_by_e = self.incdom_by_e;
        w.use_bit_cutoffs = self.use_bit_cutoffs;
        w.do_biasfilter = self.do_biasfilter;
        w.do_null2 = self.do_null2;
        w.do_max = self.do_max;
        w.do_alignment = self.do_alignment;
        w.do_alignment_display = self.do_alignment_display;
        w.seed = self.seed;
        w.long_target = self.long_target;
        w.long_target_b3 = self.long_target_b3;
        w.z = self.z;
        w.domz = self.domz;
        w.z_setby = self.z_setby;
        w.domz_setby = self.domz_setby;
        w.evparam = self.evparam;
        w
    }

    /// Zero the filter counters (`n_past_*`).
    pub fn reset_counts(&mut self) {
        self.n_past_msv = 0;
        self.n_past_bias = 0;
        self.n_past_vit = 0;
        self.n_past_fwd = 0;
    }

    /// Add a worker pipeline's filter counters to this one's.
    pub fn merge_counts(&mut self, worker: &Self) {
        self.n_past_msv += worker.n_past_msv;
        self.n_past_bias += worker.n_past_bias;
        self.n_past_vit += worker.n_past_vit;
        self.n_past_fwd += worker.n_past_fwd;
    }

    /// Configure the pipeline for a new query/target model.
    /// Port of `p7_pli_NewModel()`: copies the model's E-value calibration
    /// parameters into the pipeline so subsequent filter p-values use them.
    /// Use a calibrated profile and call this whenever switching models.
    /// This does not reset accumulated target/filter counters or load annotated
    /// bit-score cutoffs; use [`Self::new_model_thresholds`] for those.
    pub fn new_model(&mut self, gm: &Profile) {
        self.evparam = gm.evparam;
    }

    /// True when target ranking should follow bit score instead of P-value.
    /// `TopHits` sorts ascending, so score-based sort keys are stored as
    /// negative scores to keep higher-scoring hits first.
    pub fn score_sort_active(&self) -> bool {
        self.use_bit_cutoffs != BitCutoff::None || (!self.inc_by_e && self.inc_t.is_some())
    }

    /// Return the ascending sort key for a target with `score` in bits and
    /// `lnp` equal to the natural logarithm of its P-value. Depending on the
    /// configured ranking mode, the key is either `-score` or `lnp`.
    pub fn hit_sortkey(&self, score: f32, lnp: f64) -> f64 {
        if self.score_sort_active() {
            -(score as f64)
        } else {
            lnp
        }
    }

    /// Test a target against the current reporting threshold.
    ///
    /// `score` is its corrected bit score; `lnp` is its natural-log P-value
    /// (or the already adjusted significance value in long-target mode).
    /// For ordinary searches, P-values are multiplied by the current target
    /// database size before comparison with the E-value threshold.
    pub fn target_reportable(&self, score: f32, lnp: f64) -> bool {
        if self.by_e {
            if self.long_target {
                c_exp_f64(lnp) <= self.e_value_threshold
            } else {
                c_exp_f64(lnp) * self.current_target_z() <= self.e_value_threshold
            }
        } else if let Some(t) = self.t {
            score as f64 >= t
        } else {
            c_exp_f64(lnp) * self.current_target_z() <= self.e_value_threshold
        }
    }

    fn target_includable(&self, score: f32, lnp: f64) -> bool {
        if self.inc_by_e {
            if self.long_target {
                c_exp_f64(lnp) <= self.inc_e
            } else {
                c_exp_f64(lnp) * self.current_target_z() <= self.inc_e
            }
        } else if let Some(t) = self.inc_t {
            score as f64 >= t
        } else {
            c_exp_f64(lnp) * self.current_target_z() <= self.inc_e
        }
    }

    fn current_target_z(&self) -> f64 {
        match self.z_setby {
            ZSetBy::Option => self.z,
            ZSetBy::Ntargets => self.z.max(self.n_targets as f64).max(1.0),
        }
    }

    /// C: p7_pli_NewModelThresholds (hmmer/src/p7_pipeline.c)
    ///
    /// Apply model-specific bit-score cutoffs (--cut_ga, --cut_nc, --cut_tc).
    /// Called after new_model() when use_bit_cutoffs is set. Returns
    /// [`crate::errors::HmmerError::MissingCutoff`] if the model lacks the
    /// requested cutoff annotation.
    pub fn new_model_thresholds(
        &mut self,
        cutoffs: &[f32; crate::hmm::NCUTOFFS],
    ) -> crate::errors::HmmerResult<()> {
        use crate::errors::HmmerError;
        use crate::hmm::*;
        match self.use_bit_cutoffs {
            BitCutoff::GA => {
                if cutoffs[P7_GA1] == CUTOFF_UNSET || cutoffs[P7_GA2] == CUTOFF_UNSET {
                    return Err(HmmerError::MissingCutoff(
                        "GA cutoff not set in model".to_string(),
                    ));
                }
                self.t = Some(cutoffs[P7_GA1] as f64);
                self.inc_t = Some(cutoffs[P7_GA1] as f64);
                self.dom_t = Some(cutoffs[P7_GA2] as f64);
                self.inc_dom_t = Some(cutoffs[P7_GA2] as f64);
            }
            BitCutoff::TC => {
                if cutoffs[P7_TC1] == CUTOFF_UNSET || cutoffs[P7_TC2] == CUTOFF_UNSET {
                    return Err(HmmerError::MissingCutoff(
                        "TC cutoff not set in model".to_string(),
                    ));
                }
                self.t = Some(cutoffs[P7_TC1] as f64);
                self.inc_t = Some(cutoffs[P7_TC1] as f64);
                self.dom_t = Some(cutoffs[P7_TC2] as f64);
                self.inc_dom_t = Some(cutoffs[P7_TC2] as f64);
            }
            BitCutoff::NC => {
                if cutoffs[P7_NC1] == CUTOFF_UNSET || cutoffs[P7_NC2] == CUTOFF_UNSET {
                    return Err(HmmerError::MissingCutoff(
                        "NC cutoff not set in model".to_string(),
                    ));
                }
                self.t = Some(cutoffs[P7_NC1] as f64);
                self.inc_t = Some(cutoffs[P7_NC1] as f64);
                self.dom_t = Some(cutoffs[P7_NC2] as f64);
                self.inc_dom_t = Some(cutoffs[P7_NC2] as f64);
            }
            BitCutoff::None => {}
        }

        if self.use_bit_cutoffs != BitCutoff::None {
            self.by_e = false;
            self.dom_by_e = false;
            self.inc_by_e = false;
            self.incdom_by_e = false;
        }
        Ok(())
    }

    /// Convenience wrapper: run the pipeline without requiring mutable profiles.
    /// Clones the profile and oprofile internally (~200KB per call).
    /// For high-throughput use, prefer `run()` with `&mut` profiles.
    /// Arguments and the return value follow [`Self::run`], including its model
    /// and alphabet prerequisites. Results are appended to `th`, and pipeline
    /// counters still accumulate; only the two input profiles are cloned.
    pub fn run_cloned(
        &mut self,
        gm: &Profile,
        om: &OProfile,
        bg: &Bg,
        hmm: &crate::hmm::Hmm,
        sq: &Sequence,
        th: &mut TopHits,
    ) -> HmmerResult<bool> {
        let mut gm = gm.clone();
        let mut om = om.clone();
        self.run(&mut gm, &mut om, bg, hmm, sq, th)
    }

    /// Run the pipeline on a single sequence.
    /// Uses SIMD MSV filter for the first stage, then SIMD Viterbi and Forward.
    /// Reconfigures profile/oprofile length model per sequence (matching C).
    /// `om` is the SIMD-optimized profile, `hmm` is needed for domain definition.
    ///
    /// # Caller contract
    ///
    /// Call [`Self::new_model`] for this model first. `gm`, `om`, and `hmm`
    /// must describe the same calibrated model, and `bg` and `sq` must use
    /// its alphabet. `sq.n` counts residues, excluding digital sentinels;
    /// `sq.dsq[1..=sq.n]` contains the target residues.
    ///
    /// The profiles are updated for `sq.n` internally; callers do not need to
    /// choose a target length in advance. Pipeline counters accumulate across
    /// calls, and accepted hits are appended to `th`.
    ///
    /// Returns `true` when a candidate hit was added, or `false` for an empty
    /// target, a filtered target, or a comparison that did not produce a
    /// stored hit. Final reporting/inclusion flags and counts can be
    /// applied with [`TopHits::threshold`].
    /// Returns [`crate::errors::HmmerError::InvalidArg`] or
    /// [`crate::errors::HmmerError::Alphabet`] if `gm`, `om`, `hmm` and `bg`
    /// disagree on model length or alphabet, or their tables do not fit them,
    /// or if `sq` is shorter than `sq.n + 2` codes, longer than `i32::MAX`
    /// residues, or holds a code outside the model's alphabet; and an
    /// error if a DP matrix for this target cannot be sized (size overflow)
    /// or the model alphabet is unknown.
    ///
    /// Scoring runs in HMMER's floating point mode (subnormals flushed to
    /// zero, as C's `impl_Init`); the calling thread's mode is restored
    /// before returning.
    pub fn run(
        &mut self,
        gm: &mut Profile,
        om: &mut OProfile,
        bg: &Bg,
        hmm: &crate::hmm::Hmm,
        sq: &Sequence,
        th: &mut TopHits,
    ) -> HmmerResult<bool> {
        check_model_inputs(gm, om, bg, hmm)?;
        check_target_codes(sq, gm.abc_kp)?;
        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
        self.run_prechecked(gm, om, bg, hmm, sq, th)
    }

    /// [`Self::run`] for inputs already known to pass its checks: profiles
    /// the caller built for one model, and a target checked against them
    /// (Searcher and Scanner check each once, at their entry points).
    pub(crate) fn run_prechecked(
        &mut self,
        gm: &mut Profile,
        om: &mut OProfile,
        bg: &Bg,
        hmm: &crate::hmm::Hmm,
        sq: &Sequence,
        th: &mut TopHits,
    ) -> HmmerResult<bool> {
        self.run_with_scan_cutoffs(gm, om, bg, hmm, sq, th, false, None, None)
    }

    #[cfg(all(
        feature = "cli",
        not(feature = "tracehash"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) unsafe fn scan_msv_score(&mut self, sq: &Sequence, om: &OProfile) -> MsvResult {
        crate::simd::msv_filter::p7_msv_filter_with_scratch_rust_helper(
            &sq.dsq,
            sq.n,
            om,
            &mut self.msv_dp,
        )
    }

    /// Pressed CLI scans load per-model cutoffs after passing the bias stage.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_with_scan_cutoffs(
        &mut self,
        gm: &mut Profile,
        om: &mut OProfile,
        bg: &Bg,
        hmm: &crate::hmm::Hmm,
        sq: &Sequence,
        th: &mut TopHits,
        defer_cutoffs: bool,
        prefiltered: Option<(f64, f32)>,
        fm_rng: Option<&mut crate::util::random::MersenneTwister>,
    ) -> HmmerResult<bool> {
        let l = sq.n;
        if l == 0 {
            return Ok(false);
        }

        self.n_targets += 1;

        // Reconfigure length model for this sequence (matching C's p7_Pipeline)
        reconfig_length(gm, l as i32);
        om.reconfig_length(l as i32);

        // Null model score
        let null_sc = bg.null_one(l);

        // C HMMER runs the bias filter only after MSV passes; keep it lazy.
        let mut filtersc = null_sc;

        // For long_target, SSV_longtarget and ViterbiFilter_longtarget already
        // ran at the postSSV stage (in nhmmer::p7_pipeline_longtarget); C's
        // postViterbi_LongTarget (p7_pipeline.c:1289) does NOT re-run MSV or
        // Viterbi — it calls p7_ForwardParser directly. Match that here.
        if !self.do_max && !self.long_target {
            let (filter_p, bias_score) = if let Some(scores) = prefiltered {
                scores
            } else {
                // Stage 1: MSV filter
                let usc: f32;
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                {
                    if crate::simd::sse::available() {
                        #[cfg(feature = "tracehash")]
                        let msv_result =
                            unsafe { crate::simd::msv_filter::p7_msv_filter(&sq.dsq, l, om) };
                        #[cfg(not(feature = "tracehash"))]
                        let msv_result = unsafe {
                            crate::simd::msv_filter::p7_msv_filter_with_scratch_rust_helper(
                                &sq.dsq,
                                l,
                                om,
                                &mut self.msv_dp,
                            )
                        };
                        usc = match msv_result {
                            MsvResult::Ok(sc) => sc,
                            MsvResult::Overflow => f32::INFINITY,
                        };
                    } else {
                        let mut gx = Gmx::new(gm.m, l);
                        usc = crate::dp::generic_msv::g_msv_unchecked(&sq.dsq, l, gm, &mut gx, 2.0);
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    let mut gx = Gmx::new(gm.m, l);
                    usc = crate::dp::generic_msv::g_msv_unchecked(&sq.dsq, l, gm, &mut gx, 2.0);
                }
                let mut filter_p = msv_pvalue(usc, null_sc, &self.evparam);
                if filter_p > self.f1 {
                    #[cfg(feature = "tracehash")]
                    trace_pipeline_decision(
                        "pipeline_msv_decision",
                        &sq.dsq,
                        l,
                        gm.m,
                        usc,
                        null_sc,
                        filter_p,
                        true,
                        false,
                    );
                    return Ok(false);
                }
                #[cfg(feature = "tracehash")]
                trace_pipeline_decision(
                    "pipeline_msv_decision",
                    &sq.dsq,
                    l,
                    gm.m,
                    usc,
                    null_sc,
                    filter_p,
                    true,
                    true,
                );

                // Stage 1b: Bias composition filter
                if self.do_biasfilter {
                    filtersc = bg.filter_score(&sq.dsq, l);
                    let bias_pval = msv_pvalue(usc, filtersc, &self.evparam);
                    if bias_pval > self.f1 {
                        #[cfg(feature = "tracehash")]
                        trace_pipeline_decision(
                            "pipeline_bias_decision",
                            &sq.dsq,
                            l,
                            gm.m,
                            usc,
                            filtersc,
                            bias_pval,
                            true,
                            false,
                        );
                        self.n_past_msv += 1;
                        return Ok(false);
                    }
                    filter_p = bias_pval;
                }
                #[cfg(feature = "tracehash")]
                trace_pipeline_decision(
                    "pipeline_bias_decision",
                    &sq.dsq,
                    l,
                    gm.m,
                    usc,
                    filtersc,
                    filter_p,
                    self.do_biasfilter,
                    true,
                );
                (filter_p, filtersc)
            };
            filtersc = bias_score;
            self.n_past_msv += 1;
            self.n_past_bias += 1;

            if defer_cutoffs {
                self.new_model_thresholds(&hmm.cutoff)?;
            }

            // Stage 2: Viterbi filter (uses filtersc as baseline, matching C)
            #[cfg(feature = "tracehash")]
            let mut vit_ran = false;
            #[cfg(feature = "tracehash")]
            let mut vit_sc_for_trace = f32::INFINITY;
            #[cfg(feature = "tracehash")]
            let mut vit_p_for_trace = filter_p;
            if filter_p > self.f2 {
                #[cfg(feature = "tracehash")]
                {
                    vit_ran = true;
                }
                let vit_sc: f32;
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                {
                    if crate::simd::sse::available() {
                        let vit_result = unsafe {
                            p7_viterbi_filter_with_scratch(&sq.dsq, l, om, &mut self.vit_dp)
                        };
                        vit_sc = match vit_result {
                            VitResult::Ok(sc) => sc,
                            VitResult::Overflow => f32::INFINITY,
                        };
                    } else {
                        let mut gx = Gmx::new(gm.m, l);
                        vit_sc = crate::dp::generic_viterbi::g_viterbi_unchecked(
                            &sq.dsq, l, gm, &mut gx,
                        );
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    let mut gx = Gmx::new(gm.m, l);
                    vit_sc =
                        crate::dp::generic_viterbi::g_viterbi_unchecked(&sq.dsq, l, gm, &mut gx);
                }
                #[cfg(feature = "tracehash")]
                {
                    vit_sc_for_trace = vit_sc;
                }

                let vit_pval = viterbi_pvalue(vit_sc, filtersc, &self.evparam);
                #[cfg(feature = "tracehash")]
                {
                    vit_p_for_trace = vit_pval;
                }
                if vit_pval > self.f2 {
                    #[cfg(feature = "tracehash")]
                    trace_pipeline_decision(
                        "pipeline_vit_decision",
                        &sq.dsq,
                        l,
                        gm.m,
                        vit_sc_for_trace,
                        filtersc,
                        vit_p_for_trace,
                        vit_ran,
                        false,
                    );
                    return Ok(false);
                }
            }
            #[cfg(feature = "tracehash")]
            trace_pipeline_decision(
                "pipeline_vit_decision",
                &sq.dsq,
                l,
                gm.m,
                vit_sc_for_trace,
                filtersc,
                vit_p_for_trace,
                vit_ran,
                true,
            );
            self.n_past_vit += 1;
        } else {
            if defer_cutoffs {
                self.new_model_thresholds(&hmm.cutoff)?;
            }
            self.n_past_msv += 1;
            self.n_past_bias += 1;
            self.n_past_vit += 1;
        }

        // Long-target bias scaling for Forward stage: match C
        // p7_pli_postViterbi_LongTarget (p7_pipeline.c:1330):
        //   F3_L = min(window_len, B3=1000);
        //   filtersc = nullsc + bias_filtersc * (F3_L == window_len ? 1.0 : F3_L/window_len).
        // This caps the bias contribution at B3=1000 residues, making the F3
        // filter more permissive on long windows.
        if self.long_target && self.do_biasfilter {
            let bias_full = bg.filter_score(&sq.dsq, l);
            let bias_delta = bias_full - null_sc;
            let b3 = self.long_target_b3;
            let f3_l = l.min(b3);
            let scale = if f3_l == l {
                1.0_f32
            } else {
                f3_l as f32 / l as f32
            };
            filtersc = null_sc + bias_delta * scale;
        }

        // Stage 3: full Forward parser.
        let fwd_sc;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut fwd_pmx_for_domains = None;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            if crate::simd::sse::available() {
                self.fwd_pmx.resize_parser(l)?;
                fwd_sc = unsafe {
                    crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                        &sq.dsq,
                        0,
                        l,
                        om,
                        &mut self.fwd_pmx,
                        &mut self.fwd_dp,
                    )
                };
                fwd_pmx_for_domains = Some(&self.fwd_pmx);
            } else {
                let mut gx = Gmx::new(gm.m, l);
                fwd_sc = crate::dp::generic_fwdback::g_forward_unchecked(&sq.dsq, l, gm, &mut gx);
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let mut gx = Gmx::new(gm.m, l);
            fwd_sc = crate::dp::generic_fwdback::g_forward_unchecked(&sq.dsq, l, gm, &mut gx);
        }

        let fwd_pval = forward_pvalue(fwd_sc, filtersc, &self.evparam);
        let forward_threshold = if self.do_max { 1.0 } else { self.f3 };
        if fwd_pval > forward_threshold {
            return Ok(false);
        }
        self.n_past_fwd += 1;

        // Sequence passes all filters — run domain definition
        let (mut domains, nexpected, seq_correction_sum, pipeline_seq_correction_sum, domain_stats) =
            crate::domaindef::define_domains(
                &sq.dsq,
                l,
                gm,
                Some(om),
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                fwd_pmx_for_domains,
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                None,
                Some(fwd_sc),
                hmm,
                bg,
                null_sc,
                self.seed,
                fm_rng,
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                &mut self.domain_scratch,
                self.do_alignment,
                self.do_alignment_display,
                self.long_target,
                self.do_null2,
            )?;
        #[cfg(not(feature = "tracehash"))]
        let _ = seq_correction_sum;
        if self.long_target {
            domains.retain(|dom| {
                let span = dom
                    .ad
                    .as_ref()
                    .map(|ad| ad.sqfrom.abs_diff(ad.sqto) + 1)
                    .unwrap_or_else(|| (dom.iali - dom.jali).unsigned_abs() as usize + 1);
                span >= 8
            });
        }
        if domains.is_empty() {
            return Ok(false);
        }

        // Sequence-level scoring
        // Match C HMMER's two sequence scores:
        // 1. the full-sequence Forward score corrected by summed n2sc[]
        // 2. a reconstruction score from individually rescored domains
        let omega = bg.omega;
        let mut pre_score = nats_to_bits_from_scores(fwd_sc, null_sc);
        #[cfg(feature = "tracehash")]
        let seqbias_log_omega = c_log_f64(omega as f64);
        #[cfg(feature = "tracehash")]
        let seqbias_arg = if self.do_null2 {
            (seqbias_log_omega + pipeline_seq_correction_sum as f64) as f32
        } else {
            0.0
        };
        let seqbias = if self.do_null2 {
            crate::logsum::p7_flogsum(
                0.0,
                (c_log_f64(omega as f64) + pipeline_seq_correction_sum as f64) as f32,
            )
        } else {
            0.0
        };
        #[cfg(feature = "tracehash")]
        trace_pipeline_full_seq_bias_detail(
            &sq.dsq,
            l,
            gm.m,
            self.do_null2,
            seq_correction_sum,
            pipeline_seq_correction_sum,
            omega,
            seqbias_log_omega,
            seqbias_arg,
            flogsum_index_for_zero_arg(seqbias_arg),
            seqbias,
        );
        let mut seq_score = nats_to_bits_from_scores(fwd_sc, null_sc + seqbias);
        let direct_seq_score = seq_score;
        #[cfg(not(feature = "tracehash"))]
        let _ = direct_seq_score;

        let mut sum_env = 0.0_f32;
        let mut sum_correction = 0.0_f32;
        let mut ld = 0usize;
        for (domain_idx, dom) in domains.iter().enumerate() {
            #[cfg(not(feature = "tracehash"))]
            let _ = domain_idx;
            let use_domain = if self.do_null2 {
                dom.envsc - dom.domcorrection > 0.0
            } else {
                dom.envsc > 0.0
            };
            #[cfg(feature = "tracehash")]
            trace_pipeline_domain_score_candidate(
                &sq.dsq,
                l,
                gm.m,
                domain_idx,
                dom.ienv,
                dom.jenv,
                dom.envsc,
                dom.domcorrection,
                use_domain,
            );
            if use_domain {
                sum_env += dom.envsc;
                sum_correction += dom.domcorrection;
                ld += (dom.jenv - dom.ienv + 1) as usize;
            }
        }
        let sum_score_nats = reconstruction_score_nats(sum_env, l, ld);
        let sum_bias = if self.do_null2 {
            crate::logsum::p7_flogsum(
                0.0,
                (c_log_f64(omega as f64) + sum_correction as f64) as f32,
            )
        } else {
            0.0
        };
        let pre2_score = nats_to_bits_from_scores(sum_score_nats, null_sc);
        let sum_score = nats_to_bits_from_scores(sum_score_nats, null_sc + sum_bias);
        if ld > 0 && sum_score > seq_score {
            seq_score = sum_score;
            pre_score = pre2_score;
        }
        // C stores/prints the raw difference unclamped (p7_tophits.c:1677,1764:
        // `pre_score - score`), which can be slightly negative.
        let seq_bias_bits = pre_score - seq_score;
        #[cfg(feature = "tracehash")]
        trace_pipeline_score_components(
            &sq.dsq,
            l,
            gm.m,
            fwd_sc,
            null_sc,
            seqbias,
            nats_to_bits_from_scores(fwd_sc, null_sc),
            direct_seq_score,
            sum_score_nats,
            sum_bias,
            pre2_score,
            sum_score,
            pre_score,
            seq_score,
            ld,
            domains.len(),
        );

        if !self.do_null2 && !self.long_target {
            let tau = gm.evparam[crate::hmm::P7_FTAU] as f64;
            let lambda = gm.evparam[crate::hmm::P7_FLAMBDA] as f64;
            for dom in &mut domains {
                let env_len = (dom.jenv - dom.ienv + 1) as usize;
                let length_correction = reconstruction_score_nats(0.0, l, env_len);
                dom.dombias = 0.0;
                dom.bitscore = nats_to_bits_from_scores(dom.envsc + length_correction, null_sc);
                dom.lnp = crate::stats::exponential::logsurv(dom.bitscore as f64, tau, lambda);
            }
        } else if !self.do_null2 {
            for dom in &mut domains {
                dom.dombias = 0.0;
                dom.domcorrection = 0.0;
            }
        }

        // P-values
        let mu_f = self.evparam[crate::hmm::P7_FTAU] as f64;
        let lam_f = self.evparam[crate::hmm::P7_FLAMBDA] as f64;
        let lnp = stats::exponential::logsurv(seq_score as f64, mu_f, lam_f);
        let pre_lnp = stats::exponential::logsurv(pre_score as f64, mu_f, lam_f);

        // nhmmer (long_target) reports the best per-envelope score as hit.score;
        // it does not aggregate across domains the way hmmsearch does.
        // Mirrors C p7_pipeline.c:1462 `hit->sum_score = hit->score = dom_score`.
        let mut long_target_best_domain_idx = None;
        let (hit_score, hit_pre_score, hit_bias, hit_lnp, hit_pre_lnp) = if self.long_target {
            // `domains` is non-empty here (checked above).
            let Some((best_idx, best)) = domains
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.lnp.total_cmp(&b.1.lnp))
            else {
                return Ok(false);
            };
            long_target_best_domain_idx = Some(best_idx);
            let best_bitscore = best.bitscore;
            // dom.dombias is already in bits (see domaindef.rs). C does not clamp
            // the long-target bias (p7_pipeline.c:1455 stores dom_bias raw and
            // p7_tophits.c:1664 prints dcl[0].dombias * eslCONST_LOG2R unclamped),
            // so keep the raw (possibly slightly negative) value to match C.
            let best_bias = best.dombias;
            let pre = best_bitscore + best_bias;
            let pre_lnp_lt = stats::exponential::logsurv(pre as f64, mu_f, lam_f);
            (best_bitscore, pre, best_bias, best.lnp, pre_lnp_lt)
        } else {
            (seq_score, pre_score, seq_bias_bits, lnp, pre_lnp)
        };

        if let Some(best_idx) = long_target_best_domain_idx {
            domains.swap(0, best_idx);
        }

        // Storage gate, matching C p7_pipeline.c:1062: a hit is stored only if it
        // passes p7_pli_TargetReportable against the *current* pli->Z (running
        // target count for Ntargets, fixed -Z for Option). This is a permissive
        // lower bound; final thresholding re-applies with the true Z.
        let apply_early_storage_gate =
            !(self.long_target && self.use_bit_cutoffs == BitCutoff::None);
        if apply_early_storage_gate && !self.target_reportable(hit_score, hit_lnp) {
            return Ok(false);
        }

        let hit = th.create_next_hit();
        hit.name = sq.name.clone();
        hit.acc = sq.acc.clone();
        hit.desc = sq.desc.clone();
        hit.n = sq.n;
        hit.score = hit_score;
        hit.bias = hit_bias;
        hit.pre_score = hit_pre_score;
        hit.sum_score = if self.long_target {
            hit_score
        } else {
            sum_score
        };
        hit.lnp = hit_lnp;
        hit.pre_lnp = hit_pre_lnp;
        hit.sum_lnp = if self.long_target {
            hit_lnp
        } else {
            stats::exponential::logsurv(sum_score as f64, mu_f, lam_f)
        };
        hit.sortkey = self.hit_sortkey(hit.score, hit.lnp);
        hit.nexpected = nexpected;
        hit.nregions = domain_stats.nregions;
        hit.nclustered = domain_stats.nclustered;
        hit.noverlaps = domain_stats.noverlaps;
        hit.nenvelopes = domain_stats.nenvelopes;
        hit.ndom = domains.len();
        hit.dcl = domains;

        if self.use_bit_cutoffs != BitCutoff::None {
            let target_reported = if self.by_e {
                (self.z.max(1.0)) * c_exp_f64(hit.lnp) <= self.e_value_threshold
            } else if let Some(t) = self.t {
                hit.score as f64 >= t
            } else {
                (self.z.max(1.0)) * c_exp_f64(hit.lnp) <= self.e_value_threshold
            };
            if target_reported {
                hit.flags |= P7_IS_REPORTED;
                if self.target_includable(hit.score, hit.lnp) {
                    hit.flags |= P7_IS_INCLUDED;
                }
            }

            for dom in &mut hit.dcl {
                let dom_reported = if self.dom_by_e {
                    (self.domz.max(1.0)) * c_exp_f64(dom.lnp) <= self.dom_e_value_threshold
                } else if let Some(t) = self.dom_t {
                    dom.bitscore as f64 >= t
                } else {
                    (self.domz.max(1.0)) * c_exp_f64(dom.lnp) <= self.dom_e_value_threshold
                };
                if dom_reported {
                    dom.is_reported = true;
                    let dom_included = if self.incdom_by_e {
                        (self.domz.max(1.0)) * c_exp_f64(dom.lnp) <= self.inc_dome
                    } else if let Some(t) = self.inc_dom_t {
                        dom.bitscore as f64 >= t
                    } else {
                        (self.domz.max(1.0)) * c_exp_f64(dom.lnp) <= self.inc_dome
                    };
                    if dom_included {
                        dom.is_included = true;
                    }
                }
            }
        }

        Ok(true)
    }
}

impl Default for Pipeline {
    fn default() -> Self {
        Self::new()
    }
}

/// C: none (Rust-only). Check what [`Pipeline::run`]'s kernels assume
/// without bounds checks: `gm`, `om` and `hmm` have the same nonzero length
/// and alphabet, `bg` has that alphabet, and the score tables fit them.
pub(crate) fn check_model_inputs(
    gm: &Profile,
    om: &OProfile,
    bg: &Bg,
    hmm: &crate::hmm::Hmm,
) -> HmmerResult<()> {
    let abc = crate::alphabet::Alphabet::new(hmm.abc_type)?;
    check_model_inputs_with_alphabet(gm, om, bg, hmm, &abc)
}

pub(crate) fn check_model_inputs_with_alphabet(
    gm: &Profile,
    om: &OProfile,
    bg: &Bg,
    hmm: &crate::hmm::Hmm,
    abc: &crate::alphabet::Alphabet,
) -> HmmerResult<()> {
    use crate::errors::HmmerError;
    if gm.m == 0 || gm.m > i32::MAX as usize || om.m != gm.m || hmm.m != gm.m {
        return Err(HmmerError::InvalidArg(
            "profile, optimized profile and model must have the same nonzero length".into(),
        ));
    }
    if hmm.abc_type != abc.abc_type
        || gm.abc_kp != abc.kp
        || gm.abc_k != abc.k
        || om.abc_kp != abc.kp
        || om.abc_k != abc.k
        || bg.abc_type != abc.abc_type
        || bg.k != abc.k
        || bg.f.len() < abc.k
    {
        return Err(HmmerError::Alphabet(
            "profile, optimized profile, model and background alphabets must match".into(),
        ));
    }
    gm.check_capacity(gm.m)?;
    om.check_shape()
}

/// C: none (Rust-only). Check that `sq` holds `sq.n` residues at
/// `dsq[1..=n]` (at most `i32::MAX`) plus both sentinel slots, and that each is a code of an alphabet
/// of `kp` codes, so it indexes the profiles' per-residue tables.
pub(crate) fn check_target_codes(sq: &Sequence, kp: usize) -> HmmerResult<()> {
    use crate::errors::HmmerError;
    if sq.n > i32::MAX as usize {
        return Err(HmmerError::Range(
            "target length exceeds i32::MAX residues".into(),
        ));
    }
    // Residues at dsq[1..=n] and the trailing sentinel slot at dsq[n + 1],
    // which domain definition reads.
    let Some(residues) =
        sq.n.checked_add(2)
            .filter(|&end| sq.dsq.len() >= end)
            .and_then(|end| sq.dsq.get(1..end - 1))
    else {
        return Err(HmmerError::InvalidArg(
            "target must hold n + 2 codes (n residues and two sentinels)".into(),
        ));
    };
    if residues
        .iter()
        .fold(false, |bad, &code| bad | (code as usize >= kp))
    {
        return Err(HmmerError::Alphabet(
            "target contains a residue code outside the model's alphabet".into(),
        ));
    }
    Ok(())
}

/// Calculate MSV p-value from raw score.
/// `msv_sc` and `null_sc` are raw natural-log scores (nats), not bits.
/// `evparam` is a calibrated model's six-element E-value parameter array.
/// The returned upper-tail probability is on the linear scale, not log scale.
pub fn msv_pvalue(msv_sc: f32, null_sc: f32, evparam: &[f32; 6]) -> f64 {
    let score = nats_to_bits_from_scores(msv_sc, null_sc);
    let mu = evparam[crate::hmm::P7_MMU] as f64;
    let lambda = evparam[crate::hmm::P7_MLAMBDA] as f64;
    stats::gumbel::surv(score as f64, mu, lambda)
}

/// Calculate Viterbi p-value from raw score.
fn viterbi_pvalue(vit_sc: f32, null_sc: f32, evparam: &[f32; 6]) -> f64 {
    let score = nats_to_bits_from_scores(vit_sc, null_sc);
    let mu = evparam[crate::hmm::P7_VMU] as f64;
    let lambda = evparam[crate::hmm::P7_VLAMBDA] as f64;
    stats::gumbel::surv(score as f64, mu, lambda)
}

/// Calculate Forward p-value from raw score.
fn forward_pvalue(fwd_sc: f32, null_sc: f32, evparam: &[f32; 6]) -> f64 {
    let score = nats_to_bits_from_scores(fwd_sc, null_sc);
    let tau = evparam[crate::hmm::P7_FTAU] as f64;
    let lambda = evparam[crate::hmm::P7_FLAMBDA] as f64;
    stats::exponential::surv(score as f64, tau, lambda)
}

/// Convert a raw score (nats, relative to `baseline`) into bits via division by ln(2).
#[inline]
fn nats_to_bits_from_scores(score: f32, baseline: f32) -> f32 {
    (((score - baseline) as f64) / ESL_CONST_LOG2) as f32
}

/// Sequence reconstruction score in nats: sum of envelope scores plus a
/// length-correction term for residues not covered by any envelope. Used to
/// build the alternative per-sequence score `sum_score` in `p7_Pipeline()`.
#[inline]
fn reconstruction_score_nats(sum_env: f32, l: usize, ld: usize) -> f32 {
    let len_ratio = l as f32 / (l as f32 + 3.0);
    let uncovered = l as i64 - ld as i64;
    (sum_env as f64 + uncovered as f64 * c_log_f64(len_ratio as f64)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use std::path::Path;

    #[test]
    fn target_reportable_uses_explicit_z_before_admitting_hit() {
        let mut pli = Pipeline::new();
        pli.z = 1_000.0;
        pli.z_setby = ZSetBy::Option;
        pli.e_value_threshold = 1.0;

        assert!(!pli.target_reportable(10.0, (0.01_f64).ln()));
        assert!(pli.target_reportable(10.0, (0.0001_f64).ln()));
    }

    #[test]
    fn target_reportable_long_target_uses_prescaled_pvalue() {
        let mut pli = Pipeline::new();
        pli.long_target = true;
        pli.z = 1_000.0;
        pli.z_setby = ZSetBy::Option;
        pli.e_value_threshold = 1.0;

        assert!(pli.target_reportable(10.0, (0.01_f64).ln()));
    }

    /// Smoke test: pipeline produces at least one positive-score hit on a perfectly matching dsq.
    #[test]
    fn test_pipeline_finds_hit() {
        let hmm = crate::hmmfile::read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let mut bg = Bg::new(&abc);
        let mut gm = Profile::new(hmm.m, &abc);
        profile_config(&hmm, &bg, &mut gm, 20, P7_LOCAL).unwrap();
        let mut om = OProfile::convert_unchecked(&gm);

        let mut pli = Pipeline::new();
        pli.new_model(&gm);
        let mut th = TopHits::new();

        let dsq = abc.digitize(b"ACDEFGHIKLMNPQRSTVWY");
        let sq = Sequence {
            name: "test".to_string(),
            acc: String::new(),
            desc: String::new(),
            dsq,
            n: 20,
            l: 20,
            taxid: -1,
        };

        bg.set_length(sq.n);

        // For this short perfectly-matching sequence, use --max to bypass filters
        pli.do_max = true;
        let hit = pli.run(&mut gm, &mut om, &bg, &hmm, &sq, &mut th).unwrap();
        assert!(hit, "Pipeline should find a hit for matching sequence");
        assert_eq!(th.hits.len(), 1);
        assert!(th.hits[0].score > 0.0);
    }

    /// Regression test: ld > l (envelopes overlap or extend) must not produce NaN/+inf.
    #[test]
    fn reconstruction_score_allows_domain_coverage_to_exceed_sequence_length() {
        let score = reconstruction_score_nats(12.0, 100, 140);
        let expected = 12.0_f64 + (100_i64 - 140_i64) as f64 * c_log_f64(100.0_f64 / 103.0_f64);
        assert!((score as f64 - expected).abs() < 1.0e-6);
        assert!(score.is_finite());
        assert!(score > 12.0);
    }
}

#[cfg(test)]
mod options_tests {
    use super::*;

    #[test]
    fn model_cutoff_sets_zero_bit_thresholds_like_c() {
        let mut opts = PipelineOptions::hmmsearch();
        opts.report = Threshold::Evalue(1.0);
        opts.model_cutoff = Some(ModelCutoff::Gathering);
        let pli = Pipeline::from_options(&opts, false);
        assert_eq!(pli.use_bit_cutoffs, BitCutoff::GA);
        assert!(!pli.by_e && !pli.dom_by_e && !pli.inc_by_e && !pli.incdom_by_e);
        assert_eq!(
            (pli.t, pli.dom_t, pli.inc_t, pli.inc_dom_t),
            (Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        );
    }

    #[test]
    fn max_sensitivity_matches_c_for_both_modes() {
        let mut opts = PipelineOptions::hmmsearch();
        opts.max_sensitivity = true;
        let pli = Pipeline::from_options(&opts, false);
        assert_eq!((pli.f1, pli.f2, pli.f3), (1.0, 1.0, 1.0));
        assert!(pli.do_max && !pli.do_biasfilter);
        let pli = Pipeline::from_options(&opts, true);
        assert_eq!((pli.f1, pli.f2, pli.f3), (0.3, 1.0, 1.0));
    }

    #[test]
    fn filter_thresholds_are_capped_at_one_and_sizes_set_by_option() {
        let mut opts = PipelineOptions::nhmmer();
        opts.f1 = 2.0;
        opts.database_size = Some(5.0);
        let pli = Pipeline::from_options(&opts, false);
        assert_eq!((pli.f1, pli.f2, pli.f3), (1.0, 3e-3, 3e-5));
        assert_eq!((pli.z, pli.z_setby), (5.0, ZSetBy::Option));
        assert_eq!(pli.domz_setby, ZSetBy::Ntargets);
    }

    #[test]
    fn worker_copies_configuration_and_starts_with_zero_counts() {
        let mut opts = PipelineOptions::hmmsearch();
        opts.report = Threshold::Bits(12.5);
        opts.null2 = false;
        let mut pli = Pipeline::from_options(&opts, false);
        pli.n_past_msv = 7;
        let w = pli.worker();
        assert_eq!(
            (w.t, w.by_e, w.do_null2, w.n_past_msv),
            (Some(12.5), false, false, 0)
        );
    }

    #[test]
    fn validate_rejects_out_of_range_values() {
        let mut opts = PipelineOptions::hmmsearch();
        assert!(opts.validate().is_ok());
        opts.f2 = 0.0;
        assert!(opts.validate().is_err());
        let mut opts = PipelineOptions::hmmsearch();
        opts.report = Threshold::Evalue(f64::NAN);
        assert!(opts.validate().is_err());
    }
}
