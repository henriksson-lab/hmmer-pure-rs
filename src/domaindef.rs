//! Domain definition using posterior probabilities.
//! Port of p7_domaindef.c p7_domaindef_ByPosteriorHeuristics().
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, unused_imports, unused_mut, unused_variables)
)]

use crate::alphabet::{Alphabet, Dsq};
use crate::bg::Bg;
use crate::dp::generic_backward::g_backward_unchecked;
use crate::dp::generic_decoding::{domain_decoding, g_decoding_unchecked};
use crate::dp::generic_fwdback::g_forward_unchecked;
use crate::dp::generic_null2;
use crate::dp::generic_optacc::{
    g_oa_trace_unchecked, g_optimal_accuracy_with_deltas, OptAccTDelta,
};
use crate::dp::generic_stotrace::g_stochastic_trace;
use crate::dp::gmx::*;
use crate::errors::HmmerResult;
use crate::hmm::Hmm;
use crate::profile::*;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::oprofile::{OProfile, P7O_NXSTATES, P7O_NXTRANS};
use crate::spensemble::{self, ClusterParams, SegmentPair};
use crate::tophits::{AliDisplay, Domain};
use crate::trace::{State, Trace};
use crate::util::cmath::{c_log_f64, c_logf_to_f32, ESL_CONST_LOG2, ESL_CONST_LOG2R};
use crate::util::random::MersenneTwister;
use std::cell::LazyCell;

// Thresholds matching C's p7_domaindef defaults
const RT1: f32 = 0.25; // mocc threshold to trigger a domain region
const RT2: f32 = 0.10; // mocc threshold to end a domain region
const RT3: f32 = 0.20; // threshold for multi-domain region detection
const NSAMPLES: usize = 200; // stochastic tracebacks for clustering

/// True if every residue in `dsq[dsq_offset+1 ..= dsq_offset+l]` is a canonical
/// alphabet code (`< abc_k`), enabling the fast no-degeneracy SIMD paths.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn is_canonical_window(dsq: &[Dsq], dsq_offset: usize, l: usize, abc_k: usize) -> bool {
    let Some(end) = dsq_offset.checked_add(l) else {
        return false;
    };
    if l == 0 || end >= dsq.len() {
        return false;
    }
    unsafe {
        let ptr = dsq.as_ptr().add(dsq_offset);
        for i in 1..=l {
            if *ptr.add(i) as usize >= abc_k {
                return false;
            }
        }
    }
    true
}

/// Plain serial summation matching the C `for`-loop accumulation order;
/// used where bit-exact parity with the original is required.
#[inline(always)]
fn c_fsum(values: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for &value in values {
        sum += value;
    }
    sum
}

/// Kahan-compensated summation matching Easel's `esl_vec_FSum`, used for the
/// numerically-stable per-sequence bias accumulation.
#[inline(always)]
fn esl_vec_fsum(values: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let mut c = 0.0_f32;
    for &value in values {
        let y = value - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct DomainDefinitionStats {
    pub nregions: usize,
    pub nclustered: usize,
    pub noverlaps: usize,
    pub nenvelopes: usize,
}

struct GenericEnvelopeProfile {
    profile: Profile,
    deltas: OptAccTDelta,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct UnihitEnvelopeProfile<'a> {
    profile: &'a mut OProfile,
    xf: [[f32; P7O_NXTRANS]; P7O_NXSTATES],
    xw: [[i16; P7O_NXTRANS]; P7O_NXSTATES],
    nj: f32,
    l: i32,
    tjb_b: u8,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl<'a> UnihitEnvelopeProfile<'a> {
    fn new(profile: &'a mut OProfile, length: i32) -> Self {
        let guard = Self {
            xf: profile.xf,
            xw: profile.xw,
            nj: profile.nj,
            l: profile.l,
            tjb_b: profile.tjb_b,
            profile,
        };
        guard.profile.reconfig_unihit(length);
        guard
    }

    fn profile(&self) -> &OProfile {
        self.profile
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Drop for UnihitEnvelopeProfile<'_> {
    fn drop(&mut self) {
        self.profile.xf = self.xf;
        self.profile.xw = self.xw;
        self.profile.nj = self.nj;
        self.profile.l = self.l;
        self.profile.tjb_b = self.tjb_b;
    }
}

// Scoped to one domain-definition call, with one original profile and background.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Default)]
struct EnvelopeProfileScratch<'a> {
    profile: Option<crate::simd::oprofile::OProfile>,
    emissions: Option<Vec<f32>>,
    mask: Option<&'a [u8]>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl EnvelopeProfileScratch<'_> {
    fn reconfigure(
        &mut self,
        original: &crate::simd::oprofile::OProfile,
        length: usize,
        reparameterize: Option<(&Bg, &Bg, &Alphabet)>,
    ) -> &mut crate::simd::oprofile::OProfile {
        let profile = self.profile.get_or_insert_with(|| original.clone());
        profile.reconfig_rest_length(length as i32);
        if let Some((bg, local_bg, abc)) = reparameterize {
            let emissions = self
                .emissions
                .get_or_insert_with(|| original.get_fwd_emissions(bg, abc));
            profile.update_fwd_emission_scores(local_bg, emissions, abc, self.mask);
        }
        profile
    }

    fn restore(
        &mut self,
        original: &crate::simd::oprofile::OProfile,
        length: usize,
        bg: &Bg,
        abc: &Alphabet,
    ) -> &crate::simd::oprofile::OProfile {
        if self.mask.is_some() {
            // C reapplies the mask when restoring the original background.
            return self.reconfigure(original, length, Some((bg, bg, abc)));
        }
        let profile = self.reconfigure(original, length, None);
        // The default-model score uses the original odds bit for bit.
        for (row, original_row) in profile.rfv.iter_mut().zip(&original.rfv) {
            row.copy_from_slice(original_row);
        }
        for (row, original_row) in profile.rfv_a.iter_mut().zip(&original.rfv_a) {
            row.copy_from_slice(original_row);
        }
        profile
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) struct DomainSimdScratch {
    fwd_dp: Vec<crate::simd::sse::__m128>,
    bck_prev: Vec<crate::simd::sse::__m128>,
    bck_cur: Vec<crate::simd::sse::__m128>,
    fwd_pmx: crate::simd::probmx::ProbMx,
    bck_pmx: crate::simd::probmx::ProbMx,
    oa_trace: Trace,
    null2: Vec<f32>,
    exp_m: Vec<f32>,
    exp_i: Vec<f32>,
    pp_gmx: Gmx,
    oa_gmx: Gmx,
    btot: Vec<f32>,
    etot: Vec<f32>,
    mocc: Vec<f32>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl DomainSimdScratch {
    /// Allocate an empty SIMD scratch bundle (matrices/buffers grow on first use).
    /// Reused across sequences to amortize allocations.
    pub(crate) fn new() -> Self {
        Self {
            fwd_dp: Vec::new(),
            bck_prev: Vec::new(),
            bck_cur: Vec::new(),
            fwd_pmx: crate::simd::probmx::ProbMx::empty_full(),
            bck_pmx: crate::simd::probmx::ProbMx::empty_full(),
            oa_trace: Trace::new(),
            null2: Vec::new(),
            exp_m: Vec::new(),
            exp_i: Vec::new(),
            pp_gmx: Gmx::new(0, 0),
            oa_gmx: Gmx::new(0, 0),
            btot: Vec::new(),
            etot: Vec::new(),
            mocc: Vec::new(),
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) struct DomainSimdScratch {
    fwd_gmx: Gmx,
    bck_gmx: Gmx,
    env_fwd_gmx: Gmx,
    env_bck_gmx: Gmx,
    pp_gmx: Gmx,
    oa_gmx: Gmx,
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
impl DomainSimdScratch {
    /// Allocate a minimal scratch bundle for the non-x86 (generic) path.
    pub(crate) fn new() -> Self {
        Self {
            fwd_gmx: Gmx::new(0, 0),
            bck_gmx: Gmx::new(0, 0),
            env_fwd_gmx: Gmx::new(0, 0),
            env_bck_gmx: Gmx::new(0, 0),
            pp_gmx: Gmx::new(0, 0),
            oa_gmx: Gmx::new(0, 0),
        }
    }
}

/// Region detection state machine extracted from `p7_domaindef_ByPosteriorHeuristics`.
///
/// Walks the per-position B/E totals and match-occupancy posteriors, using
/// thresholds `RT1`/`RT2` to trigger and close domain regions. Returns the
/// inclusive `(i,j)` sequence-coordinate pairs of each detected region.
fn find_domain_regions(btot: &[f32], etot: &[f32], mocc: &[f32], l: usize) -> Vec<(usize, usize)> {
    let mut regions = Vec::new();
    let mut i: i64 = -1;
    let mut triggered = false;

    for j in 1..=l {
        if !triggered {
            // Looking for the START of a domain region.
            // Reset i when mocc (minus local B contribution) drops below rt2.
            if mocc[j] - (btot[j] - btot[j - 1]) < RT2 || i == -1 {
                i = j as i64;
            }
            // Trigger when mocc rises above rt1
            if mocc[j] >= RT1 {
                triggered = true;
            }
        } else if mocc[j] - (etot[j] - etot[j - 1]) < RT2 {
            // Found the END of a domain region: mocc dropped below rt2
            // (after subtracting local E contribution). Region is i..j.
            if i >= 1 {
                regions.push((i as usize, j));
            }
            i = -1;
            triggered = false;
        }
    }

    regions
}

/// Trigger for handing a region off to deeper stochastic-traceback analysis.
///
/// Mirrors C `is_multidomain_region()`: returns true iff
/// `max_z [ min(E(z), B(z)) ] >= RT3`, where `E(z)` and `B(z)` are expected
/// counts of E states before, and B states after, position `z` in `i..=j`.
/// A high value means the region likely contains an E→B transition and so
/// encompasses two or more domains.
fn is_multidomain_region(btot: &[f32], etot: &[f32], i: usize, j: usize) -> bool {
    let mut max = -1.0_f32;
    for z in i..=j {
        let expected_n = (etot[z] - etot[i - 1]).min(btot[j] - btot[z - 1]);
        max = max.max(expected_n);
    }
    #[cfg(feature = "tracehash")]
    {
        let mut th = tracehash::th_call!("is_multidomain_region");
        th.input_usize(i);
        th.input_usize(j);
        th.input_f32(btot[j]);
        th.input_f32(etot[i - 1]);
        th.output_f32(max);
        th.output_u64((max >= RT3) as u64);
        th.finish();
    }
    max >= RT3
}

/// tracehash: record one detected domain region and its multidomain flag.
#[cfg(feature = "tracehash")]
fn trace_domain_region(l: usize, m: usize, ordinal: usize, i: usize, j: usize, is_multi: bool) {
    let mut th = tracehash::th_call!("domain_region");
    th.input_usize(l);
    th.input_usize(m);
    th.input_usize(ordinal);
    th.output_u64(i as u64);
    th.output_u64(j as u64);
    th.output_u64(is_multi as u64);
    th.finish();
}

/// tracehash: summary of a stochastic-traceback clustering pass for one region.
#[cfg(feature = "tracehash")]
fn trace_domain_cluster_summary(
    l: usize,
    m: usize,
    i: usize,
    j: usize,
    segment_count: usize,
    envelope_count: usize,
) {
    let mut th = tracehash::th_call!("domain_cluster_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_usize(i);
    th.input_usize(j);
    th.output_u64(segment_count as u64);
    th.output_u64(envelope_count as u64);
    th.finish();
}

/// tracehash: record one envelope candidate (clustered or single-domain region).
#[cfg(feature = "tracehash")]
fn trace_domain_envelope_candidate(
    l: usize,
    m: usize,
    region_i: usize,
    region_j: usize,
    ordinal: usize,
    ienv: usize,
    jenv: usize,
    clustered: bool,
) {
    let mut th = tracehash::th_call!("domain_envelope_candidate");
    th.input_usize(l);
    th.input_usize(m);
    th.input_usize(region_i);
    th.input_usize(region_j);
    th.input_usize(ordinal);
    th.input_bool(clustered);
    th.output_u64(ienv as u64);
    th.output_u64(jenv as u64);
    th.finish();
}

/// Striped null2 odds ratios for a trace segment, following C's
/// `p7_Null2_ByTrace` with reusable count and output buffers.
///
/// Counts state usages over `tr[zstart..=zend]` (residue-emitting positions
/// only), normalizes to expected per-residue usage, and produces the
/// length-`om.abc_k` odds vector f'(x)/f(x) used to bias-correct the domain
/// envelope. The model configuration is irrelevant; only emission odds are
/// used. Writes all ones if the segment emits no residues.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn null2_by_trace_optimized(
    om: &crate::simd::oprofile::OProfile,
    tr: &Trace,
    zstart: usize,
    zend: usize,
    exp_m: &mut Vec<f32>,
    null2: &mut Vec<f32>,
) {
    let q = crate::simd::oprofile::nqf(om.m);
    exp_m.resize(q * 4, 0.0);
    exp_m.fill(0.0);
    null2.resize(om.abc_k, 1.0);
    let mut exp_n = 0.0_f32;
    let mut exp_c = 0.0_f32;
    let mut exp_j = 0.0_f32;
    let mut ld = 0usize;

    for z in zstart..zend.saturating_add(1).min(tr.n) {
        if tr.i[z] == 0 {
            continue;
        }
        ld += 1;
        if tr.k[z] > 0 {
            let k = tr.k[z];
            let qi = (k - 1) % q;
            let lane = (k - 1) / q;
            exp_m[qi * 4 + lane] += 1.0;
        } else {
            match tr.st[z] {
                State::N => exp_n += 1.0,
                State::C => exp_c += 1.0,
                State::J => exp_j += 1.0,
                _ => {}
            }
        }
    }

    if ld == 0 {
        null2.fill(1.0);
        return;
    }

    let norm = 1.0 / ld as f32;
    for val in exp_m.iter_mut() {
        *val *= norm;
    }
    exp_n *= norm;
    exp_c *= norm;
    exp_j *= norm;
    let xfactor = exp_n + exp_c + exp_j;

    let counts = exp_m.as_chunks::<4>().0;
    for (null2_x, odds_row) in null2.iter_mut().zip(&om.rfv) {
        let mut lanes = [0.0_f32; 4];
        for (count, odds) in counts.iter().zip(odds_row) {
            for lane in 0..4 {
                lanes[lane] += count[lane] * odds[lane];
            }
        }
        let h01 = lanes[0] + lanes[1];
        let h23 = lanes[2] + lanes[3];
        *null2_x = (h01 + h23) + xfactor;
    }
}

/// tracehash: record one stochastic-trace null2 segment within a region.
#[cfg(feature = "tracehash")]
fn trace_region_null2_segment(
    model_len: usize,
    region_i: usize,
    region_j: usize,
    trace_idx: usize,
    domain_idx: usize,
    sqfrom: usize,
    sqto: usize,
    tfrom: usize,
    tto: usize,
    tr: &Trace,
) {
    let mut th = tracehash::th_call!("region_null2_trace_segment");
    th.input_usize(model_len);
    th.input_usize(region_i);
    th.input_usize(region_j);
    th.input_usize(trace_idx);
    th.input_usize(domain_idx);
    th.output_u64(sqfrom as u64);
    th.output_u64(sqto as u64);
    th.output_u64(tfrom as u64);
    th.output_u64(tto as u64);
    for z in tfrom..=tto.min(tr.n.saturating_sub(1)) {
        th.output_u64(tr.st[z] as u8 as u64);
        th.output_u64(tr.k[z] as u64);
        th.output_u64(tr.i[z] as u64);
    }
    th.finish();
}

/// tracehash: emit per-position btot/etot/mocc arrays after domain decoding.
#[cfg(feature = "tracehash")]
fn trace_domain_decoding_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    btot: &[f32],
    etot: &[f32],
    mocc: &[f32],
) {
    let mut th = tracehash::th_call!("domain_decoding_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_f32(btot[l]);
    th.output_f32(etot[l]);
    for pos in 1..=l {
        th.output_f32(btot[pos]);
        th.output_f32(etot[pos]);
        th.output_f32(mocc[pos]);
    }
    th.finish();
}

/// tracehash: emit a row-sampled summary of the multihit Forward matrix for one region.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_region_forward_summary(
    dsq: &[Dsq],
    seq_len: usize,
    model_len: usize,
    ri: usize,
    rj: usize,
    om: &crate::simd::oprofile::OProfile,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let region_len = rj - ri + 1;
    let q = crate::simd::oprofile::nqf(om.m);
    let mut th = tracehash::th_call!("region_forward_summary");
    th.input_usize(seq_len);
    th.input_usize(model_len);
    th.input_usize(ri);
    th.input_usize(rj);
    th.input_bytes(&dsq[ri..=rj]);

    for &row in &[0usize, 1, 2, 4, 8, 16, 32, 64, 128, region_len] {
        if row > region_len {
            continue;
        }
        th.output_u64(row as u64);
        th.output_f32(pmx.xmx(row, crate::simd::probmx::PXE));
        th.output_f32(pmx.xmx(row, crate::simd::probmx::PXN));
        th.output_f32(pmx.xmx(row, crate::simd::probmx::PXJ));
        th.output_f32(pmx.xmx(row, crate::simd::probmx::PXB));
        th.output_f32(pmx.xmx(row, crate::simd::probmx::PXC));
        th.output_f32(pmx.row_scale[row]);

        for valid_only in [true, false] {
            let mut msum = 0.0f32;
            let mut dsum = 0.0f32;
            let mut isum = 0.0f32;
            for qi in 0..q {
                for lane in 0..4 {
                    let k = lane * q + qi + 1;
                    if !valid_only || k <= om.m {
                        msum += pmx.mmx(row, k);
                        dsum += pmx.dmx(row, k);
                        isum += pmx.imx(row, k);
                    }
                }
            }
            th.output_f32(msum);
            th.output_f32(dsum);
            th.output_f32(isum);
        }
    }
    th.finish();
}

/// tracehash: dump per-row specials (E/N/J/B/C) and row scales from a Forward ProbMx.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_forward_specials_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_forward_specials_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXE));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXN));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXJ));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXB));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXC));
        th.output_f32(pmx.row_scale[pos]);
    }
    th.finish();
}

/// tracehash: dump unscaled per-row specials from a Forward ProbMx (no row scales).
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_forward_states_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_forward_states_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXE));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXN));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXJ));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXB));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXC));
    }
    th.finish();
}

/// tracehash: dump the per-row scale factors from a Forward ProbMx, with extra
/// bit-level detail at known divergence-prone lengths.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_forward_scales_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_forward_scales_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32(pmx.row_scale[pos]);
    }
    th.finish();

    if l == 465 || l == 1130 {
        for pos in 0..=l {
            let mut th = tracehash::th_call!("simd_forward_scale_pos_bits");
            th.input_usize(l);
            th.input_usize(m);
            th.input_bytes(&dsq[1..=l]);
            th.input_usize(pos);
            th.output_u64(pmx.row_scale[pos].to_bits() as u64);
            th.finish();
        }
    }
}

/// tracehash: per-row forward specials quantized to 1e-5 for fuzzy parity checks.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_forward_states_q1e5_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_forward_states_q1e5_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXE), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXN), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXJ), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXB), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXC), 1.0e-5);
    }
    th.finish();
}

/// tracehash: emit quantized forward specials at one anchor row, tagged by name.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_forward_anchor_q1e5(
    name: &'static str,
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pos: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = match name {
        "row0" => tracehash::th_call!("simd_forward_row0_q1e5"),
        "row1" => tracehash::th_call!("simd_forward_row1_q1e5"),
        "row2" => tracehash::th_call!("simd_forward_row2_q1e5"),
        "row4" => tracehash::th_call!("simd_forward_row4_q1e5"),
        "row8" => tracehash::th_call!("simd_forward_row8_q1e5"),
        "row16" => tracehash::th_call!("simd_forward_row16_q1e5"),
        "row17" => tracehash::th_call!("simd_forward_row17_q1e5"),
        "row18" => tracehash::th_call!("simd_forward_row18_q1e5"),
        "row19" => tracehash::th_call!("simd_forward_row19_q1e5"),
        "row20" => tracehash::th_call!("simd_forward_row20_q1e5"),
        "row24" => tracehash::th_call!("simd_forward_row24_q1e5"),
        "row28" => tracehash::th_call!("simd_forward_row28_q1e5"),
        "row32" => tracehash::th_call!("simd_forward_row32_q1e5"),
        "row64" => tracehash::th_call!("simd_forward_row64_q1e5"),
        "row128" => tracehash::th_call!("simd_forward_row128_q1e5"),
        "first_scale" => tracehash::th_call!("simd_forward_first_scale_row_q1e5"),
        _ => tracehash::th_call!("simd_forward_rowl_q1e5"),
    };
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXE), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXN), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXJ), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXB), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXC), 1.0e-5);
    th.output_f32_quant(pmx.row_scale[pos], 1.0e-5);
    th.finish();
}

/// tracehash: emit quantized forward specials at one anchor row during
/// per-envelope rescoring (carries envelope context to disambiguate from
/// the whole-sequence forward dumps).
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_score_domain_forward_anchor_q1e5(
    name: &'static str,
    seq_len: usize,
    model_len: usize,
    env_len: usize,
    ienv: usize,
    jenv: usize,
    null2_is_done: bool,
    env_dsq: &[Dsq],
    pos: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = match name {
        "row0" => tracehash::th_call!("score_domain_forward_row0_q1e5"),
        "row1" => tracehash::th_call!("score_domain_forward_row1_q1e5"),
        "row2" => tracehash::th_call!("score_domain_forward_row2_q1e5"),
        "row4" => tracehash::th_call!("score_domain_forward_row4_q1e5"),
        "row8" => tracehash::th_call!("score_domain_forward_row8_q1e5"),
        "row9" => tracehash::th_call!("score_domain_forward_row9_q1e5"),
        "row10" => tracehash::th_call!("score_domain_forward_row10_q1e5"),
        "row11" => tracehash::th_call!("score_domain_forward_row11_q1e5"),
        "row12" => tracehash::th_call!("score_domain_forward_row12_q1e5"),
        "row13" => tracehash::th_call!("score_domain_forward_row13_q1e5"),
        "row14" => tracehash::th_call!("score_domain_forward_row14_q1e5"),
        "row15" => tracehash::th_call!("score_domain_forward_row15_q1e5"),
        "row16" => tracehash::th_call!("score_domain_forward_row16_q1e5"),
        "row17" => tracehash::th_call!("score_domain_forward_row17_q1e5"),
        "row32" => tracehash::th_call!("score_domain_forward_row32_q1e5"),
        "row64" => tracehash::th_call!("score_domain_forward_row64_q1e5"),
        _ => tracehash::th_call!("score_domain_forward_rowl_q1e5"),
    };
    th.input_usize(seq_len);
    th.input_usize(model_len);
    th.input_usize(env_len);
    th.input_usize(ienv);
    th.input_usize(jenv);
    th.input_bool(null2_is_done);
    th.input_bytes(env_dsq);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXE), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXN), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXJ), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXB), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXC), 1.0e-5);
    th.output_f32_quant(pmx.row_scale[pos], 1.0e-5);
    th.finish();
}

/// tracehash: emit the full battery of envelope-forward anchor/lane/recurrence
/// traces. Covers fixed anchor rows (0,1,2,4,8..64), per-row part dumps
/// (E/N/J/B/C/scale at rows 14..17), per-lane row-17 lane sums, and a
/// detailed recurrence trace at (row=15, k=15) for divergence triangulation.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_score_domain_forward_anchors_q1e5(
    seq_len: usize,
    model_len: usize,
    env_len: usize,
    ienv: usize,
    jenv: usize,
    null2_is_done: bool,
    env_dsq: &[Dsq],
    om: &crate::simd::oprofile::OProfile,
    pmx: &crate::simd::probmx::ProbMx,
) {
    trace_score_domain_forward_anchor_q1e5(
        "row0",
        seq_len,
        model_len,
        env_len,
        ienv,
        jenv,
        null2_is_done,
        env_dsq,
        0,
        pmx,
    );
    for &(name, pos) in &[
        ("row1", 1usize),
        ("row2", 2),
        ("row4", 4),
        ("row8", 8),
        ("row9", 9),
        ("row10", 10),
        ("row11", 11),
        ("row12", 12),
        ("row13", 13),
        ("row14", 14),
        ("row15", 15),
        ("row16", 16),
        ("row17", 17),
        ("row32", 32),
        ("row64", 64),
    ] {
        if env_len >= pos {
            trace_score_domain_forward_anchor_q1e5(
                name,
                seq_len,
                model_len,
                env_len,
                ienv,
                jenv,
                null2_is_done,
                env_dsq,
                pos,
                pmx,
            );
        }
    }
    trace_score_domain_forward_anchor_q1e5(
        "rowl",
        seq_len,
        model_len,
        env_len,
        ienv,
        jenv,
        null2_is_done,
        env_dsq,
        env_len,
        pmx,
    );

    for &(row, e_name, n_name, j_name, b_name, c_name, scale_name) in &[
        (
            14usize,
            "score_domain_forward_row14_e_q1e5",
            "score_domain_forward_row14_n_q1e5",
            "score_domain_forward_row14_j_q1e5",
            "score_domain_forward_row14_b_q1e5",
            "score_domain_forward_row14_c_q1e5",
            "score_domain_forward_row14_scale_q1e5",
        ),
        (
            15usize,
            "score_domain_forward_row15_e_q1e5",
            "score_domain_forward_row15_n_q1e5",
            "score_domain_forward_row15_j_q1e5",
            "score_domain_forward_row15_b_q1e5",
            "score_domain_forward_row15_c_q1e5",
            "score_domain_forward_row15_scale_q1e5",
        ),
        (
            16usize,
            "score_domain_forward_row16_e_q1e5",
            "score_domain_forward_row16_n_q1e5",
            "score_domain_forward_row16_j_q1e5",
            "score_domain_forward_row16_b_q1e5",
            "score_domain_forward_row16_c_q1e5",
            "score_domain_forward_row16_scale_q1e5",
        ),
        (
            17usize,
            "score_domain_forward_row17_e_q1e5",
            "score_domain_forward_row17_n_q1e5",
            "score_domain_forward_row17_j_q1e5",
            "score_domain_forward_row17_b_q1e5",
            "score_domain_forward_row17_c_q1e5",
            "score_domain_forward_row17_scale_q1e5",
        ),
    ] {
        if env_len < row {
            continue;
        }
        let inputs = |th: &mut tracehash::Call| {
            th.input_usize(seq_len);
            th.input_usize(model_len);
            th.input_usize(env_len);
            th.input_usize(ienv);
            th.input_usize(jenv);
            th.input_bool(null2_is_done);
            th.input_bytes(env_dsq);
        };

        let mut th = match e_name {
            "score_domain_forward_row14_e_q1e5" => {
                tracehash::th_call!("score_domain_forward_row14_e_q1e5")
            }
            "score_domain_forward_row15_e_q1e5" => {
                tracehash::th_call!("score_domain_forward_row15_e_q1e5")
            }
            "score_domain_forward_row16_e_q1e5" => {
                tracehash::th_call!("score_domain_forward_row16_e_q1e5")
            }
            _ => tracehash::th_call!("score_domain_forward_row17_e_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXE), 1.0e-5);
        th.finish();

        let mut th = match n_name {
            "score_domain_forward_row14_n_q1e5" => {
                tracehash::th_call!("score_domain_forward_row14_n_q1e5")
            }
            "score_domain_forward_row15_n_q1e5" => {
                tracehash::th_call!("score_domain_forward_row15_n_q1e5")
            }
            "score_domain_forward_row16_n_q1e5" => {
                tracehash::th_call!("score_domain_forward_row16_n_q1e5")
            }
            _ => tracehash::th_call!("score_domain_forward_row17_n_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXN), 1.0e-5);
        th.finish();

        let mut th = match j_name {
            "score_domain_forward_row14_j_q1e5" => {
                tracehash::th_call!("score_domain_forward_row14_j_q1e5")
            }
            "score_domain_forward_row15_j_q1e5" => {
                tracehash::th_call!("score_domain_forward_row15_j_q1e5")
            }
            "score_domain_forward_row16_j_q1e5" => {
                tracehash::th_call!("score_domain_forward_row16_j_q1e5")
            }
            _ => tracehash::th_call!("score_domain_forward_row17_j_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXJ), 1.0e-5);
        th.finish();

        let mut th = match b_name {
            "score_domain_forward_row14_b_q1e5" => {
                tracehash::th_call!("score_domain_forward_row14_b_q1e5")
            }
            "score_domain_forward_row15_b_q1e5" => {
                tracehash::th_call!("score_domain_forward_row15_b_q1e5")
            }
            "score_domain_forward_row16_b_q1e5" => {
                tracehash::th_call!("score_domain_forward_row16_b_q1e5")
            }
            _ => tracehash::th_call!("score_domain_forward_row17_b_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXB), 1.0e-5);
        th.finish();

        let mut th = match c_name {
            "score_domain_forward_row14_c_q1e5" => {
                tracehash::th_call!("score_domain_forward_row14_c_q1e5")
            }
            "score_domain_forward_row15_c_q1e5" => {
                tracehash::th_call!("score_domain_forward_row15_c_q1e5")
            }
            "score_domain_forward_row16_c_q1e5" => {
                tracehash::th_call!("score_domain_forward_row16_c_q1e5")
            }
            _ => tracehash::th_call!("score_domain_forward_row17_c_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXC), 1.0e-5);
        th.finish();

        let mut th = match scale_name {
            "score_domain_forward_row14_scale_q1e5" => {
                tracehash::th_call!("score_domain_forward_row14_scale_q1e5")
            }
            "score_domain_forward_row15_scale_q1e5" => {
                tracehash::th_call!("score_domain_forward_row15_scale_q1e5")
            }
            "score_domain_forward_row16_scale_q1e5" => {
                tracehash::th_call!("score_domain_forward_row16_scale_q1e5")
            }
            _ => tracehash::th_call!("score_domain_forward_row17_scale_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(pmx.row_scale[row], 1.0e-5);
        th.finish();

        let msum = pmx.striped_row_state_sum(row, 0);
        let dsum = pmx.striped_row_state_sum(row, 1);
        let mut th = match row {
            14 => tracehash::th_call!("score_domain_forward_row14_msum_q1e5"),
            15 => tracehash::th_call!("score_domain_forward_row15_msum_q1e5"),
            16 => tracehash::th_call!("score_domain_forward_row16_msum_q1e5"),
            _ => tracehash::th_call!("score_domain_forward_row17_msum_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(msum, 1.0e-5);
        th.finish();

        let mut th = match row {
            14 => tracehash::th_call!("score_domain_forward_row14_dsum_q1e5"),
            15 => tracehash::th_call!("score_domain_forward_row15_dsum_q1e5"),
            16 => tracehash::th_call!("score_domain_forward_row16_dsum_q1e5"),
            _ => tracehash::th_call!("score_domain_forward_row17_dsum_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(dsum, 1.0e-5);
        th.finish();

        let msum_all = pmx.striped_row_state_sum_all_lanes(row, 0);
        let dsum_all = pmx.striped_row_state_sum_all_lanes(row, 1);
        let mut th = match row {
            14 => tracehash::th_call!("score_domain_forward_row14_msum_all_q1e5"),
            15 => tracehash::th_call!("score_domain_forward_row15_msum_all_q1e5"),
            16 => tracehash::th_call!("score_domain_forward_row16_msum_all_q1e5"),
            _ => tracehash::th_call!("score_domain_forward_row17_msum_all_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(msum_all, 1.0e-5);
        th.finish();

        let mut th = match row {
            14 => tracehash::th_call!("score_domain_forward_row14_dsum_all_q1e5"),
            15 => tracehash::th_call!("score_domain_forward_row15_dsum_all_q1e5"),
            16 => tracehash::th_call!("score_domain_forward_row16_dsum_all_q1e5"),
            _ => tracehash::th_call!("score_domain_forward_row17_dsum_all_q1e5"),
        };
        inputs(&mut th);
        th.output_f32_quant(dsum_all, 1.0e-5);
        th.finish();

        if row == 17 {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let (xev, h1, h2) = unsafe {
                use crate::simd::sse::*;

                let mut xev_v = _mm_setzero_ps();
                for q in 0..pmx.q_count() {
                    let mv = pmx.striped_row_state_vector(row, 0, q);
                    xev_v = _mm_add_ps(_mm_loadu_ps(mv.as_ptr()), xev_v);
                }
                for q in 0..pmx.q_count() {
                    let dv = pmx.striped_row_state_vector(row, 1, q);
                    xev_v = _mm_add_ps(_mm_loadu_ps(dv.as_ptr()), xev_v);
                }
                let h1_v = _mm_add_ps(
                    xev_v,
                    _mm_shuffle_ps::<{ crate::simd::shuffle_mask(0, 3, 2, 1) }>(xev_v, xev_v),
                );
                let h2_v = _mm_add_ps(
                    h1_v,
                    _mm_shuffle_ps::<{ crate::simd::shuffle_mask(1, 0, 3, 2) }>(h1_v, h1_v),
                );
                let mut xev = [0.0_f32; 4];
                let mut h1 = [0.0_f32; 4];
                let mut h2 = [0.0_f32; 4];
                _mm_storeu_ps(xev.as_mut_ptr(), xev_v);
                _mm_storeu_ps(h1.as_mut_ptr(), h1_v);
                _mm_storeu_ps(h2.as_mut_ptr(), h2_v);
                (xev, h1, h2)
            };

            let mut th = tracehash::th_call!("score_domain_forward_row17_xev_vec_q1e5");
            inputs(&mut th);
            for lane in xev {
                th.output_f32_quant(lane, 1.0e-5);
            }
            th.finish();

            let mut th = tracehash::th_call!("score_domain_forward_row17_xev_h1_q1e5");
            inputs(&mut th);
            for lane in h1 {
                th.output_f32_quant(lane, 1.0e-5);
            }
            th.finish();

            let mut th = tracehash::th_call!("score_domain_forward_row17_xev_h2_lane0_q1e5");
            inputs(&mut th);
            th.output_f32_quant(h2[0], 1.0e-5);
            th.finish();

            let mut th = tracehash::th_call!("score_domain_forward_row17_xev_h2_lane0_bits");
            inputs(&mut th);
            th.output_u64(h2[0].to_bits() as u64);
            th.finish();

            let mut lane_m = [0.0_f32; 4];
            let mut lane_d = [0.0_f32; 4];
            for q in 0..pmx.q_count() {
                let mv = pmx.striped_row_state_vector(row, 0, q);
                let dv = pmx.striped_row_state_vector(row, 1, q);
                for lane in 0..4 {
                    lane_m[lane] += mv[lane];
                    lane_d[lane] += dv[lane];
                }
            }
            for lane in 0..4 {
                let mut th = match lane {
                    0 => tracehash::th_call!("score_domain_forward_row17_xev_lane0_q1e5"),
                    1 => tracehash::th_call!("score_domain_forward_row17_xev_lane1_q1e5"),
                    2 => tracehash::th_call!("score_domain_forward_row17_xev_lane2_q1e5"),
                    _ => tracehash::th_call!("score_domain_forward_row17_xev_lane3_q1e5"),
                };
                inputs(&mut th);
                th.output_f32_quant(xev[lane], 1.0e-5);
                th.finish();

                let mut th = match lane {
                    0 => tracehash::th_call!("score_domain_forward_row17_m_lane0_sum_q1e5"),
                    1 => tracehash::th_call!("score_domain_forward_row17_m_lane1_sum_q1e5"),
                    2 => tracehash::th_call!("score_domain_forward_row17_m_lane2_sum_q1e5"),
                    _ => tracehash::th_call!("score_domain_forward_row17_m_lane3_sum_q1e5"),
                };
                inputs(&mut th);
                th.output_f32_quant(lane_m[lane], 1.0e-5);
                th.finish();

                let mut th = match lane {
                    0 => tracehash::th_call!("score_domain_forward_row17_d_lane0_sum_q1e5"),
                    1 => tracehash::th_call!("score_domain_forward_row17_d_lane1_sum_q1e5"),
                    2 => tracehash::th_call!("score_domain_forward_row17_d_lane2_sum_q1e5"),
                    _ => tracehash::th_call!("score_domain_forward_row17_d_lane3_sum_q1e5"),
                };
                inputs(&mut th);
                th.output_f32_quant(lane_d[lane], 1.0e-5);
                th.finish();
            }

            for &(label, q_start, q_end) in &[
                ("q0_8", 0usize, 8usize),
                ("q8_16", 8, 16),
                ("q16_32", 16, 32),
                ("q32_64", 32, 64),
                ("q64_end", 64, pmx.q_count()),
            ] {
                let mut sum = 0.0_f32;
                for q in q_start..q_end.min(pmx.q_count()) {
                    sum += pmx.striped_row_state_vector(row, 0, q)[0];
                }
                let mut th = match label {
                    "q0_8" => {
                        tracehash::th_call!("score_domain_forward_row17_m_lane0_q0_8_sum_q1e5")
                    }
                    "q8_16" => {
                        tracehash::th_call!("score_domain_forward_row17_m_lane0_q8_16_sum_q1e5")
                    }
                    "q16_32" => {
                        tracehash::th_call!("score_domain_forward_row17_m_lane0_q16_32_sum_q1e5")
                    }
                    "q32_64" => {
                        tracehash::th_call!("score_domain_forward_row17_m_lane0_q32_64_sum_q1e5")
                    }
                    _ => {
                        tracehash::th_call!("score_domain_forward_row17_m_lane0_q64_end_sum_q1e5")
                    }
                };
                inputs(&mut th);
                th.output_f32_quant(sum, 1.0e-5);
                th.finish();
            }

            for q in 0..pmx.q_count() {
                let mut th = tracehash::th_call!("score_domain_forward_row17_m_lane0_q_bits");
                inputs(&mut th);
                th.input_usize(q);
                th.output_u64(pmx.striped_row_state_vector(row, 0, q)[0].to_bits() as u64);
                th.finish();
            }
        }

        if row == 15 && pmx.q_count() > 14 {
            use crate::simd::oprofile::{P7O_BM, P7O_DM, P7O_IM, P7O_MM};
            let q = 14usize;
            let lane = 0usize;
            let k = q + 1 + lane * pmx.q_count();
            let xi = env_dsq[row - 1] as usize;
            let prev_m = pmx.striped_row_state_vector(row - 1, 0, q - 1)[lane];
            let prev_d = pmx.striped_row_state_vector(row - 1, 1, q - 1)[lane];
            let prev_i = pmx.striped_row_state_vector(row - 1, 2, q - 1)[lane];
            let xb = pmx.xmx(row - 1, crate::simd::probmx::PXB);
            let tbm = om.tfv[q * 7 + P7O_BM][lane];
            let tmm = om.tfv[q * 7 + P7O_MM][lane];
            let tim = om.tfv[q * 7 + P7O_IM][lane];
            let tdm = om.tfv[q * 7 + P7O_DM][lane];
            let rsc = om.rfv[xi][q][lane];
            let entry = xb * tbm;
            let m_term = prev_m * tmm;
            let i_term = prev_i * tim;
            let d_term = prev_d * tdm;
            let pre = entry + m_term + i_term + d_term;
            let val = pre * rsc;

            let recur_inputs = |th: &mut tracehash::Call| {
                inputs(th);
                th.input_usize(q);
                th.input_usize(lane);
                th.input_usize(k);
                th.input_usize(xi);
            };

            for &(name, value) in &[
                ("entry", entry),
                ("prev_m", prev_m),
                ("tmm", tmm),
                ("m_term", m_term),
                ("prev_i", prev_i),
                ("tim", tim),
                ("i_term", i_term),
                ("prev_d", prev_d),
                ("tdm", tdm),
                ("d_term", d_term),
                ("rsc", rsc),
                ("pre", pre),
                ("val", val),
            ] {
                let mut th = match name {
                    "entry" => {
                        tracehash::th_call!("score_domain_forward_row15_m_k15_entry_q1e5")
                    }
                    "prev_m" => {
                        tracehash::th_call!("score_domain_forward_row15_m_k15_prev_m_q1e5")
                    }
                    "tmm" => tracehash::th_call!("score_domain_forward_row15_m_k15_tmm_q1e5"),
                    "m_term" => {
                        tracehash::th_call!("score_domain_forward_row15_m_k15_m_term_q1e5")
                    }
                    "prev_i" => {
                        tracehash::th_call!("score_domain_forward_row15_m_k15_prev_i_q1e5")
                    }
                    "tim" => tracehash::th_call!("score_domain_forward_row15_m_k15_tim_q1e5"),
                    "i_term" => {
                        tracehash::th_call!("score_domain_forward_row15_m_k15_i_term_q1e5")
                    }
                    "prev_d" => {
                        tracehash::th_call!("score_domain_forward_row15_m_k15_prev_d_q1e5")
                    }
                    "tdm" => tracehash::th_call!("score_domain_forward_row15_m_k15_tdm_q1e5"),
                    "d_term" => {
                        tracehash::th_call!("score_domain_forward_row15_m_k15_d_term_q1e5")
                    }
                    "rsc" => tracehash::th_call!("score_domain_forward_row15_m_k15_rsc_q1e5"),
                    "pre" => tracehash::th_call!("score_domain_forward_row15_m_k15_pre_q1e5"),
                    _ => tracehash::th_call!("score_domain_forward_row15_m_k15_val_q1e5"),
                };
                recur_inputs(&mut th);
                th.output_f32_quant(value, 1.0e-5);
                th.finish();
            }

            macro_rules! emit_recur_bits {
                ($trace_name:literal, $value:expr) => {{
                    let mut th = tracehash::th_call!($trace_name);
                    recur_inputs(&mut th);
                    th.output_u64(($value).to_bits() as u64);
                    th.finish();
                }};
            }
            emit_recur_bits!("score_domain_forward_row15_m_k15_entry_bits", entry);
            emit_recur_bits!("score_domain_forward_row15_m_k15_prev_m_bits", prev_m);
            emit_recur_bits!("score_domain_forward_row15_m_k15_tmm_bits", tmm);
            emit_recur_bits!("score_domain_forward_row15_m_k15_m_term_bits", m_term);
            emit_recur_bits!("score_domain_forward_row15_m_k15_prev_i_bits", prev_i);
            emit_recur_bits!("score_domain_forward_row15_m_k15_tim_bits", tim);
            emit_recur_bits!("score_domain_forward_row15_m_k15_i_term_bits", i_term);
            emit_recur_bits!("score_domain_forward_row15_m_k15_prev_d_bits", prev_d);
            emit_recur_bits!("score_domain_forward_row15_m_k15_tdm_bits", tdm);
            emit_recur_bits!("score_domain_forward_row15_m_k15_d_term_bits", d_term);
            emit_recur_bits!("score_domain_forward_row15_m_k15_rsc_bits", rsc);
            emit_recur_bits!("score_domain_forward_row15_m_k15_pre_bits", pre);
            emit_recur_bits!("score_domain_forward_row15_m_k15_val_bits", val);
        }

        if row == 15 {
            for &(name, state, qi) in &[
                ("m_q0", 0usize, 0usize),
                ("m_q1", 0, 1),
                ("m_q2", 0, 2),
                ("m_q4", 0, 4),
                ("m_q8", 0, 8),
                ("m_q9", 0, 9),
                ("m_q10", 0, 10),
                ("m_q11", 0, 11),
                ("m_q12", 0, 12),
                ("m_q13", 0, 13),
                ("m_q14", 0, 14),
                ("m_q15", 0, 15),
                ("m_q16", 0, 16),
                ("m_q32", 0, 32),
                ("m_q64", 0, 64),
                ("d_q0", 1, 0),
                ("d_q1", 1, 1),
                ("d_q2", 1, 2),
                ("d_q4", 1, 4),
                ("d_q8", 1, 8),
                ("d_q16", 1, 16),
                ("d_q32", 1, 32),
                ("d_q64", 1, 64),
            ] {
                if qi >= pmx.q_count() {
                    continue;
                }
                let mut th = match name {
                    "m_q0" => tracehash::th_call!("score_domain_forward_row15_m_q0_q1e5"),
                    "m_q1" => tracehash::th_call!("score_domain_forward_row15_m_q1_q1e5"),
                    "m_q2" => tracehash::th_call!("score_domain_forward_row15_m_q2_q1e5"),
                    "m_q4" => tracehash::th_call!("score_domain_forward_row15_m_q4_q1e5"),
                    "m_q8" => tracehash::th_call!("score_domain_forward_row15_m_q8_q1e5"),
                    "m_q9" => tracehash::th_call!("score_domain_forward_row15_m_q9_q1e5"),
                    "m_q10" => tracehash::th_call!("score_domain_forward_row15_m_q10_q1e5"),
                    "m_q11" => tracehash::th_call!("score_domain_forward_row15_m_q11_q1e5"),
                    "m_q12" => tracehash::th_call!("score_domain_forward_row15_m_q12_q1e5"),
                    "m_q13" => tracehash::th_call!("score_domain_forward_row15_m_q13_q1e5"),
                    "m_q14" => tracehash::th_call!("score_domain_forward_row15_m_q14_q1e5"),
                    "m_q15" => tracehash::th_call!("score_domain_forward_row15_m_q15_q1e5"),
                    "m_q16" => tracehash::th_call!("score_domain_forward_row15_m_q16_q1e5"),
                    "m_q32" => tracehash::th_call!("score_domain_forward_row15_m_q32_q1e5"),
                    "m_q64" => tracehash::th_call!("score_domain_forward_row15_m_q64_q1e5"),
                    "d_q0" => tracehash::th_call!("score_domain_forward_row15_d_q0_q1e5"),
                    "d_q1" => tracehash::th_call!("score_domain_forward_row15_d_q1_q1e5"),
                    "d_q2" => tracehash::th_call!("score_domain_forward_row15_d_q2_q1e5"),
                    "d_q4" => tracehash::th_call!("score_domain_forward_row15_d_q4_q1e5"),
                    "d_q8" => tracehash::th_call!("score_domain_forward_row15_d_q8_q1e5"),
                    "d_q16" => tracehash::th_call!("score_domain_forward_row15_d_q16_q1e5"),
                    "d_q32" => tracehash::th_call!("score_domain_forward_row15_d_q32_q1e5"),
                    _ => tracehash::th_call!("score_domain_forward_row15_d_q64_q1e5"),
                };
                inputs(&mut th);
                let lanes = pmx.striped_row_state_vector(row, state, qi);
                for lane in lanes {
                    th.output_f32_quant(lane, 1.0e-5);
                }
                th.finish();
            }

            if 14 < pmx.q_count() {
                let lanes = pmx.striped_row_state_vector(row, 0, 14);
                for &(lane_name, lane_idx) in
                    &[("lane0", 0usize), ("lane1", 1), ("lane2", 2), ("lane3", 3)]
                {
                    let mut th = match lane_name {
                        "lane0" => {
                            tracehash::th_call!("score_domain_forward_row15_m_q14_lane0_q1e5")
                        }
                        "lane1" => {
                            tracehash::th_call!("score_domain_forward_row15_m_q14_lane1_q1e5")
                        }
                        "lane2" => {
                            tracehash::th_call!("score_domain_forward_row15_m_q14_lane2_q1e5")
                        }
                        _ => tracehash::th_call!("score_domain_forward_row15_m_q14_lane3_q1e5"),
                    };
                    inputs(&mut th);
                    th.output_u64((14 + 1 + lane_idx * pmx.q_count()) as u64);
                    th.output_f32_quant(lanes[lane_idx], 1.0e-5);
                    th.finish();
                }
            }

            for &(name, state, q_start, q_end) in &[
                ("m_q0_8", 0usize, 0usize, 8usize),
                ("m_q8_16", 0, 8, 16),
                ("m_q16_32", 0, 16, 32),
                ("m_q32_64", 0, 32, 64),
                ("m_q64_end", 0, 64, usize::MAX),
                ("d_q0_8", 1, 0, 8),
                ("d_q8_16", 1, 8, 16),
                ("d_q16_32", 1, 16, 32),
                ("d_q32_64", 1, 32, 64),
                ("d_q64_end", 1, 64, usize::MAX),
            ] {
                let mut th = match name {
                    "m_q0_8" => {
                        tracehash::th_call!("score_domain_forward_row15_m_q0_8_sum_q1e5")
                    }
                    "m_q8_16" => {
                        tracehash::th_call!("score_domain_forward_row15_m_q8_16_sum_q1e5")
                    }
                    "m_q16_32" => {
                        tracehash::th_call!("score_domain_forward_row15_m_q16_32_sum_q1e5")
                    }
                    "m_q32_64" => {
                        tracehash::th_call!("score_domain_forward_row15_m_q32_64_sum_q1e5")
                    }
                    "m_q64_end" => {
                        tracehash::th_call!("score_domain_forward_row15_m_q64_end_sum_q1e5")
                    }
                    "d_q0_8" => {
                        tracehash::th_call!("score_domain_forward_row15_d_q0_8_sum_q1e5")
                    }
                    "d_q8_16" => {
                        tracehash::th_call!("score_domain_forward_row15_d_q8_16_sum_q1e5")
                    }
                    "d_q16_32" => {
                        tracehash::th_call!("score_domain_forward_row15_d_q16_32_sum_q1e5")
                    }
                    "d_q32_64" => {
                        tracehash::th_call!("score_domain_forward_row15_d_q32_64_sum_q1e5")
                    }
                    _ => tracehash::th_call!("score_domain_forward_row15_d_q64_end_sum_q1e5"),
                };
                inputs(&mut th);
                th.output_f32_quant(
                    pmx.striped_row_state_q_range_sum(row, state, q_start, q_end),
                    1.0e-5,
                );
                th.finish();
            }
        }
    }
}

/// tracehash: emit each forward special (E/N/J/B/C) and scale separately for
/// rows 17 and 19, producing one keyed record per component for finer diffs.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_forward_row_parts_q1e5(
    row: usize,
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let inputs = |th: &mut tracehash::Call| {
        th.input_usize(l);
        th.input_usize(m);
        th.input_bytes(&dsq[1..=l]);
    };

    let mut th = match row {
        17 => tracehash::th_call!("simd_forward_row17_e_q1e5"),
        _ => tracehash::th_call!("simd_forward_row19_e_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXE), 1.0e-5);
    th.finish();

    let mut th = match row {
        17 => tracehash::th_call!("simd_forward_row17_n_q1e5"),
        _ => tracehash::th_call!("simd_forward_row19_n_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXN), 1.0e-5);
    th.finish();

    let mut th = match row {
        17 => tracehash::th_call!("simd_forward_row17_j_q1e5"),
        _ => tracehash::th_call!("simd_forward_row19_j_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXJ), 1.0e-5);
    th.finish();

    let mut th = match row {
        17 => tracehash::th_call!("simd_forward_row17_b_q1e5"),
        _ => tracehash::th_call!("simd_forward_row19_b_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXB), 1.0e-5);
    th.finish();

    let mut th = match row {
        17 => tracehash::th_call!("simd_forward_row17_c_q1e5"),
        _ => tracehash::th_call!("simd_forward_row19_c_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXC), 1.0e-5);
    th.finish();

    let mut th = match row {
        17 => tracehash::th_call!("simd_forward_row17_scale_q1e5"),
        _ => tracehash::th_call!("simd_forward_row19_scale_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.row_scale[row], 1.0e-5);
    th.finish();
}

/// tracehash helper: index of the first row whose scale factor exceeds 1.0
/// (i.e. the first row that was renormalized during forward).
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn first_forward_scale_row(l: usize, pmx: &crate::simd::probmx::ProbMx) -> Option<usize> {
    (0..=l).find(|&pos| pmx.row_scale[pos] > 1.0)
}

/// tracehash: summary statistics over the forward scaling events
/// (count, first row, last row, summed log-scale).
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_forward_scale_events_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut count = 0usize;
    let mut first = 0usize;
    let mut last = 0usize;
    let mut sum = 0.0_f32;
    for pos in 0..=l {
        if pmx.row_scale[pos] > 1.0 {
            if count == 0 {
                first = pos;
            }
            last = pos;
            count += 1;
            sum += c_logf_to_f32(pmx.row_scale[pos]);
        }
    }
    let mut th = tracehash::th_call!("simd_forward_scale_events_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_u64(count as u64);
    th.output_u64(first as u64);
    th.output_u64(last as u64);
    th.output_f32_quant(sum, 1.0e-5);
    th.finish();
}

/// tracehash: dump per-row specials and row scales from a Backward ProbMx.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_backward_specials_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_backward_specials_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXE));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXN));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXJ));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXB));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXC));
        th.output_f32(pmx.row_scale[pos]);
    }
    th.finish();
}

/// tracehash: dump unscaled per-row backward specials (no row scales).
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_backward_states_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_backward_states_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXE));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXN));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXJ));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXB));
        th.output_f32(pmx.xmx(pos, crate::simd::probmx::PXC));
    }
    th.finish();
}

/// tracehash: dump the per-row scale factors from a Backward ProbMx.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_backward_scales_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_backward_scales_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32(pmx.row_scale[pos]);
    }
    th.finish();
}

/// tracehash: per-row backward specials quantized to 1e-5 for fuzzy parity checks.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_backward_states_q1e5_summary(
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = tracehash::th_call!("simd_backward_states_q1e5_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    for pos in 0..=l {
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXE), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXN), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXJ), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXB), 1.0e-5);
        th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXC), 1.0e-5);
    }
    th.finish();
}

/// tracehash: emit quantized backward specials at one anchor row, tagged by name.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_backward_anchor_q1e5(
    name: &'static str,
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pos: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let mut th = match name {
        "row0" => tracehash::th_call!("simd_backward_row0_q1e5"),
        "row1" => tracehash::th_call!("simd_backward_row1_q1e5"),
        "row2" => tracehash::th_call!("simd_backward_row2_q1e5"),
        "row4" => tracehash::th_call!("simd_backward_row4_q1e5"),
        "row8" => tracehash::th_call!("simd_backward_row8_q1e5"),
        "row16" => tracehash::th_call!("simd_backward_row16_q1e5"),
        "row32" => tracehash::th_call!("simd_backward_row32_q1e5"),
        "row64" => tracehash::th_call!("simd_backward_row64_q1e5"),
        "row128" => tracehash::th_call!("simd_backward_row128_q1e5"),
        "first_scale" => tracehash::th_call!("simd_backward_first_scale_row_q1e5"),
        _ => tracehash::th_call!("simd_backward_rowl_q1e5"),
    };
    th.input_usize(l);
    th.input_usize(m);
    th.input_bytes(&dsq[1..=l]);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXE), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXN), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXJ), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXB), 1.0e-5);
    th.output_f32_quant(pmx.xmx(pos, crate::simd::probmx::PXC), 1.0e-5);
    th.output_f32_quant(pmx.row_scale[pos], 1.0e-5);
    th.finish();
}

/// tracehash: emit each backward special (E/N/J/B/C) and scale separately
/// for rows 0 and 1, producing one keyed record per component.
#[cfg(all(
    feature = "tracehash",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn trace_pmx_backward_row_parts_q1e5(
    row: usize,
    dsq: &[Dsq],
    l: usize,
    m: usize,
    pmx: &crate::simd::probmx::ProbMx,
) {
    let inputs = |th: &mut tracehash::Call| {
        th.input_usize(l);
        th.input_usize(m);
        th.input_bytes(&dsq[1..=l]);
    };

    let mut th = match row {
        0 => tracehash::th_call!("simd_backward_row0_e_q1e5"),
        _ => tracehash::th_call!("simd_backward_row1_e_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXE), 1.0e-5);
    th.finish();

    let mut th = match row {
        0 => tracehash::th_call!("simd_backward_row0_n_q1e5"),
        _ => tracehash::th_call!("simd_backward_row1_n_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXN), 1.0e-5);
    th.finish();

    let mut th = match row {
        0 => tracehash::th_call!("simd_backward_row0_j_q1e5"),
        _ => tracehash::th_call!("simd_backward_row1_j_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXJ), 1.0e-5);
    th.finish();

    let mut th = match row {
        0 => tracehash::th_call!("simd_backward_row0_b_q1e5"),
        _ => tracehash::th_call!("simd_backward_row1_b_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXB), 1.0e-5);
    th.finish();

    let mut th = match row {
        0 => tracehash::th_call!("simd_backward_row0_c_q1e5"),
        _ => tracehash::th_call!("simd_backward_row1_c_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.xmx(row, crate::simd::probmx::PXC), 1.0e-5);
    th.finish();

    let mut th = match row {
        0 => tracehash::th_call!("simd_backward_row0_scale_q1e5"),
        _ => tracehash::th_call!("simd_backward_row1_scale_q1e5"),
    };
    inputs(&mut th);
    th.output_f32_quant(pmx.row_scale[row], 1.0e-5);
    th.finish();
}

/// Apply null2 odds ratios across an envelope. For each position in `ienv..=jenv`,
/// look up `log f'(x)/f(x)` for the residue (with degeneracy handling) and
/// accumulate into `n2sc[pos]` and the per-domain `dom_correction` total.
/// Equivalent to the inner null2 score loop inside C `rescore_isolated_domain`.
fn add_null2_correction(
    null2_arr: &[f32],
    abc: &Alphabet,
    dsq: &[Dsq],
    ienv: usize,
    jenv: usize,
    mut n2sc: Option<&mut [f32]>,
    dom_correction: &mut f32,
) {
    let mut log_null2 = [0.0_f32; 256];
    for (x, val) in null2_arr.iter().enumerate() {
        log_null2[x] = c_logf_to_f32(*val);
    }
    for pos in ienv..=jenv {
        let x = dsq[pos] as usize;
        let sc = null2_odds_for_code(null2_arr, &log_null2, abc, x);
        if let Some(ref mut n2sc) = n2sc {
            n2sc[pos] = sc;
        }
        *dom_correction += sc;
    }
}

/// Per-residue `log f'(x)/f(x)` lookup with degenerate-code handling.
/// Returns the pre-log odds from `log_null2` for canonical codes, 0 for
/// gaps/missing/nonresidue, and the log of the averaged odds across the
/// resolved canonical residues for ambiguity codes.
fn null2_odds_for_code(null2_arr: &[f32], log_null2: &[f32; 256], abc: &Alphabet, x: usize) -> f32 {
    if x < null2_arr.len() {
        return log_null2[x];
    }
    if x >= abc.kp || x == abc.k || x >= abc.kp.saturating_sub(2) {
        return 0.0;
    }
    let n = abc.ndegen[x];
    if n == 0 {
        return 0.0;
    }
    let mut odds = 0.0_f32;
    for (a, &null2) in null2_arr.iter().enumerate().take(abc.k) {
        if abc.degen[x][a] {
            odds += null2;
        }
    }
    c_logf_to_f32(odds / n as f32)
}

/// Per-residue null2 odds ratio (linear, not log) with degenerate-code
/// handling. Used in the multidomain region path where ratios are
/// accumulated across many stochastic traces before being log-summarized.
fn null2_ratio_for_code(null2_arr: &[f32], abc: &Alphabet, x: usize) -> f32 {
    if x < null2_arr.len() {
        return null2_arr[x];
    }
    if x >= abc.kp || x == abc.k || x >= abc.kp.saturating_sub(2) {
        return 1.0;
    }
    let n = abc.ndegen[x];
    if n == 0 {
        return 1.0;
    }
    let mut odds = 0.0_f32;
    for (a, &null2) in null2_arr.iter().enumerate().take(abc.k) {
        if abc.degen[x][a] {
            odds += null2;
        }
    }
    odds / n as f32
}

/// Score and align a single isolated domain envelope. Port of C
fn long_target_local_bg(
    dsq: &[Dsq],
    start: usize,
    end: usize,
    bg: &Bg,
    abc: &Alphabet,
    seq_len: usize,
) -> Bg {
    let k = abc.k;
    let mut counts = vec![0.0_f32; k];
    let mut total = 0.0_f32;

    for &x in dsq.iter().take(end + 1).skip(start) {
        let xu = x as usize;
        if xu < k {
            counts[xu] += 1.0;
            total += 1.0;
        } else if xu < abc.kp && abc.ndegen[xu] > 0 {
            let w = 1.0_f32 / abc.ndegen[xu] as f32;
            for (a, count) in counts.iter_mut().enumerate() {
                if abc.degen[xu][a] {
                    *count += w;
                }
            }
            total += 1.0;
        }
    }

    if total <= 0.0 {
        return bg.clone();
    }

    for c in &mut counts {
        *c /= total;
    }

    let clamped_n = seq_len.clamp(50, 100) as f32;
    let bg_smooth = 25.0_f32 / clamped_n;
    let mut local_bg = bg.clone();
    let mut sum = 0.0_f32;
    for (i, f) in local_bg.f.iter_mut().enumerate().take(k) {
        *f = bg_smooth * bg.f[i] + (1.0 - bg_smooth) * counts[i];
        sum += *f;
    }
    if sum > 0.0 {
        for f in local_bg.f.iter_mut().take(k) {
            *f /= sum;
        }
    }
    local_bg
}

/// `rescore_isolated_domain` from `p7_domaindef.c`.
///
/// Given the envelope coordinates `ienv..=jenv` of `dsq` and a unilocal
/// model, computes:
///   - Forward score over the envelope (per-domain bit score base);
///   - Backward and posterior decoding for PP annotation and null2 odds;
///   - Optimal-accuracy traceback for the alignment;
///   - Null2 bias correction (skipped when `null2_is_done`).
///
/// SIMD path (when available) reuses the caller-owned scratch buffers;
/// the non-SIMD fallback uses Gmx matrices. When `long_target` is set, the
/// nhmmer-specific reparameterization (envelope-local background, rest
/// length set to envelope length) is applied to the optimized profile,
/// mirroring C `reparameterize_model()`.
///
/// `seq_len` is the full sequence length (drives the null-model length
/// correction); `null_sc` is the per-sequence null log score from `p7_bg`.
#[allow(clippy::too_many_arguments)]
fn score_domain_envelope(
    dsq: &[Dsq],
    seq_len: usize,
    gm: &Profile,
    env_generic: &LazyCell<GenericEnvelopeProfile, impl FnOnce() -> GenericEnvelopeProfile>,
    env_om: Option<&crate::simd::oprofile::OProfile>,
    hmm: &Hmm,
    ienv: usize,
    jenv: usize,
    null_sc: f32,
    bg: &Bg,
    abc: &Alphabet,
    mut n2sc: Option<&mut [f32]>,
    null2_is_done: bool,
    simd_scratch: &mut DomainSimdScratch,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    envelope_profile: &mut EnvelopeProfileScratch<'_>,
    make_alignment: bool,
    make_alignment_display: bool,
    long_target: bool,
    do_null2: bool,
) -> HmmerResult<Domain> {
    debug_assert!(ienv >= 1 && jenv <= seq_len);
    debug_assert!(null_sc.is_finite());
    let env_len = jenv - ienv + 1;
    let l = seq_len; // full sequence length for length correction
                     // C (p7_domaindef.c rescore_isolated_domain) computes a protein
                     // domain's null2 correction even with --nonull2: the pipeline then
                     // leaves it out of the score, but the domain keeps it.
    let null2_is_done = null2_is_done || (long_target && !do_null2);
    let do_longtarget_length = long_target;
    let do_longtarget_reparam = long_target && do_null2;

    // Forward score for the envelope.
    let env_fwd_sc;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let mut has_simd_null2 = false;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let has_simd_null2 = false;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let mut simd_oa_coords: Option<(usize, usize, usize, usize)> = None;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let mut has_simd_oa_trace = false;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let mut simd_oasc: Option<f32> = None;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let use_simd = crate::simd::sse::available();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let use_simd = false;
    let dsq_offset = ienv - 1;
    // Keep 1-based residue coordinates and room for both boundary positions.
    // The local DP and display only read residues at 1..=env_len.
    let sub_dsq = &dsq[dsq_offset..=jenv + 1];

    if use_simd {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            use crate::simd::oprofile::OProfile;
            let env_om_storage;
            let env_om = if let Some(om) = env_om {
                om
            } else {
                env_om_storage = OProfile::convert_unchecked(&env_generic.profile);
                &env_om_storage
            };
            // nhmmer (long_target) path: rescore the envelope with the profile's
            // rest length set to env_len AND the match emission log-odds
            // reparameterized against envelope-local residue frequency.
            // Matches C p7_domaindef.c:2108 `ReconfigRestLength(om, j-i+1)` and
            // p7_domaindef.c:2115 `reparameterize_model(bg, om, sq, i, j-i+1, ...)`.
            let env_om = if do_longtarget_length {
                if do_longtarget_reparam {
                    let local_bg = long_target_local_bg(dsq, ienv, jenv, bg, abc, seq_len);
                    envelope_profile.reconfigure(env_om, env_len, Some((bg, &local_bg, abc)))
                } else {
                    envelope_profile.reconfigure(env_om, env_len, None)
                }
            } else {
                env_om
            };
            if make_alignment || !null2_is_done {
                use crate::simd::oprofile::{P7O_C, P7O_J, P7O_LOOP, P7O_N};
                use crate::simd::probmx::{
                    p_null2_odds_from_omx_expectation_reuse, p_null2_odds_from_posteriors_reuse,
                };

                {
                    let scratch = &mut *simd_scratch;
                    let canonical_env = is_canonical_window(dsq, dsq_offset, env_len, env_om.abc_k);
                    scratch.fwd_pmx.resize_full(gm.m, env_len)?;
                    env_fwd_sc = unsafe {
                        if canonical_env {
                            crate::simd::fwd_filter::forward_parser_pmx_offset_direct(
                                dsq,
                                dsq_offset,
                                env_len,
                                env_om,
                                &mut scratch.fwd_pmx,
                            )
                        } else {
                            crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                                dsq,
                                dsq_offset,
                                env_len,
                                env_om,
                                &mut scratch.fwd_pmx,
                                &mut scratch.fwd_dp,
                            )
                        }
                    };
                    #[cfg(all(
                        feature = "tracehash",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    trace_score_domain_forward_anchors_q1e5(
                        seq_len,
                        gm.m,
                        env_len,
                        ienv,
                        jenv,
                        null2_is_done,
                        &dsq[ienv..=jenv],
                        env_om,
                        &scratch.fwd_pmx,
                    );
                    scratch.bck_pmx.resize_full(gm.m, env_len)?;
                    unsafe {
                        if canonical_env {
                            crate::simd::bck_filter::backward_parser_pmx_offset_direct(
                                dsq,
                                dsq_offset,
                                env_len,
                                env_om,
                                &mut scratch.bck_pmx,
                                Some(&scratch.fwd_pmx.row_scale),
                            );
                        } else {
                            crate::simd::bck_filter::backward_parser_pmx_offset_with_scratch(
                                dsq,
                                dsq_offset,
                                env_len,
                                env_om,
                                env_fwd_sc,
                                &mut scratch.bck_pmx,
                                Some(&scratch.fwd_pmx.row_scale),
                                &mut scratch.bck_prev,
                                &mut scratch.bck_cur,
                            );
                        }
                    };
                    let null2_from_posteriors = make_alignment && !make_alignment_display;
                    if !null2_is_done && !null2_from_posteriors {
                        let njc_loop = [
                            env_om.xf[P7O_N][P7O_LOOP],
                            env_om.xf[P7O_J][P7O_LOOP],
                            env_om.xf[P7O_C][P7O_LOOP],
                        ];
                        p_null2_odds_from_omx_expectation_reuse(
                            &scratch.fwd_pmx,
                            &scratch.bck_pmx,
                            gm.abc_k,
                            &env_om.rfv,
                            njc_loop,
                            &mut scratch.null2,
                            &mut scratch.exp_m,
                            &mut scratch.exp_i,
                        );
                        has_simd_null2 = true;
                    }
                    if make_alignment {
                        // C overwrites Backward with posteriors, then Forward with OA.
                        unsafe {
                            crate::simd::optacc::posterior_decoding_in_place(
                                &scratch.fwd_pmx,
                                &mut scratch.bck_pmx,
                                env_om,
                            );
                        }
                        if !null2_is_done && null2_from_posteriors {
                            p_null2_odds_from_posteriors_reuse(
                                &scratch.bck_pmx,
                                gm.abc_k,
                                &env_om.rfv,
                                &mut scratch.null2,
                                &mut scratch.exp_m,
                                &mut scratch.exp_i,
                            );
                            has_simd_null2 = true;
                        }
                        unsafe {
                            simd_oasc = Some(crate::simd::optacc::optimal_accuracy_pmx(
                                env_om,
                                &scratch.bck_pmx,
                                &mut scratch.fwd_pmx,
                            ));
                            if make_alignment_display {
                                crate::simd::optacc::oa_trace_pmx_into(
                                    env_om,
                                    &scratch.bck_pmx,
                                    &scratch.fwd_pmx,
                                    &mut scratch.oa_trace,
                                );
                                has_simd_oa_trace = scratch.oa_trace.st.contains(&State::M);
                            } else {
                                simd_oa_coords = crate::simd::optacc::oa_trace_coords_pmx(
                                    env_om,
                                    &scratch.bck_pmx,
                                    &scratch.fwd_pmx,
                                );
                            }
                        }
                    }
                }
            } else {
                {
                    let scratch = &mut *simd_scratch;
                    scratch.fwd_pmx.resize_full(gm.m, env_len)?;
                    env_fwd_sc = unsafe {
                        crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                            dsq,
                            dsq_offset,
                            env_len,
                            env_om,
                            &mut scratch.fwd_pmx,
                            &mut scratch.fwd_dp,
                        )
                    };
                    #[cfg(all(
                        feature = "tracehash",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    trace_score_domain_forward_anchors_q1e5(
                        seq_len,
                        gm.m,
                        env_len,
                        ienv,
                        jenv,
                        null2_is_done,
                        &dsq[ienv..=jenv],
                        env_om,
                        &scratch.fwd_pmx,
                    );
                }
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        unreachable!();
    } else {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut gx = Gmx::new(gm.m, env_len);
            env_fwd_sc = g_forward_unchecked(sub_dsq, env_len, &env_generic.profile, &mut gx);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            simd_scratch.env_fwd_gmx.grow_to(gm.m, env_len);
            env_fwd_sc = g_forward_unchecked(
                sub_dsq,
                env_len,
                &env_generic.profile,
                &mut simd_scratch.env_fwd_gmx,
            );
        }
    }

    // Posterior decoding for PP annotation and null2. C HMMER fills n2sc[]
    // from these per-envelope posteriors for simple regions.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let has_simd_alignment = has_simd_oa_trace || simd_oa_coords.is_some();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let has_simd_alignment = false;
    if (make_alignment && !has_simd_alignment) || (!has_simd_null2 && !null2_is_done) {
        let env_gm = &env_generic.profile;
        simd_scratch.pp_gmx.grow_to(gm.m, env_len);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut gx_fwd = Gmx::new(gm.m, env_len);
            g_forward_unchecked(sub_dsq, env_len, env_gm, &mut gx_fwd);
            let mut gx_bck = Gmx::new(gm.m, env_len);
            g_backward_unchecked(sub_dsq, env_len, env_gm, &mut gx_bck);
            g_decoding_unchecked(env_gm, &gx_fwd, &gx_bck, &mut simd_scratch.pp_gmx);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            simd_scratch.env_fwd_gmx.grow_to(gm.m, env_len);
            g_forward_unchecked(sub_dsq, env_len, env_gm, &mut simd_scratch.env_fwd_gmx);
            simd_scratch.env_bck_gmx.grow_to(gm.m, env_len);
            g_backward_unchecked(sub_dsq, env_len, env_gm, &mut simd_scratch.env_bck_gmx);
            g_decoding_unchecked(
                env_gm,
                &simd_scratch.env_fwd_gmx,
                &simd_scratch.env_bck_gmx,
                &mut simd_scratch.pp_gmx,
            );
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let simd_null2_scratch = has_simd_null2.then_some(simd_scratch.null2.as_slice());
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let simd_null2_scratch: Option<&[f32]> = None;
    let mut dom_correction = 0.0_f32;
    if null2_is_done {
        if let Some(ref n2sc) = n2sc {
            for pos in ienv..=jenv {
                dom_correction += n2sc[pos];
            }
        }
    } else {
        if let Some(null2_arr) = simd_null2_scratch {
            add_null2_correction(
                null2_arr,
                abc,
                dsq,
                ienv,
                jenv,
                n2sc.as_deref_mut(),
                &mut dom_correction,
            );
        } else {
            let null2_arr = generic_null2::null2_by_expectation_unchecked(
                &env_generic.profile,
                &simd_scratch.pp_gmx,
                1,
                env_len,
            );
            add_null2_correction(&null2_arr, abc, dsq, ienv, jenv, n2sc, &mut dom_correction);
        }
    }

    let mut oasc = 0.0_f32;
    let ad = if make_alignment {
        let mut simd_ad: Option<AliDisplay> = None;
        let env_emission_odds =
            |k: usize, x: usize| env_om.and_then(|om| om.fwd_emission_odds(k, x));

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            if has_simd_oa_trace {
                oasc = simd_oasc.unwrap_or(0.0);
                let display_profile = envelope_profile.profile.as_ref().or(env_om);
                let display_odds = |k, x| display_profile.and_then(|om| om.fwd_emission_odds(k, x));
                simd_ad = crate::trace::alignment_display_from_optimized_trace(
                    &simd_scratch.oa_trace,
                    sub_dsq,
                    hmm,
                    abc,
                    &display_odds,
                )
                .map(|mut ad| {
                    ad.sqfrom += ienv - 1;
                    ad.sqto += ienv - 1;
                    AliDisplay {
                        model: ad.model,
                        mline: ad.mline,
                        aseq: ad.aseq,
                        hmmfrom: ad.hmmfrom,
                        hmmto: ad.hmmto,
                        sqfrom: ad.sqfrom,
                        sqto: ad.sqto,
                        ppline: ad.ppline,
                        rfline: ad.rfline,
                    }
                });
            } else if let Some((hmmfrom, hmmto, mut sqfrom, mut sqto)) = simd_oa_coords.take() {
                oasc = simd_oasc.unwrap_or(0.0);
                if sqfrom > 0 {
                    sqfrom += ienv - 1;
                }
                if sqto > 0 {
                    sqto += ienv - 1;
                }
                simd_ad = Some(AliDisplay {
                    model: String::new(),
                    mline: String::new(),
                    aseq: String::new(),
                    hmmfrom,
                    hmmto,
                    sqfrom,
                    sqto,
                    ppline: String::new(),
                    rfline: String::new(),
                });
            }
        }

        if has_simd_alignment {
            simd_ad
        } else {
            let env_generic = &**env_generic;
            let env_pp = &simd_scratch.pp_gmx;
            {
                simd_scratch.oa_gmx.grow_to_zeroed(gm.m, env_len);
                oasc = g_optimal_accuracy_with_deltas(
                    &env_generic.profile,
                    env_pp,
                    &mut simd_scratch.oa_gmx,
                    &env_generic.deltas,
                );
                let tr = g_oa_trace_unchecked(&env_generic.profile, env_pp, &simd_scratch.oa_gmx)?;
                if make_alignment_display {
                    crate::trace::alignment_display_with_pp_emission_odds(
                        &tr,
                        sub_dsq,
                        hmm,
                        abc,
                        Some(env_pp),
                        None,
                        Some(&env_emission_odds),
                    )
                    .map(|mut ad| {
                        ad.sqfrom += ienv - 1;
                        ad.sqto += ienv - 1;
                        AliDisplay {
                            model: ad.model,
                            mline: ad.mline,
                            aseq: ad.aseq,
                            hmmfrom: ad.hmmfrom,
                            hmmto: ad.hmmto,
                            sqfrom: ad.sqfrom,
                            sqto: ad.sqto,
                            ppline: ad.ppline,
                            rfline: ad.rfline,
                        }
                    })
                } else {
                    crate::trace::alignment_coords(&tr).map(
                        |(hmmfrom, hmmto, mut sqfrom, mut sqto)| {
                            if sqfrom > 0 {
                                sqfrom += ienv - 1;
                            }
                            if sqto > 0 {
                                sqto += ienv - 1;
                            }
                            AliDisplay {
                                model: String::new(),
                                mline: String::new(),
                                aseq: String::new(),
                                hmmfrom,
                                hmmto,
                                sqfrom,
                                sqto,
                                ppline: String::new(),
                                rfline: String::new(),
                            }
                        },
                    )
                }
            }
        }
    } else {
        None
    };

    let (iali, jali) = if let Some(ref a) = ad {
        (a.sqfrom as i64, a.sqto as i64)
    } else {
        (ienv as i64, jenv as i64)
    };

    // long_target envelope trim + second Forward pass for bias correction
    // (C p7_domaindef.c:2155-2216).
    //
    // If the envelope extends more than max_env_extra (=20) residues beyond
    // the alignment bounds on either side, trim it to fit and re-run Forward
    // on the trimmed region with the profile reparameterized against that
    // shorter region. This matches C's "truncate away random-match tail"
    // behavior for nhmmer.
    //
    // Then run Forward with the DEFAULT (non-reparameterized) profile to get
    // domcorrection, used for bias. Final envsc = min(reparam, default);
    // domcorrection (nats) = default - envsc.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (env_fwd_sc, dom_correction, env_len, ienv, jenv, dsq_offset, trim_rebuilt_ad) =
        if do_longtarget_length {
            if let Some(base_om) = env_om {
                const MAX_ENV_EXTRA: i64 = 20;
                let mut new_ienv = ienv;
                let mut new_jenv = jenv;
                let mut new_env_len = env_len;
                let mut new_dsq_offset = dsq_offset;
                let mut env_fwd_sc_current = env_fwd_sc;
                let mut trim_rebuilt_ad: Option<(crate::trace::AlignmentDisplay, f32)> = None;

                let envelope_extends =
                    (iali - ienv as i64) > MAX_ENV_EXTRA || (jenv as i64 - jali) > MAX_ENV_EXTRA;
                if envelope_extends {
                    let trimmed_ienv = ((iali - MAX_ENV_EXTRA).max(1) as usize).max(ienv);
                    let trimmed_jenv = ((jali + MAX_ENV_EXTRA).max(1) as usize).min(jenv);
                    if trimmed_jenv >= trimmed_ienv {
                        new_ienv = trimmed_ienv;
                        new_jenv = trimmed_jenv;
                        new_env_len = new_jenv - new_ienv + 1;
                        new_dsq_offset = new_ienv - 1;

                        // Reconfigure env_om for the trimmed region and re-run
                        // Forward (mirrors p7_domaindef.c:2168-2176).
                        let trim_om = if do_longtarget_reparam {
                            let local_bg =
                                long_target_local_bg(dsq, new_ienv, new_jenv, bg, abc, seq_len);
                            envelope_profile.reconfigure(
                                base_om,
                                new_env_len,
                                Some((bg, &local_bg, abc)),
                            )
                        } else {
                            envelope_profile.reconfigure(base_om, new_env_len, None)
                        };

                        // Match C p7_domaindef.c:2180-2200: after trim Forward, also
                        // re-run Backward, Decoding, OA, OATrace and REBUILD the
                        // AliDisplay. Without this, Rust keeps the pre-trim ad with
                        // stale hmmto/sqto that diverge from C by 1 residue.
                        let canonical_trim =
                            is_canonical_window(dsq, new_dsq_offset, new_env_len, trim_om.abc_k);
                        if make_alignment {
                            let scratch = &mut *simd_scratch;
                            scratch.fwd_pmx.resize_full(gm.m, new_env_len)?;
                            env_fwd_sc_current = unsafe {
                                if canonical_trim {
                                    crate::simd::fwd_filter::forward_parser_pmx_offset_direct(
                                        dsq,
                                        new_dsq_offset,
                                        new_env_len,
                                        trim_om,
                                        &mut scratch.fwd_pmx,
                                    )
                                } else {
                                    crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                                        dsq,
                                        new_dsq_offset,
                                        new_env_len,
                                        trim_om,
                                        &mut scratch.fwd_pmx,
                                        &mut scratch.fwd_dp,
                                    )
                                }
                            };
                            scratch.bck_pmx.resize_full(gm.m, new_env_len)?;
                            unsafe {
                                if canonical_trim {
                                    crate::simd::bck_filter::backward_parser_pmx_offset_direct(
                                        dsq,
                                        new_dsq_offset,
                                        new_env_len,
                                        trim_om,
                                        &mut scratch.bck_pmx,
                                        Some(&scratch.fwd_pmx.row_scale),
                                    );
                                } else {
                                    crate::simd::bck_filter::backward_parser_pmx_offset_with_scratch(
                                        dsq,
                                        new_dsq_offset,
                                        new_env_len,
                                        trim_om,
                                        env_fwd_sc_current,
                                        &mut scratch.bck_pmx,
                                        Some(&scratch.fwd_pmx.row_scale),
                                        &mut scratch.bck_prev,
                                        &mut scratch.bck_cur,
                                    );
                                }
                            }
                            unsafe {
                                crate::simd::optacc::posterior_decoding_in_place(
                                    &scratch.fwd_pmx,
                                    &mut scratch.bck_pmx,
                                    trim_om,
                                );
                            }
                            let trim_oasc = unsafe {
                                crate::simd::optacc::optimal_accuracy_pmx(
                                    trim_om,
                                    &scratch.bck_pmx,
                                    &mut scratch.fwd_pmx,
                                )
                            };
                            unsafe {
                                crate::simd::optacc::oa_trace_pmx_into(
                                    trim_om,
                                    &scratch.bck_pmx,
                                    &scratch.fwd_pmx,
                                    &mut scratch.oa_trace,
                                );
                            }
                            let trim_sub_dsq = &dsq[new_dsq_offset..=new_jenv + 1];
                            let trim_emission_odds =
                                |k: usize, x: usize| trim_om.fwd_emission_odds(k, x);
                            if let Some(new_ad) =
                                crate::trace::alignment_display_from_optimized_trace(
                                    &scratch.oa_trace,
                                    trim_sub_dsq,
                                    hmm,
                                    abc,
                                    &trim_emission_odds,
                                )
                            {
                                trim_rebuilt_ad = Some((new_ad, trim_oasc));
                            }
                        } else {
                            let scratch = &mut *simd_scratch;
                            scratch.fwd_pmx.resize_full(gm.m, new_env_len)?;
                            env_fwd_sc_current = unsafe {
                                if canonical_trim {
                                    crate::simd::fwd_filter::forward_parser_pmx_offset_direct(
                                        dsq,
                                        new_dsq_offset,
                                        new_env_len,
                                        trim_om,
                                        &mut scratch.fwd_pmx,
                                    )
                                } else {
                                    crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                                        dsq,
                                        new_dsq_offset,
                                        new_env_len,
                                        trim_om,
                                        &mut scratch.fwd_pmx,
                                        &mut scratch.fwd_dp,
                                    )
                                }
                            };
                        }
                    }
                }

                let (envsc_min, lt_domcorrection) = if do_longtarget_reparam {
                    // Default-model Forward on the (possibly trimmed) region.
                    let default_om = envelope_profile.restore(base_om, new_env_len, bg, abc);
                    let default_fwd_sc = {
                        let scratch = &mut *simd_scratch;
                        scratch.fwd_pmx.resize_full(gm.m, new_env_len)?;
                        let canonical_default =
                            is_canonical_window(dsq, new_dsq_offset, new_env_len, default_om.abc_k);
                        unsafe {
                            if canonical_default {
                                crate::simd::fwd_filter::forward_parser_pmx_offset_direct(
                                    dsq,
                                    new_dsq_offset,
                                    new_env_len,
                                    default_om,
                                    &mut scratch.fwd_pmx,
                                )
                            } else {
                                crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                                    dsq,
                                    new_dsq_offset,
                                    new_env_len,
                                    default_om,
                                    &mut scratch.fwd_pmx,
                                    &mut scratch.fwd_dp,
                                )
                            }
                        }
                    };
                    let envsc_min = env_fwd_sc_current.min(default_fwd_sc);
                    (envsc_min, default_fwd_sc - envsc_min)
                } else {
                    (env_fwd_sc_current, 0.0)
                };
                (
                    envsc_min,
                    lt_domcorrection,
                    new_env_len,
                    new_ienv,
                    new_jenv,
                    new_dsq_offset,
                    trim_rebuilt_ad,
                )
            } else {
                (
                    env_fwd_sc,
                    dom_correction,
                    env_len,
                    ienv,
                    jenv,
                    dsq_offset,
                    None,
                )
            }
        } else {
            (
                env_fwd_sc,
                dom_correction,
                env_len,
                ienv,
                jenv,
                dsq_offset,
                None,
            )
        };
    // If trim rebuilt the ad, replace ad/iali/jali/oasc with post-trim values.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (ad, iali, jali, oasc) = if let Some((new_ad, new_oasc)) = trim_rebuilt_ad {
        // new_ad.sqfrom/sqto are 1-based in the trim sub_dsq. Convert to
        // absolute coords via the (post-trim) dsq_offset.
        let abs_sqfrom = new_ad.sqfrom + dsq_offset;
        let abs_sqto = new_ad.sqto + dsq_offset;
        let new_iali = abs_sqfrom as i64;
        let new_jali = abs_sqto as i64;
        let new_ad_abs = AliDisplay {
            model: new_ad.model,
            mline: new_ad.mline,
            aseq: new_ad.aseq,
            hmmfrom: new_ad.hmmfrom,
            hmmto: new_ad.hmmto,
            sqfrom: abs_sqfrom,
            sqto: abs_sqto,
            ppline: new_ad.ppline,
            rfline: new_ad.rfline,
        };
        (Some(new_ad_abs), new_iali, new_jali, new_oasc)
    } else {
        (ad, iali, jali, oasc)
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (env_fwd_sc, dom_correction) = (env_fwd_sc, dom_correction);

    // Omega-weighted null2 bias.
    let omega = bg.omega;
    let dom_bias = crate::logsum::p7_flogsum(0.0, c_log_f64(omega as f64) as f32 + dom_correction);

    // Domain bitscore:
    // * long_target: use C nhmmer's post-Viterbi long-target rescaling
    //   (hmmer/src/p7_pipeline.c:1390-1420). Shift entry/exit costs from env_len
    //   to max_length, adjust extension term, then bits = (bitscore - nullsc)/log(2).
    //   The dom_bias is NOT subtracted here; it's reported separately as dom.dombias.
    // * otherwise: hmmsearch-style formula (matches C rescore_isolated_domain).
    let dom_bitscore = if long_target {
        // Mirror C p7_pli_postViterbi_LongTarget (hmmer/src/p7_pipeline.c:1382-1416)
        // exactly. Keep the inner ratios in f32 where C uses `(float)` casts,
        // then promote to f64 for log and the running bitscore accumulator.
        // C's ints, held in i64 so `+ 2` cannot overflow for a target or
        // a model MAXL near i32::MAX; every value is the same for others.
        let env_len_i = env_len as i32 as i64;
        // C uses the raw `dom->jali - dom->iali + 1` (p7_pipeline.c:1383), with
        // no clamp; its `if (ali_len < 8) continue` guard (p7_pipeline.c:1387)
        // ensures ali_len >= 8 by the time it reaches this rescaling.
        let ali_len_i = (jali - iali + 1) as i32 as i64;
        let max_length_i = if hmm.max_length > 0 {
            hmm.max_length as i64
        } else {
            env_len_i
        };
        let mut bitscore = env_fwd_sc as f64;
        // (1) entrance/exit costs: env_len → max_length.
        // C: `2 * log(2. / (env_len+2))` — `2.` is double, (env_len+2) is int →
        // division yields double.
        bitscore -= 2.0 * c_log_f64(2.0_f64 / (env_len_i + 2) as f64);
        bitscore += 2.0 * c_log_f64(2.0_f64 / (max_length_i + 2) as f64);
        // (2) extension cost: replace env-bounds extension with max-bounds one.
        // C: `log((float)env_len / (env_len+2))` — ratio computed in f32, then
        // promoted to f64 for log. Multiplier `(env_len-ali_len)` is int.
        let env_ratio = (env_len_i as f32) / ((env_len_i + 2) as f32);
        bitscore -= (env_len_i - ali_len_i) as f64 * c_log_f64(env_ratio as f64);
        let max_len_or_env_i = max_length_i.max(env_len_i);
        // C: `log((float)om->max_length / (float)(om->max_length+2))`.
        let max_ratio = (max_length_i as f32) / ((max_length_i + 2) as f32);
        bitscore += (max_len_or_env_i - ali_len_i) as f64 * c_log_f64(max_ratio as f64);
        // Null score at max(max_length, env_len).
        let nsc_length = max_len_or_env_i as usize;
        let mut bg_local = bg.clone();
        bg_local.set_length(nsc_length);
        let nullsc = bg_local.null_one(nsc_length) as f64;
        ((bitscore - nullsc) / ESL_CONST_LOG2) as f32
    } else {
        // C p7_pipeline.c computes:
        //   bitscore = envsc + (sq->n-Ld) * log((float)sq->n / (float)(sq->n+3))
        // The ratio is rounded to float before log(), but log() itself is the
        // double-precision libc call. Preserve that ordering here.
        let ratio = (l as f32) / ((l + 3) as f32);
        let length_correction = (l - env_len) as f64 * c_log_f64(ratio as f64);
        let bitscore = (env_fwd_sc as f64 + length_correction) as f32;
        ((bitscore - (null_sc + dom_bias)) as f64 / ESL_CONST_LOG2) as f32
    };
    let tau = gm.evparam[crate::hmm::P7_FTAU] as f64;
    let lambda = gm.evparam[crate::hmm::P7_FLAMBDA] as f64;
    let dom_lnp = crate::stats::exponential::logsurv(dom_bitscore as f64, tau, lambda);

    // C p7_pipeline.c:1455 sets `hit->dcl[0].dombias = dom_bias` where
    // dom_bias = dom->domcorrection (raw nats). For the hmmsearch path the
    // existing convention is to store dombias in bits. Keep both paths
    // consistent by storing in bits.
    let domain_dombias = if long_target {
        dom_correction * (ESL_CONST_LOG2R as f32)
    } else {
        dom_bias * (ESL_CONST_LOG2R as f32)
    };
    let domain = Domain {
        iali,
        jali,
        ienv: ienv as i64,
        jenv: jenv as i64,
        bitscore: dom_bitscore,
        lnp: dom_lnp,
        // C prints dombias unclamped (p7_tophits.c:1680/1764), so keep the raw
        // (possibly slightly negative) value rather than flooring at 0.0.
        dombias: domain_dombias,
        oasc,
        envsc: env_fwd_sc,
        domcorrection: dom_correction,
        is_reported: false,
        is_included: false,
        ad,
    };

    #[cfg(feature = "tracehash")]
    {
        let inputs = |th: &mut tracehash::Call| {
            th.input_usize(seq_len);
            th.input_usize(gm.m);
            th.input_usize(env_len);
            th.input_usize(ienv);
            th.input_usize(jenv);
            th.input_bool(null2_is_done);
            th.input_bytes(&dsq[ienv..=jenv]);
        };

        let mut th = tracehash::th_call!("score_domain_forward");
        inputs(&mut th);
        th.output_f32(domain.envsc);
        th.output_f32_quant(domain.envsc, 1.0e-5);
        th.finish();

        let mut th = tracehash::th_call!("score_domain_null2");
        inputs(&mut th);
        th.output_f32(domain.domcorrection);
        th.output_f32_quant(domain.domcorrection, 1.0e-5);
        th.finish();

        let mut th = tracehash::th_call!("score_domain_oa");
        inputs(&mut th);
        th.output_f32(domain.oasc);
        th.output_f32_quant(domain.oasc, 1.0e-5);
        th.output_i64(domain.iali);
        th.output_i64(domain.jali);
        th.finish();
    }

    Ok(domain)
}

/// tracehash: top-level summary of one `define_domains` call (counts and
/// expected-domain / bias values).
#[cfg(feature = "tracehash")]
fn trace_define_domains_summary(
    l: usize,
    m: usize,
    domains_len: usize,
    nexpected: f32,
    seq_bias: f32,
    stats: DomainDefinitionStats,
) {
    let mut th = tracehash::th_call!("define_domains_summary");
    th.input_usize(l);
    th.input_usize(m);
    th.output_u64(domains_len as u64);
    th.output_f32(nexpected);
    th.output_f32(seq_bias);
    th.output_u64(stats.nregions as u64);
    th.output_u64(stats.nclustered as u64);
    th.output_u64(stats.noverlaps as u64);
    th.output_u64(stats.nenvelopes as u64);
    th.finish();
}

/// Define domains in a sequence using posterior probability heuristics.
/// Port of C `p7_domaindef_ByPosteriorHeuristics()` in `p7_domaindef.c`.
///
/// Pipeline:
///   1. Domain decoding produces per-position btot/etot/mocc arrays
///      (SIMD `p_domain_decoding_reuse` when available; generic
///      `domain_decoding` otherwise).
///   2. Region detection via `find_domain_regions` with `RT1`/`RT2`.
///   3. For each region, `is_multidomain_region` (threshold `RT3`)
///      decides between a direct single-envelope rescore and a
///      stochastic-traceback clustering pass (`NSAMPLES` samples,
///      `spensemble::cluster`).
///   4. Each envelope is scored and aligned via `score_domain_envelope`.
///
/// Caller may supply a pre-computed Forward parser matrix and score in
/// `fwd_pmx_input`/`fwd_sc_input`; otherwise they are recomputed. The
/// `long_target` flag enables the nhmmer-specific code paths inside
/// envelope rescoring. `seed` initializes the stochastic-trace RNG for
/// reproducibility. FM-index searches can share their seeding RNG with
/// stochastic tracing, mirroring the state carried between C FM blocks.
///
/// Returns `(domains, nexpected, seq_bias_simple_nats,
/// seq_bias_pipeline_nats, stats)`; the two seq-bias values use the
/// C-equivalent sequential sum and Easel's Kahan-compensated sum
/// respectively.
#[allow(clippy::too_many_arguments)]
pub(crate) fn define_domains(
    dsq: &[Dsq],
    l: usize,
    gm: &Profile,
    om: Option<&mut crate::simd::oprofile::OProfile>,
    fwd_pmx_input: Option<&crate::simd::probmx::ProbMx>,
    fwd_sc_input: Option<f32>,
    hmm: &Hmm,
    bg: &Bg,
    null_sc: f32,
    seed: u32,
    mut fm_rng: Option<&mut MersenneTwister>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    simd_scratch: &mut DomainSimdScratch,
    make_alignment: bool,
    make_alignment_display: bool,
    long_target: bool,
    do_null2: bool,
) -> HmmerResult<(Vec<Domain>, f32, f32, f32, DomainDefinitionStats)> {
    let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let mut simd_scratch_storage = DomainSimdScratch::new();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let simd_scratch = &mut simd_scratch_storage;

    // Phase 1: Domain decoding (btot/etot/mocc) — SIMD when available
    let (mut btot, mut etot, mut mocc);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let use_simd = crate::simd::sse::available();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let use_simd = false;
    if use_simd {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            use crate::simd::oprofile::*;
            use crate::simd::probmx::p_domain_decoding_reuse;

            let om_storage;
            let om = if let Some(om) = om.as_deref() {
                om
            } else {
                om_storage = OProfile::convert_unchecked(gm);
                &om_storage
            };
            let mut fwd_pmx_storage = None;
            let (fwd_pmx_ref, fwd_sc) =
                if let (Some(fwd_pmx), Some(fwd_sc)) = (fwd_pmx_input, fwd_sc_input) {
                    (fwd_pmx, fwd_sc)
                } else {
                    let mut fwd_pmx = crate::simd::probmx::ProbMx::new(l)?;
                    let fwd_sc = unsafe {
                        crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                            dsq,
                            0,
                            l,
                            om,
                            &mut fwd_pmx,
                            &mut simd_scratch.fwd_dp,
                        )
                    };
                    let fwd_pmx_ref = fwd_pmx_storage.insert(fwd_pmx);
                    (&*fwd_pmx_ref, fwd_sc)
                };
            simd_scratch.bck_pmx.resize_parser(l)?;
            let bck_pmx = &mut simd_scratch.bck_pmx;
            unsafe {
                crate::simd::bck_filter::backward_parser_pmx_offset_with_scratch(
                    dsq,
                    0,
                    l,
                    om,
                    fwd_sc,
                    bck_pmx,
                    Some(&fwd_pmx_ref.row_scale),
                    &mut simd_scratch.bck_prev,
                    &mut simd_scratch.bck_cur,
                );
            };
            #[cfg(feature = "tracehash")]
            {
                trace_pmx_forward_specials_summary(dsq, l, gm.m, fwd_pmx_ref);
                trace_pmx_forward_states_summary(dsq, l, gm.m, fwd_pmx_ref);
                trace_pmx_forward_scales_summary(dsq, l, gm.m, fwd_pmx_ref);
                trace_pmx_forward_states_q1e5_summary(dsq, l, gm.m, fwd_pmx_ref);
                trace_pmx_forward_anchor_q1e5("row0", dsq, l, gm.m, 0, fwd_pmx_ref);
                if l >= 1 {
                    trace_pmx_forward_anchor_q1e5("row1", dsq, l, gm.m, 1, fwd_pmx_ref);
                }
                if l >= 2 {
                    trace_pmx_forward_anchor_q1e5("row2", dsq, l, gm.m, 2, fwd_pmx_ref);
                }
                if l >= 4 {
                    trace_pmx_forward_anchor_q1e5("row4", dsq, l, gm.m, 4, fwd_pmx_ref);
                }
                if l >= 8 {
                    trace_pmx_forward_anchor_q1e5("row8", dsq, l, gm.m, 8, fwd_pmx_ref);
                }
                if l >= 16 {
                    trace_pmx_forward_anchor_q1e5("row16", dsq, l, gm.m, 16, fwd_pmx_ref);
                }
                if l >= 17 {
                    trace_pmx_forward_anchor_q1e5("row17", dsq, l, gm.m, 17, fwd_pmx_ref);
                    trace_pmx_forward_row_parts_q1e5(17, dsq, l, gm.m, fwd_pmx_ref);
                }
                if l >= 18 {
                    trace_pmx_forward_anchor_q1e5("row18", dsq, l, gm.m, 18, fwd_pmx_ref);
                }
                if l >= 19 {
                    trace_pmx_forward_anchor_q1e5("row19", dsq, l, gm.m, 19, fwd_pmx_ref);
                    trace_pmx_forward_row_parts_q1e5(19, dsq, l, gm.m, fwd_pmx_ref);
                }
                if l >= 20 {
                    trace_pmx_forward_anchor_q1e5("row20", dsq, l, gm.m, 20, fwd_pmx_ref);
                }
                if l >= 24 {
                    trace_pmx_forward_anchor_q1e5("row24", dsq, l, gm.m, 24, fwd_pmx_ref);
                }
                if l >= 28 {
                    trace_pmx_forward_anchor_q1e5("row28", dsq, l, gm.m, 28, fwd_pmx_ref);
                }
                if l >= 32 {
                    trace_pmx_forward_anchor_q1e5("row32", dsq, l, gm.m, 32, fwd_pmx_ref);
                }
                if l >= 64 {
                    trace_pmx_forward_anchor_q1e5("row64", dsq, l, gm.m, 64, fwd_pmx_ref);
                }
                if l >= 128 {
                    trace_pmx_forward_anchor_q1e5("row128", dsq, l, gm.m, 128, fwd_pmx_ref);
                }
                if let Some(pos) = first_forward_scale_row(l, fwd_pmx_ref) {
                    trace_pmx_forward_anchor_q1e5("first_scale", dsq, l, gm.m, pos, fwd_pmx_ref);
                }
                trace_pmx_forward_anchor_q1e5("rowl", dsq, l, gm.m, l, fwd_pmx_ref);
                trace_pmx_forward_scale_events_summary(dsq, l, gm.m, fwd_pmx_ref);
                trace_pmx_backward_specials_summary(dsq, l, gm.m, bck_pmx);
                trace_pmx_backward_states_summary(dsq, l, gm.m, bck_pmx);
                trace_pmx_backward_scales_summary(dsq, l, gm.m, bck_pmx);
                trace_pmx_backward_states_q1e5_summary(dsq, l, gm.m, bck_pmx);
                trace_pmx_backward_anchor_q1e5("row0", dsq, l, gm.m, 0, bck_pmx);
                trace_pmx_backward_row_parts_q1e5(0, dsq, l, gm.m, bck_pmx);
                if l >= 1 {
                    trace_pmx_backward_anchor_q1e5("row1", dsq, l, gm.m, 1, bck_pmx);
                    trace_pmx_backward_row_parts_q1e5(1, dsq, l, gm.m, bck_pmx);
                }
                if l >= 2 {
                    trace_pmx_backward_anchor_q1e5("row2", dsq, l, gm.m, 2, bck_pmx);
                }
                if l >= 4 {
                    trace_pmx_backward_anchor_q1e5("row4", dsq, l, gm.m, 4, bck_pmx);
                }
                if l >= 8 {
                    trace_pmx_backward_anchor_q1e5("row8", dsq, l, gm.m, 8, bck_pmx);
                }
                if l >= 16 {
                    trace_pmx_backward_anchor_q1e5("row16", dsq, l, gm.m, 16, bck_pmx);
                }
                if l >= 32 {
                    trace_pmx_backward_anchor_q1e5("row32", dsq, l, gm.m, 32, bck_pmx);
                }
                if l >= 64 {
                    trace_pmx_backward_anchor_q1e5("row64", dsq, l, gm.m, 64, bck_pmx);
                }
                if l >= 128 {
                    trace_pmx_backward_anchor_q1e5("row128", dsq, l, gm.m, 128, bck_pmx);
                }
                if let Some(pos) = first_forward_scale_row(l, fwd_pmx_ref) {
                    trace_pmx_backward_anchor_q1e5("first_scale", dsq, l, gm.m, pos, bck_pmx);
                }
                trace_pmx_backward_anchor_q1e5("rowl", dsq, l, gm.m, l, bck_pmx);
            }
            let njc_loop = [
                om.xf[P7O_N][P7O_LOOP],
                om.xf[P7O_J][P7O_LOOP],
                om.xf[P7O_C][P7O_LOOP],
            ];
            btot = std::mem::take(&mut simd_scratch.btot);
            etot = std::mem::take(&mut simd_scratch.etot);
            mocc = std::mem::take(&mut simd_scratch.mocc);
            p_domain_decoding_reuse(
                fwd_pmx_ref,
                bck_pmx,
                gm.m,
                l,
                njc_loop,
                &mut btot,
                &mut etot,
                &mut mocc,
            );
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        unreachable!();
    } else {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut gx_fwd = Gmx::new(gm.m, l);
            g_forward_unchecked(dsq, l, gm, &mut gx_fwd);
            let mut gx_bck = Gmx::new(gm.m, l);
            g_backward_unchecked(dsq, l, gm, &mut gx_bck);
            let r = domain_decoding(gm, &gx_fwd, &gx_bck);
            btot = r.0;
            etot = r.1;
            mocc = r.2;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            simd_scratch.fwd_gmx.grow_to(gm.m, l);
            g_forward_unchecked(dsq, l, gm, &mut simd_scratch.fwd_gmx);
            simd_scratch.bck_gmx.grow_to(gm.m, l);
            g_backward_unchecked(dsq, l, gm, &mut simd_scratch.bck_gmx);
            let r = domain_decoding(gm, &simd_scratch.fwd_gmx, &simd_scratch.bck_gmx);
            btot = r.0;
            etot = r.1;
            mocc = r.2;
        }
    }

    #[cfg(feature = "tracehash")]
    trace_domain_decoding_summary(dsq, l, gm.m, &btot, &etot, &mocc);

    let nexpected = btot[l];

    // Region detection using C's state machine
    let regions = find_domain_regions(&btot, &etot, &mocc, l);
    let region_multi: Vec<bool> = regions
        .iter()
        .map(|&(ri, rj)| is_multidomain_region(&btot, &etot, ri, rj))
        .collect();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if use_simd {
        simd_scratch.btot = btot;
        simd_scratch.etot = etot;
        simd_scratch.mocc = mocc;
    }
    let mut stats = DomainDefinitionStats {
        nregions: regions.len(),
        ..Default::default()
    };
    let abc = Alphabet::new(hmm.abc_type)?;
    if regions.is_empty() {
        // The region state machine never triggered, so no domain was created.
        #[cfg(feature = "tracehash")]
        trace_define_domains_summary(l, gm.m, 0, nexpected, 0.0, stats);
        return Ok((Vec::new(), nexpected, 0.0, 0.0, stats));
    }

    let mut n2sc = vec![0.0_f32; l + 1];
    // The usual SIMD envelope path never reads the generic unilocal profile.
    let env_generic = LazyCell::new(|| {
        let mut profile = gm.clone();
        reconfig_unihit(&mut profile, l as i32);
        let deltas = OptAccTDelta::from_profile(&profile);
        GenericEnvelopeProfile { profile, deltas }
    });
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (env_om_storage, unihit_om);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (env_om, region_base_om) = match om {
        Some(om) if use_simd && !long_target => {
            // Only special transitions and length settings change for a protein envelope.
            unihit_om = UnihitEnvelopeProfile::new(om, l as i32);
            let om = unihit_om.profile();
            // ReconfigMultihit overwrites all special settings changed by ReconfigUnihit.
            (Some(om), Some(om))
        }
        Some(om) if use_simd => {
            let mut profile = om.clone();
            profile.reconfig_unihit(l as i32);
            env_om_storage = profile;
            (Some(&env_om_storage), Some(&*om))
        }
        None if use_simd => {
            env_om_storage = OProfile::convert_unchecked(&env_generic.profile);
            (Some(&env_om_storage), None)
        }
        _ => (None, None),
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let env_om = None;

    let mut domains = Vec::new();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let mut envelope_profile = EnvelopeProfileScratch {
        mask: hmm.mm.as_deref().filter(|mask| mask.contains(&b'm')),
        ..Default::default()
    };
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let mut region_om_storage = None;
    let mut region_gm_storage = None;

    for (region_idx, (&(ri, rj), &is_multi)) in regions.iter().zip(region_multi.iter()).enumerate()
    {
        #[cfg(feature = "tracehash")]
        trace_domain_region(l, gm.m, region_idx, ri, rj, is_multi);
        #[cfg(not(feature = "tracehash"))]
        let _ = region_idx;
        if is_multi {
            stats.nclustered += 1;
            // Multi-domain region: resolve by stochastic traceback clustering
            // Run Forward on the region in multihit mode
            let region_len = rj - ri + 1;

            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let region_trace_om = if let Some(om) = region_base_om {
                let region_om = &*region_om_storage.get_or_insert_with(|| {
                    let mut region_om = om.clone();
                    region_om.reconfig_multihit(l as i32);
                    region_om
                });
                // Envelope rescoring can overwrite this matrix once sampling is done.
                simd_scratch.fwd_pmx.resize_full(gm.m, region_len)?;
                unsafe {
                    crate::simd::fwd_filter::forward_parser_pmx_offset_with_scratch(
                        dsq,
                        ri - 1,
                        region_len,
                        region_om,
                        &mut simd_scratch.fwd_pmx,
                        &mut simd_scratch.fwd_dp,
                    );
                }
                #[cfg(feature = "tracehash")]
                trace_region_forward_summary(
                    dsq,
                    l,
                    gm.m,
                    ri,
                    rj,
                    region_om,
                    &simd_scratch.fwd_pmx,
                );
                Some(region_om)
            } else {
                None
            };
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let has_simd_region = region_trace_om.is_some();
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let has_simd_region = false;
            let region_gm = if has_simd_region {
                gm
            } else {
                &*region_gm_storage.get_or_insert_with(|| {
                    let mut region_gm = gm.clone();
                    reconfig_multihit(&mut region_gm, l as i32);
                    region_gm
                })
            };
            let sub_dsq = &dsq[ri - 1..=rj + 1];
            let mut region_fwd_storage: Option<Gmx> = None;

            let mut local_rng;
            let rng = if let Some(rng) = fm_rng.as_deref_mut() {
                if seed != 0 {
                    *rng = MersenneTwister::new(seed);
                }
                rng
            } else {
                local_rng = MersenneTwister::new(seed);
                &mut local_rng
            };
            let mut segments = Vec::new();
            let mut trace_domains = Vec::new();
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let mut trace_pmx_scratch = Trace::new();
            for value in n2sc.iter_mut().take(rj + 1).skip(ri) {
                *value = 0.0;
            }

            for trace_idx in 0..NSAMPLES {
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                let tr_storage;
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                let tr = if let Some(region_om) = region_trace_om {
                    crate::dp::generic_stotrace::stochastic_trace_pmx_into(
                        rng,
                        region_len,
                        region_om,
                        &simd_scratch.fwd_pmx,
                        &mut trace_pmx_scratch,
                    );
                    &trace_pmx_scratch
                } else {
                    let region_fwd: &Gmx = region_fwd_storage.get_or_insert_with(|| {
                        let mut region_fwd = Gmx::new(gm.m, region_len);
                        g_forward_unchecked(sub_dsq, region_len, region_gm, &mut region_fwd);
                        region_fwd
                    });
                    tr_storage =
                        g_stochastic_trace(rng, sub_dsq, region_len, region_gm, region_fwd);
                    &tr_storage
                };
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let tr_storage;
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let tr = {
                    let region_fwd: &Gmx = region_fwd_storage.get_or_insert_with(|| {
                        let mut region_fwd = Gmx::new(gm.m, region_len);
                        g_forward_unchecked(sub_dsq, region_len, region_gm, &mut region_fwd);
                        region_fwd
                    });
                    tr_storage =
                        g_stochastic_trace(rng, sub_dsq, region_len, region_gm, region_fwd);
                    &tr_storage
                };
                let mut in_domain = false;
                let mut seg_i = 0;
                let mut seg_k = 0;
                let mut seg_j = 0;
                let mut seg_m = 0;
                let mut zstart = 0usize;
                trace_domains.clear();

                for z in 0..tr.n {
                    match tr.st[z] {
                        State::B => {
                            in_domain = true;
                            seg_i = 0;
                            seg_k = 0;
                            zstart = z;
                        }
                        State::M if in_domain => {
                            if seg_i == 0 {
                                seg_i = tr.i[z];
                                seg_k = tr.k[z];
                            }
                            seg_j = tr.i[z];
                            seg_m = tr.k[z];
                        }
                        State::E if in_domain => {
                            if seg_i > 0 && seg_j > 0 {
                                let global_i = seg_i + ri - 1;
                                let global_j = seg_j + ri - 1;
                                segments.push(SegmentPair {
                                    i: global_i,
                                    j: global_j,
                                    k: seg_k,
                                    m: seg_m,
                                    trace_idx,
                                });
                                trace_domains.push((seg_i, seg_j, zstart, z));
                            }
                            in_domain = false;
                        }
                        _ => {}
                    }
                }

                let mut pos = 1usize;
                for (domain_idx, &(sqfrom, sqto, tfrom, tto)) in trace_domains.iter().enumerate() {
                    #[cfg(feature = "tracehash")]
                    trace_region_null2_segment(
                        gm.m, ri, rj, trace_idx, domain_idx, sqfrom, sqto, tfrom, tto, tr,
                    );
                    #[cfg(not(feature = "tracehash"))]
                    let _ = domain_idx;
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    let null2 = {
                        if let Some(region_om) = region_trace_om {
                            null2_by_trace_optimized(
                                region_om,
                                tr,
                                tfrom,
                                tto,
                                &mut simd_scratch.exp_m,
                                &mut simd_scratch.null2,
                            );
                        } else {
                            simd_scratch.null2 =
                                generic_null2::null2_by_trace_unchecked(region_gm, tr, tfrom, tto);
                        }
                        &simd_scratch.null2
                    };
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    let null2 = &generic_null2::null2_by_trace_unchecked(region_gm, tr, tfrom, tto);
                    while pos <= sqfrom && pos <= region_len {
                        n2sc[ri + pos - 1] += 1.0;
                        pos += 1;
                    }
                    while pos <= sqto && pos <= region_len {
                        let x = dsq[ri + pos - 1] as usize;
                        n2sc[ri + pos - 1] += null2_ratio_for_code(null2, &abc, x);
                        pos += 1;
                    }
                }
                while pos <= region_len {
                    n2sc[ri + pos - 1] += 1.0;
                    pos += 1;
                }
            }

            for value in n2sc.iter_mut().take(rj + 1).skip(ri) {
                *value = c_logf_to_f32(*value / NSAMPLES as f32);
            }

            if !segments.is_empty() {
                let params = ClusterParams::default();
                let envelopes = spensemble::cluster(&segments, NSAMPLES, &params);
                #[cfg(feature = "tracehash")]
                trace_domain_cluster_summary(l, gm.m, ri, rj, segments.len(), envelopes.len());
                let mut last_jenv = 0usize;
                for (env_idx, env) in envelopes.iter().enumerate() {
                    let ienv = env.ienv.max(1).min(l);
                    let jenv = env.jenv.max(1).min(l);
                    if jenv >= ienv {
                        #[cfg(feature = "tracehash")]
                        trace_domain_envelope_candidate(l, gm.m, ri, rj, env_idx, ienv, jenv, true);
                        #[cfg(not(feature = "tracehash"))]
                        let _ = env_idx;
                        if ienv <= last_jenv {
                            stats.noverlaps += 1;
                        }
                        stats.nenvelopes += 1;
                        domains.push(score_domain_envelope(
                            dsq,
                            l,
                            gm,
                            &env_generic,
                            env_om,
                            hmm,
                            ienv,
                            jenv,
                            null_sc,
                            bg,
                            &abc,
                            Some(&mut n2sc),
                            true,
                            &mut *simd_scratch,
                            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                            &mut envelope_profile,
                            make_alignment,
                            make_alignment_display,
                            long_target,
                            do_null2,
                        )?);
                        last_jenv = jenv;
                    }
                }
            } else {
                // Clustering failed — treat as single domain
                #[cfg(feature = "tracehash")]
                trace_domain_cluster_summary(l, gm.m, ri, rj, 0, 1);
                #[cfg(feature = "tracehash")]
                trace_domain_envelope_candidate(l, gm.m, ri, rj, 0, ri, rj, true);
                stats.nenvelopes += 1;
                domains.push(score_domain_envelope(
                    dsq,
                    l,
                    gm,
                    &env_generic,
                    env_om,
                    hmm,
                    ri,
                    rj,
                    null_sc,
                    bg,
                    &abc,
                    Some(&mut n2sc),
                    false,
                    &mut *simd_scratch,
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    &mut envelope_profile,
                    make_alignment,
                    make_alignment_display,
                    long_target,
                    do_null2,
                )?);
            }
        } else {
            // Single-domain region: the region IS the envelope
            #[cfg(feature = "tracehash")]
            trace_domain_envelope_candidate(l, gm.m, ri, rj, 0, ri, rj, false);
            stats.nenvelopes += 1;
            domains.push(score_domain_envelope(
                dsq,
                l,
                gm,
                &env_generic,
                env_om,
                hmm,
                ri,
                rj,
                null_sc,
                bg,
                &abc,
                Some(&mut n2sc),
                false,
                &mut *simd_scratch,
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                &mut envelope_profile,
                make_alignment,
                make_alignment_display,
                long_target,
                do_null2,
            )?);
        }
    }

    // Sort domains by envelope start position
    domains.sort_by_key(|d| d.ienv);

    let seq_bias = c_fsum(&n2sc);
    let seq_bias_fsum = esl_vec_fsum(&n2sc);
    #[cfg(feature = "tracehash")]
    trace_define_domains_summary(l, gm.m, domains.len(), nexpected, seq_bias, stats);
    Ok((domains, nexpected, seq_bias, seq_bias_fsum, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn unihit_envelope_profile_restores_full_target_configuration() {
        let hmm = crate::hmmfile::read_first_hmm_file_auto(std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);
        let mut gm = Profile::new(hmm.m, &abc);
        crate::profile::profile_config(&hmm, &bg, &mut gm, 23, crate::profile::P7_LOCAL).unwrap();
        let mut om = OProfile::convert(&gm).unwrap();
        // The byte filter and the remaining kernels can be configured independently.
        om.reconfig_msv_length(17);
        let original = (om.xf, om.xw, om.nj, om.l, om.tjb_b);
        {
            let guard = UnihitEnvelopeProfile::new(&mut om, 31);
            assert_eq!(guard.profile().nj, 0.0);
            assert_eq!(guard.profile().l, 31);
        }
        assert_eq!((om.xf, om.xw, om.nj, om.l, om.tjb_b), original);
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn trace_null2_reuses_and_reinitializes_buffers() {
        let hmm = crate::hmmfile::read_first_hmm_file_auto(std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap();
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let bg = Bg::new(&abc);
        let mut gm = Profile::new(hmm.m, &abc);
        crate::profile::profile_config(&hmm, &bg, &mut gm, 10, crate::profile::P7_LOCAL).unwrap();
        let om = crate::simd::oprofile::OProfile::convert(&gm).unwrap();
        let mut trace = Trace::new();
        let mut counts = vec![10.0; 128];
        let mut odds = vec![10.0; 32];
        for node in [3, 5] {
            trace.clear();
            trace.append(State::M, node, 1);
            null2_by_trace_optimized(&om, &trace, 0, 0, &mut counts, &mut odds);
            assert_eq!(odds.len(), abc.k);
            for (residue, value) in odds.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    om.fwd_emission_odds(node, residue).unwrap().to_bits()
                );
            }
        }
        trace.clear();
        null2_by_trace_optimized(&om, &trace, 0, 0, &mut counts, &mut odds);
        assert_eq!(odds, vec![1.0; abc.k]);
    }

    #[test]
    fn long_target_local_bg_distributes_degenerates_and_normalizes() {
        let abc = Alphabet::dna();
        let bg = Bg::new(&abc);
        let dsq = abc.digitize(b"NNNN");

        let local_bg = long_target_local_bg(&dsq, 1, 4, &bg, &abc, 4);
        let sum: f32 = local_bg.f.iter().take(abc.k).sum();

        assert!((sum - 1.0).abs() < 1e-6);
        for f in local_bg.f.iter().take(abc.k) {
            assert!(*f > 0.0);
        }
    }

    #[test]
    fn long_target_local_bg_falls_back_when_window_has_no_residue_evidence() {
        let abc = Alphabet::dna();
        let bg = Bg::new(&abc);
        let dsq = vec![crate::alphabet::DSQ_SENTINEL; 4];

        let local_bg = long_target_local_bg(&dsq, 1, 2, &bg, &abc, 2);

        for i in 0..abc.k {
            assert_eq!(local_bg.f[i].to_bits(), bg.f[i].to_bits());
        }
    }
}
