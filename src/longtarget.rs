//! The nhmmer long-target pipeline: SSV window scan, window extension and
//! merging, and per-window MSV/bias/Viterbi/Forward/domain stages, searching
//! one strand of one target.
//!
//! C: p7_Pipeline_LongTarget and its p7_pli_postSSV_LongTarget /
//! p7_pli_postViterbi_LongTarget helpers (hmmer/src/p7_pipeline.c). Moved
//! verbatim from `subcmd/nhmmer.rs` (REFACTOR_PLAN.md Phase 1b).
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, unused_variables)
)]

use crate::alphabet::DSQ_SENTINEL;
use crate::bg::Bg;
use crate::builder::{self, DEFAULT_WINDOW_BETA};
use crate::pipeline::Pipeline;
use crate::profile::Profile;
use crate::sequence::Sequence;
use crate::simd::oprofile::OProfile;
use crate::tophits::TopHits;

use crate::fm_search::*;

pub(crate) const NHMMER_DEFAULT_BLOCK_LENGTH: usize = 1024 * 256;

pub(crate) fn nhmmer_max_length(
    hmm: &crate::hmm::Hmm,
    w_length: Option<i32>,
    w_beta: Option<f64>,
) -> i32 {
    let window_length = w_length.unwrap_or(-1);
    let window_beta = w_beta.unwrap_or(-1.0);

    if window_length > 0 {
        window_length
    } else if window_beta > 0.0 {
        builder::max_length_from_beta(hmm, window_beta)
    } else if hmm.max_length == -1 {
        builder::max_length_from_beta(hmm, DEFAULT_WINDOW_BETA)
    } else {
        hmm.max_length
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NhmmerBiasWindowLengths {
    pub(crate) b1: usize,
    pub(crate) b2: usize,
    pub(crate) b3: usize,
}

impl Default for NhmmerBiasWindowLengths {
    fn default() -> Self {
        Self {
            b1: 110,
            b2: 240,
            b3: 1000,
        }
    }
}

/// The settings `p7_Pipeline_LongTarget` reads from C's `P7_PIPELINE`, plus
/// the window length (`om->max_length`).
#[derive(Clone, Copy)]
pub(crate) struct LongTargetConfig {
    pub(crate) max_length: i32,
    pub(crate) f1: f64,
    pub(crate) f2: f64,
    pub(crate) f3: f64,
    pub(crate) do_max: bool,
    pub(crate) nobias: bool,
    pub(crate) nonull2: bool,
    pub(crate) seed: u32,
    pub(crate) bias_windows: NhmmerBiasWindowLengths,
    pub(crate) thresholds: NhmmerThresholdConfig,
}

impl LongTargetConfig {
    /// Settings from a configured pipeline (after `new_model_thresholds`),
    /// with window length `max_length` and bias windows `[B1, B2, B3]`.
    pub(crate) fn from_pipeline(pli: &Pipeline, max_length: i32, bias_windows: [usize; 3]) -> Self {
        Self {
            max_length,
            f1: pli.f1,
            f2: pli.f2,
            f3: pli.f3,
            do_max: pli.do_max,
            nobias: !pli.do_biasfilter,
            nonull2: !pli.do_null2,
            seed: pli.seed,
            bias_windows: NhmmerBiasWindowLengths {
                b1: bias_windows[0],
                b2: bias_windows[1],
                b3: bias_windows[2],
            },
            thresholds: NhmmerThresholdConfig::from_pipeline(pli),
        }
    }
}

/// The query model in the forms the long-target pipeline needs (C: the
/// `om`, `data` and `bg` arguments of `p7_Pipeline_LongTarget`).
#[derive(Clone, Copy)]
pub(crate) struct LongTargetModel<'a> {
    pub(crate) hmm: &'a crate::hmm::Hmm,
    pub(crate) gm: &'a Profile,
    pub(crate) om: &'a OProfile,
    pub(crate) bg: &'a Bg,
}

/// Residues passing each filter stage, accumulated across strands, windows and
/// threads (C: `pli->pos_past_msv` ... `pos_past_fwd`).
#[derive(Default)]
pub(crate) struct LongTargetCounters {
    pub(crate) msv: std::sync::atomic::AtomicU64,
    pub(crate) bias: std::sync::atomic::AtomicU64,
    pub(crate) vit: std::sync::atomic::AtomicU64,
    pub(crate) fwd: std::sync::atomic::AtomicU64,
}

/// C: part of p7_pli_postViterbi_LongTarget (hmmer/src/p7_pipeline.c), strand flip
///
/// Convert hits found on the reverse complement of a length-`n` target back to
/// forward-strand coordinates. As in nhmmer output, minus-strand hits then have
/// start > end. `fm_adjust` is 1 for FM-index targets (whose reverse strand
/// coordinates are off by one, as in C) and 0 otherwise.
///
/// C folds the flip, the sequence start and the window start into one
/// expression (`iali = seq_start - (window_start + iali) + 2`); here the window
/// offset is applied inside `p7_pipeline_longtarget`, and targets are whole
/// sequences (seq_start = 1), which makes the two forms identical.
pub(crate) fn complement_hits_to_forward(
    hits: &mut [crate::tophits::Hit],
    n: usize,
    fm_adjust: i64,
) {
    let n_i = n as i64;
    let adj_u = fm_adjust as usize;
    for hit in hits {
        for dom in &mut hit.dcl {
            let ali_hi = n_i - dom.iali + 1 - fm_adjust;
            let ali_lo = n_i - dom.jali + 1 - fm_adjust;
            dom.iali = ali_hi;
            dom.jali = ali_lo;
            let env_hi = n_i - dom.ienv + 1 - fm_adjust;
            let env_lo = n_i - dom.jenv + 1 - fm_adjust;
            dom.ienv = env_hi;
            dom.jenv = env_lo;
            if let Some(ref mut ad) = dom.ad {
                let ad_hi = n.saturating_sub(ad.sqfrom) + 1 - adj_u;
                let ad_lo = n.saturating_sub(ad.sqto) + 1 - adj_u;
                ad.sqfrom = ad_hi;
                ad.sqto = ad_lo;
            }
        }
    }
}

impl LongTargetCounters {
    /// Add `other`'s counts to these.
    pub(crate) fn merge(&self, other: &Self) {
        use std::sync::atomic::Ordering::Relaxed;
        self.msv.fetch_add(other.msv.load(Relaxed), Relaxed);
        self.bias.fetch_add(other.bias.load(Relaxed), Relaxed);
        self.vit.fetch_add(other.vit.load(Relaxed), Relaxed);
        self.fwd.fetch_add(other.fwd.load(Relaxed), Relaxed);
    }
}

/// C: part of serial_loop (hmmer/src/nhmmer.c), one strand pass
///
/// Search a single target sequence (one strand) and return its hits. C's
/// nhmmer calls `p7_Pipeline_LongTarget` on every sequence regardless of
/// length; this dispatches to `p7_pipeline_longtarget` when the SIMD path is
/// available and fails otherwise.
pub(crate) fn search_sequence(
    sq: &Sequence,
    model: &LongTargetModel<'_>,
    cfg: &LongTargetConfig,
    is_complement: bool,
    counters: &LongTargetCounters,
    initial_windows: Option<&[NhmmerCandidateWindow]>,
    fm_context: Option<NhmmerSearchFmContext<'_>>,
) -> Result<Vec<crate::tophits::Hit>, String> {
    ensure_nhmmer_longtarget_accel_available()?;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        return Ok(p7_pipeline_longtarget(
            sq,
            model,
            cfg,
            is_complement,
            counters,
            initial_windows,
            fm_context,
        ));
    }
    #[allow(unreachable_code)]
    Err(nhmmer_longtarget_unsupported_message())
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn c_style_blocked_msv_residue_count(
    sq: &Sequence,
    hmm: &crate::hmm::Hmm,
    om: &OProfile,
    bg: &Bg,
    max_length: i32,
    f1: f64,
    block_length: usize,
) -> u64 {
    if sq.n <= block_length {
        return msv_residue_count_for_longtarget_window(sq, hmm, om, bg, max_length, f1);
    }

    let overlap = max_length.max(0) as usize;
    let mut total = 0_u64;
    let mut start = 1_usize;
    loop {
        let end = (start + block_length - 1).min(sq.n);
        let mut block_dsq = Vec::with_capacity(end - start + 3);
        block_dsq.push(DSQ_SENTINEL);
        block_dsq.extend_from_slice(&sq.dsq[start..=end]);
        block_dsq.push(DSQ_SENTINEL);
        let block_sq = Sequence {
            name: sq.name.clone(),
            acc: sq.acc.clone(),
            desc: sq.desc.clone(),
            n: end - start + 1,
            l: end - start + 1,
            dsq: block_dsq,
            taxid: -1,
        };
        total += msv_residue_count_for_longtarget_window(&block_sq, hmm, om, bg, max_length, f1);

        if end == sq.n {
            break;
        }
        start = if overlap == 0 {
            end + 1
        } else {
            end.saturating_sub(overlap).saturating_add(1).max(1)
        };
    }
    total
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn msv_residue_count_for_longtarget_window(
    sq: &Sequence,
    hmm: &crate::hmm::Hmm,
    om: &OProfile,
    bg: &Bg,
    max_length: i32,
    f1: f64,
) -> u64 {
    use crate::simd::ssv_longtarget;

    let mut om_ssv = om.clone();
    om_ssv.reconfig_msv_length(max_length);
    let om = &om_ssv;

    let mut windows =
        unsafe { ssv_longtarget::p7_ssv_filter_longtarget(&sq.dsq, sq.n, om, bg, f1, max_length) };
    if windows.is_empty() {
        return 0;
    }

    let ml = if max_length > 0 {
        max_length as usize
    } else {
        hmm.m * 4
    };
    let (prefix_lens, suffix_lens) = ssv_longtarget::compute_prefix_suffix_lengths_from_om(om);
    ssv_longtarget::p7_pli_extend_and_merge_windows(
        &mut windows,
        ml,
        sq.n,
        0.0,
        &prefix_lens,
        &suffix_lens,
    );

    let mut total = 0_u64;
    for win in &windows {
        let win_start = win.n;
        let win_end = (win.n + win.length - 1).min(sq.n);
        if win_end < win_start || (win_end - win_start + 1) < hmm.m {
            continue;
        }
        let win_len = win_end - win_start + 1;
        let mut sub_dsq = vec![DSQ_SENTINEL];
        sub_dsq.extend_from_slice(&sq.dsq[win_start..=win_end]);
        sub_dsq.push(DSQ_SENTINEL);

        let mut msv_om = om.clone();
        msv_om.reconfig_msv_length(win_len as i32);
        let mut bg_win = bg.clone();
        bg_win.set_length(win_len);
        let nullsc = bg_win.null_one(win_len);
        let usc_result =
            unsafe { crate::simd::msv_filter::p7_msv_filter(&sub_dsq, win_len, &msv_om) };
        let usc = match usc_result {
            crate::simd::msv_filter::MsvResult::Ok(sc) => sc,
            crate::simd::msv_filter::MsvResult::Overflow => f32::INFINITY,
        };
        let msv_pval = crate::pipeline::msv_pvalue(usc, nullsc, &hmm.evparam);
        if msv_pval <= f1 {
            total += win_len as u64;
        }
    }
    total
}

pub(crate) fn nhmmer_longtarget_accel_available() -> bool {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        crate::simd::sse::available()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

pub(crate) fn nhmmer_longtarget_unsupported_message() -> String {
    "nhmmer/nhmmscan long-target heuristic filters require x86_64 (SSE2) or aarch64 (NEON); use such a build"
        .to_string()
}

pub(crate) fn ensure_nhmmer_longtarget_accel_available() -> Result<(), String> {
    ensure_nhmmer_longtarget_accel_available_with(nhmmer_longtarget_accel_available())
}

pub(crate) fn ensure_nhmmer_longtarget_accel_available_with(available: bool) -> Result<(), String> {
    if available {
        Ok(())
    } else {
        Err(nhmmer_longtarget_unsupported_message())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NhmmerThresholdConfig {
    pub(crate) use_bit_cutoffs: crate::pipeline::BitCutoff,
    pub(crate) by_e: bool,
    pub(crate) dom_by_e: bool,
    pub(crate) inc_by_e: bool,
    pub(crate) incdom_by_e: bool,
    pub(crate) e_value_threshold: f64,
    pub(crate) dom_e_value_threshold: f64,
    pub(crate) inc_e: f64,
    pub(crate) inc_dome: f64,
    pub(crate) t: Option<f64>,
    pub(crate) dom_t: Option<f64>,
    pub(crate) inc_t: Option<f64>,
    pub(crate) inc_dom_t: Option<f64>,
}

impl NhmmerThresholdConfig {
    pub(crate) fn from_pipeline(pli: &Pipeline) -> Self {
        Self {
            use_bit_cutoffs: pli.use_bit_cutoffs,
            by_e: pli.by_e,
            dom_by_e: pli.dom_by_e,
            inc_by_e: pli.inc_by_e,
            incdom_by_e: pli.incdom_by_e,
            e_value_threshold: pli.e_value_threshold,
            dom_e_value_threshold: pli.dom_e_value_threshold,
            inc_e: pli.inc_e,
            inc_dome: pli.inc_dome,
            t: pli.t,
            dom_t: pli.dom_t,
            inc_t: pli.inc_t,
            inc_dom_t: pli.inc_dom_t,
        }
    }

    pub(crate) fn apply_to(self, pli: &mut Pipeline) {
        pli.use_bit_cutoffs = self.use_bit_cutoffs;
        pli.by_e = self.by_e;
        pli.dom_by_e = self.dom_by_e;
        pli.inc_by_e = self.inc_by_e;
        pli.incdom_by_e = self.incdom_by_e;
        pli.e_value_threshold = self.e_value_threshold;
        pli.dom_e_value_threshold = self.dom_e_value_threshold;
        pli.inc_e = self.inc_e;
        pli.inc_dome = self.inc_dome;
        pli.t = self.t;
        pli.dom_t = self.dom_t;
        pli.inc_t = self.inc_t;
        pli.inc_dom_t = self.inc_dom_t;
    }
}

/// C: p7_Pipeline_LongTarget (hmmer/src/p7_pipeline.c)
///
/// Search one strand of a target sequence using the long-target SSV pipeline,
/// end to end: (1) SSV longtarget scan finds candidate windows; (2) windows are
/// extended/merged using per-k prefix/suffix lengths; (3) per-window MSV F1
/// gate; (4) post-SSV bias and Viterbi F2 gates (`p7_pli_postSSV_LongTarget`)
/// produce finer vit sub-windows; (5) long windows (>80 kb) are split with
/// 40 kb overlap for numerical stability; (6) Forward+null2+domain definition
/// runs per window via `Pipeline::run`, producing one `Hit` per emitted
/// domain. Maintains the residue counters (msv/bias/vit/fwd) and the
/// inter-window `fwd_overlap` carry exactly like C. Returned coordinates are
/// in the strand-local (input `sq`) frame; the caller flips them for crick.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn p7_pipeline_longtarget(
    sq: &Sequence,
    model: &LongTargetModel<'_>,
    cfg: &LongTargetConfig,
    is_complement: bool,
    counters: &LongTargetCounters,
    initial_windows: Option<&[NhmmerCandidateWindow]>,
    fm_context: Option<NhmmerSearchFmContext<'_>>,
) -> Vec<crate::tophits::Hit> {
    use crate::simd::ssv_longtarget;

    // Unpack into the names the body uses (kept close to the C variables).
    let LongTargetModel { hmm, gm, om, bg } = *model;
    let LongTargetConfig {
        max_length,
        f1,
        f2,
        f3,
        do_max,
        nobias,
        nonull2,
        seed,
        bias_windows,
        thresholds: threshold_config,
    } = *cfg;
    let msv_counter = &counters.msv;
    let bias_counter = &counters.bias;
    let vit_counter = &counters.vit;
    let fwd_counter = &counters.fwd;

    // Match C p7_Pipeline_LongTarget (p7_pipeline.c:1763): reconfigure MSV
    // length to max_length BEFORE SSV scan. This sets om->tjb_b based on
    // max_length (e.g. 253 for tRNA), not the full sequence length. Without
    // this, Rust's SSV sc_thresh is too high and misses weak peaks that C
    // catches.
    let mut om_ssv = om.clone();
    om_ssv.reconfig_msv_length(max_length);
    let om = &om_ssv;

    // Phase 1: SSV longtarget filter — find candidate windows.
    let mut windows = if let Some(seed_windows) = initial_windows {
        seed_windows
            .iter()
            .map(|w| ssv_longtarget::HmmWindow {
                n: w.n,
                k: w.k,
                length: w.length,
                score: 0.0,
                target_len: w.fm_frame.map_or(sq.n, |frame| frame.target_len),
                complement: is_complement,
                // Multi-segment FM windows carry C's concatenated-FM coordinate
                // (`fm_n >= 0`) so complement windows take C's special
                // extension flip. FASTA and single-segment FM windows keep
                // fm_n=-1, the RC-local/no-flip frame.
                id: w.fm_frame.map_or(0, |frame| frame.id),
                fm_n: w.fm_frame.map_or(-1, |frame| frame.fm_n),
                fm_start: w.fm_frame.map_or(-1, |frame| frame.fm_start),
                fm_bwt_len: w.fm_frame.map_or(0, |frame| frame.fm_bwt_len),
            })
            .collect()
    } else {
        unsafe { ssv_longtarget::p7_ssv_filter_longtarget(&sq.dsq, sq.n, om, bg, f1, max_length) }
    };

    // C p7_Pipeline_LongTarget has NO do_max special-case here: --max sets
    // F1=0.3, F2=F3=1.0 (p7_pipeline.c:355-356) and runs the identical SSV
    // windowing + MSV/Vit/Fwd pipeline. The F2/F3=1.0 gates pass everything,
    // but the F1=0.3 SSV gate still segments windows, and the per-stage
    // counters are still credited. (The previous Rust code collapsed --max to a
    // single full-sequence window and skipped the stages, which both lost C's
    // multi-window hits and left pos_past_msv/bias/vit at 0.)
    if windows.is_empty() {
        return Vec::new();
    }

    // Extend and merge overlapping windows. C uses pct_overlap = 0 for the
    // msv (SSV) stage (any overlap merges) and 0.5 for the vit stage
    // (hmmer/src/p7_pipeline.c:1794 and 1614). We also use per-k
    // prefix_lengths / suffix_lengths from p7_hmm_ScoreDataComputeRest to
    // compute window-specific extension sizes.
    let ml = if max_length > 0 {
        max_length as usize
    } else {
        hmm.m * 4
    };
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (prefix_lens, suffix_lens) = ssv_longtarget::compute_prefix_suffix_lengths_from_om(om);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (prefix_lens, suffix_lens) = ssv_longtarget::compute_prefix_suffix_lengths(hmm);
    {
        ssv_longtarget::p7_pli_extend_and_merge_windows(
            &mut windows,
            ml,
            sq.n,
            0.0,
            &prefix_lens,
            &suffix_lens,
        );
        if let Some(ctx) = fm_context {
            let mut i = 0;
            while i < windows.len() {
                if windows[i].fm_n >= 0 {
                    let mut keep = true;
                    let mut again = true;
                    while again {
                        again = false;
                        let Some(pos) = fm_get_original_position(
                            ctx.record,
                            ctx.seq_meta,
                            windows[i].length,
                            windows[i].complement,
                            windows[i].fm_n as usize,
                        ) else {
                            keep = false;
                            break;
                        };
                        let Some(segment) = ctx.seq_meta.get(pos.segment_id) else {
                            keep = false;
                            break;
                        };

                        windows[i].id = pos.segment_id as i32;
                        windows[i].target_len = segment.length;
                        windows[i].n = pos.seg_pos;

                        if pos.crosses_segment {
                            let overext = (pos.seg_pos as i64 + windows[i].length as i64)
                                - (segment.target_start as i64 + segment.length as i64 - 1);
                            let use_length = windows[i].length as i64 - overext + 1;
                            if overext <= 0 || use_length <= 0 {
                                keep = false;
                                break;
                            }
                            let overext = overext as usize;
                            let use_length = use_length as usize;
                            if use_length >= 8 && windows[i].length >= 8 {
                                let mut split = windows[i].clone();
                                split.id = if windows[i].complement {
                                    (pos.segment_id as i32) - 1
                                } else {
                                    (pos.segment_id as i32) + 1
                                };
                                split.k = windows[i].k + use_length - 1;
                                split.length = use_length;
                                windows.push(split);
                                windows[i].k += use_length;
                                windows[i].length = overext;
                                again = true;
                            } else if windows[i].length >= 8 {
                                windows[i].k += use_length;
                                windows[i].length = overext;
                            } else {
                                windows[i].length = use_length;
                            }
                        }
                    }
                    if !keep || windows[i].id as usize != ctx.seq_idx {
                        windows.remove(i);
                        continue;
                    }
                }
                i += 1;
            }
        } else {
            for win in &mut windows {
                if win.fm_n >= 0 && win.fm_start >= 0 {
                    let fm_pos = if win.complement {
                        win.fm_bwt_len - win.fm_n - 1
                    } else {
                        win.fm_n
                    };
                    let seq_pos = fm_pos - win.fm_start + 1;
                    let seg_pos = if win.complement {
                        win.target_len as i64 - seq_pos + 1
                    } else {
                        seq_pos
                    };
                    if seg_pos > 0 {
                        win.n = seg_pos as usize;
                    }
                    win.fm_n = -1;
                }
            }
        }
    }

    // Phase 1a: Per-window standard MSV filter (F1 gate). Mirrors C
    // p7_pipeline.c:1862-1866 which calls p7_oprofile_ReconfigMSVLength(om,
    // window->length), p7_MSVFilter, then `if (P > pli->F1) continue;`. This
    // rejects SSV peaks that don't also pass a full MSV p-value threshold.
    // Without this, Rust finds SSV peaks that C rejects at this stage.
    let f1_thresh = f1;
    {
        let mut msv_filtered: Vec<ssv_longtarget::HmmWindow> = Vec::new();
        for win in &windows {
            let (win_len, sub_dsq) = if let Some(ctx) = fm_context.filter(|_| win.fm_n >= 0) {
                let Some(sub_dsq) = fm_convert_range_to_dsq(
                    ctx.record,
                    ctx.ambiguities,
                    win.fm_n as usize,
                    win.length,
                    win.complement,
                    true,
                ) else {
                    continue;
                };
                (win.length, sub_dsq)
            } else {
                let win_start = win.n;
                let win_end = (win.n + win.length - 1).min(sq.n);
                if win_end < win_start || (win_end - win_start + 1) < hmm.m {
                    continue;
                }
                let win_len = win_end - win_start + 1;
                let mut sub_dsq = vec![DSQ_SENTINEL];
                sub_dsq.extend_from_slice(&sq.dsq[win_start..=win_end]);
                sub_dsq.push(DSQ_SENTINEL);
                (win_len, sub_dsq)
            };
            if win_len < hmm.m {
                continue;
            }

            // Reconfig MSV length for this window, compute null, run MSVFilter,
            // check p-value against F1.
            let mut msv_om = om.clone();
            msv_om.reconfig_msv_length(win_len as i32);
            let mut bg_win = bg.clone();
            bg_win.set_length(win_len);
            let nullsc = bg_win.null_one(win_len);
            let usc_result =
                unsafe { crate::simd::msv_filter::p7_msv_filter(&sub_dsq, win_len, &msv_om) };
            let usc = match usc_result {
                crate::simd::msv_filter::MsvResult::Ok(sc) => sc,
                crate::simd::msv_filter::MsvResult::Overflow => f32::INFINITY,
            };
            let msv_pval = crate::pipeline::msv_pvalue(usc, nullsc, &hmm.evparam);
            if msv_pval > f1_thresh {
                continue;
            }
            // Mirror C p7_pipeline.c:1867 — accumulate residues after MSV F1 gate.
            use std::sync::atomic::Ordering;
            msv_counter.fetch_add(win_len as u64, Ordering::Relaxed);
            // Store the MSV score (usc) on the window so postSSV's F1-bias gate
            // can use it (C passes `usc` to p7_pli_postSSV_LongTarget).
            let mut filtered = win.clone();
            filtered.score = usc;
            msv_filtered.push(filtered);
        }
        windows = msv_filtered;
    }

    // Phase 1b: Vit_longtarget per merged SSV window to produce finer-grained
    // vit sub-windows. Mirrors C p7_pli_postSSV_LongTarget → ViterbiFilter_longtarget.
    // For each SSV window, we run Vit_longtarget on its subseq to find positions
    // where the E-state Vit score exceeds the F2 threshold; those positions get
    // re-extended and merged before going to Forward.
    let f2_p_thresh = f2;
    let max_length_usize = if max_length > 0 {
        max_length as usize
    } else {
        hmm.max_length.max((hmm.m * 4) as i32) as usize
    };
    let mut vit_windows: Vec<ssv_longtarget::HmmWindow> = Vec::new();
    {
        for msv in &windows {
            let msv_start = msv.n;
            let (subseq_len, vit_sub_dsq) = if let Some(ctx) = fm_context.filter(|_| msv.fm_n >= 0)
            {
                let Some(vit_sub_dsq) = fm_convert_range_to_dsq(
                    ctx.record,
                    ctx.ambiguities,
                    msv.fm_n as usize,
                    msv.length,
                    msv.complement,
                    true,
                ) else {
                    continue;
                };
                (msv.length, vit_sub_dsq)
            } else {
                let msv_end = (msv.n + msv.length - 1).min(sq.n);
                if msv_end < msv_start || (msv_end - msv_start + 1) < hmm.m {
                    continue;
                }
                let subseq_len = msv_end - msv_start + 1;
                let mut vit_sub_dsq = vec![DSQ_SENTINEL];
                vit_sub_dsq.extend_from_slice(&sq.dsq[msv_start..=msv_end]);
                vit_sub_dsq.push(DSQ_SENTINEL);
                (subseq_len, vit_sub_dsq)
            };
            if subseq_len < hmm.m {
                continue;
            }

            // Match C p7_pli_postSSV_LongTarget exactly (p7_pipeline.c:1580-1612):
            //   (a) bias filter on full window_len, with F1_L=min(100,win_len) scaling
            //   (b) compute loc_window_len = min(win_len, max_length), recompute nullsc
            //   (c) F2 filtersc = nullsc + bias_delta * F2_L/win_len (F2_L=min(240,win_len))
            //   (d) reconfig profile to loc_window_len
            //   (e) run Vit_longtarget with this filtersc
            // nhmmer-specific defaults from hmmer/src/nhmmer.c:160-162.
            // The generic p7_pipeline defaults are 100/240/1000 (p7_pipeline.c:341-344),
            // but nhmmer overrides `--B1` to 110.
            let f1_l = subseq_len.min(bias_windows.b1);
            let f2_l = subseq_len.min(bias_windows.b2);
            let loc_window_len = subseq_len.min(max_length_usize);

            // Compute bias_delta once (based on full win_len): bias_delta = filter_score - nullsc_win.
            let mut bg_win = bg.clone();
            bg_win.set_length(subseq_len);
            let nullsc_full = bg_win.null_one(subseq_len);
            let bias_delta = if !nobias {
                bg_win.filter_score(&vit_sub_dsq, subseq_len) - nullsc_full
            } else {
                0.0
            };

            // Mirror C p7_pipeline.c:1580-1587 bias F1 gate. Uses the MSV score
            // (usc) stored on the window above. If bias-corrected MSV p-value
            // exceeds F1 = 0.02, skip this SSV window.
            if !nobias {
                let f1_scale = if f1_l == subseq_len {
                    1.0_f32
                } else {
                    f1_l as f32 / subseq_len as f32
                };
                let filtersc_f1 = nullsc_full + bias_delta * f1_scale;
                let usc = msv.score;
                let bias_pval = crate::pipeline::msv_pvalue(usc, filtersc_f1, &hmm.evparam);
                if bias_pval > f1_thresh {
                    continue;
                }
            }
            // After bias F1 gate: count these residues toward pos_past_bias.
            use std::sync::atomic::Ordering;
            bias_counter.fetch_add(subseq_len as u64, Ordering::Relaxed);

            // Recompute nullsc at loc_window_len (may be shorter than win_len).
            let mut bg_loc = bg.clone();
            bg_loc.set_length(loc_window_len);
            let nullsc_win = bg_loc.null_one(loc_window_len);

            // F2 filtersc: scale bias_delta by F2_L/win_len, add nullsc_loc.
            let f2_scale = if f2_l == subseq_len {
                1.0_f32
            } else {
                f2_l as f32 / subseq_len as f32
            };
            let filtersc = nullsc_win + bias_delta * f2_scale;

            // Reconfig profile to loc_window_len (matches C p7_pipeline.c:1606).
            let mut vit_om = om.clone();
            vit_om.reconfig_length(loc_window_len as i32);
            let mut sub_windows = unsafe {
                crate::simd::vit_filter::p7_viterbi_filter_longtarget(
                    &vit_sub_dsq,
                    subseq_len,
                    &vit_om,
                    filtersc,
                    f2_p_thresh,
                )
            };
            // Extend and merge Vit windows WITHIN the subseq (target_len =
            // subseq_len), matching C p7_pipeline.c:1614 which does
            // `p7_pli_ExtendAndMergeWindows(om, data, vit_windowlist, 0.5)` with
            // vit_windowlist entries having target_len=window_len (subseq_len).
            // This bounds extension to subseq bounds; without it, extension
            // could reach beyond the SSV window.
            ssv_longtarget::p7_pli_extend_and_merge_windows(
                &mut sub_windows,
                ml,
                subseq_len,
                0.5,
                &prefix_lens,
                &suffix_lens,
            );
            // Mirror C p7_pipeline.c:1637-1641: pos_past_vit += length, subtract
            // overlap with previous vit window. C does NOT clamp the net
            // contribution to 0 — if overlap > length, pos_past_vit can receive
            // a net-negative delta. Rust mirrors this via wrapping u64 add so
            // parallel aggregation still gives the same final value.
            let mut prev_end: Option<usize> = None;
            for w in sub_windows {
                let abs_n = msv_start + w.n - 1;
                let fm_n = if msv.fm_n >= 0 {
                    msv.fm_n + w.n as i64 - 1
                } else {
                    -1
                };
                let mut add = w.length as i64;
                if let Some(pe) = prev_end {
                    if pe > abs_n {
                        add -= (pe - abs_n) as i64;
                    }
                }
                vit_counter.fetch_add(add as u64, Ordering::Relaxed);
                prev_end = Some(abs_n + w.length);
                vit_windows.push(ssv_longtarget::HmmWindow {
                    n: abs_n,
                    k: w.k,
                    length: w.length,
                    score: w.score,
                    target_len: sq.n,
                    complement: is_complement,
                    id: msv.id,
                    fm_n,
                    fm_start: msv.fm_start,
                    fm_bwt_len: msv.fm_bwt_len,
                });
            }
        }

        // Vit windows are already extended+merged within each SSV subseq above
        // (matching C p7_pipeline.c:1614). Just aggregate them.
        windows = vit_windows;
        if windows.is_empty() {
            return Vec::new();
        }
    }

    // Window splitting for numerical stability in Forward: mirror C
    // p7_pli_postSSV_LongTarget (p7_pipeline.c:1620-1634). If a merged window
    // is longer than 80000 residues, split it into overlapping sub-windows of
    // length at most 80000 with overlap = min(40000, max_length).
    // LOW-1: split via the faithful do/while port (see
    // ssv_longtarget::split_long_windows; mirrors p7_pipeline.c:1620-1634).
    const MAX_WINDOW_LEN: usize = 80000;
    let overlap_len = 40000_usize.min(ml);
    windows = ssv_longtarget::split_long_windows(&windows, MAX_WINDOW_LEN, overlap_len);

    // Phase 2: Run full pipeline on each window
    let mut all_hits = Vec::new();
    // Track fwd overlap carried from previous F3-passing window, matching
    // C p7_pipeline.c:1335-1337 + 1649-1654.
    let mut fwd_overlap: usize = 0;

    for (win_idx, win) in windows.iter().enumerate() {
        let win_start = win.n;
        let win_end = (win.n + win.length - 1).min(sq.n);
        let win_len = win_end - win_start + 1;
        if win_len < hmm.m {
            fwd_overlap = 0;
            continue;
        }

        // Create window sub-sequence
        let win_dsq = if let Some(ctx) = fm_context.filter(|_| win.fm_n >= 0) {
            let Some(win_dsq) = fm_convert_range_to_dsq(
                ctx.record,
                ctx.ambiguities,
                win.fm_n as usize,
                win_len,
                win.complement,
                true,
            ) else {
                fwd_overlap = 0;
                continue;
            };
            win_dsq
        } else {
            let mut win_dsq = vec![DSQ_SENTINEL];
            win_dsq.extend_from_slice(&sq.dsq[win_start..=win_end]);
            win_dsq.push(DSQ_SENTINEL);
            win_dsq
        };

        let win_sq = Sequence {
            name: sq.name.clone(),
            acc: sq.acc.clone(),
            desc: sq.desc.clone(),
            dsq: win_dsq,
            n: win_len,
            l: win_len,
            taxid: -1,
        };

        let mut lgm = gm.clone();
        let mut lom = om.clone();
        // Match C postViterbi_LongTarget (p7_pipeline.c:1316): SetLength(bg,
        // window_len) before NullOne. Without this, Pipeline::run's call to
        // `bg.null_one(l)` uses whatever `p1` the outer bg was initialized
        // with (default 350/351), instead of `window_len/(window_len+1)`.
        let mut lb = bg.clone();
        lb.set_length(win_len);
        let mut lpli = Pipeline::new();
        lpli.new_model(&lgm);
        lpli.long_target = true;
        threshold_config.apply_to(&mut lpli);
        // Propagate top-level F3 threshold (nhmmer default 3e-5, not pipeline
        // default 1e-5). Matches C nhmmer.c:114.
        lpli.f3 = f3;
        lpli.do_max = do_max;
        lpli.seed = seed;
        // Propagate --nobias/--nonull2 so the long-target bias scaling and
        // null2 correction inside Pipeline::run honor the user's flags.
        // Without this, Pipeline::new()'s defaults (do_biasfilter=true,
        // do_null2=true) override the user's intent.
        lpli.do_biasfilter = !nobias;
        lpli.do_null2 = !nonull2;
        lpli.long_target_b3 = bias_windows.b3;
        // SSV already ran; still apply Viterbi (F2) and Forward (F3) filters
        // per window so we don't emit one Hit for every SSV candidate.

        let mut lth = TopHits::new();
        let ran = lpli.run(&mut lgm, &mut lom, &lb, hmm, &win_sq, &mut lth);
        // msv/bias/vit counters already updated upstream. fwd_counter
        // += win_len - fwd_overlap (C p7_pipeline.c:1335). On F3 pass, carry
        // overlap with NEXT window; on F3 fail, reset fwd_overlap to 0.
        use std::sync::atomic::Ordering;
        if lpli.n_past_fwd > 0 {
            // C p7_pipeline.c:1335 `pli->pos_past_fwd += window_len - *overlap;`
            // does not clamp to zero. Use wrapping u64 add to allow net-negative
            // contributions, matching C's counter arithmetic exactly.
            let add = (win_len as i64) - (fwd_overlap as i64);
            fwd_counter.fetch_add(add as u64, Ordering::Relaxed);
            // Compute overlap with next window if any.
            if win_idx + 1 < windows.len() {
                let next = &windows[win_idx + 1];
                let this_end = win.n + win.length;
                fwd_overlap = this_end.saturating_sub(next.n);
            } else {
                fwd_overlap = 0;
            }
        } else {
            fwd_overlap = 0;
        }
        if ran {
            // nhmmer (long_target) creates one Hit per domain (C postViterbi
            // line 1433: loop `for (d = 0; d < ddef->ndom; d++)` creates one
            // hit per domain). Our Pipeline::run emits one hit per window
            // with all domains stuffed into hit.dcl, so we split here.
            for src_hit in lth.hits {
                for src_dom in &src_hit.dcl {
                    let mut dom = src_dom.clone();
                    // Adjust coordinates to global sequence position.
                    dom.iali += (win_start - 1) as i64;
                    dom.jali += (win_start - 1) as i64;
                    dom.ienv += (win_start - 1) as i64;
                    dom.jenv += (win_start - 1) as i64;
                    if let Some(ref mut ad) = dom.ad {
                        ad.sqfrom += win_start - 1;
                        ad.sqto += win_start - 1;
                    }
                    all_hits.push(longtarget_domain_hit(sq, &src_hit, dom, threshold_config));
                }
            }
        }
    }

    all_hits
}

pub(crate) fn longtarget_domain_hit(
    sq: &Sequence,
    src_hit: &crate::tophits::Hit,
    dom: crate::tophits::Domain,
    threshold_config: NhmmerThresholdConfig,
) -> crate::tophits::Hit {
    let score = dom.bitscore;
    // C prints the raw (occasionally negative) bias correction in
    // tblout/domtblout and the human tables (p7_tophits.c:1664, unclamped);
    // do not clamp to 0.0. Matches the pipeline.rs / domaindef.rs unclamping.
    let bias = dom.dombias;
    let mut flags = src_hit.flags;
    let mut nreported = 1;
    let mut nincluded = 1;
    if threshold_config.use_bit_cutoffs != crate::pipeline::BitCutoff::None {
        flags &= !(crate::tophits::P7_IS_REPORTED
            | crate::tophits::P7_IS_INCLUDED
            | crate::tophits::P7_IS_DROPPED);
        let target_reported = threshold_config
            .t
            .map(|threshold| score as f64 >= threshold)
            .unwrap_or(src_hit.flags & crate::tophits::P7_IS_REPORTED != 0);
        let target_included = threshold_config
            .inc_t
            .map(|threshold| score as f64 >= threshold)
            .unwrap_or(src_hit.flags & crate::tophits::P7_IS_INCLUDED != 0);
        let reported = dom.is_reported && target_reported;
        let included = dom.is_included && reported && target_included;
        nreported = usize::from(reported);
        nincluded = usize::from(included);
        if reported {
            flags |= crate::tophits::P7_IS_REPORTED;
        } else {
            flags |= crate::tophits::P7_IS_DROPPED;
        }
        if included {
            flags |= crate::tophits::P7_IS_INCLUDED;
        }
    }

    crate::tophits::Hit {
        name: sq.name.clone(),
        acc: sq.acc.clone(),
        desc: sq.desc.clone(),
        n: sq.n,
        score,
        bias,
        pre_score: score + bias,
        sum_score: score,
        lnp: dom.lnp,
        pre_lnp: dom.lnp,
        sum_lnp: dom.lnp,
        sortkey: dom.lnp,
        nexpected: src_hit.nexpected,
        nregions: src_hit.nregions,
        nclustered: src_hit.nclustered,
        noverlaps: src_hit.noverlaps,
        nenvelopes: src_hit.nenvelopes,
        ndom: 1,
        nreported,
        nincluded,
        flags,
        seqidx: src_hit.seqidx,
        subseq_start: src_hit.subseq_start,
        dcl: vec![dom],
    }
}
