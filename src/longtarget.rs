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
    pub(crate) check_candidate_cutoff: bool,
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
            check_candidate_cutoff: false,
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

/// Model-specific C score data, initialized on the first candidate window.
#[derive(Default)]
pub(crate) struct LongTargetScoreData {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    prefix_suffix: std::sync::OnceLock<(Vec<f32>, Vec<f32>)>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    ssv_scores: std::sync::OnceLock<Vec<u8>>,
}

/// The query model in the forms the long-target pipeline needs (C: the
/// `om`, `data` and `bg` arguments of `p7_Pipeline_LongTarget`).
#[derive(Clone, Copy)]
pub(crate) struct LongTargetModel<'a> {
    pub(crate) hmm: &'a crate::hmm::Hmm,
    pub(crate) gm: &'a Profile,
    pub(crate) om: &'a OProfile,
    pub(crate) bg: &'a Bg,
    pub(crate) score_data: Option<&'a LongTargetScoreData>,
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_sequence(
    sq: &Sequence,
    model: &LongTargetModel<'_>,
    cfg: &LongTargetConfig,
    is_complement: bool,
    counters: &LongTargetCounters,
    initial_windows: Option<&[NhmmerCandidateWindow]>,
    fm_context: Option<NhmmerSearchFmContext<'_>>,
    fm_rng: Option<&mut crate::util::random::MersenneTwister>,
) -> Result<Vec<crate::tophits::Hit>, String> {
    ensure_nhmmer_longtarget_accel_available()?;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        return p7_pipeline_longtarget(
            sq,
            model,
            cfg,
            is_complement,
            counters,
            initial_windows,
            fm_context,
            fm_rng,
        )
        .map_err(|e| e.to_string());
    }
    #[allow(unreachable_code)]
    Err(nhmmer_longtarget_unsupported_message())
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn p7_pipeline_longtarget(
    sq: &Sequence,
    model: &LongTargetModel<'_>,
    cfg: &LongTargetConfig,
    is_complement: bool,
    counters: &LongTargetCounters,
    initial_windows: Option<&[NhmmerCandidateWindow]>,
    fm_context: Option<NhmmerSearchFmContext<'_>>,
    fm_rng: Option<&mut crate::util::random::MersenneTwister>,
) -> crate::errors::HmmerResult<Vec<crate::tophits::Hit>> {
    p7_pipeline_longtarget_impl(
        sq,
        model,
        cfg,
        is_complement,
        counters,
        initial_windows,
        fm_context,
        fm_rng,
        false,
    )
}

/// The per-window stages of p7_Pipeline_LongTarget for FM-index windows that
/// [`fm_block_window_runs`] already extended, merged and split at block
/// level, as C does: every window here belongs to `sq` and one strand.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_fm_window_run(
    sq: &Sequence,
    model: &LongTargetModel<'_>,
    cfg: &LongTargetConfig,
    is_complement: bool,
    counters: &LongTargetCounters,
    windows: &[NhmmerCandidateWindow],
    fm_context: NhmmerSearchFmContext<'_>,
    fm_rng: Option<&mut crate::util::random::MersenneTwister>,
) -> Result<Vec<crate::tophits::Hit>, String> {
    ensure_nhmmer_longtarget_accel_available()?;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        return p7_pipeline_longtarget_impl(
            sq,
            model,
            cfg,
            is_complement,
            counters,
            Some(windows),
            Some(fm_context),
            fm_rng,
            true,
        )
        .map_err(|e| e.to_string());
    }
    #[allow(unreachable_code)]
    Err(nhmmer_longtarget_unsupported_message())
}

/// Consecutive windows of one FM block's list on the same segment and
/// strand, in C's processing order.
pub(crate) struct FmWindowRun<'a> {
    pub(crate) seq_idx: usize,
    pub(crate) record: &'a NhmmerFmIndexRecord,
    pub(crate) is_complement: bool,
    pub(crate) windows: Vec<NhmmerCandidateWindow>,
}

/// C: p7_Pipeline_LongTarget (hmmer/src/p7_pipeline.c) for one FM block,
/// from the SSV window list to the per-window loop: p7_pli_ExtendAndMergeWindows
/// with pct_overlap 0 over the block's single list (both strands, all
/// segments; only consecutive windows merge), then the pass that trims a
/// window running past its segment and appends the cut part as a new window.
/// The result is cut into runs of consecutive windows sharing a segment and
/// strand, keeping C's window order.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn fm_block_window_runs<'a>(
    block: &FmBlockCandidates<'a>,
    model: &LongTargetModel<'_>,
    cfg: &LongTargetConfig,
    seq_meta: &[NhmmerFmSequenceMeta],
) -> Vec<FmWindowRun<'a>> {
    use crate::simd::ssv_longtarget::{self, HmmWindow};

    let mut windows: Vec<HmmWindow> = block
        .windows
        .iter()
        .filter_map(|(strand, w)| {
            let frame = w.fm_frame?;
            Some(HmmWindow {
                n: w.n,
                k: w.k,
                length: w.length,
                score: 0.0,
                target_len: frame.target_len,
                complement: *strand == 1,
                id: frame.id,
                fm_n: frame.fm_n,
                fm_start: frame.fm_start,
                fm_bwt_len: frame.fm_bwt_len,
            })
        })
        .collect();
    if windows.is_empty() {
        return Vec::new();
    }

    let local_score_data = LongTargetScoreData::default();
    let score_data = model.score_data.unwrap_or(&local_score_data);
    let (prefix_lens, suffix_lens) = score_data
        .prefix_suffix
        .get_or_init(|| ssv_longtarget::compute_prefix_suffix_lengths_from_om(model.om));
    let ml = if cfg.max_length > 0 {
        cfg.max_length as usize
    } else {
        model.hmm.m * 4
    };
    ssv_longtarget::p7_pli_extend_and_merge_windows(
        &mut windows,
        ml,
        0,
        0.0,
        prefix_lens,
        suffix_lens,
    );

    // C p7_pipeline.c:1812-1849. C keeps each window's id and n; only k and
    // length change, and a split-off part goes to the end of the list (and
    // is checked in turn).
    let mut i = 0;
    while i < windows.len() {
        loop {
            let w = &windows[i];
            if w.fm_n < 0 || w.length == 0 {
                break;
            }
            let record = block.records[usize::from(w.complement)];
            let Some(pos) =
                fm_get_original_position(record, seq_meta, w.length, w.complement, w.fm_n as usize)
            else {
                break;
            };
            if !pos.crosses_segment {
                break;
            }
            let Some(segment) = seq_meta.get(pos.segment_id) else {
                break;
            };
            let length = w.length as i64;
            let overext = (pos.seg_pos as i64 + length)
                - (segment.target_start as i64 + segment.length as i64 - 1);
            let use_length = length - overext + 1;
            if use_length >= 8 && length >= 8 && overext > 0 {
                let mut split = w.clone();
                split.id = if w.complement {
                    pos.segment_id as i32 - 1
                } else {
                    pos.segment_id as i32 + 1
                };
                split.k = w.k + use_length as usize - 1;
                split.length = use_length as usize;
                split.target_len = segment.length;
                windows[i].k += use_length as usize;
                windows[i].length = overext as usize;
                windows.push(split);
                continue;
            } else if length >= 8 && overext > 0 && use_length >= 0 {
                windows[i].k += use_length as usize;
                windows[i].length = overext as usize;
            } else if use_length > 0 {
                windows[i].length = use_length as usize;
            } else {
                // C would carry a non-positive length on; nothing to search.
                windows[i].length = 0;
            }
            break;
        }
        i += 1;
    }

    let mut runs: Vec<FmWindowRun<'a>> = Vec::new();
    for w in windows {
        let Ok(seq_idx) = usize::try_from(w.id) else {
            continue;
        };
        if w.length == 0 || seq_idx >= seq_meta.len() {
            continue;
        }
        let strand = usize::from(w.complement);
        let window = NhmmerCandidateWindow {
            n: w.n,
            length: w.length,
            k: w.k,
            fm_frame: Some(NhmmerCandidateFmFrame {
                fm_n: w.fm_n,
                id: w.id,
                target_len: w.target_len,
                fm_start: w.fm_start,
                fm_bwt_len: w.fm_bwt_len,
            }),
        };
        match runs.last_mut() {
            Some(run) if run.seq_idx == seq_idx && run.is_complement == w.complement => {
                run.windows.push(window);
            }
            _ => runs.push(FmWindowRun {
                seq_idx,
                record: block.records[strand],
                is_complement: w.complement,
                windows: vec![window],
            }),
        }
    }
    runs
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn fm_block_window_runs<'a>(
    _block: &FmBlockCandidates<'a>,
    _model: &LongTargetModel<'_>,
    _cfg: &LongTargetConfig,
    _seq_meta: &[NhmmerFmSequenceMeta],
) -> Vec<FmWindowRun<'a>> {
    Vec::new()
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn p7_pipeline_longtarget_impl(
    sq: &Sequence,
    model: &LongTargetModel<'_>,
    cfg: &LongTargetConfig,
    is_complement: bool,
    counters: &LongTargetCounters,
    initial_windows: Option<&[NhmmerCandidateWindow]>,
    fm_context: Option<NhmmerSearchFmContext<'_>>,
    mut fm_rng: Option<&mut crate::util::random::MersenneTwister>,
    premerged: bool,
) -> crate::errors::HmmerResult<Vec<crate::tophits::Hit>> {
    use crate::simd::ssv_longtarget;

    // Unpack into the names the body uses (kept close to the C variables).
    let LongTargetModel {
        hmm,
        gm,
        om,
        bg,
        score_data,
    } = *model;
    let LongTargetConfig {
        max_length,
        f1,
        f2,
        f3,
        do_max,
        nobias,
        nonull2,
        check_candidate_cutoff,
        seed,
        bias_windows,
        thresholds: threshold_config,
    } = *cfg;
    crate::pipeline::check_model_inputs(gm, om, bg, hmm)?;
    // FM targets may contain metadata only; their digitized residues are
    // generated by fm_convert_range_to_dsq.
    if fm_context.is_none() {
        crate::pipeline::check_target_codes(sq, gm.abc_kp)?;
    }
    let msv_counter = &counters.msv;
    let bias_counter = &counters.bias;
    let vit_counter = &counters.vit;
    let fwd_counter = &counters.fwd;

    let local_score_data = LongTargetScoreData::default();
    let score_data = score_data.unwrap_or(&local_score_data);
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
        let ssv_scores = score_data
            .ssv_scores
            .get_or_init(|| ssv_longtarget::get_ssv_score_array(om));
        // Configure the SSV threshold for the model's max length. The
        // immutable profile can be shared until a candidate survives SSV.
        unsafe {
            ssv_longtarget::p7_ssv_filter_longtarget_with_scores(
                &sq.dsq,
                sq.n,
                om,
                f1,
                max_length,
                om.msv_length_cost(max_length),
                ssv_scores,
            )
        }
    };

    // C p7_Pipeline_LongTarget has NO do_max special-case here: --max sets
    // F1=0.3, F2=F3=1.0 (p7_pipeline.c:355-356) and runs the identical SSV
    // windowing + MSV/Vit/Fwd pipeline. The F2/F3=1.0 gates pass everything,
    // but the F1=0.3 SSV gate still segments windows, and the per-stage
    // counters are still credited. (The previous Rust code collapsed --max to a
    // single full-sequence window and skipped the stages, which both lost C's
    // multi-window hits and left pos_past_msv/bias/vit at 0.)
    if windows.is_empty() {
        return Ok(Vec::new());
    }

    let mut work_om = om.clone();
    let mut lpli = Pipeline::new();
    lpli.new_model(gm);
    lpli.long_target = true;
    threshold_config.apply_to(&mut lpli);
    if check_candidate_cutoff {
        lpli.new_model_thresholds(&hmm.cutoff)
            .map_err(|error| match error {
                crate::errors::HmmerError::MissingCutoff(message) => {
                    crate::errors::HmmerError::MissingCutoff(format!(
                        "{message} for model {}",
                        hmm.name
                    ))
                }
                error => error,
            })?;
    }
    lpli.f3 = f3;
    lpli.do_max = do_max;
    lpli.seed = seed;
    lpli.do_biasfilter = !nobias;
    lpli.do_null2 = !nonull2;
    lpli.long_target_b3 = bias_windows.b3;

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
    let (prefix_lens, suffix_lens) = score_data
        .prefix_suffix
        .get_or_init(|| ssv_longtarget::compute_prefix_suffix_lengths_from_om(om));
    if !premerged {
        ssv_longtarget::p7_pli_extend_and_merge_windows(
            &mut windows,
            ml,
            sq.n,
            0.0,
            prefix_lens,
            suffix_lens,
        );
        if let Some(ctx) = fm_context {
            let mut i = 0;
            while i < windows.len() {
                if windows[i].fm_n >= 0 {
                    let mut keep = true;
                    let mut again = true;
                    while again {
                        again = false;
                        let window = &windows[i];
                        let fm_n = window.fm_n as usize;
                        // At zero in a Crick window, the FM coordinate is the
                        // exclusive end of the original segment. Recover the
                        // segment from the window ID in this case, since a
                        // search by FM coordinate sees the following segment.
                        let reverse_edge = (window.complement && window.n == 0)
                            .then(|| usize::try_from(window.id).ok())
                            .flatten()
                            .filter(|&id| {
                                ctx.seq_meta.get(id).is_some_and(|segment| {
                                    ctx.record.fm.bwt_len().checked_sub(fm_n + 1)
                                        == segment.fm_start.checked_add(segment.length)
                                })
                            });
                        let position = if let Some(segment_id) = reverse_edge {
                            Some(NhmmerFmOriginalPosition {
                                segment_id,
                                seg_pos: 0,
                                crosses_segment: window.length.saturating_sub(1)
                                    > ctx.seq_meta[segment_id].length,
                            })
                        } else {
                            fm_get_original_position(
                                ctx.record,
                                ctx.seq_meta,
                                window.length,
                                window.complement,
                                fm_n,
                            )
                        };
                        let Some(pos) = position else {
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

    // Score each merged SSV candidate with MSV, bias and Viterbi before
    // advancing to the next candidate, as p7_Pipeline_LongTarget does.
    let f1_thresh = f1;
    let mut work_bg = bg.clone();
    let f2_p_thresh = f2;
    let max_length_usize = if max_length > 0 {
        max_length as usize
    } else {
        hmm.max_length.max((hmm.m * 4) as i32) as usize
    };
    const MAX_WINDOW_LEN: usize = 80000;
    let overlap_len = 40000_usize.min(ml);
    // Mark the last window of each post-SSV candidate to stop overlap
    // accounting at the group boundary.
    let mut vit_windows = Vec::new();
    {
        let mut vit_scratch = Vec::new();
        #[cfg(not(feature = "tracehash"))]
        let mut msv_scratch = Vec::new();
        let mut fm_dsq = Vec::new();
        for msv in &windows {
            let msv_start = msv.n;
            if msv.length == 0 {
                continue;
            }
            let (subseq_len, subseq) = if let Some(ctx) = fm_context.filter(|_| msv.fm_n >= 0) {
                if fm_convert_range_to_dsq_into(
                    ctx.record,
                    ctx.ambiguities,
                    msv.fm_n as usize,
                    msv.length,
                    msv.complement,
                    true,
                    &mut fm_dsq,
                )
                .is_none()
                {
                    continue;
                }
                (msv.length, fm_dsq.as_slice())
            } else {
                let msv_end = (msv.n + msv.length - 1).min(sq.n);
                if msv_start == 0 || msv_end < msv_start {
                    continue;
                }
                // The filters read only 1..=len. As in C, the preceding
                // residue supplies the unused zero slot without copying.
                let Some(subseq) = sq.dsq.get(msv_start - 1..=msv_end) else {
                    continue;
                };
                (msv_end - msv_start + 1, subseq)
            };

            work_om.reconfig_msv_length(subseq_len as i32);
            work_bg.set_length(subseq_len);
            let nullsc_full = work_bg.null_one(subseq_len);
            let usc_result = unsafe {
                #[cfg(feature = "tracehash")]
                {
                    crate::simd::msv_filter::p7_msv_filter(subseq, subseq_len, &work_om)
                }
                #[cfg(not(feature = "tracehash"))]
                {
                    crate::simd::msv_filter::p7_msv_filter_with_scratch_rust_helper(
                        subseq,
                        subseq_len,
                        &work_om,
                        &mut msv_scratch,
                    )
                }
            };
            let usc = match usc_result {
                crate::simd::msv_filter::MsvResult::Ok(sc) => sc,
                crate::simd::msv_filter::MsvResult::Overflow => f32::INFINITY,
            };
            if crate::pipeline::msv_pvalue(usc, nullsc_full, &hmm.evparam) > f1_thresh {
                continue;
            }
            use std::sync::atomic::Ordering;
            msv_counter.fetch_add(subseq_len as u64, Ordering::Relaxed);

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
            let bias_delta = if !nobias {
                work_bg.filter_score(subseq, subseq_len) - nullsc_full
            } else {
                0.0
            };

            // Mirror C p7_pipeline.c:1580-1587 bias F1 gate. Uses the MSV score
            // (usc) from this window. If bias-corrected MSV p-value
            // exceeds F1 = 0.02, skip this SSV window.
            if !nobias {
                let f1_scale = if f1_l == subseq_len {
                    1.0_f32
                } else {
                    f1_l as f32 / subseq_len as f32
                };
                let filtersc_f1 = nullsc_full + bias_delta * f1_scale;
                let bias_pval = crate::pipeline::msv_pvalue(usc, filtersc_f1, &hmm.evparam);
                if bias_pval > f1_thresh {
                    continue;
                }
            }
            // After bias F1 gate: count these residues toward pos_past_bias.
            bias_counter.fetch_add(subseq_len as u64, Ordering::Relaxed);

            // Recompute nullsc at loc_window_len (may be shorter than win_len).
            work_bg.set_length(loc_window_len);
            let nullsc_win = work_bg.null_one(loc_window_len);

            // F2 filtersc: scale bias_delta by F2_L/win_len, add nullsc_loc.
            let f2_scale = if f2_l == subseq_len {
                1.0_f32
            } else {
                f2_l as f32 / subseq_len as f32
            };
            let filtersc = nullsc_win + bias_delta * f2_scale;

            // Reconfig profile to loc_window_len (matches C p7_pipeline.c:1606).
            work_om.reconfig_length(loc_window_len as i32);
            let mut sub_windows = unsafe {
                crate::simd::vit_filter::p7_viterbi_filter_longtarget_with_scratch(
                    subseq,
                    subseq_len,
                    &work_om,
                    filtersc,
                    f2_p_thresh,
                    &mut vit_scratch,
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
                prefix_lens,
                suffix_lens,
            );
            // C appends split tails to this post-SSV candidate's list before
            // calculating Viterbi residue counts or entering Forward.
            ssv_longtarget::split_long_windows(&mut sub_windows, MAX_WINDOW_LEN, overlap_len);
            let group_start = vit_windows.len();
            vit_counter.fetch_add(viterbi_residues(&sub_windows) as u64, Ordering::Relaxed);
            for w in sub_windows {
                // C's FM Crick frame starts at zero. Convert to the same
                // one-based target positions used for FASTA before reporting
                // and transforming back to the forward strand.
                let abs_n = msv_start + w.n - 1 + usize::from(msv.fm_n >= 0 && msv.complement);
                let fm_n = if msv.fm_n >= 0 {
                    msv.fm_n + w.n as i64 - 1
                } else {
                    -1
                };
                vit_windows.push((
                    ssv_longtarget::HmmWindow {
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
                    },
                    false,
                ));
            }
            if let Some(last) = vit_windows[group_start..].last_mut() {
                last.1 = true;
            }
        }
    }
    if vit_windows.is_empty() {
        return Ok(Vec::new());
    }

    // Phase 2: Run full pipeline on each window
    let mut all_hits = Vec::new();
    let mut lgm = gm.clone();
    let mut lth = TopHits::new();
    let mut win_sq = Sequence {
        name: sq.name.clone(),
        acc: sq.acc.clone(),
        desc: sq.desc.clone(),
        ..Sequence::new()
    };
    // Track fwd overlap carried from previous F3-passing window, matching
    // C p7_pipeline.c:1335-1337 + 1649-1654.
    let mut fwd_overlap: usize = 0;

    for (win_idx, (win, group_end)) in vit_windows.iter().enumerate() {
        let win_start = win.n;
        let win_end = (win.n + win.length).saturating_sub(1).min(sq.n);
        // A nonempty window can contain a local alignment even if it is
        // shorter than the model, for example when clipped at a target end.
        if win.length == 0 || win_end < win_start {
            fwd_overlap = 0;
            continue;
        }
        let win_len = win_end - win_start + 1;

        // Create window sub-sequence
        if let Some(ctx) = fm_context.filter(|_| win.fm_n >= 0) {
            if fm_convert_range_to_dsq_into(
                ctx.record,
                ctx.ambiguities,
                win.fm_n as usize,
                win_len,
                win.complement,
                true,
                &mut win_sq.dsq,
            )
            .is_none()
            {
                fwd_overlap = 0;
                continue;
            }
        } else {
            let Some(residues) = sq.dsq.get(win_start..=win_end) else {
                fwd_overlap = 0;
                continue;
            };
            win_sq.dsq.clear();
            win_sq.dsq.push(DSQ_SENTINEL);
            win_sq.dsq.extend_from_slice(residues);
            win_sq.dsq.push(DSQ_SENTINEL);
        }
        win_sq.n = win_len;
        win_sq.l = win_len;

        // Configure the null model for this Forward window.
        work_bg.set_length(win_len);
        lpli.reset_counts();
        lpli.n_targets = 0;
        lth.hits.clear();

        let ran = lpli.run_with_scan_cutoffs(
            &mut lgm,
            &mut work_om,
            &work_bg,
            hmm,
            &win_sq,
            &mut lth,
            false,
            None,
            fm_rng.as_deref_mut(),
        )?;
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
            if !group_end {
                let (next, _) = &vit_windows[win_idx + 1];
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
            for mut src_hit in lth.hits.drain(..) {
                for mut dom in std::mem::take(&mut src_hit.dcl) {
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

    Ok(all_hits)
}

/// C p7_pipeline.c:1637–1641 uses the previous window's end even when
/// a split tail starts before its predecessor. That can give a negative
/// contribution, so accumulate signed lengths before updating the counter.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn viterbi_residues(windows: &[crate::simd::ssv_longtarget::HmmWindow]) -> i64 {
    let mut previous_end: usize = 0;
    let mut residues = 0;
    for window in windows {
        residues += window.length as i64 - previous_end.saturating_sub(window.n) as i64;
        previous_end = window.n + window.length;
    }
    residues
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
        // C applies the hit's model cutoff independently of the domain
        // cutoff. The latter still controls domain counts and alignment.
        nreported = usize::from(dom.is_reported);
        nincluded = usize::from(dom.is_included);
        if target_reported {
            flags |= crate::tophits::P7_IS_REPORTED;
            if target_included {
                flags |= crate::tophits::P7_IS_INCLUDED;
            }
        } else {
            flags |= crate::tophits::P7_IS_DROPPED;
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

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests {
    use super::*;
    use crate::simd::ssv_longtarget::{split_long_windows, HmmWindow};

    #[test]
    fn viterbi_counts_split_tails_after_all_original_windows_in_a_candidate() {
        let first = HmmWindow {
            n: 1,
            length: 100_000,
            k: 0,
            score: 0.0,
            target_len: 110_000,
            complement: false,
            id: 0,
            fm_n: -1,
            fm_start: -1,
            fm_bwt_len: 0,
        };
        let second = HmmWindow {
            n: 100_001,
            length: 10_000,
            ..first.clone()
        };
        let mut windows = vec![first, second];
        split_long_windows(&mut windows, 80_000, 40_000);
        let spans: Vec<_> = windows.iter().map(|w| (w.n, w.length)).collect();
        assert_eq!(spans, [(1, 80_000), (100_001, 10_000), (40_001, 60_000)]);
        // 80,000 + 10,000 + (60,000 - 70,000 from the preceding window).
        assert_eq!(viterbi_residues(&windows), 80_000);
    }
}
