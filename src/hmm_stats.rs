//! Model summaries: `hmmstat`'s statistics and `hmmlogo`'s logo heights.
//!
//! C: hmmstat.c (with p7_MeanMatchInfo, p7_MeanMatchRelativeEntropy,
//! p7_MeanPositionRelativeEntropy, p7_hmm_CompositionKLD from
//! hmmer/src/p7_hmm.c) and hmmlogo.c (hmmlogo_RelativeEntropy*,
//! hmmlogo_ScoreHeights, hmmlogo_IndelValues). Moved from the CLI files.

use crate::bg::Bg;
use crate::errors::HmmerResult;
use crate::hmm::{Hmm, DM, II, IM, MI, MM};
use crate::profile;
use crate::util::cmath::{c_log_f64, ESL_CONST_LOG2, ESL_CONST_LOG2R};
use crate::util::vectorops::{f_rel_entropy_c, f_sum};

/// One row of `hmmstat`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HmmStats {
    /// Number of sequences the model was built from.
    pub nseq: i32,
    /// Effective number of sequences.
    pub eff_nseq: f32,
    /// Model length.
    pub m: usize,
    /// Mean relative entropy of the match emissions, bits (`relent`).
    pub relative_entropy: f32,
    /// Mean information content of the match emissions, bits (`info`).
    pub information: f32,
    /// Mean positional relative entropy, emissions and transitions (`p relE`).
    pub position_relative_entropy: f32,
    /// Kullback-Leibler divergence of the model composition from the
    /// background (`compKL`).
    pub composition_kl: f32,
}

/// The `hmmstat` statistics of `hmm`, against the default background.
///
/// C: the per-model body of hmmstat.c `main`.
pub fn hmm_stats(hmm: &Hmm) -> HmmerResult<HmmStats> {
    let (stats, _) = calculate_stats(hmm, false)?;
    Ok(stats)
}

/// Keep the C positional statistic in double precision for report formatting.
#[cfg(feature = "cli")]
pub(crate) fn hmm_stats_for_cli(hmm: &Hmm) -> HmmerResult<(HmmStats, f64)> {
    calculate_stats(hmm, true)
}

fn calculate_stats(hmm: &Hmm, c_report: bool) -> HmmerResult<(HmmStats, f64)> {
    let bg = background(hmm)?;
    let occupancy = profile::hmm_calculate_occupancy(hmm);
    let position_relative_entropy = mean_position_relative_entropy(hmm, &bg, &occupancy, c_report);
    let stats = HmmStats {
        nseq: hmm.nseq,
        eff_nseq: hmm.eff_nseq,
        m: hmm.m,
        relative_entropy: crate::model_build::mean_match_relative_entropy(hmm, &bg),
        information: mean_match_info(hmm, &bg),
        position_relative_entropy: position_relative_entropy as f32,
        composition_kl: composition_kld(hmm, &bg, &occupancy),
    };
    Ok((stats, position_relative_entropy))
}

/// The default background of `hmm`'s alphabet, after checking the model's
/// dimensions (the statistics index its tables by `m` and `abc_k`).
fn background(hmm: &Hmm) -> HmmerResult<Bg> {
    Ok(Bg::new(&hmm.check_shape()?))
}

/// How `hmmlogo` sizes the letters of each position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogoHeight {
    /// Stack height = relative entropy; every letter shown
    /// (`--height_relent_all`, default).
    #[default]
    RelentAll,
    /// Stack height = relative entropy; only letters above background
    /// (`--height_relent_abovebg`).
    RelentAboveBg,
    /// Letter height = its score (`--height_score`).
    Score,
}

/// One logo position.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LogoPosition {
    /// Relative entropy of the position, bits.
    pub relative_entropy: f32,
    /// Height of each canonical residue, in alphabet order.
    pub heights: Vec<f32>,
    /// Probability of an insertion after this position (0 for the last).
    pub insert_probability: f32,
    /// Expected insertion length after this position (0 for the last).
    pub insert_length: f32,
    /// Probability the position is occupied (not deleted).
    pub occupancy: f32,
}

/// What `hmmlogo` prints for a model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LogoData {
    /// The largest possible stack height for the background (relative-
    /// entropy modes).
    pub max_height: f32,
    /// Positions 1..=M.
    pub positions: Vec<LogoPosition>,
}

/// The logo of `hmm`.
///
/// C: hmmlogo.c `main` (residue heights, then indel values).
pub fn logo_data(hmm: &Hmm, height: LogoHeight) -> HmmerResult<LogoData> {
    let bg = background(hmm)?;
    let occupancy = profile::hmm_calculate_occupancy(hmm);
    let positions = (1..=hmm.m)
        .map(|node| {
            let (relative_entropy, heights) = residue_heights(hmm, &bg, node, height);
            let (insert_probability, insert_length) = if node == hmm.m {
                (0.0, 0.0)
            } else {
                (hmm.t[node][MI], 1.0 / (1.0 - hmm.t[node][II]))
            };
            LogoPosition {
                relative_entropy,
                heights,
                insert_probability,
                insert_length,
                occupancy: occupancy.get(node).copied().unwrap_or(0.0),
            }
        })
        .collect();
    Ok(LogoData {
        max_height: max_height(&bg),
        positions,
    })
}

/// Mean information content per match emission.
fn mean_match_info(h: &crate::Hmm, bg: &Bg) -> f32 {
    fn entropy(probabilities: &[f32]) -> f32 {
        let mut value = 0.0_f32;
        for &p in probabilities {
            if p > 0.0 {
                value -= p * c_log_f64(p as f64) as f32 * (ESL_CONST_LOG2R as f32);
            }
        }
        value
    }

    let bg_entropy = entropy(&bg.f[..h.abc_k]);
    let mut sum = 0.0_f32;
    for row in &h.mat[1..=h.m] {
        sum += bg_entropy - entropy(&row[..h.abc_k]);
    }
    sum / h.m as f32
}

/// Mean position-wise relative entropy.
fn mean_position_relative_entropy(h: &crate::Hmm, bg: &Bg, mocc: &[f32], c_report: bool) -> f64 {
    let occ_sum = f_sum(&mocc[1..=h.m]);
    if !c_report && occ_sum <= 0.0 {
        return 0.0;
    }

    let mut mre = 0.0_f64;
    for (node, &occ) in mocc.iter().enumerate().take(h.m + 1).skip(1) {
        let relative_entropy = f_rel_entropy_c(&h.mat[node][..h.abc_k], &bg.f[..h.abc_k]);
        mre += if c_report {
            (occ * relative_entropy) as f64
        } else {
            occ as f64 * relative_entropy as f64
        };
    }
    mre /= occ_sum as f64;

    let trans_occ_sum = f_sum(&mocc[2..=h.m]);
    if !c_report && trans_occ_sum <= 0.0 {
        return mre;
    }

    let mut tre = 0.0_f64;
    for node in 2..=h.m {
        if c_report {
            // C multiplies the occupancy by MM or MI in float, then uses
            // an unguarded double log of each float ratio. Zero transitions
            // can therefore make the reported statistic nonfinite.
            let prev = mocc[node - 1];
            let transitions = &h.t[node - 1];
            let log_ratio = |t: usize| c_log_f64((transitions[t] / bg.p1) as f64);
            let xm = (prev * transitions[MM]) as f64 * log_ratio(MM);
            let xi = (prev * transitions[MI]) as f64 * (log_ratio(MM) + log_ratio(IM));
            let xd = (1.0 - prev as f64) * transitions[DM] as f64 * log_ratio(DM);
            tre += (xm + xi + xd) / ESL_CONST_LOG2;
            continue;
        }
        let prev_occ = mocc[node - 1] as f64;
        let p1 = bg.p1 as f64;
        let mm = h.t[node - 1][MM] as f64;
        let mi = h.t[node - 1][MI] as f64;
        let im = h.t[node - 1][IM] as f64;
        let dm = h.t[node - 1][DM] as f64;

        let xm = prev_occ * log_ratio_term(mm, p1);
        let xi = prev_occ * mi * (safe_ln_ratio(mm, p1) + safe_ln_ratio(im, p1));
        let xd = (1.0 - prev_occ) * log_ratio_term(dm, p1);
        tre += (xm + xi + xd) / ESL_CONST_LOG2;
    }
    tre /= trans_occ_sum as f64;

    mre + tre
}

/// KL divergence between model composition and background.
fn composition_kld(h: &crate::Hmm, bg: &Bg, mocc: &[f32]) -> f32 {
    let mut avg = vec![0.0_f32; h.abc_k];
    for (node, &occ) in mocc.iter().enumerate().take(h.m + 1).skip(1) {
        for (x, value) in avg.iter_mut().enumerate().take(h.abc_k) {
            *value += h.mat[node][x] * occ;
        }
    }

    let sum: f32 = avg.iter().sum();
    if sum <= 0.0 {
        return 0.0;
    }
    for p in &mut avg {
        *p /= sum;
    }

    rel_entropy(&avg, &bg.f[..h.abc_k]) as f32
}

fn rel_entropy(p: &[f32], q: &[f32]) -> f64 {
    p.iter()
        .zip(q.iter())
        .filter_map(|(&px, &qx)| {
            if px > 0.0 && qx > 0.0 {
                Some((px as f64) * c_log_f64((px as f64) / (qx as f64)) * ESL_CONST_LOG2R)
            } else {
                None
            }
        })
        .sum()
}

fn log_ratio_term(p: f64, q: f64) -> f64 {
    if p > 0.0 && q > 0.0 {
        p * c_log_f64(p / q)
    } else {
        0.0
    }
}

fn safe_ln_ratio(p: f64, q: f64) -> f64 {
    if p > 0.0 && q > 0.0 {
        c_log_f64(p / q)
    } else {
        0.0
    }
}

fn max_height(bg: &Bg) -> f32 {
    let min_p =
        bg.f.iter()
            .copied()
            .filter(|p| *p > 0.0)
            .fold(1.0_f32, f32::min);
    (c_log_f64(1.0 / min_p as f64) * ESL_CONST_LOG2R) as f32
}

fn residue_heights(hmm: &crate::Hmm, bg: &Bg, node: usize, mode: LogoHeight) -> (f32, Vec<f32>) {
    let k = hmm.abc_k;
    let mut relent = 0.0_f32;
    let mut above_bg_prob_sum = 0.0_f32;

    for x in 0..k {
        let p = hmm.mat[node][x];
        if p > 0.0 && bg.f[x] > 0.0 {
            let logodds = (c_log_f64((p / bg.f[x]) as f64) * ESL_CONST_LOG2R) as f32;
            relent += p * logodds;
            if logodds > 0.0 {
                above_bg_prob_sum += p;
            }
        }
    }

    let mut heights = vec![0.0_f32; k];
    for (x, height) in heights.iter_mut().enumerate().take(k) {
        let p = hmm.mat[node][x];
        // C's hmmlogo_ScoreHeights (hmmlogo.c:108-116) computes log(p/bg)
        // UNCONDITIONALLY — no guard on p — so a zero match emission yields
        // log(0) = -inf, which prints as "  -inf" under %6.3f. The two relent
        // modes (hmmlogo.c:48-50, 86-92) instead leave height at 0.0 when
        // p == 0, so they keep the guard.
        if mode == LogoHeight::Score {
            *height = (c_log_f64((p / bg.f[x]) as f64) * ESL_CONST_LOG2R) as f32;
            continue;
        }
        if p <= 0.0 || bg.f[x] <= 0.0 {
            continue;
        }
        let logodds = (c_log_f64((p / bg.f[x]) as f64) * ESL_CONST_LOG2R) as f32;
        *height = match mode {
            LogoHeight::RelentAll => relent * p,
            LogoHeight::RelentAboveBg => {
                if logodds > 0.0 && above_bg_prob_sum > 0.0 {
                    relent * p / above_bg_prob_sum
                } else {
                    0.0
                }
            }
            LogoHeight::Score => 0.0, // handled above
        };
    }

    (relent, heights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::{Alphabet, AlphabetType};
    use crate::hmm::{DD, MD};
    use crate::model_build::mean_match_relative_entropy;

    fn two_node_hmm() -> Hmm {
        let mut h = Hmm::new(2, AlphabetType::Amino, 20);
        h.name = "toy".to_string();
        h.nseq = 2;
        h.eff_nseq = 2.0;
        h.t[0][MM] = 0.8;
        h.t[0][MI] = 0.0;
        h.t[0][MD] = 0.2;
        h.t[1][MM] = 0.7;
        h.t[1][MI] = 0.1;
        h.t[1][MD] = 0.2;
        h.t[1][IM] = 0.6;
        h.t[1][II] = 0.4;
        h.t[1][DM] = 0.5;
        h.t[1][DD] = 0.5;

        for node in 1..=2 {
            for x in 0..20 {
                h.mat[node][x] = 0.01;
                h.ins[node][x] = 0.05;
            }
        }
        h.mat[1][0] = 0.81;
        h.mat[2][1] = 0.81;
        h
    }

    #[test]
    fn position_relative_entropy_is_not_plain_match_average_when_transitions_matter() {
        let abc = Alphabet::amino();
        let bg = Bg::new(&abc);
        let h = two_node_hmm();

        let match_re = mean_match_relative_entropy(&h, &bg);
        let pos_re =
            mean_position_relative_entropy(&h, &bg, &profile::hmm_calculate_occupancy(&h), false);

        assert!((pos_re - match_re as f64).abs() > 0.001);
    }

    #[test]
    fn composition_kld_recomputes_occupancy_weighted_match_composition() {
        let abc = Alphabet::amino();
        let bg = Bg::new(&abc);
        let h = two_node_hmm();

        let kld = composition_kld(&h, &bg, &profile::hmm_calculate_occupancy(&h));

        assert!(kld > 0.0);
    }

    /// hmmlogo F1: in Score mode a zero match emission must yield -inf
    /// (C's hmmlogo_ScoreHeights computes log(p/bg) unguarded). The two relent
    /// modes keep the p<=0 guard and leave the height at 0.0, matching C.
    #[test]
    fn hmmlogo_score_mode_zero_emission_is_neg_inf() {
        let abc = Alphabet::amino();
        let bg = Bg::new(&abc);
        let k = abc.k;

        // One node, residue 0 has zero emission, residue 1 has a nonzero prob.
        let mut hmm = crate::Hmm::new(1, AlphabetType::Amino, k);
        hmm.mat[1][0] = 0.0;
        hmm.mat[1][1] = 1.0;

        let (_relent, heights) = residue_heights(&hmm, &bg, 1, LogoHeight::Score);
        assert!(
            heights[0].is_infinite() && heights[0] < 0.0,
            "score-mode zero emission should be -inf, got {}",
            heights[0]
        );
        assert!(heights[1].is_finite());

        // Relent modes keep the guard: zero emission stays 0.0 (finite).
        let (_r, h_all) = residue_heights(&hmm, &bg, 1, LogoHeight::RelentAll);
        assert_eq!(h_all[0], 0.0);
        let (_r, h_bg) = residue_heights(&hmm, &bg, 1, LogoHeight::RelentAboveBg);
        assert_eq!(h_bg[0], 0.0);
    }
}
