//! Generic stochastic traceback — sample alignment from Forward distribution.
//! Port of generic_stotrace.c p7_GStochasticTrace().

#![allow(clippy::needless_range_loop)]

use crate::alphabet::Dsq;
use crate::dp::gmx::*;
use crate::profile::*;
use crate::trace::{State, Trace};
use crate::util::cmath::c_expf_to_f32;
use crate::util::random::MersenneTwister;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::oprofile::*;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::probmx::{ProbMx, PXB, PXC, PXE, PXJ, PXN};

/// Sample a stochastic traceback directly from a SIMD probability-space Forward matrix.
///
/// Convenience wrapper that allocates a `Trace` and forwards to
/// `stochastic_trace_pmx_into`. Works on the striped `ProbMx` produced by the
/// SIMD Forward parser.
///
/// `l` is the target length in residues. `ox` must store the full Forward
/// DP matrix for that target and `om`; a parser-only matrix lacks the core
/// cells needed for traceback. The call advances `rng`. Trace residue and
/// model-node coordinates are 1-based.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub fn stochastic_trace_pmx(
    rng: &mut MersenneTwister,
    l: usize,
    om: &OProfile,
    ox: &ProbMx,
) -> Trace {
    let mut tr = Trace::new();
    stochastic_trace_pmx_into(rng, l, om, ox, &mut tr);
    tr
}

/// In-place stochastic traceback from a SIMD probability-space Forward matrix.
///
/// Samples one path from the posterior alignment distribution and appends it
/// to `tr` (which is cleared first). Reverses the appended states so the
/// trace reads `S..T` on return.
///
/// `l` is the target length in residues. `ox` must store the full Forward
/// DP matrix for that target and `om`; a parser-only matrix lacks the core
/// cells needed for traceback. The call advances `rng`. Trace residue and
/// model-node coordinates are 1-based.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub fn stochastic_trace_pmx_into(
    rng: &mut MersenneTwister,
    l: usize,
    om: &OProfile,
    ox: &ProbMx,
    tr: &mut Trace,
) {
    tr.clear();
    let mut i = l;
    let mut k = 0usize;
    tr.append(State::T, k, i);
    tr.append(State::C, k, i);
    let mut s0 = State::C;

    while s0 != State::S {
        let s1 = match s0 {
            State::M => {
                let next = select_m_pmx(rng, om, ox, i, k);
                k -= 1;
                i -= 1;
                next
            }
            State::D => {
                let next = select_d_pmx(rng, om, ox, i, k);
                k -= 1;
                next
            }
            State::I => {
                let next = select_i_pmx(rng, om, ox, i, k);
                i -= 1;
                next
            }
            State::N => {
                if i == 0 {
                    State::S
                } else {
                    State::N
                }
            }
            State::C => select_c_pmx(rng, om, ox, i),
            State::J => select_j_pmx(rng, om, ox, i),
            State::E => select_e_pmx(rng, om, ox, i, &mut k),
            State::B => select_b_pmx(rng, om, ox, i),
            _ => State::S,
        };
        tr.append(s1, k, i);
        if matches!(s1, State::N | State::J | State::C) && s1 == s0 {
            i -= 1;
        }
        s0 = s1;
    }

    tr.st.reverse();
    tr.k.reverse();
    tr.i.reverse();
}

/// Striped lookup of a forward-style transition probability at model node `k`,
/// transition kind `t`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn tfv(om: &OProfile, k: usize, t: usize) -> f32 {
    let q = (k - 1) % nqf(om.m);
    let lane = (k - 1) / nqf(om.m);
    om.tfv[7 * q + t][lane]
}

/// Striped lookup of the D->D transition probability at model node `k`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn tfv_dd(om: &OProfile, k: usize) -> f32 {
    let q = (k - 1) % nqf(om.m);
    let lane = (k - 1) / nqf(om.m);
    om.tfv[7 * nqf(om.m) + q][lane]
}

/// Sample predecessor of `M_k(i)` from {B, M, I, D} weighted by transition probs.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_m_pmx(
    rng: &mut MersenneTwister,
    om: &OProfile,
    ox: &ProbMx,
    i: usize,
    k: usize,
) -> State {
    let prev_k = k - 1;
    let bm = ox.xmx(i - 1, PXB) * tfv(om, k, P7O_BM);
    let mm = if prev_k > 0 {
        ox.mmx(i - 1, prev_k)
    } else {
        0.0
    } * tfv(om, k, P7O_MM);
    let im = if prev_k > 0 {
        ox.imx(i - 1, prev_k)
    } else {
        0.0
    } * tfv(om, k, P7O_IM);
    let dm = if prev_k > 0 {
        ox.dmx(i - 1, prev_k)
    } else {
        0.0
    } * tfv(om, k, P7O_DM);
    match choose_probs(rng, &[bm, mm, im, dm]) {
        0 => State::B,
        1 => State::M,
        2 => State::I,
        _ => State::D,
    }
}

/// Sample predecessor of `D_k(i)` from {M, D}.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_d_pmx(
    rng: &mut MersenneTwister,
    om: &OProfile,
    ox: &ProbMx,
    i: usize,
    k: usize,
) -> State {
    let prev_k = k - 1;
    let md = ox.mmx(i, prev_k) * tfv(om, prev_k, P7O_MD);
    let dd = ox.dmx(i, prev_k) * tfv_dd(om, prev_k);
    if choose_probs(rng, &[md, dd]) == 0 {
        State::M
    } else {
        State::D
    }
}

/// Sample predecessor of `I_k(i)` from {M, I}.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_i_pmx(
    rng: &mut MersenneTwister,
    om: &OProfile,
    ox: &ProbMx,
    i: usize,
    k: usize,
) -> State {
    let mi = ox.mmx(i - 1, k) * tfv(om, k, P7O_MI);
    let ii = ox.imx(i - 1, k) * tfv(om, k, P7O_II);
    if choose_probs(rng, &[mi, ii]) == 0 {
        State::M
    } else {
        State::I
    }
}

/// Sample C-state predecessor (C loop vs E move) from probability-space matrix.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_c_pmx(rng: &mut MersenneTwister, om: &OProfile, ox: &ProbMx, i: usize) -> State {
    let c = ox.xmx(i - 1, PXC) * om.xf[P7O_C][P7O_LOOP];
    let e = ox.xmx(i, PXE) * om.xf[P7O_E][P7O_MOVE] * ox.row_scale[i];
    if choose_probs(rng, &[c, e]) == 0 {
        State::C
    } else {
        State::E
    }
}

/// Sample J-state predecessor (J loop vs E loop) from probability-space matrix.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_j_pmx(rng: &mut MersenneTwister, om: &OProfile, ox: &ProbMx, i: usize) -> State {
    let j = ox.xmx(i - 1, PXJ) * om.xf[P7O_J][P7O_LOOP];
    let e = ox.xmx(i, PXE) * om.xf[P7O_E][P7O_LOOP] * ox.row_scale[i];
    if choose_probs(rng, &[j, e]) == 0 {
        State::J
    } else {
        State::E
    }
}

/// Sample B-state predecessor (N move vs J move) from probability-space matrix.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_b_pmx(rng: &mut MersenneTwister, om: &OProfile, ox: &ProbMx, i: usize) -> State {
    let n = ox.xmx(i, PXN) * om.xf[P7O_N][P7O_MOVE];
    let j = ox.xmx(i, PXJ) * om.xf[P7O_J][P7O_MOVE];
    if choose_probs(rng, &[n, j]) == 0 {
        State::N
    } else {
        State::J
    }
}

/// Sample E-state predecessor: pick a model node `k` and state `M`/`D` whose
/// striped probability mass is proportional to the cell value. Writes chosen
/// `k` into `ret_k`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_e_pmx(
    rng: &mut MersenneTwister,
    om: &OProfile,
    ox: &ProbMx,
    i: usize,
    ret_k: &mut usize,
) -> State {
    let q = nqf(om.m);
    let roll = rng.next_f64();
    let norm = (1.0 / ox.xmx(i, PXE) as f64) as f32;
    let mut sum = 0.0_f64;
    for qi in 0..q {
        for lane in 0..4 {
            let k = lane * q + qi + 1;
            sum += (ox.mmx(i, k) * norm) as f64;
            if roll < sum {
                *ret_k = k;
                return State::M;
            }
        }
        for lane in 0..4 {
            let k = lane * q + qi + 1;
            sum += (ox.dmx(i, k) * norm) as f64;
            if roll < sum {
                *ret_k = k;
                return State::D;
            }
        }
    }
    *ret_k = om.m;
    State::M
}

/// Sample an index from a (non-normalized) probability vector. Probabilities
/// are first normalized in-place (Kahan-summed); ties yield the first index.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn choose_probs(rng: &mut MersenneTwister, probs: &[f32]) -> usize {
    let mut normed = probs.to_vec();
    f_norm(&mut normed);
    let roll = rng.next_f64();
    let mut cumsum = 0.0_f64;
    let total: f64 = normed.iter().map(|&p| p as f64).sum();
    for (idx, &p) in normed.iter().enumerate() {
        cumsum += p as f64;
        if roll < cumsum / total {
            return idx;
        }
    }
    probs.len() - 1
}

/// Normalize a slice to sum to 1.0 using Kahan summation; if the sum is zero,
/// assigns a uniform distribution. Counterpart of Easel's `esl_vec_FNorm`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn f_norm(vec: &mut [f32]) {
    let mut sum = 0.0_f32;
    let mut c = 0.0_f32;
    for &v in vec.iter() {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    if sum != 0.0 {
        for v in vec {
            *v /= sum;
        }
    } else {
        let p = 1.0 / vec.len() as f32;
        for v in vec {
            *v = p;
        }
    }
}

/// Stochastic traceback of a Forward matrix.
///
/// Samples an alignment of digital sequence `dsq` (length `L`) to profile `gm`
/// from the filled Forward DP matrix `gx`. Returns the sampled `Trace`,
/// reversed to read `S..T`. Counterpart of `p7_GStochasticTrace`.
///
/// `l` is the number of residues at `dsq[1..=l]`, excluding sentinels.
/// `gx` must be the full Forward matrix computed for this same sequence
/// and configured `gm`. The call advances `rng`; repeat calls sample
/// additional alignments without modifying `gx`.
pub fn g_stochastic_trace(
    rng: &mut MersenneTwister,
    dsq: &[Dsq],
    l: usize,
    gm: &Profile,
    gx: &Gmx,
) -> Trace {
    let m = gm.m;
    let mut tr = Trace::new();

    // Start from T->C at position L
    tr.append(State::T, 0, 0);
    tr.append(State::C, 0, l);
    let mut i = l;
    let mut cur_state = State::C;
    // Node index of the last appended M/D/I state.
    let mut cur_k = 0usize;

    loop {
        match cur_state {
            State::C => {
                if i == 0 {
                    break;
                }
                // C from C(i-1) or E(i)
                let c_sc = gx.xmx(i - 1, P7G_C) + gm.xsc[P7P_C][P7P_LOOP];
                let e_sc = gx.xmx(i, P7G_E) + gm.xsc[P7P_E][P7P_MOVE];
                if sample_two(rng, c_sc, e_sc) == 0 {
                    tr.append(State::C, 0, i);
                    i -= 1;
                } else {
                    cur_state = State::E;
                    tr.append(State::E, 0, i);
                }
            }
            State::E => {
                // Local E connects from any M_k or any D_k for k=2..M.
                let mut scores = vec![f32::NEG_INFINITY; 2 * m + 1];
                for k in 1..=m {
                    scores[k] = gx.mmx(i, k);
                }
                for k in 2..=m {
                    scores[k + m] = gx.dmx(i, k);
                }
                let choice = sample_from(rng, &scores);
                if choice <= m {
                    let k = choice;
                    cur_state = State::M;
                    cur_k = k;
                    tr.append(State::M, k, i);
                } else {
                    let k = choice - m;
                    cur_state = State::D;
                    cur_k = k;
                    tr.append(State::D, k, i);
                }
            }
            State::M => {
                let k = cur_k;
                // Predecessor scores weighted by transition probabilities
                // (emission score is implicit in the Forward matrix values)
                debug_assert!(i <= dsq.len() - 2, "sequence position out of bounds");
                let bm = gx.xmx(i - 1, P7G_B) + gm.tsc(k - 1, P7P_BM);
                let mm = gx.mmx(i - 1, k - 1) + gm.tsc(k - 1, P7P_MM);
                let im = gx.imx(i - 1, k - 1) + gm.tsc(k - 1, P7P_IM);
                let dm = gx.dmx(i - 1, k - 1) + gm.tsc(k - 1, P7P_DM);
                let choice = sample_from(rng, &[bm, mm, im, dm]);
                i -= 1;
                cur_k = k - 1;
                match choice {
                    0 => {
                        cur_state = State::B;
                        tr.append(State::B, 0, i);
                    }
                    1 => {
                        cur_state = State::M;
                        tr.append(State::M, k - 1, i);
                    }
                    2 => {
                        cur_state = State::I;
                        tr.append(State::I, k - 1, i);
                    }
                    _ => {
                        cur_state = State::D;
                        tr.append(State::D, k - 1, i);
                    }
                }
            }
            State::D => {
                // D connects from M,D at i,k-1 (generic_stotrace.c:120-129).
                // No k<=1 short-circuit in C: D_1 is reachable as an intermediate;
                // its predecessor scores are -inf so it normalizes away, but C still
                // consumes the RNG draw and appends the chosen state at k-1.
                let k = cur_k;
                cur_k = k - 1;
                let md = gx.mmx(i, k - 1) + gm.tsc(k - 1, P7P_MD);
                let dd = gx.dmx(i, k - 1) + gm.tsc(k - 1, P7P_DD);
                if sample_two(rng, md, dd) == 0 {
                    cur_state = State::M;
                    tr.append(State::M, k - 1, i);
                } else {
                    cur_state = State::D;
                    tr.append(State::D, k - 1, i);
                }
            }
            State::I => {
                let k = cur_k;
                if i == 0 {
                    break;
                }
                i -= 1;
                let mi = gx.mmx(i, k) + gm.tsc(k, P7P_MI);
                let ii = gx.imx(i, k) + gm.tsc(k, P7P_II);
                if sample_two(rng, mi, ii) == 0 {
                    cur_state = State::M;
                    tr.append(State::M, k, i);
                } else {
                    cur_state = State::I;
                    tr.append(State::I, k, i);
                }
            }
            State::B => {
                let bn = gx.xmx(i, P7G_N) + gm.xsc[P7P_N][P7P_MOVE];
                let bj = gx.xmx(i, P7G_J) + gm.xsc[P7P_J][P7P_MOVE];
                if sample_two(rng, bn, bj) == 0 {
                    cur_state = State::N;
                    tr.append(State::N, 0, i);
                } else {
                    cur_state = State::J;
                    tr.append(State::J, 0, i);
                }
            }
            State::N => {
                if i == 0 {
                    tr.append(State::S, 0, 0);
                    break;
                }
                tr.append(State::N, 0, i);
                i -= 1;
            }
            State::J => {
                if i == 0 {
                    cur_state = State::E;
                    tr.append(State::E, 0, 0);
                    continue;
                }
                let jj = gx.xmx(i - 1, P7G_J) + gm.xsc[P7P_J][P7P_LOOP];
                let je = gx.xmx(i, P7G_E) + gm.xsc[P7P_E][P7P_LOOP];
                if sample_two(rng, jj, je) == 0 {
                    tr.append(State::J, 0, i);
                    i -= 1;
                } else {
                    cur_state = State::E;
                    tr.append(State::E, 0, i);
                }
            }
            _ => break,
        }

        if tr.n > l + m + 100 {
            break;
        }
    }

    tr.st.reverse();
    tr.k.reverse();
    tr.i.reverse();
    tr
}

/// Kahan-summed max of a slice. Port of `esl_vec_FMax`.
fn f_max(vec: &[f32]) -> f32 {
    let mut best = vec[0];
    for &v in &vec[1..] {
        if v > best {
            best = v;
        }
    }
    best
}

/// Log-sum-exp over a vector. Faithful port of `esl_vec_FLogSum`
/// (hmmer/easel/esl_vectorops.c), including the `> max - 50.` cutoff.
fn f_log_sum(vec: &[f32]) -> f32 {
    let max = f_max(vec);
    if max == f32::INFINITY {
        return f32::INFINITY;
    }
    let mut sum = 0.0_f32;
    for &v in vec {
        if v > max - 50.0 {
            sum += c_expf_to_f32(v - max);
        }
    }
    crate::util::cmath::c_logf_to_f32(sum) + max
}

/// Kahan-summed total. Port of `esl_vec_FSum`.
fn f_sum(vec: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let mut c = 0.0_f32;
    for &v in vec {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// In-place log-space normalization to a probability vector. Faithful port of
/// `esl_vec_FLogNorm` = FLogSum -> FIncrement(-denom) -> FExp -> FNorm.
fn f_log_norm(vec: &mut [f32]) {
    let denom = f_log_sum(vec);
    for v in vec.iter_mut() {
        *v += -denom;
    }
    for v in vec.iter_mut() {
        *v = c_expf_to_f32(*v);
    }
    let sum = f_sum(vec);
    if sum != 0.0 {
        for v in vec.iter_mut() {
            *v /= sum;
        }
    } else {
        let n = vec.len() as f32;
        for v in vec.iter_mut() {
            *v = 1.0 / n;
        }
    }
}

/// Normalize two log-space scores with `esl_vec_FLogNorm` and draw 0/1 with
/// `esl_rnd_FChoose` (= `sample_discrete`). Mirrors C's
/// `esl_vec_FLogNorm(sc,2); esl_rnd_FChoose(r, sc, 2)`.
fn sample_two(rng: &mut MersenneTwister, a: f32, b: f32) -> usize {
    let mut sc = [a, b];
    f_log_norm(&mut sc);
    rng.sample_discrete(&sc)
}

/// Normalize a log-space score vector with `esl_vec_FLogNorm` and draw an index
/// with `esl_rnd_FChoose` (= `sample_discrete`).
fn sample_from(rng: &mut MersenneTwister, scores: &[f32]) -> usize {
    let mut sc = scores.to_vec();
    f_log_norm(&mut sc);
    rng.sample_discrete(&sc)
}
