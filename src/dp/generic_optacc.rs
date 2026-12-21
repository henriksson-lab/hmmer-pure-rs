//! Generic optimal accuracy alignment.
//! Port of generic_optacc.c — finds alignment maximizing expected correct positions.

use crate::dp::gmx::*;
use crate::errors::{HmmerError, HmmerResult};
use crate::profile::*;
use crate::trace::{State, Trace};

/// Precomputed transition "delta" factors for optimal-accuracy DP.
///
/// Each `tdelta` is 1.0 for a finite transition and a tiny positive (`MIN_POSITIVE`)
/// for `-INFINITY`, used to multiplicatively suppress impossible paths while
/// keeping the recursion in probability space.
pub(crate) struct OptAccTDelta {
    td: Vec<[f32; P7P_NTRANS]>,
    x_n_loop: f32,
    x_n_move: f32,
    x_j_loop: f32,
    x_j_move: f32,
    x_c_loop: f32,
    x_e_loop: f32,
    x_e_move: f32,
    esc: f32,
}

impl OptAccTDelta {
    /// Precompute the per-transition delta factors from a profile.
    ///
    /// Recompute these factors if `gm` transitions or alignment mode change;
    /// reusing factors from another profile can change the allowed alignments.
    pub(crate) fn from_profile(gm: &Profile) -> Self {
        let mut td = vec![[0.0_f32; P7P_NTRANS]; gm.m + 1];
        for (k, row) in td.iter_mut().enumerate().take(gm.m + 1) {
            for (s, cell) in row.iter_mut().enumerate().take(P7P_NTRANS) {
                *cell = tdelta(gm.tsc(k, s));
            }
        }

        OptAccTDelta {
            td,
            x_n_loop: tdelta(gm.xsc[P7P_N][P7P_LOOP]),
            x_n_move: tdelta(gm.xsc[P7P_N][P7P_MOVE]),
            x_j_loop: tdelta(gm.xsc[P7P_J][P7P_LOOP]),
            x_j_move: tdelta(gm.xsc[P7P_J][P7P_MOVE]),
            x_c_loop: tdelta(gm.xsc[P7P_C][P7P_LOOP]),
            x_e_loop: tdelta(gm.xsc[P7P_E][P7P_LOOP]),
            x_e_move: tdelta(gm.xsc[P7P_E][P7P_MOVE]),
            esc: if gm.is_local() { 1.0 } else { 0.0 },
        }
    }
}

/// Optimal accuracy decoding: fill step.
///
/// Fills DP matrix `ox` for the OA algorithm of Kall et al. (2005), using a
/// previously computed posterior decoding matrix `pp` for profile `gm`.
/// Returns the OA score: the expected number of correctly decoded positions
/// in the target sequence (≤ L). Counterpart of `p7_GOptimalAccuracy`.
///
/// `pp` must contain linear posterior probabilities for `gm`, such as the
/// output of [`crate::dp::generic_decoding::g_decoding`]. Allocate `ox` for
/// `gm.m` nodes and `pp.l` residues before calling; this routine overwrites
/// its active cells without growing it. The result is an expected residue
/// count, not a log score or a score in bits.
///
/// Returns [`HmmerError::InvalidArg`] if `gm` has no nodes or score tables
/// that do not fit `gm.m` and its alphabet, or if `pp` or `ox` is smaller
/// than `gm.m` by `pp.l`.
pub fn g_optimal_accuracy(gm: &Profile, pp: &Gmx, ox: &mut Gmx) -> HmmerResult<f32> {
    crate::dp::check_profile(gm)?;
    pp.check_fits(gm.m, pp.l)?;
    ox.check_fits(gm.m, pp.l)?;
    Ok(g_optimal_accuracy_unchecked(gm, pp, ox))
}

/// C: p7_GOptimalAccuracy (generic_optacc.c)
///
/// [`g_optimal_accuracy`] without its argument checks, for callers that have
/// already validated them (or built them consistently).
pub(crate) fn g_optimal_accuracy_unchecked(gm: &Profile, pp: &Gmx, ox: &mut Gmx) -> f32 {
    let deltas = OptAccTDelta::from_profile(gm);
    g_optimal_accuracy_with_deltas(gm, pp, ox, &deltas)
}

/// OA fill with caller-provided precomputed transition deltas (avoids reallocation).
///
/// `pp` must contain linear posterior probabilities for `gm`, such as the
/// output of [`crate::dp::generic_decoding::g_decoding`]. Allocate `ox` for
/// `gm.m` nodes and `pp.l` residues before calling; this routine overwrites
/// its active cells without growing it. The result is an expected residue
/// count, not a log score or a score in bits.
/// `deltas` must have been constructed from the current configuration of `gm`.
pub(crate) fn g_optimal_accuracy_with_deltas(
    gm: &Profile,
    pp: &Gmx,
    ox: &mut Gmx,
    deltas: &OptAccTDelta,
) -> f32 {
    let l = pp.l;
    let m = gm.m;
    let pp_w = pp.row_width();
    let ox_w = ox.row_width();
    let pp_stride = pp_w * P7G_NSCELLS;
    let ox_stride = ox_w * P7G_NSCELLS;
    let ppdp = pp.dp_mem.as_ptr();
    let ppx = pp.xmx.as_ptr();
    let oxdp = ox.dp_mem.as_mut_ptr();
    let oxx = ox.xmx.as_mut_ptr();
    let td = deltas.td.as_ptr() as *const f32;

    ox.m = m;
    ox.l = l;

    let x_n_loop = deltas.x_n_loop;
    let x_n_move = deltas.x_n_move;
    let x_j_loop = deltas.x_j_loop;
    let x_j_move = deltas.x_j_move;
    let x_c_loop = deltas.x_c_loop;
    let x_e_loop = deltas.x_e_loop;
    let x_e_move = deltas.x_e_move;

    // Initialize row 0
    let esc = deltas.esc;

    unsafe {
        *oxx.add(P7G_N) = 0.0;
        *oxx.add(P7G_B) = 0.0;
        *oxx.add(P7G_E) = f32::NEG_INFINITY;
        *oxx.add(P7G_C) = f32::NEG_INFINITY;
        *oxx.add(P7G_J) = f32::NEG_INFINITY;
        for k in 0..=m {
            let idx = k * P7G_NSCELLS;
            *oxdp.add(idx + P7G_M) = f32::NEG_INFINITY;
            *oxdp.add(idx + P7G_I) = f32::NEG_INFINITY;
            *oxdp.add(idx + P7G_D) = f32::NEG_INFINITY;
        }

        for i in 1..=l {
            let row = i * ox_stride;
            let prev = row - ox_stride;
            let pp_row = i * pp_stride;
            let xrow = i * P7G_NXCELLS;
            let xprev = xrow - P7G_NXCELLS;

            *oxdp.add(row + P7G_M) = f32::NEG_INFINITY;
            *oxdp.add(row + P7G_I) = f32::NEG_INFINITY;
            *oxdp.add(row + P7G_D) = f32::NEG_INFINITY;
            *oxx.add(xrow + P7G_E) = f32::NEG_INFINITY;

            for k in 1..m {
                let k3 = k * P7G_NSCELLS;
                let pk3 = (k - 1) * P7G_NSCELLS;
                let tprev = (k - 1) * P7P_NTRANS;
                let tcur = k * P7P_NTRANS;
                let pp_m = *ppdp.add(pp_row + k3 + P7G_M);

                let sc = cmax(
                    cmax(
                        *td.add(tprev + P7P_MM) * (*oxdp.add(prev + pk3 + P7G_M) + pp_m),
                        *td.add(tprev + P7P_IM) * (*oxdp.add(prev + pk3 + P7G_I) + pp_m),
                    ),
                    cmax(
                        *td.add(tprev + P7P_DM) * (*oxdp.add(prev + pk3 + P7G_D) + pp_m),
                        *td.add(tprev + P7P_BM) * (*oxx.add(xprev + P7G_B) + pp_m),
                    ),
                );
                *oxdp.add(row + k3 + P7G_M) = sc;

                *oxx.add(xrow + P7G_E) = cmax(*oxx.add(xrow + P7G_E), esc * sc);

                let pp_i = *ppdp.add(pp_row + k3 + P7G_I);
                let mi = *td.add(tcur + P7P_MI) * (*oxdp.add(prev + k3 + P7G_M) + pp_i);
                let ii = *td.add(tcur + P7P_II) * (*oxdp.add(prev + k3 + P7G_I) + pp_i);
                *oxdp.add(row + k3 + P7G_I) = cmax(mi, ii);

                let md = *td.add(tprev + P7P_MD) * *oxdp.add(row + pk3 + P7G_M);
                let dd = *td.add(tprev + P7P_DD) * *oxdp.add(row + pk3 + P7G_D);
                *oxdp.add(row + k3 + P7G_D) = cmax(md, dd);
            }

            let m3 = m * P7G_NSCELLS;
            let pm3 = (m - 1) * P7G_NSCELLS;
            let tm = (m - 1) * P7P_NTRANS;
            let pp_m = *ppdp.add(pp_row + m3 + P7G_M);
            let sc = cmax(
                cmax(
                    *td.add(tm + P7P_MM) * (*oxdp.add(prev + pm3 + P7G_M) + pp_m),
                    *td.add(tm + P7P_IM) * (*oxdp.add(prev + pm3 + P7G_I) + pp_m),
                ),
                cmax(
                    *td.add(tm + P7P_DM) * (*oxdp.add(prev + pm3 + P7G_D) + pp_m),
                    *td.add(tm + P7P_BM) * (*oxx.add(xprev + P7G_B) + pp_m),
                ),
            );
            *oxdp.add(row + m3 + P7G_M) = sc;
            *oxdp.add(row + m3 + P7G_I) = f32::NEG_INFINITY;

            let md = *td.add(tm + P7P_MD) * *oxdp.add(row + pm3 + P7G_M);
            let dd = *td.add(tm + P7P_DD) * *oxdp.add(row + pm3 + P7G_D);
            *oxdp.add(row + m3 + P7G_D) = cmax(md, dd);

            *oxx.add(xrow + P7G_E) = cmax(
                *oxx.add(xrow + P7G_E),
                cmax(*oxdp.add(row + m3 + P7G_M), *oxdp.add(row + m3 + P7G_D)),
            );

            let pp_n = *ppx.add(xrow + P7G_N);
            let pp_j = *ppx.add(xrow + P7G_J);
            let pp_c = *ppx.add(xrow + P7G_C);

            let j = cmax(
                x_j_loop * (*oxx.add(xprev + P7G_J) + pp_j),
                x_e_loop * *oxx.add(xrow + P7G_E),
            );
            *oxx.add(xrow + P7G_J) = j;

            let c = cmax(
                x_c_loop * (*oxx.add(xprev + P7G_C) + pp_c),
                x_e_move * *oxx.add(xrow + P7G_E),
            );
            *oxx.add(xrow + P7G_C) = c;

            let n = x_n_loop * (*oxx.add(xprev + P7G_N) + pp_n);
            *oxx.add(xrow + P7G_N) = n;

            let b = cmax(
                x_n_move * *oxx.add(xrow + P7G_N),
                x_j_move * *oxx.add(xrow + P7G_J),
            );
            *oxx.add(xrow + P7G_B) = b;
        }

        *oxx.add(l * P7G_NXCELLS + P7G_C)
    }
}

/// Optimal accuracy decoding: traceback.
///
/// Recovers the OA alignment from a filled OA matrix `ox` and the posterior
/// matrix `pp`, returning a `Trace` annotated for posterior-probability
/// labelling. Counterpart of `p7_GOATrace`.
///
/// Use the same `gm` and posterior matrix `pp` that produced `ox` through
/// [`g_optimal_accuracy`]. Model-node and emitted-residue coordinates in the
/// returned trace are 1-based; its posterior annotations are probabilities.
///
/// Returns [`HmmerError::InvalidArg`] if `gm` has no nodes or score tables
/// that do not fit `gm.m` and its alphabet, if `pp` or `ox` is smaller than
/// `gm.m` by `ox.l`, or if `ox` does not hold a traceable OA matrix.
pub fn g_oa_trace(gm: &Profile, pp: &Gmx, ox: &Gmx) -> HmmerResult<Trace> {
    crate::dp::check_profile(gm)?;
    pp.check_fits(gm.m, ox.l)?;
    ox.check_fits(gm.m, ox.l)?;
    g_oa_trace_unchecked(gm, pp, ox)
}

/// C: p7_GOATrace (generic_optacc.c)
///
/// [`g_oa_trace`] without its matrix-size checks, for callers that sized
/// the matrices themselves. A path that would step outside the matrix (only
/// possible for an `ox` that OA did not fill) is reported as an error.
pub(crate) fn g_oa_trace_unchecked(gm: &Profile, pp: &Gmx, ox: &Gmx) -> HmmerResult<Trace> {
    let bad = || HmmerError::InvalidArg("OA matrix has no valid traceback".into());
    let mut tr = Trace::new();
    let mut i = ox.l;
    let mut k = 0usize;
    let mut sprv = State::C;

    tr.append_with_pp(State::T, 0, i, 0.0);
    tr.append_with_pp(State::C, 0, i, 0.0);

    while sprv != State::S {
        let scur = match sprv {
            State::M => {
                if i == 0 || k == 0 {
                    return Err(bad());
                }
                let s = select_m(gm, ox, i, k);
                k -= 1;
                i -= 1;
                s
            }
            State::D => {
                if k == 0 {
                    return Err(bad());
                }
                let s = select_d(gm, ox, i, k);
                k -= 1;
                s
            }
            State::I => {
                if i == 0 {
                    return Err(bad());
                }
                let s = select_i(gm, ox, i, k);
                i -= 1;
                s
            }
            State::N => select_n(i),
            State::C | State::J if i == 0 => return Err(bad()),
            State::C => select_c(gm, pp, ox, i),
            State::J => select_j(gm, pp, ox, i),
            State::E => select_e(gm, ox, i, &mut k),
            State::B => select_b(gm, ox, i),
            _ => State::S,
        };

        let postprob = get_postprob(pp, scur, sprv, k, i);
        tr.append_with_pp(scur, k, i, postprob);

        if matches!(scur, State::N | State::J | State::C) && scur == sprv {
            i = i.checked_sub(1).ok_or_else(bad)?;
        }
        sprv = scur;
    }

    tr.m = gm.m;
    tr.l = ox.l;
    tr.reverse_traceback();
    Ok(tr)
}

/// Map a log-space transition score to its OA multiplicative delta:
/// finite -> 1.0, `-INFINITY` -> tiny positive (suppresses impossible path).
#[inline]
fn tdelta(tsc: f32) -> f32 {
    if tsc == f32::NEG_INFINITY {
        f32::MIN_POSITIVE
    } else {
        1.0
    }
}

/// Branchless max for `f32` (no NaN handling); used in hot OA inner loop.
#[inline]
fn cmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// OA traceback: predecessor selector for an `M_k` cell at position `i`.
#[inline]
fn select_m(gm: &Profile, ox: &Gmx, i: usize, k: usize) -> State {
    let paths = [
        tdelta(gm.tsc(k - 1, P7P_MM)) * ox.mmx(i - 1, k - 1),
        tdelta(gm.tsc(k - 1, P7P_IM)) * ox.imx(i - 1, k - 1),
        tdelta(gm.tsc(k - 1, P7P_DM)) * ox.dmx(i - 1, k - 1),
        tdelta(gm.tsc(k - 1, P7P_BM)) * ox.xmx(i - 1, P7G_B),
    ];
    let states = [State::M, State::I, State::D, State::B];
    states[argmax_first(&paths)]
}

/// OA traceback: predecessor selector for a `D_k` cell.
#[inline]
fn select_d(gm: &Profile, ox: &Gmx, i: usize, k: usize) -> State {
    let md = tdelta(gm.tsc(k - 1, P7P_MD)) * ox.mmx(i, k - 1);
    let dd = tdelta(gm.tsc(k - 1, P7P_DD)) * ox.dmx(i, k - 1);
    if md >= dd {
        State::M
    } else {
        State::D
    }
}

/// OA traceback: predecessor selector for an `I_k` cell at position `i`.
#[inline]
fn select_i(gm: &Profile, ox: &Gmx, i: usize, k: usize) -> State {
    let mi = tdelta(gm.tsc(k, P7P_MI)) * ox.mmx(i - 1, k);
    let ii = tdelta(gm.tsc(k, P7P_II)) * ox.imx(i - 1, k);
    if mi >= ii {
        State::M
    } else {
        State::I
    }
}

/// OA traceback: N-state predecessor (S at the start, otherwise N).
#[inline]
fn select_n(i: usize) -> State {
    if i == 0 {
        State::S
    } else {
        State::N
    }
}

/// OA traceback: C-state predecessor (C loop vs E move).
#[inline]
fn select_c(gm: &Profile, pp: &Gmx, ox: &Gmx, i: usize) -> State {
    let c_loop = tdelta(gm.xsc[P7P_C][P7P_LOOP]) * (ox.xmx(i - 1, P7G_C) + pp.xmx(i, P7G_C));
    let e_move = tdelta(gm.xsc[P7P_E][P7P_MOVE]) * ox.xmx(i, P7G_E);
    if c_loop > e_move {
        State::C
    } else {
        State::E
    }
}

/// OA traceback: J-state predecessor (J loop vs E loop).
#[inline]
fn select_j(gm: &Profile, pp: &Gmx, ox: &Gmx, i: usize) -> State {
    let j_loop = tdelta(gm.xsc[P7P_J][P7P_LOOP]) * (ox.xmx(i - 1, P7G_J) + pp.xmx(i, P7G_J));
    let e_loop = tdelta(gm.xsc[P7P_E][P7P_LOOP]) * ox.xmx(i, P7G_E);
    if j_loop > e_loop {
        State::J
    } else {
        State::E
    }
}

/// OA traceback: E-state predecessor. For glocal returns `M_M` or `D_M`; for
/// local scans all `k` to find the max-scoring `M_k`/`D_k`. Writes the chosen
/// `k` into `ret_k`.
#[inline]
fn select_e(gm: &Profile, ox: &Gmx, i: usize, ret_k: &mut usize) -> State {
    if !gm.is_local() {
        *ret_k = gm.m;
        return if ox.mmx(i, gm.m) >= ox.dmx(i, gm.m) {
            State::M
        } else {
            State::D
        };
    }

    let mut max = f32::NEG_INFINITY;
    let mut smax = State::M;
    let mut kmax = 1usize;
    for k in 1..=gm.m {
        if ox.mmx(i, k) >= max {
            max = ox.mmx(i, k);
            smax = State::M;
            kmax = k;
        }
        if ox.dmx(i, k) > max {
            max = ox.dmx(i, k);
            smax = State::D;
            kmax = k;
        }
    }
    *ret_k = kmax;
    smax
}

/// OA traceback: B-state predecessor (N move vs J move).
#[inline]
fn select_b(gm: &Profile, ox: &Gmx, i: usize) -> State {
    let n_move = tdelta(gm.xsc[P7P_N][P7P_MOVE]) * ox.xmx(i, P7G_N);
    let j_move = tdelta(gm.xsc[P7P_J][P7P_MOVE]) * ox.xmx(i, P7G_J);
    if n_move > j_move {
        State::N
    } else {
        State::J
    }
}

/// Return the index of the strict maximum, ties broken to the first occurrence.
#[inline]
fn argmax_first(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_val = values[0];
    for (idx, &val) in values.iter().enumerate().skip(1) {
        if val > best_val {
            best = idx;
            best_val = val;
        }
    }
    best
}

/// Look up the posterior probability for a trace position.
///
/// Faithful port of `get_postprob()` in generic_optacc.c, including its C
/// switch fall-through: M emits `MMX(i,k)`, I emits `IMX(i,k)`; the special
/// states N/C/J contribute their `XMX` posterior only on a self-loop
/// (`sprv == scur`), otherwise (and for every other state) the result is 0.0.
///
/// `scur` is the current trace state and `sprv` the preceding state. `i` is
/// a 1-based residue coordinate and `k` a 1-based model-node coordinate for
/// M/I states. `pp` must hold linear posterior probabilities.
pub(crate) fn get_postprob(pp: &Gmx, scur: State, sprv: State, k: usize, i: usize) -> f32 {
    match scur {
        State::M => pp.mmx(i, k),
        State::I => pp.imx(i, k),
        // C fall-through: N/C/J return the special-state PP only when sprv==scur,
        // otherwise execution falls through to `default: return 0.0`.
        State::N if sprv == scur => pp.xmx(i, P7G_N),
        State::C if sprv == scur => pp.xmx(i, P7G_C),
        State::J if sprv == scur => pp.xmx(i, P7G_J),
        _ => 0.0,
    }
}

/// Convert a posterior probability to a display character, matching Easel's
/// rule: `<0` -> `.`, `>=0.95` -> `*`, else the nearest digit `0..9`.
pub fn pp_to_char(pp: f32) -> char {
    if pp < 0.0 {
        '.'
    } else if pp >= 0.95 {
        '*'
    } else {
        let n = ((pp + 0.05) * 10.0) as u32;
        char::from_digit(n.min(9), 10).unwrap_or('0')
    }
}
