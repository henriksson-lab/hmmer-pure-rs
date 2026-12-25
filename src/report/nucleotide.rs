//! nhmmer/nhmmscan tabular outputs: --tblout, --dfamtblout, --aliscoresout.
//!
//! C: p7_tophits_TabularTargets (long-target branch), p7_tophits_TabularXfam
//! (Dfam) and p7_tophits_AliScores (hmmer/src/p7_tophits.c). Moved verbatim
//! from `subcmd/nhmmer.rs` (REFACTOR_PLAN.md Phase 1c).

use crate::alphabet::Alphabet;
use crate::output::fmt_evalue;
use crate::profile::Profile;
use crate::util::cmath::c_exp_f64;

#[allow(unused_imports)]
use super::*;

/// Write C-nhmmer-style per-hit tabular output (`--tblout`).
///
/// Mirrors the `long_targets=TRUE` branch of `p7_tophits_TabularTargets` in
/// `hmmer/src/p7_tophits.c:1610`. Emits the header trio, one row per reported
/// hit (target/query name+acc, hmm/ali/env coords, seq length, strand,
/// E-value, score, bias, description), then a footer block with program /
/// version / query file / target file / option settings / cwd / date.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_nhmmer_tblout<W: std::io::Write>(
    f: &mut W,
    qname: &str,
    qacc: Option<&str>,
    th: &crate::tophits::TopHits,
    show_header: bool,
    tail: Option<&TableTail>,
    evalue_scale: f64,
    length_header: &str,
) -> std::io::Result<()> {
    use crate::tophits::P7_IS_REPORTED;
    // Column widths sized dynamically to mirror C p7_tophits.c:1612-1616:
    //   tnamew = ESL_MAX(20, GetMaxNameLength)
    //   qnamew = ESL_MAX(20, strlen(qname))
    //   qaccw  = (qacc != NULL) ? ESL_MAX(10, strlen(qacc)) : 10
    //   taccw  = ESL_MAX(10, GetMaxAccessionLength)
    //   posw   = ESL_MAX(7, GetMaxPositionLength)   (long_targets always true here)
    // All GetMax* helpers iterate over *all* hits (h->unsrt), not just reported.
    let namew = th
        .hits
        .iter()
        .map(|h| h.name.len())
        .max()
        .unwrap_or(0)
        .max(20);
    let qw = qname.len().max(20);
    let qaccw = qacc.map(|s| s.len()).unwrap_or(0).max(10);
    let taccw = th
        .hits
        .iter()
        .map(|h| h.acc.len())
        .max()
        .unwrap_or(0)
        .max(10);
    // p7_tophits_GetMaxPositionLength: max decimal-digit length of iali/jali
    // over hits with dcl[0].iali > 0, min 7.
    let posw = th
        .hits
        .iter()
        .filter_map(|h| h.dcl.first())
        .filter(|d| d.iali > 0)
        .map(|d| {
            let a = d.iali.to_string().len();
            let b = d.jali.to_string().len();
            a.max(b)
        })
        .max()
        .unwrap_or(0)
        .max(7);

    // Mirror C p7_tophits.c:1623: `#%-*s ...` where width=namew-1, value has
    // leading space (` target name`). Net effect: `#` + 19-char field = 20.
    if show_header {
        // C p7_tophits.c:1623 long_targets header:
        //   "#%-*s %-*s %-*s %-*s %s %s %*s %*s %*s %*s %*s %6s %9s %6s %5s  %s\n"
        // widths: tnamew-1, taccw, qnamew, qaccw, then "hmmfrom"/"hmm to" plain,
        // then posw x5, then %6s strand, %9s E-value, %6s score, %5s bias.
        writeln!(
            f,
            "#{tname:<tnw$} {tacc:<taccw$} {qn:<qnw$} {qacc:<qaccw$} hmmfrom hmm to {af:>posw$} {at:>posw$} {ef:>posw$} {et:>posw$} {sl:>posw$} {strand:>6} {ev:>9} {sc:>6} {bi:>5}  description of target",
            tname = " target name",
            tacc = "accession",
            qn = "query name",
            qacc = "accession",
            af = "alifrom",
            at = " ali to",
            ef = "envfrom",
            et = " env to",
            sl = length_header,
            strand = "strand",
            ev = "  E-value",
            sc = " score",
            bi = " bias",
            tnw = namew - 1,
            qnw = qw,
            taccw = taccw,
            qaccw = qaccw,
            posw = posw,
        )
        ?;
        // C p7_tophits.c:1626 long_targets dash line:
        //   "#%*s %*s %*s %*s %s %s %*s %*s %*s %*s %*s %6s %9s %6s %5s %s\n"
        // Right-justified (%*s) FIXED-LENGTH dash literals padded with spaces to
        // the column width; NOT fill-character dashes. The literals are:
        //   tnamew-1 -> 19 dashes, taccw -> 10, qnamew -> 20, qaccw -> 10,
        //   hmmfrom/hmm to (%s) -> 7 each (plain), posw x5 -> 7 each,
        //   %6s -> 6, %9s -> 9, %6s -> 6, %5s -> 5, %s -> 21.
        writeln!(
            f,
            "#{tname:>tnw$} {tacc:>taccw$} {qn:>qnw$} {qacc:>qaccw$} ------- ------- {af:>posw$} {at:>posw$} {ef:>posw$} {et:>posw$} {sl:>posw$} {strand:>6} {ev:>9} {sc:>6} {bi:>5} ---------------------",
            tname = "-------------------",
            tacc = "----------",
            qn = "--------------------",
            qacc = "----------",
            af = "-------",
            at = "-------",
            ef = "-------",
            et = "-------",
            sl = "-------",
            strand = "------",
            ev = "---------",
            sc = "------",
            bi = "-----",
            tnw = namew - 1,
            qnw = qw,
            taccw = taccw,
            qaccw = qaccw,
            posw = posw,
        )
        ?;
    }

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        let best = match hit.dcl.first() {
            Some(d) => d,
            None => continue,
        };
        let (hmmfrom, hmm_to) = best.ad.as_ref().map_or((0, 0), |ad| (ad.hmmfrom, ad.hmmto));
        let acc_s = hit.acc.as_str();
        let acc_display: &str = if acc_s.is_empty() { "-" } else { acc_s };
        let qacc_display = qacc.filter(|s| !s.is_empty()).unwrap_or("-");
        let desc_display = if hit.desc.is_empty() {
            "-"
        } else {
            hit.desc.as_str()
        };
        let ev_str = fmt_evalue(evalue_scale * c_exp_f64(hit.lnp));
        // C p7_tophits.c:1649 long_targets row:
        //   "%-*s %-*s %-*s %-*s %7d %7d %*PRId64 x5 %6s %9.2g %6.1f %5.1f  %s"
        writeln!(
            f,
            "{tname} {tacc} {qn} {qacc} {hf:>7} {ht:>7} {af:>posw$} {at:>posw$} {ef:>posw$} {et:>posw$} {sl:>posw$} {strand} {ev:>9} {sc} {bi}  {desc}",
            tname = crate::output::pad_right(&hit.name, namew),
            tacc = crate::output::pad_right(acc_display, taccw),
            qn = crate::output::pad_right(qname, qw),
            qacc = crate::output::pad_right(qacc_display, qaccw),
            hf = hmmfrom,
            ht = hmm_to,
            af = best.iali,
            at = best.jali,
            ef = best.ienv,
            et = best.jenv,
            sl = hit.n,
            strand = domain_strand(best),
            ev = ev_str,
            sc = crate::output::fmt_score(hit.score),
            bi = crate::output::fmt_bias(best.dombias),
            desc = desc_display,
            posw = posw,
        )
        ?;
    }
    if let Some(tail) = tail {
        write_table_footer(f, tail)?;
    }
    Ok(())
}

/// Write C-nhmmscan-style Dfam tabular output (`--dfamtblout`).
///
/// This is the long-target/DNA table used by C `nhmmscan`, not the protein
/// Pfam-style two-section table used by `hmmscan --pfamtblout`.
pub(crate) fn write_nhmmer_dfamtblout<W: std::io::Write>(
    f: &mut W,
    qname: &str,
    qacc: Option<&str>,
    length_header: &str,
    th: &crate::tophits::TopHits,
    evalue_scale: f64,
) -> std::io::Result<()> {
    use crate::tophits::P7_IS_REPORTED;

    let tnamew = th
        .hits
        .iter()
        .map(|h| h.name.len())
        .max()
        .unwrap_or(0)
        .max(20);
    let taccw = th
        .hits
        .iter()
        .map(|h| if h.acc.is_empty() { 1 } else { h.acc.len() })
        .max()
        .unwrap_or(0)
        .max(20);
    let qnamew = qname.len().max(20);
    let posw = th
        .hits
        .iter()
        .flat_map(|hit| {
            hit.dcl.iter().flat_map(|dom| {
                [
                    dom.iali.unsigned_abs() as usize,
                    dom.jali.unsigned_abs() as usize,
                    dom.ienv.unsigned_abs() as usize,
                    dom.jenv.unsigned_abs() as usize,
                    hit.n,
                ]
            })
        })
        .map(|pos| pos.to_string().len())
        .max()
        .unwrap_or(0)
        .max(7);
    let tname_hdrw = tnamew - 1;

    writeln!(f, "# hit scores")?;
    writeln!(f, "# ----------")?;
    writeln!(f, "#")?;
    writeln!(
        f,
        "# {:<tname_hdrw$} {:<taccw$} {:<qnamew$} {:>6} {:>9} {:>5}  hmm-st  hmm-en {:>6} {:>posw$} {:>posw$} {:>posw$} {:>posw$} {:>posw$}   description of target",
        "target name",
        "acc",
        "query name",
        "bits",
        "  e-value",
        " bias",
        "strand",
        "ali-st",
        "ali-en",
        "env-st",
        "env-en",
        length_header
    )
    ?;
    writeln!(
        f,
        "# {:<tname_hdrw$} {:<taccw$} {:<qnamew$} {:>6} {:>9} {:>5} ------- ------- {:>6} {:>posw$} {:>posw$} {:>posw$} {:>posw$} {:>posw$}   ---------------------",
        "-------------------",
        "-------------------",
        "-------------------",
        "------",
        "---------",
        "-----",
        "------",
        "-------",
        "-------",
        "-------",
        "-------",
        "-------"
    )
    ?;

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        let Some(dom) = hit.dcl.first() else {
            continue;
        };
        let (hmmfrom, hmmto) = dom.ad.as_ref().map_or((0, 0), |ad| (ad.hmmfrom, ad.hmmto));
        let acc = qacc
            .filter(|acc| !acc.is_empty())
            .or_else(|| (!hit.acc.is_empty()).then_some(hit.acc.as_str()))
            .unwrap_or("-");
        let desc = if hit.desc.is_empty() {
            "-"
        } else {
            hit.desc.as_str()
        };
        writeln!(
            f,
            "{}  {} {} {} {:>9} {} {:>7} {:>7} {} {:>posw$} {:>posw$} {:>posw$} {:>posw$} {:>posw$}   {}",
            crate::output::pad_right(&hit.name, tnamew),
            crate::output::pad_right(acc, taccw),
            crate::output::pad_right(qname, qnamew),
            crate::output::fmt_score(hit.score),
            fmt_evalue(evalue_scale * c_exp_f64(hit.lnp)),
            crate::output::fmt_bias(dom.dombias),
            hmmfrom,
            hmmto,
            domain_strand(dom),
            dom.iali,
            dom.jali,
            dom.ienv,
            dom.jenv,
            hit.n,
            desc,
        )
        ?;
    }
    Ok(())
}

pub(crate) fn search_dfam_query_accession(qacc: Option<&str>) -> &str {
    qacc.filter(|acc| !acc.is_empty()).unwrap_or("-")
}

fn domain_strand(domain: &crate::tophits::Domain) -> &'static str {
    if domain.iali < domain.jali {
        "   +  "
    } else {
        "   -  "
    }
}

/// Write nhmmer `--aliscoresout` rows.
///
/// C stores these values in `Domain::scores_per_pos`; keep nhmmer's side-channel
/// local by recomputing the same displayed-column contribution from the
/// alignment display and optimized profile when the artifact is written.
pub(crate) fn write_nhmmer_aliscoresout<W: std::io::Write>(
    f: &mut W,
    qname: &str,
    th: &crate::tophits::TopHits,
    gm: &Profile,
    abc: &Alphabet,
) -> std::io::Result<()> {
    use crate::tophits::P7_IS_REPORTED;
    use crate::util::cmath::ESL_CONST_LOG2R;

    let om = crate::simd::oprofile::OProfile::convert(gm).map_err(std::io::Error::other)?;
    let data = AliScoreData::new(&om);
    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        let Some(dom) = hit.dcl.first() else {
            continue;
        };
        let Some(ad) = dom.ad.as_ref() else {
            continue;
        };
        write!(f, "{} {} {} {} :", qname, hit.name, dom.iali, dom.jali)?;
        for score in nhmmer_alignment_scores_per_pos(ad, &data, abc) {
            // p7_tophits_AliScores: `scores[i] * eslCONST_LOG2R` in double.
            if score == f32::NEG_INFINITY {
                write!(f, " >")?;
            } else {
                write!(f, " {:.3}", f64::from(score) * ESL_CONST_LOG2R)?;
            }
        }
        writeln!(f)?;
    }
    Ok(())
}

/// The parts of C's `P7_SCOREDATA` that `p7_pli_computeAliScores` reads:
/// `fwd_scores` (p7_oprofile_GetFwdEmissionScoreArray: `esl_sse_logf` of the
/// striped `rfv` odds ratios) and `fwd_transitions`
/// (p7_oprofile_GetFwdTransitionArray: the striped `tfv` probabilities),
/// both unstriped to model positions `1..=M`.
pub(crate) struct AliScoreData {
    m: usize,
    kp: usize,
    /// `fwd_scores[kp * k + x]`.
    fwd_scores: Vec<f32>,
    /// `fwd_transitions[t][k]`, `t` in C's `p7O_*` order.
    fwd_transitions: [Vec<f32>; 8],
}

impl AliScoreData {
    pub(crate) fn new(om: &crate::simd::oprofile::OProfile) -> Self {
        use crate::simd::oprofile::P7O_DD;

        let m = om.m;
        let nq = crate::simd::oprofile::nqf(m);
        let kp = om.rfv.len();
        let mut fwd_scores = vec![0.0_f32; kp * (m + 1)];
        for (x, vectors) in om.rfv.iter().enumerate() {
            for (q, lanes) in vectors.iter().enumerate().take(nq) {
                for (z, &lane) in lanes.iter().enumerate() {
                    let k = q + 1 + z * nq;
                    if k <= m {
                        fwd_scores[kp * k + x] = esl_sse_logf_lane(lane);
                    }
                }
            }
        }
        let fwd_transitions = std::array::from_fn(|t| {
            let mut arr = vec![0.0_f32; m + 1];
            for i in 0..nq {
                let idx = if t == P7O_DD { nq * 7 + i } else { t + 7 * i };
                let Some(lanes) = om.tfv.get(idx) else {
                    continue;
                };
                for (z, &lane) in lanes.iter().enumerate() {
                    let k = i + 1 + z * nq;
                    if k <= m {
                        arr[k] = lane;
                    }
                }
            }
            arr
        });
        Self {
            m,
            kp,
            fwd_scores,
            fwd_transitions,
        }
    }

    /// `log(data->fwd_transitions[t][k])` in double; positions C never
    /// fills (0 and beyond M) count as probability 0.
    fn log_t(&self, t: usize, k: usize) -> f64 {
        let p = if (1..=self.m).contains(&k) {
            self.fwd_transitions[t][k]
        } else {
            0.0
        };
        crate::util::cmath::c_log_f64(f64::from(p))
    }

    fn score(&self, k: usize, x: usize) -> f32 {
        self.fwd_scores
            .get(self.kp * k + x)
            .copied()
            .unwrap_or(f32::NEG_INFINITY)
    }
}

/// One lane of Easel's `esl_sse_logf()` (esl_sse.c), the Cephes-style
/// single-precision log C uses for `fwd_scores`; the NEON and VMX versions
/// use the same steps.
#[allow(clippy::excessive_precision)]
pub(crate) fn esl_sse_logf_lane(x: f32) -> f32 {
    // C's float literals, verbatim.
    const CEPHES_P: [f32; 9] = [
        7.0376836292E-2,
        -1.1514610310E-1,
        1.1676998740E-1,
        -1.2420140846E-1,
        1.4249322787E-1,
        -1.6668057665E-1,
        2.0000714765E-1,
        -2.4999993993E-1,
        3.3333331174E-1,
    ];
    let bits = x.to_bits();
    let ei = bits >> 23;
    let invalid = bits & 0x8000_0000 != 0;
    let zero = ei == 0;
    let inf = bits & 0x7f80_0000 == 0x7f80_0000;

    let mut v = f32::from_bits((bits & !0x7f80_0000) | 0.5_f32.to_bits());
    let mut e = (ei as i32).wrapping_sub(126) as f32;
    // C's 0.707106781186547524f rounds to this same float.
    let below = v < std::f32::consts::FRAC_1_SQRT_2;
    let tmp = if below { v } else { 0.0 };
    v -= 1.0;
    e -= if below { 1.0 } else { 0.0 };
    v += tmp;
    let z = v * v;

    let mut y = CEPHES_P[0] * v;
    for &p in &CEPHES_P[1..] {
        y += p;
        y *= v;
    }
    y *= z;
    y += e * -2.12194440e-4;
    y -= z * 0.5;
    v += y;
    v += e * 0.693359375;

    if inf {
        v = x;
    }
    if invalid {
        v = f32::from_bits(u32::MAX);
    }
    if zero {
        v = f32::NEG_INFINITY;
    }
    v
}

/// C: p7_pli_computeAliScores (hmmer/src/p7_pipeline.c), with C's mixed
/// precision: each `log()` is taken in double and the running sums are
/// stored in float. Columns without their own score are `-inf`.
pub(crate) fn nhmmer_alignment_scores_per_pos(
    ad: &crate::tophits::AliDisplay,
    data: &AliScoreData,
    abc: &Alphabet,
) -> Vec<f32> {
    use crate::simd::oprofile::{P7O_DD, P7O_DM, P7O_II, P7O_IM, P7O_MD, P7O_MI, P7O_MM};

    let model = ad.model.as_bytes();
    let aseq = ad.aseq.as_bytes();
    let n = model.len().min(aseq.len());
    let mut scores = vec![0.0_f32; n];
    let mut j = ad.hmmfrom.saturating_sub(1);
    let mut k = 0usize;

    while k < n {
        if model[k] != b'.' && aseq[k] != b'-' {
            j += 1;
            let x = residue_code_for_alignment_score(abc, aseq[k]) as usize;
            let mm = if j == 1 { 0.0 } else { data.log_t(P7O_MM, j) };
            scores[k] = (f64::from(data.score(j, x)) + mm) as f32;
            k += 1;
        } else if model[k] == b'.' {
            scores[k] = f32::NEG_INFINITY;
            let mut sc = data.log_t(P7O_MI, j) as f32;
            k += 1;
            while k < n && model[k] == b'.' {
                scores[k] = f32::NEG_INFINITY;
                sc = (f64::from(sc) + data.log_t(P7O_II, j)) as f32;
                k += 1;
            }
            sc = (f64::from(sc) + (data.log_t(P7O_IM, j + 1) - data.log_t(P7O_MM, j + 1))) as f32;
            scores[k - 1] = sc;
        } else if aseq[k] == b'-' {
            scores[k] = f32::NEG_INFINITY;
            let mut sc = data.log_t(P7O_MD, j) as f32;
            j += 1;
            k += 1;
            while k < n && aseq[k] == b'-' {
                scores[k] = f32::NEG_INFINITY;
                sc = (f64::from(sc) + data.log_t(P7O_DD, j)) as f32;
                j += 1;
                k += 1;
            }
            sc = (f64::from(sc) + (data.log_t(P7O_DM, j + 1) - data.log_t(P7O_MM, j + 1))) as f32;
            scores[k - 1] = sc;
        } else {
            scores[k] = f32::NEG_INFINITY;
            k += 1;
        }
    }

    scores
}

pub(crate) fn residue_code_for_alignment_score(abc: &Alphabet, residue: u8) -> u8 {
    let code = abc.digitize_symbol(residue);
    if (code as usize) < abc.kp {
        code
    } else {
        abc.unknown_code()
    }
}

/// C: the long-target branches of p7_tophits_Targets and p7_tophits_Domains
/// (hmmer/src/p7_tophits.c)
///
/// The nhmmer hit list ("Scores for complete hits") and per-hit annotation
/// with alignments. Moved verbatim from `subcmd/nhmmer.rs` `run()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_nhmmer_hits_report<W: std::io::Write + ?Sized>(
    out: &mut W,
    th: &crate::tophits::TopHits,
    hmm_name: &str,
    hmm_m: usize,
    hmm_cs: Option<&[u8]>,
    linewidth: usize,
    show_acc: bool,
    noali: bool,
) -> std::io::Result<()> {
    use crate::output::fmt_evalue;
    use crate::util::cmath::c_exp_f64;
    // Output — nhmmer-specific long_target format (C p7_tophits_Targets
    // with pli->long_targets = TRUE).
    let namew = th
        .hits
        .iter()
        .filter(|h| h.flags & crate::tophits::P7_IS_REPORTED != 0)
        .map(|h| h.name.len())
        .max()
        .unwrap_or(8)
        .max(8);
    let posw = th
        .hits
        .iter()
        .filter(|h| h.flags & crate::tophits::P7_IS_REPORTED != 0)
        .flat_map(|h| {
            h.dcl.iter().flat_map(|d| {
                [d.iali, d.jali, d.ienv, d.jenv]
                    .into_iter()
                    .map(|v| v.abs().to_string().len())
            })
        })
        .max()
        .unwrap_or(6)
        .max(6);
    // C: descw = ESL_MAX(32, textw - namew - 2*posw - 32), 0 = unlimited.
    let descw = if linewidth > 0 {
        linewidth.saturating_sub(namew + 2 * posw + 32).max(32)
    } else {
        0
    };

    writeln!(out, "Scores for complete hits:")?;
    writeln!(
        out,
        "  {:>9} {:>6} {:>5}  {:<namew$} {:>posw$} {:>posw$}  Description",
        "E-value",
        " score",
        " bias",
        "Sequence",
        "start",
        "end",
        namew = namew,
        posw = posw,
    )?;
    writeln!(
        out,
        "  {:>9} {:>6} {:>5}  {:<namew$} {:>posw$} {:>posw$}  -----------",
        "-------",
        "------",
        "-----",
        "--------",
        "-----",
        "-----",
        namew = namew,
        posw = posw,
    )?;

    let mut have_printed_incthresh = false;
    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        // Print "inclusion threshold" separator when transitioning from
        // included to reported-but-not-included hits (match C
        // p7_tophits.c:1181).
        if hit.flags & crate::tophits::P7_IS_INCLUDED == 0 && !have_printed_incthresh {
            writeln!(out, "  ------ inclusion threshold ------")?;
            have_printed_incthresh = true;
        }
        let best_dom = hit.dcl.first();
        let (iali, jali) = best_dom.map(|d| (d.iali, d.jali)).unwrap_or((0, 0));
        let dom_bias_bits = best_dom.map(|d| d.dombias).unwrap_or(hit.bias);
        // Match C's "%c %9.2g %6.1f %5.1f  %-*s %*ld %*ld" — newness,
        // then E-value in %g format.
        write!(
            out,
            "  {} {} {}  {} {:>posw$} {:>posw$} ",
            fmt_evalue(c_exp_f64(hit.lnp)),
            crate::output::fmt_score(hit.score),
            crate::output::fmt_bias(dom_bias_bits),
            crate::output::pad_right(
                if show_acc && !hit.acc.is_empty() {
                    &hit.acc
                } else {
                    &hit.name
                },
                namew
            ),
            iali,
            jali,
            posw = posw,
        )?;
        out.write_all(super::truncate_for_textw(&hit.desc, descw))?;
        out.write_all(b"\n")?;
    }

    if th.nreported == 0 {
        // C p7_tophits_Targets (p7_tophits.c:1245) writes "No hits".
        // The separate "No targets detected" message is emitted later
        // after the Annotation section header (p7_tophits.c:1471).
        writeln!(
            out,
            "\n   [No hits detected that satisfy reporting thresholds]"
        )?;
    }

    // Per-hit annotation block (C p7_tophits_Domains with long_targets).
    writeln!(out)?;
    writeln!(out)?;
    writeln!(
        out,
        // C p7_tophits.c:1277: "Annotation for each hit %s:\n" where %s is
        // " (and alignments)" or "". The literal space after "hit" stays, so
        // the --noali line is "...hit :" (space before colon) and the
        // alignment line is "...hit  (and alignments):" (colon, no space).
        "Annotation for each hit {}:",
        if noali { "" } else { " (and alignments)" }
    )?;
    // C p7_tophits.c:1471: emit "No targets detected" when nothing was
    // reported. Matches C's separate no-targets message in the Domains
    // section (distinct from the "No hits detected" message in the
    // Scores/Targets section above).
    if th.nreported == 0 {
        writeln!(
            out,
            "\n   [No targets detected that satisfy reporting thresholds]"
        )?;
    }
    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        super::write_domain_hit_title(
            out,
            if show_acc && !hit.acc.is_empty() {
                &hit.acc
            } else {
                &hit.name
            },
            &hit.desc,
            linewidth,
        )?;
        if hit.nreported == 0 {
            writeln!(
                out,
                "   [No individual domains that satisfy reporting thresholds (although complete target did)]"
            )
            ?;
            writeln!(out)?;
            continue;
        }
        writeln!(
            out,
            "   {:>6} {:>5} {:>9} {:>9} {:>9} {:>2} {:>9} {:>9} {:>2} {:>9} {:>9}    {:>9} {:>2} {:>4}",
            "score",
            "bias",
            "  Evalue",
            "hmmfrom",
            "hmm to",
            "  ",
            " alifrom ",
            " ali to ",
            "  ",
            " envfrom ",
            " env to ",
            "  sq len ",
            "  ",
            "acc"
        )
        ?;
        writeln!(
            out,
            "   {:>6} {:>5} {:>9} {:>9} {:>9} {:>2} {:>9} {:>9} {:>2} {:>9} {:>9}    {:>9} {:>2} {:>4}",
            "------",
            "-----",
            "---------",
            "-------",
            "-------",
            "  ",
            "---------",
            "---------",
            "  ",
            "---------",
            "---------",
            "---------",
            "  ",
            "----"
        )
        ?;

        for dom in &hit.dcl {
            if !dom.is_reported {
                continue;
            }
            let (hmmfrom, hmmto, sqfrom, sqto) = if let Some(ref ad) = dom.ad {
                (ad.hmmfrom, ad.hmmto, ad.sqfrom, ad.sqto)
            } else {
                (0, 0, 0, 0)
            };
            let hmmfrom_bracket = if hmmfrom == 1 { '[' } else { '.' };
            let hmmto_bracket = if hmmto == hmm_m { ']' } else { '.' };
            let sqfrom_bracket = if sqfrom == 1 { '[' } else { '.' };
            let sqto_bracket = if sqto as i64 == hit.n as i64 {
                ']'
            } else {
                '.'
            };
            let envfrom_bracket = if dom.ienv == 1 { '[' } else { '.' };
            let envto_bracket = if dom.jenv == hit.n as i64 { ']' } else { '.' };
            let env_span = (dom.jenv - dom.ienv).abs() as f32;
            let acc_val = dom.oasc / (1.0 + env_span);
            writeln!(
                out,
                " {} {} {} {} {:>9} {:>9} {}{} {:>9} {:>9} {}{} {:>9} {:>9} {}{} {:>9}    {}",
                if dom.is_included { '!' } else { '?' },
                crate::output::fmt_score(dom.bitscore),
                crate::output::fmt_bias(dom.dombias),
                fmt_evalue(c_exp_f64(dom.lnp)),
                hmmfrom,
                hmmto,
                hmmfrom_bracket,
                hmmto_bracket,
                sqfrom,
                sqto,
                sqfrom_bracket,
                sqto_bracket,
                dom.ienv,
                dom.jenv,
                envfrom_bracket,
                envto_bracket,
                hit.n,
                crate::output::fmt_width4_2(acc_val as f64),
            )?;
        }

        // Alignment block.
        if !noali {
            for dom in &hit.dcl {
                if !dom.is_reported {
                    continue;
                }
                if let Some(ref ad) = dom.ad {
                    if !ad.model.is_empty() {
                        writeln!(out)?;
                        writeln!(out, "  Alignment:")?;
                        writeln!(
                            out,
                            "  score: {} bits",
                            crate::output::fmt_fixed1(dom.bitscore as f64)
                        )?;
                        // Build CS line from hmm.cs over positions hmmfrom..=hmmto.
                        let cs_line = hmm_cs.map(|cs: &[u8]| {
                            let mut s = String::with_capacity(ad.model.len());
                            let mut cs_idx = ad.hmmfrom;
                            for ch in ad.model.chars() {
                                if ch == '.' {
                                    s.push('.');
                                } else {
                                    s.push(if cs_idx < cs.len() {
                                        cs[cs_idx] as char
                                    } else {
                                        ' '
                                    });
                                    cs_idx += 1;
                                }
                            }
                            s
                        });
                        crate::tophits::print_alidisplay_blocks(
                            &mut &mut *out,
                            hmm_name,
                            if show_acc && !hit.acc.is_empty() {
                                &hit.acc
                            } else {
                                &hit.name
                            },
                            ad,
                            cs_line.as_deref(),
                            linewidth,
                        )?;
                    }
                }
            }
        }
        writeln!(out)?;
    }

    Ok(())
}

/// C: the `pli->pos_output` accumulation (hmmer/src/p7_pipeline.c): aligned
/// residues summed over the reported domains of reported hits.
pub(crate) fn long_target_pos_output(th: &crate::tophits::TopHits) -> u64 {
    let mut pos_output: u64 = 0;
    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        for dom in &hit.dcl {
            if dom.is_reported {
                pos_output += ((dom.jali - dom.iali).abs() + 1) as u64;
            }
        }
    }
    pos_output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tophits::{AliDisplay, Domain, TopHits, P7_IS_REPORTED};

    #[test]
    fn esl_sse_logf_lane_matches_easel_special_cases_and_accuracy() {
        assert_eq!(esl_sse_logf_lane(1.0), 0.0);
        assert_eq!(esl_sse_logf_lane(0.0), f32::NEG_INFINITY);
        assert_eq!(esl_sse_logf_lane(f32::INFINITY), f32::INFINITY);
        assert!(esl_sse_logf_lane(-1.0).is_nan());
        for x in [1e-6_f32, 0.03, 0.25, 0.7, 0.70710677, 1.5, 3.98, 1234.5] {
            let got = esl_sse_logf_lane(x);
            assert!(
                (got - x.ln()).abs() <= 2.0 * f32::EPSILON * x.ln().abs().max(1.0),
                "{x}"
            );
        }
    }

    #[test]
    fn tabular_output_uses_domain_coordinates_and_c_strand_rule() {
        let mut hits = TopHits::new();
        let hit = hits.create_next_hit();
        hit.name = "target".into();
        hit.n = 20;
        hit.flags = P7_IS_REPORTED;
        hit.dcl.push(Domain {
            iali: 17,
            jali: 17,
            ienv: 16,
            jenv: 18,
            bitscore: 20.0,
            lnp: -10.0,
            dombias: 0.0,
            oasc: 0.0,
            envsc: 20.0,
            domcorrection: 0.0,
            is_reported: true,
            is_included: false,
            ad: Some(AliDisplay {
                hmmfrom: 2,
                hmmto: 3,
                sqfrom: 3,
                sqto: 7,
                ..AliDisplay::default()
            }),
        });

        let mut table = Vec::new();
        write_nhmmer_tblout(&mut table, "query", None, &hits, false, None, 1.0, "sq len").unwrap();
        let table = String::from_utf8(table).unwrap();
        let fields = table.split_whitespace().collect::<Vec<_>>();
        assert_eq!(
            &fields[4..12],
            &["2", "3", "17", "17", "16", "18", "20", "-"]
        );

        let mut xfam = Vec::new();
        write_nhmmer_dfamtblout(&mut xfam, "query", None, "sq len", &hits, 1.0).unwrap();
        let xfam = String::from_utf8(xfam).unwrap();
        let row = xfam.lines().find(|line| !line.starts_with('#')).unwrap();
        let fields = row.split_whitespace().collect::<Vec<_>>();
        assert_eq!(
            &fields[6..14],
            &["2", "3", "-", "17", "17", "16", "18", "20"]
        );
    }
}
