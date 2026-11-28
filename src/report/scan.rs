//! hmmscan/nhmmscan text reports (per-query hit list and domain annotation).
//!
//! C: p7_tophits_Targets / p7_tophits_Domains in scan mode
//! (hmmer/src/p7_tophits.c). Moved verbatim from `subcmd/hmmscan.rs` and
//! `subcmd/nhmmscan.rs` (REFACTOR_PLAN.md Phase 1c).

use std::io::Write;

use crate::output::{fmt_bias, fmt_score, fmt_width5_1};
use crate::tophits::TopHits;
use crate::util::cmath::c_exp_f64;

#[allow(unused_imports)]
use super::*;

pub(crate) fn write_hmmscan_score_table<W: Write + ?Sized>(
    out: &mut W,
    th: &TopHits,
    z: f64,
    prefer_acc: bool,
    textw: usize,
) {
    use crate::tophits::P7_IS_REPORTED;

    let model_namew = th
        .hits
        .iter()
        .map(|hit| shown_hit_name(hit, prefer_acc).len())
        .max()
        .unwrap_or(0)
        .max(8);
    let descw = if textw > 0 {
        textw.saturating_sub(model_namew + 61).max(32)
    } else {
        0
    };

    writeln!(
        out,
        "Scores for complete sequence (score includes all domains):"
    )
    .unwrap();
    writeln!(
        out,
        "   --- full sequence ---   --- best 1 domain ---    -#dom-"
    )
    .unwrap();
    writeln!(
        out,
        "    E-value  score  bias    E-value  score  bias    exp  N  {:<model_namew$} Description",
        "Model"
    )
    .unwrap();
    writeln!(
        out,
        "    ------- ------ -----    ------- ------ -----   ---- --  {:<model_namew$} -----------",
        "--------"
    )
    .unwrap();

    let mut any_reported = false;
    let mut have_printed_incthresh = false;
    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        if hit.flags & crate::tophits::P7_IS_INCLUDED == 0 && !have_printed_incthresh {
            writeln!(out, "  ------ inclusion threshold ------").unwrap();
            have_printed_incthresh = true;
        }
        any_reported = true;
        let evalue = z * c_exp_f64(hit.lnp);
        let best_dom = crate::report::best_domain(hit);
        let dom_evalue = best_dom.map(|d| z * c_exp_f64(d.lnp)).unwrap_or(evalue);
        let dom_score = best_dom.map(|d| d.bitscore).unwrap_or(hit.score);
        let dom_bias = best_dom.map(|d| d.dombias).unwrap_or(hit.bias);
        writeln!(
            out,
            "  {} {} {}  {} {} {}  {} {:2}  {:<model_namew$}  {}",
            crate::output::fmt_evalue(evalue),
            crate::output::fmt_score(hit.score),
            crate::output::fmt_bias(hit.bias),
            crate::output::fmt_evalue(dom_evalue),
            crate::output::fmt_score(dom_score),
            crate::output::fmt_bias(dom_bias),
            fmt_width5_1(hit.nexpected as f64),
            hit.nreported,
            shown_hit_name(hit, prefer_acc),
            truncate_for_textw(&hit.desc, descw),
        )
        .unwrap();
    }

    if !any_reported {
        writeln!(
            out,
            "\n   [No hits detected that satisfy reporting thresholds]"
        )
        .unwrap();
    }
}

pub(crate) fn write_hmmscan_domain_annotation(
    out: &mut dyn Write,
    th: &TopHits,
    z: f64,
    domz: f64,
    qname: &str,
    qacc: &str,
    qlen: usize,
    hmms: &[crate::Hmm],
    prefer_acc: bool,
    noali: bool,
    textw: usize,
) {
    use crate::tophits::P7_IS_REPORTED;

    writeln!(out).unwrap();
    writeln!(out).unwrap();
    if noali {
        writeln!(out, "Domain annotation for each model:").unwrap();
    } else {
        writeln!(out, "Domain annotation for each model (and alignments):").unwrap();
    }

    if !th.hits.iter().any(|hit| hit.flags & P7_IS_REPORTED != 0) {
        writeln!(
            out,
            "\n   [No targets detected that satisfy reporting thresholds]"
        )
        .unwrap();
        return;
    }

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }

        writeln!(out, ">> {}  {}", shown_hit_name(hit, prefer_acc), hit.desc).unwrap();
        if hit.nreported == 0 {
            writeln!(
                out,
                "   [No individual domains that satisfy reporting thresholds (although complete target did)]"
            )
            .unwrap();
            writeln!(out).unwrap();
            continue;
        }

        writeln!(out, "   #    score  bias  c-Evalue  i-Evalue hmmfrom  hmm to    alifrom  ali to    envfrom  env to     acc").unwrap();
        writeln!(out, " ---   ------ ----- --------- --------- ------- -------    ------- -------    ------- -------    ----").unwrap();

        let mut reported_idx = 0usize;
        for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
            reported_idx += 1;
            let indicator = if dom.is_included { '!' } else { '?' };
            let (hf, ht) = if let Some(ref ad) = dom.ad {
                (ad.hmmfrom, ad.hmmto)
            } else {
                (1, hit.n)
            };
            let hmm_left = if hf == 1 { '[' } else { '.' };
            let hmm_right = if ht == hit.n { ']' } else { '.' };
            let ali_left = if dom.iali == 1 { '[' } else { '.' };
            let ali_right = if dom.jali == qlen as i64 { ']' } else { '.' };
            let env_left = if dom.ienv == 1 { '[' } else { '.' };
            let env_right = if dom.jenv == qlen as i64 { ']' } else { '.' };
            let acc = dom.oasc / (1.0 + (dom.jenv - dom.ienv).abs() as f32);
            writeln!(
                out,
                " {:3} {} {} {} {:>9} {:>9} {:7} {:7} {}{} {:7} {:7} {}{} {:7} {:7} {}{} {}",
                reported_idx,
                indicator,
                crate::output::fmt_score(dom.bitscore),
                crate::output::fmt_bias(dom.dombias),
                crate::output::fmt_evalue(domz * c_exp_f64(dom.lnp)),
                crate::output::fmt_evalue(z * c_exp_f64(dom.lnp)),
                hf,
                ht,
                hmm_left,
                hmm_right,
                dom.iali,
                dom.jali,
                ali_left,
                ali_right,
                dom.ienv,
                dom.jenv,
                env_left,
                env_right,
                crate::output::fmt_fixed2(acc as f64),
            )
            .unwrap();
        }
        writeln!(out).unwrap();

        if !noali {
            writeln!(out, "  Alignments for each domain:").unwrap();
            let model_cs = hmmscan_model_cs_for_hit(hmms, hit);
            let mut reported_idx = 0usize;
            for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
                reported_idx += 1;
                writeln!(
                    out,
                    "  == domain {}  score: {} bits;  conditional E-value: {}",
                    reported_idx,
                    crate::output::fmt_fixed1(dom.bitscore as f64),
                    crate::output::fmt_evalue(domz * c_exp_f64(dom.lnp)).trim()
                )
                .unwrap();

                if let Some(ref ad) = dom.ad {
                    let cs_line = model_cs.map(|cs| {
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
                    crate::tophits::print_alidisplay_blocks_acc(
                        out,
                        &hit.name,
                        &hit.acc,
                        qname,
                        qacc,
                        ad,
                        cs_line.as_deref(),
                        textw,
                        prefer_acc,
                    );
                }
                writeln!(out).unwrap();
            }
        }
    }
    writeln!(out).unwrap();
}

pub(crate) fn write_nhmmscan_stdout_hits(
    out: &mut dyn Write,
    th: &TopHits,
    z: f64,
    qname: &str,
    prefer_acc: bool,
    noali: bool,
    textw: usize,
) {
    use crate::tophits::{P7_IS_INCLUDED, P7_IS_REPORTED};

    writeln!(out, "Scores for complete hit:").unwrap();
    writeln!(
        out,
        "    E-value  score  bias  Model     start    end  Description"
    )
    .unwrap();
    writeln!(
        out,
        "    ------- ------ -----  --------  -----  -----  -----------"
    )
    .unwrap();

    let mut have_printed_incthresh = false;
    let mut any_reported = false;
    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        any_reported = true;
        if hit.flags & P7_IS_INCLUDED == 0 && !have_printed_incthresh {
            writeln!(out, "  ------ inclusion threshold ------").unwrap();
            have_printed_incthresh = true;
        }
        let best_dom = hit
            .dcl
            .iter()
            .max_by(|a, b| a.bitscore.total_cmp(&b.bitscore));
        let (start, end) = best_dom.map(|d| (d.iali, d.jali)).unwrap_or((0, 0));
        writeln!(
            out,
            "  {:>9} {} {}  {:<8} {:>6} {:>6} {}",
            crate::output::fmt_evalue(z * c_exp_f64(hit.lnp)),
            fmt_score(hit.score),
            fmt_bias(hit.bias),
            shown_hit_name(hit, prefer_acc),
            start,
            end,
            if hit.desc.is_empty() { "" } else { &hit.desc },
        )
        .unwrap();
    }

    if !any_reported {
        writeln!(
            out,
            "   [No hits detected that satisfy reporting thresholds]"
        )
        .unwrap();
    }

    writeln!(out).unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "Annotation for each hit{}:",
        if noali { " " } else { "  (and alignments)" }
    )
    .unwrap();
    if !any_reported {
        writeln!(
            out,
            "\n   [No targets detected that satisfy reporting thresholds]"
        )
        .unwrap();
        return;
    }

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        writeln!(
            out,
            ">> {}  {}",
            shown_hit_name(hit, prefer_acc),
            if hit.desc.is_empty() { "" } else { &hit.desc }
        )
        .unwrap();
        if hit.nreported == 0 {
            writeln!(
                out,
                "   [No individual domains that satisfy reporting thresholds (although complete target did)]"
            )
            .unwrap();
            writeln!(out).unwrap();
            continue;
        }
        writeln!(
            out,
            "    score  bias    Evalue   hmmfrom    hmm to     alifrom    ali to      envfrom    env to      mod len      acc"
        )
        .unwrap();
        writeln!(
            out,
            "   ------ ----- ---------   -------   -------    --------- ---------    --------- ---------    ---------    ----"
        )
        .unwrap();
        for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
            let (hmmfrom, hmmto) = dom
                .ad
                .as_ref()
                .map(|ad| (ad.hmmfrom, ad.hmmto))
                .unwrap_or((0, 0));
            let indicator = if dom.is_included { "!" } else { "?" };
            let hmm_left = if hmmfrom == 1 { '[' } else { '.' };
            let hmm_right = if hmmto == hit.n { ']' } else { '.' };
            let ali_left = '.';
            let ali_right = '.';
            let env_left = '.';
            let env_right = '.';
            let acc = dom.oasc / (1.0 + (dom.jenv - dom.ienv).abs() as f32);
            writeln!(
                out,
                " {} {} {} {:>9}   {:>7}   {:>7} {}{} {:>9} {:>9} {}{} {:>9} {:>9} {}{} {:>9}    {}",
                indicator,
                crate::output::fmt_score(dom.bitscore),
                crate::output::fmt_bias(dom.dombias),
                crate::output::fmt_evalue(z * c_exp_f64(dom.lnp)),
                hmmfrom,
                hmmto,
                hmm_left,
                hmm_right,
                dom.iali,
                dom.jali,
                ali_left,
                ali_right,
                dom.ienv,
                dom.jenv,
                env_left,
                env_right,
                hit.n,
                crate::output::fmt_fixed2(acc as f64),
            )
            .unwrap();
        }
        writeln!(out).unwrap();

        if !noali {
            writeln!(out, "  Alignment:").unwrap();
            for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
                writeln!(
                    out,
                    "  score: {} bits",
                    crate::output::fmt_fixed1(dom.bitscore as f64)
                )
                .unwrap();
                if let Some(ref ad) = dom.ad {
                    crate::tophits::print_alidisplay_blocks(
                        out,
                        shown_hit_name(hit, prefer_acc),
                        qname,
                        ad,
                        None,
                        textw,
                    );
                }
                writeln!(out).unwrap();
            }
        }
    }
}

pub(crate) fn hmmscan_model_cs_for_hit<'a>(
    hmms: &'a [crate::Hmm],
    hit: &crate::tophits::Hit,
) -> Option<&'a [u8]> {
    hmms.iter()
        .find(|hmm| {
            hmm.name == hit.name
                || hmm
                    .acc
                    .as_deref()
                    .is_some_and(|acc| !hit.acc.is_empty() && acc == hit.acc)
        })
        .and_then(|hmm| hmm.cs.as_deref())
}
