//! hmmscan/nhmmscan text reports (per-query hit list and domain annotation).
//!
//! C: p7_tophits_Targets / p7_tophits_Domains in scan mode
//! (hmmer/src/p7_tophits.c). Moved verbatim from `subcmd/hmmscan.rs` and
//! `subcmd/nhmmscan.rs` (REFACTOR_PLAN.md Phase 1c).

use std::io::Write;

use crate::output::{fmt_bias, fmt_score, fmt_width5_1, pad_right};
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
) -> std::io::Result<()> {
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
    )?;
    writeln!(
        out,
        "   --- full sequence ---   --- best 1 domain ---    -#dom-"
    )?;
    writeln!(
        out,
        "    E-value  score  bias    E-value  score  bias    exp  N  {:<model_namew$} Description",
        "Model"
    )?;
    writeln!(
        out,
        "    ------- ------ -----    ------- ------ -----   ---- --  {:<model_namew$} -----------",
        "--------"
    )?;

    let mut any_reported = false;
    let mut have_printed_incthresh = false;
    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        if hit.flags & crate::tophits::P7_IS_INCLUDED == 0 && !have_printed_incthresh {
            writeln!(out, "  ------ inclusion threshold ------")?;
            have_printed_incthresh = true;
        }
        any_reported = true;
        let evalue = z * c_exp_f64(hit.lnp);
        let best_dom = crate::report::best_domain(hit);
        let dom_evalue = best_dom.map(|d| z * c_exp_f64(d.lnp)).unwrap_or(evalue);
        let dom_score = best_dom.map(|d| d.bitscore).unwrap_or(hit.score);
        let dom_bias = best_dom.map(|d| d.dombias).unwrap_or(hit.bias);
        write!(
            out,
            "  {} {} {}  {} {} {}  {} {:2}  {}  ",
            crate::output::fmt_evalue(evalue),
            crate::output::fmt_score(hit.score),
            crate::output::fmt_bias(hit.bias),
            crate::output::fmt_evalue(dom_evalue),
            crate::output::fmt_score(dom_score),
            crate::output::fmt_bias(dom_bias),
            fmt_width5_1(hit.nexpected as f64),
            hit.nreported,
            pad_right(shown_hit_name(hit, prefer_acc), model_namew),
        )?;
        out.write_all(truncate_for_textw(&hit.desc, descw))?;
        out.write_all(b"\n")?;
    }

    if !any_reported {
        writeln!(
            out,
            "\n   [No hits detected that satisfy reporting thresholds]"
        )?;
    }
    Ok(())
}

pub(crate) fn write_hmmscan_domain_annotation(
    out: &mut dyn Write,
    th: &TopHits,
    z: f64,
    domz: f64,
    qname: &str,
    qacc: &str,
    qlen: usize,
    model_cs: &[Option<Vec<u8>>],
    prefer_acc: bool,
    noali: bool,
    textw: usize,
) -> std::io::Result<()> {
    use crate::tophits::P7_IS_REPORTED;

    writeln!(out)?;
    writeln!(out)?;
    if noali {
        writeln!(out, "Domain annotation for each model:")?;
    } else {
        writeln!(out, "Domain annotation for each model (and alignments):")?;
    }

    if !th.hits.iter().any(|hit| hit.flags & P7_IS_REPORTED != 0) {
        // hmmscan.c:494 follows the domain list with "\n\n"; the caller
        // writes the second newline.
        writeln!(
            out,
            "\n   [No targets detected that satisfy reporting thresholds]\n"
        )?;
        return Ok(());
    }

    for (hit_idx, hit) in th.hits.iter().enumerate() {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }

        write_domain_hit_title(out, shown_hit_name(hit, prefer_acc), &hit.desc, textw)?;
        if hit.nreported == 0 {
            writeln!(
                out,
                "   [No individual domains that satisfy reporting thresholds (although complete target did)]"
            )
            ?;
            writeln!(out)?;
            continue;
        }

        writeln!(out, "   #    score  bias  c-Evalue  i-Evalue hmmfrom  hmm to    alifrom  ali to    envfrom  env to     acc")?;
        writeln!(out, " ---   ------ ----- --------- --------- ------- -------    ------- -------    ------- -------    ----")?;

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
            )?;
        }
        writeln!(out)?;

        if !noali {
            writeln!(out, "  Alignments for each domain:")?;
            let model_cs = model_cs.get(hit_idx).and_then(|cs| cs.as_deref());
            let mut reported_idx = 0usize;
            for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
                reported_idx += 1;
                writeln!(
                    out,
                    "  == domain {}  score: {} bits;  conditional E-value: {}",
                    reported_idx,
                    crate::output::fmt_fixed1(dom.bitscore as f64),
                    crate::output::fmt_evalue(domz * c_exp_f64(dom.lnp)).trim()
                )?;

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
                    )?;
                }
                writeln!(out)?;
            }
        }
    }
    writeln!(out)?;
    Ok(())
}

/// C: the `>> name  desc` line of p7_tophits_Domains (hmmer/src/p7_tophits.c).
/// With a line width, the description is cut to `max(32, textw - len(name) - 5)`
/// bytes (`%-.*s`).
pub(crate) fn write_domain_hit_title<W: Write + ?Sized>(
    out: &mut W,
    showname: &str,
    desc: &str,
    textw: usize,
) -> std::io::Result<()> {
    let descw = if textw > 0 {
        textw.saturating_sub(showname.len() + 5).max(32)
    } else {
        0
    };
    write!(out, ">> {showname}  ")?;
    out.write_all(truncate_for_textw(desc, descw))?;
    out.write_all(b"\n")
}

pub(crate) fn write_nhmmscan_stdout_hits(
    out: &mut dyn Write,
    th: &TopHits,
    z: f64,
    qname: &str,
    prefer_acc: bool,
    noali: bool,
    textw: usize,
) -> std::io::Result<()> {
    use crate::tophits::{P7_IS_INCLUDED, P7_IS_REPORTED};

    // C p7_tophits_Targets, long_targets branch: name and position columns
    // sized over all hits (GetMaxNameLength / GetMaxShownLength,
    // GetMaxPositionLength), descriptions cut to descw bytes.
    let namew = th
        .hits
        .iter()
        .map(|hit| shown_hit_name(hit, prefer_acc).len())
        .max()
        .unwrap_or(0)
        .max(8);
    let posw = th
        .hits
        .iter()
        .filter_map(|hit| hit.dcl.first())
        .filter(|d| d.iali > 0)
        .map(|d| d.iali.to_string().len().max(d.jali.to_string().len()))
        .max()
        .unwrap_or(0)
        .max(6);
    let descw = if textw > 0 {
        textw.saturating_sub(namew + 2 * posw + 32).max(32)
    } else {
        0
    };

    writeln!(out, "Scores for complete hit:")?;
    writeln!(
        out,
        "    E-value  score  bias  {} {:>posw$} {:>posw$}  Description",
        pad_right("Model", namew),
        "start",
        "end"
    )?;
    writeln!(
        out,
        "    ------- ------ -----  {} {:>posw$} {:>posw$}  -----------",
        pad_right("--------", namew),
        "-----",
        "-----"
    )?;

    let mut have_printed_incthresh = false;
    let mut any_reported = false;
    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        any_reported = true;
        if hit.flags & P7_IS_INCLUDED == 0 && !have_printed_incthresh {
            writeln!(out, "  ------ inclusion threshold ------")?;
            have_printed_incthresh = true;
        }
        let best_dom = hit
            .dcl
            .iter()
            .max_by(|a, b| a.bitscore.total_cmp(&b.bitscore));
        let (start, end) = best_dom.map(|d| (d.iali, d.jali)).unwrap_or((0, 0));
        write!(
            out,
            "  {:>9} {} {}  {} {:>posw$} {:>posw$} ",
            crate::output::fmt_evalue(z * c_exp_f64(hit.lnp)),
            fmt_score(hit.score),
            fmt_bias(hit.bias),
            pad_right(shown_hit_name(hit, prefer_acc), namew),
            start,
            end,
        )?;
        out.write_all(truncate_for_textw(&hit.desc, descw))?;
        out.write_all(b"\n")?;
    }

    if !any_reported {
        // p7_tophits.c:1245 prints a blank line first.
        writeln!(
            out,
            "\n   [No hits detected that satisfy reporting thresholds]"
        )?;
    }

    writeln!(out)?;
    writeln!(out)?;
    writeln!(
        out,
        "Annotation for each hit{}:",
        if noali { " " } else { "  (and alignments)" }
    )?;
    if !any_reported {
        writeln!(
            out,
            "\n   [No targets detected that satisfy reporting thresholds]"
        )?;
        return Ok(());
    }

    for hit in &th.hits {
        if hit.flags & P7_IS_REPORTED == 0 {
            continue;
        }
        write_domain_hit_title(out, shown_hit_name(hit, prefer_acc), &hit.desc, textw)?;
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
            "    score  bias    Evalue   hmmfrom    hmm to     alifrom    ali to      envfrom    env to      mod len      acc"
        )
        ?;
        writeln!(
            out,
            "   ------ ----- ---------   -------   -------    --------- ---------    --------- ---------    ---------    ----"
        )
        ?;
        for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
            let (hmmfrom, hmmto) = dom
                .ad
                .as_ref()
                .map(|ad| (ad.hmmfrom, ad.hmmto))
                .unwrap_or((0, 0));
            let indicator = if dom.is_included { "!" } else { "?" };
            let hmm_left = if hmmfrom == 1 { '[' } else { '.' };
            let hmm_right = if hmmto == hit.n { ']' } else { '.' };
            let ali_left = if dom.iali == 1 { '[' } else { '.' };
            // C nhmmscan sets the alignment display's L to the model length.
            let ali_right = if dom.jali == hit.n as i64 { ']' } else { '.' };
            let env_left = if dom.ienv == 1 { '[' } else { '.' };
            let env_right = if dom.jenv == hit.n as i64 { ']' } else { '.' };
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
            ?;
        }
        writeln!(out)?;

        if !noali {
            writeln!(out, "  Alignment:")?;
            for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
                writeln!(
                    out,
                    "  score: {} bits",
                    crate::output::fmt_fixed1(dom.bitscore as f64)
                )?;
                if let Some(ref ad) = dom.ad {
                    crate::tophits::print_alidisplay_blocks(
                        out,
                        shown_hit_name(hit, prefer_acc),
                        qname,
                        ad,
                        None,
                        textw,
                    )?;
                }
                writeln!(out)?;
            }
        }
    }
    Ok(())
}
