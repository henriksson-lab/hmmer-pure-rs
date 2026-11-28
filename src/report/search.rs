//! hmmsearch/phmmer/jackhmmer reports: the per-query text report, tabular
//! outputs (--tblout, --domtblout, --pfamtblout) and table footers.
//!
//! C: p7_tophits_Targets, p7_tophits_Domains, p7_tophits_TabularTargets,
//! p7_tophits_TabularDomains, p7_tophits_TabularXfam and
//! p7_tophits_TabularTail (hmmer/src/p7_tophits.c). Moved verbatim from
//! `subcmd/hmmsearch.rs` (REFACTOR_PLAN.md Phase 1c).

use std::io::Write;

use crate::alphabet::Alphabet;
use crate::output::{fmt_bias, fmt_fixed1, fmt_fixed2, fmt_score, fmt_width5_1};
use crate::pipeline::Pipeline;
use crate::tophits::{Domain, Hit, TopHits};
use crate::util::cmath::c_exp_f64;

#[allow(unused_imports)]
use super::*;

/// Write per-sequence tabular output (`--tblout`).
///
/// Mirrors the non-long_target branch of C `p7_tophits_TabularTargets`
/// (`hmmer/src/p7_tophits.c`): a header trio (column widths sized to the
/// longest target name / accession and the query name / accession,
/// minimums 20/10/20/10) followed by one row per reported hit with full
/// sequence and best-domain stats.
///
/// `qname`/`qacc` identify the query; a missing or empty accession prints `-`.
/// `th` supplies reporting flags and output order. `z` is the effective target
/// count used to scale P-values into E-values. `show_header` controls column
/// headings. Scores are printed in bits.
///
/// # Panics
/// Panics if writing to `f` fails.
pub fn write_tblout<W: Write>(
    f: &mut W,
    qname: &str,
    qacc: Option<&str>,
    th: &TopHits,
    z: f64,
    show_header: bool,
) {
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
        .max(10);
    let qnamew = qname.len().max(20);
    let tname_hdrw = tnamew - 1;
    let qacc_s = qacc.filter(|s| !s.is_empty()).unwrap_or("-");
    let qaccw = qacc_s.len().max(10);

    if show_header {
        writeln!(
            f,
            "#{:>w$} {:>22} {:>22} {:>33}",
            "",
            "--- full sequence ----",
            "--- best 1 domain ----",
            "--- domain number estimation ----",
            w = tnamew + qnamew + taccw + qaccw + 2
        )
        .unwrap();
        writeln!(
            f,
            "#{:<tname_hdrw$} {:<taccw$} {:<qnamew$} {:<qaccw$} {:>9} {:>6} {:>5} {:>9} {:>6} {:>5} {:>5} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} description of target",
            " target name",
            "accession",
            "query name",
            "accession",
            "  E-value",
            " score",
            " bias",
            "  E-value",
            " score",
            " bias",
            "exp",
            "reg",
            "clu",
            " ov",
            "env",
            "dom",
            "rep",
            "inc"
        )
        .unwrap();
        writeln!(
            f,
            "#{:>tname_hdrw$} {:>taccw$} {:>qnamew$} {:>qaccw$} {:>9} {:>6} {:>5} {:>9} {:>6} {:>5} {:>5} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} ---------------------",
            "-------------------",
            "----------",
            "--------------------",
            "----------",
            "---------",
            "------",
            "-----",
            "---------",
            "------",
            "-----",
            "---",
            "---",
            "---",
            "---",
            "---",
            "---",
            "---",
            "---"
        )
        .unwrap();
    }

    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        let evalue = evalue_from_lnp(z, hit.lnp);
        let best_dom = best_domain(hit);
        let dom_evalue = best_dom
            .map(|d| evalue_from_lnp(z, d.lnp))
            .unwrap_or(evalue);
        let dom_score = best_dom.map(|d| d.bitscore).unwrap_or(hit.score);
        let dom_bias = best_dom.map(|d| d.dombias).unwrap_or(hit.bias);

        writeln!(
            f,
            "{:<tnamew$} {:<taccw$} {:<qnamew$} {:<qaccw$} {} {} {} {} {} {} {:>5} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} {}",
            hit.name,
            if hit.acc.is_empty() { "-" } else { &hit.acc },
            qname,
            qacc_s,
            crate::output::fmt_evalue(evalue),
            crate::output::fmt_score(hit.score),
            crate::output::fmt_bias(hit.bias),
            crate::output::fmt_evalue(dom_evalue),
            crate::output::fmt_score(dom_score),
            crate::output::fmt_bias(dom_bias),
            crate::output::fmt_width5_1(hit.nexpected as f64),
            hit.nregions,
            hit.nclustered,
            hit.noverlaps,
            hit.nenvelopes,
            hit.ndom,
            hit.nreported,
            hit.nincluded,
            if hit.desc.is_empty() { "-" } else { &hit.desc },
        ).unwrap();
    }
}

/// Borrow the highest-bit-score domain, or `None` if `hit.dcl` is empty.
/// Ties between finite scores select the first domain in stored order.
pub fn best_domain(hit: &Hit) -> Option<&Domain> {
    // C p7_pipeline.c:1110 uses a strict `>` scan, so the FIRST domain with the
    // maximum bitscore wins on a tie. `Iterator::max_by` keeps the LAST max, so
    // fold manually replacing only on a strict increase.
    hit.dcl
        .iter()
        .fold(None, |best: Option<&Domain>, d| match best {
            Some(b) if b.bitscore >= d.bitscore => Some(b),
            _ => Some(d),
        })
}

/// Write the human-readable sequence/domain tables and optional alignments.
///
/// `th` supplies hit/domain reporting flags and ordering. `model_name`,
/// `model_acc`, `model_len` (match states), and optional `model_cs` describe the
/// query HMM. `z` and `domz` are the search-space multipliers for sequence and
/// conditional domain E-values. `textw` is the display width (zero disables
/// wrapping); `show_acc` prefers accessions, `noali` suppresses alignments, and
/// `show_hit_status` enables iterative-search status markers.
///
/// # Panics
/// Panics if writing to `out` fails.
pub fn write_standard_stdout_tables<W: Write>(
    out: &mut W,
    th: &TopHits,
    model_name: &str,
    model_acc: &str,
    model_len: usize,
    model_cs: Option<&[u8]>,
    z: f64,
    domz: f64,
    textw: usize,
    show_acc: bool,
    noali: bool,
    show_hit_status: bool,
) {
    let target_namew = th
        .hits
        .iter()
        .map(|hit| shown_hit_name(hit, show_acc).len())
        .max()
        .unwrap_or(0)
        .max(8);
    let target_descw = if textw > 0 {
        textw.saturating_sub(target_namew + 61).max(32)
    } else {
        0
    };

    writeln!(
        out,
        "Scores for complete sequences (score includes all domains):"
    )
    .unwrap();
    writeln!(
        out,
        "   --- full sequence ---   --- best 1 domain ---    -#dom-"
    )
    .unwrap();
    writeln!(
        out,
        "    E-value  score  bias    E-value  score  bias    exp  N  {:<target_namew$} Description",
        "Sequence"
    )
    .unwrap();
    writeln!(
        out,
        "    ------- ------ -----    ------- ------ -----   ---- --  {:<target_namew$} -----------",
        "--------"
    )
    .unwrap();

    let mut any_reported = false;
    let mut have_printed_incthresh = false;
    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        if hit.flags & crate::tophits::P7_IS_INCLUDED == 0 && !have_printed_incthresh {
            writeln!(out, "  ------ inclusion threshold ------").unwrap();
            have_printed_incthresh = true;
        }
        any_reported = true;
        let evalue = evalue_from_lnp(z, hit.lnp);
        let best_dom = best_domain(hit);
        let dom_evalue = best_dom
            .map(|d| evalue_from_lnp(z, d.lnp))
            .unwrap_or(evalue);
        let dom_score = best_dom.map(|d| d.bitscore).unwrap_or(hit.score);
        let dom_bias = best_dom.map(|d| d.dombias).unwrap_or(hit.bias);
        let desc = truncate_for_textw(&hit.desc, target_descw);
        let status = if show_hit_status
            && hit.flags & crate::tophits::P7_IS_INCLUDED != 0
            && hit.flags & crate::tophits::P7_IS_NEW != 0
        {
            '+'
        } else if show_hit_status && hit.flags & crate::tophits::P7_IS_DROPPED != 0 {
            '-'
        } else {
            ' '
        };

        writeln!(
            out,
            "{} {} {} {}  {} {} {}  {} {:2}  {:<target_namew$}  {}",
            status,
            crate::output::fmt_evalue(evalue),
            fmt_score(hit.score),
            fmt_bias(hit.bias),
            crate::output::fmt_evalue(dom_evalue),
            fmt_score(dom_score),
            fmt_bias(dom_bias),
            fmt_width5_1(hit.nexpected as f64),
            hit.nreported,
            shown_hit_name(hit, show_acc),
            desc,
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

    writeln!(out).unwrap();
    writeln!(out).unwrap();

    if noali {
        writeln!(out, "Domain annotation for each sequence:").unwrap();
    } else {
        writeln!(out, "Domain annotation for each sequence (and alignments):").unwrap();
    }
    if !any_reported {
        writeln!(
            out,
            "\n   [No targets detected that satisfy reporting thresholds]"
        )
        .unwrap();
    }

    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }

        let domain_descw = if textw > 0 {
            textw
                .saturating_sub(shown_hit_name(hit, show_acc).len() + 5)
                .max(32)
        } else {
            0
        };
        let desc = truncate_for_textw(&hit.desc, domain_descw);
        writeln!(out, ">> {}  {}", shown_hit_name(hit, show_acc), desc).unwrap();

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
            let c_evalue = evalue_from_lnp(domz, dom.lnp);
            let i_evalue = evalue_from_lnp(z, dom.lnp);
            let indicator = if dom.is_included { '!' } else { '?' };

            let (hf, ht) = if let Some(ref ad) = dom.ad {
                (ad.hmmfrom, ad.hmmto)
            } else {
                (1, model_len)
            };
            let hmm_left = if hf == 1 { '[' } else { '.' };
            let hmm_right = if ht == model_len { ']' } else { '.' };
            let seq_left = if dom.iali == 1 { '[' } else { '.' };
            let seq_right = if dom.jali == hit.n as i64 { ']' } else { '.' };
            let env_left = if dom.ienv == 1 { '[' } else { '.' };
            let env_right = if dom.jenv == hit.n as i64 { ']' } else { '.' };
            let acc = dom.oasc / (1.0 + (dom.jenv - dom.ienv).abs() as f32);

            writeln!(
                out,
                " {:3} {} {} {} {} {} {:7} {:7} {}{} {:7} {:7} {}{} {:7} {:7} {}{} {}",
                reported_idx,
                indicator,
                fmt_score(dom.bitscore),
                fmt_bias(dom.dombias),
                crate::output::fmt_evalue(c_evalue),
                crate::output::fmt_evalue(i_evalue),
                hf,
                ht,
                hmm_left,
                hmm_right,
                dom.iali,
                dom.jali,
                seq_left,
                seq_right,
                dom.ienv,
                dom.jenv,
                env_left,
                env_right,
                fmt_fixed2(acc as f64),
            )
            .unwrap();
        }

        writeln!(out).unwrap();

        if !noali {
            writeln!(out, "  Alignments for each domain:").unwrap();
            let mut reported_idx = 0usize;
            for dom in hit.dcl.iter().filter(|dom| dom.is_reported) {
                reported_idx += 1;
                writeln!(
                    out,
                    "  == domain {}  score: {} bits;  conditional E-value: {}",
                    reported_idx,
                    fmt_fixed1(dom.bitscore as f64),
                    crate::output::fmt_evalue(evalue_from_lnp(domz, dom.lnp)).trim()
                )
                .unwrap();

                if let Some(ref ad) = dom.ad {
                    let mut ad_for_print = ad.clone();
                    if ad_for_print.rfline.is_empty() {
                        ad_for_print.model = ad_for_print.model.to_ascii_lowercase();
                        ad_for_print.mline = ad_for_print.mline.to_ascii_lowercase();
                    }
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
                    // Honor --acc on both the model and sequence sides
                    // (C p7_alidisplay.c:1176-1180): each side shows its
                    // accession when --acc is set and the accession is non-empty,
                    // else falls back to the name.
                    crate::tophits::print_alidisplay_blocks_acc(
                        out,
                        model_name,
                        model_acc,
                        &hit.name,
                        &hit.acc,
                        &ad_for_print,
                        cs_line.as_deref(),
                        textw,
                        show_acc,
                    );
                }
                writeln!(out).unwrap();
            }
        }
    }

    writeln!(out).unwrap();
    writeln!(out).unwrap();
}

/// Write per-domain tabular output (`--domtblout`).
///
/// Mirrors C `p7_tophits_TabularDomains` (`hmmer/src/p7_tophits.c`). Emits one
/// row per reported domain with full-sequence stats plus per-domain c-Evalue,
/// i-Evalue, score, bias, and hmm/ali/env coordinate triples. Column widths
/// auto-fit target names and accessions, with 20/10 minimums.
///
/// `qname`/`qacc` identify the query and `qlen` is its model length in match
/// states. `th` supplies reporting flags and output order. `z` scales sequence
/// and independent-domain P-values; `domz` scales conditional-domain P-values.
/// `show_header` controls column headings. Coordinates are one-based inclusive.
///
/// # Panics
/// Panics if writing to `f` fails.
pub fn write_domtblout<W: Write>(
    f: &mut W,
    qname: &str,
    qacc: Option<&str>,
    qlen: usize,
    th: &TopHits,
    z: f64,
    domz: f64,
    show_header: bool,
) {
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
        .max(10);
    let qnamew = qname.len().max(20);
    let tname_hdrw = tnamew - 1;
    let qacc_s = qacc.filter(|s| !s.is_empty()).unwrap_or("-");
    let qaccw = qacc_s.len().max(10);

    if show_header {
        writeln!(
            f,
            "#{:>w$} {:>22} {:>40} {:>11} {:>11} {:>11}",
            "",
            "--- full sequence ---",
            "-------------- this domain -------------",
            "hmm coord",
            "ali coord",
            "env coord",
            w = tnamew + qnamew + 15 + taccw + qaccw - 1
        )
        .unwrap();
        writeln!(
            f,
            "#{:<tname_hdrw$} {:<taccw$} {:>5} {:<qnamew$} {:<qaccw$} {:>5} {:>9} {:>6} {:>5} {:>3} {:>3} {:>9} {:>9} {:>6} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>4} description of target",
            " target name",
            "accession",
            "tlen",
            "query name",
            "accession",
            "qlen",
            "E-value",
            "score",
            "bias",
            "#",
            "of",
            "c-Evalue",
            "i-Evalue",
            "score",
            "bias",
            "from",
            "to",
            "from",
            "to",
            "from",
            "to",
            "acc"
        )
        .unwrap();
        writeln!(
            f,
            "#{:>tname_hdrw$} {:>taccw$} {:>5} {:>qnamew$} {:>qaccw$} {:>5} {:>9} {:>6} {:>5} {:>3} {:>3} {:>9} {:>9} {:>6} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>4} ---------------------",
            "-------------------",
            "----------",
            "-----",
            "--------------------",
            "----------",
            "-----",
            "---------",
            "------",
            "-----",
            "---",
            "---",
            "---------",
            "---------",
            "------",
            "-----",
            "-----",
            "-----",
            "-----",
            "-----",
            "-----",
            "-----",
            "----"
        )
        .unwrap();
    }

    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        let evalue = evalue_from_lnp(z, hit.lnp);

        let mut reported_idx = 0usize;
        for dom in &hit.dcl {
            if !dom.is_reported {
                continue;
            }
            reported_idx += 1;
            let c_evalue = evalue_from_lnp(domz, dom.lnp);
            let i_evalue = evalue_from_lnp(z, dom.lnp);
            let (hmmfrom, hmmto, acc) = if let Some(ref ad) = dom.ad {
                let acc = dom.oasc / (1.0 + (dom.jenv - dom.ienv).abs() as f32);
                (ad.hmmfrom, ad.hmmto, acc)
            } else {
                (1, qlen, 0.0)
            };

            writeln!(
            f,
                "{:<tnamew$} {:<taccw$} {:>5} {:<qnamew$} {:<qaccw$} {:>5} {} {} {} {:>3} {:>3} {} {} {} {} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {} {}",
                hit.name,
                if hit.acc.is_empty() { "-" } else { &hit.acc },
                hit.n,
                qname,
                qacc_s,
                qlen,
                crate::output::fmt_evalue(evalue),
                crate::output::fmt_score(hit.score),
                crate::output::fmt_bias(hit.bias),
                reported_idx,
                hit.nreported,
                crate::output::fmt_evalue(c_evalue),
                crate::output::fmt_evalue(i_evalue),
                crate::output::fmt_score(dom.bitscore),
                crate::output::fmt_bias(dom.dombias),
                hmmfrom,
                hmmto,
                dom.iali,
                dom.jali,
                dom.ienv,
                dom.jenv,
                crate::output::fmt_width4_2(acc as f64),
                if hit.desc.is_empty() { "-" } else { &hit.desc },
            ).unwrap();
        }
    }
}


pub(crate) fn write_pfamtblout_with_pipeline<W: Write>(
    f: &mut W,
    _qname: &str,
    _qacc: Option<&str>,
    qlen: usize,
    th: &TopHits,
    pli: &Pipeline,
    z: f64,
    _domz: f64,
) {
    let tnamew = th
        .hits
        .iter()
        .map(|h| h.name.len())
        .max()
        .unwrap_or(0)
        .max(20);

    writeln!(f, "# Sequence scores").unwrap();
    writeln!(f, "# ---------------").unwrap();
    writeln!(f, "#").unwrap();
    writeln!(
        f,
        "# {:<tname_hdrw$} {:>6} {:>9} {:>3} {:>5} {:>5}    description",
        "name",
        " bits",
        "  E-value",
        "n",
        "exp",
        " bias",
        tname_hdrw = tnamew - 1,
    )
    .unwrap();
    writeln!(
        f,
        "# {:>tname_hdrw$} {:>6} {:>9} {:>3} {:>5} {:>5}    ---------------------",
        "-------------------",
        "------",
        "---------",
        "---",
        "-----",
        "-----",
        tname_hdrw = tnamew - 1,
    )
    .unwrap();

    for hit in &th.hits {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        let evalue = evalue_from_lnp(z, hit.lnp);
        writeln!(
            f,
            "{:<tnamew$}  {} {:>9} {:>3} {:>5} {}    {}",
            hit.name,
            crate::output::fmt_score(hit.score),
            crate::output::fmt_evalue(evalue),
            hit.ndom,
            crate::output::fmt_width5_1(hit.nexpected as f64),
            crate::output::fmt_bias(hit.bias),
            if hit.desc.is_empty() { "-" } else { &hit.desc },
        )
        .unwrap();
    }

    writeln!(f).unwrap();
    writeln!(f, "# Domain scores").unwrap();
    writeln!(f, "# -------------").unwrap();
    writeln!(f, "#").unwrap();
    writeln!(
        f,
        "# {:<tname_hdrw$} {:>6} {:>9} {:>5} {:>5} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}     description",
        " name",
        "bits",
        "E-value",
        "hit",
        "bias",
        "env-st",
        "env-en",
        "ali-st",
        "ali-en",
        "hmm-st",
        "hmm-en",
        tname_hdrw = tnamew - 1,
    )
    .unwrap();
    writeln!(
        f,
        "# {:>tname_hdrw$} {:>6} {:>9} {:>5} {:>5} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}      ---------------------",
        "-------------------",
        "------",
        "---------",
        "-----",
        "-----",
        "------",
        "------",
        "------",
        "------",
        "------",
        "------",
        tname_hdrw = tnamew - 1,
    )
    .unwrap();

    // Build one pseudo-hit per *reported* domain, recording `ndom_reported`:
    // the 1-based ordinal of this domain among the reported domains of its
    // parent hit (C p7_tophits.c:1897-1906, `domhit->ndom = ndomReported`).
    // This is the value printed in the `hit` column — NOT the absolute dcl
    // index (which would skip over any unreported intervening domains).
    let mut reported_domains = Vec::new();
    for (hit_idx, hit) in th.hits.iter().enumerate() {
        if hit.flags & crate::tophits::P7_IS_REPORTED == 0 {
            continue;
        }
        let mut ndom_reported = 0usize;
        for dom in hit.dcl.iter() {
            if dom.is_reported {
                ndom_reported += 1;
                reported_domains.push((hit_idx, ndom_reported, hit, dom));
            }
        }
    }
    reported_domains.sort_by(|a, b| compare_pfamtblout_domain_pseudo_hits(a, b, pli));

    for (_hit_idx, ndom_reported, hit, dom) in reported_domains {
        let i_evalue = evalue_from_lnp(z, dom.lnp);
        let (hmmfrom, hmmto) = if let Some(ref ad) = dom.ad {
            (ad.hmmfrom, ad.hmmto)
        } else {
            (1, qlen)
        };
        writeln!(
            f,
            "{:<tnamew$}  {} {:>9} {:>5} {} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}     {}",
            hit.name,
            crate::output::fmt_score(dom.bitscore),
            crate::output::fmt_evalue(i_evalue),
            ndom_reported,
            crate::output::fmt_bias(dom.dombias),
            dom.ienv,
            dom.jenv,
            dom.iali,
            dom.jali,
            hmmfrom,
            hmmto,
            if hit.desc.is_empty() { "-" } else { &hit.desc },
        )
        .unwrap();
    }
}

/// Write HMMER table provenance comments and the completion marker to `f`.
///
/// `program` and `pipeline_mode` label the run; `query_file`, `target_file`,
/// and `cmdline` are displayed as supplied. Adds the current directory and time.
///
/// # Panics
/// Panics if writing fails.
pub fn write_table_footer<W: Write>(
    f: &mut W,
    program: &str,
    pipeline_mode: &str,
    query_file: &std::path::Path,
    target_file: &std::path::Path,
    cmdline: &str,
) {
    writeln!(f, "#").unwrap();
    writeln!(f, "# Program:         {}", program).unwrap();
    writeln!(f, "# Version:         3.4 (Aug 2023)").unwrap();
    writeln!(f, "# Pipeline mode:   {}", pipeline_mode).unwrap();
    writeln!(f, "# Query file:      {}", query_file.display()).unwrap();
    writeln!(f, "# Target file:     {}", target_file.display()).unwrap();
    writeln!(f, "# Option settings: {} ", cmdline).unwrap();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| String::new());
    writeln!(f, "# Current dir:     {}", cwd).unwrap();
    writeln!(
        f,
        "# Date:            {}",
        crate::output::format_hmmer_date(std::time::SystemTime::now())
    )
    .unwrap();
    writeln!(f, "# [ok]").unwrap();
}

/// Build and write the `-A` multiple alignment of all included domains.
///
/// Faithful port of the `-A` block in `hmmer/src/hmmsearch.c:554-572` and
/// `hmmer/src/phmmer.c:620-638`: it calls `p7_tophits_Alignment(th, abc,
/// NULL,NULL, 0, p7_ALL_CONSENSUS_COLS, &msa)` to assemble a real
/// column-aligned MSA of every included domain (sequence names `name/from-to`,
/// `#=GS DE [subseq from]` lines, `#=GC RF`, `#=GR PP`, all aligned to the model
/// consensus columns), sets `#=GF ID/AC/DE/AU`, then writes Stockholm
/// (`textw > 0`) or Pfam (`textw == 0`). Returns the number of sequences in the
/// MSA when one was produced (so the caller can print the matching
/// `# Alignment of N hits ... saved to:` line), or `None` if no hits satisfy
/// the inclusion thresholds.
///
/// `name`/`acc`/`desc` are the per-tool GF annotation (hmmsearch: model
/// name/acc/desc; phmmer: the model/query name plus optional query acc/desc),
/// and `author` is e.g. `"hmmsearch (HMMER 3.4)"` / `"phmmer (HMMER 3.4)"`.
///
/// Reuses the same `tophits::included_alignment` + Stockholm writer that
/// `jackhmmer` uses. As in C, `textw > 0` writes Stockholm in 200-column
/// blocks and `--notextw` (`textw == 0`) writes one unwrapped Pfam block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_ali_output<W: Write>(
    f: &mut W,
    abc: &Alphabet,
    model_len: usize,
    name: &str,
    acc: Option<&str>,
    desc: Option<&str>,
    author: &str,
    th: &TopHits,
    textw: usize,
) -> Option<usize> {
    // p7_ALL_CONSENSUS_COLS (hmmsearch.c:559, phmmer.c:623).
    let mut msa = crate::tophits::included_alignment(th, abc, model_len, None, true, name)?;
    msa.acc = acc.filter(|s| !s.is_empty()).map(|s| s.to_string());
    msa.desc = desc.filter(|s| !s.is_empty()).map(|s| s.to_string());
    msa.author = Some(author.to_string());
    let nseq = msa.nseq;
    crate::report::write_tophits_alignment_msa_stockholm(f, &msa, textw);
    Some(nseq)
}

#[inline]
pub(crate) fn evalue_from_lnp(scale: f64, lnp: f64) -> f64 {
    scale * c_exp_f64(lnp)
}

pub(crate) fn shown_hit_name(hit: &Hit, show_acc: bool) -> &str {
    if show_acc && !hit.acc.is_empty() {
        &hit.acc
    } else {
        &hit.name
    }
}

pub(crate) fn truncate_for_textw(s: &str, width: usize) -> String {
    if width == 0 {
        return s.to_string();
    }
    s.chars().take(width).collect()
}

pub(crate) fn compare_pfamtblout_domain_pseudo_hits(
    a: &(usize, usize, &Hit, &Domain),
    b: &(usize, usize, &Hit, &Domain),
    pli: &Pipeline,
) -> std::cmp::Ordering {
    // C p7_tophits.c:1910 keys the pfamtblout domain pseudo-hits purely on
    // pli->inc_by_E: `sortkey = inc_by_E ? -lnP : bitscore`, sorted descending.
    // Expressed as an ascending key (matching this module's convention): use
    // `lnp` when inc_by_e (asc lnp == desc -lnP) else `-bitscore` (asc -bits ==
    // desc bits). This differs from the shared `pli.hit_sortkey`, which keys on
    // the broader `score_sort_active()` predicate; we key locally on inc_by_e to
    // avoid touching pipeline.rs.
    let pfam_key = |bitscore: f32, lnp: f64| -> f64 {
        if pli.inc_by_e {
            lnp
        } else {
            -(bitscore as f64)
        }
    };
    let a_key = pfam_key(a.3.bitscore, a.3.lnp);
    let b_key = pfam_key(b.3.bitscore, b.3.lnp);
    a_key
        .partial_cmp(&b_key)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| a.2.name.cmp(&b.2.name))
        .then_with(|| {
            let a_dir = if a.3.iali < a.3.jali { 1 } else { -1 };
            let b_dir = if b.3.iali < b.3.jali { 1 } else { -1 };
            if a_dir != b_dir {
                b_dir.cmp(&a_dir)
            } else {
                a.3.iali.cmp(&b.3.iali)
            }
        })
}
