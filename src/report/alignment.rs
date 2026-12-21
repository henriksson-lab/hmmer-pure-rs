//! Stockholm output of hit alignments (`-A`, jackhmmer checkpoints).
//!
//! C: p7_tophits_Alignment plus esl_msafile_Write (Stockholm/Pfam). Moved
//! verbatim from `subcmd/jackhmmer.rs` (REFACTOR_PLAN.md Phase 1c).

use std::io::Write;

use crate::msa::{stockholm_name_prefix_width, Msa};
use crate::output::pad_right;

#[allow(unused_imports)]
use super::*;

/// Render an in-memory `Msa` as a Stockholm 1.0 file, emitting `#=GF`,
/// per-sequence `#=GS` descriptions, residue rows, per-row `#=GR ... PP`,
/// and `#=GC PP_cons`/`#=GC RF` consensus annotation.
///
/// Column widths are computed exactly as Easel's `stockholm_write()`
/// (hmmer/easel/esl_msafile_stockholm.c:1069): the left margin is
/// `max(maxname+1, maxgc+6, maxname+maxgr+7)`, `#=GF` tags pad to `maxgf`
/// (>=2), `#=GS` name fields to `maxname`, residue-row names to `margin-1`,
/// `#=GR` to `maxname` + a `margin-maxname-7` tag field, and `#=GC` to
/// `margin-6`. This is written as a single unwrapped block, i.e. equivalent to
/// Easel's Pfam format (`cpl == alen`); Easel's default Stockholm wraps at 200
/// aligned residues per block, so for alignments wider than 200 columns the
/// block layout would differ (the per-line annotation is identical).
///
/// When `fold_inserts_to_match` is `true`, residue rows are uppercased and
/// insert-gap '.' characters are rewritten to '-'. This reproduces how
/// `jackhmmer` renders its `-A`/checkpoint MSAs: jackhmmer's MSA carries the
/// real Viterbi-traced query (`p7_tophits_Alignment(th, abc, &qsq, &qtr, 1,
/// ...)`), whose presence collapses the round's insert columns into the
/// model's consensus (match) columns, so C emits '-'/uppercase there. phmmer
/// and hmmsearch build the same MSA without the query (`inc_n == 0`) and keep
/// the raw insert representation ('.'/lowercase), so they pass `false`.
#[cfg(feature = "cli")]
pub(crate) fn write_stockholm_msa(out: &mut dyn Write, msa: &Msa) -> std::io::Result<()> {
    write_stockholm_msa_inner(out, msa, true, msa.alen.max(1))
}

/// C's `esl_msafile_stockholm_Write()` block width: 200 aligned columns per
/// block for `eslMSAFILE_STOCKHOLM`, one unwrapped block (`cpl == alen`) for
/// `eslMSAFILE_PFAM` (esl_msafile_stockholm.c:355-360). The search programs
/// pick the format from `textw`: Stockholm when `textw > 0`, Pfam under
/// `--notextw` (hmmsearch.c:566-567, phmmer.c:630-631, jackhmmer.c:723-724).
pub(crate) fn stockholm_cpl_for_textw(textw: usize, alen: usize) -> usize {
    if textw > 0 {
        200
    } else {
        alen.max(1)
    }
}

/// As [`write_stockholm_msa`], with the block width chosen from `textw` the
/// way C's `-A` output does.
pub(crate) fn write_stockholm_msa_for_textw(
    out: &mut dyn Write,
    msa: &Msa,
    textw: usize,
) -> std::io::Result<()> {
    write_stockholm_msa_inner(out, msa, true, stockholm_cpl_for_textw(textw, msa.alen))
}

/// Same Stockholm writer, but emitting the raw `p7_tophits_Alignment` text
/// (insert columns kept as '.'/lowercase). Used by phmmer and hmmsearch `-A`,
/// which build the MSA without the query (`inc_n == 0`) and so match C's
/// `esl_msafile_Write` byte-for-byte without any insert folding. `textw`
/// selects Stockholm (200-column blocks) or Pfam (unwrapped) as in C.
#[cfg(feature = "cli")]
pub(crate) fn write_tophits_alignment_msa_stockholm(
    out: &mut dyn Write,
    msa: &Msa,
    textw: usize,
) -> std::io::Result<()> {
    write_stockholm_msa_inner(out, msa, false, stockholm_cpl_for_textw(textw, msa.alen))
}

/// Columns `pos..end` of an alignment row, clipped to the row: rows of an
/// `Msa` built by hand need not all be `alen` long.
fn columns(row: &[u8], pos: usize, end: usize) -> &[u8] {
    let end = end.min(row.len());
    row.get(pos.min(end)..end).unwrap_or_default()
}

pub(crate) fn write_stockholm_msa_inner(
    out: &mut dyn Write,
    msa: &Msa,
    fold_inserts_to_match: bool,
    cpl: usize,
) -> std::io::Result<()> {
    let prefix_width = stockholm_name_prefix_width(&msa.sqname);
    let maxname = msa.sqname.iter().map(|name| name.len()).max().unwrap_or(0) + prefix_width;
    let write_name = |out: &mut dyn Write, index, name: &str, width| {
        if prefix_width != 0 {
            write!(out, "{index:0digits$}|", digits = prefix_width - 1)?;
        }
        write!(out, "{}", pad_right(name, width - prefix_width))
    };
    // maxgf: longest #=GF tag. We only ever emit ID/AC/DE/AU, all 2 chars,
    // and Easel floors maxgf at 2.
    let maxgf = 2usize;
    // maxgc: PP_cons => 7, RF and MM => 2.
    let mut maxgc = 0usize;
    if msa.pp_cons.is_some() {
        maxgc = maxgc.max(7);
    }
    if msa.rf.is_some() || msa.mm.is_some() {
        maxgc = maxgc.max(2);
    }
    // maxgr: PP rows => 2.
    let maxgr = if msa.pp.iter().any(|pp| pp.is_some()) {
        2usize
    } else {
        0
    };
    let mut margin = maxname + 1;
    if maxgc > 0 && maxgc + 6 > margin {
        margin = maxgc + 6;
    }
    if maxgr > 0 && maxname + maxgr + 7 > margin {
        margin = maxname + maxgr + 7;
    }

    writeln!(out, "# STOCKHOLM 1.0")?;
    if prefix_width != 0 {
        writeln!(
            out,
            "# WARNING: seq names have been made unique by adding a prefix of \"<seq#>|\""
        )?;
    }
    if !msa.name.is_empty() {
        writeln!(out, "#=GF {:<maxgf$} {}", "ID", msa.name)?;
    }
    if let Some(acc) = &msa.acc {
        if !acc.is_empty() {
            writeln!(out, "#=GF {:<maxgf$} {}", "AC", acc)?;
        }
    }
    if let Some(desc) = &msa.desc {
        if !desc.is_empty() {
            writeln!(out, "#=GF {:<maxgf$} {}", "DE", desc)?;
        }
    }
    if let Some(author) = &msa.author {
        if !author.is_empty() {
            writeln!(out, "#=GF {:<maxgf$} {}", "AU", author)?;
        }
    }
    writeln!(out)?;

    // GS section, in Easel's order: AC block, then DE block, each followed by
    // a blank line (esl_msafile_stockholm.c:1183-1199). C emits the AC block
    // whenever the msa has an sqacc array, which esl_msa_SetSeqAccession
    // allocates on the first sequence that carries an accession.
    if !msa.sqacc.iter().all(|acc| acc.is_empty()) {
        for (index, (name, acc)) in msa.sqname.iter().zip(&msa.sqacc).enumerate() {
            if !acc.is_empty() {
                write!(out, "#=GS ")?;
                write_name(out, index, name, maxname)?;
                writeln!(out, " AC {acc}")?;
            }
        }
        writeln!(out)?;
    }
    if !msa.sqdesc.iter().all(|desc| desc.is_empty()) {
        for (index, (name, desc)) in msa.sqname.iter().zip(&msa.sqdesc).enumerate() {
            if !desc.is_empty() {
                write!(out, "#=GS ")?;
                write_name(out, index, name, maxname)?;
                writeln!(out, " DE {desc}")?;
            }
        }
        writeln!(out)?;
    }

    let gr_tag_width = margin.saturating_sub(maxname + 7);
    let cpl = cpl.max(1);
    let mut pos = 0usize;
    while pos < msa.alen {
        let end = (pos + cpl).min(msa.alen);
        for (index, ((name, row), pp)) in msa.sqname.iter().zip(&msa.aseq).zip(&msa.pp).enumerate()
        {
            // The builder (`tophits::included_alignment`) emits Easel's digital-MSA
            // text form, where match-column gaps are '-', insert-column gaps are
            // '.', and inserted residues are lowercase. C's `esl_msafile_Write`
            // textizes those bytes unchanged (phmmer/hmmsearch path). jackhmmer's
            // MSA instead collapses inserts into the consensus, so we optionally
            // uppercase and fold '.'->'-' to match its C rendering.
            let rendered: std::borrow::Cow<'_, [u8]> = if fold_inserts_to_match {
                std::borrow::Cow::Owned(
                    columns(row, pos, end)
                        .iter()
                        .map(|&ch| match ch {
                            b'.' => b'-',
                            b'a'..=b'z' => ch.to_ascii_uppercase(),
                            _ => ch,
                        })
                        .collect(),
                )
            } else {
                std::borrow::Cow::Borrowed(columns(row, pos, end))
            };
            // Alignment text is written as bytes: Easel writes it unchanged.
            write_name(out, index, name, margin - 1)?;
            out.write_all(b" ")?;
            out.write_all(&rendered)?;
            out.write_all(b"\n")?;
            if let Some(pp) = pp {
                write!(out, "#=GR ")?;
                write_name(out, index, name, maxname)?;
                write!(out, " {:<gr_tag_width$} ", "PP")?;
                out.write_all(columns(pp, pos, end))?;
                out.write_all(b"\n")?;
            }
        }
        if let Some(pp_cons) = &msa.pp_cons {
            write!(out, "#=GC {:<width$} ", "PP_cons", width = margin - 6)?;
            out.write_all(columns(pp_cons, pos, end))?;
            out.write_all(b"\n")?;
        }
        if let Some(rf) = &msa.rf {
            write!(out, "#=GC {:<width$} ", "RF", width = margin - 6)?;
            out.write_all(columns(rf, pos, end))?;
            out.write_all(b"\n")?;
        }
        if let Some(mm) = &msa.mm {
            write!(out, "#=GC {:<width$} ", "MM", width = margin - 6)?;
            out.write_all(columns(mm, pos, end))?;
            out.write_all(b"\n")?;
        }
        pos = end;
        if pos < msa.alen {
            writeln!(out)?;
        }
    }
    writeln!(out, "//")?;
    Ok(())
}
