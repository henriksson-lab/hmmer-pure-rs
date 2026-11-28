//! Text reports and tabular outputs for search results, written to any
//! `std::io::Write`. One place for the formats C keeps in p7_tophits.c and
//! p7_pipeline.c (REFACTOR_PLAN.md Phase 1c).
//!
//! Most writers are reached through result types (for example
//! [`crate::SearchResults::write_report`]). This module exposes the pieces
//! those methods share: [`ReportOptions`] and the tabular-file footer.

mod alignment;
mod nucleotide;
mod scan;
mod search;
mod stats;

pub(crate) use alignment::*;
pub(crate) use nucleotide::*;
pub(crate) use scan::*;
pub(crate) use search::*;
pub(crate) use stats::*;

pub use search::{write_table_footer, TableTail};

use std::io::{self, Write};

/// Layout of a text report; `Default` equals the CLI defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReportOptions {
    /// Prefer accessions over names where both exist (`--acc`; default false).
    pub show_accessions: bool,
    /// Print the alignment of each domain (default true; `--noali` turns
    /// it off).
    pub alignments: bool,
    /// Maximum line width for alignments (`--textw`, default 120), or `None`
    /// for unlimited (`--notextw`). The CLI requires at least 120.
    pub line_width: Option<usize>,
}

impl Default for ReportOptions {
    fn default() -> Self {
        Self {
            show_accessions: false,
            alignments: true,
            line_width: Some(120),
        }
    }
}

impl ReportOptions {
    /// The internal width convention: 0 means unlimited.
    pub(crate) fn textw(&self) -> usize {
        self.line_width.unwrap_or(0)
    }
}

/// The `Query:` / `Accession:` / `Description:` lines that open each query's
/// section of a report when the query is a model (`[M=..]`).
///
/// C: the query block of `serial_master` (hmmer/src/hmmsearch.c).
pub(crate) fn write_model_query_header<W: Write + ?Sized>(
    out: &mut W,
    name: &str,
    m: usize,
    acc: Option<&str>,
    desc: Option<&str>,
) -> io::Result<()> {
    writeln!(out, "Query:       {name}  [M={m}]")?;
    if let Some(acc) = acc.filter(|s| !s.is_empty()) {
        writeln!(out, "Accession:   {acc}")?;
    }
    if let Some(desc) = desc.filter(|s| !s.is_empty()) {
        writeln!(out, "Description: {desc}")?;
    }
    Ok(())
}

/// The `Query:` lines for a query sequence (`[L=..]`), as phmmer, jackhmmer,
/// hmmscan and nhmmscan print them.
pub(crate) fn write_sequence_query_header<W: Write + ?Sized>(
    out: &mut W,
    name: &str,
    len: usize,
    acc: Option<&str>,
    desc: Option<&str>,
) -> io::Result<()> {
    writeln!(out, "Query:       {name}  [L={len}]")?;
    if let Some(acc) = acc.filter(|s| !s.is_empty()) {
        writeln!(out, "Accession:   {acc}")?;
    }
    if let Some(desc) = desc.filter(|s| !s.is_empty()) {
        writeln!(out, "Description: {desc}")?;
    }
    Ok(())
}
