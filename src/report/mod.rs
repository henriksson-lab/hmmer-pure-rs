//! Text reports and tabular outputs for search results, written to any
//! `std::io::Write`. One place for the formats C keeps in p7_tophits.c and
//! p7_pipeline.c (REFACTOR_PLAN.md Phase 1c).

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
