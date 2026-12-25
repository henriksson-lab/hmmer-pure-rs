//! The "Internal pipeline statistics summary" block printed after each query.

use std::io::Write;

use crate::output::{fmt_fixed1, fmt_g, fmt_g3};

/// Whether queries are models searched against sequences, or sequences
/// scanned against models (C: `pli->mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatsMode {
    /// hmmsearch, phmmer, jackhmmer, nhmmer (`p7_SEARCH_SEQS`).
    SearchSeqs,
    /// hmmscan, nhmmscan (`p7_SCAN_MODELS`).
    ScanModels,
}

/// The pipeline accounting `p7_pli_Statistics` reports.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PipelineStatistics {
    pub(crate) mode: StatsMode,
    /// nhmmer-style long-target accounting (residues rather than targets).
    pub(crate) long_targets: bool,
    pub(crate) nmodels: u64,
    pub(crate) nnodes: u64,
    pub(crate) nseqs: u64,
    pub(crate) nres: u64,
    /// Targets (or, for long targets, residues) passing each filter stage.
    pub(crate) past_msv: u64,
    pub(crate) past_bias: u64,
    pub(crate) past_vit: u64,
    pub(crate) past_fwd: u64,
    /// Long targets only: number of reported hits and their aligned residues.
    pub(crate) n_output: u64,
    pub(crate) pos_output: u64,
    pub(crate) f1: f64,
    pub(crate) f2: f64,
    pub(crate) f3: f64,
    /// Not long targets: the search spaces used for E-values.
    pub(crate) z: f64,
    pub(crate) domz: f64,
    pub(crate) z_set_by_option: bool,
    pub(crate) domz_set_by_option: bool,
}

/// C: p7_pli_Statistics (hmmer/src/p7_pipeline.c)
///
/// Write the statistics block. As in all the Rust programs, C's run-time
/// footer (`# CPU time:` / `# Mc/sec:`) is omitted: it is not deterministic.
/// Zero divided by zero prints as C does on glibc x86, as `-nan`.
pub(crate) fn write_pipeline_statistics<W: Write + ?Sized>(
    out: &mut W,
    s: &PipelineStatistics,
) -> std::io::Result<()> {
    writeln!(out, "Internal pipeline statistics summary:")?;
    writeln!(out, "-------------------------------------")?;
    let ntargets = match s.mode {
        StatsMode::SearchSeqs => {
            writeln!(
                out,
                "Query model(s):              {:>15}  ({} nodes)",
                s.nmodels, s.nnodes
            )?;
            writeln!(
                out,
                "Target sequences:            {:>15}  ({} residues searched)",
                s.nseqs, s.nres
            )?;
            s.nseqs
        }
        StatsMode::ScanModels => {
            writeln!(
                out,
                "Query sequence(s):           {:>15}  ({} residues searched)",
                s.nseqs, s.nres
            )?;
            writeln!(
                out,
                "Target model(s):             {:>15}  ({} nodes)",
                s.nmodels, s.nnodes
            )?;
            s.nmodels
        }
    };

    if s.long_targets {
        let positions = s.nres.saturating_mul(s.nmodels);
        let frac = |n: u64| {
            if n == 0 && positions == 0 {
                "-nan".to_string()
            } else {
                fmt_g3(n as f64 / positions as f64)
            }
        };
        for (label, n, f) in [
            ("Residues passing SSV filter: ", s.past_msv, s.f1),
            ("Residues passing bias filter:", s.past_bias, s.f1),
            ("Residues passing Vit filter: ", s.past_vit, s.f2),
            ("Residues passing Fwd filter: ", s.past_fwd, s.f3),
        ] {
            writeln!(
                out,
                "{label}{n:>15}  ({}); expected ({})",
                frac(n),
                fmt_g3(f)
            )?;
        }
        writeln!(
            out,
            "Total number of hits:        {:>15}  ({})",
            s.n_output,
            frac(s.pos_output)
        )?;
    } else {
        let frac = |n: u64| {
            if ntargets > 0 {
                fmt_g(n as f64 / ntargets as f64)
            } else {
                "-nan".to_string()
            }
        };
        let nt = ntargets as f64;
        for (label, n, f) in [
            ("Passed MSV filter:           ", s.past_msv, s.f1),
            ("Passed bias filter:          ", s.past_bias, s.f1),
            ("Passed Vit filter:           ", s.past_vit, s.f2),
            ("Passed Fwd filter:           ", s.past_fwd, s.f3),
        ] {
            writeln!(
                out,
                "{label}{n:>15}  ({}); expected {} ({})",
                frac(n),
                fmt_fixed1(f * nt),
                fmt_g(f)
            )?;
        }
        writeln!(
            out,
            // C: %15.0f, which widens for a huge -Z/--domZ.
            "Initial search space (Z):    {:>15}  {}",
            crate::output::fmt_fixed0(s.z),
            if s.z_set_by_option {
                "[as set by --Z on cmdline]"
            } else {
                "[actual number of targets]"
            }
        )?;
        writeln!(
            out,
            // C: %15.0f, which widens for a huge -Z/--domZ.
            "Domain search space  (domZ): {:>15}  {}",
            crate::output::fmt_fixed0(s.domz),
            if s.domz_set_by_option {
                "[as set by --domZ on cmdline]"
            } else {
                "[number of targets reported over threshold]"
            }
        )?;
    }
    Ok(())
}
