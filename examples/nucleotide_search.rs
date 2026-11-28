//! Search a DNA/RNA profile HMM against a FASTA file, using all cores.
//!
//! Run with optimizations; a debug build is many times slower:
//!
//! ```text
//! cargo run --release --example nucleotide_search -- query.hmm targets.fa [threads]
//! ```
//!
//! Prints one line per reported hit, in the style of `nhmmer --tblout`:
//! target, strand, alignment and envelope coordinates on the forward strand,
//! model coordinates, bit score, bias and E-value.
//!
//! Notes:
//! - Make one searcher per query model and reuse it; construction prepares
//!   the scoring profiles and is the expensive part of setup.
//! - Do not spawn threads yourself. `add` buffers targets and searches each
//!   batch in parallel; set `threads` to limit how many cores are used.
//! - `SeqFile::read` resets `target` itself; no clearing is needed between
//!   records.
//! - For a database split over several runs, set
//!   `options.pipeline.database_size` to the total residues per strand so
//!   E-values stay comparable (nhmmer `-Z`, which is in megabases).
//! - `examples/nhmmer.rs` shows the full nhmmer reports and FM-index targets.

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{hmmfile, NucleotideSearchOptions, NucleotideSearcher, Sequence, Strand};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <query.hmm> <targets.fa> [threads]", args[0]);
        std::process::exit(2);
    }
    let threads = match args.get(3) {
        Some(t) => t.parse().unwrap_or_else(|_| {
            eprintln!("threads must be a non-negative integer");
            std::process::exit(2);
        }),
        None => 0, // all cores
    };

    let started = Instant::now();
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(&args[1]))?;
    let mut options = NucleotideSearchOptions::default();
    options.threads = threads;
    let searcher = NucleotideSearcher::with_options(&hmm, options)?;

    let mut targets = open_seq_file(Path::new(&args[2]), searcher.alphabet())?;
    let mut target = Sequence::new();
    let mut session = searcher.begin_search();
    while targets.read(&mut target)? {
        session.add(&target)?;
    }
    let results = session.finish()?;

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    writeln!(
        out,
        "#target\tstrand\tali_from\tali_to\tenv_from\tenv_to\thmm_from\thmm_to\tscore\tbias\tevalue"
    )?;
    for hit in results.reported_hits() {
        let strand = match hit.strand() {
            Strand::Plus => '+',
            Strand::Minus => '-',
        };
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{:.2e}",
            hit.target_name(),
            strand,
            hit.ali_from(),
            hit.ali_to(),
            hit.env_from(),
            hit.env_to(),
            hit.hmm_from().unwrap_or(0),
            hit.hmm_to().unwrap_or(0),
            hit.score(),
            hit.bias(),
            hit.evalue(),
        )?;
    }
    out.flush()?;

    let stats = results.stats();
    eprintln!(
        "{} targets, {} residues ({} with strands), window {}, {:.2}s",
        stats.targets,
        stats.residues,
        results.residues_searched(),
        searcher.window_length(),
        started.elapsed().as_secs_f64(),
    );
    Ok(())
}
