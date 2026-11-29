//! The library form of `hmmsearch`: search profile HMM(s) against a sequence
//! database and write the same reports the command does.
//!
//! ```text
//! cargo run --release --example hmmsearch -- [query.hmm] [targets.fa]
//! ```
//!
//! Defaults to the tutorial globin model and sequences. Writes the text
//! report to stdout (as `hmmsearch` does, minus its banner), the per-sequence
//! table (`--tblout`) to stderr, and prints the included-hit alignment (`-A`)
//! in Stockholm format at the end.
//!
//! Notes:
//! - `SearchOptions::default()` equals the `hmmsearch` defaults; change
//!   `options.pipeline` for thresholds (`-E`, `-T`, `--cut_ga`, ...) and
//!   `options.threads` to limit the cores used.
//! - Targets are loaded into memory once and searched by every query. For a
//!   database too large for memory, stream it instead: `begin_search()`,
//!   `add()` each record from `SeqFile::read`, then `finish()`.
//! - Make one `Searcher` per query; construction prepares the scoring
//!   profiles and is the expensive part of setup.

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{hmmfile, SearchOptions, Searcher, Sequence};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let hmm_path = args
        .get(1)
        .map_or("hmmer/tutorial/globins4.hmm", String::as_str);
    let seq_path = args
        .get(2)
        .map_or("hmmer/tutorial/globins45.fa", String::as_str);

    let queries = hmmfile::read_hmm_file_auto(Path::new(hmm_path))?;
    let Some(first) = queries.first() else {
        eprintln!("no models in {hmm_path}");
        std::process::exit(1);
    };

    // Read the targets once, in the queries' alphabet.
    let alphabet = hmmer_pure_rs::Alphabet::new(first.abc_type).unwrap();
    let mut file = open_seq_file(Path::new(seq_path), &alphabet)?;
    let mut targets = Vec::new();
    let mut sq = Sequence::new();
    while file.read(&mut sq)? {
        targets.push(sq.clone());
    }

    let mut options = SearchOptions::default();
    options.pipeline.report = hmmer_pure_rs::pipeline::Threshold::Evalue(1.0); // -E 1
    let report = ReportOptions::default();

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut tblout = io::BufWriter::new(io::stderr().lock());
    for (i, hmm) in queries.iter().enumerate() {
        let mut searcher = Searcher::with_options(hmm, options.clone())?;
        let results = searcher.search(&targets)?;

        results.write_report(&mut out, &report)?;
        results.write_tblout(&mut tblout, i == 0)?;
        if let Some(msa) = results.included_alignment()? {
            let amino = hmm.abc_type == AlphabetType::Amino;
            write_msa(&mut out, &msa, MsaFormat::Stockholm, amino)?;
        }
    }
    out.flush()?;
    tblout.flush()?;
    Ok(())
}
