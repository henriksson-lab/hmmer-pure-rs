//! The library form of `phmmer`: search protein query sequences against a
//! protein database.
//!
//! ```text
//! cargo run --release --example phmmer -- [queries.fa] [targets.fa]
//! ```
//!
//! Defaults to the tutorial HBB_HUMAN query and globin sequences. Writes the
//! text report to stdout, as `phmmer` does (minus its banner).
//!
//! Each query sequence is turned into a calibrated profile HMM with a
//! substitution matrix and gap probabilities (`SequenceScoring`; defaults
//! BLOSUM62, 0.02, 0.4, as `phmmer`) and then searched like a model. The
//! query here is also built in memory from a string, to show that no file is
//! needed.

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{
    Alphabet, SearchOptions, Searcher, Sequence, SequenceModelBuilder, SequenceScoring,
};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let query_path = args
        .get(1)
        .map_or("hmmer/tutorial/HBB_HUMAN", String::as_str);
    let target_path = args
        .get(2)
        .map_or("hmmer/tutorial/globins45.fa", String::as_str);

    let abc = Alphabet::amino();
    let read_all = |path: &str| -> HmmerResult<Vec<Sequence>> {
        let mut file = open_seq_file(Path::new(path), &abc)?;
        let mut sq = Sequence::new();
        let mut all = Vec::new();
        while file.read(&mut sq)? {
            all.push(sq.clone());
        }
        Ok(all)
    };
    let mut queries = read_all(query_path)?;
    let targets = read_all(target_path)?;
    // An in-memory query: the first 40 residues of human myoglobin.
    queries.push(Sequence::from_text(
        "MYG_HUMAN_N40",
        b"MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPET",
        &abc,
    )?);

    // Score system shared by all queries; seeded like the search.
    let options = SearchOptions::phmmer();
    let models = SequenceModelBuilder::new(
        AlphabetType::Amino,
        &SequenceScoring::default(),
        options.pipeline.seed,
    )?;

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for query in &queries {
        let mut searcher = Searcher::for_sequence(query, &models, options.clone())?;
        let results = searcher.search(&targets)?;
        results.write_report(&mut out, &ReportOptions::default())?;
    }
    out.flush()?;
    Ok(())
}
