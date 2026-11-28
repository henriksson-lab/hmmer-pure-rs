//! The library form of `jackhmmer`: iteratively search a protein query
//! sequence against a protein database.
//!
//! ```text
//! cargo run --release --example jackhmmer -- [query.fa] [targets.fa]
//! ```
//!
//! Defaults to the tutorial HBB_HUMAN query and globin sequences. Each round
//! builds a model (round 1 from the query; later rounds from the alignment of
//! the hits the previous round included) and searches the targets again. The
//! report is written to stdout, as jackhmmer does (minus its banner and
//! `Query:` lines), followed by the final alignment.
//!
//! Targets are held in memory here; to stream a large database, use
//! `begin_round()`, then `round.begin_search()` / `add` / `finish`, and pass
//! the results to `round.complete(..)`, re-reading the file each round.

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{Alphabet, IterativeSearch, IterativeSearchOptions, Sequence};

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
        let (mut sq, mut all) = (Sequence::new(), Vec::new());
        while file.read(&mut sq)? {
            all.push(sq.clone());
        }
        Ok(all)
    };
    let query = read_all(query_path)?.remove(0);
    let targets = read_all(target_path)?;

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut search = IterativeSearch::new(&query, IterativeSearchOptions::default())?;
    let mut last = None;
    while let Some(round) = search.begin_round()? {
        round.write_banner(&mut out)?;
        let results = round.search(&targets)?;
        results.write_report(&mut out, &ReportOptions::default())?;
        last = Some(results);
    }
    writeln!(out, "# finished: {:?}", search.state())?;
    if let Some(last) = last {
        last.write_alignment(&mut out, Some(120))?;
    }
    out.flush()?;
    Ok(())
}
