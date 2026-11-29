//! What `hmmpgmd` (the HMMER search daemon) does, with the library: keep
//! databases in memory and answer many queries against them.
//!
//! ```text
//! cargo run --release --example hmmpgmd -- [sequences.fa] [models.hmm]
//! ```
//!
//! Defaults to the tutorial globin sequences and the globins4/fn3/Pkinase
//! models. The daemon's three kinds of request map to:
//! - a sequence against the sequence database (`@--seqdb 1`, phmmer-style):
//!   `Searcher::for_sequence`;
//! - a model against the sequence database (hmmsearch-style):
//!   `Searcher::with_options`;
//! - a sequence against the model database (`@--hmmdb 1`, hmmscan-style):
//!   `Scanner::scan`.
//!
//! Databases are loaded once; each query reuses them. To search part of a
//! database (the daemon's `--seqdb_ranges`) pass that slice, and set
//! `options.pipeline.database_size` to the full size so E-values stay the
//! same as for the whole database.

use std::path::Path;

use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{
    hmmfile, Alphabet, HmmDatabase, Scanner, SearchOptions, Searcher, Sequence,
    SequenceModelBuilder, SequenceScoring,
};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let seq_path = args
        .get(1)
        .map_or("hmmer/tutorial/globins45.fa", String::as_str);

    // Load the databases once.
    let abc = Alphabet::amino();
    let mut file = open_seq_file(Path::new(seq_path), &abc)?;
    let (mut sq, mut seqdb) = (Sequence::new(), Vec::new());
    while file.read(&mut sq)? {
        seqdb.push(sq.clone());
    }
    let models = match args.get(2) {
        Some(p) => hmmfile::read_hmm_file_auto(Path::new(p))?,
        None => ["globins4.hmm", "fn3.hmm", "Pkinase.hmm"]
            .iter()
            .map(|m| hmmfile::read_first_hmm_file_auto(&Path::new("hmmer/tutorial").join(m)))
            .collect::<HmmerResult<_>>()?,
    };
    let mut hmmdb = Scanner::new(HmmDatabase::press(models.clone())?)?;
    let seq_models =
        SequenceModelBuilder::new(AlphabetType::Amino, &SequenceScoring::default(), 42)?;

    // 1. Sequence query against the sequence database, on its first half
    //    with E-values for the whole database.
    let query = &seqdb[0];
    let mut options = SearchOptions::phmmer();
    options.pipeline.database_size = Some(seqdb.len() as f64);
    let results =
        Searcher::for_sequence(query, &seq_models, options)?.search(&seqdb[..seqdb.len() / 2])?;
    println!("{} vs sequences (first half):", query.name);
    for hit in results.reported_hits().take(5) {
        println!(
            "  {:<12} {:7.1} bits  E={:.2e}",
            hit.name,
            hit.score,
            results.sequence_evalue(hit)
        );
    }

    // 2. Model query against the sequence database.
    let results = Searcher::new(&models[0])?.search(&seqdb)?;
    println!(
        "{} vs sequences: {} hits",
        models[0].name,
        results.reported_hits().count()
    );

    // 3. Sequence query against the model database.
    let results = hmmdb.scan(query)?;
    println!("{} vs models:", query.name);
    for hit in results.reported_hits() {
        println!(
            "  {:<12} {:7.1} bits  E={:.2e}",
            hit.name,
            hit.score,
            results.evalue(hit)
        );
    }
    Ok(())
}
