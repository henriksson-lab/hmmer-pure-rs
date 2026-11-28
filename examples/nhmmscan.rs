//! The library form of `nhmmscan`: compare DNA query sequences with a
//! database of DNA profile HMMs (both strands).
//!
//! ```text
//! cargo run --release --example nhmmscan -- [models.hmm] [queries.fa]
//! ```
//!
//! Defaults to the tutorial MADE1 model and `dna_target.fa`. The models are
//! pressed in memory (no `hmmpress` files needed; `HmmDatabase::read_pressed`
//! reads a database `hmmpress` wrote). Prints one line per hit:
//! query, model, strand, alignment coordinates on the query, score, E-value.

use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{hmmfile, HmmDatabase, NucleotideScanner, Sequence, Strand};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .map_or("hmmer/tutorial/MADE1.hmm", String::as_str);
    let query_path = args
        .get(2)
        .map_or("hmmer/tutorial/dna_target.fa", String::as_str);

    let db = HmmDatabase::press(hmmfile::read_hmm_file_auto(Path::new(model_path))?)?;
    let scanner = NucleotideScanner::new(db)?;

    println!("#query\tmodel\tstrand\tali_from\tali_to\tscore\tevalue");
    let mut queries = open_seq_file(Path::new(query_path), scanner.alphabet())?;
    let mut query = Sequence::new();
    while queries.read(&mut query)? {
        let results = scanner.scan(&query)?;
        for hit in results.reported_hits() {
            let strand = if hit.strand() == Strand::Plus {
                '+'
            } else {
                '-'
            };
            println!(
                "{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.2e}",
                query.name,
                hit.target_name(),
                strand,
                hit.ali_from(),
                hit.ali_to(),
                hit.score(),
                hit.evalue()
            );
        }
    }
    Ok(())
}
