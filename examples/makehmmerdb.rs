//! The library form of `makehmmerdb`: build an FM-index database for nhmmer,
//! in memory, and search it.
//!
//! ```text
//! cargo run --release --example makehmmerdb -- [targets.fa] [query.hmm] [out.db]
//! ```
//!
//! Defaults to the tutorial `dna_target.fa` and MADE1 model. The database is
//! built and searched in memory; give `out.db` to also save it (the same
//! bytes `makehmmerdb` writes, readable by `nhmmer`).

use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::fm_build::{build_fm_database, FmBuildOptions};
use hmmer_pure_rs::{hmmfile, FmDatabase, NucleotideSearcher, Strand};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let fasta = args
        .get(1)
        .map_or("hmmer/tutorial/dna_target.fa", String::as_str);
    let query = args
        .get(2)
        .map_or("hmmer/tutorial/MADE1.hmm", String::as_str);

    let bytes = build_fm_database(&std::fs::read(fasta)?, &FmBuildOptions::default())?;
    eprintln!("built {} bytes", bytes.len());
    if let Some(out) = args.get(3) {
        std::fs::write(out, &bytes)?;
    }

    let db = FmDatabase::from_bytes(&bytes)?;
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(query))?;
    let results = NucleotideSearcher::new(&hmm)?.search_fm(&db)?;
    for hit in results.reported_hits() {
        let strand = if hit.strand() == Strand::Plus {
            '+'
        } else {
            '-'
        };
        println!(
            "{}\t{strand}\t{}..{}\t{:.1} bits\tE={:.2e}",
            hit.target_name(),
            hit.ali_from(),
            hit.ali_to(),
            hit.score(),
            hit.evalue()
        );
    }
    Ok(())
}
