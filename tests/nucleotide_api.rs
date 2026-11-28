//! NucleotideSearcher must reproduce `nhmmer --tblout` on the tutorial MADE1 case.

use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{hmmfile, NucleotideSearchOptions, NucleotideSearcher, Sequence, Strand};
use std::path::Path;

const HMM: &str = "hmmer/tutorial/MADE1.hmm";
const TARGETS: &str = "hmmer/tutorial/dna_target.fa";

// (strand, ali_from, ali_to, env_from, env_to, hmm_from, hmm_to, score), from
// `hmmer nhmmer --tblout` on the same files.
const EXPECTED: [(Strand, i64, i64, i64, i64, usize, usize, f32); 5] = [
    (Strand::Plus, 302390, 302466, 302387, 302466, 4, 80, 38.8),
    (Strand::Plus, 174456, 174498, 174456, 174518, 1, 43, 29.8),
    (Strand::Minus, 302466, 302390, 302466, 302387, 1, 77, 29.2),
    (Strand::Minus, 174493, 174456, 174513, 174456, 43, 80, 23.4),
    (Strand::Plus, 304073, 304104, 304053, 304109, 41, 72, 6.3),
];

fn run(threads: usize) -> Vec<(Strand, i64, i64, i64, i64, usize, usize, f32)> {
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(HMM)).unwrap();
    let options = NucleotideSearchOptions {
        threads,
        batch_residues: 1, // one target per batch exercises flushing
        ..Default::default()
    };
    let searcher = NucleotideSearcher::with_options(&hmm, options).unwrap();
    let mut targets = open_seq_file(Path::new(TARGETS), searcher.alphabet()).unwrap();
    let mut target = Sequence::new();
    let mut session = searcher.begin_search();
    while targets.read(&mut target).unwrap() {
        session.add(&target).unwrap();
    }
    let results = session.finish().unwrap();
    assert_eq!(results.stats().residues, 330_000);
    assert_eq!(results.residues_searched(), 660_000.0);
    results
        .reported_hits()
        .map(|h| {
            (
                h.strand(),
                h.ali_from(),
                h.ali_to(),
                h.env_from(),
                h.env_to(),
                h.hmm_from().unwrap(),
                h.hmm_to().unwrap(),
                (h.score() * 10.0).round() / 10.0,
            )
        })
        .collect()
}

#[test]
fn made1_matches_nhmmer_tblout() {
    assert_eq!(run(1), EXPECTED);
}

#[test]
fn results_do_not_depend_on_thread_count() {
    assert_eq!(run(1), run(4));
}

#[test]
fn rejects_protein_model() {
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new("test_data/Globin_pfam.hmm")).unwrap();
    assert!(NucleotideSearcher::new(&hmm).is_err());
}
