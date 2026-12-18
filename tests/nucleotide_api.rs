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
    let mut options = NucleotideSearchOptions::default();
    options.threads = threads;
    options.batch_residues = 1; // one target per batch exercises flushing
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

/// A deterministic pseudo-random DNA sequence (a 64-bit LCG, two bits per base).
fn lcg_dna(n: usize, mut x: u64) -> Vec<u8> {
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            b"ACGT"[((x >> 33) & 3) as usize]
        })
        .collect()
}

/// A local hit that runs into either end of a target has an SSV window shorter
/// than the model, and C nhmmer still reports it: no stage of
/// `p7_Pipeline_LongTarget` compares a window's length with M. The query here is
/// the target's last 200 residues followed by its first 100, so on each strand
/// one hit ends at the target's end and one starts at its beginning. The second
/// target is the first one reverse-complemented, for the minus strand.
// (target, strand, ali_from, ali_to, env_from, env_to, hmm_from, hmm_to, score),
// from C `nhmmer --tblout` (HMMER 3.4) on the same sequences.
#[test]
fn hits_cut_by_either_end_of_the_target_are_reported() {
    use hmmer_pure_rs::{seqmodel, Alphabet, Bg};
    let target = lcg_dna(3000, 42);
    let rc: Vec<u8> = target
        .iter()
        .rev()
        .map(|b| match b {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            _ => b'A',
        })
        .collect();
    let query = [&target[2800..], &target[..100]].concat();

    let abc = Alphabet::dna();
    let dsq = abc.digitize(&query);
    // pyhmmer's / C p7_builder.c's nucleotide gap-open and gap-extend.
    let hmm = seqmodel::build_single_seq_hmm(
        "junction",
        &dsq,
        query.len(),
        &abc,
        &Bg::new(&abc),
        0.03125,
        0.75,
    )
    .unwrap();
    let searcher = NucleotideSearcher::new(&hmm).unwrap();
    let targets = [("fwd", &target), ("rev", &rc)]
        .map(|(name, s)| Sequence::from_digital(name.to_string(), abc.digitize(s)).unwrap());
    let results = searcher.search(&targets).unwrap();
    let mut got: Vec<_> = results
        .reported_hits()
        .map(|h| {
            (
                h.target_name().to_string(),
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
        .collect();
    got.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.cmp(&b.2)));
    let row =
        |t: &str, s, af, at, ef, et, hf, ht, sc| (t.to_string(), s, af, at, ef, et, hf, ht, sc);
    assert_eq!(
        got,
        [
            row("fwd", Strand::Plus, 2, 100, 1, 100, 202, 300, 87.7),
            row("fwd", Strand::Plus, 2801, 3000, 2801, 3000, 1, 200, 193.6),
            row("rev", Strand::Minus, 200, 1, 200, 1, 1, 200, 193.6),
            row("rev", Strand::Minus, 2999, 2901, 3000, 2901, 202, 300, 87.7),
        ]
    );
}
