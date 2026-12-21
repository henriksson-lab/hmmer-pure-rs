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

// The tests below need no files: their targets are pseudo-random DNA, and their
// query is one sequence that spans the end and the start of that target. Expected
// rows are from C `nhmmer --tblout` (HMMER 3.4) on the same sequences.

/// (target, strand, ali_from, ali_to, env_from, env_to, hmm_from, hmm_to, score)
type Row = (String, Strand, i64, i64, i64, i64, usize, usize, f32);

#[allow(clippy::too_many_arguments)] // one argument per tblout column
fn row(
    t: &str,
    s: Strand,
    af: i64,
    at: i64,
    ef: i64,
    et: i64,
    hf: usize,
    ht: usize,
    sc: f32,
) -> Row {
    (t.to_string(), s, af, at, ef, et, hf, ht, sc)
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

fn reverse_complement(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|b| match b {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            _ => b'A',
        })
        .collect()
}

#[test]
fn short_and_empty_streaming_targets_preserve_positions_across_batches() {
    use hmmer_pure_rs::{seqmodel, Alphabet, Bg};

    let abc = Alphabet::dna();
    let motif = lcg_dna(80, 558);
    let model = seqmodel::build_single_seq_hmm(
        "query",
        &abc.digitize(&motif),
        motif.len(),
        &abc,
        &Bg::new(&abc),
        0.03125,
        0.75,
    )
    .unwrap();
    let forward = Sequence::from_text("forward", &motif, &abc).unwrap();
    let reverse = Sequence::from_text("reverse", &reverse_complement(&motif), &abc).unwrap();
    let short = Sequence::from_text("short", b"A", &abc).unwrap();
    let empty = Sequence::from_text("empty", b"", &abc).unwrap();
    let incomplete = Sequence::new();
    let run = |batch_residues| {
        let mut options = NucleotideSearchOptions::default();
        options.threads = 2;
        options.batch_residues = batch_residues;
        let searcher = NucleotideSearcher::with_options(&model, options).unwrap();
        let mut session = searcher.begin_search();
        let mut residues = 0u64;
        for index in 0..5000 {
            if index == 2499 {
                assert!(matches!(
                    session.add(&incomplete),
                    Err(hmmer_pure_rs::errors::HmmerError::InvalidArg(_))
                ));
            }
            let target = match index {
                0 | 4999 => &forward,
                2499 => &reverse,
                _ if index % 2 == 0 => &empty,
                _ => &short,
            };
            residues += target.n as u64;
            session.add(target).unwrap();
        }
        let results = session.finish().unwrap();
        assert_eq!(results.stats().targets, 5000);
        assert_eq!(results.stats().residues, residues);
        let mut positions = results
            .reported_hits()
            .map(|hit| (hit.raw().seqidx, hit.strand()))
            .collect::<Vec<_>>();
        positions.sort_by_key(|&(index, _)| index);
        assert_eq!(
            positions,
            [
                (1, Strand::Plus),
                (2500, Strand::Minus),
                (5000, Strand::Plus)
            ]
        );
        let mut table = Vec::new();
        results.write_tblout(&mut table, true).unwrap();
        (results.stats(), table)
    };
    assert_eq!(run(4_000_000), run(128));
}

/// The 3000-residue target every test below draws from.
fn junction_target() -> Vec<u8> {
    lcg_dna(3000, 42)
}

/// A 300-node single-sequence model of the target's last 200 residues followed by
/// its first 100, built with pyhmmer's / C p7_builder.c's nucleotide gap-open and
/// gap-extend, as nhmmer builds a FASTA query.
fn junction_query(options: NucleotideSearchOptions) -> NucleotideSearcher {
    use hmmer_pure_rs::{seqmodel, Alphabet, Bg};
    let target = junction_target();
    let query = [&target[2800..], &target[..100]].concat();
    let abc = Alphabet::dna();
    let hmm = seqmodel::build_single_seq_hmm(
        "junction",
        &abc.digitize(&query),
        query.len(),
        &abc,
        &Bg::new(&abc),
        0.03125,
        0.75,
    )
    .unwrap();
    NucleotideSearcher::with_options(&hmm, options).unwrap()
}

#[test]
fn longtarget_ssv_threshold_wrap_matches_c_filter_counts() {
    let target = junction_target();
    let reverse = reverse_complement(&target);
    let mut options = NucleotideSearchOptions::default();
    options.pipeline.f1 = 1e-10;
    let searcher = junction_query(options);
    let abc = searcher.alphabet();
    let targets = [
        Sequence::from_digital("fwd", abc.digitize(&target)).unwrap(),
        Sequence::from_digital("rev", abc.digitize(&reverse)).unwrap(),
    ];
    let result = searcher.search(&targets).unwrap();
    let stats = result.stats();

    // C nhmmer --cpu 0 --noali --F1 1e-10 on the same sequences.
    assert_eq!(stats.past_msv, 6000);
    assert_eq!(stats.past_bias, 6000);
    assert_eq!(stats.past_viterbi, 1038);
    assert_eq!(stats.past_forward, 1038);
    assert_eq!(result.reported_hits().count(), 4);
}

#[test]
fn alignment_marks_positive_ambiguous_nucleotide_odds() {
    let mut target = junction_target();
    for pos in [2840, 2912, 2970] {
        target[pos] = match target[pos] {
            b'A' | b'G' => b'R',
            _ => b'Y',
        };
    }
    let mut options = NucleotideSearchOptions::default();
    options.strands = hmmer_pure_rs::Strands::Forward;
    let searcher = junction_query(options);
    let sequence = Sequence::from_digital("ambig", searcher.alphabet().digitize(&target)).unwrap();
    let results = searcher.search(&[sequence]).unwrap();
    let mut report = Vec::new();
    results
        .write_report(
            &mut report,
            &hmmer_pure_rs::report::ReportOptions::default(),
        )
        .unwrap();
    // These match-line fragments come from C nhmmer --watson on this target.
    let report = String::from_utf8(report).unwrap();
    for fragment in ["ggccagta+aatgt", "ctgtat+tatg", "atcttgaat+aaa"] {
        assert!(report.contains(fragment), "missing match line: {fragment}");
    }
}

fn search_fasta(options: NucleotideSearchOptions, targets: &[(&str, Vec<u8>)]) -> Vec<Row> {
    let searcher = junction_query(options);
    let abc = searcher.alphabet();
    let targets: Vec<Sequence> = targets
        .iter()
        .map(|(name, s)| Sequence::from_digital(name.to_string(), abc.digitize(s)).unwrap())
        .collect();
    rows(&searcher.search(&targets).unwrap())
}

fn rows(results: &hmmer_pure_rs::NucleotideSearchResults) -> Vec<Row> {
    let mut got: Vec<Row> = results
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
    got
}

/// A local hit that runs into either end of a target has an SSV window shorter
/// than the model, and C nhmmer still reports it: no stage of
/// `p7_Pipeline_LongTarget` compares a window's length with M. On each strand one
/// hit ends at the target's end and one starts at its beginning; the second target
/// is the first one reverse-complemented, for the minus strand.
#[test]
fn hits_cut_by_either_end_of_the_target_are_reported() {
    let target = junction_target();
    let rc = reverse_complement(&target);
    let got = search_fasta(
        NucleotideSearchOptions::default(),
        &[("fwd", target), ("rev", rc)],
    );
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

/// Targets shorter than the model, down to one residue: each is one window shorter
/// than M, and C searches it like any other (the hits are pieces of the regions the
/// query was taken from). The 1- and 2-residue targets must not upset any stage.
#[test]
fn targets_shorter_than_the_model_are_searched() {
    let t = junction_target();
    let targets = [
        ("len1", t[2900..2901].to_vec()),
        ("len2", t[2900..2902].to_vec()),
        ("len8", t[2900..2908].to_vec()),
        ("len21", t[2950..2971].to_vec()),
        ("len40", t[10..50].to_vec()),
        ("len80", t[2850..2930].to_vec()),
        ("len150", t[2820..2970].to_vec()),
        ("len299", t[2701..3000].to_vec()),
    ];
    let expected = [
        row("len150", Strand::Plus, 2, 149, 1, 150, 22, 169, 138.3),
        row("len299", Strand::Plus, 100, 299, 100, 299, 1, 200, 193.6),
        row("len40", Strand::Plus, 1, 40, 1, 40, 211, 250, 21.2),
        row("len80", Strand::Plus, 2, 80, 1, 80, 52, 130, 64.4),
    ];
    assert_eq!(
        search_fasta(NucleotideSearchOptions::default(), &targets),
        expected
    );

    // --max: every filter passes, so the weak 21-residue hit is reported too.
    let mut options = NucleotideSearchOptions::default();
    options.pipeline.max_sensitivity = true;
    let mut expected = expected.to_vec();
    expected.insert(1, row("len21", Strand::Plus, 2, 21, 1, 21, 152, 171, -0.9));
    assert_eq!(search_fasta(options, &targets), expected);
}

/// The FM-index path takes the same windows through the same stages. The target is
/// the forward one only: on an FM index, a minus-strand hit that reaches the end
/// of a target gets an envelope one residue short of C's, a separate issue.
#[test]
fn fm_index_hits_cut_by_either_end_of_the_target_are_reported() {
    use hmmer_pure_rs::alphabet::AlphabetType;
    use hmmer_pure_rs::fm_build::{build_fm_database, FmBuildOptions};
    use hmmer_pure_rs::FmDatabase;

    let mut fasta = b">fwd\n".to_vec();
    fasta.extend(junction_target());
    fasta.push(b'\n');
    let mut options = FmBuildOptions::default();
    options.alphabet = Some(AlphabetType::Dna);
    let db = FmDatabase::from_bytes(&build_fm_database(&fasta, &options).unwrap()).unwrap();
    let searcher = junction_query(NucleotideSearchOptions::default());
    assert_eq!(
        rows(&searcher.search_fm(&db).unwrap()),
        [
            row("fwd", Strand::Plus, 2, 100, 1, 100, 202, 300, 87.7),
            row("fwd", Strand::Plus, 2801, 3000, 2801, 3000, 1, 200, 193.6),
        ]
    );
}
