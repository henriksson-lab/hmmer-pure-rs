//! Regression tests for API robustness findings: the floating point mode is
//! restored on threads the library does not own, malformed inputs give
//! errors instead of panics or broken models, and iterative rounds can be
//! retried.

mod common;

use std::hint::black_box;
use std::process::Command;

use common::{read_seqs, root, scratch};
use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::builder::EffectiveSeqNumber;
use hmmer_pure_rs::emit::{EmitSource, Emitter};
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::profile::{profile_config, P7_LOCAL};
use hmmer_pure_rs::util::random::MersenneTwister;
use hmmer_pure_rs::util::simd_env::FlushToZeroGuard;
use hmmer_pure_rs::{
    hmmfile, Alphabet, Bg, BuildOptions, Hmm, HmmDatabase, IterationState, IterativeSearch,
    IterativeSearchOptions, ModelBuilder, NucleotideScanner, OProfile, Pipeline, Profile,
    ScanOptions, Scanner, SearchOptions, Searcher, Sequence, SequenceModelBuilder, SequenceScoring,
    TopHits,
};

fn globin() -> Hmm {
    hmmfile::read_hmm_file_auto(&root().join("test_data/Globin_pfam.hmm"))
        .unwrap()
        .remove(0)
}

fn globin_targets(abc: &Alphabet) -> Vec<Sequence> {
    read_seqs(&root().join("hmmer/tutorial/globins45.fa"), abc)
}

/// Whether a subnormal result survives on this thread, i.e. flush-to-zero
/// is off.
fn subnormals_survive() -> bool {
    black_box(f32::MIN_POSITIVE) / black_box(4.0f32) != 0.0
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn guard_sets_and_restores_flush_to_zero() {
    assert!(subnormals_survive());
    {
        let _guard = FlushToZeroGuard::enter();
        assert!(!subnormals_survive());
    }
    assert!(subnormals_survive());
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn library_calls_leave_the_floating_point_mode_unchanged() {
    let hmm = globin();
    let abc = Alphabet::amino();
    let targets = globin_targets(&abc);
    // rayon's global pool is not started yet: its threads, spawned during
    // the first search, must not inherit the scoring mode.
    assert!(subnormals_survive());
    for threads in [0, 1, 2] {
        let mut options = SearchOptions::default();
        options.threads = threads;
        let mut searcher = Searcher::with_options(&hmm, options).unwrap();
        let results = searcher.search(&targets).unwrap();
        assert!(results.reported_hits().count() > 0);
        assert!(subnormals_survive(), "caller thread, threads = {threads}");
        // rayon's global pool belongs to the caller too.
        assert!(
            rayon::broadcast(|_| subnormals_survive())
                .into_iter()
                .all(|ok| ok),
            "global pool, threads = {threads}"
        );
    }

    for threads in [0, 1] {
        let mut options = ScanOptions::default();
        options.threads = threads;
        let db = HmmDatabase::press(vec![hmm.clone()]).unwrap();
        let mut scanner = Scanner::with_options(db, options).unwrap();
        scanner.scan(&targets[0]).unwrap();
        assert!(subnormals_survive(), "scan, threads = {threads}");
        assert!(rayon::broadcast(|_| subnormals_survive())
            .into_iter()
            .all(|ok| ok));
    }

    // Pipeline::run directly.
    let mut bg = Bg::new(&abc);
    bg.set_filter(hmm.m, &hmm.compo);
    let mut gm = Profile::new(hmm.m, &abc);
    profile_config(&hmm, &bg, &mut gm, 400, P7_LOCAL).unwrap();
    let mut om = OProfile::convert(&gm).unwrap();
    let mut pipeline = Pipeline::new();
    pipeline.new_model(&gm);
    let mut hits = TopHits::new();
    bg.set_length(targets[0].n);
    pipeline
        .run(&mut gm, &mut om, &bg, &hmm, &targets[0], &mut hits)
        .unwrap();
    assert!(subnormals_survive(), "Pipeline::run");

    // Model building (calibration) and an iterative round.
    let models =
        SequenceModelBuilder::new(AlphabetType::Amino, &SequenceScoring::default(), 42).unwrap();
    models.build(&targets[0]).unwrap();
    assert!(subnormals_survive(), "SequenceModelBuilder::build");
    let mut options = IterativeSearchOptions::default();
    options.search.threads = 1;
    let mut search = IterativeSearch::new(&targets[0], options).unwrap();
    search.run_round(&targets).unwrap().unwrap();
    assert!(subnormals_survive(), "IterativeSearch::run_round");
}

#[test]
fn pipeline_run_rejects_a_target_without_its_trailing_sentinel() {
    let hmm = globin();
    let abc = Alphabet::amino();
    let mut bg = Bg::new(&abc);
    bg.set_filter(hmm.m, &hmm.compo);
    let mut gm = Profile::new(hmm.m, &abc);
    profile_config(&hmm, &bg, &mut gm, 400, P7_LOCAL).unwrap();
    let mut om = OProfile::convert(&gm).unwrap();
    let mut pipeline = Pipeline::new();
    pipeline.new_model(&gm);
    let mut target = globin_targets(&abc).remove(0);
    target.dsq.pop();
    assert_eq!(target.dsq.len(), target.n + 1);
    bg.set_length(target.n);
    let mut hits = TopHits::new();
    let err = pipeline
        .run(&mut gm, &mut om, &bg, &hmm, &target, &mut hits)
        .unwrap_err();
    assert!(matches!(err, HmmerError::InvalidArg(_)), "{err:?}");
}

#[test]
fn absurd_thread_counts_are_capped() {
    let hmm = globin();
    let abc = Alphabet::amino();
    let targets = globin_targets(&abc);
    let mut options = SearchOptions::default();
    options.threads = 100_000;
    let mut searcher = Searcher::with_options(&hmm, options).unwrap();
    assert!(searcher.search(&targets).unwrap().reported_hits().count() > 0);

    let mut options = ScanOptions::default();
    options.threads = 100_000;
    let db = HmmDatabase::press(vec![hmm]).unwrap();
    let mut scanner = Scanner::with_options(db, options).unwrap();
    scanner.scan(&targets[0]).unwrap();
}

fn iterative() -> (IterativeSearch, Vec<Sequence>) {
    let abc = Alphabet::amino();
    let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc).remove(0);
    let mut options = IterativeSearchOptions::default();
    options.search.threads = 1;
    (
        IterativeSearch::new(&query, options).unwrap(),
        globin_targets(&abc),
    )
}

#[test]
fn a_dropped_or_failed_round_can_be_retried() {
    let (mut search, targets) = iterative();
    // Round 1, dropped before completion.
    let round = search.begin_round().unwrap().unwrap();
    assert_eq!(round.number(), 1);
    drop(round);
    assert_eq!(search.state(), IterationState::Running);
    let first = search.run_round(&targets).unwrap().unwrap();
    assert_eq!(first.number(), 1);
    assert!(!first.converged());

    // Round 2: drop it, then fail it with results from another model.
    let round = search.begin_round().unwrap().unwrap();
    assert_eq!(round.number(), 2);
    drop(round);
    let round = search.begin_round().unwrap().unwrap();
    assert_eq!(round.number(), 2);
    let foreign = Searcher::new(&globin()).unwrap().search(&targets).unwrap();
    let Err(err) = round.complete(foreign) else {
        panic!("foreign results accepted");
    };
    assert!(matches!(err, HmmerError::InvalidArg(_)), "{err:?}");
    assert_eq!(search.state(), IterationState::Running);

    // The retried round gives what an uninterrupted search gives.
    let retried = search.run_round(&targets).unwrap().unwrap();
    let (mut fresh, _) = iterative();
    fresh.run_round(&targets).unwrap().unwrap();
    let expected = fresh.run_round(&targets).unwrap().unwrap();
    assert_eq!(retried.number(), 2);
    assert_eq!(retried.new_targets(), expected.new_targets());
    assert_eq!(
        retried.results().top_hits().hits.len(),
        expected.results().top_hits().hits.len()
    );
    for (a, b) in retried
        .results()
        .top_hits()
        .hits
        .iter()
        .zip(&expected.results().top_hits().hits)
    {
        assert_eq!((&a.name, a.score, a.flags), (&b.name, b.score, b.flags));
    }
}

#[test]
fn round_rejects_results_of_another_round() {
    let (mut search, targets) = iterative();
    let round = search.begin_round().unwrap().unwrap();
    // Results from a separate search over the same model and targets.
    let (mut other, _) = iterative();
    let mut other_round = other.begin_round().unwrap().unwrap();
    let results = other_round.begin_search();
    let mut session = results;
    for t in &targets {
        session.add(t).unwrap();
    }
    let foreign = session.finish().unwrap();
    assert!(matches!(
        round.complete(foreign),
        Err(HmmerError::InvalidArg(_))
    ));
}

#[test]
fn effective_sequence_number_must_be_finite_and_non_negative() {
    for bad in [f32::NAN, -1.0, f32::INFINITY] {
        let mut options = BuildOptions::default();
        options.effective_seqs = EffectiveSeqNumber::Set(bad);
        let err = ModelBuilder::new(AlphabetType::Amino, options).unwrap_err();
        assert!(matches!(err, HmmerError::InvalidArg(_)), "{bad}: {err:?}");
    }
    let mut options = BuildOptions::default();
    options.effective_seqs = EffectiveSeqNumber::Set(0.0);
    ModelBuilder::new(AlphabetType::Amino, options).unwrap();
}

#[test]
fn cli_hmmbuild_rejects_a_nan_effective_sequence_number() {
    let out_hmm = scratch("api_regressions_eset_nan.hmm");
    let output = Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["build", "--eset", "nan"])
        .arg(&out_hmm)
        .arg(root().join("hmmer/tutorial/globins4.sto"))
        .output()
        .unwrap();
    assert!(!output.status.success());
}

#[test]
fn hmm_try_new_reports_absurd_sizes() {
    for m in [usize::MAX, usize::MAX / 2, 1 << 60] {
        let err = Hmm::try_new(m, AlphabetType::Amino, 20).unwrap_err();
        assert!(matches!(err, HmmerError::Range(_)), "{m}: {err:?}");
    }
    assert!(matches!(
        Hmm::try_new(10, AlphabetType::Amino, 4),
        Err(HmmerError::Alphabet(_))
    ));
    let hmm = Hmm::try_new(10, AlphabetType::Amino, 20).unwrap();
    assert_eq!((hmm.m, hmm.t.len(), hmm.mat[10].len()), (10, 11, 20));
    let abc = Alphabet::amino();
    assert!(matches!(
        Profile::try_new(usize::MAX, &abc),
        Err(HmmerError::Range(_))
    ));
}

#[test]
fn invalid_window_settings_are_rejected() {
    let abc = Alphabet::dna();
    let query = Sequence::from_text("q", b"ACGTACGTACGTACGTACGT", &abc).unwrap();
    let base =
        SequenceModelBuilder::new(AlphabetType::Dna, &SequenceScoring::nucleotide(), 42).unwrap();
    for (w_len, w_beta) in [
        (Some(-5), None),
        (Some(3), None),
        (None, Some(f64::NAN)),
        (None, Some(1.5)),
        (Some(-5), Some(f64::NAN)),
    ] {
        let err = base
            .clone()
            .with_window(w_len, w_beta)
            .build(&query)
            .unwrap_err();
        assert!(
            matches!(err, HmmerError::InvalidArg(_)),
            "{w_len:?} {w_beta:?}: {err:?}"
        );
    }
    let hmm = base.with_window(Some(50), None).build(&query).unwrap();
    assert_eq!(hmm.max_length, 50);
}

#[test]
fn nucleotide_scanner_on_a_protein_database_is_an_alphabet_error() {
    let db = HmmDatabase::press(vec![globin()]).unwrap();
    let Err(err) = NucleotideScanner::new(db) else {
        panic!("protein database accepted");
    };
    assert!(matches!(err, HmmerError::Alphabet(_)), "{err:?}");
}

#[test]
fn emit_alignment_rejects_absurd_counts() {
    let hmm = globin();
    let emitter = Emitter::new(&hmm, EmitSource::Model).unwrap();
    let mut rng = MersenneTwister::new(42);
    assert!(matches!(
        emitter.emit_alignment(usize::MAX, &mut rng),
        Err(HmmerError::Range(_))
    ));
    assert_eq!(emitter.emit_alignment(3, &mut rng).unwrap().nseq, 3);
}
