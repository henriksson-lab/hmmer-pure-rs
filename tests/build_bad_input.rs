//! Model construction, emission, alignment and the other model utilities
//! return errors (never panic) on degenerate alignments, sequences, models
//! and options.

use hmmer_pure_rs::align::{align_sequences, align_sequences_with_mapali, AlignOptions};
use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::builder::{self, EffectiveSeqNumber, RelativeWeighting};
use hmmer_pure_rs::calibrate::CalibrationConfig;
use hmmer_pure_rs::emit::{consensus, fancy_consensus, EmitSource, Emitter};
use hmmer_pure_rs::hmm_stats::{hmm_stats, logo_data, LogoHeight};
use hmmer_pure_rs::mask;
use hmmer_pure_rs::msa::Msa;
use hmmer_pure_rs::simulate::{simulate, SimBackground, SimulateOptions};
use hmmer_pure_rs::spensemble::{cluster, ClusterParams, SegmentPair};
use hmmer_pure_rs::util::random::{MersenneTwister, Mt19937};
use hmmer_pure_rs::{
    Alphabet, Architecture, BuildOptions, Hmm, IterationState, IterativeSearch,
    IterativeSearchOptions, ModelBuilder, Sequence, SequenceModelBuilder, SequenceScoring,
};

/// Small calibration samples keep these tests fast.
fn quick() -> CalibrationConfig {
    let mut c = CalibrationConfig::default();
    c.em_n = 50;
    c.ev_n = 50;
    c.ef_n = 50;
    c
}

fn options() -> BuildOptions {
    let mut o = BuildOptions::default();
    o.calibration = quick();
    o
}

fn builder(o: BuildOptions) -> ModelBuilder {
    ModelBuilder::new(AlphabetType::Amino, o).unwrap()
}

fn msa() -> Msa {
    Msa::from_rows(
        "t",
        [
            ("a", "ACDEF-GHIK"),
            ("b", "ACDEFLGHIK"),
            ("c", "AC-EF-GHIK"),
        ],
    )
    .unwrap()
}

fn model() -> Hmm {
    builder(options()).build(&msa()).unwrap()
}

/// Both `build` and `write_processed_alignment` reject `msa`.
fn rejected(b: &ModelBuilder, msa: &Msa) {
    assert!(b.build(msa).is_err());
    assert!(b.write_processed_alignment(&mut Vec::new(), msa).is_err());
}

#[test]
fn alignments_whose_fields_disagree_are_rejected() {
    let b = builder(options());
    // A blank inside a row would shift the digitized columns.
    rejected(
        &b,
        &Msa::from_rows("t", [("a", "AC D"), ("b", "ACDD")]).unwrap(),
    );
    let mut m = msa();
    m.nseq = 5;
    rejected(&b, &m);
    let mut m = msa();
    m.alen = 20;
    rejected(&b, &m);
    let mut o = options();
    o.weighting = RelativeWeighting::Given;
    let mut m = msa();
    m.weights = Some(vec![1.0]);
    rejected(&builder(o), &m);
    // The weighting helpers, which cannot fail, still do not panic.
    let mut m = msa();
    m.nseq = 5;
    let abc = Alphabet::amino();
    assert_eq!(builder::pb_weights(&m, &abc, true).len(), 5);
    assert_eq!(builder::gsc_weights(&m, &abc).len(), 5);
    assert_eq!(builder::given_weights(&m).len(), 5);
    assert_eq!(builder::fragment_marked_msa_rows(&m, &abc, 0.5).len(), 3);
}

#[test]
fn alignments_without_consensus_columns_fail_like_hmmbuild() {
    let b = builder(options());
    let err = b
        .build(&Msa::from_rows("t", [("a", "----"), ("b", "----")]).unwrap())
        .unwrap_err()
        .to_string();
    assert!(err.contains("Alignment t has no consensus columns w/ > 50% residues"));
    let mut m = msa();
    m.alen = 0;
    m.aseq.iter_mut().for_each(Vec::clear);
    assert!(b.build(&m).is_err());
    let mut m = msa();
    m.nseq = 0;
    m.aseq.clear();
    m.sqname.clear();
    assert!(b.build(&m).is_err());
    let mut o = options();
    o.architecture = Architecture::Hand;
    let mut m = msa();
    m.rf = Some(b"..........".to_vec());
    let err = builder(o).build(&m).unwrap_err().to_string();
    assert!(err.contains("has no annotated consensus columns"));
}

#[test]
fn single_residue_alignments_build() {
    let b = builder(options());
    assert!(b.build(&Msa::from_rows("t", [("a", "A")]).unwrap()).is_ok());
    assert!(b
        .build(&Msa::from_rows("t", [("a", "A"), ("b", "C")]).unwrap())
        .is_ok());
}

#[test]
fn out_of_range_options_are_rejected() {
    let bad_effn = [
        EffectiveSeqNumber::Entropy {
            target_re: Some(0.0),
            target_sigma: None,
        },
        EffectiveSeqNumber::Entropy {
            target_re: None,
            target_sigma: Some(-1.0),
        },
        EffectiveSeqNumber::EntropyExp {
            target_re: Some(f64::NAN),
            target_sigma: None,
        },
        EffectiveSeqNumber::Cluster {
            identity_cutoff: 2.0,
        },
    ];
    for e in bad_effn {
        let mut o = options();
        o.effective_seqs = e;
        assert!(ModelBuilder::new(AlphabetType::Amino, o).is_err(), "{e:?}");
    }
    let mut o = options();
    o.weighting = RelativeWeighting::Blosum {
        identity_cutoff: -1.0,
    };
    assert!(ModelBuilder::new(AlphabetType::Amino, o).is_err());

    type Edit = fn(&mut CalibrationConfig);
    let bad_calibration: [Edit; 6] = [
        |c| c.em_l = 0,
        |c| c.ef_n = 0,
        |c| c.em_l = usize::MAX,
        |c| c.em_n = usize::MAX,
        |c| c.eft = 0.0,
        |c| c.eft = 1.0,
    ];
    for edit in bad_calibration {
        let mut o = options();
        edit(&mut o.calibration);
        assert!(ModelBuilder::new(AlphabetType::Amino, o.clone()).is_err());
        let mut s = SequenceScoring::protein();
        s.calibration = o.calibration;
        assert!(SequenceModelBuilder::new(AlphabetType::Amino, &s, 1).is_err());
        let mut sim = SimulateOptions::default();
        sim.samples = 2;
        sim.calibration = o.calibration;
        assert!(simulate(&model(), &sim, &mut Mt19937::new(1)).is_err());
        let mut hmm = model();
        let abc = Alphabet::amino();
        let bg = hmmer_pure_rs::Bg::new(&abc);
        assert!(hmmer_pure_rs::calibrate::calibrate_with_config(
            &mut hmm,
            &abc,
            &bg,
            1,
            o.calibration
        )
        .is_err());
    }
}

#[test]
fn sequence_models_reject_empty_queries() {
    let mut s = SequenceScoring::protein();
    s.calibration = quick();
    let b = SequenceModelBuilder::new(AlphabetType::Amino, &s, 42).unwrap();
    let abc = Alphabet::amino();
    assert!(b
        .build(&Sequence::from_text("q", b"", &abc).unwrap())
        .is_err());
    assert!(b
        .build(&Sequence::from_text("q", b"A", &abc).unwrap())
        .is_ok());
    let mut bld = builder::Builder::new(AlphabetType::Amino);
    let bg = hmmer_pure_rs::Bg::new(&abc);
    bld.load_score_system("BLOSUM62", 0.02, 0.4, &bg, &abc)
        .unwrap();
    // dsq shorter than the claimed length, and a mismatched alphabet.
    assert!(bld
        .single_builder("q", &[255, 0, 255], 5, &abc, &bg)
        .is_err());
    let dna = Alphabet::dna();
    assert!(bld
        .single_builder("q", &[255, 0, 255], 1, &dna, &hmmer_pure_rs::Bg::new(&dna))
        .is_err());
}

#[test]
fn inconsistent_models_are_rejected() {
    let good = model();
    let mut long = good.clone();
    long.m = 50;
    let mut dna = good.clone();
    dna.abc_type = AlphabetType::Dna;
    let empty = Hmm::new(0, AlphabetType::Amino, 20);
    let mut rng = MersenneTwister::new(1);
    let mut mt = Mt19937::new(1);
    for hmm in [&long, &dna, &empty] {
        assert!(Emitter::new(hmm, EmitSource::Model).is_err());
        assert!(consensus(hmm).is_err());
        assert!(fancy_consensus(hmm, 0.0, 0.0).is_err());
        assert!(hmm_stats(hmm).is_err());
        assert!(logo_data(hmm, LogoHeight::Score).is_err());
        let mut o = SimulateOptions::default();
        o.samples = 2;
        o.background = SimBackground::ModelComposition;
        assert!(simulate(hmm, &o, &mut mt).is_err());
        let abc = Alphabet::amino();
        let seqs = [Sequence::from_text("s", b"ACDE", &abc).unwrap()];
        assert!(align_sequences(hmm, &seqs, &AlignOptions::default()).is_err());
        let mut h = hmm.clone();
        assert!(
            hmmer_pure_rs::calibrate::calibrate(&mut h, &abc, &hmmer_pure_rs::Bg::new(&abc))
                .is_err()
        );
    }
    // All-zero probabilities, and an insert state that can never be left.
    assert!(Emitter::new(&Hmm::new(3, AlphabetType::Amino, 20), EmitSource::Model).is_err());
    let mut stuck = good.clone();
    stuck.t[1][hmmer_pure_rs::hmm::IM] = 0.0;
    stuck.t[1][hmmer_pure_rs::hmm::II] = 1.0;
    assert!(Emitter::new(&stuck, EmitSource::Model).is_err());
    // A good model still emits, including an empty alignment.
    let e = Emitter::new(&good, EmitSource::Model).unwrap();
    assert_eq!(e.emit_alignment(0, &mut rng).unwrap().nseq, 0);
    assert!(e.emit(&mut rng).is_ok());
}

#[test]
fn empty_and_short_sequences_align() {
    let hmm = model();
    let abc = Alphabet::amino();
    let none: [Sequence; 0] = [];
    assert_eq!(
        align_sequences(&hmm, &none, &AlignOptions::default())
            .unwrap()
            .nseq,
        0
    );
    let seqs = [
        Sequence::from_text("e", b"", &abc).unwrap(),
        Sequence::from_text("w", b"W", &abc).unwrap(),
    ];
    for trim in [false, true] {
        let mut o = AlignOptions::default();
        o.trim = trim;
        let aligned = align_sequences(&hmm, &seqs, &o).unwrap();
        assert_eq!(aligned.nseq, 2);
        // The empty sequence is an all-gap row.
        assert!(aligned.aseq[0].iter().all(|&c| c == b'.' || c == b'-'));
        assert!(align_sequences_with_mapali(&hmm, &seqs, &msa(), &o).is_ok());
    }
}

#[test]
fn mapali_inconsistent_with_the_model_is_rejected() {
    let hmm = model();
    let abc = Alphabet::amino();
    let seqs = [Sequence::from_text("s", b"ACDEFGHIK", &abc).unwrap()];
    let o = AlignOptions::default();
    let other = Msa::from_rows("x", [("a", "AAAA")]).unwrap();
    assert!(align_sequences_with_mapali(&hmm, &seqs, &other, &o).is_err());
    let mut bad_map = hmm.clone();
    bad_map.map = Some(vec![0, 99, -5, 3]);
    assert!(align_sequences_with_mapali(&bad_map, &seqs, &msa(), &o).is_err());
    let mut short_map = hmm.clone();
    short_map.map = Some(vec![0]);
    assert!(align_sequences_with_mapali(&short_map, &seqs, &msa(), &o).is_err());
    let mut m = msa();
    m.sqacc.clear();
    assert!(align_sequences_with_mapali(&hmm, &seqs, &m, &o).is_err());
}

#[test]
fn reversed_and_overlong_mask_ranges_are_rejected() {
    let err = mask::range_mask(10, &[(5, 3)], None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("<from> can not be larger than <to>"));
    assert!(mask::range_mask(10, &[(5, 30)], None).is_err());
    assert!(mask::model_ranges_to_alignment(&[(5, 3)], &[1, 2, 3, 4, 5, 6]).is_err());
    assert!(mask::model_ranges_to_alignment(&[(1, 0)], &[1, 2, 3]).is_err());
    let blank = Msa::from_rows("t", [("a", "A C"), ("b", "ACC")]).unwrap();
    let o = mask::ModelColumnOptions::default();
    assert!(mask::model_columns(&blank, AlphabetType::Amino, &o).is_err());
}

#[test]
fn iterative_search_with_no_hits_or_no_query() {
    let abc = Alphabet::amino();
    let mut o = IterativeSearchOptions::default();
    o.scoring.calibration = quick();
    let q = Sequence::from_text("q", b"ACDEFGHIKLMNPQ", &abc).unwrap();
    let mut search = IterativeSearch::new(&q, o.clone()).unwrap();
    let none: [Sequence; 0] = [];
    let round = search.run_round(&none).unwrap().unwrap();
    assert_eq!(round.new_targets(), 0);
    let mut out = Vec::new();
    round.write_alignment(&mut out, None).unwrap();
    assert!(search.run_round(&none).unwrap().is_none());
    assert_eq!(search.state(), IterationState::Converged { rounds: 1 });

    let empty = Sequence::from_text("q", b"", &abc).unwrap();
    assert!(IterativeSearch::new(&empty, o).is_err());
}

#[test]
fn segment_clustering_handles_extreme_coordinates() {
    let seg = |i, j, trace_idx| SegmentPair {
        i,
        j,
        k: 1,
        m: 2,
        trace_idx,
    };
    let wide = [seg(0, usize::MAX, 0), seg(1, usize::MAX, 1)];
    assert_eq!(cluster(&wide, 2, &ClusterParams::default()).len(), 1);
    let reversed = [seg(10, 2, 0), seg(10, 2, 1)];
    assert!(cluster(&reversed, 2, &ClusterParams::default()).is_empty());
}
