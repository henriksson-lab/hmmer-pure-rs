//! The public low-level kernels and helpers reject inconsistent arguments
//! with an error (or return a safe value) instead of panicking.

use hmmer_pure_rs::alphabet::{Alphabet, Dsq};
use hmmer_pure_rs::bg::Bg;
use hmmer_pure_rs::dp::generic_backward::g_backward;
use hmmer_pure_rs::dp::generic_decoding::g_decoding;
use hmmer_pure_rs::dp::generic_fwdback::{g_forward, g_hybrid};
use hmmer_pure_rs::dp::generic_msv::g_msv;
use hmmer_pure_rs::dp::generic_null2::{null2_by_expectation, null2_by_trace, null2_score};
use hmmer_pure_rs::dp::generic_optacc::{g_oa_trace, g_optimal_accuracy, pp_to_char};
use hmmer_pure_rs::dp::generic_viterbi::g_viterbi;
use hmmer_pure_rs::dp::gmx::{Gmx, P7G_C, P7G_I, P7G_J, P7G_M, P7G_N, P7G_NSCELLS, P7G_NXCELLS};
use hmmer_pure_rs::hmm::Hmm;
use hmmer_pure_rs::profile::{profile_config, Profile, P7_LOCAL};
use hmmer_pure_rs::simd::oprofile::OProfile;
use hmmer_pure_rs::simd::probmx::ProbMx;
use hmmer_pure_rs::trace::{State, Trace};
use hmmer_pure_rs::util::random::{MersenneTwister, Mt19937};
use hmmer_pure_rs::util::vectorops;
use hmmer_pure_rs::{hmmfile, Sequence};
use std::path::Path;

type SeqKernel = fn(&[Dsq], usize, &Profile, &mut Gmx) -> hmmer_pure_rs::errors::HmmerResult<f32>;

const SEQ_KERNELS: [(&str, SeqKernel); 4] = [
    ("g_viterbi", g_viterbi),
    ("g_forward", g_forward),
    ("g_backward", g_backward),
    ("g_hybrid", g_hybrid),
];

fn model() -> (Hmm, Alphabet, Bg, Profile) {
    let hmm = hmmfile::read_hmm_file(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_data/Globin_pfam.hmm"
    )))
    .unwrap()
    .remove(0);
    let abc = Alphabet::new(hmm.abc_type).unwrap();
    let bg = Bg::new(&abc);
    let mut gm = Profile::new(hmm.m, &abc);
    profile_config(&hmm, &bg, &mut gm, 40, P7_LOCAL).unwrap();
    (hmm, abc, bg, gm)
}

fn target(abc: &Alphabet) -> (Vec<Dsq>, usize) {
    let sq =
        Sequence::from_text("t", b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHF", abc).unwrap();
    (sq.dsq.clone(), sq.n)
}

/// Run every sequence kernel and require an error.
fn all_seq_kernels_err(what: &str, dsq: &[Dsq], l: usize, gm: &Profile, gx: &mut Gmx) {
    for (name, kernel) in SEQ_KERNELS {
        assert!(kernel(dsq, l, gm, gx).is_err(), "{name}: {what}");
    }
    assert!(g_msv(dsq, l, gm, gx, 2.0).is_err(), "g_msv: {what}");
}

#[test]
fn sequence_kernels_accept_consistent_arguments() {
    let (_, abc, _, gm) = model();
    let (dsq, l) = target(&abc);
    let mut gx = Gmx::try_new(gm.m, l).unwrap();
    for (name, kernel) in SEQ_KERNELS {
        let sc = kernel(&dsq, l, &gm, &mut gx).unwrap();
        assert!(sc.is_finite(), "{name} gave {sc}");
    }
    assert!(g_msv(&dsq, l, &gm, &mut gx, 2.0).unwrap().is_finite());
}

#[test]
fn sequence_kernels_reject_length_beyond_dsq() {
    let (_, abc, _, gm) = model();
    let (dsq, l) = target(&abc);
    let mut gx = Gmx::try_new(gm.m, l + 10).unwrap();
    all_seq_kernels_err("l past dsq", &dsq, l + 5, &gm, &mut gx);
    all_seq_kernels_err("empty dsq", &[], 0, &gm, &mut gx);
}

#[test]
fn sequence_kernels_reject_bad_residue_codes() {
    let (_, abc, _, gm) = model();
    let (mut dsq, l) = target(&abc);
    dsq[3] = 200;
    let mut gx = Gmx::try_new(gm.m, l).unwrap();
    all_seq_kernels_err("residue code >= Kp", &dsq, l, &gm, &mut gx);
}

#[test]
fn sequence_kernels_reject_profile_larger_than_its_tables() {
    let (_, abc, _, mut gm) = model();
    let (dsq, l) = target(&abc);
    let mut gx = Gmx::try_new(gm.m + 50, l).unwrap();
    gm.m += 50;
    all_seq_kernels_err("m past allocation", &dsq, l, &gm, &mut gx);

    let empty = Profile::new(10, &abc);
    all_seq_kernels_err("unconfigured profile", &dsq, l, &empty, &mut gx);

    let (_, _, _, mut gm) = model();
    gm.rsc.pop();
    all_seq_kernels_err("missing residue row", &dsq, l, &gm, &mut gx);
}

#[test]
fn sequence_kernels_reject_small_or_damaged_matrices() {
    let (_, abc, _, gm) = model();
    let (dsq, l) = target(&abc);
    let mut short = Gmx::try_new(gm.m, l - 1).unwrap();
    all_seq_kernels_err("too few rows", &dsq, l, &gm, &mut short);
    let mut narrow = Gmx::try_new(gm.m - 1, l).unwrap();
    all_seq_kernels_err("too few columns", &dsq, l, &gm, &mut narrow);
    let mut damaged = Gmx::try_new(gm.m, l).unwrap();
    damaged.dp_mem.truncate(10);
    all_seq_kernels_err("truncated cells", &dsq, l, &gm, &mut damaged);
    let mut damaged = Gmx::try_new(gm.m, l).unwrap();
    damaged.xmx.clear();
    all_seq_kernels_err("truncated specials", &dsq, l, &gm, &mut damaged);
}

#[test]
fn matrix_allocation_rejects_overflow_and_getters_are_checked() {
    assert!(Gmx::try_new(usize::MAX, 4).is_err());
    assert!(Gmx::try_new(4, usize::MAX).is_err());
    assert!(Gmx::try_new(1 << 40, 1 << 40).is_err());
    let mut gx = Gmx::try_new(3, 3).unwrap();
    assert!(gx.try_grow_to(usize::MAX, 1).is_err());
    assert!(gx.try_grow_to(5, 7).is_ok());
    assert_eq!(gx.cell(7, 5, P7G_M), Some(f32::NEG_INFINITY));
    assert_eq!(gx.cell(8, 0, P7G_M), None);
    assert_eq!(gx.cell(0, 6, P7G_M), None);
    assert_eq!(gx.cell(0, 0, P7G_NSCELLS), None);
    assert_eq!(gx.special(7, P7G_C), Some(f32::NEG_INFINITY));
    assert_eq!(gx.special(8, P7G_C), None);
    assert_eq!(gx.special(0, P7G_NXCELLS), None);
    assert_eq!(gx.special(usize::MAX, 0), None);

    assert!(ProbMx::new(usize::MAX).is_err());
    assert!(ProbMx::new_full(usize::MAX, 1).is_err());
    assert!(ProbMx::new_full(1, usize::MAX).is_err());
}

#[test]
fn generic_oa_trace_annotations_follow_the_emitted_residues() {
    let (_, abc, _, gm) = model();
    let (dsq, l) = target(&abc);
    let [mut fwd, mut bck, mut pp, mut ox] =
        std::array::from_fn(|_| Gmx::try_new(gm.m, l).unwrap());
    g_forward(&dsq, l, &gm, &mut fwd).unwrap();
    g_backward(&dsq, l, &gm, &mut bck).unwrap();
    g_decoding(&gm, &fwd, &bck, &mut pp).unwrap();
    g_optimal_accuracy(&gm, &pp, &mut ox).unwrap();

    let tr = g_oa_trace(&gm, &pp, &ox).unwrap();
    let posteriors = tr.pp.as_ref().unwrap();
    let mut previous_residue = 0;
    for (z, &probability) in posteriors.iter().enumerate() {
        let i = tr.i[z];
        let k = tr.k[z];
        let expected = match tr.st[z] {
            State::M => pp.cell(i, k, P7G_M),
            State::I => pp.cell(i, k, P7G_I),
            State::N if i > 0 => pp.special(i, P7G_N),
            State::J if i > 0 => pp.special(i, P7G_J),
            State::C if i > 0 => pp.special(i, P7G_C),
            _ => Some(0.0),
        };
        assert_eq!(Some(probability), expected, "trace position {z}");
        if i > 0 {
            assert_eq!(i, previous_residue + 1);
            previous_residue = i;
        }
    }
    assert_eq!((tr.m, tr.l, posteriors.len()), (gm.m, l, tr.n));
    assert_eq!(previous_residue, l);
}

#[test]
fn decoding_and_optimal_accuracy_reject_mismatched_matrices() {
    let (_, abc, _, gm) = model();
    let (dsq, l) = target(&abc);
    let mut fwd = Gmx::try_new(gm.m, l).unwrap();
    let mut bck = Gmx::try_new(gm.m, l).unwrap();
    g_forward(&dsq, l, &gm, &mut fwd).unwrap();
    g_backward(&dsq, l, &gm, &mut bck).unwrap();

    let mut small = Gmx::try_new(gm.m, l / 2).unwrap();
    assert!(g_decoding(&gm, &fwd, &bck, &mut small).is_err());
    assert!(g_decoding(&gm, &fwd, &small, &mut Gmx::try_new(gm.m, l).unwrap()).is_err());
    let mut long_fwd = Gmx::try_new(gm.m, l).unwrap();
    g_forward(&dsq, l, &gm, &mut long_fwd).unwrap();
    long_fwd.l = l + 100;
    let mut pp = Gmx::try_new(gm.m, l).unwrap();
    assert!(g_decoding(&gm, &long_fwd, &bck, &mut pp).is_err());

    g_decoding(&gm, &fwd, &bck, &mut pp).unwrap();
    let mut ox = Gmx::try_new(gm.m, l).unwrap();
    assert!(g_optimal_accuracy(&gm, &pp, &mut small).is_err());
    let mut wide = gm.clone();
    wide.m += 1;
    assert!(g_optimal_accuracy(&wide, &pp, &mut ox).is_err());

    let oa = g_optimal_accuracy(&gm, &pp, &mut ox).unwrap();
    assert!(oa > 0.0 && oa <= l as f32);
    let tr = g_oa_trace(&gm, &pp, &ox).unwrap();
    assert!(tr.n > 4);
    assert!(g_oa_trace(&gm, &small, &ox).is_err());
    assert!(g_oa_trace(&wide, &pp, &ox).is_err());

    // An OA matrix that OA never filled must not panic the traceback.
    let mut blank = Gmx::try_new(gm.m, l).unwrap();
    blank.l = l;
    let _ = g_oa_trace(&gm, &pp, &blank);
    let mut zeros = Gmx::try_new(gm.m, l).unwrap();
    zeros.dp_mem.iter_mut().for_each(|v| *v = 0.0);
    zeros.xmx.iter_mut().for_each(|v| *v = 0.0);
    zeros.l = l;
    let _ = g_oa_trace(&gm, &pp, &zeros);
    let mut nan = Gmx::try_new(gm.m, l).unwrap();
    nan.dp_mem.iter_mut().for_each(|v| *v = f32::NAN);
    nan.l = l;
    let _ = g_oa_trace(&gm, &pp, &nan);
    let empty = Gmx::try_new(gm.m, 0).unwrap();
    assert!(g_oa_trace(&gm, &empty, &empty).is_err());
}

#[test]
fn null2_rejects_bad_envelopes_and_traces() {
    let (_, abc, _, gm) = model();
    let (dsq, l) = target(&abc);
    let mut fwd = Gmx::try_new(gm.m, l).unwrap();
    let mut bck = Gmx::try_new(gm.m, l).unwrap();
    let mut pp = Gmx::try_new(gm.m, l).unwrap();
    g_forward(&dsq, l, &gm, &mut fwd).unwrap();
    g_backward(&dsq, l, &gm, &mut bck).unwrap();
    g_decoding(&gm, &fwd, &bck, &mut pp).unwrap();

    let null2 = null2_by_expectation(&gm, &pp, 1, l).unwrap();
    assert_eq!(null2.len(), abc.k);
    assert!(null2_by_expectation(&gm, &pp, 0, l).is_err());
    assert!(null2_by_expectation(&gm, &pp, 5, 4).is_err());
    assert!(null2_by_expectation(&gm, &pp, 1, l + 1).is_err());
    let mut wide = gm.clone();
    wide.m += 1;
    assert!(null2_by_expectation(&wide, &pp, 1, l).is_err());

    let mut tr = Trace::new();
    tr.append(State::S, 0, 0);
    tr.append(State::N, 0, 0);
    tr.append(State::B, 0, 0);
    tr.append(State::M, gm.m + 7, 1);
    tr.append(State::E, 0, 1);
    assert!(null2_by_trace(&gm, &tr, 0, 10).is_err());
    assert!(null2_by_trace(&gm, &tr, 0, 2).is_ok());
    tr.n += 5;
    assert!(null2_by_trace(&gm, &tr, 0, 1).is_err());
    let empty = Trace::new();
    assert_eq!(null2_by_trace(&gm, &empty, 0, 0).unwrap(), vec![1.0; abc.k]);

    assert_eq!(
        null2_score(&null2, &dsq, 1, usize::MAX),
        null2_score(&null2, &dsq, 1, l + 1)
    );
    assert_eq!(null2_score(&[], &dsq, 1, l), 0.0);
}

#[test]
fn optimized_profile_conversion_rejects_bad_profiles() {
    let (_, abc, _, gm) = model();
    assert!(OProfile::convert(&gm).is_ok());
    assert!(OProfile::convert(&Profile::new(10, &abc)).is_err());
    let mut wide = gm.clone();
    wide.m += 1;
    assert!(OProfile::convert(&wide).is_err());
    let mut short = gm.clone();
    short.tsc.truncate(3);
    assert!(OProfile::convert(&short).is_err());
    let mut odd = gm.clone();
    odd.abc_kp = 2;
    assert!(OProfile::convert(&odd).is_err());
}

#[test]
fn vector_helpers_handle_mismatched_lengths() {
    let mut short = [0.0_f32; 2];
    vectorops::f_copy(&[1.0, 2.0, 3.0], &mut short);
    assert_eq!(short, [1.0, 2.0]);
    let mut long = [9.0_f64; 4];
    vectorops::d_copy(&[1.0, 2.0], &mut long);
    assert_eq!(long, [1.0, 2.0, 9.0, 9.0]);
    let mut ints = [0_i32; 1];
    vectorops::i_copy(&[5, 6], &mut ints);
    assert_eq!(ints, [5]);
    let mut rev = [0_i32; 2];
    vectorops::i_reverse(&[1, 2, 3], &mut rev);
    assert_eq!(rev, [3, 2]);
    let mut rev = [0_i32; 4];
    vectorops::i_reverse(&[1, 2, 3], &mut rev);
    assert_eq!(rev, [3, 2, 1, 0]);
}

#[test]
fn random_helpers_have_safe_edge_cases() {
    let mut rng = MersenneTwister::new(42);
    assert_eq!(rng.roll(0), 0);
    assert_eq!(rng.roll(1), 0);
    assert!(rng.roll(usize::MAX) < u32::MAX as usize);
    assert_eq!(rng.sample_discrete(&[]), 0);
    assert_eq!(rng.sample_residue(&[]), 0);
    let _ = rng.sample_discrete(&[f32::NAN, 0.0]);
    let _ = rng.sample_discrete(&[0.0, 0.0, 0.0]);
    let mut mt = Mt19937::new(42);
    assert_eq!(mt.sample_discrete(&[]), 0);
    let _ = mt.sample_discrete(&[f32::NAN]);

    assert_eq!(pp_to_char(f32::NAN), '0');
    assert_eq!(pp_to_char(f32::INFINITY), '*');
    assert_eq!(pp_to_char(-1.0), '.');
}

/// `g_trace` checks its arguments like the DP kernels it follows.
#[test]
fn viterbi_trace_rejects_bad_arguments() {
    use hmmer_pure_rs::trace::g_trace;
    let (_, abc, _, gm) = model();
    let (dsq, l) = target(&abc);
    let mut gx = Gmx::try_new(gm.m, l).unwrap();
    g_viterbi(&dsq, l, &gm, &mut gx).unwrap();
    assert!(g_trace(&dsq, l, &gm, &gx).is_ok());
    assert!(g_trace(&dsq[..l], l, &gm, &gx).is_err());
    let mut bad = dsq.clone();
    bad[1] = 200;
    assert!(g_trace(&bad, l, &gm, &gx).is_err());
    let small = Gmx::try_new(1, 1).unwrap();
    assert!(g_trace(&dsq, l, &gm, &small).is_err());
    let mut wide = gm.clone();
    wide.m += 10;
    assert!(g_trace(&dsq, l, &wide, &gx).is_err());
}

#[test]
fn profile_try_new_rejects_impossible_sizes() {
    let abc = Alphabet::amino();
    assert!(Profile::try_new(usize::MAX, &abc).is_err());
    assert!(Profile::try_new(usize::MAX / 8, &abc).is_err());
    let gm = Profile::try_new(10, &abc).unwrap();
    assert_eq!(gm.tsc.len(), Profile::new(10, &abc).tsc.len());
}
