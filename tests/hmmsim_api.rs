//! `simulate` produces the scores `hmmsim -v` prints.

mod common;

use common::{root, run_cli};
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::simulate::{simulate, SimAlgorithm, SimulateOptions};
use hmmer_pure_rs::util::random::Mt19937;
use std::fs;
use std::process::Command;

fn cli_scores(opts: &[&str], samples: usize) -> Vec<String> {
    let path = root().join("hmmer/tutorial/fn3.hmm");
    let mut args: Vec<&std::ffi::OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    args.push(path.as_os_str());
    run_cli("hmmsim", &args)
        .lines()
        .take(samples)
        .map(str::to_string)
        .collect()
}

fn api_scores(algorithm: SimAlgorithm, samples: usize, seed: u32) -> Vec<String> {
    let hmm = hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/fn3.hmm")).unwrap();
    let mut options = SimulateOptions::default();
    options.samples = samples;
    options.algorithm = algorithm;
    let sim = simulate(&hmm, &options, &mut Mt19937::new(seed)).unwrap();
    assert_eq!(sim.scores.len(), samples);
    assert!(sim.expected.lambda > 0.0);
    sim.scores.iter().map(|s| format!("{s:.3}")).collect()
}

#[test]
fn viterbi_and_forward_scores_match_cli() {
    assert_eq!(
        cli_scores(&["-v", "-N", "50", "--seed", "7"], 50),
        api_scores(SimAlgorithm::Viterbi, 50, 7)
    );
    assert_eq!(
        cli_scores(&["-v", "-N", "50", "--seed", "11", "--fwd"], 50),
        api_scores(SimAlgorithm::Forward, 50, 11)
    );
}

#[test]
fn optimized_unilocal_viterbi_matches_c_with_fixed_length_model() {
    let c = root().join("hmmer/src/hmmsim");
    if !c.is_file() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let input = root().join("hmmer/tutorial/fn3.hmm");
    let c_scores = temp.path().join("c.bin");
    let rust_scores = temp.path().join("rust.bin");
    let args = [
        "--vit",
        "--sw",
        "--fast",
        "--x-no-lengthmodel",
        "--seed",
        "19",
        "-N",
        "48",
        "-L",
        "7",
        "--EvN",
        "40",
        "--xfile",
    ];
    let expected = Command::new(c)
        .args(args)
        .arg(&c_scores)
        .arg(&input)
        .output()
        .unwrap();
    assert!(expected.status.success(), "{:?}", expected.stderr);

    let mut rust_args: Vec<&std::ffi::OsStr> = args.iter().map(|arg| arg.as_ref()).collect();
    rust_args.extend([rust_scores.as_os_str(), input.as_os_str()]);
    let summary = run_cli("hmmsim", &rust_args);
    assert_eq!(
        fs::read(&rust_scores).unwrap(),
        fs::read(&c_scores).unwrap()
    );
    assert_eq!(
        summary.lines().next(),
        String::from_utf8(expected.stdout).unwrap().lines().next()
    );
}

#[test]
fn hmmsim_viterbi_alignment_lengths_match_c() {
    let c = root().join("hmmer/src/hmmsim");
    if !c.is_file() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let input = root().join("hmmer/tutorial/fn3.hmm");
    let c_lengths = temp.path().join("c.tsv");
    let rust_lengths = temp.path().join("rust.tsv");
    for mode in ["--fs", "--ls"] {
        let args = [
            mode, "--vit", "--seed", "23", "-L", "110", "-N", "48", "--EvL", "32", "--EvN", "20",
            "-a", "--afile",
        ];
        let c_run = Command::new(&c)
            .args(args)
            .arg(&c_lengths)
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            c_run.status.success(),
            "{}",
            String::from_utf8_lossy(&c_run.stderr)
        );

        let mut rust_args: Vec<&std::ffi::OsStr> = args.iter().map(|arg| arg.as_ref()).collect();
        rust_args.extend([rust_lengths.as_os_str(), input.as_os_str()]);
        run_cli("hmmsim", &rust_args);
        assert_eq!(
            fs::read(&rust_lengths).unwrap(),
            fs::read(&c_lengths).unwrap()
        );
    }
}

#[test]
fn invalid_options_are_errors() {
    let hmm = hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/fn3.hmm")).unwrap();
    let mut options = SimulateOptions::default();
    options.samples = 0;
    assert!(simulate(&hmm, &options, &mut Mt19937::new(1)).is_err());
}

#[test]
fn hmmsim_filter_fraction_accepts_unranged_threshold() {
    let temp = tempfile::tempdir().unwrap();
    let fractions = temp.path().join("filter.tsv");
    let input = root().join("hmmer/tutorial/fn3.hmm");
    for (threshold, expected) in [
        ("-1", "fn3\t0\t0.0000\n"),
        ("2", "fn3\t40\t1.0000\n"),
        ("NaN", "fn3\t0\t0.0000\n"),
        ("inf", "fn3\t40\t1.0000\n"),
    ] {
        run_cli(
            "hmmsim",
            &[
                "--seed".as_ref(),
                "23".as_ref(),
                "-N".as_ref(),
                "40".as_ref(),
                "--ffile".as_ref(),
                fractions.as_os_str(),
                "--pthresh".as_ref(),
                threshold.as_ref(),
                input.as_os_str(),
            ],
        );
        assert_eq!(fs::read_to_string(&fractions).unwrap(), expected);
    }
}

#[test]
fn hmmsim_scores_every_model_and_matches_c_fast_scores() {
    let c = root().join("hmmer/src/hmmsim");
    if !c.is_file() {
        return;
    }

    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("multiple.hmm");
    let original = fs::read_to_string(root().join("hmmer/tutorial/fn3.hmm")).unwrap();
    let renamed = original
        .lines()
        .map(|line| {
            if line.starts_with("NAME ") {
                "NAME  second"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&input, format!("{original}{renamed}\n")).unwrap();
    let c_scores = temp.path().join("expected.bin");
    let rust_scores = temp.path().join("actual.bin");
    for (algorithm, mode, extra) in [
        ("--vit", "--fs", &["--fast"][..]),
        ("--msv", "--ls", &["--fast"][..]),
        ("--msv", "--s", &["--fast"][..]),
        ("--vit", "--fs", &[][..]),
        ("--vit", "--fs", &["--bgcomp"][..]),
        ("--fwd", "--sw", &[][..]),
        ("--hyb", "--ls", &[][..]),
    ] {
        let mut args = vec![
            algorithm, mode, "--seed", "23", "-L", "24", "-N", "40", "--tmin", "0.25",
        ];
        args.extend_from_slice(extra);
        let c_run = Command::new(&c)
            .args(&args)
            .arg("--xfile")
            .arg(&c_scores)
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            c_run.status.success(),
            "{}",
            String::from_utf8_lossy(&c_run.stderr)
        );

        let rust = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg("hmmsim")
            .args(&args)
            .arg("--xfile")
            .arg(&rust_scores)
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            rust.status.success(),
            "{}",
            String::from_utf8_lossy(&rust.stderr)
        );
        let stdout = String::from_utf8(rust.stdout).unwrap();
        assert_eq!(stdout.lines().count(), 2);
        assert!(stdout.lines().any(|line| line.starts_with("second ")));
        let scores = fs::read(&rust_scores).unwrap();
        assert_eq!(scores.len(), 80 * size_of::<f64>());
        assert_eq!(scores, fs::read(&c_scores).unwrap());
    }
}

#[test]
fn hmmsim_uses_single_hit_msv_and_keeps_verbose_scores_on_stdout() {
    let temp = tempfile::tempdir().unwrap();
    let summary = temp.path().join("summary.txt");
    let input = root().join("hmmer/tutorial/fn3.hmm");
    let output = Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args([
            "hmmsim", "--msv", "--nu", "1.0", "--seed", "23", "-L", "24", "-N", "40", "-v", "-o",
        ])
        .arg(&summary)
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 40);
    assert!(stdout
        .lines()
        .all(|line| line.parse::<f64>().unwrap().is_finite()));
    assert!(fs::read_to_string(summary).unwrap().starts_with("fn3 "));
}

#[test]
fn hmmsim_matches_c_failed_fit_on_low_information_profile() {
    let c = root().join("hmmer/src/hmmsim");
    if !c.is_file() {
        return;
    }
    let seed_model = root().join("hmmer/tutorial/fn3.hmm");
    let mut model = hmmfile::read_first_hmm_file_auto(&seed_model).unwrap();
    let bg = hmmer_pure_rs::Bg::new(&hmmer_pure_rs::Alphabet::amino());
    for row in model.mat.iter_mut().skip(1) {
        for (p, q) in row.iter_mut().zip(&bg.f) {
            *p = q + (*p - q) * 0.001;
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("near-background.hmm");
    let mut binary = fs::File::create(&path).unwrap();
    hmmer_pure_rs::hmmfile_binary::write_binary_hmm(&mut binary, &model).unwrap();
    drop(binary);

    let args = ["--msv", "--seed", "23", "-L", "200", "-N", "40"];
    let expected = Command::new(c).args(args).arg(&path).output().unwrap();
    let actual = Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .arg("hmmsim")
        .args(args)
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        expected.status.success(),
        "{}",
        String::from_utf8_lossy(&expected.stderr)
    );
    assert!(
        actual.status.success(),
        "{}",
        String::from_utf8_lossy(&actual.stderr)
    );

    let expected = String::from_utf8(expected.stdout).unwrap();
    let expected = expected.lines().next().unwrap();
    let fields = expected.split_whitespace().collect::<Vec<_>>();
    assert_eq!(&fields[2..4], &["0.0000", "0.0000"]);
    assert!(fields[10].parse::<f64>().unwrap() > 100.0);
    assert_eq!(
        String::from_utf8(actual.stdout).unwrap().trim_end(),
        expected
    );
}

#[test]
fn optimized_msv_empty_diagonal_matches_c_for_single_residues() {
    let c_sim = root().join("hmmer/src/hmmsim");
    if !c_sim.is_file() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let sequence = temp.path().join("one.fa");
    let model = temp.path().join("one.hmm");
    fs::write(&sequence, ">one\nA\n").unwrap();
    let built = Command::new(root().join("hmmer/src/hmmbuild"))
        .args(["--cpu", "0", "--amino", "--seed", "23"])
        .arg(&model)
        .arg(&sequence)
        .output()
        .unwrap();
    assert!(built.status.success(), "{:?}", built.stderr);

    let c_scores = temp.path().join("c.bin");
    let r_scores = temp.path().join("rust.bin");
    for fast in [false, true] {
        let mut args = vec![
            "--msv", "--seed", "19", "-N", "48", "-L", "1", "--EmN", "2", "--EmL", "1",
        ];
        if fast {
            args.push("--fast");
        }
        let c_run = Command::new(&c_sim)
            .args(&args)
            .arg("--xfile")
            .arg(&c_scores)
            .arg(&model)
            .output()
            .unwrap();
        assert!(c_run.status.success(), "{:?}", c_run.stderr);

        let mut rust_args: Vec<&std::ffi::OsStr> = args.iter().map(|arg| arg.as_ref()).collect();
        rust_args.extend(["--xfile".as_ref(), r_scores.as_os_str(), model.as_os_str()]);
        let rust_summary = run_cli("hmmsim", &rust_args);
        assert_eq!(fs::read(&r_scores).unwrap(), fs::read(&c_scores).unwrap());
        assert_eq!(
            rust_summary.lines().next(),
            String::from_utf8(c_run.stdout).unwrap().lines().next()
        );
    }

    let target = temp.path().join("single-residues.fa");
    fs::write(&target, ">a\nA\n>c\nC\n>e\nE\n>f\nF\n>i\nI\n>v\nV\n>w\nW\n").unwrap();
    let mut args = [
        "--cpu", "0", "--seed", "23", "--F1", ".05", "--F2", "1", "--F3", "1",
    ]
    .map(std::ffi::OsStr::new)
    .to_vec();
    args.extend([model.as_os_str(), target.as_os_str()]);
    let c_run = Command::new(root().join("hmmer/src/hmmsearch"))
        .args(&args)
        .output()
        .unwrap();
    assert!(c_run.status.success(), "{:?}", c_run.stderr);
    let c_report = String::from_utf8(c_run.stdout).unwrap();
    let rust_report = run_cli("hmmsearch", &args);
    let c_counter = c_report
        .lines()
        .find(|line| line.starts_with("Passed MSV filter"));
    let rust_counter = rust_report
        .lines()
        .find(|line| line.starts_with("Passed MSV filter"));
    assert_eq!(
        c_counter.and_then(|line| line.split_whitespace().nth(3)),
        Some("7")
    );
    assert_eq!(rust_counter, c_counter);
}

#[test]
fn hmmsim_matches_c_small_tail_and_calibration_samples() {
    let c = root().join("hmmer/src/hmmsim");
    if !c.is_file() {
        return;
    }

    let input = root().join("hmmer/tutorial/fn3.hmm");
    let cases: &[(&[&str], usize, &str)] = &[
        (&["--fwd", "-N", "50"], 3, "inf"),
        (&["--fwd", "--EfN", "1", "-N", "160"], 7, "0.0000"),
        (&["--msv", "--EmN", "1", "-N", "160"], 9, "0.0000"),
        (&["--vit", "--EvN", "1", "-N", "160"], 9, "0.0000"),
    ];
    for (args, index, value) in cases {
        let common = ["--seed", "23", "-L", "24"];
        let expected = Command::new(&c)
            .args(common)
            .args(*args)
            .arg(&input)
            .output()
            .unwrap();
        let actual = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg("hmmsim")
            .args(common)
            .args(*args)
            .arg(&input)
            .output()
            .unwrap();
        assert!(expected.status.success(), "{:?}", expected.stderr);
        assert!(actual.status.success(), "{:?}", actual.stderr);
        let expected = String::from_utf8(expected.stdout).unwrap();
        let expected = expected.lines().next().unwrap();
        assert_eq!(expected.split_whitespace().nth(*index), Some(*value));
        assert_eq!(
            String::from_utf8(actual.stdout).unwrap().trim_end(),
            expected
        );
    }
}
