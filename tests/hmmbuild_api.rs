//! Check hmmbuild output alongside the public ModelBuilder contract.

mod common;

use common::{root, run_cli, scratch};
use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::msa::{self, Msa};
use hmmer_pure_rs::{hmmfile, Architecture, BuildOptions, ModelBuilder, ScoreMatrixSource};

fn hmm_text(hmm: &hmmer_pure_rs::Hmm) -> String {
    let mut out = Vec::new();
    hmmfile::write_hmm(&mut out, hmm).unwrap();
    without_date(&String::from_utf8(out).unwrap())
}

fn without_date(text: &str) -> String {
    text.lines()
        .filter(|l| !l.starts_with("DATE"))
        .map(|l| format!("{l}\n"))
        .collect()
}

/// Build with the CLI; return the HMM file (no DATE) and the `-O` alignment.
fn cli(tag: &str, opts: &[&str], msa: &std::path::Path) -> (String, String) {
    let hmm = scratch(&format!("hmmbuild_api_{tag}.hmm"));
    let post = scratch(&format!("hmmbuild_api_{tag}.post.sto"));
    let mut args: Vec<&std::ffi::OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    args.extend([
        "-O".as_ref(),
        post.as_os_str(),
        hmm.as_os_str(),
        msa.as_os_str(),
    ]);
    run_cli("hmmbuild", &args);
    (
        without_date(&std::fs::read_to_string(hmm).unwrap()),
        std::fs::read_to_string(post).unwrap(),
    )
}

#[test]
fn tutorial_alignments_match_cli() {
    for name in ["fn3.sto", "Pkinase.sto", "MADE1.sto"] {
        let path = root().join("hmmer/tutorial").join(name);
        let msa = msa::read_stockholm(&path).unwrap().remove(0);
        let abc = msa.guess_alphabet().unwrap();
        let builder = ModelBuilder::new(abc, BuildOptions::default()).unwrap();
        let mut post = Vec::new();
        builder.write_processed_alignment(&mut post, &msa).unwrap();
        let (cli_hmm, cli_post) = cli(name, &[], &path);
        assert_eq!(cli_hmm, hmm_text(&builder.build(&msa).unwrap()), "{name}");
        assert_eq!(cli_post, String::from_utf8(post).unwrap(), "{name} -O");
    }
}

#[test]
fn malformed_later_alignment_preserves_completed_output_records() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("two.sto");
    let hmm_path = dir.path().join("models.hmm");
    let msa_path = dir.path().join("models.sto");
    std::fs::write(
        &input,
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID complete\n",
            "a ACDEFGHIKLMNPQRSTVWY\n",
            "b ACDEFGHIK-MNPQRSTVWY\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID truncated\na ACDEF\n",
        ),
    )
    .unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["hmmbuild", "--amino", "--cpu", "0", "-O"])
        .arg(&msa_path)
        .arg(&hmm_path)
        .arg(&input)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let models = hmmfile::read_hmm_file_auto(&hmm_path).unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].name, "complete");
    let alignments = msa::read_stockholm(&msa_path).unwrap();
    assert_eq!(alignments.len(), 1);
    assert_eq!(alignments[0].name, "complete");
}

#[test]
fn in_memory_alignment_matches_cli_on_the_same_rows() {
    let rows = [
        ("seq1", "ACDEFGHIKLMNPQRSTVWY-ACDEFGHIK"),
        ("seq2", "ACDEFGHIKLMNPQRSTVWYYACDEFGHIK"),
        ("seq3", "ACDEFGHIKL-NPQRSTVWY-ACDEFGHIK"),
        ("seq4", "ACDEWGHIKLMNPQRSTVWY-ACDEFGHIR"),
    ];
    let msa = Msa::from_rows("toy", rows).unwrap();
    assert_eq!(msa.guess_alphabet(), Some(AlphabetType::Amino));
    let mut options = BuildOptions::default();
    options.architecture = Architecture::Fast { symfrac: 0.7 };
    options.gap_open = Some(0.05);
    let api = ModelBuilder::new(AlphabetType::Amino, options)
        .unwrap()
        .build(&msa)
        .unwrap();

    let path = scratch("hmmbuild_api_toy.sto");
    let mut text = String::from("# STOCKHOLM 1.0\n#=GF ID toy\n");
    for (n, r) in rows {
        text.push_str(&format!("{n} {r}\n"));
    }
    text.push_str("//\n");
    std::fs::write(&path, text).unwrap();
    let (cli_hmm, _) = cli("toy", &["--symfrac", "0.7", "--popen", "0.05"], &path);
    assert_eq!(cli_hmm, hmm_text(&api));
}

#[test]
fn single_sequence_matrix_matches_cli() {
    let path = scratch("hmmbuild_api_one.sto");
    std::fs::write(
        &path,
        "# STOCKHOLM 1.0\n#=GF ID one\nhbb VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKV\n//\n",
    )
    .unwrap();
    let msa = msa::read_stockholm(&path).unwrap().remove(0);
    let mut options = BuildOptions::default();
    options.single_sequence_matrix = Some(ScoreMatrixSource::Builtin("BLOSUM45".into()));
    let api = ModelBuilder::new(AlphabetType::Amino, options)
        .unwrap()
        .build(&msa)
        .unwrap();
    let (cli_hmm, _) = cli("one", &["--singlemx", "--mx", "BLOSUM45"], &path);
    assert_eq!(cli_hmm, hmm_text(&api));
}

#[test]
fn hand_architecture_needs_reference_annotation() {
    let msa = Msa::from_rows("x", [("a", "ACDEFGHIKLMN"), ("b", "ACDEFGHIKLMN")]).unwrap();
    let mut options = BuildOptions::default();
    options.architecture = Architecture::Hand;
    let err = ModelBuilder::new(AlphabetType::Amino, options)
        .unwrap()
        .build(&msa)
        .unwrap_err();
    assert!(err.to_string().contains("RF line"), "{err}");
}

#[test]
fn singlemx_cli_only_uses_sequence_metadata_and_allows_hand_without_rf() {
    let path = scratch("hmmbuild_api_one_annotated.sto");
    std::fs::write(
        &path,
        "# STOCKHOLM 1.0\n#=GF ID model\n#=GF AC TEST1\n#=GF DE sample\n#=GF GA 20.0 10.0\nfirst ACDEFGHIKLMNPQRSTVWY\n//\n",
    )
    .unwrap();
    let (hmm, post) = cli("one_annotated", &["--amino", "--singlemx", "--hand"], &path);
    assert!(post.is_empty(), "{post}");
    assert!(hmm.contains("NAME  first\n"), "{hmm}");
    assert!(
        !hmm.lines().any(|line| ["ACC", "DESC", "GA"]
            .iter()
            .any(|prefix| line.starts_with(prefix))),
        "{hmm}"
    );

    let (renamed, _) = cli(
        "one_renamed",
        &["--amino", "--singlemx", "-n", "alias"],
        &path,
    );
    assert!(renamed.contains("NAME  alias\n"), "{renamed}");

    let msa = msa::read_stockholm(&path).unwrap().remove(0);
    let mut options = BuildOptions::default();
    options.single_sequence_matrix = Some(ScoreMatrixSource::Builtin("BLOSUM62".into()));
    let api = ModelBuilder::new(AlphabetType::Amino, options)
        .unwrap()
        .build(&msa)
        .unwrap();
    assert_eq!(api.acc.as_deref(), Some("TEST1"));
    assert_eq!(api.desc.as_deref(), Some("sample"));
    assert!(api.flags & hmmer_pure_rs::hmm::P7H_GA != 0);
}

#[test]
fn parallel_build_preserves_model_and_alignment_order() {
    let path = scratch("hmmbuild_api_multiple.sto");
    let input = (0..10).map(|i| format!(
        "# STOCKHOLM 1.0\n#=GF ID model{i}\nfirst ACDEFGHIKLMNPQRSTVWY\nsecond ACDEFGHIKLMNPQ-STVWY\n//\n"
    )).collect::<String>();
    std::fs::write(&path, input).unwrap();
    let serial = cli("multi_serial", &["--amino", "--cpu", "0"], &path);
    let parallel = cli("multi_parallel", &["--amino", "--cpu", "4"], &path);
    assert_eq!(parallel, serial);
    assert_eq!(
        parallel
            .0
            .lines()
            .filter(|line| line.starts_with("NAME"))
            .count(),
        10
    );
}

#[test]
fn no_weighting_preserves_previously_annotated_unit_weights() {
    let path = scratch("hmmbuild_api_weighted.sto");
    std::fs::write(&path, "# STOCKHOLM 1.0\n#=GF ID weighted_test\n#=GS first WT 0.25\n#=GS second WT 1.75\nfirst ACDEFGHIKLMNPQRSTVWY\nsecond ACDEFGHIKLMNPQRSTVWY\n//\n").unwrap();
    let (_, annotated) = cli("weighted", &["--amino", "--wnone"], &path);
    let weights: Vec<_> = annotated
        .lines()
        .filter(|line| line.starts_with("#=GS"))
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .collect();
    assert_eq!(
        weights,
        [
            vec!["#=GS", "first", "WT", "1.00"],
            vec!["#=GS", "second", "WT", "1.00"],
        ]
    );

    let unweighted = annotated
        .lines()
        .filter(|line| !line.starts_with("#=GS"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, unweighted + "\n").unwrap();
    let (_, no_annotation) = cli("unweighted", &["--amino", "--wnone"], &path);
    assert!(
        !no_annotation.lines().any(|line| line.starts_with("#=GS")),
        "{no_annotation}"
    );
}

#[test]
fn build_validates_cpu_environment_then_honors_the_explicit_override() {
    use std::process::Command;

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.sto");
    let model = dir.path().join("model.hmm");
    std::fs::write(&input, "# STOCKHOLM 1.0\n#=GF ID cpu_model\nfirst ACDEFGHIKLMNPQRSTVWY\nsecond ACDEFGHIKLMNPQ-STVWY\n//\n").unwrap();
    let run = |ncpu: &str, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg("hmmbuild")
            .env("HMMER_NCPU", ncpu)
            .args(flags)
            .arg(&model)
            .arg(&input)
            .output()
            .unwrap()
    };
    let env = run(" 3 ", &[]);
    assert!(env.status.success());
    assert!(String::from_utf8_lossy(&env.stdout).contains("# number of worker threads:         3"));
    let explicit = run("3", &["--cp", "0"]);
    assert!(explicit.status.success());
    assert!(
        String::from_utf8_lossy(&explicit.stdout).contains("# number of worker threads:         0")
    );
    let invalid = run("nope", &["--cpu", "0"]);
    assert_eq!(invalid.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&invalid.stdout).contains(
        "Failed to process environment:\nOption --cpu takes integer arg; got nope in env"
    ));
}
