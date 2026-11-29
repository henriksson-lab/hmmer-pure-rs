//! `ModelBuilder` builds exactly the models (and `-O` alignments) the
//! `hmmbuild` command writes, from files or alignments made in memory.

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
