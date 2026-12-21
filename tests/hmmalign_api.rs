//! `align_sequences` gives exactly the alignment `hmmalign` writes.

mod common;

use std::ffi::OsStr;

use common::{read_seqs, root, run_cli, scratch};
use hmmer_pure_rs::align::{align_sequences, align_sequences_with_mapali, AlignOptions};
use hmmer_pure_rs::msa::{self, write_msa, MsaFormat};
use hmmer_pure_rs::{hmmfile, Sequence};

fn model() -> (hmmer_pure_rs::Hmm, std::path::PathBuf) {
    // A model with a checksum and map, so --mapali works.
    let path = scratch("hmmalign_api_globins4.hmm");
    run_cli(
        "hmmbuild",
        &[
            path.as_os_str(),
            root().join("hmmer/tutorial/globins4.sto").as_os_str(),
        ],
    );
    (hmmfile::read_first_hmm_file_auto(&path).unwrap(), path)
}

fn cli(opts: &[&str], hmm: &std::path::Path) -> String {
    let mut args: Vec<&OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    let seqs = root().join("hmmer/tutorial/globins45.fa");
    args.extend([hmm.as_os_str(), seqs.as_os_str()]);
    run_cli("hmmalign", &args)
}

fn written(msa: &msa::Msa, format: MsaFormat) -> String {
    let mut out = Vec::new();
    write_msa(&mut out, msa, format, true).unwrap();
    String::from_utf8(out).unwrap()
}

fn targets(hmm: &hmmer_pure_rs::Hmm) -> Vec<Sequence> {
    read_seqs(
        &root().join("hmmer/tutorial/globins45.fa"),
        &hmmer_pure_rs::Alphabet::new(hmm.abc_type).unwrap(),
    )
}

#[test]
fn every_output_format_matches_cli() {
    let (hmm, path) = model();
    let msa = align_sequences(&hmm, &targets(&hmm), &AlignOptions::default()).unwrap();
    assert!(msa.rf.is_some() && msa.pp_cons.is_some());
    for (name, format) in [
        ("stockholm", MsaFormat::Stockholm),
        ("pfam", MsaFormat::Pfam),
        ("a2m", MsaFormat::A2m),
        ("psiblast", MsaFormat::Psiblast),
        ("afa", MsaFormat::Afa),
        ("clustal", MsaFormat::Clustal),
        ("selex", MsaFormat::Selex),
        ("phylip", MsaFormat::Phylip),
    ] {
        assert_eq!(
            cli(&["--outformat", name], &path),
            written(&msa, format),
            "{name}"
        );
    }
}

#[test]
fn trim_and_mapali_match_cli() {
    let (hmm, path) = model();
    let mut options = AlignOptions::default();
    options.trim = true;
    let trimmed = align_sequences(&hmm, &targets(&hmm), &options).unwrap();
    assert_eq!(
        cli(&["--trim"], &path),
        written(&trimmed, MsaFormat::Stockholm)
    );

    let source = root().join("hmmer/tutorial/globins4.sto");
    let mapped = msa::read_stockholm(&source).unwrap().remove(0);
    let merged =
        align_sequences_with_mapali(&hmm, &targets(&hmm), &mapped, &AlignOptions::default())
            .unwrap();
    assert_eq!(merged.nseq, mapped.nseq + 45);
    let mapali = source.to_str().unwrap();
    assert_eq!(
        cli(&["--mapali", mapali], &path),
        written(&merged, MsaFormat::Stockholm)
    );
}

#[test]
fn mapali_keeps_fragment_flanks_and_preserves_consensus_columns_when_trimmed() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("mapped.sto");
    let query = dir.path().join("query.fa");
    let model = dir.path().join("mapped.hmm");
    let c = root().join("hmmer/src/hmmalign");

    let fragments = concat!(
        "# STOCKHOLM 1.0\n#=GF ID frag\n",
        "full     TTACDEFGHIKLMNPQRSTVWYWW\n",
        "fragment ~~~~DEFGHIKLMNPQRSTV~~~~\n",
        "#=GC RF  ..xxxxxxxxxxxxxxxxxxxx..\n//\n",
    );
    let boundary = concat!(
        "# STOCKHOLM 1.0\n#=GF ID boundary\n",
        "first -ACDEFGHIKLMNPQRSTVWY-\n",
        "second -ACDEFGHIKLMNPQRSTVWY-\n",
        "#=GC RF xxxxxxxxxxxxxxxxxxxxxx\n//\n",
    );
    let residues = ">new\nACDEFGHIKLMNPQRSTVWY\n";
    for (stockholm, fasta, trim, row) in [
        (
            fragments,
            residues,
            false,
            "fragment ~~~~DEFGHIKLMNPQRSTV~~~~",
        ),
        (fragments, residues, true, "fragment ~~DEFGHIKLMNPQRSTV~~"),
        (boundary, ">empty\n", true, "first -ACDEFGHIKLMNPQRSTVWY-"),
    ] {
        std::fs::write(&input, stockholm).unwrap();
        std::fs::write(&query, fasta).unwrap();
        run_cli(
            "hmmbuild",
            &[
                "--amino".as_ref(),
                "--hand".as_ref(),
                "--cpu".as_ref(),
                "0".as_ref(),
                model.as_os_str(),
                input.as_os_str(),
            ],
        );
        let mut args = Vec::<&OsStr>::new();
        if trim {
            args.push("--trim".as_ref());
        }
        args.extend([
            "--mapali".as_ref(),
            input.as_os_str(),
            model.as_os_str(),
            query.as_os_str(),
        ]);
        let output = run_cli("hmmalign", &args);
        assert!(output.lines().any(|line| {
            line.split_ascii_whitespace()
                .eq(row.split_ascii_whitespace())
        }));
        if c.is_file() {
            let expected = std::process::Command::new(&c).args(&args).output().unwrap();
            assert!(expected.status.success(), "{:?}", expected.stderr);
            assert_eq!(output.as_bytes(), expected.stdout);
        }
    }
}

#[test]
fn mapali_rejects_a_different_alignment() {
    let (hmm, _) = model();
    let other = msa::read_stockholm(&root().join("hmmer/tutorial/fn3.sto"))
        .unwrap()
        .remove(0);
    let err = align_sequences_with_mapali(&hmm, &targets(&hmm), &other, &AlignOptions::default())
        .unwrap_err();
    assert!(err.to_string().contains("checksum"), "{err}");
}
