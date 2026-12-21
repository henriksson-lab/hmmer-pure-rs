//! The `mask` API computes the same columns and masks as `alimask`.

mod common;

use common::{root, run_cli, scratch};
use hmmer_pure_rs::mask::{self, ModelColumnOptions};
use hmmer_pure_rs::msa;

fn fn3() -> msa::Msa {
    msa::read_stockholm(&root().join("hmmer/tutorial/fn3.sto"))
        .unwrap()
        .remove(0)
}

#[test]
fn converted_alignment_outputs_match_easel() {
    let c = root().join("hmmer/src/alimask");
    if !c.is_file() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("input.sto");
    let expected = dir.path().join("c.aln");
    let actual = dir.path().join("rust.aln");
    std::fs::write(
        &source,
        "# STOCKHOLM 1.0\n#=GS first DE test sequence\nfirst ...aCdEFgh\n#=GR first SS ...HHHH...\nsecond ---ACDE---\n#=GR second SA ...0123...\n#=GC SS_cons ...HHHH...\n#=GC RF ...xx.xxxx\n//\n",
    )
    .unwrap();
    for mode in ["--alirange", "--modelrange"] {
        for format in [
            "Stockholm",
            "Pfam",
            "AFA",
            "A2M",
            "Clustal",
            "Clustallike",
            "SELEX",
            "PSIBLAST",
            "PHYLIP",
            "PHYLIPS",
        ] {
            let args = ["--amino", mode, "1-3", "--outformat", format];
            let ref_run = std::process::Command::new(&c)
                .args(args)
                .args([&source, &expected])
                .output()
                .unwrap();
            assert!(
                ref_run.status.success(),
                "{mode} {format}: {:?}",
                ref_run.stderr
            );
            let run = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
                .arg("alimask")
                .args(args)
                .args([&source, &actual])
                .output()
                .unwrap();
            assert!(run.status.success(), "{mode} {format}: {:?}", run.stderr);
            assert_eq!(
                std::fs::read_to_string(&actual).unwrap(),
                std::fs::read_to_string(&expected).unwrap(),
                "{mode} {format}"
            );
            if format == "SELEX" {
                let c_roundtrip = dir.path().join("c-roundtrip.sto");
                let rust_roundtrip = dir.path().join("rust-roundtrip.sto");
                let args = ["--amino", "--informat", "selex", "--alirange", "2-4"];
                let reference = std::process::Command::new(&c)
                    .args(args)
                    .args([&expected, &c_roundtrip])
                    .output()
                    .unwrap();
                assert!(reference.status.success(), "{:?}", reference.stderr);
                let run = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
                    .arg("alimask")
                    .args(args)
                    .args([&expected, &rust_roundtrip])
                    .output()
                    .unwrap();
                assert!(run.status.success(), "{:?}", run.stderr);
                assert_eq!(
                    std::fs::read_to_string(&rust_roundtrip).unwrap(),
                    std::fs::read_to_string(&c_roundtrip).unwrap(),
                    "SELEX input to Stockholm output"
                );
            }
        }
    }
}

#[test]
fn model_to_alignment_map_matches_cli() {
    let msa = fn3();
    let alphabet = msa.guess_alphabet().unwrap();
    let columns = mask::model_columns(&msa, alphabet, &ModelColumnOptions::default()).unwrap();
    let ranges = [(1, 10), (20, 30), (80, 85)];
    let mut expected = String::from("model coordinates     alignment coordinates\n");
    for (a, b) in mask::model_ranges_to_alignment(&ranges, &columns)
        .unwrap()
        .iter()
        .zip(ranges)
    {
        expected.push_str(&format!("{:8}..{:<8} -> {:8}..{:<8}\n", b.0, b.1, a.0, a.1));
    }
    let stdout = run_cli(
        "alimask",
        &[
            "--model2ali".as_ref(),
            "1-10,20-30,80-85".as_ref(),
            root().join("hmmer/tutorial/fn3.sto").as_os_str(),
        ],
    );
    let table = &stdout[stdout.find("model coordinates").unwrap()..];
    assert_eq!(table, expected);
}

#[test]
fn model_range_mask_matches_cli() {
    let msa = fn3();
    let alphabet = msa.guess_alphabet().unwrap();
    let columns = mask::model_columns(&msa, alphabet, &ModelColumnOptions::default()).unwrap();
    let ali = mask::model_ranges_to_alignment(&[(5, 15)], &columns).unwrap();
    let expected = mask::range_mask(msa.alen, &ali, None).unwrap();

    let out = scratch("alimask_api_fn3.sto");
    run_cli(
        "alimask",
        &[
            "--modelrange".as_ref(),
            "5-15".as_ref(),
            root().join("hmmer/tutorial/fn3.sto").as_os_str(),
            out.as_os_str(),
        ],
    );
    let masked = msa::read_stockholm(&out).unwrap().remove(0);
    assert_eq!(masked.mm.as_deref(), Some(expected.as_slice()));
}

#[test]
fn ranges_are_checked() {
    assert!(mask::range_mask(10, &[(0, 3)], None).is_err());
    assert!(mask::range_mask(10, &[(3, 11)], None).is_err());
    assert!(mask::model_ranges_to_alignment(&[(1, 5)], &[2, 3, 4]).is_err());
}
