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
