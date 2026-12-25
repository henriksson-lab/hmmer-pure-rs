//! In-memory alignments: Msa::from_rows and write_msa.

use hmmer_pure_rs::msa::{self, Msa, MsaFormat};
use std::io::{BufReader, Cursor};

fn example() -> Msa {
    Msa::from_rows(
        "example",
        [("s1", "ACDEF-GH"), ("s2", "ACDQF-GH"), ("s3", "A-DEFWGH")],
    )
    .unwrap()
}

#[test]
fn from_rows_builds_a_valid_alignment() {
    let msa = example();
    assert_eq!((msa.name.as_str(), msa.nseq, msa.alen), ("example", 3, 8));
    assert_eq!(msa.sqname, ["s1", "s2", "s3"]);
    assert_eq!(msa.aseq[2], b"A-DEFWGH");
}

#[test]
fn from_rows_rejects_bad_input() {
    let empty: [(&str, &str); 0] = [];
    assert!(Msa::from_rows("x", empty).is_err());
    assert!(Msa::from_rows("x", [("a", "ACD"), ("b", "AC")]).is_err());
    assert!(Msa::from_rows("x", [("a", "")]).is_err());
}

#[test]
fn afa_round_trips_through_the_reader() {
    let msa = example();
    let mut out = Vec::new();
    msa::write_msa(&mut out, &msa, MsaFormat::Afa, true).unwrap();
    let back = msa::read_afa_from_reader(&mut Cursor::new(out), "example".to_string()).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].sqname, msa.sqname);
    assert_eq!(back[0].aseq, msa.aseq);
}

#[test]
fn stockholm_and_pfam_round_trip_through_the_reader() {
    let msa = example();
    for format in [MsaFormat::Stockholm, MsaFormat::Pfam] {
        let mut out = Vec::new();
        msa::write_msa(&mut out, &msa, format, true).unwrap();
        let back = msa::read_stockholm_from_reader(BufReader::new(Cursor::new(out))).unwrap();
        assert_eq!(back[0].sqname, msa.sqname, "{format:?}");
        assert_eq!(back[0].aseq, msa.aseq, "{format:?}");
    }
}

#[test]
fn a2m_follows_easel_case_rules_with_and_without_reference() {
    let mut msa = example();
    let mut out = Vec::new();
    // Without #=GC RF, Easel takes the consensus columns from the first row:
    // its gap in column 6 (the W column) makes that an insert column.
    msa::write_msa(&mut out, &msa, MsaFormat::A2m, true).unwrap();
    assert_eq!(
        String::from_utf8(out.clone()).unwrap(),
        ">s1\nACDEFGH\n>s2\nACDQFGH\n>s3\nA-DEFwGH\n"
    );
    // With RF, its '.' marks the insert column.
    msa.rf = Some(b"xxxxx.xx".to_vec());
    out.clear();
    msa::write_msa(&mut out, &msa, MsaFormat::A2m, true).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert_eq!(text, ">s1\nACDEFGH\n>s2\nACDQFGH\n>s3\nA-DEFwGH\n");
}

#[test]
fn format_names_parse_like_easel() {
    assert_eq!(
        MsaFormat::from_name("Stockholm"),
        Some(MsaFormat::Stockholm)
    );
    assert_eq!(MsaFormat::from_name("PHYLIPS"), Some(MsaFormat::Phylips));
    assert_eq!(MsaFormat::from_name("fasta"), None);
}
