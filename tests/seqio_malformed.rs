//! Malformed sequence and alignment input must give an `Err`, never a panic.

use hmmer_pure_rs::alphabet::Alphabet;
use hmmer_pure_rs::msa::{self, FullStockholm, Msa, MsaFormat, WriteRow};
use hmmer_pure_rs::sequence::SeqFile;
use hmmer_pure_rs::Sequence;
use std::io::BufReader;

fn read_all(text: &[u8], abc: Alphabet) -> Vec<Sequence> {
    let mut file = SeqFile::from_bytes(text, abc);
    let mut sq = Sequence::new();
    let mut out = Vec::new();
    while let Ok(true) = file.read(&mut sq) {
        out.push(sq.clone());
    }
    out
}

#[test]
fn uniprot_short_or_multibyte_ac_line_does_not_panic() {
    // "AC x" is shorter than the 5-byte prefix C skips; "AC  é" puts byte 5
    // inside a two-byte character.
    for ac in ["AC x", "AC  \u{e9}xyz;"] {
        let text = format!("ID   TEST\n{ac}\nSQ   SEQUENCE\n     ACDEF\n//\n");
        let seqs = read_all(text.as_bytes(), Alphabet::amino());
        assert_eq!(seqs.len(), 1, "{ac}");
        assert_eq!(seqs[0].n, 5);
    }
}

fn full(text: &str) -> hmmer_pure_rs::errors::HmmerResult<Vec<FullStockholm>> {
    msa::read_stockholm_full_from_reader(BufReader::new(text.as_bytes()))
}

#[test]
fn full_stockholm_rejects_ragged_rows_and_annotation() {
    let cases = [
        // rows of differing length
        "# STOCKHOLM 1.0\ns1 ACDEF\ns2 ACD\n//\n",
        // #=GC shorter than the alignment
        "# STOCKHOLM 1.0\ns1 ACDEF\ns2 ACDEF\n#=GC RF xx\n//\n",
        // other #=GC tag longer than the alignment
        "# STOCKHOLM 1.0\ns1 ACDEF\n#=GC foo xxxxxxx\n//\n",
        // #=GR shorter than the alignment
        "# STOCKHOLM 1.0\ns1 ACDEF\n#=GR s1 PP 99\n//\n",
        // #=GR other tag
        "# STOCKHOLM 1.0\ns1 ACDEF\n#=GR s1 xx 9\n//\n",
        // #=GS for a sequence that never gets a row
        "# STOCKHOLM 1.0\n#=GS ghost DE nothing\ns1 ACDEF\n//\n",
        // duplicate name: the second line extends the first row
        "# STOCKHOLM 1.0\ns1 ACDEF\ns2 ACDEF\ns1 ACDEF\n//\n",
    ];
    for text in cases {
        assert!(full(text).is_err(), "accepted: {text:?}");
    }
    // A well-formed alignment with annotation still parses and writes.
    let ok = "# STOCKHOLM 1.0\ns1 ACDEF\n#=GR s1 PP 99999\ns2 AC-EF\n#=GC RF xxxxx\n//\n";
    let msas = full(ok).unwrap();
    let mut out = Vec::new();
    msa::write_stockholm_full(&mut out, &msas[0], 200, None).unwrap();
}

#[test]
fn write_stockholm_full_rejects_bad_shape_and_zero_cpl() {
    let ok = "# STOCKHOLM 1.0\ns1 ACDEF\ns2 AC-EF\n//\n";
    let mut msa = full(ok).unwrap().remove(0);
    let mut out = Vec::new();
    assert!(msa::write_stockholm_full(&mut out, &msa, 0, None).is_err());
    assert!(out.is_empty());

    msa.aseq[1].pop();
    assert!(msa::write_stockholm_full(&mut out, &msa, 200, None).is_err());
    msa.aseq[1].push(b'F');
    msa.rf = Some(b"xx".to_vec());
    assert!(msa::write_stockholm_full(&mut out, &msa, 200, None).is_err());
    msa.rf = None;
    msa.wgt.pop();
    assert!(msa::write_stockholm_full(&mut out, &msa, 200, None).is_err());
    assert!(out.is_empty());
}

#[test]
fn text_msa_writers_reject_ragged_rows() {
    let rows = [
        WriteRow {
            name: "a",
            acc: None,
            desc: None,
            aseq: "ACDEFGHIK",
        },
        WriteRow {
            name: "b",
            acc: None,
            desc: None,
            aseq: "ACD",
        },
    ];
    let mut out = Vec::new();
    assert!(msa::write_clustal(&mut out, &rows, false, "x").is_err());
    assert!(msa::write_psiblast(&mut out, &rows, None).is_err());
    assert!(msa::write_selex(&mut out, &rows, None).is_err());
    assert!(msa::write_phylip(&mut out, &rows, false).is_err());
    assert!(msa::write_phylip(&mut out, &rows, true).is_err());
    assert!(out.is_empty());

    // A short #=RF line in SELEX output is written as far as it goes.
    let rows = [WriteRow {
        name: "a",
        acc: None,
        desc: None,
        aseq: &"A".repeat(130),
    }];
    msa::write_selex(&mut out, &rows, Some("xx")).unwrap();
}

#[test]
fn write_msa_with_more_names_than_rows_does_not_panic() {
    let mut msa = Msa::from_rows("x", [("s1", "ACDEF")]).unwrap();
    msa.sqname.push("extra".into());
    for format in [MsaFormat::Afa, MsaFormat::Clustal, MsaFormat::Selex] {
        let mut out = Vec::new();
        let _ = msa::write_msa(&mut out, &msa, format, true);
    }
}

#[test]
fn phylip_header_with_huge_sequence_count_is_an_error() {
    for text in [
        " 4000000000000000000 10\ns1 ACDEFGHIKL\n",
        " 18446744073709551615 10\ns1 ACDEFGHIKL\n",
    ] {
        let mut r = text.as_bytes();
        assert!(msa::read_phylip_from_reader(&mut r, "x".into()).is_err());
        let mut r = text.as_bytes();
        assert!(msa::read_phylips_from_reader(&mut r, "x".into()).is_err());
    }
}

#[test]
fn validate_digitizable_rejects_whitespace_and_bad_shape() {
    let abc = Alphabet::amino();
    // `digitize` drops ignored symbols, which would leave a short row.
    let msa = Msa::from_rows("x", [("s1", "AC EF"), ("s2", "ACDEF")]).unwrap();
    assert!(msa.validate_digitizable(&abc).is_err());

    let good = Msa::from_rows("x", [("s1", "AC-EF"), ("s2", "ACDEF")]).unwrap();
    good.validate_digitizable(&abc).unwrap();

    let mut m = good.clone();
    m.aseq[0].pop();
    assert!(m.validate_digitizable(&abc).is_err());
    let mut m = good.clone();
    m.nseq = 3;
    assert!(m.validate_digitizable(&abc).is_err());
    let mut m = good.clone();
    m.rf = Some(b"xx".to_vec());
    assert!(m.validate_digitizable(&abc).is_err());
    let mut m = good.clone();
    m.weights = Some(vec![1.0]);
    assert!(m.validate_digitizable(&abc).is_err());
    let mut m = good;
    m.pp[1] = Some(b"9".to_vec());
    assert!(m.validate_digitizable(&abc).is_err());
}

#[test]
fn textize_and_revcomp_tolerate_short_buffers() {
    let abc = Alphabet::dna();
    let dsq = abc.digitize(b"ACGT");
    assert_eq!(abc.textize(&dsq, 4), "ACGT");
    assert_eq!(abc.textize(&dsq, 100), "ACGT?");
    assert_eq!(abc.textize(&[], 3), "");

    let mut short = dsq.clone();
    assert!(abc.revcomp(&mut short, 100).is_err());
    assert_eq!(short, dsq);
    let mut bad = vec![255u8, 0, 200, 1, 255];
    assert!(abc.revcomp(&mut bad, 3).is_err());
    assert_eq!(bad, vec![255u8, 0, 200, 1, 255]);
}
