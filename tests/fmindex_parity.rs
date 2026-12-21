//! makehmmerdb and nhmmer on FM-index databases, compared byte for byte
//! with the C programs built in hmmer/.

use std::path::Path;
use std::process::Command;

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

fn c_prog(name: &str) -> String {
    format!("{}/hmmer/src/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn run(prog: &str, args: &[&str]) -> Vec<u8> {
    let out = Command::new(prog).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{prog} {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// Report lines without timings and without the output file names.
fn comparable(report: &[u8]) -> String {
    String::from_utf8_lossy(report)
        .lines()
        .filter(|l| {
            !(l.starts_with("# CPU time")
                || l.starts_with("# Mc/sec")
                || l.contains("Elapsed")
                || l.starts_with("# hits tabular output")
                || l.starts_with("run time"))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn table_rows(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Four copies of the tutorial DNA target (1.32 Mb) with 1 Mb blocks, so one
/// copy is split across two index blocks: hits in its second half need C's
/// target_start offset, whole-sequence length and target id, and the
/// database size is C's `char_count`, not a sum over block segments.
#[test]
fn nhmmer_on_a_multi_block_fm_index_matches_c() {
    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string("hmmer/tutorial/dna_target.fa").unwrap();
    let body: String = text.lines().skip(1).map(|l| format!("{l}\n")).collect();
    let fasta = dir.path().join("copies.fa");
    let mut all = String::new();
    for i in 0..4 {
        all.push_str(&format!(">copy{i} copy number {i}\n{body}"));
    }
    std::fs::write(&fasta, all).unwrap();
    let fasta = fasta.to_str().unwrap();

    let c_db = dir.path().join("c.fmdb");
    let r_db = dir.path().join("r.fmdb");
    let c_out = run(
        &c_prog("makehmmerdb"),
        &["--block_size", "1", fasta, c_db.to_str().unwrap()],
    );
    let r_out = run(
        hmmer(),
        &[
            "makehmmerdb",
            "--block_size",
            "1",
            fasta,
            r_db.to_str().unwrap(),
        ],
    );
    assert_eq!(
        std::fs::read(&c_db).unwrap(),
        std::fs::read(&r_db).unwrap(),
        "makehmmerdb databases differ"
    );
    assert_eq!(
        comparable(&c_out).replace("c.fmdb", "DB"),
        comparable(&r_out).replace("r.fmdb", "DB")
    );

    for opts in [
        &[][..],
        &["--watson"],
        &["--crick"],
        &["-Z", "5"],
        &["-Z", "5", "--watson"],
    ] {
        let c_tbl = dir.path().join("c.tbl");
        let r_tbl = dir.path().join("r.tbl");
        let mut c_args = vec!["--cpu", "1", "--tblout", c_tbl.to_str().unwrap()];
        c_args.extend_from_slice(opts);
        c_args.extend(["hmmer/tutorial/MADE1.hmm", c_db.to_str().unwrap()]);
        let mut r_args = vec!["nhmmer", "--cpu", "1", "--tblout", r_tbl.to_str().unwrap()];
        r_args.extend_from_slice(opts);
        r_args.extend(["hmmer/tutorial/MADE1.hmm", c_db.to_str().unwrap()]);

        let c_report = run(&c_prog("nhmmer"), &c_args);
        let r_report = run(hmmer(), &r_args);
        let c_rows = table_rows(&c_tbl);
        assert!(c_rows.contains("copy3"), "no hit in the split copy");
        assert_eq!(c_rows, table_rows(&r_tbl), "tblout differs with {opts:?}");
        assert_eq!(
            comparable(&c_report),
            comparable(&r_report),
            "report differs with {opts:?}"
        );
    }
}
