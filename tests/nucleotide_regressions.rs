//! nhmmer behaviours that once differed from C, checked against the bundled
//! C binaries on a generated target: random DNA with emitted MADE1 copies on
//! both strands, so there are strong, weak and overlapping hits.

mod common;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::{root, scratch};
use hmmer_pure_rs::bg::Bg;
use hmmer_pure_rs::fm_build::{build_fm_database, FmBuildOptions};
use hmmer_pure_rs::{hmmfile, Alphabet, FmDatabase, NucleotideSearchOptions, NucleotideSearcher};

fn made1_path() -> PathBuf {
    root().join("hmmer/tutorial/MADE1.hmm")
}

/// Run a program; return (exit success, stdout).
fn run(program: &Path, args: &[&OsStr]) -> (bool, String) {
    let out = Command::new(program).args(args).output().unwrap();
    (out.status.success(), String::from_utf8(out.stdout).unwrap())
}

fn run_c(prog: &str, args: &[&OsStr]) -> String {
    let (ok, out) = run(&root().join("hmmer/src").join(prog), args);
    assert!(ok, "C {prog} failed");
    out
}

fn run_rust(prog: &str, args: &[&OsStr]) -> String {
    let mut all: Vec<&OsStr> = vec![prog.as_ref()];
    all.extend_from_slice(args);
    let (ok, out) = run(Path::new(env!("CARGO_BIN_EXE_hmmer")), &all);
    assert!(ok, "hmmer {prog} failed");
    out
}

/// Drop the lines that name files, times and versions.
fn comparable(report: &str) -> String {
    report
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("Elapsed") && !l.contains("time:"))
        .map(|l| format!("{l}\n"))
        .collect()
}

/// A deterministic target: 60 random 3000-base sequences, each carrying up
/// to four MADE1 sequences emitted by C hmmemit, half reverse-complemented.
fn target(dir: &Path) -> PathBuf {
    let path = dir.join("target.fa");
    if path.exists() {
        return path;
    }
    let emitted = run_c(
        "hmmemit",
        &[
            "-N".as_ref(),
            "40".as_ref(),
            "--seed".as_ref(),
            "1".as_ref(),
            made1_path().as_os_str(),
        ],
    );
    let copies: Vec<String> = emitted
        .split('>')
        .filter(|r| !r.is_empty())
        .map(|r| r.lines().skip(1).collect::<String>())
        .collect();
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % bound as u64) as usize
    };
    let mut fasta = String::new();
    for i in 0..60 {
        let mut seq: Vec<u8> = (0..3000).map(|_| b"ACGT"[next(4)]).collect();
        for _ in 0..next(5) {
            let mut copy = copies[next(copies.len())].as_bytes().to_vec();
            if next(2) == 1 {
                copy = copy
                    .iter()
                    .rev()
                    .map(|&b| match b {
                        b'A' => b'T',
                        b'C' => b'G',
                        b'G' => b'C',
                        b'T' => b'A',
                        _ => b'N',
                    })
                    .collect();
            }
            let at = next(seq.len() - copy.len());
            seq[at..at + copy.len()].copy_from_slice(&copy);
        }
        fasta.push_str(&format!(">seq{i} desc {i}\n"));
        for line in seq.chunks(60) {
            fasta.push_str(std::str::from_utf8(line).unwrap());
            fasta.push('\n');
        }
    }
    // Tests run in parallel: publish the file atomically.
    let tmp = dir.join(format!("target.fa.{:?}", std::thread::current().id()));
    std::fs::write(&tmp, fasta).unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    path
}

fn work_dir(tag: &str) -> PathBuf {
    let dir = scratch(&format!("nucleotide_regressions_{tag}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn assert_same_as_c(tag: &str, opts: &[&str], target: &Path) {
    let dir = work_dir(tag);
    let table = |who: &str| dir.join(format!("{who}.tbl"));
    let args = |who: &str| -> Vec<std::ffi::OsString> {
        let mut args: Vec<std::ffi::OsString> = ["--cpu", "1"].iter().map(Into::into).collect();
        args.extend(opts.iter().map(Into::into));
        args.push("--tblout".into());
        args.push(table(who).into());
        args.push(made1_path().into());
        args.push(target.into());
        args
    };
    let c_args = args("c");
    let r_args = args("rust");
    let c = run_c(
        "nhmmer",
        &c_args.iter().map(|a| a.as_os_str()).collect::<Vec<_>>(),
    );
    let rust = run_rust(
        "nhmmer",
        &r_args.iter().map(|a| a.as_os_str()).collect::<Vec<_>>(),
    );
    assert_eq!(comparable(&rust), comparable(&c), "{tag}: report");
    let c_table = std::fs::read_to_string(table("c")).unwrap();
    let r_table = std::fs::read_to_string(table("rust")).unwrap();
    assert_eq!(comparable(&r_table), comparable(&c_table), "{tag}: table");
}

/// The thresholds of long-target hits apply to the hit and are copied to its
/// one domain (p7_tophits_Threshold); the hidden domain thresholds must not
/// mark included hits `?` or hide their alignments.
#[test]
fn report_and_inclusion_thresholds_match_c() {
    let target = target(&work_dir("data"));
    assert_same_as_c("evalue", &["-E", "100", "--incE", "1"], &target);
    assert_same_as_c("bits", &["-T", "5", "--incT", "10"], &target);
}

/// `--acc` shows the model accession on alignment lines.
#[test]
fn accessions_on_alignment_lines_match_c() {
    let target = target(&work_dir("data"));
    assert_same_as_c("acc", &["--acc"], &target);
}

/// FM-index searches keep C's window order (one list per block, both
/// strands), so hits and every pipeline statistic match C.
#[test]
fn fm_index_search_matches_c_including_statistics() {
    let dir = work_dir("fm");
    let target = target(&work_dir("data"));
    let db = dir.join("target.fm");
    run_c("makehmmerdb", &[target.as_os_str(), db.as_os_str()]);
    assert_same_as_c("fm_both", &[], &db);
    assert_same_as_c("fm_crick", &["--crick"], &db);
    assert_same_as_c("fm_watson", &["--watson"], &db);
}

/// `--aliscoresout` uses C's mixed float/double arithmetic.
#[test]
fn aliscores_match_c() {
    let dir = work_dir("aliscores");
    let target = target(&work_dir("data"));
    let out = |who: &str| dir.join(format!("{who}.alis"));
    let model = made1_path();
    for (who, path) in [("c", out("c")), ("rust", out("rust"))] {
        let args: [&OsStr; 6] = [
            "--cpu".as_ref(),
            "1".as_ref(),
            "--aliscoresout".as_ref(),
            path.as_os_str(),
            model.as_os_str(),
            target.as_os_str(),
        ];
        if who == "c" {
            run_c("nhmmer", &args);
        } else {
            run_rust("nhmmer", &args);
        }
    }
    let c = std::fs::read_to_string(out("c")).unwrap();
    assert!(!c.is_empty());
    assert_eq!(std::fs::read_to_string(out("rust")).unwrap(), c);
}

/// C crashes on a `makehmmerdb --fwd_only` database; refuse it clearly
/// instead of reporting no hits.
#[test]
fn forward_only_fm_database_is_an_error() {
    let fasta = std::fs::read(root().join("hmmer/tutorial/dna_target.fa")).unwrap();
    let mut options = FmBuildOptions::default();
    options.forward_only = true;
    let db = FmDatabase::from_bytes(&build_fm_database(&fasta, &options).unwrap()).unwrap();
    let hmm = hmmfile::read_first_hmm_file_auto(&made1_path()).unwrap();
    let err = NucleotideSearcher::new(&hmm)
        .unwrap()
        .search_fm(&db)
        .unwrap_err();
    assert!(err.to_string().contains("--fwd_only"), "{err}");

    let path = work_dir("fwd_only").join("fwd.fm");
    std::fs::write(&path, build_fm_database(&fasta, &options).unwrap()).unwrap();
    let (ok, _) = run(
        Path::new(env!("CARGO_BIN_EXE_hmmer")),
        &[
            "nhmmer".as_ref(),
            made1_path().as_os_str(),
            path.as_os_str(),
        ],
    );
    assert!(!ok);
}

#[test]
fn invalid_background_and_huge_thread_counts() {
    let hmm = hmmfile::read_first_hmm_file_auto(&made1_path()).unwrap();
    let mut bg = Bg::new(&Alphabet::dna());
    bg.f[1] = f32::NAN;
    let mut options = NucleotideSearchOptions::default();
    options.background = Some(bg);
    assert!(NucleotideSearcher::with_options(&hmm, options).is_err());

    let mut options = NucleotideSearchOptions::default();
    options.threads = usize::MAX;
    let searcher = NucleotideSearcher::with_options(&hmm, options).unwrap();
    let db = FmDatabase::from_bytes(
        &build_fm_database(
            &std::fs::read(root().join("hmmer/tutorial/dna_target.fa")).unwrap(),
            &FmBuildOptions::default(),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(searcher.search_fm(&db).unwrap().reported_hits().count() > 0);
}
