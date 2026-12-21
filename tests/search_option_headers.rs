//! The option-annotation header of the search programs (C's static
//! `output_header()` in hmmsearch.c, phmmer.c, jackhmmer.c, hmmscan.c,
//! nhmmer.c and nhmmscan.c) must match C byte for byte: same lines, same
//! order, same number formatting, and a line only when C's `esl_opt_IsUsed`
//! is true (an option given at its default value string prints nothing).
//!
//! Each case runs the C binary and the Rust binary with the same arguments,
//! each in its own scratch directory so that relative output-file names print
//! identically, and compares the block from `# query` to the closing rule.

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn tutorial(name: &str) -> String {
    root()
        .join("hmmer/tutorial")
        .join(name)
        .display()
        .to_string()
}

fn c_binary(program: &str) -> PathBuf {
    root().join("hmmer/src").join(program)
}

/// The C reference binaries are git-ignored; skip when they are absent.
fn have_c(program: &str) -> bool {
    let present = c_binary(program).exists();
    if !present {
        eprintln!("skipping: C {program} not built");
    }
    present
}

/// The header block: from the first `# query` line through the next rule.
fn header_block(text: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in text.lines() {
        if !inside && line.starts_with("# query") {
            inside = true;
        }
        if inside {
            out.push_str(line);
            out.push('\n');
            if line.starts_with("# - - -") {
                return out;
            }
        }
    }
    panic!("no option header in output:\n{text}");
}

/// Runs one implementation in a fresh directory and returns its header
/// block, read from the `-o` file when one is given.
fn run_header(rust: bool, program: &str, args: &[&str], env: &[(&str, &str)]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = if rust {
        let mut c = Command::new(env!("CARGO_BIN_EXE_hmmer"));
        c.arg(program);
        c
    } else {
        Command::new(c_binary(program))
    };
    cmd.args(args)
        .current_dir(dir.path())
        .env_remove("HMMER_NCPU");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let output = cmd.output().unwrap();
    let which = if rust { "Rust" } else { "C" };
    assert!(
        output.status.success(),
        "{which} {program} {args:?} failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = match args.iter().position(|a| *a == "-o") {
        Some(i) => std::fs::read_to_string(dir.path().join(args[i + 1])).unwrap(),
        None => String::from_utf8(output.stdout).unwrap(),
    };
    header_block(&text)
}

fn check_env(program: &str, args: &[&str], env: &[(&str, &str)]) -> String {
    let c = run_header(false, program, args, env);
    let rust = run_header(true, program, args, env);
    assert_eq!(rust, c, "{program} {args:?} header differs from C");
    c
}

fn check(program: &str, args: &[&str]) -> String {
    check_env(program, args, &[])
}

/// Option lines only (without the query/target lines and the closing rule).
fn option_lines(header: &str) -> Vec<&str> {
    let lines: Vec<&str> = header.lines().collect();
    lines[2..lines.len() - 1].to_vec()
}

#[test]
fn hmmsearch_header_matches_c() {
    if !have_c("hmmsearch") {
        return;
    }
    let hmm = tutorial("fn3.hmm");
    let db = tutorial("globins45.fa");
    let h = check(
        "hmmsearch",
        &[
            "-o",
            "out.txt",
            "-A",
            "ali.sto",
            "--tblout",
            "t.tbl",
            "--domtblout",
            "d.tbl",
            "--pfamtblout",
            "p.tbl",
            "--acc",
            "--noali",
            "--notextw",
            "-E",
            "5",
            "--domE",
            "2.5e-3",
            "--incE",
            "0.5",
            "--incdomE",
            "1e-10",
            "--F1",
            "0.05",
            "--F2",
            "2e-3",
            "--F3",
            "1e-4",
            "--nobias",
            "--nonull2",
            "-Z",
            "1234.6",
            "--domZ",
            "77",
            "--seed",
            "7",
            "--tformat",
            "fasta",
            "--cpu",
            "1",
            &hmm,
            &db,
        ],
    );
    // -A follows -o, and --tformat/--cpu come last, as in C.
    let lines = option_lines(&h);
    assert!(lines[0].starts_with("# output directed to file:"), "{h}");
    assert!(
        lines[1].starts_with("# MSA of all hits saved to file:"),
        "{h}"
    );
    assert!(lines[lines.len() - 1].starts_with("# number of worker threads:"));
    check(
        "hmmsearch",
        &[
            "-T",
            "-3.5",
            "--domT",
            "0",
            "--incT",
            "12.25",
            "--incdomT",
            "100",
            "--textw",
            "150",
            "--max",
            "--seed",
            "0",
            &hmm,
            &db,
        ],
    );
    for cut in ["--cut_ga", "--cut_nc", "--cut_tc"] {
        check("hmmsearch", &[cut, &hmm, &db]);
    }
    // Options at their default strings print nothing; other spellings of the
    // default value do.
    let h = check(
        "hmmsearch",
        &[
            "-E",
            "10.0",
            "--domE",
            "10.0",
            "--incE",
            "0.01",
            "--incdomE",
            "0.01",
            "--textw",
            "120",
            "--F1",
            "0.02",
            "--F2",
            "1e-3",
            "--F3",
            "1e-5",
            "--seed",
            "42",
            "--cpu",
            "2",
            &hmm,
            &db,
        ],
    );
    assert!(option_lines(&h).is_empty(), "{h}");
    let h = check("hmmsearch", &["-E", "10", "--F2", "0.001", &hmm, &db]);
    assert_eq!(option_lines(&h).len(), 2, "{h}");
    // `--opt=value` and HMMER_NCPU count as given.
    check("hmmsearch", &["--incE=0.2", "--tblout=x.tbl", &hmm, &db]);
    check_env("hmmsearch", &[&hmm, &db], &[("HMMER_NCPU", "3")]);
    check_env("hmmsearch", &[&hmm, &db], &[("HMMER_NCPU", "2")]);
    let h = check_env(
        "hmmsearch",
        &["--cp", "0", &hmm, &db],
        &[("HMMER_NCPU", "3")],
    );
    assert!(h.contains("# number of worker threads:        0"));
}

#[test]
fn phmmer_header_matches_c() {
    if !have_c("phmmer") {
        return;
    }
    let q = tutorial("HBB_HUMAN");
    let db = tutorial("globins45.fa");
    let h = check(
        "phmmer",
        &[
            "-o",
            "out.txt",
            "-A",
            "ali.sto",
            "--tblout",
            "t.tbl",
            "--domtblout",
            "d.tbl",
            "--pfamtblout",
            "p.tbl",
            "--acc",
            "--noali",
            "--notextw",
            "--popen",
            "0.1",
            "--pextend",
            "0.5",
            "--mx",
            "BLOSUM45",
            "-E",
            "5",
            "--domE",
            "2",
            "--incE",
            "0.5",
            "--incdomE",
            "0.25",
            "--F1",
            "0.05",
            "--F2",
            "2e-3",
            "--F3",
            "1e-4",
            "--nobias",
            "--nonull2",
            "--EmL",
            "100",
            "--EmN",
            "150",
            "--EvL",
            "120",
            "--EvN",
            "130",
            "--EfL",
            "90",
            "--EfN",
            "180",
            "--Eft",
            "0.05",
            "-Z",
            "1000",
            "--domZ",
            "12.5",
            "--seed",
            "3",
            "--qformat",
            "fasta",
            "--tformat",
            "fasta",
            "--cpu",
            "1",
            &q,
            &db,
        ],
    );
    let lines = option_lines(&h);
    assert!(lines[1].starts_with("# MSA of hits saved to file:"), "{h}");
    assert!(
        lines[lines.len() - 3].starts_with("# query <seqfile> format"),
        "{h}"
    );
    check(
        "phmmer",
        &[
            "-T",
            "5",
            "--domT",
            "1.5",
            "--incT",
            "20",
            "--incdomT",
            "30",
            "--textw",
            "200",
            "--max",
            "--seed",
            "0",
            &q,
            &db,
        ],
    );
    let dir = tempfile::tempdir().unwrap();
    let mxfile = dir.path().join("id.mx");
    std::fs::write(&mxfile, identity_matrix()).unwrap();
    check("phmmer", &["--mxfile", mxfile.to_str().unwrap(), &q, &db]);
    let h = check(
        "phmmer",
        &[
            "--popen",
            "0.02",
            "--pextend",
            "0.4",
            "--mx",
            "BLOSUM62",
            "-E",
            "10.0",
            "--EmL",
            "200",
            "--Eft",
            "0.04",
            "--seed",
            "42",
            "--cpu",
            "2",
            &q,
            &db,
        ],
    );
    assert!(option_lines(&h).is_empty(), "{h}");
}

#[test]
fn jackhmmer_header_matches_c() {
    if !have_c("jackhmmer") {
        return;
    }
    let q = tutorial("HBB_HUMAN");
    let db = tutorial("globins45.fa");
    let h = check(
        "jackhmmer",
        &[
            "-N",
            "2",
            "-o",
            "out.txt",
            "-A",
            "ali.sto",
            "--tblout",
            "t.tbl",
            "--domtblout",
            "d.tbl",
            "--chkhmm",
            "chk",
            "--chkali",
            "chk",
            "--acc",
            "--noali",
            "--notextw",
            "--popen",
            "0.1",
            "--pextend",
            "0.5",
            "--mx",
            "BLOSUM45",
            "-E",
            "5",
            "--domE",
            "2",
            "--incE",
            "0.5",
            "--incdomE",
            "0.25",
            "--F1",
            "0.05",
            "--F2",
            "2e-3",
            "--F3",
            "1e-4",
            "--nobias",
            "--fragthresh",
            "0.4",
            "--wblosum",
            "--wid",
            "0.5",
            "--eclust",
            "--eid",
            "0.7",
            "--pnone",
            "--EmL",
            "100",
            "--EmN",
            "150",
            "--EvL",
            "120",
            "--EvN",
            "130",
            "--EfL",
            "90",
            "--EfN",
            "180",
            "--Eft",
            "0.05",
            "--nonull2",
            "-Z",
            "1000",
            "--domZ",
            "12.5",
            "--seed",
            "3",
            "--qformat",
            "fasta",
            "--tformat",
            "fasta",
            "--cpu",
            "1",
            &q,
            &db,
        ],
    );
    let lines = option_lines(&h);
    assert!(lines[0].starts_with("# maximum iterations set to:"), "{h}");
    assert!(lines[2].starts_with("# MSA of hits saved to file:"), "{h}");
    assert!(
        lines[5].starts_with("# HMM checkpoint files output:"),
        "{h}"
    );
    assert!(
        lines[6].starts_with("# MSA checkpoint files output:"),
        "{h}"
    );
    check(
        "jackhmmer",
        &[
            "-N",
            "1",
            "-T",
            "5",
            "--domT",
            "1.5",
            "--incT",
            "20",
            "--incdomT",
            "30",
            "--textw",
            "200",
            "--max",
            "--wgsc",
            "--enone",
            "--plaplace",
            "--seed",
            "0",
            &q,
            &db,
        ],
    );
    check(
        "jackhmmer",
        &[
            "-N", "1", "--wnone", "--eset", "3.5", "--ere", "0.7", "--esigma", "40", &q, &db,
        ],
    );
    // Flags that are on by default (--wpb, --eent) count as unused, as do
    // values equal to their default strings.
    let h = check(
        "jackhmmer",
        &[
            "-N",
            "5",
            "--wpb",
            "--eent",
            "--fragthresh",
            "0.5",
            "--esigma",
            "45.0",
            "--incE",
            "0.001",
            "--mx",
            "BLOSUM62",
            "--seed",
            "42",
            "--cpu",
            "2",
            "--textw",
            "120",
            &q,
            &db,
        ],
    );
    assert!(option_lines(&h).is_empty(), "{h}");
}

/// Copies an HMM file into `dir`, adding GA/TC/NC cutoffs if it has none,
/// and presses it with C hmmpress.
fn pressed_copy(dir: &Path, src: &str, name: &str) -> String {
    let text = std::fs::read_to_string(src).unwrap();
    let text = if text.contains("\nGA ") {
        text
    } else {
        text.replace(
            "\nSTATS LOCAL MSV",
            "\nGA    10.00\nTC    12.00\nNC    9.00\nSTATS LOCAL MSV",
        )
    };
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    let status = Command::new(c_binary("hmmpress"))
        .arg(&path)
        .stdout(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(status.success());
    path.display().to_string()
}

#[test]
fn hmmscan_header_matches_c() {
    if !have_c("hmmscan") || !have_c("hmmpress") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let db = pressed_copy(dir.path(), &tutorial("fn3.hmm"), "fn3.hmm");
    let q = tutorial("7LESS_DROME");
    check(
        "hmmscan",
        &[
            "-o",
            "out.txt",
            "--tblout",
            "t.tbl",
            "--domtblout",
            "d.tbl",
            "--pfamtblout",
            "p.tbl",
            "--acc",
            "--noali",
            "--notextw",
            "-E",
            "5",
            "--domE",
            "2",
            "--incE",
            "0.5",
            "--incdomE",
            "0.25",
            "--F1",
            "0.05",
            "--F2",
            "2e-3",
            "--F3",
            "1e-4",
            "--nobias",
            "--nonull2",
            "-Z",
            "1000",
            "--domZ",
            "12.5",
            "--seed",
            "3",
            "--qformat",
            "embl",
            "--cpu",
            "2",
            &db,
            &q,
        ],
    );
    check(
        "hmmscan",
        &[
            "-T",
            "5",
            "--domT",
            "1.5",
            "--incT",
            "20",
            "--incdomT",
            "30",
            "--textw",
            "200",
            "--max",
            "--seed",
            "0",
            "--cpu",
            "1",
            &db,
            &q,
        ],
    );
    for cut in ["--cut_ga", "--cut_nc", "--cut_tc"] {
        check("hmmscan", &[cut, &db, &q]);
    }
    // hmmscan's --cpu default is "0": --cpu 0 prints nothing, HMMER_NCPU=2
    // prints "2 workers".
    let h = check(
        "hmmscan",
        &[
            "--cpu", "0", "-E", "10.0", "--F3", "1e-5", "--seed", "42", &db, &q,
        ],
    );
    assert!(option_lines(&h).is_empty(), "{h}");
    check_env("hmmscan", &[&db, &q], &[("HMMER_NCPU", "2")]);
}

#[test]
fn nhmmer_header_matches_c() {
    if !have_c("nhmmer") || !have_c("hmmpress") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let hmm = pressed_copy(dir.path(), &tutorial("MADE1.hmm"), "MADE1.hmm");
    let db = tutorial("dna_target.fa");
    let h = check(
        "nhmmer",
        &[
            "-o",
            "out.txt",
            "-A",
            "ali.sto",
            "--tblout",
            "t.tbl",
            "--dfamtblout",
            "d.tbl",
            "--aliscoresout",
            "s.txt",
            "--hmmout",
            "m.hmm",
            "--acc",
            "--noali",
            "--notextw",
            "-E",
            "5",
            "--incE",
            "0.5",
            "--F1",
            "0.05",
            "--F2",
            "2e-3",
            "--F3",
            "1e-4",
            "--nobias",
            "--nonull2",
            "--watson",
            "-Z",
            "2.25",
            "--seed",
            "3",
            "--tformat",
            "fasta",
            "--w_beta",
            "1e-6",
            "--w_length",
            "500",
            "--block_length",
            "60000",
            "--cpu",
            "1",
            &hmm,
            &db,
        ],
    );
    assert!(option_lines(&h)[1].starts_with("# MSA of all hits saved to file:"));
    check(
        "nhmmer",
        &[
            "-T", "5", "--incT", "20", "--textw", "200", "--max", "--crick", "--seed", "0",
            "--cpu", "1", &hmm, &db,
        ],
    );
    for cut in ["--cut_ga", "--cut_nc", "--cut_tc"] {
        check("nhmmer", &[cut, "--cpu", "1", &hmm, &db]);
    }
    check(
        "nhmmer",
        &[
            "--seed_max_depth",
            "14",
            "--seed_sc_thresh",
            "13.5",
            "--seed_sc_density",
            "0.7",
            "--seed_drop_max_len",
            "3",
            "--seed_drop_lim",
            "0.25",
            "--seed_req_pos",
            "4",
            "--seed_consens_match",
            "10",
            "--seed_ssv_length",
            "90",
            "--B1",
            "100",
            "--B2",
            "200",
            "--B3",
            "900",
            "--cpu",
            "1",
            &hmm,
            &db,
        ],
    );
    // A sequence query: score-system options and --qsingle_seqs.
    let q = dir.path().join("q.fa");
    std::fs::write(
        &q,
        ">q1\nCCAAAAATACGAAAAAGTAGCCAGGCATAATGGCACACATGTGTGGTCCCGCTGCTTGGG\n",
    )
    .unwrap();
    let q = q.display().to_string();
    check(
        "nhmmer",
        &[
            "--qsingle_seqs",
            "--qformat",
            "fasta",
            "--dna",
            "--popen",
            "0.05",
            "--pextend",
            "0.5",
            "--mx",
            "DNA1",
            "--cpu",
            "1",
            &q,
            &db,
        ],
    );
    check(
        "nhmmer",
        &[
            "--singlemx",
            "--popen",
            "0.03125",
            "--pextend",
            "0.75",
            "--cpu",
            "1",
            &q,
            &db,
        ],
    );
    let h = check(
        "nhmmer",
        &[
            "-E",
            "10.0",
            "--incE",
            "0.01",
            "--F2",
            "3e-3",
            "--F3",
            "3e-5",
            "--B1",
            "110",
            "--seed",
            "42",
            "--seed_max_depth",
            "15",
            "--textw",
            "120",
            "--cpu",
            "1",
            &hmm,
            &db,
        ],
    );
    assert_eq!(option_lines(&h).len(), 1, "{h}"); // worker threads only
}

#[test]
fn nhmmscan_header_matches_c() {
    if !have_c("nhmmscan") || !have_c("hmmpress") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let db = pressed_copy(dir.path(), &tutorial("MADE1.hmm"), "MADE1.hmm");
    let q = tutorial("dna_target.fa");
    check(
        "nhmmscan",
        &[
            "-o",
            "out.txt",
            "--tblout",
            "t.tbl",
            "--dfamtblout",
            "d.tbl",
            "--acc",
            "--noali",
            "--notextw",
            "-E",
            "5",
            "--incE",
            "0.5",
            "--F1",
            "0.05",
            "--F2",
            "2e-3",
            "--F3",
            "1e-4",
            "--B1",
            "100",
            "--B2",
            "200",
            "--B3",
            "900",
            "--nonull2",
            "--watson",
            "-Z",
            "1000",
            "--seed",
            "3",
            "--qformat",
            "fasta",
            "--w_beta",
            "1e-6",
            "--w_length",
            "500",
            "--cpu",
            "2",
            &db,
            &q,
        ],
    );
    check(
        "nhmmscan",
        &[
            "-T", "5", "--incT", "20", "--textw", "200", "--max", "--crick", "--seed", "0",
            "--cpu", "1", &db, &q,
        ],
    );
    for cut in ["--cut_ga", "--cut_nc", "--cut_tc"] {
        check("nhmmscan", &[cut, "--nobias", &db, &q]);
    }
    let h = check(
        "nhmmscan",
        &[
            "--cpu", "0", "-E", "10.0", "--F2", "3e-3", "--B3", "1000", &db, &q,
        ],
    );
    assert!(option_lines(&h).is_empty(), "{h}");
}

/// The nhmmscan text report's per-query header prints `Accession:` and
/// `Description:` lines when the query has them, as C does, and a query
/// without hits gets C's blank line before the no-hits notice.
#[test]
fn nhmmscan_report_query_header_matches_c() {
    if !have_c("nhmmscan") || !have_c("hmmpress") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let db = pressed_copy(dir.path(), &tutorial("MADE1.hmm"), "MADE1.hmm");
    let target = std::fs::read_to_string(tutorial("dna_target.fa")).unwrap();
    let body = target.split_once('\n').unwrap().1;
    let residues: String = body.split_whitespace().collect();
    let piece = &residues[174_000..175_000];
    let q = dir.path().join("q.fa");
    std::fs::write(
        &q,
        format!(
            ">humanchr1_frag a fragment of human chromosome 1\n{body}>piece\n{piece}\n\
             >nohits no hits expected\nACGTACGTACGTACGTACGTACGTACGTACGTACGTAAA\n"
        ),
    )
    .unwrap();
    let q = q.display().to_string();
    let run = |rust: bool| {
        let mut cmd = if rust {
            let mut c = Command::new(env!("CARGO_BIN_EXE_hmmer"));
            c.arg("nhmmscan");
            c
        } else {
            Command::new(c_binary("nhmmscan"))
        };
        let out = cmd
            .args(["--cpu", "0", &db, &q])
            .env_remove("HMMER_NCPU")
            .output()
            .unwrap();
        assert!(out.status.success());
        // Drop the timing lines of the statistics block.
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with("# CPU time:") && !l.starts_with("# Mc/sec:"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let c = run(false);
    assert!(c.contains("Description: a fragment of human chromosome 1"));
    assert!(c.contains("\n\n   [No hits detected that satisfy reporting thresholds]"));
    assert_eq!(run(true), c);
}

fn identity_matrix() -> String {
    let residues = "ACDEFGHIKLMNPQRSTVWY";
    let mut m = String::from("  ");
    for r in residues.chars() {
        m.push_str(&format!(" {r}"));
    }
    m.push('\n');
    for row in residues.chars() {
        m.push(row);
        for col in residues.chars() {
            m.push_str(&format!(" {:>2}", if row == col { 5 } else { -4 }));
        }
        m.push('\n');
    }
    m
}
