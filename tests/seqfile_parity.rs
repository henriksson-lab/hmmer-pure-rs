//! Sequence file input against the C binaries: every program that reads a
//! sequence file (hmmsearch, phmmer, jackhmmer, hmmscan, nhmmscan, hmmalign,
//! nhmmer, makehmmerdb, and hmmpgmd's database loading), on malformed inputs
//! in every format (one per Easel reader error message), valid inputs, a
//! missing file and stdin. Exit status, stderr and stdout must match C's,
//! apart from the `# CPU time` and `# Mc/sec` lines.

#[path = "seqfile_parity/cases.rs"]
mod cases;

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

fn c_bin(name: &str) -> String {
    format!("{}/hmmer/src/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn tutorial(name: &str) -> String {
    format!("{}/hmmer/tutorial/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Stdout without the lines that differ between runs.
fn filtered(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for line in text.split_inclusive(|&c| c == b'\n') {
        if !line.starts_with(b"# CPU time") && !line.starts_with(b"# Mc/sec") {
            out.extend_from_slice(line);
        }
    }
    out
}

/// A program reading a sequence file in one role.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Prog {
    /// hmmsearch target database.
    SearchTarget,
    /// phmmer query.
    PhmmerQuery,
    /// phmmer target database.
    PhmmerTarget,
    /// jackhmmer query.
    JackQuery,
    /// jackhmmer target database.
    JackTarget,
    /// hmmscan query.
    ScanQuery,
    /// nhmmscan query.
    NscanQuery,
    /// hmmalign sequences.
    Align,
    /// nhmmer target database.
    NhmmerTarget,
    /// nhmmer query.
    NhmmerQuery,
    /// makehmmerdb input.
    Makehmmerdb,
}

impl Prog {
    /// `(C binary, hmmer subcommand, arguments)` with `file` read in this
    /// role and `fmt` its asserted format.
    fn command(self, file: &str, fmt: Option<&str>) -> (&'static str, &'static str, Vec<String>) {
        let f = |opt: &str| -> Vec<String> {
            fmt.map(|v| vec![opt.to_string(), v.to_string()])
                .unwrap_or_default()
        };
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let file = file.to_string();
        match self {
            Prog::SearchTarget => ("hmmsearch", "search", {
                let mut a = f("--tformat");
                a.extend([tutorial("globins4.hmm"), file]);
                a
            }),
            Prog::PhmmerQuery => ("phmmer", "phmmer", {
                let mut a = f("--qformat");
                a.extend([file, "target.fa".into()]);
                a
            }),
            Prog::PhmmerTarget => ("phmmer", "phmmer", {
                let mut a = f("--tformat");
                a.extend([tutorial("HBB_HUMAN"), file]);
                a
            }),
            Prog::JackQuery => ("jackhmmer", "jackhmmer", {
                let mut a = s(&["-N", "1"]);
                a.extend(f("--qformat"));
                a.extend([file, "target.fa".into()]);
                a
            }),
            Prog::JackTarget => ("jackhmmer", "jackhmmer", {
                let mut a = s(&["-N", "1"]);
                a.extend(f("--tformat"));
                a.extend([tutorial("HBB_HUMAN"), file]);
                a
            }),
            Prog::ScanQuery => ("hmmscan", "scan", {
                let mut a = f("--qformat");
                a.extend(["g4.hmm".into(), file]);
                a
            }),
            Prog::NscanQuery => ("nhmmscan", "nhmmscan", {
                let mut a = f("--qformat");
                a.extend(["m1.hmm".into(), file]);
                a
            }),
            Prog::Align => ("hmmalign", "align", {
                let mut a = f("--informat");
                a.extend([tutorial("globins4.hmm"), file]);
                a
            }),
            Prog::NhmmerTarget => ("nhmmer", "nhmmer", {
                let mut a = f("--tformat");
                a.extend([tutorial("MADE1.hmm"), file]);
                a
            }),
            Prog::NhmmerQuery => ("nhmmer", "nhmmer", {
                let mut a = f("--qformat");
                a.extend([file, "dna.fa".into()]);
                a
            }),
            Prog::Makehmmerdb => ("makehmmerdb", "makehmmerdb", {
                let mut a = f("--informat");
                a.extend([file, "out.db".into()]);
                a
            }),
        }
    }
}

fn run(
    dir: &Path,
    program: &str,
    sub: Option<&str>,
    args: &[String],
    stdin: Option<&[u8]>,
) -> Output {
    let mut cmd = Command::new(program);
    cmd.current_dir(dir);
    if let Some(s) = sub {
        cmd.arg(s);
    }
    cmd.args(args)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    if let Some(input) = stdin {
        use std::io::Write;
        let mut pipe = child.stdin.take().unwrap();
        let _ = pipe.write_all(input);
    }
    child.wait_with_output().unwrap()
}

/// Run one command with C and Rust; describe any difference.
fn compare_args(
    dir: &Path,
    c_name: &str,
    sub: &str,
    args: &[String],
    stdin: Option<&[u8]>,
    compare_stderr_on_success: bool,
) -> Option<String> {
    let c = run(dir, &c_bin(c_name), None, args, stdin);
    if c.status.code().is_none() {
        // C crashed (hmmalign on a file without sequences aborts with
        // "zero malloc disallowed"); there is nothing to match.
        return None;
    }
    let r = run(dir, hmmer(), Some(sub), args, stdin);
    let mut diffs = Vec::new();
    if c.status.code() != r.status.code() {
        diffs.push(format!(
            "exit C={:?} Rust={:?}",
            c.status.code(),
            r.status.code()
        ));
    }
    let both_ok = c.status.success() && r.status.success();
    if c.stderr != r.stderr && (compare_stderr_on_success || !both_ok) {
        diffs.push(format!(
            "stderr\n--- C\n{}--- Rust\n{}",
            String::from_utf8_lossy(&c.stderr),
            String::from_utf8_lossy(&r.stderr)
        ));
    }
    if filtered(&c.stdout) != filtered(&r.stdout) {
        diffs.push(format!(
            "stdout\n--- C\n{}--- Rust\n{}",
            String::from_utf8_lossy(&filtered(&c.stdout)),
            String::from_utf8_lossy(&filtered(&r.stdout))
        ));
    }
    (!diffs.is_empty()).then(|| format!("{c_name} {}:\n{}", args.join(" "), diffs.join("\n")))
}

fn compare(dir: &Path, prog: Prog, file: &str, fmt: Option<&str>) -> Option<String> {
    let (c_name, sub, args) = prog.command(file, fmt);
    // makehmmerdb reports its progress differently on success.
    compare_args(dir, c_name, sub, &args, None, prog != Prog::Makehmmerdb)
}

/// A fresh directory holding `files`, the pressed scan databases and the
/// fixed queries and targets.
fn setup(name: &str, files: &[(&str, &[u8])]) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (n, text) in files {
        std::fs::write(dir.join(n), text).unwrap();
    }
    std::fs::copy(tutorial("globins4.hmm"), dir.join("g4.hmm")).unwrap();
    std::fs::copy(tutorial("MADE1.hmm"), dir.join("m1.hmm")).unwrap();
    for db in ["g4.hmm", "m1.hmm"] {
        let st = Command::new(c_bin("hmmpress"))
            .current_dir(&dir)
            .arg(db)
            .stdout(Stdio::null())
            .status()
            .unwrap();
        assert!(st.success());
    }
    std::fs::write(
        dir.join("target.fa"),
        ">t1\nVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVL\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("dna.fa"),
        ">d\nACGTACGTACGTAGCTAGCTAGCATCGATCGATCGATCGTAGCTAGCTAG\n",
    )
    .unwrap();
    dir
}

/// Run every `(file, format)` through `progs` in parallel; panic listing
/// every difference.
fn check_all(dir: &Path, inputs: &[(String, Option<String>)], progs: &[Prog]) {
    let jobs: Vec<(Prog, &str, Option<&str>)> = inputs
        .iter()
        .flat_map(|(f, e)| progs.iter().map(move |&p| (p, f.as_str(), e.as_deref())))
        .collect();
    let nthreads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(16);
    let chunks: Vec<Vec<(Prog, &str, Option<&str>)>> = (0..nthreads)
        .map(|t| jobs.iter().skip(t).step_by(nthreads).copied().collect())
        .collect();
    let failures: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = chunks
            .into_iter()
            .enumerate()
            .map(|(t, chunk)| {
                s.spawn(move || {
                    // Each worker has its own copy: output files must not
                    // collide.
                    let sub = dir.join(format!("worker{t}"));
                    let _ = std::fs::remove_dir_all(&sub);
                    std::fs::create_dir_all(&sub).unwrap();
                    for entry in std::fs::read_dir(dir).unwrap() {
                        let entry = entry.unwrap();
                        if entry.file_type().unwrap().is_file() {
                            std::fs::copy(entry.path(), sub.join(entry.file_name())).unwrap();
                        }
                    }
                    chunk
                        .into_iter()
                        .filter_map(|(p, f, e)| compare(&sub, p, f, e))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    assert!(
        failures.is_empty(),
        "{} of {} runs differ from C:\n\n{}",
        failures.len(),
        jobs.len(),
        failures.join("\n\n")
    );
}

const ALL: [Prog; 11] = [
    Prog::SearchTarget,
    Prog::PhmmerQuery,
    Prog::PhmmerTarget,
    Prog::JackQuery,
    Prog::JackTarget,
    Prog::ScanQuery,
    Prog::NscanQuery,
    Prog::Align,
    Prog::NhmmerTarget,
    Prog::NhmmerQuery,
    Prog::Makehmmerdb,
];

/// The inputs that first showed the differences: an illegal character, a
/// first line without `>`, an empty file, a `>` without a name, an EMBL
/// record without `//`, and a missing file.
#[test]
fn probe_inputs_match_c() {
    let files: Vec<(&str, &[u8])> = vec![
        ("badch.fa", b">a\nAC1E\n"),
        ("nohdr.fa", b"garbage\n>a\nACDE\n"),
        ("empty.fa", b""),
        ("noname.fa", b">a\nACDE\n>\nACDE\n"),
        (
            "trunc.embl",
            b"ID   seq1 standard;\nSQ   \n     acgtacgtac\n",
        ),
    ];
    let dir = setup("seqfile_probe", &files);
    let inputs: Vec<(String, Option<String>)> = files
        .iter()
        .map(|(n, _)| (n.to_string(), None))
        .chain(std::iter::once(("missing.fa".to_string(), None)))
        .collect();
    check_all(&dir, &inputs, &ALL);
}

/// One input per Easel reader error message, per format, plus valid inputs
/// in every format, through every program.
#[test]
fn every_reader_error_matches_c() {
    let files: Vec<(&str, &[u8])> = cases::CASES.iter().map(|(n, t, _)| (*n, *t)).collect();
    let dir = setup("seqfile_cases", &files);
    let inputs: Vec<(String, Option<String>)> = cases::CASES
        .iter()
        .map(|(n, _, f)| (n.to_string(), f.map(str::to_string)))
        .collect();
    check_all(&dir, &inputs, &ALL);
}

/// Valid and malformed sequences read from stdin, with and without a format.
#[test]
fn stdin_input_matches_c() {
    let dir = setup("seqfile_stdin", &[]);
    let fasta: &[u8] = b">a\nACDEFGHIKLMNPQRSTVWY\n>b\nACDEFGHIK\n";
    let bad: &[u8] = b">a\nACDE\nAC1E\n";
    let garbage: &[u8] = b"this is not\na sequence file\n";
    let sto: &[u8] = b"# STOCKHOLM 1.0\na ACDEFGHIKL\nb ACDEFGHIKL\n//\n";
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    let g4 = tutorial("globins4.hmm");
    let hbb = tutorial("HBB_HUMAN");
    let mut failures = Vec::new();
    for input in [fasta, bad, garbage, sto] {
        let runs: Vec<(&str, &str, Vec<String>)> = vec![
            ("hmmsearch", "search", s(&[&g4, "-"])),
            ("hmmsearch", "search", s(&["--tformat", "fasta", &g4, "-"])),
            (
                "hmmsearch",
                "search",
                s(&["--tformat", "stockholm", &g4, "-"]),
            ),
            ("phmmer", "phmmer", s(&["-", "target.fa"])),
            ("phmmer", "phmmer", s(&[&hbb, "-"])),
            ("hmmscan", "scan", s(&["g4.hmm", "-"])),
            ("hmmalign", "align", s(&[&g4, "-"])),
            ("jackhmmer", "jackhmmer", s(&["-N", "1", "-", "target.fa"])),
        ];
        for (c, sub, args) in runs {
            failures.extend(compare_args(&dir, c, sub, &args, Some(input), true));
        }
    }
    // Two queries against a target on stdin: it cannot be rewound.
    let two_queries = ">q1\nVHLTPEEKSAVTALWGKV\n>q2\nVHLTPEEKSAVTALWGKV\n";
    std::fs::write(dir.join("q2.fa"), two_queries).unwrap();
    failures.extend(compare_args(
        &dir,
        "phmmer",
        "phmmer",
        &s(&["q2.fa", "-"]),
        Some(fasta),
        true,
    ));
    let g4_text = std::fs::read(&g4).unwrap();
    std::fs::write(dir.join("multi.hmm"), [g4_text.clone(), g4_text].concat()).unwrap();
    failures.extend(compare_args(
        &dir,
        "hmmsearch",
        "search",
        &s(&["multi.hmm", "-"]),
        Some(fasta),
        true,
    ));
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// nhmmer's query detection (nhmmer.c:576-655): an HMM, alignments,
/// sequences, --qformat for alignment and sequence formats, stdin,
/// --qsingle_seqs, and alphabets that cannot be guessed or are protein.
#[test]
fn nhmmer_query_detection_matches_c() {
    let files: Vec<(&str, &[u8])> = vec![
        (
            "q.sto",
            b"# STOCKHOLM 1.0\na ACGTACGTACGTACGTAC\nb ACGTACGTACGTACGTAC\n//\n",
        ),
        (
            "qn.sto",
            b"# STOCKHOLM 1.0\n#=GF ID fam\na ACGTACGTACGTACGTAC\nb ACGTACGTACGTACGTAC\n//\n",
        ),
        (
            "q2.sto",
            b"# STOCKHOLM 1.0\na ACGTACGTACGTACGTAC\n//\n# STOCKHOLM 1.0\na ACGTACGTACGTACGTAC\n//\n",
        ),
        ("q2.afa", b">a\nACGTACGTACGTACGTAC\n>b\nACGTACGTACGTACGTAC\n"),
        ("q1.afa", b">a\nACGTACGTAC-GTACGTAC\n"),
        ("q1.fa", b">a\nACGTACGTACGTACGTAC\n"),
        ("q3.fa", b">a\nACGTACGTACGTACGTAC\n>b\nACGTACGTAC\n>c\nAC1T\n"),
        ("q1gap.fa", b">a\nACGTACGTAC-GTACGTAC\n"),
        ("prot.fa", b">a\nACDEFGHIKLMNPQRSTVWY\n"),
        ("short.fa", b">a\nACGTN\n"),
        ("q.embl", b"ID   x;\nSQ   \n     acgtacgtacgtacgt\n//\n"),
    ];
    let dir = setup("seqfile_nhmmer", &files);
    let made1 = tutorial("MADE1.hmm");
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    let mut runs: Vec<Vec<String>> = Vec::new();
    for (f, _) in &files {
        runs.push(s(&[f, "dna.fa"]));
    }
    for args in [
        &[made1.as_str(), "dna.fa"][..],
        &["missing.fa", "dna.fa"],
        &["--qformat", "stockholm", "q.sto", "dna.fa"],
        &["--qformat", "stockholm", "prot.fa", "dna.fa"],
        &["--qformat", "pfam", "q1.fa", "dna.fa"],
        &["--qformat", "afa", "q2.afa", "dna.fa"],
        &["--qformat", "afa", "short.fa", "dna.fa"],
        &["--qformat", "fasta", "q2.afa", "dna.fa"],
        &["--qformat", "fasta", "q.sto", "dna.fa"],
        &["--qformat", "embl", "q1.fa", "dna.fa"],
        &["--qformat", "embl", "q.embl", "dna.fa"],
        &["--qformat", "fasta", "prot.fa", "dna.fa"],
        &["--qformat", "fasta", "short.fa", "dna.fa"],
        &["--qformat", "foo", "q1.fa", "dna.fa"],
        &["--qformat", "daemon", "q1.fa", "dna.fa"],
        &["--qformat", "hmmpgmd", "q1.fa", "dna.fa"],
        &["--qsingle_seqs", made1.as_str(), "dna.fa"],
        &["--qsingle_seqs", "q1gap.fa", "dna.fa"],
        &["--qsingle_seqs", "q2.afa", "dna.fa"],
        &["--qsingle_seqs", "--qformat", "afa", "q2.afa", "dna.fa"],
        &["--singlemx", "--qformat", "afa", "q1.afa", "dna.fa"],
        &["--dna", "prot.fa", "dna.fa"],
        &["--rna", made1.as_str(), "dna.fa"],
        &["--dna", "short.fa", "dna.fa"],
    ] {
        runs.push(s(args));
    }
    let mut failures = Vec::new();
    for args in &runs {
        failures.extend(compare_args(&dir, "nhmmer", "nhmmer", args, None, true));
    }
    let sto = std::fs::read(dir.join("qn.sto")).unwrap();
    let fasta = std::fs::read(dir.join("q1.fa")).unwrap();
    let hmm = std::fs::read(&made1).unwrap();
    for (args, input) in [
        (s(&["-", "dna.fa"]), &sto),
        (s(&["--qformat", "stockholm", "-", "dna.fa"]), &sto),
        (s(&["--qformat", "fasta", "-", "dna.fa"]), &fasta),
        (s(&["-", "dna.fa"]), &fasta),
        (s(&["-", "dna.fa"]), &hmm),
        // A target on stdin, with one query and with two.
        (s(&[made1.as_str(), "-"]), &fasta),
        (s(&["q2.sto", "-"]), &fasta),
    ] {
        failures.extend(compare_args(
            &dir,
            "nhmmer",
            "nhmmer",
            &args,
            Some(input.as_slice()),
            true,
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// hmmpgmd's sequence database loading (cachedb.c p7_seqcache_Open): each
/// failure, with the sanity-check lines C prints.
#[cfg(unix)]
#[test]
fn hmmpgmd_seqdb_loading_failures_match_c() {
    let files: Vec<(&str, &[u8])> = vec![
        ("empty.fa", b""),
        ("pg_badch", b"#8 2 1 2 2 x\n>1 1\nACDE1\n>2 1\nACDE\n"),
        ("pg_count", b"#8 3 1 3 3 x\n>1 1\nACDE\n>2 1\nACDE\n"),
        ("pg_res", b"#9 2 1 2 2 x\n>1 1\nACDE\n>2 1\nACDE\n"),
        ("pg_many", b"#8 1 1 1 1 x\n>1 1\nACDE\n>2 1\nACDE\n"),
        ("pg_key", b"#8 2 1 2 2 x\n>1 111\nACDE\n>2 1\nACDE\n"),
        ("pg_dbcnt", b"#8 2 40 2 2 x\n>1 1\nACDE\n>2 1\nACDE\n"),
    ];
    let dir = setup("seqfile_hmmpgmd", &files);
    let mut failures = Vec::new();
    for f in files.iter().map(|(n, _)| *n).chain(["missing.fa"]) {
        let args = vec!["--master".to_string(), "--seqdb".into(), f.into()];
        failures.extend(compare_args(&dir, "hmmpgmd", "pgmd", &args, None, true));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// Compressed input: a gzipped FASTA file is read, and a gzipped file in
/// an alignment format cannot be detected (C cannot reread a pipe).
#[test]
fn gzipped_input_matches_c() {
    let dir = setup("seqfile_gz", &[]);
    std::fs::write(dir.join("ok.fa"), b">a\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    std::fs::write(
        dir.join("ali"),
        b"# STOCKHOLM 1.0\na ACDEFGHIKL\nb ACDEFGHIKL\n//\n",
    )
    .unwrap();
    for f in ["ok.fa", "ali"] {
        let st = Command::new("gzip")
            .current_dir(&dir)
            .arg(f)
            .status()
            .unwrap();
        assert!(st.success());
    }
    let mut failures = Vec::new();
    let g4 = tutorial("globins4.hmm");
    for args in [
        vec![g4.clone(), "ok.fa.gz".to_string()],
        vec![g4.clone(), "ali.gz".to_string()],
        vec![
            "--tformat".to_string(),
            "stockholm".to_string(),
            g4.clone(),
            "ali.gz".to_string(),
        ],
    ] {
        failures.extend(compare_args(&dir, "hmmsearch", "search", &args, None, true));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
