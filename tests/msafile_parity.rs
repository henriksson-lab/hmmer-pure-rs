//! Alignment file input against the C binaries: hmmbuild, alimask and
//! `hmmalign --mapali` on malformed alignments in every format (one input
//! per Easel reader error path) and on valid alignments read without
//! `--informat`. Exit status, stderr and stdout must match C's, apart from
//! the `# CPU time` line and the output-file path lines; output files must
//! match apart from the HMM `DATE` line.

#[path = "msafile_parity/cases.rs"]
mod cases;

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

fn c_bin(name: &str) -> String {
    format!("{}/hmmer/src/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Lines that differ between runs or name the per-implementation output.
fn filtered(text: &[u8]) -> String {
    String::from_utf8_lossy(text)
        .lines()
        .filter(|l| {
            !l.starts_with("# CPU time")
                && !l.starts_with("DATE")
                && !l.starts_with("# output alignment file")
                && !l.starts_with("# output HMM file")
        })
        .map(|l| format!("{l}\n"))
        .collect()
}

/// The programs, as `(C binary, hmmer subcommand)`; `@O` is the output file.
#[derive(Clone, Copy, Debug)]
enum Prog {
    Build,
    Alimask,
    Mapali,
}

impl Prog {
    fn args(self, file: &str, extra: &str, assert_amino: bool) -> Option<Vec<String>> {
        let extra: Vec<String> = extra.split_whitespace().map(str::to_string).collect();
        let amino = assert_amino.then(|| "--amino".to_string());
        Some(match self {
            Prog::Build => {
                let mut a = extra;
                a.extend(amino);
                a.extend(["@O".to_string(), file.to_string()]);
                a
            }
            Prog::Alimask => {
                let mut a = vec!["--alirange".to_string(), "1-2".to_string()];
                // alimask has no --cpu.
                let mut it = extra.into_iter();
                while let Some(x) = it.next() {
                    if x == "--cpu" {
                        it.next();
                    } else {
                        a.push(x);
                    }
                }
                a.extend(amino);
                a.extend([file.to_string(), "@O".to_string()]);
                a
            }
            Prog::Mapali => {
                // --mapali has no --informat: the format is always guessed.
                if !extra.is_empty() {
                    return None;
                }
                vec![
                    "--mapali".to_string(),
                    file.to_string(),
                    "model.hmm".to_string(),
                    "target.fa".to_string(),
                ]
            }
        })
    }

    fn c_name(self) -> &'static str {
        match self {
            Prog::Build => "hmmbuild",
            Prog::Alimask => "alimask",
            Prog::Mapali => "hmmalign",
        }
    }

    fn rust_name(self) -> &'static str {
        match self {
            Prog::Build => "build",
            Prog::Alimask => "alimask",
            Prog::Mapali => "align",
        }
    }
}

fn run(
    dir: &Path,
    program: &str,
    sub: Option<&str>,
    args: &[String],
    out: &str,
) -> (Output, String) {
    let mut cmd = Command::new(program);
    cmd.current_dir(dir).stdin(Stdio::null());
    if let Some(s) = sub {
        cmd.arg(s);
    }
    for a in args {
        cmd.arg(if a == "@O" { out } else { a.as_str() });
    }
    let _ = std::fs::remove_file(dir.join(out));
    let output = cmd.output().unwrap();
    let file = std::fs::read(dir.join(out))
        .map(|b| filtered(&b))
        .unwrap_or_default();
    (output, file)
}

/// Run one program on one input with C and Rust; describe any difference.
fn compare(dir: &Path, prog: Prog, file: &str, extra: &str, amino: bool) -> Option<String> {
    let args = prog.args(file, extra, amino)?;
    let (c, cfile) = run(dir, &c_bin(prog.c_name()), None, &args, "c.out");
    let (r, rfile) = run(dir, hmmer(), Some(prog.rust_name()), &args, "r.out");
    let mut diffs = Vec::new();
    if c.status.code() != r.status.code() {
        diffs.push(format!(
            "exit C={:?} Rust={:?}",
            c.status.code(),
            r.status.code()
        ));
    }
    // On this fixture Easel looks up a later block line past the last line
    // type initialized by the first block. The C diagnostic varies with the
    // unused slot's contents, but both parsers reject the same input line.
    let matches_extra_gc_diagnostic = file == "s_gc_extra_block.sto"
        && String::from_utf8_lossy(&c.stderr)
            .replace(
                "   more than one #=GC RF line in block\n",
                "   unexpected #=GC RF; earlier block(s) in different order?\n",
            )
            .as_bytes()
            == r.stderr;
    if c.stderr != r.stderr && !matches_extra_gc_diagnostic {
        diffs.push(format!(
            "stderr\n--- C\n{}--- Rust\n{}",
            String::from_utf8_lossy(&c.stderr),
            String::from_utf8_lossy(&r.stderr)
        ));
    }
    if filtered(&c.stdout) != filtered(&r.stdout) {
        diffs.push(format!(
            "stdout\n--- C\n{}--- Rust\n{}",
            filtered(&c.stdout),
            filtered(&r.stdout)
        ));
    }
    if cfile != rfile {
        diffs.push(format!("output file\n--- C\n{cfile}--- Rust\n{rfile}"));
    }
    (!diffs.is_empty()).then(|| {
        format!(
            "{} {} (amino={amino}):\n{}",
            prog.c_name(),
            args.join(" "),
            diffs.join("\n")
        )
    })
}

/// A fresh directory holding `files`, the mapali model and its targets.
fn setup(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (n, text) in files {
        std::fs::write(dir.join(n), text).unwrap();
    }
    // The --mapali model comes from the 5-column alignment most cases use.
    std::fs::write(
        dir.join("model.sto"),
        "# STOCKHOLM 1.0\na ACDEF\nb ACDEF\n//\n",
    )
    .unwrap();
    std::fs::write(dir.join("target.fa"), ">x\nACDEFGHIKL\n").unwrap();
    let st = Command::new(c_bin("hmmbuild"))
        .current_dir(&dir)
        .args(["--amino", "model.hmm", "model.sto"])
        .stdout(Stdio::null())
        .status()
        .unwrap();
    assert!(st.success());
    dir
}

/// Run every `(file, extra)` through `progs` in parallel; panic listing
/// every difference.
fn check_all(dir: &Path, inputs: &[(String, String)], progs: &[Prog], amino: bool) {
    let jobs: Vec<(Prog, &str, &str)> = inputs
        .iter()
        .flat_map(|(f, e)| progs.iter().map(move |&p| (p, f.as_str(), e.as_str())))
        .collect();
    // Each job runs in its own copy of the directory: the output files and
    // the programs' working files must not collide.
    let nthreads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(16);
    let chunks: Vec<Vec<(Prog, &str, &str)>> = (0..nthreads)
        .map(|t| jobs.iter().skip(t).step_by(nthreads).copied().collect())
        .collect();
    let failures: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = chunks
            .into_iter()
            .enumerate()
            .map(|(t, chunk)| {
                s.spawn(move || {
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
                        .filter_map(|(p, f, e)| compare(&sub, p, f, e, amino))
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

const ALL: [Prog; 3] = [Prog::Build, Prog::Alimask, Prog::Mapali];

#[test]
fn gzipped_alignments_match_c_across_members() {
    use flate2::{write::GzEncoder, Compression};
    use std::io::Write;

    let dir = setup("msafile_gzip_parity", &[]);
    let mut inputs = Vec::new();
    for (name, parts) in [
        (
            "input.sto.gz",
            ["# STOCKHOLM 1.0\na AC", "DEF\nb ACDEF\n//\n"],
        ),
        ("input.afa.gz", [">a\nAC", "DEF\n>b\nACDEF\n"]),
    ] {
        let mut file = std::fs::File::create(dir.join(name)).unwrap();
        for part in parts {
            let mut member = GzEncoder::new(&mut file, Compression::fast());
            member.write_all(part.as_bytes()).unwrap();
            member.finish().unwrap();
        }
        inputs.push((name.to_string(), String::new()));
    }
    check_all(&dir, &inputs, &ALL, true);
}

#[test]
fn alimask_reads_stockholm_from_an_open_pipe() {
    use std::io::Write;
    use std::time::{Duration, Instant};

    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(hmmer())
        .current_dir(dir.path())
        .args([
            "alimask",
            "--informat",
            "stockholm",
            "--alirange",
            "1-3",
            "-",
            "masked.sto",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let mut producer = child.stdin.take().unwrap();
    writeln!(producer, "# STOCKHOLM 1.0").unwrap();
    for i in 0..30 {
        writeln!(producer, "seq{i} ACDEFGHIKLMNPQRSTVWY").unwrap();
    }
    writeln!(producer, "//").unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("alimask waited for EOF after reading a complete Stockholm alignment");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    drop(producer);
    assert!(status.success());
    let masked = std::fs::read_to_string(dir.path().join("masked.sto")).unwrap();
    assert!(masked.lines().any(|line| line.starts_with("#=GC MM")));
}

/// The inputs that first showed the differences: ragged rows, a missing
/// `//`, no header, a duplicate name, a bad residue, short #=GC RF and
/// #=GR lines, ragged aligned FASTA, an empty file and a missing file.
const PROBE: &[(&str, &str)] = &[
    ("ragged.sto", "# STOCKHOLM 1.0\na ACDE\nb ACD\n//\n"),
    ("noend.sto", "# STOCKHOLM 1.0\na ACDE\nb ACDE\n"),
    ("nohdr.sto", "a ACDE\nb ACDE\n//\n"),
    (
        "dup.sto",
        "# STOCKHOLM 1.0\na ACDE\na ACDE\nb ACDEACDE\n//\n",
    ),
    ("badch.sto", "# STOCKHOLM 1.0\na AC1E\nb ACDE\n//\n"),
    (
        "badrf.sto",
        "# STOCKHOLM 1.0\n#=GC RF xx\na ACDE\nb ACDE\n//\n",
    ),
    (
        "badgr.sto",
        "# STOCKHOLM 1.0\n#=GR a SS ..\na ACDE\nb ACDE\n//\n",
    ),
    ("ragged.afa", ">a\nACDE\n>b\nACD\n"),
    ("empty.sto", ""),
    (
        "ok.sto",
        "# STOCKHOLM 1.0\na ACDE\nb ACDE\n#=GS a XX\n#=GC SS_cons ....\n//\n",
    ),
    ("ok.afa", ">a\nACDE\n>b\nACDE\n"),
];

fn probe_inputs() -> Vec<(String, String)> {
    PROBE
        .iter()
        .map(|(n, _)| (n.to_string(), String::new()))
        .chain(std::iter::once(("missing.sto".to_string(), String::new())))
        .collect()
}

#[test]
fn probe_inputs_match_c_with_guessed_alphabet() {
    let dir = setup("msafile_probe_guess", PROBE);
    check_all(&dir, &probe_inputs(), &ALL, false);
}

#[test]
fn probe_inputs_match_c_with_amino_asserted() {
    let dir = setup("msafile_probe_amino", PROBE);
    check_all(&dir, &probe_inputs(), &[Prog::Build, Prog::Alimask], true);
}

#[test]
fn every_reader_error_matches_c() {
    let files: Vec<(&str, &str)> = cases::CASES.iter().map(|(n, t, _)| (*n, *t)).collect();
    let dir = setup("msafile_cases", &files);
    let inputs: Vec<(String, String)> = cases::CASES
        .iter()
        .map(|(n, _, e)| (n.to_string(), e.to_string()))
        .collect();
    check_all(&dir, &inputs, &ALL, true);
}

/// The same alignment in every format, read without --informat (format and
/// alphabet guessed), gives C's model, mask and mapped alignment.
#[test]
fn valid_alignments_in_every_format_match_c_without_informat() {
    let rows = [
        ("seq1", "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"),
        ("seq2", "ACDEFGHIKLMNPQRSTVWYACDEFGHIK-"),
        ("seq3", "ACDEF-HIKLMNPQRSTVWYACDEFGHIKL"),
        ("seq4", "MCDEFGHIKLWNPQRSTVWYACDEFGHIKL"),
    ];
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID fam\n#=GF DE a family\n");
    let mut afa = String::new();
    let mut clustal = String::from("CLUSTAL W (1.83) multiple sequence alignment\n\n");
    let mut selex = String::new();
    let mut phylip = format!("{} {}\n", rows.len(), rows[0].1.len());
    let mut phylips = phylip.clone();
    let mut pb = String::new();
    for (n, s) in rows {
        sto.push_str(&format!("{n} {s}\n"));
        afa.push_str(&format!(">{n} desc of {n}\n{}\n{}\n", &s[..15], &s[15..]));
        clustal.push_str(&format!("{n}  {}\n", &s[..15]));
        selex.push_str(&format!("{n} {s}\n"));
        phylip.push_str(&format!("{n:<10}{}\n", &s[..15]));
        phylips.push_str(&format!("{n:<10}{}\n{}\n", &s[..15], &s[15..]));
        pb.push_str(&format!("{n} {}\n", s.to_ascii_uppercase()));
    }
    sto.push_str("//\n");
    clustal.push_str(&format!("{}\n\n", " ".repeat(21)));
    for (n, s) in rows {
        clustal.push_str(&format!("{n}  {}\n", &s[15..]));
    }
    clustal.push_str(&format!("{}\n", " ".repeat(21)));
    // Interleaved continuation lines carry no names.
    phylip.push('\n');
    for (_, s) in rows {
        phylip.push_str(&format!("{}\n", &s[15..]));
    }
    let a2m = afa.clone();
    let files: Vec<(&str, &str)> = vec![
        ("fam.sto", &sto),
        ("fam.pfam", &sto),
        ("fam_nosuffix", &sto),
        ("fam.afa", &afa),
        ("fam.fa", &afa),
        ("fam.a2m", &a2m),
        ("fam.aln", &clustal),
        ("fam.slx", &selex),
        ("fam_selex", &selex),
        ("fam.pb", &pb),
        ("fam.phy", &phylip),
        ("fam_phylip", &phylip),
        ("fam.phys", &phylips),
        ("fam_phylips", &phylips),
    ];
    let dir = setup("msafile_valid", &files);
    // A model of this alignment, so --mapali gets past the checksum.
    let st = Command::new(c_bin("hmmbuild"))
        .current_dir(&dir)
        .args(["model.hmm", "fam.sto"])
        .stdout(Stdio::null())
        .status()
        .unwrap();
    assert!(st.success());
    let inputs: Vec<(String, String)> = files
        .iter()
        .map(|(n, _)| (n.to_string(), String::new()))
        .collect();
    check_all(&dir, &inputs, &ALL, false);
}

/// hmmbuild names a nameless alignment after its file; read from stdin it
/// has no file name, and C fails with "Failed to set model name".
#[test]
fn hmmbuild_unnamed_alignment_from_stdin_fails_like_c() {
    let dir = setup("msafile_stdin", &[]);
    let input = ">a\nACDEFGHIKL\n>b\nACDEFGHIKL\n";
    let run = |program: &str, sub: Option<&str>, out: &str| {
        let mut cmd = Command::new(program);
        cmd.current_dir(&dir);
        if let Some(s) = sub {
            cmd.arg(s);
        }
        let mut child = cmd
            .args(["--amino", "--informat", "afa", out, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    };
    let c = run(&c_bin("hmmbuild"), None, "c.hmm");
    let r = run(hmmer(), Some("build"), "r.hmm");
    assert_eq!(c.status.code(), r.status.code());
    assert_eq!(
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(String::from_utf8_lossy(&r.stderr).contains("Failed to set model name"));
    assert_eq!(filtered(&c.stdout), filtered(&r.stdout));
}
