//! Byte-level parity with the C binaries for names, accessions and
//! descriptions that contain multibyte UTF-8.
//!
//! C pads (`%-*s`, `%*s`) and truncates (`%.*s`) by bytes. A description cut
//! inside a multibyte character comes out as partial bytes, so the outputs
//! here are compared as raw bytes, never as `String`s.
#![cfg(feature = "cli")]

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> &'static str {
    env!("CARGO_MANIFEST_DIR")
}

fn c_bin(name: &str) -> PathBuf {
    let src = Path::new(root()).join("hmmer/src").join(name);
    if src.exists() {
        src
    } else {
        Path::new(root()).join("hmmer/easel/miniapps").join(name)
    }
}

fn tutorial(name: &str) -> String {
    std::fs::read_to_string(Path::new(root()).join("hmmer/tutorial").join(name)).unwrap()
}

/// Inputs shared by the tests, written once into a temporary directory.
struct Fixture {
    dir: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();

        // Targets: globins45 with multibyte names and descriptions of growing
        // length, so the 120-column report cuts some of them mid-character.
        let mut fa = String::new();
        for (i, rec) in tutorial("globins45.fa").split('>').skip(1).enumerate() {
            let (hdr, seq) = rec.split_once('\n').unwrap();
            let name = hdr.split_whitespace().next().unwrap();
            let name = match i % 4 {
                0 => format!("séq_β{i}{name}"),
                1 => format!("{name}_ü"),
                // Ten-byte PHYLIP names cut inside 'β' here.
                2 => format!("ABCDEFGHIβ{i}"),
                _ => name.to_string(),
            };
            let desc = format!("desc ünïcödé {} ✓ end", "β".repeat(i));
            fa.push_str(&format!(">{name} {desc}\n{seq}"));
        }
        std::fs::write(p.join("t.fa"), fa).unwrap();

        // Query HMM with multibyte NAME, ACC and a long DESC.
        let q = tutorial("globins4.hmm").replacen(
            "NAME  globins4\n",
            "NAME  glöbins4_β\nACC   GLβ0001.1\nDESC  Glöbin fämily ✓ with a rather long description to force truncation βββ ünïcödé\n",
            1,
        );
        std::fs::write(p.join("q.hmm"), &q).unwrap();
        let fn3 = tutorial("fn3.hmm")
            .replacen("NAME  fn3\n", "NAME  fn3_ünï\n", 1)
            .replacen("ACC   PF00041.13\n", "ACC   PFü0041.13\n", 1)
            .replacen(
                "DESC  Fibronectin type III domain\n",
                &format!(
                    "DESC  Fibronectin typé III domain ✓ {} ünïcödé ending text\n",
                    "β".repeat(47)
                ),
                1,
            );
        let pk = tutorial("Pkinase.hmm")
            .replacen("NAME  Pkinase\n", "NAME  Pkinäse\n", 1)
            .replacen(
                "DESC  Protein kinase domain\n",
                &format!(
                    "DESC  Prötein kinase domain ✓ {} zz ünïcödé ending\n",
                    "β".repeat(48)
                ),
                1,
            );
        std::fs::write(p.join("db.hmm"), format!("{fn3}{pk}{q}")).unwrap();
        let st = Command::new(c_bin("hmmpress"))
            .arg("db.hmm")
            .current_dir(p)
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "{}",
            String::from_utf8_lossy(&st.stderr)
        );

        // Query sequences: 7LESS_DROME (hits fn3 and Pkinase) and HBB_HUMAN,
        // both renamed.
        let fasta = |src: &str, header: &str| -> String {
            let out = Command::new(c_bin("esl-reformat"))
                .args(["fasta", &format!("{}/hmmer/tutorial/{src}", root())])
                .output()
                .unwrap();
            assert!(out.status.success());
            let text = String::from_utf8(out.stdout).unwrap();
            let (_, seq) = text.split_once('\n').unwrap();
            format!("{header}\n{seq}")
        };
        std::fs::write(
            p.join("qseq.fa"),
            fasta(
                "7LESS_DROME",
                &format!(
                    ">séq_β7LESS ünïcödé descriptiön ✓ that goes on and on {} more",
                    "β".repeat(41)
                ),
            ),
        )
        .unwrap();
        std::fs::write(
            p.join("hbb.fa"),
            fasta("HBB_HUMAN", ">HBB_hümän_β query ünïcödé"),
        )
        .unwrap();

        std::fs::create_dir(p.join("c")).unwrap();
        std::fs::create_dir(p.join("r")).unwrap();
        Fixture { dir }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Run the C program in `c/` and `hmmer <program>` in `r/` with the same
    /// arguments; input paths are relative to those directories.
    fn run_both(&self, program: &str, args: &[&str]) -> (Vec<u8>, Vec<u8>) {
        let c = Command::new(c_bin(program))
            .args(args)
            .current_dir(self.path().join("c"))
            .output()
            .unwrap();
        assert!(
            c.status.success(),
            "C {program} {args:?}: {}",
            String::from_utf8_lossy(&c.stderr)
        );
        let r = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg(program)
            .args(args)
            .current_dir(self.path().join("r"))
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "Rust {program} {args:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        (c.stdout, r.stdout)
    }

    fn read_pair(&self, file: &str) -> (Vec<u8>, Vec<u8>) {
        (
            std::fs::read(self.path().join("c").join(file)).unwrap(),
            std::fs::read(self.path().join("r").join(file)).unwrap(),
        )
    }
}

/// Drop the lines that legitimately differ between runs (timing, date,
/// working directory, command line, program banner of the table footer).
fn stable_lines(bytes: &[u8]) -> Vec<&[u8]> {
    const SKIP: &[&[u8]] = &[
        b"# CPU time",
        b"# Mc/sec",
        b"# Current dir",
        b"# Date",
        b"# Option settings",
        b"# Program",
        b"# Version",
    ];
    bytes
        .split(|&b| b == b'\n')
        .filter(|line| !SKIP.iter().any(|p| line.starts_with(p)))
        .collect()
}

fn assert_same_bytes(what: &str, c: &[u8], r: &[u8]) {
    let (c_lines, r_lines) = (stable_lines(c), stable_lines(r));
    if c_lines != r_lines {
        let first = c_lines
            .iter()
            .zip(&r_lines)
            .position(|(a, b)| a != b)
            .unwrap_or(c_lines.len().min(r_lines.len()));
        panic!(
            "{what}: output differs from C at line {}\n  C: {:?}\n  R: {:?}",
            first + 1,
            c_lines.get(first).map(|l| String::from_utf8_lossy(l)),
            r_lines.get(first).map(|l| String::from_utf8_lossy(l)),
        );
    }
}

#[test]
fn hmmsearch_reports_and_tables_pad_and_cut_by_bytes() {
    let fx = Fixture::new();
    for extra in [
        &[][..],
        &["--acc"][..],
        &["--textw", "140"][..],
        &["--notextw"][..],
    ] {
        let mut args = vec![
            "-o",
            "out",
            "--tblout",
            "tbl",
            "--domtblout",
            "dom",
            "--pfamtblout",
            "pfam",
        ];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["../q.hmm", "../t.fa"]);
        fx.run_both("hmmsearch", &args);
        for f in ["out", "tbl", "dom", "pfam"] {
            let (c, r) = fx.read_pair(f);
            assert_same_bytes(&format!("hmmsearch {extra:?} {f}"), &c, &r);
        }
        if extra.is_empty() {
            // The default report cuts at least one description inside a
            // multibyte character: C writes the partial bytes.
            let (c, _) = fx.read_pair("out");
            assert!(std::str::from_utf8(&c).is_err(), "no mid-character cut");
        }
    }
}

#[test]
fn hmmsearch_and_phmmer_alignment_output_pad_by_bytes() {
    let fx = Fixture::new();
    fx.run_both("hmmsearch", &["-A", "hs.sto", "../q.hmm", "../t.fa"]);
    let (c, r) = fx.read_pair("hs.sto");
    assert_same_bytes("hmmsearch -A", &c, &r);

    for extra in [&[][..], &["--acc"][..]] {
        let mut args = vec!["-o", "out", "--tblout", "tbl", "--domtblout", "dom"];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["../hbb.fa", "../t.fa"]);
        fx.run_both("phmmer", &args);
        for f in ["out", "tbl", "dom"] {
            let (c, r) = fx.read_pair(f);
            assert_same_bytes(&format!("phmmer {extra:?} {f}"), &c, &r);
        }
    }
    fx.run_both("phmmer", &["-A", "ph.sto", "../hbb.fa", "../t.fa"]);
    let (c, r) = fx.read_pair("ph.sto");
    assert_same_bytes("phmmer -A", &c, &r);
}

#[test]
fn hmmscan_reports_and_tables_pad_and_cut_by_bytes() {
    let fx = Fixture::new();
    for extra in [&[][..], &["--acc"][..]] {
        let mut args = vec![
            "-o",
            "out",
            "--tblout",
            "tbl",
            "--domtblout",
            "dom",
            "--pfamtblout",
            "pfam",
        ];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["../db.hmm", "../qseq.fa"]);
        fx.run_both("hmmscan", &args);
        for f in ["out", "tbl", "dom", "pfam"] {
            let (c, r) = fx.read_pair(f);
            assert_same_bytes(&format!("hmmscan {extra:?} {f}"), &c, &r);
        }
    }
}

#[test]
fn hmmstat_and_hmmbuild_pad_names_by_bytes() {
    let fx = Fixture::new();
    let (c, r) = fx.run_both("hmmstat", &["../db.hmm"]);
    assert_same_bytes("hmmstat", &c, &r);

    let sto = tutorial("globins4.sto").replacen(
        "# STOCKHOLM 1.0\n",
        "# STOCKHOLM 1.0\n#=GF ID glöbins_β_ünï\n",
        1,
    );
    std::fs::write(fx.path().join("g.sto"), sto).unwrap();
    let (c, r) = fx.run_both("hmmbuild", &["out.hmm", "../g.sto"]);
    assert_same_bytes("hmmbuild summary", &c, &r);
}

#[test]
fn hmmalign_writers_pad_and_cut_names_by_bytes() {
    let fx = Fixture::new();
    for fmt in [
        "stockholm",
        "pfam",
        "a2m",
        "psiblast",
        "selex",
        "afa",
        "clustal",
        "clustallike",
        "phylip",
        "phylips",
    ] {
        let (c, r) = fx.run_both("hmmalign", &["--outformat", fmt, "../q.hmm", "../t.fa"]);
        assert_same_bytes(&format!("hmmalign --outformat {fmt}"), &c, &r);
        if fmt == "phylip" {
            // The ten-byte PHYLIP name field cuts 'β' in half.
            assert!(std::str::from_utf8(&c).is_err(), "no mid-character cut");
        }
    }
}

#[test]
fn hmmemit_alignment_pads_names_by_bytes() {
    let fx = Fixture::new();
    let (c, r) = fx.run_both("hmmemit", &["-a", "-N", "3", "--seed", "1", "../q.hmm"]);
    assert_same_bytes("hmmemit -a", &c, &r);
}

#[test]
fn nhmmer_report_and_tables_pad_and_cut_by_bytes() {
    let fx = Fixture::new();
    let p = fx.path();
    let made = tutorial("MADE1.hmm")
        .replacen("NAME  MADE1\n", "NAME  MÄDE1_β\n", 1)
        .replacen(
            "DESC  MADE1",
            &format!("DESC  MÄDE1 {} ünï", "β".repeat(33)),
            1,
        );
    std::fs::write(p.join("made.hmm"), made).unwrap();
    let dna = tutorial("dna_target.fa");
    let (hdr, rest) = dna.split_once('\n').unwrap();
    let name = hdr[1..].split_whitespace().next().unwrap();
    std::fs::write(
        p.join("dna.fa"),
        format!(
            ">{name}_séq ünïcödé dna target ✓ {} tail\n{rest}",
            "β".repeat(45)
        ),
    )
    .unwrap();
    fx.run_both(
        "nhmmer",
        &[
            "-o",
            "out",
            "--tblout",
            "tbl",
            "--dfamtblout",
            "dfam",
            "../made.hmm",
            "../dna.fa",
        ],
    );
    for f in ["out", "tbl", "dfam"] {
        let (c, r) = fx.read_pair(f);
        assert_same_bytes(&format!("nhmmer {f}"), &c, &r);
    }

    // nhmmscan tables. (Its text report is not compared: the Rust query
    // header omits C's `Description:` line, a separate gap.)
    let st = Command::new(c_bin("hmmpress"))
        .arg("made.hmm")
        .current_dir(p)
        .output()
        .unwrap();
    assert!(st.status.success());
    fx.run_both(
        "nhmmscan",
        &[
            "--tblout",
            "stbl",
            "--dfamtblout",
            "sdfam",
            "../made.hmm",
            "../dna.fa",
        ],
    );
    for f in ["stbl", "sdfam"] {
        let (c, r) = fx.read_pair(f);
        assert_same_bytes(&format!("nhmmscan {f}"), &c, &r);
    }
}
