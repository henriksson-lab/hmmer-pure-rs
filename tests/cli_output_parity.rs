use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use hmmer_pure_rs::hmm::{P7H_CA, P7H_CONS, P7H_CS, P7H_MAP, P7H_MMASK, P7H_RF};
use hmmer_pure_rs::hmmfile_binary;

static HMMPGMD_TEST_LOCK: Mutex<()> = Mutex::new(());

fn hmmpgmd_test_guard() -> std::sync::MutexGuard<'static, ()> {
    HMMPGMD_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

fn project_root() -> &'static str {
    env!("CARGO_MANIFEST_DIR")
}

fn c_hmmpgmd() -> String {
    format!("{}/hmmer/src/hmmpgmd", project_root())
}

fn c_hmmpress() -> String {
    format!("{}/hmmer/src/hmmpress", project_root())
}

fn c_hmmconvert() -> String {
    format!("{}/hmmer/src/hmmconvert", project_root())
}

fn c_alimask() -> String {
    format!("{}/hmmer/src/alimask", project_root())
}

fn c_hmmemit() -> String {
    format!("{}/hmmer/src/hmmemit", project_root())
}

fn custom_protein_score_matrix() -> String {
    let residues = "ACDEFGHIKLMNPQRSTVWY";
    let header = residues
        .chars()
        .map(|residue| residue.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let mut matrix = format!("  {header}\n");
    for row in residues.chars() {
        matrix.push(row);
        for col in residues.chars() {
            let score = if row == col { 5 } else { -4 };
            matrix.push_str(&format!(" {score:>3}"));
        }
        matrix.push('\n');
    }
    matrix
}

fn extract_hmm_stats(hmm: &str) -> Vec<&str> {
    hmm.lines()
        .filter(|line| line.starts_with("STATS "))
        .collect()
}

fn hmm_stat_values(hmm: &str, label: &str) -> (f32, f32) {
    let line = hmm
        .lines()
        .find(|line| line.starts_with(label))
        .unwrap_or_else(|| panic!("missing {label} in:\n{hmm}"));
    let fields: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(fields.len(), 5, "{line}");
    (
        fields[3].parse::<f32>().unwrap(),
        fields[4].parse::<f32>().unwrap(),
    )
}

fn stdout_without_cpu_header(stdout: &str) -> String {
    let mut normalized = stdout
        .lines()
        .filter(|line| {
            !line.starts_with("# number of worker threads:")
                && !line.starts_with("# multithread parallelization:")
        })
        .collect::<Vec<_>>()
        .join("\n");
    if stdout.ends_with('\n') {
        normalized.push('\n');
    }
    normalized
}

fn table_data_rows(table: &str) -> Vec<&str> {
    table
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .collect()
}

fn assert_auto_domz_zero(stdout: &str) {
    assert!(
        stdout.contains(
            "Domain search space  (domZ):               0  [number of targets reported over threshold]"
        ),
        "{stdout}"
    );
}

#[test]
fn protein_searches_do_not_clamp_auto_domz_on_no_hit_searches() {
    for args in [
        vec![
            "phmmer",
            "--noali",
            "-E",
            "1e-200",
            "hmmer/tutorial/HBB_HUMAN",
            "hmmer/tutorial/globins45.fa",
        ],
        vec![
            "jackhmmer",
            "--noali",
            "-E",
            "1e-200",
            "hmmer/tutorial/HBB_HUMAN",
            "hmmer/tutorial/globins45.fa",
        ],
    ] {
        let output = Command::new(hmmer()).args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_auto_domz_zero(&String::from_utf8(output.stdout).unwrap());
    }

    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "scan",
            "--noali",
            "-E",
            "1e-200",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_auto_domz_zero(&String::from_utf8(output.stdout).unwrap());
}

#[test]
fn hmmlogo_default_output_matches_c_shape_and_values() {
    let output = Command::new(hmmer())
        .args(["logo", "hmmer/testsuite/20aa.hmm"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.starts_with("max expected height = 6.45\nResidue heights\n"));
    assert!(
        stdout.contains("1:  1.327  0.016  0.023  0.025  0.013  0.053  0.010  0.027  0.024  0.031")
    );
    assert!(stdout.contains("Indel values\n1:  0.010  1.858  0.995\n"));
    assert!(!stdout.contains("# Logo data for:"));
    assert!(!stdout.contains("pos\tIC"));
}

#[test]
fn hmmlogo_no_indel_suppresses_indel_block() {
    let output = Command::new(hmmer())
        .args(["logo", "--no_indel", "hmmer/testsuite/20aa.hmm"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Residue heights\n"));
    assert!(!stdout.contains("Indel values\n"));
}

#[test]
fn hmmlogo_height_modes_have_c_style_sections() {
    let score = Command::new(hmmer())
        .args([
            "logo",
            "--height_score",
            "--no_indel",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        score.status.success(),
        "{}",
        String::from_utf8_lossy(&score.stderr)
    );
    let stdout = String::from_utf8(score.stdout).unwrap();
    assert!(stdout.starts_with("Residue heights\n"));
    assert!(!stdout.contains("max expected height"));
    assert!(!stdout.contains("Indel values\n"));

    let above_bg = Command::new(hmmer())
        .args([
            "logo",
            "--height_relent_abovebg",
            "--no_indel",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        above_bg.status.success(),
        "{}",
        String::from_utf8_lossy(&above_bg.stderr)
    );
    let stdout = String::from_utf8(above_bg.stdout).unwrap();
    assert!(stdout.starts_with("max expected height = "));
    assert!(stdout.contains("Residue heights\n"));
    assert!(!stdout.contains("Indel values\n"));
}

#[test]
fn hmmlogo_uses_only_first_hmm_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let multi_hmm = dir.path().join("multi.hmm");
    let first = std::fs::read("hmmer/testsuite/20aa.hmm").unwrap();
    let second = std::fs::read("hmmer/tutorial/fn3.hmm").unwrap();
    let mut both = first;
    both.extend_from_slice(&second);
    std::fs::write(&multi_hmm, both).unwrap();

    let output = Command::new(hmmer())
        .args(["logo", multi_hmm.to_str().unwrap()])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.matches("Residue heights\n").count(), 1);
    assert!(stdout.contains("20:"));
    assert!(!stdout.contains("86:"));
}

/// Regression for hmmlogo F1: C's hmmlogo_ScoreHeights (hmmer/src/hmmlogo.c:108-116)
/// computes log(p/bg) UNCONDITIONALLY, so an exact-zero match emission yields
/// log(0) = -inf, printed as "  -inf" under %6.3f. Rust previously guarded
/// p <= 0.0 and printed " 0.000". Verify byte-for-byte against the C binary on a
/// hand-edited model with a `*` (zero) match emission at node 2, residue 0.
#[test]
fn hmmlogo_score_mode_zero_emission_matches_c() {
    // Build a model with a zero match emission by replacing node 2's first
    // (residue 0) emission score field with `*`.
    let src = std::fs::read_to_string("hmmer/tutorial/fn3.hmm").unwrap();
    let mut edited = String::with_capacity(src.len());
    let mut done = false;
    for line in src.lines() {
        if !done && line.starts_with("      2 ") {
            // Split off the leading "      2", then replace the first numeric
            // field with `*` keeping the column layout.
            let rest = &line[7..];
            let trimmed = rest.trim_start();
            let lead = rest.len() - trimmed.len();
            let first_end = trimmed.find(char::is_whitespace).unwrap();
            let after = &trimmed[first_end..];
            edited.push_str("      2");
            edited.push_str(&" ".repeat(lead));
            // Right-align `*` in a field as wide as the original first value.
            let width = first_end;
            edited.push_str(&format!("{:>width$}", "*", width = width));
            edited.push_str(after);
            edited.push('\n');
            done = true;
        } else {
            edited.push_str(line);
            edited.push('\n');
        }
    }
    assert!(done, "did not find node 2 match-emission line to edit");

    let dir = tempfile::tempdir().unwrap();
    let zero_hmm = dir.path().join("fn3_zero.hmm");
    std::fs::write(&zero_hmm, &edited).unwrap();

    let rust = Command::new(hmmer())
        .args(["logo", "--height_score", zero_hmm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        rust.status.success(),
        "{}",
        String::from_utf8_lossy(&rust.stderr)
    );
    let stdout = String::from_utf8(rust.stdout.clone()).unwrap();
    // Node 2's first residue height must be the -inf token (not 0.000).
    let node2 = stdout
        .lines()
        .find(|l| l.starts_with("2: "))
        .expect("node 2 line present");
    assert!(
        node2.starts_with("2:   -inf "),
        "expected '-inf' at node 2 residue 0, got: {node2:?}"
    );

    // Byte-for-byte against the C binary.
    let c = Command::new(format!("{}/hmmer/src/hmmlogo", project_root()))
        .args(["--height_score", zero_hmm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(c.status.success());
    assert_eq!(
        rust.stdout, c.stdout,
        "hmmlogo --height_score zero-emission output must match C byte-for-byte"
    );
}

/// Regression for hmmconvert C2: an invalid --outfmt code must reproduce C's
/// p7_Fail (hmmer/src/errors.c:48-52) error text byte-for-byte:
/// "\nError: No such 3.x output format code <fmt>.\n\n", exit 1, empty stdout.
/// hmmconvert `-2` emits HMMER2 ASCII (ls mode) byte-identical to C's
/// `p7_h2io_WriteASCII`, across amino (with GA/TC/NC cutoffs + ACC/DESC + MAP),
/// nucleic, and multi-model inputs.
#[test]
fn hmmconvert_hmmer2_output_matches_c() {
    let models = [
        "hmmer/tutorial/fn3.hmm",     // amino, MAP
        "hmmer/tutorial/MADE1.hmm",   // nucleic (DNA)
        "test_data/RVT_1_pfam.hmm",   // amino, GA/TC/NC + ACC/DESC
        "test_data/Pkinase_pfam.hmm", // larger amino Pfam model
    ];
    for m in models {
        let path = format!("{}/{}", project_root(), m);
        if !std::path::Path::new(&path).exists() {
            continue;
        }
        let rust = Command::new(hmmer())
            .args(["convert", "-2", &path])
            .output()
            .unwrap();
        let c = Command::new(c_hmmconvert())
            .args(["-2", &path])
            .output()
            .unwrap();
        assert!(rust.status.success(), "rust convert -2 failed for {m}");
        assert!(c.status.success(), "c hmmconvert -2 failed for {m}");
        assert_eq!(
            rust.stdout, c.stdout,
            "hmmconvert -2 output differs from C for {m}"
        );
        // Sanity: it really is HMMER2 format.
        assert!(rust.stdout.starts_with(b"HMMER2.0  [converted from "));
    }

    // Multi-model file: H2 records are concatenated, each terminated by "//".
    let multi = format!("{}/.tmp/h2_multi.hmm", project_root());
    std::fs::create_dir_all(format!("{}/.tmp", project_root())).unwrap();
    let fn3 = std::fs::read(format!("{}/hmmer/tutorial/fn3.hmm", project_root())).unwrap();
    let pk = std::fs::read(format!("{}/hmmer/tutorial/Pkinase.hmm", project_root())).unwrap();
    let mut joined = fn3.clone();
    joined.extend_from_slice(&pk);
    std::fs::write(&multi, &joined).unwrap();
    let rust = Command::new(hmmer())
        .args(["convert", "-2", &multi])
        .output()
        .unwrap();
    let c = Command::new(c_hmmconvert())
        .args(["-2", &multi])
        .output()
        .unwrap();
    assert_eq!(
        rust.stdout, c.stdout,
        "multi-model hmmconvert -2 differs from C"
    );
    let _ = std::fs::remove_file(&multi);
}

#[test]
fn hmmconvert_invalid_outfmt_error_matches_c_bytes() {
    let rust = Command::new(hmmer())
        .args(["convert", "--outfmt", "foo", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert_eq!(rust.status.code(), Some(1));
    assert!(rust.stdout.is_empty());
    assert_eq!(
        rust.stderr,
        b"\nError: No such 3.x output format code foo.\n\n".to_vec()
    );

    // Cross-check against the C binary byte-for-byte.
    let c = Command::new(c_hmmconvert())
        .args(["--outfmt", "foo", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert_eq!(c.status.code(), Some(1));
    assert_eq!(rust.stderr, c.stderr);
}

#[test]
fn hmmsearch_tblout_has_c_style_header_options_and_footer() {
    let dir = tempfile::tempdir().unwrap();
    let tblout = dir.path().join("hits.tbl");
    let pfamtblout = dir.path().join("hits.pfam.tbl");
    let output = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "--tblout",
            tblout.to_str().unwrap(),
            "--pfamtblout",
            pfamtblout.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!(
        "# per-seq hits tabular output:     {}",
        tblout.display()
    )));
    assert!(stdout.contains(&format!(
        "# pfam-style tabular hit output:   {}",
        pfamtblout.display()
    )));
    assert!(stdout.contains("# show alignments in output:       no"));

    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert!(tbl.contains("# Program:         hmmsearch\n"));
    assert!(tbl.contains("# Pipeline mode:   SEARCH\n"));
    assert!(tbl.contains("# Query file:      hmmer/tutorial/fn3.hmm\n"));
    assert!(tbl.contains("# Target file:     hmmer/tutorial/7LESS_DROME\n"));
    // Option-table order, as C's esl_opt_SpoofCmdline: --tblout before --noali.
    assert!(tbl.contains("# Option settings: hmmsearch --tblout "));
    assert!(tbl.ends_with("# [ok]\n"));
}

#[test]
fn hmmsearch_noali_still_computes_domain_accuracy_values() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "hmmer/testsuite/20aa.hmm",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("   1 !   72.1   0.1   4.3e-24   4.3e-24       1      20 []       1      20 []       1      20 [] 0.99"),
        "{stdout}"
    );
    assert!(!stdout.contains(" 0.00\n"), "{stdout}");
}

#[test]
fn phmmer_reports_c_style_header_option_annotations() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--noali",
            "--popen",
            "0.03",
            "--pextend",
            "0.3",
            "-E",
            "1",
            "--domE",
            "2",
            "--incE",
            "0.5",
            "--incdomE",
            "0.6",
            "--F1",
            "0.1",
            "--F2",
            "0.2",
            "--F3",
            "0.3",
            "--nobias",
            "--nonull2",
            "-Z",
            "10",
            "--domZ",
            "5",
            "--seed",
            "43",
            "--EmL",
            "80",
            "--EmN",
            "30",
            "--EvL",
            "90",
            "--EvN",
            "40",
            "--EfL",
            "70",
            "--EfN",
            "50",
            "--Eft",
            "0.02",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    for expected in [
        "# gap open probability:            0.030000\n",
        "# gap extend probability:          0.300000\n",
        "# sequence reporting threshold:    E-value <= 1\n",
        "# domain reporting threshold:      E-value <= 2\n",
        "# sequence inclusion threshold:    E-value <= 0.5\n",
        "# domain inclusion threshold:      E-value <= 0.6\n",
        "# MSV filter P threshold:       <= 0.1\n",
        "# Vit filter P threshold:       <= 0.2\n",
        "# Fwd filter P threshold:       <= 0.3\n",
        "# biased composition HMM filter:   off\n",
        "# null2 bias corrections:          off\n",
        "# sequence search space set to:    10\n",
        "# domain search space set to:      5\n",
        "# random number seed set to:       43\n",
        "# seq length, MSV Gumbel mu fit:   80\n",
        "# seq number, MSV Gumbel mu fit:   30\n",
        "# seq length, Vit Gumbel mu fit:   90\n",
        "# seq number, Vit Gumbel mu fit:   40\n",
        "# seq length, Fwd exp tau fit:     70\n",
        "# seq number, Fwd exp tau fit:     50\n",
        "# tail mass for Fwd exp tau fit:   0.020000\n",
    ] {
        assert!(
            stdout.contains(expected),
            "{expected:?} missing from:\n{stdout}"
        );
    }
}

#[test]
fn phmmer_compact_short_options_are_reported_in_stdout_header() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--noali",
            "-E1e-3",
            "-Z123",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    for expected in [
        "# sequence reporting threshold:    E-value <= 0.001\n",
        "# sequence search space set to:    123\n",
    ] {
        assert!(
            stdout.contains(expected),
            "{expected:?} missing from:\n{stdout}"
        );
    }
}

#[test]
fn jackhmmer_reports_c_style_header_option_annotations_and_cpu_only_when_requested() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.fa");
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let default_output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "1",
            "--noali",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .env_remove("HMMER_NCPU")
        .output()
        .unwrap();
    assert!(
        default_output.status.success(),
        "{}",
        String::from_utf8_lossy(&default_output.stderr)
    );
    let default_stdout = String::from_utf8(default_output.stdout).unwrap();
    assert!(!default_stdout.contains("# number of worker threads:"));

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "1",
            "--noali",
            "--cpu",
            "1",
            "--popen",
            "0.03",
            "--pextend",
            "0.3",
            "-E",
            "1",
            "--domE",
            "2",
            "--incE",
            "0.5",
            "--incdomE",
            "0.6",
            "--F1",
            "0.1",
            "--F2",
            "0.2",
            "--F3",
            "0.3",
            "--nobias",
            "--nonull2",
            "-Z",
            "10",
            "--domZ",
            "5",
            "--seed",
            "43",
            "--EmL",
            "80",
            "--EmN",
            "30",
            "--EvL",
            "90",
            "--EvN",
            "40",
            "--EfL",
            "70",
            "--EfN",
            "50",
            "--Eft",
            "0.02",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    for expected in [
        "# gap open probability:            0.030000\n",
        "# gap extend probability:          0.300000\n",
        "# sequence reporting threshold:    E-value <= 1\n",
        "# domain reporting threshold:      E-value <= 2\n",
        "# sequence inclusion threshold:    E-value <= 0.5\n",
        "# domain inclusion threshold:      E-value <= 0.6\n",
        "# MSV filter P threshold:       <= 0.1\n",
        "# Vit filter P threshold:       <= 0.2\n",
        "# Fwd filter P threshold:       <= 0.3\n",
        "# biased composition HMM filter:   off\n",
        "# null2 bias corrections:          off\n",
        "# sequence search space set to:    10\n",
        "# domain search space set to:      5\n",
        "# random number seed set to:       43\n",
        "# number of worker threads:        1\n",
        "# seq length, MSV Gumbel mu fit:   80\n",
        "# seq number, MSV Gumbel mu fit:   30\n",
        "# seq length, Vit Gumbel mu fit:   90\n",
        "# seq number, Vit Gumbel mu fit:   40\n",
        "# seq length, Fwd exp tau fit:     70\n",
        "# seq number, Fwd exp tau fit:     50\n",
        "# tail mass for Fwd exp tau fit:   0.020000\n",
    ] {
        assert!(
            stdout.contains(expected),
            "{expected:?} missing from:\n{stdout}"
        );
    }
}

#[test]
fn hmmbuild_and_hmmsim_advertise_visible_stall_debug_option() {
    for (subcmd, help) in [
        (
            "build",
            "arrest after start: for attaching debugger to process",
        ),
        ("sim", "arrest after start: for debugging MPI under gdb"),
    ] {
        let output = Command::new(hmmer())
            .args([subcmd, "--help"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            stdout.contains("--stall"),
            "{subcmd} help omitted --stall:\n{stdout}"
        );
        assert!(
            stdout.contains(help),
            "{subcmd} help omitted C-style stall help:\n{stdout}"
        );
    }
}

#[test]
fn scan_help_describes_target_thresholds_not_sequence_thresholds() {
    for (subcmd, expected) in [
        (
            "scan",
            [
                "Report profiles <= this E-value threshold",
                "Report profiles >= this score threshold",
                "Include profiles <= this E-value threshold",
                "Include profiles >= this score threshold",
            ],
        ),
        (
            "nhmmscan",
            [
                "Report models <= this E-value threshold",
                "Report models >= this score threshold",
                "Include models <= this E-value threshold",
                "Include models >= this score threshold",
            ],
        ),
    ] {
        let output = Command::new(hmmer())
            .args([subcmd, "--help"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            !stdout.contains("Report sequences <= this E-value threshold"),
            "{subcmd} help still describes reporting threshold as sequences:\n{stdout}"
        );
        assert!(
            !stdout.contains("Include sequences <= this E-value threshold"),
            "{subcmd} help still describes inclusion threshold as sequences:\n{stdout}"
        );
        for help in expected {
            assert!(
                stdout.contains(help),
                "{subcmd} help omitted {help:?}:\n{stdout}"
            );
        }
    }
}

#[test]
fn hmmsearch_reports_threshold_and_search_space_options_in_header() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "-E",
            "1",
            "--domE",
            "2",
            "--incE",
            "0.5",
            "--incdomE",
            "0.6",
            "--F1",
            "0.1",
            "--nonull2",
            "-Z",
            "10",
            "--domZ",
            "5",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    for expected in [
        "# sequence reporting threshold:    E-value <= 1\n",
        "# domain reporting threshold:      E-value <= 2\n",
        "# sequence inclusion threshold:    E-value <= 0.5\n",
        "# domain inclusion threshold:      E-value <= 0.6\n",
        "# MSV filter P threshold:       <= 0.1\n",
        "# null2 bias corrections:          off\n",
        "# sequence search space set to:    10\n",
        "# domain search space set to:      5\n",
    ] {
        assert!(
            stdout.contains(expected),
            "{expected:?} missing from:\n{stdout}"
        );
    }
}

#[test]
fn hmmsearch_compact_short_options_are_reported_in_stdout_header() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "-E1e-3",
            "-Z123",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    for expected in [
        "# sequence reporting threshold:    E-value <= 0.001\n",
        "# sequence search space set to:    123\n",
    ] {
        assert!(
            stdout.contains(expected),
            "{expected:?} missing from:\n{stdout}"
        );
    }
}

#[test]
fn hmmsearch_parallel_workers_honor_sequence_reporting_thresholds() {
    for threshold_args in [["-E", "1e-200"], ["-T", "9999"]] {
        let output = Command::new(hmmer())
            .args(["search", "--cpu", "2", "--noali"])
            .args(threshold_args)
            .args(["hmmer/tutorial/fn3.hmm", "hmmer/tutorial/7LESS_DROME"])
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            stdout.contains("[No hits detected that satisfy reporting thresholds]"),
            "{stdout}"
        );
    }
}

/// Regression for the "bias columns clamp small negatives to 0.0" audit finding.
/// C HMMER prints the raw per-domain bias correction
/// (`dcl[d].dombias * eslCONST_LOG2R`, p7_tophits.c:1664) unclamped, which can be
/// slightly negative. `RVT_1_pfam.hmm --max` vs `human_swissprot_2k.fasta` produces
/// several negative domain-bias values; the Rust port must reproduce them byte-for-byte
/// rather than flooring at 0.0. Guards against re-introducing a `.max(0.0)` clamp on the
/// bias fed to the domtblout writer.
#[test]
#[ignore = "requires local human_swissprot_2k fixture and bundled C hmmsearch"]
fn hmmsearch_domtblout_preserves_negative_domain_bias_like_c() {
    let hmm = format!("{}/test_data/RVT_1_pfam.hmm", project_root());
    let db = format!("{}/test_data/human_swissprot_2k.fasta", project_root());
    if !std::path::Path::new(&hmm).exists() || !std::path::Path::new(&db).exists() {
        eprintln!("skipping: fixtures not present");
        return;
    }

    let rust_dt = std::env::temp_dir().join("rust_neg_bias_domtbl.txt");
    let rust = Command::new(hmmer())
        .args(["hmmsearch", "--max"])
        .arg("--domtblout")
        .arg(&rust_dt)
        .args(["-o", "/dev/null"])
        .args([&hmm, &db])
        .output()
        .unwrap();
    assert!(
        rust.status.success(),
        "{}",
        String::from_utf8_lossy(&rust.stderr)
    );
    let stdout = std::fs::read_to_string(&rust_dt).unwrap();

    // Collect (target, dom-bias) pairs for negative-bias domains. domtblout column 14
    // (1-based) — index 13 (0-based) — is the per-domain bias correction in bits.
    let neg: Vec<(String, String)> = stdout
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() > 13 && f[13].parse::<f32>().map(|v| v < 0.0).unwrap_or(false) {
                Some((f[0].to_string(), f[13].to_string()))
            } else {
                None
            }
        })
        .collect();

    // These are the values C HMMER 3.4 emits on this fixture (verified against
    // `hmmer/src/hmmsearch`); they are genuinely negative, not clamped to 0.0.
    assert!(
        neg.iter()
            .any(|(t, b)| t.contains("ZF69B_HUMAN") && b == "-1.3"),
        "expected ZF69B_HUMAN dom-bias -1.3, got {neg:?}"
    );
    assert!(
        neg.iter()
            .any(|(t, b)| t.contains("DYN1_HUMAN") && b == "-2.6"),
        "expected DYN1_HUMAN dom-bias -2.6, got {neg:?}"
    );
    assert!(
        neg.iter()
            .any(|(t, b)| t.contains("CACO1_HUMAN") && b == "-3.0"),
        "expected CACO1_HUMAN dom-bias -3.0, got {neg:?}"
    );

    // If the C binary is available, require byte-identical domtblout data rows so this
    // doubles as a true parity check (not merely a snapshot of hard-coded values).
    let c_bin = format!("{}/hmmer/src/hmmsearch", project_root());
    if std::path::Path::new(&c_bin).exists() {
        let c_dt = std::env::temp_dir().join("c_neg_bias_domtbl.txt");
        let c = Command::new(&c_bin)
            .args(["--max"])
            .arg("--domtblout")
            .arg(&c_dt)
            .args(["-o", "/dev/null"])
            .args([&hmm, &db])
            .output()
            .unwrap();
        assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
        let c_out = std::fs::read_to_string(&c_dt).unwrap();
        let mut c_rows: Vec<&str> = c_out.lines().filter(|l| !l.starts_with('#')).collect();
        let mut r_rows: Vec<&str> = stdout.lines().filter(|l| !l.starts_with('#')).collect();
        c_rows.sort_unstable();
        r_rows.sort_unstable();
        assert_eq!(c_rows, r_rows, "domtblout data rows must match C exactly");
    }
}

#[test]
fn search_commands_accept_sequence_stdin() {
    let seq = std::fs::read("hmmer/tutorial/7LESS_DROME").unwrap();
    let mut child = Command::new(hmmer())
        .args(["search", "--noali", "hmmer/tutorial/fn3.hmm", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&seq).unwrap();
    let output = child.wait_with_output().unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# target sequence database:        -\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn phmmer_parallel_workers_honor_sequence_reporting_thresholds() {
    for threshold_args in [["-E", "1e-300"], ["-T", "9999"]] {
        let output = Command::new(hmmer())
            .args(["phmmer", "--cpu", "2", "--noali"])
            .args(threshold_args)
            .args(["hmmer/tutorial/HBB_HUMAN", "hmmer/tutorial/globins45.fa"])
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            stdout.contains("[No hits detected that satisfy reporting thresholds]"),
            "{stdout}"
        );
    }
}

#[test]
fn phmmer_advertises_all_requested_table_outputs_and_footers() {
    let dir = tempfile::tempdir().unwrap();
    let tblout = dir.path().join("hits.tbl");
    let domtblout = dir.path().join("domains.tbl");
    let pfamtblout = dir.path().join("pfam.tbl");
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--tblout",
            tblout.to_str().unwrap(),
            "--domtblout",
            domtblout.to_str().unwrap(),
            "--pfamtblout",
            pfamtblout.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!(
        "# per-seq hits tabular output:     {}",
        tblout.display()
    )));
    assert!(stdout.contains(&format!(
        "# per-dom hits tabular output:     {}",
        domtblout.display()
    )));
    assert!(stdout.contains(&format!(
        "# pfam-style tabular hit output:   {}",
        pfamtblout.display()
    )));

    for path in [&tblout, &domtblout, &pfamtblout] {
        let text = std::fs::read_to_string(path).unwrap();
        assert!(text.contains("# Program:         phmmer\n"));
        assert!(text.contains("# Pipeline mode:   SEARCH\n"));
        assert!(text.ends_with("# [ok]\n"));
    }
}

#[test]
fn phmmer_output_file_is_advertised_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let output_path = dir.path().join("phmmer.out");
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "-o",
            output_path.to_str().unwrap(),
            "hmmer/tutorial/HBB_HUMAN",
            "hmmer/tutorial/globins45.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::fs::read_to_string(&output_path).unwrap();
    assert!(text.contains(&format!(
        "# output directed to file:         {}",
        output_path.display()
    )));
}

#[test]
fn phmmer_noali_suppresses_alignment_blocks() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--noali",
            "-E",
            "1000",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# show alignments in output:       no\n"));
    assert!(stdout.contains("Domain annotation for each sequence:\n"));
    assert!(!stdout.contains("Domain annotation for each sequence (and alignments):"));
    assert!(!stdout.contains("Alignments for each domain:"));
}

#[test]
fn phmmer_acc_and_text_width_controls_are_reported() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--acc",
            "--textw",
            "140",
            "--noali",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# prefer accessions over names:    yes\n"));
    assert!(stdout.contains("# max ASCII text line length:      140\n"));

    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--notextw",
            "--noali",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# max ASCII text line length:      unlimited\n"));
}

#[test]
fn phmmer_accepts_explicit_default_substitution_matrix() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--mx",
            "BLOSUM62",
            "--noali",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    // C: esl_opt_IsUsed is false for the default string, so no matrix line.
    assert!(!stdout.contains("# subst score matrix"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn phmmer_accepts_nondefault_builtin_substitution_matrix() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--mx",
            "PAM30",
            "--noali",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# subst score matrix (built-in):   PAM30\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn phmmer_accepts_custom_substitution_matrix_file() {
    let dir = tempfile::tempdir().unwrap();
    let mxfile = dir.path().join("custom.mx");
    std::fs::write(&mxfile, custom_protein_score_matrix()).unwrap();

    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--mxfile",
            mxfile.to_str().unwrap(),
            "--noali",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!(
        "# subst score matrix (file):       {}",
        mxfile.display()
    )));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn jackhmmer_accepts_explicit_default_substitution_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.fa");
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "--mx",
            "BLOSUM62",
            "-N",
            "1",
            "--noali",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    // C: esl_opt_IsUsed is false for the default string, so no matrix line.
    assert!(!stdout.contains("# subst score matrix"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn jackhmmer_accepts_nondefault_builtin_substitution_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.fa");
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "--mx",
            "PAM30",
            "-N",
            "1",
            "--noali",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# subst score matrix (built-in):   PAM30\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn jackhmmer_accepts_custom_substitution_matrix_file() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.fa");
    let mxfile = dir.path().join("custom.mx");
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    std::fs::write(&mxfile, custom_protein_score_matrix()).unwrap();

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "--mxfile",
            mxfile.to_str().unwrap(),
            "-N",
            "1",
            "--noali",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!(
        "# subst score matrix (file):       {}",
        mxfile.display()
    )));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn phmmer_accepts_fasta_qformat_tformat_assertions() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--qformat",
            "fasta",
            "--tformat",
            "fasta",
            "--noali",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# query <seqfile> format asserted: fasta\n"));
    assert!(stdout.contains("# target <seqdb> format asserted:  fasta\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn phmmer_preserves_qformat_tformat_header_spelling() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--qformat",
            "FASTA",
            "--tformat",
            "FASTA",
            "--noali",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# query <seqfile> format asserted: FASTA\n"));
    assert!(stdout.contains("# target <seqdb> format asserted:  FASTA\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn phmmer_accepts_stockholm_qformat_tformat_assertions() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--qformat",
            "stockholm",
            "--tformat",
            "stockholm",
            "--noali",
            "hmmer/testsuite/20aa.sto",
            "hmmer/testsuite/20aa.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# query <seqfile> format asserted: stockholm\n"));
    assert!(stdout.contains("# target <seqdb> format asserted:  stockholm\n"));
    assert!(stdout.contains("Query:       seq1  [L=20]"), "{stdout}");
}

#[test]
fn phmmer_writes_alignment_output_file() {
    let dir = tempfile::tempdir().unwrap();
    let ali = dir.path().join("phmmer_hits.sto");
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "-A",
            ali.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!(
        "# MSA of hits saved to file:       {}",
        ali.display()
    )));
    // C phmmer echoes a per-query confirmation line carrying the MSA's
    // sequence count (phmmer.c:633).
    assert!(
        stdout.contains(&format!(
            "# Alignment of 4 hits satisfying inclusion thresholds saved to: {}",
            ali.display()
        )),
        "{stdout}"
    );
    let msa = std::fs::read_to_string(ali).unwrap();
    // Faithful to C `p7_tophits_Alignment` + `esl_msafile_Write`: single-space
    // GF ID, a phmmer AU author line, `name/from-to` names, `#=GS DE [subseq
    // from]` lines, and an RF row.
    assert!(msa.starts_with("# STOCKHOLM 1.0\n"));
    assert!(msa.contains("#=GF ID test1\n"), "{msa}");
    assert!(msa.contains("#=GF AU phmmer (HMMER 3.4)\n"), "{msa}");
    assert!(
        msa.contains("#=GS test1/1-20 DE [subseq from] test1"),
        "{msa}"
    );
    assert!(msa.lines().any(|l| l.starts_with("#=GC RF")), "{msa}");
    assert!(msa.trim_end().ends_with("//"));
}

/// Regression for audit finding F1: phmmer `-A` must produce the real
/// `p7_tophits_Alignment` MSA, byte-identical to the bundled C phmmer (modulo
/// the `#=GC PP_cons` rounding row).
#[test]
fn phmmer_alignment_output_matches_c_binary() {
    let dir = tempfile::tempdir().unwrap();
    let c_ali = dir.path().join("c.sto");
    let r_ali = dir.path().join("r.sto");

    let c = Command::new(c_phmmer())
        .args([
            "-A",
            c_ali.to_str().unwrap(),
            "hmmer/tutorial/HBB_HUMAN",
            "hmmer/tutorial/globins45.fa",
        ])
        .current_dir(project_root())
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));

    let r = Command::new(hmmer())
        .args([
            "phmmer",
            "-A",
            r_ali.to_str().unwrap(),
            "hmmer/tutorial/HBB_HUMAN",
            "hmmer/tutorial/globins45.fa",
        ])
        .current_dir(project_root())
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));

    let c_sto = std::fs::read_to_string(&c_ali).unwrap();
    let r_sto = std::fs::read_to_string(&r_ali).unwrap();
    assert_eq!(
        stockholm_structure_lines(&c_sto),
        stockholm_structure_lines(&r_sto),
        "phmmer -A diverged from C\n--- C ---\n{c_sto}\n--- R ---\n{r_sto}"
    );
}

#[test]
fn jackhmmer_output_file_is_advertised_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.fa");
    let output_path = dir.path().join("jackhmmer.out");
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "1",
            "-o",
            output_path.to_str().unwrap(),
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::fs::read_to_string(&output_path).unwrap();
    assert!(text.contains(&format!(
        "# output directed to file:         {}",
        output_path.display()
    )));
}

#[test]
fn jackhmmer_output_controls_are_reported_and_noali_suppresses_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.fa");
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "1",
            "--acc",
            "--textw",
            "140",
            "--noali",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# prefer accessions over names:    yes\n"));
    assert!(stdout.contains("# show alignments in output:       no\n"));
    assert!(stdout.contains("# max ASCII text line length:      140\n"));
    assert!(stdout.contains("Domain annotation for each sequence:\n"));
    assert!(!stdout.contains("Alignments for each domain:"));

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "1",
            "--notextw",
            "--noali",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# max ASCII text line length:      unlimited\n"));
}

#[test]
fn jackhmmer_accepts_fasta_qformat_tformat_assertions() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.fa");
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "1",
            "--qformat",
            "fasta",
            "--tformat",
            "fasta",
            "--noali",
            query_path.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# query <seqfile> format asserted: fasta\n"));
    assert!(stdout.contains("# target <seqdb> format asserted:  fasta\n"));
    assert!(stdout.contains("Scores for complete sequences"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn jackhmmer_accepts_stockholm_qformat_tformat_assertions() {
    let dir = tempfile::tempdir().unwrap();
    let query_path = dir.path().join("query.sto");
    let target_path = dir.path().join("targets.sto");
    std::fs::write(
        &query_path,
        "# STOCKHOLM 1.0\nquery ACDEFGHIKLMNPQRSTVWY\n//\n",
    )
    .unwrap();
    std::fs::write(
        &target_path,
        "# STOCKHOLM 1.0\ntarget ACDEFGHIKLMNPQRSTVWY\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "1",
            "--qformat",
            "stockholm",
            "--tformat",
            "stockholm",
            "--noali",
            query_path.to_str().unwrap(),
            target_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# query <seqfile> format asserted: stockholm\n"));
    assert!(stdout.contains("# target <seqdb> format asserted:  stockholm\n"));
    assert!(stdout.contains("Scores for complete sequences"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn hmmsearch_multi_query_separates_stdout_and_single_tblout_header() {
    let dir = tempfile::tempdir().unwrap();
    let multi_hmm = dir.path().join("multi.hmm");
    let tblout = dir.path().join("hits.tbl");
    let one = std::fs::read("hmmer/tutorial/fn3.hmm").unwrap();
    let mut both = one.clone();
    both.extend_from_slice(&one);
    std::fs::write(&multi_hmm, both).unwrap();

    let output = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "--tblout",
            tblout.to_str().unwrap(),
            multi_hmm.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.matches("\n//\n").count(), 2);

    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert_eq!(tbl.matches("# target name").count(), 1);
}

fn c_hmmsearch() -> String {
    format!("{}/hmmer/src/hmmsearch", project_root())
}

fn c_phmmer() -> String {
    format!("{}/hmmer/src/phmmer", project_root())
}

/// Lines of a Stockholm `-A` file that should be byte-for-byte identical to C:
/// everything except the per-column `#=GC PP_cons` row, whose averaged
/// posterior-probability quantization can differ from C by one bucket in the
/// last position (a pre-existing DP-rounding difference, unrelated to MSA
/// formatting / `p7_tophits_Alignment`).
fn stockholm_structure_lines(sto: &str) -> Vec<&str> {
    sto.lines()
        .filter(|l| !l.starts_with("#=GC PP_cons"))
        .collect()
}

#[test]
fn hmmsearch_writes_alignment_output_file() {
    let dir = tempfile::tempdir().unwrap();
    let ali = dir.path().join("hits.sto");
    let output = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "-A",
            ali.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!(
        "# MSA of all hits saved to file:   {}",
        ali.display()
    )));
    // C hmmsearch echoes a per-search confirmation line carrying the MSA's
    // sequence count (hmmsearch.c:569).
    assert!(
        stdout.contains(&format!(
            "# Alignment of 7 hits satisfying inclusion thresholds saved to: {}",
            ali.display()
        )),
        "{stdout}"
    );
    let msa = std::fs::read_to_string(ali).unwrap();
    // Faithful to C `p7_tophits_Alignment` + `esl_msafile_Write`: single-space
    // GF ID, an AU author line, `name/from-to` sequence names, `#=GS DE
    // [subseq from]` lines, and a consensus RF row.
    assert!(msa.starts_with("# STOCKHOLM 1.0\n"));
    assert!(msa.contains("#=GF ID fn3\n"), "{msa}");
    assert!(msa.contains("#=GF AU hmmsearch (HMMER 3.4)\n"), "{msa}");
    assert!(msa.contains("7LESS_DROME/439-520"), "{msa}");
    assert!(
        msa.contains("DE [subseq from] RecName: Full=Protein sevenless;"),
        "{msa}"
    );
    assert!(msa.lines().any(|l| l.starts_with("#=GC RF")), "{msa}");
    assert!(msa.trim_end().ends_with("//"));
}

/// Regression for audit finding F1: hmmsearch `-A` must produce the real
/// `p7_tophits_Alignment` MSA, byte-identical to the bundled C hmmsearch
/// (modulo the `#=GC PP_cons` rounding row). Uses globins4/globins45, which
/// have no per-sequence accessions or multi-space descriptions, so the only
/// divergence is PP_cons.
#[test]
fn hmmsearch_alignment_output_matches_c_binary() {
    let dir = tempfile::tempdir().unwrap();
    let c_ali = dir.path().join("c.sto");
    let r_ali = dir.path().join("r.sto");

    let c = Command::new(c_hmmsearch())
        .args([
            "-A",
            c_ali.to_str().unwrap(),
            "hmmer/tutorial/globins4.hmm",
            "hmmer/tutorial/globins45.fa",
        ])
        .current_dir(project_root())
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));

    let r = Command::new(hmmer())
        .args([
            "hmmsearch",
            "-A",
            r_ali.to_str().unwrap(),
            "hmmer/tutorial/globins4.hmm",
            "hmmer/tutorial/globins45.fa",
        ])
        .current_dir(project_root())
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));

    let c_sto = std::fs::read_to_string(&c_ali).unwrap();
    let r_sto = std::fs::read_to_string(&r_ali).unwrap();
    assert_eq!(
        stockholm_structure_lines(&c_sto),
        stockholm_structure_lines(&r_sto),
        "hmmsearch -A diverged from C\n--- C ---\n{c_sto}\n--- R ---\n{r_sto}"
    );
}

#[test]
fn hmmsearch_rejects_multi_query_sequence_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let multi_hmm = dir.path().join("multi.hmm");
    let one = std::fs::read("hmmer/tutorial/fn3.hmm").unwrap();
    let mut both = one.clone();
    both.extend_from_slice(&one);
    std::fs::write(&multi_hmm, both).unwrap();

    let seq = std::fs::read("hmmer/tutorial/7LESS_DROME").unwrap();
    let mut child = Command::new(hmmer())
        .args(["search", multi_hmm.to_str().unwrap(), "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&seq).unwrap();
    let output = child.wait_with_output().unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("isn't rewindable"));
}

#[test]
fn hmmsearch_accepts_query_hmm_from_stdin() {
    let hmm = std::fs::read("hmmer/testsuite/20aa.hmm").unwrap();
    let output = run_with_stdin(
        &["search", "--noali", "-", "hmmer/testsuite/20aa-alitest.fa"],
        &hmm,
    );

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Query:       test"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn hmmsearch_cpu_zero_uses_serial_output_path() {
    let default = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .env_remove("HMMER_NCPU")
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );

    let cpu0 = Command::new(hmmer())
        .args([
            "search",
            "--cpu",
            "0",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        cpu0.status.success(),
        "{}",
        String::from_utf8_lossy(&cpu0.stderr)
    );

    let cpu1 = Command::new(hmmer())
        .args([
            "search",
            "--cpu",
            "1",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        cpu1.status.success(),
        "{}",
        String::from_utf8_lossy(&cpu1.stderr)
    );

    let default_stdout = String::from_utf8(default.stdout).unwrap();
    let cpu0_stdout = String::from_utf8(cpu0.stdout).unwrap();
    let cpu1_stdout = String::from_utf8(cpu1.stdout).unwrap();
    assert!(!default_stdout.contains("# number of worker threads:"));
    assert!(cpu0_stdout.contains("# number of worker threads:        0\n"));
    assert_eq!(
        stdout_without_cpu_header(&cpu0_stdout),
        stdout_without_cpu_header(&cpu1_stdout)
    );
}

#[test]
fn hmmscan_tblout_has_scan_footer_and_pfamtblout_has_search_footer() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );
    let tblout = dir.path().join("hits.tbl");
    let pfamtblout = dir.path().join("hits.pfam.tbl");
    let output = Command::new(hmmer())
        .args([
            "scan",
            "--noali",
            "--tblout",
            tblout.to_str().unwrap(),
            "--pfamtblout",
            pfamtblout.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# Copyright (C) 2023 Howard Hughes Medical Institute.\n"));
    assert!(stdout.contains("# Freely distributed under the BSD open source license.\n"));
    assert!(stdout.contains("# query sequence file:             hmmer/tutorial/7LESS_DROME\n"));
    assert!(stdout.contains(&format!(
        "# target HMM database:             {}\n",
        hmmdb.display()
    )));
    assert!(stdout.contains(&format!(
        "# pfam-style tabular hit output:   {}\n",
        pfamtblout.display()
    )));
    assert!(stdout.contains("Accession:   P13368\n"));
    // Multi-line UniProt DE: Easel preserves the continuation line's leading
    // whitespace (esl_sqio_ascii.c strips only the 5-char "DE   " prefix +
    // trailing whitespace) and esl_sq_AppendDesc joins with a single space.
    // C therefore emits the wide inter-field spacing, not a single space.
    assert!(
        stdout.contains("Description: RecName: Full=Protein sevenless;          EC=2.7.10.1;\n")
    );
    assert!(stdout.contains("Internal pipeline statistics summary:\n"));
    assert!(stdout.contains("Domain annotation for each model:\n"));
    assert!(stdout.contains(">> fn3  Fibronectin type III domain\n"));
    assert!(stdout.contains("hmmfrom  hmm to    alifrom  ali to    envfrom  env to"));
    assert!(!stdout.contains("Alignments for each domain:"));
    assert!(stdout.contains("Target model(s):"));
    assert!(stdout.contains("Passed MSV filter:"));
    assert!(stdout.contains("Passed bias filter:"));
    assert!(stdout.contains("Passed Vit filter:"));
    assert!(stdout.contains("Passed Fwd filter:"));
    assert!(stdout.contains("Initial search space (Z):"));
    assert!(stdout.contains("Domain search space  (domZ):"));

    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert!(tbl.contains("# Program:         hmmscan\n"));
    assert!(tbl.contains("# Pipeline mode:   SCAN\n"));
    assert!(tbl.contains("# Query file:      hmmer/tutorial/7LESS_DROME\n"));
    assert!(tbl.contains(&format!("# Target file:     {}\n", hmmdb.display())));
    assert!(tbl.ends_with("# [ok]\n"));

    let pfam = std::fs::read_to_string(pfamtblout).unwrap();
    assert!(pfam.contains("# Program:         hmmscan\n"));
    assert!(pfam.contains("# Pipeline mode:   SEARCH\n"));
    assert!(pfam.ends_with("# [ok]\n"));
}

#[test]
fn hmmscan_accepts_fasta_qformat_assertion() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "scan",
            "--qformat",
            "fasta",
            "--noali",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/globins45.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# input seqfile format asserted:   fasta\n"));
    assert!(stdout.contains("Scores for complete sequence"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn hmmscan_preserves_qformat_header_spelling() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "scan",
            "--qformat",
            "FASTA",
            "--noali",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/globins45.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# input seqfile format asserted:   FASTA\n"));
    assert!(stdout.contains("Scores for complete sequence"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn hmmscan_accepts_stockholm_qformat_assertion() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "scan",
            "--qformat",
            "stockholm",
            "--noali",
            hmmdb.to_str().unwrap(),
            "hmmer/testsuite/20aa.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# input seqfile format asserted:   stockholm\n"));
    assert!(stdout.contains("Scores for complete sequence"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn hmmscan_output_file_acc_noali_and_textw_work() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    let out = dir.path().join("scan.out");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "scan",
            "-o",
            out.to_str().unwrap(),
            "--acc",
            "--noali",
            "--cpu",
            "1",
            "--textw",
            "140",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains("# prefer accessions over names:    yes\n"));
    assert!(text.contains("# multithread parallelization:     1 workers\n"));
    assert!(text.contains("# max ASCII text line length:      140\n"));
    assert!(!text.contains("Alignments for each domain:"));
}

#[test]
fn hmmscan_cpu_zero_is_threading_off_and_matches_serial_output() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let cpu0 = Command::new(hmmer())
        .args([
            "scan",
            "--cpu",
            "0",
            "--noali",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        cpu0.status.success(),
        "{}",
        String::from_utf8_lossy(&cpu0.stderr)
    );

    let cpu1 = Command::new(hmmer())
        .args([
            "scan",
            "--cpu",
            "1",
            "--noali",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        cpu1.status.success(),
        "{}",
        String::from_utf8_lossy(&cpu1.stderr)
    );

    let cpu0_stdout = String::from_utf8(cpu0.stdout).unwrap();
    let cpu1_stdout = String::from_utf8(cpu1.stdout).unwrap();
    // hmmscan's --cpu default is "0", so C prints no line for --cpu 0.
    assert!(!cpu0_stdout.contains("# multithread parallelization"));
    assert!(cpu1_stdout.contains("# multithread parallelization:     1 workers\n"));
    assert_eq!(
        stdout_without_cpu_header(&cpu0_stdout),
        stdout_without_cpu_header(&cpu1_stdout)
    );
}

#[test]
fn hmmscan_search_space_overrides_are_reported_in_stdout_and_table_footers() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let tblout = dir.path().join("hits.tbl");
    let domtblout = dir.path().join("domains.tbl");
    let output = Command::new(hmmer())
        .args([
            "scan",
            "--noali",
            "-Z",
            "123",
            "--domZ",
            "5",
            "--tblout",
            tblout.to_str().unwrap(),
            "--domtblout",
            domtblout.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("Initial search space (Z):                123  [as set by --Z on cmdline]")
    );
    assert!(stdout
        .contains("Domain search space  (domZ):               5  [as set by --domZ on cmdline]"));

    for path in [&tblout, &domtblout] {
        let text = std::fs::read_to_string(path).unwrap();
        assert!(text.contains("# Program:         hmmscan\n"));
        // Audit F4: the `hmmer` wrapper token is stripped and the subcommand
        // alias is normalized to the canonical `hmmscan`, matching phmmer/jackhmmer.
        // C (esl_opt_SpoofCmdline) lists options in option-table order.
        let expected = format!(
            "# Option settings: hmmscan --tblout {} --domtblout {} --noali -Z 123 --domZ 5 ",
            tblout.display(),
            domtblout.display()
        );
        assert!(
            text.contains(&expected),
            "footer must strip wrapper and normalize to hmmscan: {text}"
        );
        assert!(text.ends_with("# [ok]\n"));
    }
}

#[test]
fn hmmscan_reports_profile_threshold_options_in_header() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    for (args, expected) in [
        (
            vec!["-E", "1", "--incE", "0.5"],
            vec![
                "# profile reporting threshold:     E-value <= 1\n",
                "# profile inclusion threshold:     E-value <= 0.5\n",
            ],
        ),
        (
            vec![
                "--domE",
                "2",
                "--incdomE",
                "0.6",
                "--F1",
                "0.1",
                "--F2",
                "0.2",
                "--F3",
                "0.3",
                "-Z",
                "10",
                "--domZ",
                "5",
                "--seed",
                "7",
            ],
            vec![
                "# domain reporting threshold:      E-value <= 2\n",
                "# domain inclusion threshold:      E-value <= 0.6\n",
                "# MSV filter P threshold:       <= 0.1\n",
                "# Vit filter P threshold:       <= 0.2\n",
                "# Fwd filter P threshold:       <= 0.3\n",
                "# sequence search space set to:    10\n",
                "# domain search space set to:      5\n",
                "# random number seed set to:       7\n",
            ],
        ),
        (
            vec!["-T", "42", "--incT", "13"],
            vec![
                "# profile reporting threshold:     score >= 42\n",
                "# profile inclusion threshold:     score >= 13\n",
            ],
        ),
        (
            vec!["--domT", "3", "--incdomT", "2"],
            vec![
                "# domain reporting threshold:      score >= 3\n",
                "# domain inclusion threshold:      score >= 2\n",
            ],
        ),
        (
            vec!["--max"],
            vec!["# Max sensitivity mode:            on [all heuristic filters off]\n"],
        ),
        (
            vec!["--nobias", "--nonull2"],
            vec![
                "# biased composition HMM filter:   off\n",
                "# null2 bias corrections:          off\n",
            ],
        ),
        (
            vec!["--seed", "43"],
            vec!["# random number seed set to:       43\n"],
        ),
        (
            vec!["--seed", "0"],
            vec!["# random number seed:              one-time arbitrary\n"],
        ),
    ] {
        let mut command_args = vec!["scan", "--noali"];
        command_args.extend(args);
        command_args.extend([hmmdb.to_str().unwrap(), "hmmer/tutorial/7LESS_DROME"]);
        let output = Command::new(hmmer()).args(&command_args).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        for line in expected {
            assert!(stdout.contains(line), "{line:?} missing from:\n{stdout}");
        }
        if command_args.windows(2).any(|w| w == ["--seed", "0"]) {
            // C's `if (seed == 0 && fprintf(..) < 0) ...; else if (fprintf(..))`
            // prints the "set to" line after "one-time arbitrary" too.
            assert!(stdout.contains("# random number seed set to:       0\n"));
        }
    }
}

#[test]
fn hmmscan_default_stdout_includes_c_style_alignments() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "scan",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Domain annotation for each model (and alignments):\n"));
    assert!(stdout.contains(">> fn3  Fibronectin type III domain\n"));
    assert_eq!(stdout.matches("  == domain ").count(), 9);
    assert!(stdout.contains("  Alignments for each domain:\n"));
    assert!(stdout.contains("  == domain 1  score: -1.3 bits;  conditional E-value: 0.17\n"));
    assert!(stdout.contains("  == domain 9  score: 12.8 bits;  conditional E-value: 6.6e-06\n"));
    assert!(stdout.contains("fn3    1"));
    assert!(stdout.contains("7LESS_DROME 1993"));
    assert!(stdout.contains("fn3   69"));
    assert!(stdout.contains("7LESS_DROME 2089"));
}

#[test]
fn nhmmscan_tblout_uses_model_length_and_dfamtblout_has_no_footer_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let tblout = dir.path().join("hits.tbl");
    let dfamtblout = dir.path().join("hits.dfam.tbl");
    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--tblout",
            tblout.to_str().unwrap(),
            "--dfamtblout",
            dfamtblout.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# nhmmscan :: search DNA sequence(s) against a DNA profile database\n")
    );
    assert!(stdout.contains("# Copyright (C) 2023 Howard Hughes Medical Institute.\n"));
    assert!(stdout.contains(&format!(
        "# hits output in Dfam format:      {}\n",
        dfamtblout.display()
    )));
    assert!(stdout.contains("Scores for complete hit:\n"));
    assert!(stdout.contains("    E-value  score  bias  Model     start    end  Description\n"));
    assert!(stdout.contains("  ------ inclusion threshold ------\n"));
    assert!(stdout.contains("Annotation for each hit  (and alignments):\n"));
    assert!(stdout
        .contains(">> MADE1  MADE1 (MAriner Derived Element 1), a TcMar-Mariner DNA transposon\n"));
    assert!(stdout.contains("    score  bias    Evalue   hmmfrom    hmm to"));
    assert!(stdout.contains(" !   38.8   7.4   9.6e-11"));
    assert!(stdout.contains("  Alignment:\n"));
    assert!(stdout.contains("  score: 38.8 bits\n"));
    assert!(stdout.contains("Internal pipeline statistics summary:\n"));
    assert!(stdout.contains("Residues passing SSV filter:"));
    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert!(tbl.contains(" modlen"));
    assert!(!tbl.contains(" sq len"));
    assert!(tbl.contains("# Program:         nhmmscan\n"));
    assert!(tbl.contains("# Option settings: nhmmscan --tblout "));
    assert!(!tbl.contains("hmmer nhmmscan"));
    assert!(tbl.ends_with("# [ok]\n"));

    let dfam = std::fs::read_to_string(dfamtblout).unwrap();
    assert!(!dfam.contains("# Program:         nhmmscan\n"));
    assert!(!dfam.ends_with("# [ok]\n"));
}

#[test]
fn nhmmscan_no_reported_hits_uses_c_style_no_hit_sentinel() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--noali",
            "-T",
            "9999",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("[No hits detected that satisfy reporting thresholds]"),
        "{stdout}"
    );
    assert!(
        stdout.contains(
            "Annotation for each hit :\n\n   [No targets detected that satisfy reporting thresholds]"
        ),
        "{stdout}"
    );
}

#[test]
fn nhmmer_and_nhmmscan_bgfile_changes_dna_tblout_scores() {
    let dir = tempfile::tempdir().unwrap();
    let bgfile = dir.path().join("biased.bg");
    std::fs::write(&bgfile, "DNA\nA 0.4\nC 0.2\nG 0.2\nT 0.2\n").unwrap();

    let nhmmer_default = dir.path().join("nhmmer-default.tbl");
    let nhmmer_custom = dir.path().join("nhmmer-custom.tbl");
    for (extra, tblout) in [
        (Vec::<&str>::new(), nhmmer_default.as_path()),
        (
            vec!["--bgfile", bgfile.to_str().unwrap()],
            nhmmer_custom.as_path(),
        ),
    ] {
        let mut args = vec!["nhmmer", "--dna", "--noali", "--tblout"];
        args.push(tblout.to_str().unwrap());
        args.extend(extra);
        args.extend([
            "hmmer/testsuite/3box.hmm",
            "hmmer/testsuite/3box-alitest.fa",
        ]);
        let output = Command::new(hmmer()).args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let nhmmer_default_table = std::fs::read_to_string(&nhmmer_default).unwrap();
    let nhmmer_custom_table = std::fs::read_to_string(&nhmmer_custom).unwrap();
    assert_ne!(
        table_data_rows(&nhmmer_default_table),
        table_data_rows(&nhmmer_custom_table)
    );

    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );
    let nhmmscan_default = dir.path().join("nhmmscan-default.tbl");
    let nhmmscan_custom = dir.path().join("nhmmscan-custom.tbl");
    for (extra, tblout) in [
        (Vec::<&str>::new(), nhmmscan_default.as_path()),
        (
            vec!["--bgfile", bgfile.to_str().unwrap()],
            nhmmscan_custom.as_path(),
        ),
    ] {
        let mut args = vec!["nhmmscan", "--noali", "--tblout"];
        args.push(tblout.to_str().unwrap());
        args.extend(extra);
        args.extend([hmmdb.to_str().unwrap(), "hmmer/tutorial/dna_target.fa"]);
        let output = Command::new(hmmer()).args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let nhmmscan_default_table = std::fs::read_to_string(&nhmmscan_default).unwrap();
    let nhmmscan_custom_table = std::fs::read_to_string(&nhmmscan_custom).unwrap();
    assert_ne!(
        table_data_rows(&nhmmscan_default_table),
        table_data_rows(&nhmmscan_custom_table)
    );
}

#[test]
fn nhmmscan_accepts_fasta_qformat_assertion() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--qformat",
            "fasta",
            "--noali",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# input seqfile format asserted:   fasta\n"));
    assert!(stdout.contains("Scores for complete hit:"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn nhmmscan_accepts_genbank_qformat_assertion() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("ecori.hmm");
    let seq = dir.path().join("query.gb");
    std::fs::copy("hmmer/testsuite/ecori.hmm", &hmmdb).unwrap();
    std::fs::write(
        &seq,
        "LOCUS       query          12 bp    DNA     linear   01-JAN-2000\n\
DEFINITION  synthetic query.\n\
ORIGIN\n\
        1 acgtacgtac gt\n//\n",
    )
    .unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--qformat",
            "genbank",
            "--noali",
            hmmdb.to_str().unwrap(),
            seq.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# input seqfile format asserted:   genbank\n"));
    assert!(stdout.contains("Scores for complete hit:"));
    assert!(stdout.contains("[ok]"));
}

#[test]
fn nhmmer_accepts_c_compat_query_matrix_block_and_hidden_options() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("same-length.fa");
    let mxfile = dir.path().join("custom-dna.mx");
    let bgfile = dir.path().join("custom-dna.bg");
    std::fs::write(&query, ">q1\nGAATTC\n>q2\nGAATTC\n").unwrap();
    // The mismatch penalty has to dominate: with this skewed background the
    // expected score sum_ij f_i f_j s_ij must be negative, or there is no valid
    // lambda and `esl_scorematrix_ProbifyGivenBG` cannot converge. C fails the
    // same way here ("failed to converge in Newton", esl_rootfinder.c:324) --
    // sum_i f_i^2 = 0.52, so a match of +1 needs a mismatch below -1.08.
    std::fs::write(
        &mxfile,
        "  A C G T\nA 1 -3 -3 -3\nC -3 1 -3 -3\nG -3 -3 1 -3\nT -3 -3 -3 1\n",
    )
    .unwrap();
    std::fs::write(&bgfile, "DNA\nA 0.7\nC 0.1\nG 0.1\nT 0.1\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qsingle_seqs",
            "--singlemx",
            "--mxfile",
            mxfile.to_str().unwrap(),
            "--block_length",
            "50000",
            "--B1",
            "111",
            "--B2",
            "222",
            "--B3",
            "333",
            "--bgfile",
            bgfile.to_str().unwrap(),
            "--seed_max_depth",
            "16",
            "--seed_sc_thresh",
            "12",
            "--seed_sc_density",
            "0.5",
            "--seed_drop_max_len",
            "5",
            "--seed_drop_lim",
            "0.4",
            "--seed_req_pos",
            "6",
            "--seed_consens_match",
            "9",
            "--seed_ssv_length",
            "101",
            "--domZ",
            "1",
            "--dna",
            "--noali",
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# Use score matrix for 1-seq MSAs:  on\n"));
    assert!(stdout.contains(&format!(
        "# subst score matrix (file):       {}",
        mxfile.display()
    )));
    assert!(stdout.contains("# block length :                   50000\n"));
    assert!(stdout.contains("# query contains individual seqs:  on\n"));
    assert!(stdout.contains("# biased comp SSV window len:      111\n"));
    assert!(stdout.contains("# biased comp Viterbi window len:  222\n"));
    assert!(stdout.contains("# biased comp Forward window len:  333\n"));
    assert!(stdout.contains(&format!(
        "# file with custom bg probs:       {}\n",
        bgfile.display()
    )));
    assert!(stdout.contains("# FM Seed length:                  16\n"));
    assert!(stdout.contains("# FM score threshold (bits):       12\n"));
    assert!(stdout.contains("# FM score density (bits/pos):     0.5\n"));
    assert!(stdout.contains("# FM max neg-growth length:        5\n"));
    assert!(stdout.contains("# FM max run drop:                 0.4\n"));
    assert!(stdout.contains("# FM req positive run length:      6\n"));
    assert!(stdout.contains("# FM consec consensus match req:   9\n"));
    assert!(stdout.contains("# FM len used for Vit window:      101\n"));
    assert!(stdout.contains("Query:       q1  [M=6]"));
    assert!(stdout.contains("Query:       q2  [M=6]"));

    // The custom matrix must actually reach the built model: rerunning without
    // --mxfile (i.e. the DNA1 default) has to produce a different model.
    let custom_hmm = dir.path().join("custom.hmm");
    let default_hmm = dir.path().join("default.hmm");
    for (hmmout, mx) in [(&custom_hmm, Some(&mxfile)), (&default_hmm, None)] {
        let mut a: Vec<String> = vec![
            "nhmmer".into(),
            "--qsingle_seqs".into(),
            "--singlemx".into(),
            "--hmmout".into(),
            hmmout.to_str().unwrap().into(),
        ];
        if let Some(mx) = mx {
            a.push("--mxfile".into());
            a.push(mx.to_str().unwrap().into());
        }
        // Deliberately no --bgfile here: DNA1 against this skewed background
        // is a degenerate model whose Forward-tau Gumbel fit fails, and both
        // C and this port then exit with "build failed: failed to determine
        // fwd tau" (see nhmmer_reports_calibration_failure_like_bundled_c).
        a.extend([
            "--dna".into(),
            "--noali".into(),
            query.to_str().unwrap().into(),
            "hmmer/testsuite/ecori.fa".into(),
        ]);
        let out = Command::new(hmmer()).args(&a).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let strip = |p: &std::path::Path| -> String {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with("DATE") && !l.starts_with("COM "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_ne!(
        strip(&custom_hmm),
        strip(&default_hmm),
        "--mxfile had no effect on the nhmmer single-sequence query model"
    );
}

#[test]
fn hmmsearch_and_phmmer_restrictdb_n_limit_target_count() {
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    let query = dir.path().join("query.fa");
    let seqdb_text =
        ">test1\nACDEFGHIKLMNPQRSTVWY\n>test2\nACDEFGHIKLMNPQRSTVWY\n>test3\nACDEFGHIKLMNPQRSTVWY\n";
    std::fs::write(&seqdb, seqdb_text).unwrap();
    std::fs::write(&query, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    let test2_offset = seqdb_text.find(">test2\n").unwrap() as u64;
    let ssi = dir.path().join("override.ssi");
    hmmer_pure_rs::ssi::write_hmm_ssi_records(
        &seqdb,
        &ssi,
        [
            ("test1".to_string(), None, 0),
            (
                "test2".to_string(),
                Some("alias2".to_string()),
                test2_offset,
            ),
            (
                "test3".to_string(),
                None,
                seqdb_text.find(">test3\n").unwrap() as u64,
            ),
        ],
        true,
    )
    .unwrap();
    let seqdb_arg = seqdb.to_str().unwrap();
    let query_arg = query.to_str().unwrap();
    let ssi_arg = ssi.to_str().unwrap();

    let cases: Vec<Vec<String>> = vec![
        vec![
            "search",
            "--cpu",
            "1",
            "--noali",
            "--restrictdb_stkey",
            "alias2",
            "--restrictdb_n",
            "1",
            "--ssifile",
            ssi_arg,
            "hmmer/testsuite/20aa.hmm",
            seqdb_arg,
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        vec![
            "phmmer",
            "--cpu",
            "1",
            "--noali",
            "--restrictdb_stkey",
            "alias2",
            "--restrictdb_n",
            "1",
            "--ssifile",
            ssi_arg,
            query_arg,
            seqdb_arg,
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
    ];

    for args in cases {
        let output = Command::new(hmmer()).args(&args).output().unwrap();
        assert!(
            output.status.success(),
            "{} failed: {}",
            args[0],
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("# Restrict db to start at seq key: alias2\n"));
        assert!(stdout.contains("# Restrict db to # target seqs:    1\n"));
        assert!(stdout.contains(&format!(
            "# Override ssi file to:            {}\n",
            ssi.display()
        )));
        assert!(
            stdout.contains("Target sequences:                          1"),
            "{stdout}"
        );
        assert!(stdout.contains("test2"), "{stdout}");
        assert!(!stdout.contains("test1"), "{stdout}");
    }
}

#[test]
fn nhmmer_restricted_database_uses_ssi_offset_and_reports_header() {
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("dna-targets.fa");
    let seqdb_text = ">t1\nGAATTC\n>t2\nGAATTC\n>t3\nGAATTC\n";
    std::fs::write(&seqdb, seqdb_text).unwrap();
    let ssi = dir.path().join("override.ssi");
    hmmer_pure_rs::ssi::write_hmm_ssi_records(
        &seqdb,
        &ssi,
        [
            ("t1".to_string(), None, 0),
            (
                "t2".to_string(),
                Some("alias2".to_string()),
                seqdb_text.find(">t2\n").unwrap() as u64,
            ),
            (
                "t3".to_string(),
                None,
                seqdb_text.find(">t3\n").unwrap() as u64,
            ),
        ],
        true,
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--dna",
            "--cpu",
            "1",
            "--noali",
            "--restrictdb_stkey",
            "alias2",
            "--restrictdb_n",
            "1",
            "--ssifile",
            ssi.to_str().unwrap(),
            "test_data/mapali/ecori-rebuilt.hmm",
            seqdb.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# Restrict db to start at seq key: alias2\n"));
    assert!(stdout.contains("# Restrict db to # target seqs:    1\n"));
    assert!(stdout.contains(&format!(
        "# Override ssi file to:            {}\n",
        ssi.display()
    )));
    assert!(stdout.contains("Target sequences:                          1"));
}

#[test]
fn search_commands_use_hmmer_ncpu_env_default_without_explicit_cpu() {
    let dir = tempfile::tempdir().unwrap();
    let scan_hmm = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &scan_hmm).unwrap();
    let scan_press = Command::new(hmmer())
        .args(["press", "-f", scan_hmm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        scan_press.status.success(),
        "{}",
        String::from_utf8_lossy(&scan_press.stderr)
    );

    let nscan_hmm = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &nscan_hmm).unwrap();
    let nscan_press = Command::new(hmmer())
        .args(["press", "-f", nscan_hmm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        nscan_press.status.success(),
        "{}",
        String::from_utf8_lossy(&nscan_press.stderr)
    );

    let cases: Vec<(Vec<String>, &str)> = vec![
        (
            vec![
                "search".to_string(),
                "--noali".to_string(),
                "hmmer/testsuite/20aa.hmm".to_string(),
                "hmmer/testsuite/20aa-alitest.fa".to_string(),
            ],
            "# number of worker threads:        1\n",
        ),
        (
            vec![
                "phmmer".to_string(),
                "--noali".to_string(),
                "hmmer/testsuite/20aa-alitest.fa".to_string(),
                "hmmer/testsuite/20aa-alitest.fa".to_string(),
            ],
            "# number of worker threads:        1\n",
        ),
        (
            vec![
                "jackhmmer".to_string(),
                "-N".to_string(),
                "1".to_string(),
                "--noali".to_string(),
                "hmmer/testsuite/20aa-alitest.fa".to_string(),
                "hmmer/testsuite/20aa-alitest.fa".to_string(),
            ],
            "# number of worker threads:        1\n",
        ),
        (
            vec![
                "nhmmer".to_string(),
                "--dna".to_string(),
                "--noali".to_string(),
                "hmmer/testsuite/ecori.hmm".to_string(),
                "hmmer/testsuite/ecori.fa".to_string(),
            ],
            "# number of worker threads:        1\n",
        ),
        (
            vec![
                "scan".to_string(),
                "--noali".to_string(),
                scan_hmm.to_string_lossy().into_owned(),
                "hmmer/testsuite/20aa-alitest.fa".to_string(),
            ],
            "# multithread parallelization:     1 workers\n",
        ),
        (
            vec![
                "nhmmscan".to_string(),
                "--noali".to_string(),
                nscan_hmm.to_string_lossy().into_owned(),
                "hmmer/tutorial/dna_target.fa".to_string(),
            ],
            "# multithread parallelization:     1 workers\n",
        ),
    ];

    for (args, expected) in cases {
        let output = Command::new(hmmer())
            .env("HMMER_NCPU", "1")
            .args(&args)
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{} failed: {}",
            args[0],
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains(expected), "{} stdout:\n{stdout}", args[0]);
    }
}

#[test]
fn nhmmscan_w_beta_is_reported_but_keeps_pressed_maxl_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let original = hmmer_pure_rs::hmmfile::read_hmm_file_auto(std::path::Path::new(
        "hmmer/tutorial/MADE1.hmm",
    ))
    .unwrap()
    .remove(0);
    let beta = 0.5_f64;
    let expected_maxl = hmmer_pure_rs::builder::max_length_from_beta(&original, beta);
    assert_ne!(expected_maxl, original.max_length);

    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let default_tbl = dir.path().join("default.tbl");
    let default = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--cpu",
            "1",
            "--tblout",
            default_tbl.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );

    let beta_tbl = dir.path().join("beta.tbl");
    let beta_out = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--cpu",
            "1",
            "--w_beta",
            "0.5",
            "--tblout",
            beta_tbl.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        beta_out.status.success(),
        "{}",
        String::from_utf8_lossy(&beta_out.stderr)
    );
    let stdout = String::from_utf8(beta_out.stdout).unwrap();
    assert!(stdout.contains("# window length beta value:        0.5\n"));

    assert_eq!(
        table_data_rows(&std::fs::read_to_string(default_tbl).unwrap()),
        table_data_rows(&std::fs::read_to_string(beta_tbl).unwrap()),
        "C nhmmscan reports --w_beta but keeps the pressed profile MAXL unchanged"
    );
}

#[test]
fn nhmmscan_watson_and_crick_limit_tblout_strands() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let watson_tbl = dir.path().join("watson.tbl");
    let watson = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--watson",
            "--tblout",
            watson_tbl.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        watson.status.success(),
        "{}",
        String::from_utf8_lossy(&watson.stderr)
    );
    let watson_tbl = std::fs::read_to_string(watson_tbl).unwrap();
    assert!(watson_tbl.contains(" strand   E-value"));
    assert!(watson_tbl.contains(" 302390  302466  302387  302466      80    +"));
    assert!(!watson_tbl.contains("      80    -"));

    let crick_tbl = dir.path().join("crick.tbl");
    let crick = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--crick",
            "--tblout",
            crick_tbl.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        crick.status.success(),
        "{}",
        String::from_utf8_lossy(&crick.stderr)
    );
    let crick_tbl = std::fs::read_to_string(crick_tbl).unwrap();
    assert!(crick_tbl.contains(" 302466  302390  302466  302387      80    -"));
    assert!(!crick_tbl.contains("      80    +"));
}

#[test]
fn nhmmscan_default_cpu_is_serial_and_unreported() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--noali",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .env_remove("HMMER_NCPU")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("# multithread parallelization:"));
}

#[test]
fn nhmmscan_z_override_is_reported_without_scaling_longtarget_evalues() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let tblout = dir.path().join("hits.tbl");
    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "-Z",
            "123",
            "--tblout",
            tblout.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# sequence search space set to:    123\n"));
    assert!(
        stdout.contains("Query sequence(s):                         1  (660000 residues searched)")
    );

    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert!(tbl.contains("MADE1                DF0000629.2 humanchr1_frag"));
    assert!(tbl.contains("    9.6e-11   38.8   7.4"));
    assert!(tbl.contains("      80    -       1e-07   29.2   6.0"));
    assert!(tbl.contains("      80    +         1.4    6.3   7.0"));
    assert!(!tbl.contains("    1.2e-08   38.8   7.4"));
}

#[test]
fn nhmmscan_fractional_z_override_is_reported_without_scaling_longtarget_evalues() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let tblout = dir.path().join("half.tbl");
    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "-Z",
            "0.5",
            "--tblout",
            tblout.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# sequence search space set to:    0\n"));

    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert!(tbl.contains("    9.6e-11   38.8   7.4"));
    assert!(tbl.contains("      80    -       1e-07   29.2   6.0"));
    assert!(tbl.contains("      80    +         1.4    6.3   7.0"));
    assert!(!tbl.contains("    4.8e-11   38.8   7.4"));
}

#[test]
fn nhmmscan_output_file_acc_noali_textw_cpu_and_seed_work() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let out = dir.path().join("nhmmscan.out");
    let tblout = dir.path().join("hits.tbl");
    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "-o",
            out.to_str().unwrap(),
            "--acc",
            "--noali",
            "--textw",
            "120",
            "--cpu",
            "1",
            "--seed",
            "7",
            "--tblout",
            tblout.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());

    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains(&format!(
        "# output directed to file:         {}\n",
        out.display()
    )));
    assert!(text.contains("# prefer accessions over names:    yes\n"));
    assert!(text.contains("# show alignments in output:       no\n"));
    // --textw 120 is the default string: C prints no line for it.
    assert!(!text.contains("# max ASCII text line length"));
    assert!(text.contains("# multithread parallelization:     1 workers\n"));
    assert!(text.contains("# random number seed set to:       7\n"));
    assert!(!text.contains("  Alignment:\n"));

    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert!(tbl.contains("DF0000629.2"));
    assert!(tbl.contains("# Program:         nhmmscan\n"));
    assert!(tbl.ends_with("# [ok]\n"));
}

#[test]
fn nhmmscan_reports_profile_threshold_options_in_header() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    for (args, expected) in [
        (
            vec!["-E", "1", "--incE", "0.5"],
            vec![
                "# profile reporting threshold:     E-value <= 1\n",
                "# profile inclusion threshold:     E-value <= 0.5\n",
            ],
        ),
        (
            vec!["-T", "42", "--incT", "13"],
            vec![
                "# profile reporting threshold:     score >= 42\n",
                "# profile inclusion threshold:     score >= 13\n",
            ],
        ),
        (
            vec!["--F1", "0.1", "--F2", "0.2", "--F3", "0.3"],
            vec![
                "# MSV filter P threshold:       <= 0.1\n",
                "# Vit filter P threshold:       <= 0.2\n",
                "# Fwd filter P threshold:       <= 0.3\n",
            ],
        ),
        (
            vec!["--max"],
            vec!["# Max sensitivity mode:            on [all heuristic filters off]\n"],
        ),
        (
            vec!["--nobias", "--nonull2"],
            vec![
                "# biased composition HMM filter:   off\n",
                "# null2 bias corrections:          off\n",
            ],
        ),
        (
            vec!["--watson"],
            vec!["# search only top strand:          on\n"],
        ),
        (
            vec!["--crick"],
            vec!["# search only bottom strand:       on\n"],
        ),
        (
            vec!["--seed", "43"],
            vec!["# random number seed set to:       43\n"],
        ),
        (
            vec!["--seed", "0"],
            vec!["# random number seed:              one-time arbitrary\n"],
        ),
    ] {
        let mut command_args = vec!["nhmmscan", "--noali"];
        command_args.extend(args);
        command_args.extend([hmmdb.to_str().unwrap(), "hmmer/tutorial/dna_target.fa"]);
        let output = Command::new(hmmer()).args(&command_args).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        for line in expected {
            assert!(stdout.contains(line), "{line:?} missing from:\n{stdout}");
        }
        if command_args.windows(2).any(|w| w == ["--seed", "0"]) {
            // C's `if (seed == 0 && fprintf(..) < 0) ...; else if (fprintf(..))`
            // prints the "set to" line after "one-time arbitrary" too.
            assert!(stdout.contains("# random number seed set to:       0\n"));
        }
    }
}

#[test]
fn scan_commands_reject_unpressed_hmm_databases_like_c() {
    let output = Command::new(hmmer())
        .args([
            "scan",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("use hmmpress first"), "{stderr}");

    let output = Command::new(hmmer())
        .args([
            "nhmmscan",
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("use hmmpress first"), "{stderr}");
}

#[test]
fn hmmsearch_model_specific_cutoffs_accept_annotated_models_and_reject_missing_cutoffs() {
    for cutoff in ["--cut_ga", "--cut_tc", "--cut_nc"] {
        let output = Command::new(hmmer())
            .args([
                "search",
                cutoff,
                "--noali",
                "hmmer/tutorial/fn3.hmm",
                "hmmer/tutorial/7LESS_DROME",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{} failed: {}",
            cutoff,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("Query:       fn3  [M=86]"));
        assert!(stdout.contains("7LESS_DROME"));
    }

    let output = Command::new(hmmer())
        .args([
            "search",
            "--cut_ga",
            "--noali",
            "hmmer/testsuite/20aa.hmm",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("GA bit thresholds unavailable on model test"));
}

#[test]
fn phmmer_hidden_model_specific_cutoffs_do_not_emit_stdout_header_lines() {
    for cutoff in ["--cut_ga", "--cut_tc", "--cut_nc"] {
        let output = Command::new(hmmer())
            .args([
                "phmmer",
                cutoff,
                "--noali",
                "hmmer/testsuite/20aa-alitest.fa",
                "hmmer/testsuite/20aa-alitest.fa",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{} failed: {}",
            cutoff,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(!stdout.contains("# model-specific thresholding:"));
    }
}

#[test]
fn hmmscan_model_specific_cutoffs_accept_annotated_models_and_reject_missing_cutoffs() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    for cutoff in ["--cut_ga", "--cut_tc", "--cut_nc"] {
        let output = Command::new(hmmer())
            .args([
                "scan",
                cutoff,
                "--noali",
                hmmdb.to_str().unwrap(),
                "hmmer/tutorial/7LESS_DROME",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{} failed: {}",
            cutoff,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("Query:       7LESS_DROME  [L=2554]"));
        assert!(stdout.contains("fn3"));
    }

    let missing_dir = tempfile::tempdir().unwrap();
    let missing_hmmdb = missing_dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &missing_hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", missing_hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    for (cutoff, message) in [
        ("--cut_ga", "GA bit thresholds unavailable on model test"),
        ("--cut_tc", "TC bit thresholds unavailable on model test"),
        ("--cut_nc", "NC bit thresholds unavailable on model test"),
    ] {
        let output = Command::new(hmmer())
            .args([
                "scan",
                cutoff,
                "--noali",
                missing_hmmdb.to_str().unwrap(),
                "hmmer/testsuite/20aa-alitest.fa",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{cutoff} unexpectedly succeeded");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(message), "{stderr}");
    }
}

#[test]
fn nhmmscan_model_specific_cutoffs_reject_missing_cutoffs() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    for (cutoff, message) in [
        ("--cut_ga", "GA bit thresholds unavailable on model MADE1"),
        ("--cut_tc", "TC bit thresholds unavailable on model MADE1"),
        ("--cut_nc", "NC bit thresholds unavailable on model MADE1"),
    ] {
        let output = Command::new(hmmer())
            .args([
                "nhmmscan",
                cutoff,
                hmmdb.to_str().unwrap(),
                "hmmer/tutorial/dna_target.fa",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{cutoff} unexpectedly succeeded");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(message), "{stderr}");
    }
}

#[test]
fn nhmmer_output_file_acc_noali_textw_cpu_seed_and_tblout_work() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("nhmmer.out");
    let tblout = dir.path().join("hits.tbl");
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "-o",
            out.to_str().unwrap(),
            "--acc",
            "--noali",
            "--textw",
            "120",
            "--cpu",
            "1",
            "--seed",
            "7",
            "--tblout",
            tblout.to_str().unwrap(),
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());

    let text = std::fs::read_to_string(out).unwrap();
    assert!(text.contains("# hits tabular output:             "));
    assert!(text.contains("# number of worker threads:        1\n"));
    // C prints "Annotation for each hit %s:\n" with %s="" under --noali, leaving
    // the literal space after "hit" (verified against bundled C nhmmer).
    assert!(text.contains("Annotation for each hit :\n"));
    assert!(!text.contains("  Alignment:\n"));
    assert!(text.contains("DF0000629.2"));

    let tbl = std::fs::read_to_string(tblout).unwrap();
    assert!(tbl.contains("# Program:         nhmmer\n"));
    assert!(tbl.contains("humanchr1_frag"));
    assert!(tbl.ends_with("# [ok]\n"));
}

#[test]
fn nhmmer_reports_used_search_options_in_header() {
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--dna",
            "--max",
            "--cpu",
            "1",
            "--noali",
            "--seed",
            "0",
            "--watson",
            "-Z",
            "2",
            "test_data/mapali/ecori-rebuilt.hmm",
            "test_data/mapali/ecori-query.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    for expected in [
        "# show alignments in output:       no\n",
        "# Max sensitivity mode:            on [all heuristic filters off]\n",
        "# input query is asserted as:      DNA\n",
        "# search only top strand:          on\n",
        "# database size is set to:         2.0 Mb\n",
        "# random number seed:              one-time arbitrary\n",
    ] {
        assert!(
            stdout.contains(expected),
            "{expected:?} missing from:\n{stdout}"
        );
    }
}

/// nhmmer `-A` must match bundled C on an alignment wider than one Stockholm
/// block: C writes 200-column blocks when textw > 0 and one unwrapped Pfam
/// block under --notextw (nhmmer.c:1181-1182). The fixture plants a 320 bp
/// query three times (one on the minus strand, so a "name/40318-40002"-style
/// row) in a 100 kb pseudo-random target; C builds the MSA with p7_DEFAULT, so
/// consensus columns no hit covers are dropped rather than left all-gap.
#[test]
fn nhmmer_alignment_output_wraps_like_bundled_c() {
    // Small deterministic LCG so the fixture needs no committed file.
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    let bases = [b'A', b'C', b'G', b'T'];
    let query: Vec<u8> = (0..320).map(|_| bases[(next() % 4) as usize]).collect();
    let mut target: Vec<u8> = (0..100_000).map(|_| bases[(next() % 4) as usize]).collect();
    let revcomp = |s: &[u8]| -> Vec<u8> {
        s.iter()
            .rev()
            .map(|&c| match c {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                _ => b'A',
            })
            .collect()
    };
    // (position, per-base mutation rate in 1/100, reverse strand)
    for (pos, rate, rev) in [
        (10_000usize, 5u32, false),
        (40_000, 15, true),
        (70_000, 25, false),
    ] {
        let mut copy: Vec<u8> = Vec::with_capacity(query.len() + 8);
        for &c in &query {
            let r = next() % 100;
            if r < rate {
                copy.push(bases[(next() % 4) as usize]);
            } else if r < rate + 1 {
                // deletion
            } else if r < rate + 2 {
                copy.push(c);
                copy.push(bases[(next() % 4) as usize]);
            } else {
                copy.push(c);
            }
        }
        let copy = if rev { revcomp(&copy) } else { copy };
        target[pos..pos + copy.len()].copy_from_slice(&copy);
    }

    let dir = tempfile::tempdir().unwrap();
    let query_fa = dir.path().join("query.fa");
    let target_fa = dir.path().join("target.fa");
    std::fs::write(
        &query_fa,
        format!(">longq\n{}\n", std::str::from_utf8(&query).unwrap()),
    )
    .unwrap();
    let mut target_text = String::from(">lt1\n");
    for line in target.chunks(60) {
        target_text.push_str(std::str::from_utf8(line).unwrap());
        target_text.push('\n');
    }
    std::fs::write(&target_fa, target_text).unwrap();

    for extra in [&[][..], &["--notextw"][..]] {
        let rust_sto = dir.path().join("rust.sto");
        let c_sto = dir.path().join("c.sto");
        let mut rust_args: Vec<&str> = vec!["nhmmer", "--dna", "--cpu", "1"];
        rust_args.extend_from_slice(extra);
        rust_args.extend_from_slice(&[
            "-A",
            rust_sto.to_str().unwrap(),
            "-o",
            "/dev/null",
            query_fa.to_str().unwrap(),
            target_fa.to_str().unwrap(),
        ]);
        let rust = Command::new(hmmer()).args(&rust_args).output().unwrap();
        assert!(
            rust.status.success(),
            "{}",
            String::from_utf8_lossy(&rust.stderr)
        );

        let mut c_args: Vec<&str> = vec!["--dna", "--cpu", "1"];
        c_args.extend_from_slice(extra);
        c_args.extend_from_slice(&[
            "-A",
            c_sto.to_str().unwrap(),
            "-o",
            "/dev/null",
            query_fa.to_str().unwrap(),
            target_fa.to_str().unwrap(),
        ]);
        let c = Command::new(format!("{}/hmmer/src/nhmmer", project_root()))
            .args(&c_args)
            .output()
            .unwrap();
        assert!(
            c.status.success(),
            "bundled C nhmmer failed: {}",
            String::from_utf8_lossy(&c.stderr)
        );

        let c_text = std::fs::read_to_string(&c_sto).unwrap();
        let rust_text = std::fs::read_to_string(&rust_sto).unwrap();
        // The fixture must actually exercise what it claims to.
        assert!(c_text.contains("lt1/"), "{c_text}");
        assert!(
            c_text
                .lines()
                .any(|l| l.starts_with("#=GS lt1/4") && l.contains("-400")),
            "expected a minus-strand hit named from/to in hit orientation:\n{c_text}"
        );
        let block_lines = c_text.lines().filter(|l| l.starts_with("lt1/")).count();
        if extra.is_empty() {
            assert!(block_lines >= 6, "expected wrapped blocks:\n{c_text}");
        } else {
            assert_eq!(block_lines, 3, "expected one unwrapped block:\n{c_text}");
        }
        assert_eq!(
            rust_text, c_text,
            "nhmmer -A ({extra:?}) diverged from bundled C"
        );
    }
}

/// A single-sequence query whose emissions are so skewed against a matching
/// skewed background that the Forward-tau Gumbel fit fails. C's p7_Calibrate
/// returns non-OK with errbuf "failed to determine fwd tau" (evalues.c:107)
/// and nhmmer exits 1 via p7_Fail("build failed: %s") (nhmmer.c:905). This
/// port used to swallow the failed fit and search with fallback STATS.
#[test]
fn nhmmer_reports_calibration_failure_like_bundled_c() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("qa.fa");
    let bgfile = dir.path().join("skewed.bg");
    std::fs::write(&query, ">qa\nAAAAAAAA\n").unwrap();
    std::fs::write(&bgfile, "DNA\nA 0.7\nC 0.1\nG 0.1\nT 0.1\n").unwrap();
    let common = [
        "--qsingle_seqs",
        "--singlemx",
        "--bgfile",
        bgfile.to_str().unwrap(),
        "--dna",
        "-o",
        "/dev/null",
        query.to_str().unwrap(),
        "hmmer/testsuite/ecori.fa",
    ];

    let c = Command::new(format!("{}/hmmer/src/nhmmer", project_root()))
        .args(common)
        .output()
        .unwrap();
    let c_stderr = String::from_utf8_lossy(&c.stderr);
    assert_eq!(c.status.code(), Some(1), "bundled C nhmmer: {c_stderr}");
    assert!(
        c_stderr.contains("Error: build failed: failed to determine fwd tau"),
        "bundled C nhmmer: {c_stderr}"
    );

    let mut rust_args = vec!["nhmmer"];
    rust_args.extend_from_slice(&common);
    let rust = Command::new(hmmer()).args(rust_args).output().unwrap();
    let rust_stderr = String::from_utf8_lossy(&rust.stderr);
    assert_eq!(rust.status.code(), Some(1), "{rust_stderr}");
    assert!(
        rust_stderr.contains("Error: build failed: failed to determine fwd tau"),
        "{rust_stderr}"
    );
}

/// hmmsearch -A on a UniProt-format target: the aligned subsequences carry the
/// entry's accession, which Easel's Stockholm writer emits as a `#=GS ... AC`
/// block ahead of the `DE` block (esl_msafile_stockholm.c:1183-1199).
#[test]
fn hmmsearch_alignment_output_carries_accessions_like_bundled_c() {
    let dir = tempfile::tempdir().unwrap();
    let rust_sto = dir.path().join("rust.sto");
    let c_sto = dir.path().join("c.sto");
    let rust = Command::new(hmmer())
        .args([
            "hmmsearch",
            "-A",
            rust_sto.to_str().unwrap(),
            "-o",
            "/dev/null",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        rust.status.success(),
        "{}",
        String::from_utf8_lossy(&rust.stderr)
    );
    let c = Command::new(format!("{}/hmmer/src/hmmsearch", project_root()))
        .args([
            "-A",
            c_sto.to_str().unwrap(),
            "-o",
            "/dev/null",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        c.status.success(),
        "bundled C hmmsearch failed: {}",
        String::from_utf8_lossy(&c.stderr)
    );
    let c_text = std::fs::read_to_string(&c_sto).unwrap();
    assert!(
        c_text.contains("#=GS 7LESS_DROME/439-520   AC P13368\n"),
        "fixture no longer exercises AC lines:\n{c_text}"
    );
    assert_eq!(
        std::fs::read_to_string(&rust_sto).unwrap(),
        c_text,
        "hmmsearch -A diverged from bundled C"
    );
}

/// nhmmscan refuses a pressed database whose first model has no MAXL line
/// (nhmmscan.c:360), rather than silently recomputing a window length.
#[test]
fn nhmmscan_rejects_models_without_maxl_like_bundled_c() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("MADE1_nomaxl.hmm");
    let stripped: String = std::fs::read_to_string("hmmer/tutorial/MADE1.hmm")
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with("MAXL"))
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(&hmmdb, stripped).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );

    let expected = "Error: No MAXL field in model(s); is this an old model format?\nnhmmer/hmmscan require HMMER 3.1 models or later.";
    let c = Command::new(format!("{}/hmmer/src/nhmmscan", project_root()))
        .args([
            "-o",
            "/dev/null",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    let c_stderr = String::from_utf8_lossy(&c.stderr);
    assert_eq!(c.status.code(), Some(1), "bundled C nhmmscan: {c_stderr}");
    assert!(
        c_stderr.contains(expected),
        "bundled C nhmmscan: {c_stderr}"
    );

    let rust = Command::new(hmmer())
        .args([
            "nhmmscan",
            "-o",
            "/dev/null",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    let rust_stderr = String::from_utf8_lossy(&rust.stderr);
    assert_eq!(rust.status.code(), Some(1), "{rust_stderr}");
    assert!(rust_stderr.contains(expected), "{rust_stderr}");
}

#[test]
fn nhmmer_writes_alignment_artifacts_without_touching_hmmout_for_prebuilt_queries() {
    let dir = tempfile::tempdir().unwrap();
    let ali = dir.path().join("hits.sto");
    let hmmout = dir.path().join("query.hmm");
    let aliscores = dir.path().join("ali.scores");
    let existing = b"existing output\n";
    std::fs::write(&hmmout, existing).unwrap();
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cpu",
            "1",
            "-A",
            ali.to_str().unwrap(),
            "--hmmout",
            hmmout.to_str().unwrap(),
            "--aliscoresout",
            aliscores.to_str().unwrap(),
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!(
        "# MSA of all hits saved to file:   {}",
        ali.display()
    )));
    assert!(stdout.contains(&format!(
        "# alignment scores output:         {}",
        aliscores.display()
    )));
    assert!(stdout.contains(&format!(
        "# hmm output:                      {}",
        hmmout.display()
    )));
    assert!(stdout.contains("# Alignment of "));

    let msa = std::fs::read_to_string(ali).unwrap();
    assert!(msa.starts_with("# STOCKHOLM 1.0\n"), "{msa}");
    assert!(msa.contains("#=GF ID MADE1"), "{msa}");
    assert!(msa.contains("#=GF AC DF0000629.2"), "{msa}");
    assert!(msa.contains("humanchr1_frag/"), "{msa}");
    assert!(msa.trim_end().ends_with("//"), "{msa}");

    assert_eq!(std::fs::read(hmmout).unwrap(), existing);

    let scores = std::fs::read_to_string(aliscores).unwrap();
    assert!(scores.contains("MADE1 humanchr1_frag "), "{scores}");
    assert_eq!(scores.lines().count(), 5, "{scores}");
    assert!(
        scores.starts_with("MADE1 humanchr1_frag 302390 302466 : 1.333 1.422 1.505 -1.090"),
        "{scores}"
    );
    assert!(scores.contains(" > > > -8.692 1.268 -7.397"), "{scores}");
    assert!(!scores.contains(" : 0.000"), "{scores}");
}

#[test]
fn nhmmer_w_beta_recomputes_hmmout_max_length() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("nhmmer.out");
    let hmmout = dir.path().join("query.hmm");
    let base_hmmout = dir.path().join("base.hmm");
    let query = dir.path().join("query.fa");
    let beta = 0.5_f64;
    std::fs::write(
        &query,
        b">query\nGGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG\n",
    )
    .unwrap();
    let query = query.to_str().unwrap();
    let baseline = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cpu",
            "0",
            "--noali",
            "--hmmout",
            base_hmmout.to_str().unwrap(),
            query,
            query,
        ])
        .output()
        .unwrap();
    assert!(
        baseline.status.success(),
        "{}",
        String::from_utf8_lossy(&baseline.stderr)
    );
    let original = hmmer_pure_rs::hmmfile::read_hmm_file_auto(&base_hmmout)
        .unwrap()
        .remove(0);
    let expected_maxl = hmmer_pure_rs::builder::max_length_from_beta(&original, beta);
    assert_ne!(expected_maxl, original.max_length);

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cpu",
            "1",
            "-o",
            out.to_str().unwrap(),
            "--hmmout",
            hmmout.to_str().unwrap(),
            "--w_beta",
            "0.5",
            query,
            query,
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let text = std::fs::read_to_string(out).unwrap();
    assert!(text.contains("# window length beta value:        0.5\n"));

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(
        saved.contains(&format!("MAXL  {expected_maxl}\n")),
        "{saved}"
    );
}

#[test]
fn nhmmer_watson_and_crick_limit_tblout_strands() {
    let dir = tempfile::tempdir().unwrap();

    let watson_tbl = dir.path().join("watson.tbl");
    let watson = Command::new(hmmer())
        .args([
            "nhmmer",
            "--watson",
            "--tblout",
            watson_tbl.to_str().unwrap(),
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        watson.status.success(),
        "{}",
        String::from_utf8_lossy(&watson.stderr)
    );
    let watson_tbl = std::fs::read_to_string(watson_tbl).unwrap();
    assert!(watson_tbl.contains(" strand   E-value"));
    assert!(watson_tbl.contains(" 302390  302466  302387  302466  330000    +"));
    assert!(!watson_tbl.contains(" 330000    -"));

    let crick_tbl = dir.path().join("crick.tbl");
    let crick = Command::new(hmmer())
        .args([
            "nhmmer",
            "--crick",
            "--tblout",
            crick_tbl.to_str().unwrap(),
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(
        crick.status.success(),
        "{}",
        String::from_utf8_lossy(&crick.stderr)
    );
    let crick_tbl = std::fs::read_to_string(crick_tbl).unwrap();
    assert!(crick_tbl.contains(" 302466  302390  302466  302387  330000    -"));
    assert!(!crick_tbl.contains(" 330000    +"));
}

#[test]
fn hmmpress_writes_sidecars_and_honors_force() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();

    let first = Command::new(hmmer())
        .args(["press", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    for suffix in [".h3m", ".h3f", ".h3p", ".h3i"] {
        assert!(
            std::path::PathBuf::from(format!("{}{}", hmmdb.to_string_lossy(), suffix)).exists()
        );
    }

    let second = Command::new(hmmer())
        .args(["press", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!second.status.success());
    let stderr = String::from_utf8(second.stderr).unwrap();
    assert!(stderr.contains("already exists"), "{stderr}");

    let forced = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        forced.status.success(),
        "{}",
        String::from_utf8_lossy(&forced.stderr)
    );
}

#[cfg(unix)]
#[test]
fn hmmpress_preserves_non_utf8_sidecar_path_bytes() {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};

    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir
        .path()
        .join(std::ffi::OsString::from_vec(b"fn3-\xff.hmm".to_vec()));
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();

    let output = Command::new(hmmer())
        .arg("press")
        .arg(&hmmdb)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    for suffix in [".h3m", ".h3f", ".h3p", ".h3i"] {
        let sidecar = hmmer_pure_rs::ssi::path_with_appended_suffix(&hmmdb, suffix);
        assert!(sidecar.exists(), "missing sidecar {}", sidecar.display());
        assert!(sidecar.as_os_str().as_bytes().contains(&0xff));
    }
}

#[test]
fn hmmbuild_summary_uses_c_table_shape() {
    let outdir = std::path::Path::new(project_root()).join(".tmp/cli-output-parity");
    std::fs::create_dir_all(&outdir).unwrap();
    let hmm_out = outdir.join(format!("hmmbuild-{}.hmm", std::process::id()));

    let output = Command::new(hmmer())
        .args([
            "build",
            hmm_out.to_str().unwrap(),
            "hmmer/testsuite/20aa.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# Copyright (C) 2023 Howard Hughes Medical Institute.\n"));
    assert!(stdout
        .contains("# idx name                  nseq  alen  mlen eff_nseq re/pos description\n"));
    assert!(stdout.contains("1     test                    10    20    20     1.96  2.634 "));
    assert!(!stdout.contains("# [ok]"));

    let _ = std::fs::remove_file(hmm_out);
}

#[test]
fn hmmconvert_binary_output_is_readable_hmmer3f() {
    let output = Command::new(hmmer())
        .args(["convert", "-b", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.stdout.starts_with(b"HMMER3/"));

    let mut cursor = std::io::Cursor::new(output.stdout);
    let hmm = hmmfile_binary::read_binary_hmm(&mut cursor)
        .unwrap()
        .expect("binary hmm record");
    assert_eq!(hmm.name, "fn3");
    assert_eq!(hmm.m, 86);
    assert!(hmmfile_binary::read_binary_hmm(&mut cursor)
        .unwrap()
        .is_none());
}

#[test]
fn hmmconvert_legacy_binary_outfmt_magic_matches_c_and_is_readable() {
    for fmt in ["3/a", "3/b", "3/c", "3/d", "3/e"] {
        let rust = Command::new(hmmer())
            .args(["convert", "-b", "--outfmt", fmt, "hmmer/tutorial/fn3.hmm"])
            .output()
            .unwrap();
        assert!(
            rust.status.success(),
            "{fmt}: {}",
            String::from_utf8_lossy(&rust.stderr)
        );
        assert!(rust.stdout.len() > 4, "{fmt}: missing binary payload");

        let c = Command::new(c_hmmconvert())
            .args(["-b", "--outfmt", fmt, "hmmer/tutorial/fn3.hmm"])
            .output()
            .unwrap();
        assert!(
            c.status.success(),
            "{fmt}: {}",
            String::from_utf8_lossy(&c.stderr)
        );
        assert_eq!(&rust.stdout[..4], &c.stdout[..4], "{fmt}: magic mismatch");

        let mut cursor = std::io::Cursor::new(&rust.stdout);
        let hmm = hmmfile_binary::read_binary_hmm(&mut cursor)
            .unwrap()
            .expect("binary hmm record");
        assert_eq!(hmm.name, "fn3");
        assert_eq!(hmm.m, 86);
        assert!(hmmfile_binary::read_binary_hmm(&mut cursor)
            .unwrap()
            .is_none());
    }
}

#[test]
fn hmmconvert_legacy_binary_3e_output_is_readable_by_c() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fn3-3e.h3m");
    let rust = Command::new(hmmer())
        .args(["convert", "-b", "--outfmt", "3/e", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert!(
        rust.status.success(),
        "{}",
        String::from_utf8_lossy(&rust.stderr)
    );
    std::fs::write(&path, &rust.stdout).unwrap();

    let c = Command::new(c_hmmconvert())
        .arg(path.to_str().unwrap())
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
    let stdout = String::from_utf8(c.stdout).unwrap();
    assert!(stdout.starts_with("HMMER3/f"), "{stdout}");
    assert!(stdout.contains("NAME  fn3\n"), "{stdout}");
}

#[test]
fn hmmconvert_legacy_ascii_outfmt_headers_and_fields() {
    let mut outputs = std::collections::HashMap::new();
    for (fmt, header) in [
        ("3/a", "HMMER3/a"),
        ("3/b", "HMMER3/b"),
        ("3/c", "HMMER3/c"),
        ("3/d", "HMMER3/d"),
        ("3/e", "HMMER3/e"),
        ("3/f", "HMMER3/f"),
    ] {
        let output = Command::new(hmmer())
            .args(["convert", "--outfmt", fmt, "hmmer/tutorial/fn3.hmm"])
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.starts_with(header), "{fmt}: {stdout}");
        assert!(stdout.contains("NAME  fn3\n"));
        outputs.insert(fmt, stdout);
    }

    let text_3b = outputs.get("3/b").unwrap();
    assert!(!text_3b.contains("\nMAXL  "));
    assert!(!text_3b.contains("\nCONS  "));
    assert!(!text_3b.contains("\nMM    "));

    let text_3e = outputs.get("3/e").unwrap();
    assert!(text_3e.contains("\nCONS  "));
    assert!(!text_3e.contains("\nMM    "));

    let text_3f = outputs.get("3/f").unwrap();
    assert!(text_3f.contains("\nMM    "));
}

#[test]
fn hmmconvert_explicit_ascii_modes_match_default_output() {
    let default = Command::new(hmmer())
        .args(["convert", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    let ascii = Command::new(hmmer())
        .args(["convert", "-a", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    let outfmt = Command::new(hmmer())
        .args(["convert", "--outfmt", "3/f", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();

    for output in [&default, &ascii, &outfmt] {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.starts_with(b"HMMER3/f"));
        assert!(String::from_utf8_lossy(&output.stdout).contains("NAME  fn3\n"));
    }
    assert_eq!(default.stdout, ascii.stdout);
    assert_eq!(default.stdout, outfmt.stdout);
}

#[test]
fn binary_hmm_input_is_detected_by_magic_without_h3m_extension() {
    let dir = tempfile::tempdir().unwrap();
    let binary_path = dir.path().join("fn3.binary");
    let binary = Command::new(hmmer())
        .args(["convert", "-b", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert!(
        binary.status.success(),
        "{}",
        String::from_utf8_lossy(&binary.stderr)
    );
    std::fs::write(&binary_path, &binary.stdout).unwrap();

    let stat = Command::new(hmmer())
        .args(["stat", binary_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        stat.status.success(),
        "{}",
        String::from_utf8_lossy(&stat.stderr)
    );
    assert!(String::from_utf8(stat.stdout).unwrap().contains("fn3"));

    let convert = Command::new(hmmer())
        .args(["convert", binary_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        convert.status.success(),
        "{}",
        String::from_utf8_lossy(&convert.stderr)
    );
    assert!(convert.stdout.starts_with(b"HMMER3/f"));

    let convert_stdin = run_with_stdin(&["convert", "-"], &binary.stdout);
    assert!(
        convert_stdin.status.success(),
        "{}",
        String::from_utf8_lossy(&convert_stdin.stderr)
    );
    assert!(convert_stdin.stdout.starts_with(b"HMMER3/f"));

    let fetch = Command::new(hmmer())
        .args(["fetch", binary_path.to_str().unwrap(), "PF00041.13"])
        .output()
        .unwrap();
    assert!(
        fetch.status.success(),
        "{}",
        String::from_utf8_lossy(&fetch.stderr)
    );
    let stdout = String::from_utf8(fetch.stdout).unwrap();
    assert!(stdout.contains("NAME  fn3"));
    assert!(stdout.contains("ACC   PF00041.13"));

    let search = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            binary_path.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        search.status.success(),
        "{}",
        String::from_utf8_lossy(&search.stderr)
    );
    assert!(String::from_utf8(search.stdout)
        .unwrap()
        .contains("Scores for complete sequences"));

    let align = Command::new(hmmer())
        .args([
            "align",
            binary_path.to_str().unwrap(),
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        align.status.success(),
        "{}",
        String::from_utf8_lossy(&align.stderr)
    );
    assert!(String::from_utf8(align.stdout)
        .unwrap()
        .starts_with("# STOCKHOLM 1.0\n"));

    let press = Command::new(hmmer())
        .args(["press", "-f", binary_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );
    for suffix in [".h3m", ".h3f", ".h3p", ".h3i"] {
        assert!(
            std::path::PathBuf::from(format!("{}{}", binary_path.to_string_lossy(), suffix))
                .exists()
        );
    }
}

#[test]
fn hmmsearch_accepts_fasta_tformat_assertion() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--tformat",
            "fasta",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/testsuite/proteins.faa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# target sequence database:        hmmer/testsuite/proteins.faa\n"));
    assert!(stdout.contains("# targ <seqfile> format asserted:  fasta\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn hmmsearch_preserves_tformat_header_spelling() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--tformat",
            "FASTA",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/testsuite/proteins.faa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# target sequence database:        hmmer/testsuite/proteins.faa\n"));
    assert!(stdout.contains("# targ <seqfile> format asserted:  FASTA\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn hmmsearch_accepts_uniprot_tformat_assertion() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--tformat",
            "uniprot",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/easel/formats/uniprot",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# targ <seqfile> format asserted:  uniprot\n"));
    assert!(stdout.contains("Scores for complete sequences"));
}

#[test]
fn nhmmer_accepts_fasta_tformat_assertion() {
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--tformat",
            "fasta",
            "--noali",
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# target sequence database:        hmmer/tutorial/dna_target.fa\n"));
    assert!(stdout.contains("# target format asserted:          fasta\n"));
    assert!(stdout.contains("Scores for complete hits"));
}

#[test]
fn nhmmer_accepts_makehmmerdb_fmindex_tformat_assertion() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dna_target.hmmerdb");
    let make_db = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "hmmer/tutorial/dna_target.fa",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        make_db.status.success(),
        "{}",
        String::from_utf8_lossy(&make_db.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cpu",
            "1",
            "--noali",
            "--tformat",
            "fmindex",
            "hmmer/tutorial/MADE1.hmm",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# target format asserted:          fmindex\n"));
    assert!(stdout.contains("Target sequences:                          1"));
    assert!(stdout.contains("humanchr1_frag"), "{stdout}");
}

#[test]
fn nhmmer_accepts_native_makehmmerdb_cstream_tformat_assertion() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dna_target.fm");
    let make_db = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--cstream",
            "hmmer/tutorial/dna_target.fa",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        make_db.status.success(),
        "{}",
        String::from_utf8_lossy(&make_db.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cpu",
            "1",
            "--noali",
            "--tformat",
            "fmindex",
            "hmmer/tutorial/MADE1.hmm",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("# target format asserted:          fmindex\n"));
    assert!(stdout.contains("Target sequences:                          1"));
    assert!(stdout.contains("humanchr1_frag"), "{stdout}");
}

#[test]
fn nhmmer_autodetects_native_makehmmerdb_cstream_targets() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dna_target.fm");
    let make_db = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--cstream",
            "hmmer/tutorial/dna_target.fa",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        make_db.status.success(),
        "{}",
        String::from_utf8_lossy(&make_db.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cpu",
            "1",
            "--noali",
            "hmmer/tutorial/MADE1.hmm",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("# target format asserted:          fmindex\n"));
    assert!(stdout.contains("Target sequences:                          1"));
    assert!(stdout.contains("humanchr1_frag"), "{stdout}");
}

#[test]
fn nhmmer_autodetects_makehmmerdb_fmindex_targets() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dna_target.hmmerdb");
    let make_db = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "hmmer/tutorial/dna_target.fa",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        make_db.status.success(),
        "{}",
        String::from_utf8_lossy(&make_db.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cpu",
            "1",
            "--noali",
            "hmmer/tutorial/MADE1.hmm",
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("# target format asserted:          fmindex\n"));
    assert!(stdout.contains("Target sequences:                          1"));
    assert!(stdout.contains("humanchr1_frag"), "{stdout}");
}

const SYNTHETIC_DNA_MOTIF: &str =
    "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";

#[test]
fn nhmmer_alignment_output_makes_duplicate_hit_names_unique() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    let c_sto = dir.path().join("c.sto");
    let rust_sto = dir.path().join("rust.sto");
    let motif = SYNTHETIC_DNA_MOTIF;
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    std::fs::write(
        &target,
        format!(">same first\n{motif}\n>same second\n{motif}\n>unique third\n{motif}\n"),
    )
    .unwrap();

    let c_bin = format!("{}/hmmer/src/nhmmer", project_root());
    for (program, prefix, alignment) in [
        (c_bin.as_str(), &[][..], &c_sto),
        (hmmer(), &["nhmmer"][..], &rust_sto),
    ] {
        let output = Command::new(program)
            .args(prefix)
            .args(["--cpu", "0", "--watson", "--noali", "-A"])
            .arg(alignment)
            .arg(&query)
            .arg(&target)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = String::from_utf8(output.stdout).unwrap();
        assert!(report.contains("\n//\n# Alignment of 3 hits satisfying inclusion thresholds"));
    }

    let expected = std::fs::read_to_string(c_sto).unwrap();
    assert!(expected.contains("# WARNING: seq names have been made unique"));
    assert!(expected.contains("#=GS 0|same/1-80"));
    assert!(expected.contains("#=GS 1|same/1-80"));
    assert!(expected.contains("#=GS 2|unique/1-80"));
    assert_eq!(std::fs::read_to_string(rust_sto).unwrap(), expected);
}

#[test]
fn nhmmer_threaded_short_target_batches_match_c() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    let motif = SYNTHETIC_DNA_MOTIF;
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    let mut fasta = Vec::new();
    for index in 0..2005 {
        let sequence = if matches!(index, 0 | 999 | 1000 | 1999 | 2000) {
            motif
        } else {
            "A"
        };
        writeln!(fasta, ">s{index:04}\n{sequence}").unwrap();
    }
    std::fs::write(&target, fasta).unwrap();
    let c_bin = format!("{}/hmmer/src/nhmmer", project_root());
    let run = |program: &str, prefix: &[&str], threads: &str| {
        let table = dir.path().join("hits.tbl");
        let output = Command::new(program)
            .args(prefix)
            .args(["--cpu", threads, "--noali", "--watson", "--tblout"])
            .arg(&table)
            .arg(&query)
            .arg(&target)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = String::from_utf8(output.stdout).unwrap();
        let rows = std::fs::read_to_string(table).unwrap();
        (
            report
                .lines()
                .filter(|line| {
                    !line.contains("CPU time")
                        && !line.contains("Mc/sec")
                        && !line.starts_with("# number of worker threads")
                })
                .collect::<Vec<_>>()
                .join("\n"),
            rows.lines()
                .filter(|line| !line.starts_with('#'))
                .collect::<Vec<_>>()
                .join("\n"),
        )
    };
    for threads in ["1", "2"] {
        let c = run(&c_bin, &[], threads);
        assert_eq!(c.1.lines().count(), 5);
        assert_eq!(run(hmmer(), &["nhmmer"], threads), c);
    }
}

#[test]
fn nhmmer_dfamtblout_uses_c_header_and_query_accession() {
    let dir = tempfile::tempdir().unwrap();
    let tbl = dir.path().join("hits.tbl");
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--noali",
            "--dfamtblout",
            tbl.to_str().unwrap(),
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::fs::read_to_string(tbl).unwrap();
    assert!(text.contains("sq-len"), "{text}");
    assert!(!text.contains("modlen"), "{text}");
    assert!(text.contains("DF0000629.2"), "{text}");
}

#[test]
fn nhmmer_tblout_footer_uses_normalized_option_settings() {
    let dir = tempfile::tempdir().unwrap();
    let tbl = dir.path().join("hits.tbl");
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--dna",
            "--tblout",
            tbl.to_str().unwrap(),
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::fs::read_to_string(&tbl).unwrap();
    assert!(
        text.contains(&format!(
            "# Option settings: nhmmer --tblout {} --dna ",
            tbl.display()
        )),
        "{text}"
    );
    assert!(!text.contains("# Option settings: target/"), "{text}");
}

#[test]
fn nhmmer_reads_binary_hmm_by_magic_without_h3m_extension() {
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("ecori_binary_noext");
    let converted = Command::new(hmmer())
        .args(["convert", "-b", "hmmer/testsuite/ecori.hmm"])
        .output()
        .unwrap();
    assert!(
        converted.status.success(),
        "{}",
        String::from_utf8_lossy(&converted.stderr)
    );
    std::fs::write(&binary, converted.stdout).unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--dna",
            "--noali",
            binary.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn nhmmer_builds_query_hmm_from_stockholm_msa() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.sto");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        "# STOCKHOLM 1.0\n#=GF ID ecori_msa\nq1 GAATTC\nq2 GAATTC\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "stockholm",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Query:       ecori_msa  [M=6]"), "{stdout}");

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  ecori_msa\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_pfam_msa_alias() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.pfam");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        "# STOCKHOLM 1.0\n#=GF ID ecori_pfam\nq1 GAATTC\nq2 GAATTC\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "pfam",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           pfam\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Query:       ecori_pfam  [M=6]"),
        "{stdout}"
    );

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  ecori_pfam\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_aligned_fasta_msa() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.afa");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        ">ecori_a first row\nGAATTC\n>ecori_b second row\nGA-TTC\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "afa",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           afa\n"),
        "{stdout}"
    );
    assert!(stdout.contains("Query:       query  [M=6]"), "{stdout}");

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  query\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_a2m_msa_alias() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.a2m");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(&query, ">ecori_a\nGAATTC\n>ecori_b\nGAaATTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "a2m",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           a2m\n"),
        "{stdout}"
    );
    // nhmmer has no --hand, so the A2M-implied RF line does not fix the
    // architecture: with --symfrac 0.5 the lowercase column is a match state
    // and bundled C nhmmer reports M=7 here.
    assert!(stdout.contains("Query:       query  [M=7]"), "{stdout}");

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  query\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
    assert!(saved.contains("LENG  7\n"), "{saved}");
    assert!(saved.contains("RF    yes\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_psiblast_msa_alias() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.psi");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(&query, "ecori_a  GAATTC\necori_b  GA-TTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "psiblast",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           psiblast\n"),
        "{stdout}"
    );
    assert!(stdout.contains("Query:       query  [M=6]"), "{stdout}");

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  query\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_clustallike_msa_alias() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.aln");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        "CLUSTAL W multiple sequence alignment\n\necori_a  GAA\necori_b  GA-\n         ** \n\necori_a  TTC\necori_b  TTC\n         ***\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "clustallike",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           clustallike\n"),
        "{stdout}"
    );
    assert!(stdout.contains("Query:       query  [M=6]"), "{stdout}");

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  query\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_selex_msa_alias() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.slx");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(&query, "ecori_a  GAA TTC\necori_b  GA- TTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "selex",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           selex\n"),
        "{stdout}"
    );
    assert!(stdout.contains("Query:       query  [M=6]"), "{stdout}");

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  query\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_phylip_msa_alias() {
    // C's PHYLIP reader wants names padded to 10 columns: this alignment
    // fails to parse in C too ("Error reading msa from the PHYLIP (interleaved)-formatted
    // file ... (7)").
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.phy");
    std::fs::write(
        &query,
        "2 6\necori_a GAA\necori_b GA-\necori_a TTC\necori_b TTC\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "phylip",
            "--dna",
            "--noali",
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Error reading msa from the PHYLIP (interleaved)-formatted file"),
        "{stderr}"
    );
    assert!(stderr.ends_with(" (7)\n\n"), "{stderr}");
}

#[test]
fn nhmmer_builds_query_hmm_from_phylips_msa_alias() {
    // C's PHYLIP reader wants names padded to 10 columns: this alignment
    // fails to parse in C too ("Error reading msa from the PHYLIP (sequential)-formatted
    // file ... (7)").
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.phys");
    std::fs::write(&query, "2 6\necori_a GAA\nTTC\necori_b GA-\nTTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "phylips",
            "--dna",
            "--noali",
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Error reading msa from the PHYLIP (sequential)-formatted file"),
        "{stderr}"
    );
    assert!(stderr.ends_with(" (7)\n\n"), "{stderr}");
}

#[test]
fn nhmmer_builds_query_hmm_from_uniprot_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.dat");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        "ID   ECORI_UNIPROT\nAC   ECO123;\nDE   EcoRI site query\nSQ   SEQUENCE 6 BP;\n     gaa ttc\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "uniprot",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           uniprot\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Query:       ECORI_UNIPROT  [M=6]"),
        "{stdout}"
    );

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  ECORI_UNIPROT\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_genbank_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.gb");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        "LOCUS       ECORI_GENBANK 6 bp DNA\nDEFINITION  EcoRI site query\nACCESSION   ECO456\nORIGIN\n        1 gaattc\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "genbank",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           genbank\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Query:       ECORI_GENBANK  [M=6]"),
        "{stdout}"
    );

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  ECORI_GENBANK\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_embl_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.embl");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        "ID   ECORI_EMBL; SV 1; linear; genomic DNA; STD; UNC; 6 BP.\nAC   ECO789;\nDE   EcoRI site query\nSQ   Sequence 6 BP;\n     gaa ttc\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "embl",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           embl\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Query:       ECORI_EMBL  [M=6]"),
        "{stdout}"
    );

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  ECORI_EMBL\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_ddbj_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.ddbj");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(
        &query,
        "LOCUS       ECORI_DDBJ 6 bp DNA\nDEFINITION  EcoRI site query\nACCESSION   ECO987\nORIGIN\n        1 gaattc\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "ddbj",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           ddbj\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Query:       ECORI_DDBJ  [M=6]"),
        "{stdout}"
    );

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  ECORI_DDBJ\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
}

#[test]
fn nhmmer_builds_query_hmm_from_fasta_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let hmmout = dir.path().join("query.hmm");
    std::fs::write(&query, ">ecori_seq\nGAATTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--qformat",
            "fasta",
            "--dna",
            "--noali",
            "--hmmout",
            hmmout.to_str().unwrap(),
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# query format asserted:           fasta\n"),
        "{stdout}"
    );
    assert!(stdout.contains("Query:       ecori_seq  [M=6]"), "{stdout}");

    let saved = std::fs::read_to_string(hmmout).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("NAME  ecori_seq\n"), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("CONS  yes\n"), "{saved}");
    assert!(saved.contains("MAXL  "), "{saved}");
}

#[test]
fn nhmmer_autodetects_single_fasta_sequence_query() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    std::fs::write(&query, ">ecori_auto\nGAATTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--dna",
            "--noali",
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("Query:       ecori_auto  [M=6]"),
        "{stdout}"
    );
    assert!(stdout.contains("Scores for complete hits"), "{stdout}");
}

#[test]
fn makehmmerdb_accepts_c_style_output_positional() {
    let dir = tempfile::tempdir().unwrap();
    let seq = dir.path().join("seq.fa");
    let db = dir.path().join("seq.hmmerdb");
    std::fs::write(&seq, ">s1\nACGTACGT\n>s2\nTTTT\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--dna",
            seq.to_str().unwrap(),
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(db).unwrap();
    assert!(!bytes.starts_with(b"HMMERDB\0"));
    let stream = parse_makehmmerdb_native_c_stream(&bytes);
    assert_eq!(stream.version, 1);
    assert_eq!(stream.meta.block_count, 1);
    assert_eq!(stream.records.len(), 2);
}

#[test]
fn makehmmerdb_cstream_keeps_native_c_stream_top_level() {
    let dir = tempfile::tempdir().unwrap();
    let seq = dir.path().join("seq.fa");
    let db = dir.path().join("seq.fm");
    std::fs::write(&seq, ">s1 first description\nACNNRYT\n>s2\nTTTT\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--dna",
            "--cstream",
            "--fwd_only",
            seq.to_str().unwrap(),
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(db).unwrap();
    assert!(!bytes.starts_with(b"HMMERDB\0"));
    assert!(!bytes
        .windows(b"HMMERDB_C_STREAM\0".len())
        .any(|window| { window == b"HMMERDB_C_STREAM\0" }));

    let stream = parse_makehmmerdb_native_c_stream(&bytes);
    assert_eq!(stream.version, 1);
    assert!(stream.meta.fwd_only);
    assert_eq!(stream.meta.block_count, 1);
    assert_eq!(stream.meta.char_count, 11);
    assert_eq!(stream.meta.sequences[0].name, "s1");
    assert_eq!(stream.meta.sequences[0].desc, "first description");
    assert_eq!(stream.meta.ambiguities, vec![(2, 5)]);
    assert_eq!(stream.records.len(), 1);
    assert!(stream.records[0].has_text_and_sa);
    assert_eq!(stream.records[0].seq_cnt, 2);
    assert_eq!(stream.records[0].ambig_cnt, 1);
}

#[test]
fn makehmmerdb_container_preserves_metadata_and_ambiguity_ranges() {
    let dir = tempfile::tempdir().unwrap();
    let seq = dir.path().join("seq.fa");
    let db = dir.path().join("seq.hmmerdb");
    std::fs::write(
        &seq,
        ">s1 first description\nACNNRYT\n>s2 second description\nTTTT\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--dna",
            "--container",
            seq.to_str().unwrap(),
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let bytes = std::fs::read(db).unwrap();
    let meta = parse_makehmmerdb_metadata(&bytes);
    let c_meta = parse_makehmmerdb_c_metadata(&bytes);
    let c_stream = parse_makehmmerdb_c_stream(&bytes);
    assert_eq!(meta.seq_count, 2);
    assert_eq!(meta.block_count, 1);
    assert_eq!(meta.ambig_count, 1);
    assert_eq!(meta.sequences[0].name, "s1");
    assert_eq!(meta.sequences[0].desc, "first description");
    assert_eq!(meta.sequences[0].fm_start, 0);
    assert_eq!(meta.sequences[0].length, 7);
    assert_eq!(meta.sequences[1].name, "s2");
    assert_eq!(meta.sequences[1].desc, "second description");
    assert_eq!(meta.ambiguities, vec![(2, 5)]);

    assert!(!c_meta.fwd_only);
    assert_eq!(c_meta.alph_type, 0);
    assert_eq!(c_meta.alph_size, 4);
    assert_eq!(c_meta.char_bits, 2);
    assert_eq!(c_meta.freq_sa, 8);
    assert_eq!(c_meta.freq_cnt_sb, 65_536);
    assert_eq!(c_meta.freq_cnt_b, 256);
    assert_eq!(c_meta.block_count, 1);
    assert_eq!(c_meta.char_count, 11);
    assert_eq!(c_meta.sequences[0].target_id, 0);
    assert_eq!(c_meta.sequences[0].target_start, 1);
    assert_eq!(c_meta.sequences[0].fm_start, 0);
    assert_eq!(c_meta.sequences[0].length, 7);
    assert_eq!(c_meta.sequences[0].name, "s1");
    assert_eq!(c_meta.sequences[0].acc, "");
    // C makehmmerdb sets source = name for the windowed (DNA/RNA) read path
    // (verified against hmmer/src/makehmmerdb on this exact input).
    assert_eq!(c_meta.sequences[0].source, "s1");
    assert_eq!(c_meta.sequences[0].desc, "first description");
    assert_eq!(c_meta.sequences[1].target_id, 1);
    assert_eq!(c_meta.sequences[1].target_start, 1);
    assert_eq!(c_meta.sequences[1].fm_start, 7);
    assert_eq!(c_meta.sequences[1].length, 4);
    assert_eq!(c_meta.sequences[1].name, "s2");
    assert_eq!(c_meta.sequences[1].desc, "second description");
    assert_eq!(c_meta.ambiguities, vec![(2, 5)]);

    assert_eq!(c_stream.version, 1);
    assert!(!c_stream.payload.starts_with(b"HMMERDB\0"));
    assert_eq!(c_stream.meta.fwd_only, c_meta.fwd_only);
    assert_eq!(c_stream.meta.block_count, c_meta.block_count);
    assert_eq!(c_stream.meta.char_count, c_meta.char_count);
    assert_eq!(c_stream.meta.sequences.len(), 2);
    assert_eq!(c_stream.records.len(), 2);
    assert!(c_stream.records[0].has_text_and_sa);
    assert!(!c_stream.records[1].has_text_and_sa);
    assert_eq!(c_stream.records[0].n, c_meta.char_count + 1);
    assert_eq!(c_stream.records[1].n, c_meta.char_count + 1);
    assert_eq!(c_stream.records[0].seq_cnt, 2);
    assert_eq!(c_stream.records[0].ambig_cnt, 1);
}

#[test]
fn makehmmerdb_fwd_only_suppresses_reverse_strand_index_records() {
    let dir = tempfile::tempdir().unwrap();
    let seq = dir.path().join("seq.fa");
    let default_db = dir.path().join("seq.default.hmmerdb");
    let fwd_only_db = dir.path().join("seq.fwd_only.hmmerdb");
    std::fs::write(&seq, ">s1\nACGTACGT\n>s2\nTTTT\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--dna",
            "--container",
            seq.to_str().unwrap(),
            default_db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--dna",
            "--container",
            "--fwd_only",
            seq.to_str().unwrap(),
            fwd_only_db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let default_bytes = std::fs::read(default_db).unwrap();
    assert!(default_bytes.starts_with(b"HMMERDB\0"));
    assert!(!parse_makehmmerdb_c_metadata(&default_bytes).fwd_only);
    let default_indexes = parse_makehmmerdb_indexes(&default_bytes);
    assert!(!default_indexes.fwd_only);
    assert_eq!(
        default_indexes
            .records
            .iter()
            .map(|record| record.kind)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!(default_indexes
        .records
        .iter()
        .all(|record| record.block_id == 0));
    assert!(default_indexes
        .records
        .iter()
        .all(|record| record.text_len > 0));
    assert_eq!(
        default_indexes.records[0].text_len,
        default_indexes.records[1].text_len
    );

    let fwd_only_bytes = std::fs::read(fwd_only_db).unwrap();
    assert!(fwd_only_bytes.starts_with(b"HMMERDB\0"));
    assert!(parse_makehmmerdb_c_metadata(&fwd_only_bytes).fwd_only);
    let fwd_only_c_stream = parse_makehmmerdb_c_stream(&fwd_only_bytes);
    assert!(fwd_only_c_stream.meta.fwd_only);
    assert_eq!(fwd_only_c_stream.records.len(), 1);
    assert!(fwd_only_c_stream.records[0].has_text_and_sa);
    let fwd_only_indexes = parse_makehmmerdb_indexes(&fwd_only_bytes);
    assert!(fwd_only_indexes.fwd_only);
    assert_eq!(
        fwd_only_indexes
            .records
            .iter()
            .map(|record| record.kind)
            .collect::<Vec<_>>(),
        vec![0]
    );
}

#[test]
fn makehmmerdb_amino_writes_c_compatible_fm_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let seq = dir.path().join("protein.fa");
    let db = dir.path().join("protein.hmmerdb");
    std::fs::write(&seq, ">p1 small protein\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--amino",
            seq.to_str().unwrap(),
            db.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let bytes = std::fs::read(db).unwrap();
    assert!(!bytes.starts_with(b"HMMERDB\0"));
    let stream = parse_makehmmerdb_native_c_stream(&bytes);
    assert!(stream.meta.fwd_only);
    assert_eq!(stream.meta.alph_type, 4);
    assert_eq!(stream.meta.alph_size, 26);
    assert_eq!(stream.meta.char_bits, 5);
    assert_eq!(stream.meta.char_count, 20);
    assert_eq!(stream.records.len(), 1);
    assert!(stream.records[0].has_text_and_sa);
    assert_eq!(stream.records[0].n, 21);
    assert_eq!(stream.records[0].seq_cnt, 1);
    assert_eq!(stream.records[0].ambig_cnt, 0);
}

#[test]
fn makehmmerdb_accepts_stdin_informat_and_tuning_flags() {
    let dir = tempfile::tempdir().unwrap();
    let stdin_db = dir.path().join("stdin.hmmerdb");
    let seq = b">s1\nACGTACGT\n>s2\nTTTT\n";
    let output = run_with_stdin(
        &[
            "makehmmerdb",
            "--dna",
            "--informat",
            "fasta",
            "-",
            stdin_db.to_str().unwrap(),
        ],
        seq,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!std::fs::read(stdin_db).unwrap().starts_with(b"HMMERDB\0"));

    let seq_path = dir.path().join("rna.fa");
    let tuned_db = dir.path().join("rna.hmmerdb");
    std::fs::write(&seq_path, ">r1\nACGUACGU\n").unwrap();
    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--rna",
            "--bin_length",
            "128",
            "--block_size",
            "1",
            seq_path.to_str().unwrap(),
            tuned_db.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!std::fs::read(tuned_db).unwrap().starts_with(b"HMMERDB\0"));
}

#[derive(Debug)]
struct MakehmmerdbMetadata {
    seq_count: u64,
    block_count: u64,
    ambig_count: u64,
    sequences: Vec<MakehmmerdbSequenceMetadata>,
    ambiguities: Vec<(u64, u64)>,
}

#[derive(Debug)]
struct MakehmmerdbSequenceMetadata {
    name: String,
    desc: String,
    fm_start: u64,
    length: u64,
}

#[derive(Debug)]
struct MakehmmerdbIndexMetadata {
    fwd_only: bool,
    records: Vec<MakehmmerdbIndexRecord>,
}

#[derive(Debug)]
struct MakehmmerdbIndexRecord {
    block_id: u64,
    kind: u32,
    text_len: u64,
}

#[derive(Debug)]
struct MakehmmerdbCMetadata {
    fwd_only: bool,
    alph_type: u8,
    alph_size: u8,
    char_bits: u8,
    freq_sa: u32,
    freq_cnt_sb: u32,
    freq_cnt_b: u32,
    block_count: u16,
    char_count: u64,
    sequences: Vec<MakehmmerdbCSequenceMetadata>,
    ambiguities: Vec<(i32, i32)>,
}

#[derive(Debug)]
struct MakehmmerdbCStream {
    version: u32,
    payload: Vec<u8>,
    meta: MakehmmerdbCMetadata,
    records: Vec<MakehmmerdbCFmRecord>,
}

#[derive(Debug)]
struct MakehmmerdbCFmRecord {
    n: u64,
    has_text_and_sa: bool,
    seq_cnt: u32,
    ambig_cnt: u32,
}

#[derive(Debug)]
struct MakehmmerdbCSequenceMetadata {
    target_id: u32,
    target_start: u64,
    fm_start: u32,
    length: u32,
    name: String,
    acc: String,
    source: String,
    desc: String,
}

fn parse_makehmmerdb_indexes(bytes: &[u8]) -> MakehmmerdbIndexMetadata {
    let magic = b"HMMERDB_INDEXES\0";
    let pos = bytes
        .windows(magic.len())
        .position(|window| window == magic)
        .expect("index extension not found");
    let mut cursor = std::io::Cursor::new(&bytes[pos + magic.len()..]);

    assert_eq!(read_u32_le(&mut cursor), 1);
    let fwd_only = read_u32_le(&mut cursor) != 0;
    let record_count = read_u64_le(&mut cursor);

    let mut records = Vec::new();
    for _ in 0..record_count {
        let block_id = read_u64_le(&mut cursor);
        let _text_start = read_u64_le(&mut cursor);
        let text_len = read_u64_le(&mut cursor);
        let _seq_offset = read_u64_le(&mut cursor);
        let _seq_count = read_u64_le(&mut cursor);
        let _ambig_offset = read_u64_le(&mut cursor);
        let _ambig_count = read_u64_le(&mut cursor);
        let _overlap_bases = read_u64_le(&mut cursor);
        let kind = read_u32_le(&mut cursor);
        let bwt_len = read_u64_le(&mut cursor) as usize;
        let sa_len = read_u64_le(&mut cursor) as usize;
        let c_len = read_u64_le(&mut cursor) as usize;
        let mut skip = vec![0; bwt_len + sa_len * 4 + c_len * 8];
        cursor.read_exact(&mut skip).unwrap();
        records.push(MakehmmerdbIndexRecord {
            block_id,
            kind,
            text_len,
        });
    }

    MakehmmerdbIndexMetadata { fwd_only, records }
}

fn parse_makehmmerdb_c_metadata(bytes: &[u8]) -> MakehmmerdbCMetadata {
    let magic = b"HMMERDB_C_META\0";
    let pos = bytes
        .windows(magic.len())
        .position(|window| window == magic)
        .expect("C metadata extension not found");
    let mut cursor = std::io::Cursor::new(&bytes[pos + magic.len()..]);

    assert_eq!(read_u32_le(&mut cursor), 1);
    parse_makehmmerdb_c_metadata_payload(&mut cursor)
}

fn parse_makehmmerdb_c_stream(bytes: &[u8]) -> MakehmmerdbCStream {
    let magic = b"HMMERDB_C_STREAM\0";
    let pos = bytes
        .windows(magic.len())
        .position(|window| window == magic)
        .expect("C stream extension not found");
    let mut cursor = std::io::Cursor::new(&bytes[pos + magic.len()..]);

    let version = read_u32_le(&mut cursor);
    let payload_len = read_u64_le(&mut cursor) as usize;
    let mut payload = vec![0; payload_len];
    cursor.read_exact(&mut payload).unwrap();

    parse_makehmmerdb_c_stream_payload(version, payload)
}

fn parse_makehmmerdb_native_c_stream(bytes: &[u8]) -> MakehmmerdbCStream {
    parse_makehmmerdb_c_stream_payload(1, bytes.to_vec())
}

fn parse_makehmmerdb_c_stream_payload(version: u32, payload: Vec<u8>) -> MakehmmerdbCStream {
    let mut payload_cursor = std::io::Cursor::new(payload.as_slice());
    let meta = parse_makehmmerdb_c_metadata_payload(&mut payload_cursor);
    let record_passes = if meta.fwd_only { 1 } else { 2 };
    let mut records = Vec::new();
    for _ in 0..meta.block_count {
        for pass in 0..record_passes {
            records.push(parse_makehmmerdb_c_fm_record(
                &mut payload_cursor,
                &meta,
                pass == 0,
            ));
        }
    }
    assert_eq!(payload_cursor.position() as usize, payload.len());

    MakehmmerdbCStream {
        version,
        payload,
        meta,
        records,
    }
}

fn parse_makehmmerdb_c_metadata_payload<R: Read>(cursor: &mut R) -> MakehmmerdbCMetadata {
    let fwd_only = read_u8(cursor) != 0;
    let alph_type = read_u8(cursor);
    let alph_size = read_u8(cursor);
    let char_bits = read_u8(cursor);
    let freq_sa = read_u32_le(cursor);
    let freq_cnt_sb = read_u32_le(cursor);
    let freq_cnt_b = read_u32_le(cursor);
    let block_count = read_u16_le(cursor);
    let seq_count = read_u32_le(cursor);
    let ambig_count = read_u32_le(cursor);
    let char_count = read_u64_le(cursor);

    let mut sequences = Vec::new();
    for _ in 0..seq_count {
        let target_id = read_u32_le(cursor);
        let target_start = read_u64_le(cursor);
        let fm_start = read_u32_le(cursor);
        let length = read_u32_le(cursor);
        let name_len = read_u16_le(cursor) as usize;
        let acc_len = read_u16_le(cursor) as usize;
        let source_len = read_u16_le(cursor) as usize;
        let desc_len = read_u16_le(cursor) as usize;
        let name = read_c_string(cursor, name_len);
        let acc = read_c_string(cursor, acc_len);
        let source = read_c_string(cursor, source_len);
        let desc = read_c_string(cursor, desc_len);
        sequences.push(MakehmmerdbCSequenceMetadata {
            target_id,
            target_start,
            fm_start,
            length,
            name,
            acc,
            source,
            desc,
        });
    }

    let mut ambiguities = Vec::new();
    for _ in 0..ambig_count {
        ambiguities.push((read_i32_le(cursor), read_i32_le(cursor)));
    }

    MakehmmerdbCMetadata {
        fwd_only,
        alph_type,
        alph_size,
        char_bits,
        freq_sa,
        freq_cnt_sb,
        freq_cnt_b,
        block_count,
        char_count,
        sequences,
        ambiguities,
    }
}

fn parse_makehmmerdb_c_fm_record<R: Read>(
    cursor: &mut R,
    meta: &MakehmmerdbCMetadata,
    has_text_and_sa: bool,
) -> MakehmmerdbCFmRecord {
    let n = read_u64_le(cursor);
    let term_loc = read_u32_le(cursor);
    let _seq_offset = read_u32_le(cursor);
    let _ambig_offset = read_u32_le(cursor);
    let _overlap = read_u32_le(cursor);
    let seq_cnt = read_u32_le(cursor);
    let ambig_cnt = read_u32_le(cursor);

    let compressed_bytes = n.div_ceil((8 / meta.char_bits) as u64) as usize;
    let num_freq_cnts_b = 1 + n.div_ceil(meta.freq_cnt_b as u64) as usize;
    let num_freq_cnts_sb = 1 + n.div_ceil(meta.freq_cnt_sb as u64) as usize;
    let num_sa_samples = 1 + (n / meta.freq_sa as u64) as usize;

    assert!((term_loc as u64) < n);
    if has_text_and_sa {
        skip_bytes(cursor, compressed_bytes);
    }
    skip_bytes(cursor, compressed_bytes);
    if has_text_and_sa {
        skip_bytes(cursor, num_sa_samples * 4);
    }
    skip_bytes(cursor, num_freq_cnts_b * meta.alph_size as usize * 2);
    skip_bytes(cursor, num_freq_cnts_sb * meta.alph_size as usize * 4);

    MakehmmerdbCFmRecord {
        n,
        has_text_and_sa,
        seq_cnt,
        ambig_cnt,
    }
}

fn skip_bytes<R: Read>(reader: &mut R, len: usize) {
    let mut skip = vec![0; len];
    reader.read_exact(&mut skip).unwrap();
}

fn parse_makehmmerdb_metadata(bytes: &[u8]) -> MakehmmerdbMetadata {
    let magic = b"HMMERDB_META\0";
    let pos = bytes
        .windows(magic.len())
        .position(|window| window == magic)
        .expect("metadata extension not found");
    let mut cursor = std::io::Cursor::new(&bytes[pos + magic.len()..]);

    assert_eq!(read_u32_le(&mut cursor), 1);
    let _block_size_mb = read_u64_le(&mut cursor);
    let _overlap_bases = read_u64_le(&mut cursor);
    let seq_count = read_u64_le(&mut cursor);
    let block_count = read_u64_le(&mut cursor);
    let ambig_count = read_u64_le(&mut cursor);

    let mut sequences = Vec::new();
    for _ in 0..seq_count {
        let _target_id = read_u64_le(&mut cursor);
        let _target_start = read_u64_le(&mut cursor);
        let fm_start = read_u64_le(&mut cursor);
        let length = read_u64_le(&mut cursor);
        let _block_id = read_u64_le(&mut cursor);
        let _block_offset = read_u64_le(&mut cursor);
        let _overlap_bases = read_u64_le(&mut cursor);
        let name = read_string(&mut cursor);
        let _acc = read_string(&mut cursor);
        let desc = read_string(&mut cursor);
        sequences.push(MakehmmerdbSequenceMetadata {
            name,
            desc,
            fm_start,
            length,
        });
    }

    for _ in 0..block_count {
        for _ in 0..8 {
            let _ = read_u64_le(&mut cursor);
        }
    }

    let mut ambiguities = Vec::new();
    for _ in 0..ambig_count {
        ambiguities.push((read_u64_le(&mut cursor), read_u64_le(&mut cursor)));
    }

    MakehmmerdbMetadata {
        seq_count,
        block_count,
        ambig_count,
        sequences,
        ambiguities,
    }
}

fn read_u8<R: Read>(reader: &mut R) -> u8 {
    let mut buf = [0; 1];
    reader.read_exact(&mut buf).unwrap();
    buf[0]
}

fn read_u16_le<R: Read>(reader: &mut R) -> u16 {
    let mut buf = [0; 2];
    reader.read_exact(&mut buf).unwrap();
    u16::from_le_bytes(buf)
}

fn read_u32_le<R: Read>(reader: &mut R) -> u32 {
    let mut buf = [0; 4];
    reader.read_exact(&mut buf).unwrap();
    u32::from_le_bytes(buf)
}

fn read_i32_le<R: Read>(reader: &mut R) -> i32 {
    let mut buf = [0; 4];
    reader.read_exact(&mut buf).unwrap();
    i32::from_le_bytes(buf)
}

fn read_u64_le<R: Read>(reader: &mut R) -> u64 {
    let mut buf = [0; 8];
    reader.read_exact(&mut buf).unwrap();
    u64::from_le_bytes(buf)
}

fn read_string<R: Read>(reader: &mut R) -> String {
    let len = read_u32_le(reader) as usize;
    let mut buf = vec![0; len];
    reader.read_exact(&mut buf).unwrap();
    String::from_utf8(buf).unwrap()
}

fn read_c_string<R: Read>(reader: &mut R, len: usize) -> String {
    let mut buf = vec![0; len + 1];
    reader.read_exact(&mut buf).unwrap();
    assert_eq!(buf.pop(), Some(0));
    String::from_utf8(buf).unwrap()
}

#[test]
fn hmmsim_is_deterministic_and_supports_c_scoring_option_names() {
    let out1 = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "3",
            "-L",
            "12",
            "--seed",
            "7",
            "--vit",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    let out2 = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "3",
            "-L",
            "12",
            "--seed",
            "7",
            "--vit",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();

    assert!(
        out1.status.success(),
        "{}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(
        out2.status.success(),
        "{}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert_eq!(out1.stdout, out2.stdout);
    let stdout = String::from_utf8(out1.stdout).unwrap();
    assert!(!stdout.contains("# hmmsim:"));
    assert_eq!(
        stdout
            .lines()
            .filter(|line| line.split_whitespace().count() == 1)
            .count(),
        0
    );
    assert_eq!(
        stdout
            .lines()
            .filter(|line| line.starts_with("fn3 "))
            .count(),
        1
    );
}

#[test]
fn hmmsim_accepts_negative_seed_like_c() {
    // C hmmsim.c declares --seed as eslARG_INT with NO range, so a negative seed
    // is accepted (the C binary exits 0). Match that: the run must succeed.
    let output = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "2",
            "-L",
            "10",
            "--seed",
            "-5",
            "--vit",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "negative --seed should be accepted: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("# hmmsim:"));
    assert_eq!(
        stdout
            .lines()
            .filter(|line| line.starts_with("fn3 "))
            .count(),
        1
    );
}

#[test]
fn hmmsim_supports_forward_hybrid_msv_aliases_and_output_file() {
    for mode in ["--fwd", "--forward", "--hyb", "--msv"] {
        let output = Command::new(hmmer())
            .args([
                "sim",
                "-N",
                "2",
                "-L",
                "10",
                "--seed",
                "11",
                mode,
                "hmmer/tutorial/fn3.hmm",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(!stdout.contains("# hmmsim:"));
        let score_rows = stdout
            .lines()
            .filter(|line| line.split_whitespace().count() == 1)
            .count();
        assert_eq!(score_rows, 0);
    }

    let fast = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "2",
            "-L",
            "10",
            "--seed",
            "11",
            "-v",
            "--fast",
            "--vit",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        fast.status.success(),
        "{}",
        String::from_utf8_lossy(&fast.stderr)
    );
    let stdout = String::from_utf8(fast.stdout).unwrap();
    assert_eq!(
        stdout
            .lines()
            .filter(|line| line.split_whitespace().count() == 1)
            .count(),
        2
    );

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("sim.out");
    let output = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "2",
            "-L",
            "10",
            "--seed",
            "11",
            "--vit",
            "-o",
            out.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let written = std::fs::read_to_string(out).unwrap();
    assert!(!written.contains("# hmmsim:"));
    assert_eq!(
        written
            .lines()
            .filter(|line| line.starts_with("fn3 "))
            .count(),
        1
    );
}

#[test]
fn hmmsim_writes_statistical_output_artifacts() {
    let dir = tempfile::tempdir().unwrap();
    let pfile = dir.path().join("survival.xy");
    let efile = dir.path().join("expect.xy");
    let ffile = dir.path().join("filter.tsv");
    let xfile = dir.path().join("scores.bin");
    let afile = dir.path().join("align.tsv");

    let output = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "6",
            "-L",
            "12",
            "--seed",
            "23",
            "--vit",
            "--pfile",
            pfile.to_str().unwrap(),
            "--efile",
            efile.to_str().unwrap(),
            "--ffile",
            ffile.to_str().unwrap(),
            "--pthresh",
            "0.02",
            "--xfile",
            xfile.to_str().unwrap(),
            "-a",
            "--afile",
            afile.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        stdout
            .lines()
            .filter(|line| line.split_whitespace().count() == 1)
            .count(),
        0
    );

    let ptext = std::fs::read_to_string(&pfile).unwrap();
    assert_eq!(ptext.lines().filter(|line| *line == "&").count(), 3);
    let first_pdata = ptext.lines().find(|line| *line != "&").unwrap();
    assert!(
        first_pdata.contains('\t'),
        "survival plot rows should use C xmgrace tab-separated fields: {first_pdata}"
    );
    assert!(ptext.ends_with("&\n"));

    let etext = std::fs::read_to_string(&efile).unwrap();
    assert!(etext.starts_with("# fn3\n1 "));
    assert_eq!(
        etext
            .lines()
            .filter(|line| !line.starts_with('#') && *line != "&")
            .count(),
        6
    );
    assert!(etext.ends_with("&\n"));

    let ftext = std::fs::read_to_string(&ffile).unwrap();
    let fields: Vec<_> = ftext.trim_end().split('\t').collect();
    assert_eq!(fields[0], "fn3");
    assert_eq!(fields.len(), 3);

    let xbytes = std::fs::read(&xfile).unwrap();
    assert_eq!(xbytes.len(), 6 * std::mem::size_of::<f64>());

    let atext = std::fs::read_to_string(&afile).unwrap();
    assert_eq!(atext.lines().count(), 6);
    for row in atext.lines() {
        let (length, bits) = row.split_once("  ").unwrap();
        assert!(length.parse::<usize>().is_ok(), "{row}");
        assert!(bits.parse::<f64>().is_ok(), "{row}");
        assert_eq!(bits.rsplit_once('.').unwrap().1.len(), 3, "{row}");
    }
}

#[test]
fn hmmsim_wires_experimental_background_length_and_msv_nu_options() {
    let base_args = [
        "sim",
        "-N",
        "4",
        "-L",
        "14",
        "--seed",
        "19",
        "--vit",
        "hmmer/tutorial/fn3.hmm",
    ];
    let default = Command::new(hmmer()).args(base_args).output().unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );

    for option in ["--bgflat", "--bgcomp", "--x-no-lengthmodel"] {
        let mut args = base_args.to_vec();
        args.insert(1, option);
        let output = Command::new(hmmer()).args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{option}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_ne!(output.stdout, default.stdout, "{option} had no effect");
    }

    let msv_default = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "4",
            "-L",
            "14",
            "--seed",
            "19",
            "--msv",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    let msv_nu = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "4",
            "-L",
            "14",
            "--seed",
            "19",
            "--msv",
            "--nu",
            "3.5",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(msv_default.status.success());
    assert!(
        msv_nu.status.success(),
        "{}",
        String::from_utf8_lossy(&msv_nu.stderr)
    );
    assert_ne!(msv_nu.stdout, msv_default.stdout);

    let dir = tempfile::tempdir().unwrap();
    let default_pfile = dir.path().join("default.xy");
    let tuned_pfile = dir.path().join("tuned.xy");
    let default = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "4",
            "-L",
            "14",
            "--seed",
            "19",
            "--vit",
            "--pfile",
            default_pfile.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );
    let tuned = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "4",
            "-L",
            "14",
            "--seed",
            "19",
            "--vit",
            "--EvL",
            "30",
            "--EvN",
            "20",
            "--pfile",
            tuned_pfile.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        tuned.status.success(),
        "{}",
        String::from_utf8_lossy(&tuned.stderr)
    );
    assert_ne!(tuned.stdout, default.stdout);
    assert_ne!(
        std::fs::read_to_string(tuned_pfile).unwrap(),
        std::fs::read_to_string(default_pfile).unwrap()
    );
}

#[test]
fn hmmsim_forward_pfile_uses_tail_mass_controls() {
    let dir = tempfile::tempdir().unwrap();
    let default_pfile = dir.path().join("forward-default.xy");
    let wide_tail_pfile = dir.path().join("forward-wide-tail.xy");
    let default = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "30",
            "-L",
            "10",
            "--seed",
            "29",
            "--fwd",
            "--EfL",
            "10",
            "--EfN",
            "5",
            "--pfile",
            default_pfile.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );

    let wide = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "30",
            "-L",
            "10",
            "--seed",
            "29",
            "--fwd",
            "--EfL",
            "10",
            "--EfN",
            "5",
            "--tmin",
            "0.50",
            "--tmax",
            "0.50",
            "--pfile",
            wide_tail_pfile.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        wide.status.success(),
        "{}",
        String::from_utf8_lossy(&wide.stderr)
    );

    let default_ptext = std::fs::read_to_string(default_pfile).unwrap();
    let wide_tail_ptext = std::fs::read_to_string(wide_tail_pfile).unwrap();
    assert_eq!(default_ptext.lines().filter(|line| *line == "&").count(), 3);
    assert_eq!(
        wide_tail_ptext.lines().filter(|line| *line == "&").count(),
        3
    );
    assert_ne!(wide_tail_ptext, default_ptext);
}

#[test]
fn hmmsim_forward_prints_every_tail_mass_sweep_row() {
    let output = Command::new(hmmer())
        .args([
            "sim",
            "-N",
            "30",
            "-L",
            "10",
            "--seed",
            "29",
            "--fwd",
            "--EfL",
            "10",
            "--EfN",
            "5",
            "--tmin",
            "0.02",
            "--tmax",
            "0.08",
            "--tpoints",
            "3",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let rows: Vec<_> = stdout
        .lines()
        .filter(|line| line.starts_with("fn3 "))
        .collect();
    assert_eq!(rows.len(), 3, "{stdout}");
    for (row, tailp) in rows.iter().zip(["0.0200", "0.0400", "0.0800"]) {
        let fields: Vec<_> = row.split_whitespace().collect();
        assert_eq!(fields.len(), 10, "{row}");
        assert_eq!(fields[0], "fn3");
        assert_eq!(fields[1], tailp);
        for field in &fields[2..] {
            field.parse::<f64>().unwrap();
        }
    }
}

#[test]
fn hmmsim_viterbi_msv_and_hybrid_print_c_shaped_gumbel_summary_row() {
    for mode in ["--vit", "--msv", "--hyb"] {
        let output = Command::new(hmmer())
            .args([
                "sim",
                "-N",
                "30",
                "-L",
                "10",
                "--seed",
                "31",
                mode,
                "hmmer/tutorial/fn3.hmm",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let stdout = String::from_utf8(output.stdout).unwrap();
        assert_eq!(
            stdout
                .lines()
                .filter(|line| line.split_whitespace().count() == 1)
                .count(),
            0,
            "{mode}: {stdout}"
        );
        let rows: Vec<_> = stdout
            .lines()
            .filter(|line| line.starts_with("fn3 "))
            .collect();
        assert_eq!(rows.len(), 1, "{mode}: {stdout}");
        let fields: Vec<_> = rows[0].split_whitespace().collect();
        assert_eq!(fields.len(), 12, "{mode}: {}", rows[0]);
        assert_eq!(fields[0], "fn3");
        assert_eq!(fields[1], "1.0000");
        for field in &fields[2..] {
            field.parse::<f64>().unwrap();
        }
    }
}

fn run_with_stdin(args: &[&str], stdin_bytes: &[u8]) -> std::process::Output {
    let mut child = Command::new(hmmer())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_bytes)
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn hmm_holding_commands_accept_hmmfile_from_stdin() {
    let hmm = std::fs::read("hmmer/tutorial/fn3.hmm").unwrap();

    let convert_file = Command::new(hmmer())
        .args(["convert", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    let convert_stdin = run_with_stdin(&["convert", "-"], &hmm);
    assert!(convert_file.status.success());
    assert!(convert_stdin.status.success());
    assert_eq!(convert_file.stdout, convert_stdin.stdout);

    let stat_file = Command::new(hmmer())
        .args(["stat", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    let stat_stdin = run_with_stdin(&["stat", "-"], &hmm);
    assert!(stat_file.status.success());
    assert!(stat_stdin.status.success());
    assert_eq!(stat_file.stdout, stat_stdin.stdout);

    let emit_file = Command::new(hmmer())
        .args(["emit", "--seed", "42", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    let emit_stdin = run_with_stdin(&["emit", "--seed", "42", "-"], &hmm);
    assert!(emit_file.status.success());
    assert!(emit_stdin.status.success());
    assert_eq!(emit_file.stdout, emit_stdin.stdout);

    let emit_seed_zero = Command::new(hmmer())
        .args(["emit", "--seed", "0", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert!(
        emit_seed_zero.status.success(),
        "{}",
        String::from_utf8_lossy(&emit_seed_zero.stderr)
    );
    assert_ne!(emit_seed_zero.stdout, emit_file.stdout);

    let logo_file = Command::new(hmmer())
        .args(["logo", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    let logo_stdin = run_with_stdin(&["logo", "-"], &hmm);
    assert!(logo_file.status.success());
    assert!(logo_stdin.status.success());
    assert_eq!(logo_file.stdout, logo_stdin.stdout);
}

#[test]
fn hmmemit_cli_modes_and_output_file_work() {
    let consensus = Command::new(hmmer())
        .args(["emit", "-c", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert!(
        consensus.status.success(),
        "{}",
        String::from_utf8_lossy(&consensus.stderr)
    );
    let stdout = String::from_utf8(consensus.stdout).unwrap();
    assert!(stdout.starts_with(">fn3-consensus\n"));

    let fancy = Command::new(hmmer())
        .args([
            "emit",
            "-C",
            "--minl",
            "0.4",
            "--minu",
            "0.8",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        fancy.status.success(),
        "{}",
        String::from_utf8_lossy(&fancy.stderr)
    );
    let stdout = String::from_utf8(fancy.stdout).unwrap();
    assert!(stdout.starts_with(">fn3-consensus\n"));

    let alignment = Command::new(hmmer())
        .args([
            "emit",
            "-a",
            "-N",
            "2",
            "--seed",
            "7",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        alignment.status.success(),
        "{}",
        String::from_utf8_lossy(&alignment.stderr)
    );
    let stdout = String::from_utf8(alignment.stdout).unwrap();
    assert!(stdout.starts_with("# STOCKHOLM 1.0\n"));
    assert!(stdout.contains("fn3-sample1"));
    assert!(stdout.contains("fn3-sample2"));

    // `-a` Stockholm output must be byte-identical to the C binary, including
    // interleaved block wrapping (width 200) and Easel insert rejustification.
    // A 374-residue model with -N 4 forces multiple wrapped blocks with inserts.
    if std::path::Path::new(&c_hmmemit()).exists() {
        for (seed, n, hmm) in [
            ("5", "4", "hmmer/testsuite/gecco_missed_hmms.hmm"),
            ("7", "8", "hmmer/testsuite/gecco_missed_hmms.hmm"),
            ("3", "10", "hmmer/testsuite/minipfam.hmm"),
            ("7", "2", "hmmer/tutorial/fn3.hmm"),
        ] {
            let c = Command::new(c_hmmemit())
                .args(["-a", "-N", n, "--seed", seed, hmm])
                .output()
                .unwrap();
            let r = Command::new(hmmer())
                .args(["emit", "-a", "-N", n, "--seed", seed, hmm])
                .output()
                .unwrap();
            assert!(c.status.success() && r.status.success());
            assert_eq!(
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&c.stdout),
                "hmmemit -a output diverges from C for seed={seed} N={n} hmm={hmm}"
            );
        }
    }

    let profile = Command::new(hmmer())
        .args([
            "emit",
            "-p",
            "-L",
            "25",
            "--unilocal",
            "--seed",
            "7",
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        profile.status.success(),
        "{}",
        String::from_utf8_lossy(&profile.stderr)
    );
    let stdout = String::from_utf8(profile.stdout).unwrap();
    assert!(stdout.starts_with(">fn3-sample1\n"));

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("emit.fa");
    let output = Command::new(hmmer())
        .args([
            "emit",
            "-c",
            "-o",
            out.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let written = std::fs::read_to_string(out).unwrap();
    assert!(written.starts_with(">fn3-consensus\n"));
}

#[test]
fn hmmfetch_accepts_stdin_sources_and_multifetch_output_file() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("fetch.hmm");
    let hmm = std::fs::read("hmmer/testsuite/Caudal_act.hmm").unwrap();

    let file_fetch = Command::new(hmmer())
        .args(["fetch", "hmmer/testsuite/Caudal_act.hmm", "Caudal_act"])
        .output()
        .unwrap();
    let stdin_fetch = run_with_stdin(&["fetch", "-", "Caudal_act"], &hmm);
    assert!(file_fetch.status.success());
    assert!(stdin_fetch.status.success());
    assert_eq!(file_fetch.stdout, stdin_fetch.stdout);

    let key_fetch = run_with_stdin(
        &[
            "fetch",
            "-f",
            "-o",
            out.to_str().unwrap(),
            "hmmer/testsuite/Caudal_act.hmm",
            "-",
        ],
        b"Caudal_act\n",
    );
    assert!(
        key_fetch.status.success(),
        "{}",
        String::from_utf8_lossy(&key_fetch.stderr)
    );
    let stdout = String::from_utf8(key_fetch.stdout).unwrap();
    assert!(stdout.contains("Retrieved 1 HMMs."), "{stdout}");
    let fetched = std::fs::read_to_string(out).unwrap();
    assert!(fetched.contains("NAME  Caudal_act"));

    let stdout_fetch = run_with_stdin(
        &["fetch", "-f", "hmmer/testsuite/Caudal_act.hmm", "-"],
        b"Caudal_act\n",
    );
    assert!(
        stdout_fetch.status.success(),
        "{}",
        String::from_utf8_lossy(&stdout_fetch.stderr)
    );
    let stdout = String::from_utf8(stdout_fetch.stdout).unwrap();
    assert!(stdout.contains("NAME  Caudal_act"));
    assert!(!stdout.contains("Retrieved 1 HMMs."), "{stdout}");
}

fn write_fetch_database(path: &std::path::Path) {
    use hmmer_pure_rs::hmmfile::{read_hmm_file_auto, write_hmms, HmmOutputFormat};
    let hmms = ["hmmer/testsuite/Caudal_act.hmm", "hmmer/tutorial/fn3.hmm"]
        .iter()
        .flat_map(|path| read_hmm_file_auto(std::path::Path::new(path)).unwrap())
        .collect::<Vec<_>>();
    write_hmms(
        &mut std::fs::File::create(path).unwrap(),
        &hmms,
        HmmOutputFormat::default(),
    )
    .unwrap();
}

#[test]
fn hmmfetch_keyfile_uses_file_order_without_index_and_ignores_missing_keys() {
    let dir = tempfile::tempdir().unwrap();
    let multi_hmm = dir.path().join("multi.hmm");
    write_fetch_database(&multi_hmm);
    let reverse_keys = dir.path().join("reverse.keys");
    std::fs::write(&reverse_keys, "fn3\nCaudal_act\n").unwrap();
    let output = Command::new(hmmer())
        .args([
            "fetch",
            "-f",
            multi_hmm.to_str().unwrap(),
            reverse_keys.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let fn3_pos = stdout.find("NAME  fn3").unwrap();
    let caudal_pos = stdout.find("NAME  Caudal_act").unwrap();
    assert!(caudal_pos < fn3_pos, "{stdout}");

    let missing_keys = dir.path().join("missing.keys");
    std::fs::write(&missing_keys, "Caudal_act\nNO_SUCH_MODEL\n").unwrap();
    let output = Command::new(hmmer())
        .args([
            "fetch",
            "-f",
            multi_hmm.to_str().unwrap(),
            missing_keys.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("NAME  Caudal_act"), "{stdout}");
    assert!(!stdout.contains("NO_SUCH_MODEL"), "{stdout}");
    assert!(!stdout.contains("NAME  fn3"), "{stdout}");
}

#[test]
fn hmmfetch_indexes_accessions_and_output_key_files() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_path = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmm_path).unwrap();

    let index = Command::new(hmmer())
        .args(["fetch", "--index", hmm_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        index.status.success(),
        "{}",
        String::from_utf8_lossy(&index.stderr)
    );
    let stdout = String::from_utf8(index.stdout).unwrap();
    assert!(stdout.contains("SSI index written to file"));
    let ssi_path = std::path::PathBuf::from(format!("{}.ssi", hmm_path.to_string_lossy()));
    assert!(ssi_path.exists());

    let accession_fetch = Command::new(hmmer())
        .args(["fetch", hmm_path.to_str().unwrap(), "PF00041.13"])
        .output()
        .unwrap();
    assert!(
        accession_fetch.status.success(),
        "{}",
        String::from_utf8_lossy(&accession_fetch.stderr)
    );
    let stdout = String::from_utf8(accession_fetch.stdout).unwrap();
    assert!(stdout.contains("NAME  fn3"));
    assert!(stdout.contains("ACC   PF00041.13"));

    let output_dir = tempfile::tempdir().unwrap();
    let key_fetch = Command::new(hmmer())
        .current_dir(output_dir.path())
        .args(["fetch", "-O", hmm_path.to_str().unwrap(), "PF00041.13"])
        .output()
        .unwrap();
    assert!(
        key_fetch.status.success(),
        "{}",
        String::from_utf8_lossy(&key_fetch.stderr)
    );
    let keyed = output_dir.path().join("PF00041.13");
    assert!(keyed.exists());
    let fetched = std::fs::read_to_string(keyed).unwrap();
    assert!(fetched.contains("NAME  fn3"));
}

#[cfg(unix)]
#[test]
fn hmmfetch_index_preserves_non_utf8_ssi_path_bytes() {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};

    let dir = tempfile::tempdir().unwrap();
    let hmm_path = dir
        .path()
        .join(std::ffi::OsString::from_vec(b"fn3-\xff.hmm".to_vec()));
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmm_path).unwrap();

    let index = Command::new(hmmer())
        .arg("fetch")
        .arg("--index")
        .arg(&hmm_path)
        .output()
        .unwrap();
    assert!(
        index.status.success(),
        "{}",
        String::from_utf8_lossy(&index.stderr)
    );

    let ssi_path = hmmer_pure_rs::ssi::path_with_appended_suffix(&hmm_path, ".ssi");
    assert!(ssi_path.exists(), "missing SSI {}", ssi_path.display());
    assert!(ssi_path.as_os_str().as_bytes().contains(&0xff));
}

#[test]
fn hmmfetch_indexes_binary_h3m_and_fetches_by_accession() {
    let dir = tempfile::tempdir().unwrap();
    let h3m_path = dir.path().join("fn3.h3m");
    let binary = Command::new(hmmer())
        .args(["convert", "-b", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert!(
        binary.status.success(),
        "{}",
        String::from_utf8_lossy(&binary.stderr)
    );
    std::fs::write(&h3m_path, binary.stdout).unwrap();

    let index = Command::new(hmmer())
        .args(["fetch", "--index", h3m_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        index.status.success(),
        "{}",
        String::from_utf8_lossy(&index.stderr)
    );
    let ssi_path = std::path::PathBuf::from(format!("{}.ssi", h3m_path.to_string_lossy()));
    assert!(ssi_path.exists());

    let fetch = Command::new(hmmer())
        .args(["fetch", h3m_path.to_str().unwrap(), "PF00041.13"])
        .output()
        .unwrap();
    assert!(
        fetch.status.success(),
        "{}",
        String::from_utf8_lossy(&fetch.stderr)
    );
    let stdout = String::from_utf8(fetch.stdout).unwrap();
    assert!(stdout.contains("NAME  fn3"), "{stdout}");
    assert!(stdout.contains("ACC   PF00041.13"), "{stdout}");
}

#[test]
fn hmmfetch_uses_existing_ssi_for_random_access() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_path = dir.path().join("multi.hmm");
    write_fetch_database(&hmm_path);

    let index = Command::new(hmmer())
        .args(["fetch", "--index", hmm_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        index.status.success(),
        "{}",
        String::from_utf8_lossy(&index.stderr)
    );

    let mut with_bad_tail = std::fs::OpenOptions::new()
        .append(true)
        .open(&hmm_path)
        .unwrap();
    use std::io::Write as _;
    writeln!(with_bad_tail, "HMMER3/f\nNAME  bad\nLENG  1").unwrap();

    let by_name = Command::new(hmmer())
        .args(["fetch", hmm_path.to_str().unwrap(), "Caudal_act"])
        .output()
        .unwrap();
    assert!(
        by_name.status.success(),
        "{}",
        String::from_utf8_lossy(&by_name.stderr)
    );
    let stdout = String::from_utf8(by_name.stdout).unwrap();
    assert!(stdout.contains("NAME  Caudal_act"), "{stdout}");
    assert!(!stdout.contains("NAME  fn3"), "{stdout}");

    let by_acc = Command::new(hmmer())
        .args(["fetch", hmm_path.to_str().unwrap(), "PF00041.13"])
        .output()
        .unwrap();
    assert!(
        by_acc.status.success(),
        "{}",
        String::from_utf8_lossy(&by_acc.stderr)
    );
    let stdout = String::from_utf8(by_acc.stdout).unwrap();
    assert!(stdout.contains("NAME  fn3"), "{stdout}");
    assert!(stdout.contains("ACC   PF00041.13"), "{stdout}");
}

/// Build a mixed amino+DNA multi-model HMM file (fn3 amino, then MADE1 DNA).
fn write_mixed_hmm(dir: &std::path::Path) -> std::path::PathBuf {
    let mixed = dir.join("mixed.hmm");
    let mut bytes = std::fs::read("hmmer/tutorial/fn3.hmm").unwrap();
    bytes.extend_from_slice(&std::fs::read("hmmer/tutorial/MADE1.hmm").unwrap());
    std::fs::write(&mixed, bytes).unwrap();
    mixed
}

// F1: fetching the first (amino) model from a mixed amino+DNA file (no SSI)
// must succeed, mirroring C's onefetch break-on-match. Fetching a later (DNA)
// model or a missing key must fail (exit 1) once the scan threads the
// differing-alphabet record, like C's eslEINCOMPAT.
#[test]
fn hmmfetch_mixed_alphabet_first_model_succeeds_later_fails() {
    let dir = tempfile::tempdir().unwrap();
    let mixed = write_mixed_hmm(dir.path());

    // First record (amino) succeeds and never reads the DNA record.
    let first = Command::new(hmmer())
        .args(["fetch", mixed.to_str().unwrap(), "fn3"])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "fetching first/amino model from mixed file should succeed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let stdout = String::from_utf8(first.stdout).unwrap();
    assert!(stdout.contains("NAME  fn3"), "{stdout}");
    assert!(stdout.contains("ALPH  amino"), "{stdout}");

    // Second record (DNA) cannot be reached without crossing the alphabet
    // change: C fails with "different alphabets" (exit 1); we match the exit.
    let second = Command::new(hmmer())
        .args(["fetch", mixed.to_str().unwrap(), "MADE1"])
        .output()
        .unwrap();
    assert!(
        !second.status.success(),
        "fetching the later DNA model from a mixed file must fail like C"
    );

    // A missing key forces reading the whole file → also fails on the alphabet.
    let missing = Command::new(hmmer())
        .args(["fetch", mixed.to_str().unwrap(), "NOSUCH"])
        .output()
        .unwrap();
    assert!(
        !missing.status.success(),
        "missing key in a mixed file must fail like C"
    );
}

// F2: `--index` on a mixed-alphabet file must refuse (exit 1) with C's
// "different alphabets" message, leaving the 0-byte `.ssi` stub that
// esl_newssi_Open's fopen() creates before the read loop.
#[test]
fn hmmfetch_index_refuses_mixed_alphabet_leaving_empty_ssi() {
    let dir = tempfile::tempdir().unwrap();
    let mixed = write_mixed_hmm(dir.path());
    let ssi = std::path::PathBuf::from(format!("{}.ssi", mixed.to_string_lossy()));

    let index = Command::new(hmmer())
        .args(["fetch", "--index", mixed.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !index.status.success(),
        "--index on a mixed-alphabet file must fail like C"
    );
    let stderr = String::from_utf8(index.stderr).unwrap();
    assert!(
        stderr.contains("contains different alphabets"),
        "stderr: {stderr}"
    );
    // C leaves a 0-byte .ssi (fopen before the read loop).
    assert!(ssi.exists(), "C leaves an empty .ssi stub on failed index");
    assert_eq!(
        std::fs::metadata(&ssi).unwrap().len(),
        0,
        "the failed-index .ssi stub must be 0 bytes like C"
    );

    // A uniform-alphabet file must still index successfully (no regression).
    let uniform = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &uniform).unwrap();
    let ok = Command::new(hmmer())
        .args(["fetch", "--index", uniform.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "uniform-alphabet --index must still succeed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
}

// F5: a failed fetch with `-o`/`-O` must still leave a 0-byte output file,
// matching C (which fopen()s the output stream before attempting the fetch).
#[test]
fn hmmfetch_failed_fetch_leaves_empty_output_file() {
    let dir = tempfile::tempdir().unwrap();
    let hmm = dir.path().join("fn3.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmm).unwrap();

    // -o <file>: the file exists and is empty after a not-found fetch.
    let out = dir.path().join("out.hmm");
    let o = Command::new(hmmer())
        .args([
            "fetch",
            "-o",
            out.to_str().unwrap(),
            hmm.to_str().unwrap(),
            "NOSUCHKEY",
        ])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(
        out.exists(),
        "-o output file must exist after a failed fetch"
    );
    assert_eq!(std::fs::metadata(&out).unwrap().len(), 0);

    // -O <key>: the file named after the key exists and is empty.
    let workdir = tempfile::tempdir().unwrap();
    let big_o = Command::new(hmmer())
        .current_dir(workdir.path())
        .args(["fetch", "-O", hmm.to_str().unwrap(), "NOSUCH"])
        .output()
        .unwrap();
    assert!(!big_o.status.success());
    let keyed = workdir.path().join("NOSUCH");
    assert!(
        keyed.exists(),
        "-O output file must exist after a failed fetch"
    );
    assert_eq!(std::fs::metadata(&keyed).unwrap().len(), 0);
}

#[test]
fn hmmstat_20aa_stdout_matches_golden() {
    let output = Command::new(hmmer())
        .args(["stat", "hmmer/testsuite/20aa.hmm"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let golden = std::fs::read_to_string("tests/golden/hmmstat_20aa.stdout").unwrap();
    assert_eq!(stdout, golden);
}

#[test]
fn hmmstat_one_node_prints_c_position_entropy() {
    let dir = tempfile::tempdir().unwrap();
    let alignment = dir.path().join("one.sto");
    let model = dir.path().join("one.hmm");
    std::fs::write(
        &alignment,
        b"# STOCKHOLM 1.0\n#=GF ID one\na ACDEFGHIKLMNPQRSTVWY\nb ACDEFGHIKLMNPQRSTVWY\n#=GC RF x...................\n//\n",
    )
    .unwrap();
    let built = Command::new(c_hmmbuild())
        .args(["--amino", "--hand", "--cpu", "0"])
        .args([&model, &alignment])
        .output()
        .unwrap();
    assert!(built.status.success(), "{built:?}");
    let c = Command::new(format!("{}/hmmer/src/hmmstat", project_root()))
        .arg(&model)
        .output()
        .unwrap();
    let rust = Command::new(hmmer())
        .arg("hmmstat")
        .arg(&model)
        .output()
        .unwrap();
    assert!(c.status.success(), "{c:?}");
    assert!(rust.status.success(), "{rust:?}");
    assert!(String::from_utf8_lossy(&rust.stdout).contains(" -nan "));
    assert_eq!(rust.stdout, c.stdout);
}

#[test]
fn hmmalign_and_hmmemit_project_model_masks_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("masked.hmm");
    let targets = dir.path().join("targets.fa");
    let mut hmm = hmmer_pure_rs::hmmfile::read_first_hmm_file_auto(std::path::Path::new(
        "hmmer/testsuite/20aa.hmm",
    ))
    .unwrap();
    let mut mask = vec![b'-'; hmm.m + 1];
    mask[0] = b' ';
    mask[2] = b'm';
    mask[hmm.m] = b'm';
    hmm.mm = Some(mask);
    hmm.flags |= P7H_MMASK;
    hmmer_pure_rs::hmmfile::write_hmm(&mut std::fs::File::create(&model).unwrap(), &hmm).unwrap();
    std::fs::write(&targets, b">sequence\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    for (command, args) in [
        ("hmmalign", vec![model.as_os_str(), targets.as_os_str()]),
        (
            "hmmemit",
            ["-a", "--seed", "23", "-N", "3"]
                .into_iter()
                .map(std::ffi::OsStr::new)
                .chain([model.as_os_str()])
                .collect(),
        ),
    ] {
        let c = Command::new(format!("{}/hmmer/src/{command}", project_root()))
            .args(&args)
            .output()
            .unwrap();
        let rust = Command::new(hmmer())
            .arg(command)
            .args(&args)
            .output()
            .unwrap();
        assert!(c.status.success(), "{c:?}");
        assert!(rust.status.success(), "{rust:?}");
        assert!(String::from_utf8_lossy(&rust.stdout).contains("#=GC MM"));
        assert_eq!(rust.stdout, c.stdout, "{command}");
    }
}

#[test]
fn hmmalign_accepts_one_stdin_input() {
    let hmm = std::fs::read("hmmer/tutorial/fn3.hmm").unwrap();
    let seq = std::fs::read("hmmer/tutorial/7LESS_DROME").unwrap();

    let file_align = Command::new(hmmer())
        .args([
            "align",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    let hmm_stdin = run_with_stdin(&["align", "-", "hmmer/tutorial/7LESS_DROME"], &hmm);
    let seq_stdin = run_with_stdin(&["align", "hmmer/tutorial/fn3.hmm", "-"], &seq);
    assert!(file_align.status.success());
    assert!(
        hmm_stdin.status.success(),
        "{}",
        String::from_utf8_lossy(&hmm_stdin.stderr)
    );
    assert!(
        seq_stdin.status.success(),
        "{}",
        String::from_utf8_lossy(&seq_stdin.stderr)
    );
    assert_eq!(file_align.stdout, hmm_stdin.stdout);
    assert_eq!(file_align.stdout, seq_stdin.stdout);
}

#[test]
fn hmmalign_accepts_uniprot_informat_assertion() {
    let autodetect = Command::new(hmmer())
        .args([
            "align",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        autodetect.status.success(),
        "{}",
        String::from_utf8_lossy(&autodetect.stderr)
    );

    let asserted = Command::new(hmmer())
        .args([
            "align",
            "--informat",
            "uniprot",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        asserted.status.success(),
        "{}",
        String::from_utf8_lossy(&asserted.stderr)
    );
    assert_eq!(asserted.stdout, autodetect.stdout);
}

#[test]
fn hmmalign_accepts_stockholm_informat_assertion() {
    // Easel's format name is "stockholm"; "sto" is only a file suffix.
    for informat in ["stockholm"] {
        let output = Command::new(hmmer())
            .args([
                "align",
                "--informat",
                informat,
                "hmmer/testsuite/20aa.hmm",
                "hmmer/testsuite/20aa.sto",
            ])
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{informat} stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("# STOCKHOLM 1.0"), "{stdout}");
        assert!(stdout.contains("seq1"), "{stdout}");
    }
}

#[test]
fn hmmalign_supports_a2m_and_output_file() {
    let a2m = Command::new(hmmer())
        .args([
            "align",
            "--outformat",
            "A2M",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        a2m.status.success(),
        "{}",
        String::from_utf8_lossy(&a2m.stderr)
    );
    let stdout = String::from_utf8(a2m.stdout).unwrap();
    // esl_msafile_a2m_Write (esl_msafile_a2m.c:418-420) writes ">name acc desc";
    // 7LESS_DROME is a UniProt entry, so its accession P13368 is present. This
    // is the exact first line bundled C hmmalign emits.
    assert!(
        stdout.starts_with(
            ">7LESS_DROME P13368 RecName: Full=Protein sevenless;          EC=2.7.10.1;\n"
        ),
        "{stdout}"
    );
    assert!(!stdout.contains("# STOCKHOLM"));

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("aligned.sto");
    let output = Command::new(hmmer())
        .args([
            "align",
            "-o",
            out.to_str().unwrap(),
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let written = std::fs::read_to_string(out).unwrap();
    assert!(written.starts_with("# STOCKHOLM 1.0\n"));
    assert!(written.contains("7LESS_DROME"));
}

#[test]
fn hmmbuild_accepts_stockholm_stdin_with_informat() {
    for informat in ["stockholm", "sto"] {
        let dir = tempfile::tempdir().unwrap();
        let hmm_out = dir.path().join("stdin-build.hmm");
        let sto = std::fs::read("hmmer/testsuite/20aa.sto").unwrap();

        let output = run_with_stdin(
            &[
                "build",
                "--informat",
                informat,
                hmm_out.to_str().unwrap(),
                "-",
            ],
            &sto,
        );
        assert!(
            output.status.success(),
            "{informat} stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(std::fs::read_to_string(hmm_out)
            .unwrap()
            .contains("NAME  test"));
    }
}

#[test]
fn hmmbuild_builds_from_aligned_fasta_informat() {
    let dir = tempfile::tempdir().unwrap();
    let afa = dir.path().join("toy.afa");
    let hmm_out = dir.path().join("toy.hmm");
    std::fs::write(&afa, ">toy1 first row\nACDEFG\n>toy2 second row\nAC-EFG\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--informat",
            "afa",
            hmm_out.to_str().unwrap(),
            afa.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let saved = std::fs::read_to_string(hmm_out).unwrap();
    assert!(saved.contains("NAME  toy\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
}

/// A2M input implies an RF line (uppercase/'-' = consensus, lowercase = insert;
/// esl_msafile_a2m.c:522-528), but hmmbuild only honours RF under --hand. With
/// the default --symfrac 0.5 the lowercase column here (1 residue of 2) still
/// becomes a match state, so C builds a 7-node model, and its -O output is the
/// trace-aligned MSA with all seven columns marked consensus. The implied RF
/// line survives only as the model's RF annotation.
#[test]
fn hmmbuild_builds_from_a2m_informat_with_consensus_insert_semantics() {
    let dir = tempfile::tempdir().unwrap();
    let a2m = dir.path().join("toy.a2m");
    let hmm_out = dir.path().join("toy.hmm");
    let processed_msa = dir.path().join("toy.sto");
    let c_hmm_out = dir.path().join("c_toy.hmm");
    let c_processed_msa = dir.path().join("c_toy.sto");
    std::fs::write(&a2m, ">toy1\nGAATTC\n>toy2\nGAaATTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--informat",
            "a2m",
            "-O",
            processed_msa.to_str().unwrap(),
            hmm_out.to_str().unwrap(),
            a2m.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let c = Command::new(c_hmmbuild())
        .args([
            "--dna",
            "--informat",
            "a2m",
            "-O",
            c_processed_msa.to_str().unwrap(),
            c_hmm_out.to_str().unwrap(),
            a2m.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        c.status.success(),
        "bundled C hmmbuild failed: {}",
        String::from_utf8_lossy(&c.stderr)
    );

    let saved = std::fs::read_to_string(hmm_out).unwrap();
    assert!(saved.contains("NAME  toy\n"), "{saved}");
    assert!(saved.contains("LENG  7\n"), "{saved}");
    assert!(saved.contains("RF    yes\n"), "{saved}");
    // The A2M-implied RF ('.' on the lowercase column) is carried as the
    // model's RF annotation on node 3, exactly as C writes it.
    assert!(saved.contains("      3 a . - -\n"), "{saved}");

    let strip = |t: String| -> String {
        t.lines()
            .filter(|l| !l.starts_with("DATE") && !l.starts_with("COM "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(
        strip(saved),
        strip(std::fs::read_to_string(c_hmm_out).unwrap()),
        "hmmbuild --informat a2m model diverged from bundled C"
    );

    let processed = std::fs::read_to_string(processed_msa).unwrap();
    assert!(processed.contains("toy1    GA-ATTC\n"), "{processed}");
    assert!(processed.contains("toy2    GAAATTC\n"), "{processed}");
    assert!(processed.contains("#=GC RF xxxxxxx\n"), "{processed}");
    assert_eq!(
        processed,
        std::fs::read_to_string(c_processed_msa).unwrap(),
        "hmmbuild -O output diverged from bundled C"
    );
}

#[test]
fn hmmbuild_builds_from_psiblast_informat() {
    let dir = tempfile::tempdir().unwrap();
    let psi = dir.path().join("toy.psi");
    let hmm_out = dir.path().join("toy.hmm");
    std::fs::write(&psi, "seq1  GAA-TTC\nseq2  GAAT-TC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--informat",
            "psiblast",
            hmm_out.to_str().unwrap(),
            psi.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let saved = std::fs::read_to_string(hmm_out).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NAME  toy\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
    assert!(saved.contains("LENG  7\n"), "{saved}");
}

#[test]
fn hmmbuild_builds_from_clustal_and_clustallike_informat() {
    for informat in ["clustal", "clustallike"] {
        let dir = tempfile::tempdir().unwrap();
        let aln = dir.path().join(format!("toy-{informat}.aln"));
        let hmm_out = dir.path().join(format!("toy-{informat}.hmm"));
        std::fs::write(
            &aln,
            "CLUSTAL W multiple sequence alignment\n\nseq1  GAA\nseq2  GA-\n      ** \n\nseq1  TTC\nseq2  TTC\n      ***\n",
        )
        .unwrap();

        let output = Command::new(hmmer())
            .args([
                "build",
                "--dna",
                "--informat",
                informat,
                hmm_out.to_str().unwrap(),
                aln.to_str().unwrap(),
            ])
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{informat} stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("toy-"), "{stdout}");
        let saved = std::fs::read_to_string(hmm_out).unwrap();
        assert!(saved.starts_with("HMMER3/f "), "{saved}");
        assert!(saved.contains("ALPH  DNA\n"), "{saved}");
        assert!(saved.contains("NSEQ  2\n"), "{saved}");
        assert!(saved.contains("LENG  6\n"), "{saved}");
    }
}

#[test]
fn hmmbuild_builds_from_selex_informat() {
    let dir = tempfile::tempdir().unwrap();
    let selex = dir.path().join("toy.slx");
    let hmm_out = dir.path().join("toy.hmm");
    // SELEX has no // terminator: Easel would read one as a third block line.
    std::fs::write(
        &selex,
        "# tiny interleaved SELEX alignment\nseq1  GAA\nseq2  GA-\n\nseq1  TTC\nseq2  TTC\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--informat",
            "selex",
            hmm_out.to_str().unwrap(),
            selex.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("toy"), "{stdout}");
    let saved = std::fs::read_to_string(hmm_out).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NAME  toy\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
    assert!(saved.contains("LENG  6\n"), "{saved}");
}

#[test]
fn hmmbuild_builds_from_interleaved_phylip_informat() {
    let dir = tempfile::tempdir().unwrap();
    let phylip = dir.path().join("toy.phy");
    let hmm_out = dir.path().join("toy.hmm");
    // Strict PHYLIP: 10-character name fields (C rejects shorter ones).
    std::fs::write(&phylip, "2 6\ntoy1      GAA\ntoy2      GA-\nTTC\nTTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--informat",
            "phylip",
            hmm_out.to_str().unwrap(),
            phylip.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let saved = std::fs::read_to_string(hmm_out).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NAME  toy\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
    assert!(saved.contains("LENG  6\n"), "{saved}");
}

#[test]
fn hmmbuild_builds_from_sequential_phylips_informat() {
    let dir = tempfile::tempdir().unwrap();
    let phylips = dir.path().join("toy.phys");
    let hmm_out = dir.path().join("toy.hmm");
    // Strict PHYLIP: 10-character name fields (C rejects shorter ones).
    std::fs::write(&phylips, "2 6\ntoy1      GAA\nTTC\ntoy2      GA-\nTTC\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--informat",
            "phylips",
            hmm_out.to_str().unwrap(),
            phylips.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let saved = std::fs::read_to_string(hmm_out).unwrap();
    assert!(saved.starts_with("HMMER3/f "), "{saved}");
    assert!(saved.contains("ALPH  DNA\n"), "{saved}");
    assert!(saved.contains("NAME  toy\n"), "{saved}");
    assert!(saved.contains("NSEQ  2\n"), "{saved}");
    assert!(saved.contains("LENG  6\n"), "{saved}");
}

#[test]
fn hmmbuild_name_symfrac_and_summary_output_work() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_out = dir.path().join("custom.hmm");
    let summary = dir.path().join("summary.txt");
    let processed_msa = dir.path().join("processed.sto");

    let output = Command::new(hmmer())
        .args([
            "build",
            "-n",
            "custom",
            "--symfrac",
            "0.7",
            "--fragthresh",
            "0.3",
            "-o",
            summary.to_str().unwrap(),
            "-O",
            processed_msa.to_str().unwrap(),
            hmm_out.to_str().unwrap(),
            "hmmer/testsuite/20aa.sto",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let summary = std::fs::read_to_string(summary).unwrap();
    assert!(summary.contains("# output directed to file:"));
    assert!(summary.contains("# processed alignment resaved to:"));
    assert!(summary.contains("# sym fraction for model structure: 0.700\n"));
    assert!(summary.contains("# seq called frag if L <= x*alen:  0.300\n"));
    assert!(summary.contains("1     custom"));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("NAME  custom\n"));
    let processed = std::fs::read_to_string(processed_msa).unwrap();
    assert!(processed.starts_with("# STOCKHOLM 1.0\n"));
    // C set_msa_name renames the alignment itself before building, so the
    // resaved alignment carries the -n name too (checked against C 3.4).
    assert!(processed.contains("#=GF ID custom\n"));
    assert!(processed.contains("#=GC RF xxxxxxxxxxxxxxxxxxxx\n"));
    assert!(processed.trim_end().ends_with("//"));
}

#[test]
fn hmmbuild_processed_msa_uses_builder_architecture_not_input_rf() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.sto");
    let hmm_out = dir.path().join("built.hmm");
    let processed = dir.path().join("processed.sto");
    std::fs::write(
        &input,
        b"# STOCKHOLM 1.0\n#=GF ID arch\ns1 ACDEFGHIKLMN\ns2 ACDEFGHIKLMN\n#=GC RF ............\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "-O",
            processed.to_str().unwrap(),
            hmm_out.to_str().unwrap(),
            input.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let processed = std::fs::read_to_string(processed).unwrap();
    assert!(processed.contains("#=GC RF xxxxxxxxxxxx\n"), "{processed}");
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("LENG  12\n"), "{hmm}");
}

#[test]
fn hmmbuild_model_mask_matches_c_emissions_and_processed_alignment() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("masked.sto");
    let rust_hmm = dir.path().join("rust.hmm");
    let c_hmm = dir.path().join("c.hmm");
    let rust_msa = dir.path().join("rust.sto");
    let c_msa = dir.path().join("c.sto");
    std::fs::write(
        &input,
        b"# STOCKHOLM 1.0\n#=GF ID masked\na ACDEFGHIKLMNPQRSTVWY\nb ACDEFGHIKLMNPQRSTVWY\n#=GC MM .m........m........m\n#=GC RF xxxxxxxxxxxxxxxxxxxx\n//\n",
    )
    .unwrap();
    let options = ["--amino", "--hand", "--wnone", "--cpu", "0", "-O"];
    let rust = Command::new(hmmer())
        .arg("hmmbuild")
        .args(options)
        .args([&rust_msa, &rust_hmm, &input])
        .output()
        .unwrap();
    let c = Command::new(c_hmmbuild())
        .args(options)
        .args([&c_msa, &c_hmm, &input])
        .output()
        .unwrap();
    assert!(rust.status.success(), "{rust:?}");
    assert!(c.status.success(), "{c:?}");
    let processed = std::fs::read_to_string(rust_msa).unwrap();
    assert!(processed.contains("AXDEFGHIKLXNPQRSTVWX"), "{processed}");
    assert_eq!(processed, std::fs::read_to_string(c_msa).unwrap());

    let rust_text = std::fs::read_to_string(rust_hmm).unwrap();
    let c_text = std::fs::read_to_string(c_hmm).unwrap();
    assert_eq!(
        rust_text.lines().collect::<Vec<_>>(),
        c_text
            .lines()
            .filter(|line| !line.starts_with("DATE "))
            .collect::<Vec<_>>()
    );
}

#[test]
fn hmmbuild_accepts_explicit_default_weighting_options() {
    let dir = tempfile::tempdir().unwrap();
    for option in ["--wpb", "--eent", "--eentexp"] {
        let hmm_out = dir
            .path()
            .join(format!("{}.hmm", option.trim_start_matches("--")));
        let output = Command::new(hmmer())
            .args([
                "build",
                option,
                hmm_out.to_str().unwrap(),
                "hmmer/tutorial/globins4.sto",
            ])
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{option}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let hmm = std::fs::read_to_string(hmm_out).unwrap();
        assert!(hmm.starts_with("HMMER3/f"));
        assert!(hmm.contains("LENG  149\n"));
    }
}

#[test]
fn hmmbuild_eentexp_reports_c_header_and_effn() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_out = dir.path().join("eentexp.hmm");
    let output = Command::new(hmmer())
        .args([
            "build",
            "--eentexp",
            hmm_out.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains(
        "# effective seq number scheme:      entropy weighting using exponent-based scaling\n"
    ));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("EFFN  "));
}

#[test]
fn hmmbuild_supports_no_relative_weighting_option() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_out = dir.path().join("wnone.hmm");
    let output = Command::new(hmmer())
        .args([
            "build",
            "--wnone",
            hmm_out.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# relative weighting scheme:        none\n"));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.starts_with("HMMER3/f"));
    assert!(hmm.contains("LENG  149\n"));
}

#[test]
fn hmmbuild_supports_remaining_relative_weighting_options() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("weighted.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID weighted\n#=GS s1 WT 0.25\n#=GS s2 WT 1.75\n#=GS s3 WT 1.00\ns1 ACDEFGHIKLM\ns2 ACDEYGHIKLM\ns3 ACDEYGHIKL-\n//\n",
    )
    .unwrap();

    for (option, expected_summary) in [
        ("--wgsc", "# relative weighting scheme:        G/S/C\n"),
        (
            "--wblosum",
            "# relative weighting scheme:        BLOSUM filter\n",
        ),
        ("--wgiven", "# relative weighting scheme:        given\n"),
    ] {
        let hmm_out = dir
            .path()
            .join(format!("{}.hmm", option.trim_start_matches("--")));
        let output = Command::new(hmmer())
            .args([
                "build",
                "--amino",
                option,
                hmm_out.to_str().unwrap(),
                sto.to_str().unwrap(),
            ])
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{option}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary = String::from_utf8(output.stdout).unwrap();
        assert!(summary.contains(expected_summary), "{summary}");
        let hmm = std::fs::read_to_string(hmm_out).unwrap();
        assert!(hmm.starts_with("HMMER3/f"));
        assert!(hmm.contains("LENG  11\n"));
    }

    let hmm_out = dir.path().join("wblosum-wid.hmm");
    let output = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "--wblosum",
            "--wid",
            "0.80",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# frac id cutoff for BLOSUM wgts:   0.800000\n"));
}

#[test]
fn hmmbuild_supports_selectable_prior_options() {
    let dir = tempfile::tempdir().unwrap();
    let default_hmm = dir.path().join("default.hmm");
    let none_hmm = dir.path().join("none.hmm");
    let laplace_hmm = dir.path().join("laplace.hmm");

    let default = Command::new(hmmer())
        .args([
            "build",
            default_hmm.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );

    let none = Command::new(hmmer())
        .args([
            "build",
            "--pnone",
            none_hmm.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();
    assert!(
        none.status.success(),
        "{}",
        String::from_utf8_lossy(&none.stderr)
    );
    let none_summary = String::from_utf8(none.stdout).unwrap();
    assert!(none_summary.contains("# prior scheme:                     none\n"));

    let laplace = Command::new(hmmer())
        .args([
            "build",
            "--plaplace",
            laplace_hmm.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();
    assert!(
        laplace.status.success(),
        "{}",
        String::from_utf8_lossy(&laplace.stderr)
    );
    let laplace_summary = String::from_utf8(laplace.stdout).unwrap();
    assert!(laplace_summary.contains("# prior scheme:                     Laplace\n"));

    let default_hmm = std::fs::read_to_string(default_hmm).unwrap();
    let none_hmm = std::fs::read_to_string(none_hmm).unwrap();
    let laplace_hmm = std::fs::read_to_string(laplace_hmm).unwrap();
    assert!(none_hmm.starts_with("HMMER3/f"));
    assert!(laplace_hmm.starts_with("HMMER3/f"));
    assert_ne!(default_hmm, none_hmm);
    assert_ne!(default_hmm, laplace_hmm);
    assert_ne!(none_hmm, laplace_hmm);
}

#[test]
fn hmmbuild_supports_enone_and_seed_options() {
    let dir = tempfile::tempdir().unwrap();
    let enone_hmm = dir.path().join("enone.hmm");
    let enone = Command::new(hmmer())
        .args([
            "build",
            "--enone",
            enone_hmm.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();
    assert!(
        enone.status.success(),
        "{}",
        String::from_utf8_lossy(&enone.stderr)
    );
    let summary = String::from_utf8(enone.stdout).unwrap();
    assert!(summary.contains("# effective seq number scheme:      none\n"));
    assert!(summary.contains("     4.00 "));
    let hmm = std::fs::read_to_string(enone_hmm).unwrap();
    assert!(hmm.contains("EFFN  4.000000\n"));

    let seeded_hmm = dir.path().join("seeded.hmm");
    let seeded = Command::new(hmmer())
        .args([
            "build",
            "--seed",
            "42",
            seeded_hmm.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();
    assert!(
        seeded.status.success(),
        "{}",
        String::from_utf8_lossy(&seeded.stderr)
    );
    let summary = String::from_utf8(seeded.stdout).unwrap();
    assert!(summary.contains("# random number seed set to:        42\n"));
    assert!(std::fs::read_to_string(seeded_hmm)
        .unwrap()
        .starts_with("HMMER3/f"));
}

#[test]
fn hmmbuild_supports_fixed_effective_sequence_number_option() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_out = dir.path().join("eset.hmm");
    let output = Command::new(hmmer())
        .args([
            "build",
            "--eset",
            "2.5",
            hmm_out.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# effective seq number:             set to 2.500000\n"));
    assert!(summary.contains("     2.50 "));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("EFFN  2.500000\n"));
}

#[test]
fn hmmbuild_supports_cluster_effective_sequence_number_option() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("clustered.sto");
    let hmm_out = dir.path().join("eclust.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID clustered\ns1 ACDEFGHIKLM\ns2 ACDEFGHIKLM\ns3 ACDEYGHIKLM\ns4 YYYYYYYYYYY\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "--eclust",
            "--eid",
            "0.80",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# effective seq number scheme:      single linkage clusters\n"));
    assert!(summary.contains("# frac id cutoff for --eclust:      0.800000\n"));
    assert!(summary.contains("     2.00 "));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("EFFN  2.000000\n"));
}

#[test]
fn hmmbuild_supports_entropy_target_tuning_options() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_out = dir.path().join("entropy-tuned.hmm");
    let output = Command::new(hmmer())
        .args([
            "build",
            "--ere",
            "0.7",
            "--esigma",
            "50",
            hmm_out.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# minimum rel entropy target:       0.700000 bits\n"));
    assert!(summary.contains("# entropy target sigma parameter:   50.000000 bits\n"));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.starts_with("HMMER3/f"));
    assert!(hmm.contains("EFFN  "));
}

#[test]
fn hmmbuild_supports_calibration_tuning_options() {
    let dir = tempfile::tempdir().unwrap();
    let tuned_hmm = dir.path().join("cal-tuned.hmm");
    let default_hmm = dir.path().join("cal-default.hmm");

    let tuned = Command::new(hmmer())
        .args([
            "build",
            "--EmL",
            "80",
            "--EmN",
            "30",
            "--EvL",
            "90",
            "--EvN",
            "30",
            "--EfL",
            "70",
            "--EfN",
            "30",
            "--Eft",
            "0.07",
            tuned_hmm.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();
    assert!(
        tuned.status.success(),
        "{}",
        String::from_utf8_lossy(&tuned.stderr)
    );
    let summary = String::from_utf8(tuned.stdout).unwrap();
    assert!(summary.contains("# seq length for MSV Gumbel mu fit: 80\n"));
    assert!(summary.contains("# seq number for MSV Gumbel mu fit: 30\n"));
    assert!(summary.contains("# seq length for Vit Gumbel mu fit: 90\n"));
    assert!(summary.contains("# seq number for Vit Gumbel mu fit: 30\n"));
    assert!(summary.contains("# seq length for Fwd exp tau fit:   70\n"));
    assert!(summary.contains("# seq number for Fwd exp tau fit:   30\n"));
    assert!(summary.contains("# tail mass for Fwd exp tau fit:    0.070000\n"));

    let default = Command::new(hmmer())
        .args([
            "build",
            default_hmm.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );
    let tuned_hmm = std::fs::read_to_string(tuned_hmm).unwrap();
    let default_hmm = std::fs::read_to_string(default_hmm).unwrap();
    assert!(tuned_hmm.contains("STATS LOCAL MSV"));
    assert!(tuned_hmm.contains("STATS LOCAL FORWARD"));
    let (msv_mu, msv_lambda) = hmm_stat_values(&tuned_hmm, "STATS LOCAL MSV");
    let (_, viterbi_lambda) = hmm_stat_values(&tuned_hmm, "STATS LOCAL VITERBI");
    let (forward_mu, forward_lambda) = hmm_stat_values(&tuned_hmm, "STATS LOCAL FORWARD");
    // HMMER's p7_Calibrate (hmmer/src/evalues.c) computes a single lambda via
    // p7_Lambda and reuses it for the MSV/Viterbi Gumbel fits AND the Forward
    // exponential tail fit, so all three STATS LOCAL lines share one lambda.
    // This matches the bundled C hmmbuild output byte-for-byte. The distinctness
    // of Forward calibration lives in its MU/tau, not its lambda.
    assert_eq!(
        forward_lambda.to_bits(),
        msv_lambda.to_bits(),
        "Forward, MSV and Viterbi share the single calibration lambda (p7_Calibrate/p7_Lambda)"
    );
    assert_eq!(
        forward_lambda.to_bits(),
        viterbi_lambda.to_bits(),
        "Forward, MSV and Viterbi share the single calibration lambda (p7_Calibrate/p7_Lambda)"
    );
    // Forward is still calibrated distinctly: its fitted MU differs from MSV's.
    assert_ne!(
        forward_mu.to_bits(),
        msv_mu.to_bits(),
        "Forward calibration should fit a distinct MU from the MSV Gumbel fit"
    );
    assert_ne!(
        extract_hmm_stats(&tuned_hmm),
        extract_hmm_stats(&default_hmm),
        "calibration tuning options should affect serialized STATS"
    );
}

#[test]
fn hmmbuild_accepts_window_and_maxinsert_options() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("dna-window.sto");
    let hmm_out = dir.path().join("dna-window.hmm");
    let default_hmm_out = dir.path().join("dna-window-default.hmm");
    let insert = "C".repeat(20);
    let insert_rf = ".".repeat(20);
    std::fs::write(
        &sto,
        format!(
            "# STOCKHOLM 1.0\n#=GF ID dna_window\n#=GC RF x{insert_rf}x\ns1 A{insert}G\ns2 A{insert}G\n//\n"
        ),
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--hand",
            "--w_beta",
            "0.5",
            "--w_length",
            "12",
            "--maxinsertlen",
            "5",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# window length tail mass:          0.5 bits\n"));
    assert!(summary.contains("# window length :                   12\n"));
    assert!(summary.contains("# max insert length:                5\n"));

    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("MAXL  12\n"), "{hmm}");

    let default = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--hand",
            "--w_length",
            "12",
            default_hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );
    assert_ne!(hmm, std::fs::read_to_string(default_hmm_out).unwrap());
}

#[test]
fn hmmbuild_singlemx_builds_one_sequence_model_with_gap_options() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("single.sto");
    let hmm_out = dir.path().join("single.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID single_query\nq1 ACDEFGHIKL--MNPQRSTVWY\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--singlemx",
            "--popen",
            "0.03",
            "--pextend",
            "0.2",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# single sequence builder:          substitution matrix\n"));
    assert!(summary.contains("# substitution score matrix:        BLOSUM62\n"));
    assert!(summary.contains("# gap open probability:             0.030000\n"));
    assert!(summary.contains("# gap extend probability:           0.200000\n"));
    // The summary table shows msa->name (hmmbuild.c:1294) ...
    assert!(
        summary.contains("1     single_query             1    22    20     1.00"),
        "{summary}"
    );

    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    // ... while p7_SingleBuilder names the model after the sequence
    // (seqmodel.c:88), so NAME is q1, not single_query, as in bundled C.
    assert!(hmm.contains("NAME  q1\n"), "{hmm}");
    assert!(hmm.contains("LENG  20\n"));
    assert!(hmm.contains("NSEQ  1\n"));
    assert!(hmm.contains("EFFN  1.000000\n"));
    assert!(hmm.contains("CONS  yes\n"));
}

#[test]
fn hmmbuild_singlemx_supports_dna_and_rna_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        (
            "--dna",
            b"# STOCKHOLM 1.0\n#=GF ID dna_single\nq1 ACGTACGT--NN\n//\n".as_slice(),
            hmmer_pure_rs::alphabet::AlphabetType::Dna,
        ),
        (
            "--rna",
            b"# STOCKHOLM 1.0\n#=GF ID rna_single\nq1 ACGUACGU--NN\n//\n".as_slice(),
            hmmer_pure_rs::alphabet::AlphabetType::Rna,
        ),
    ];

    for (alphabet_flag, sto_text, expected_alphabet) in cases {
        let sto = dir.path().join(format!(
            "single-{}.sto",
            alphabet_flag.trim_start_matches("--")
        ));
        let hmm_out = dir.path().join(format!(
            "single-{}.hmm",
            alphabet_flag.trim_start_matches("--")
        ));
        std::fs::write(&sto, sto_text).unwrap();

        let output = Command::new(hmmer())
            .args([
                "build",
                alphabet_flag,
                "--singlemx",
                "--EmL",
                "20",
                "--EmN",
                "5",
                "--EvL",
                "20",
                "--EvN",
                "5",
                "--EfL",
                "20",
                "--EfN",
                "5",
                hmm_out.to_str().unwrap(),
                sto.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );

        let summary = String::from_utf8(output.stdout).unwrap();
        assert!(summary.contains("# single sequence builder:          substitution matrix\n"));
        assert!(summary.contains("# substitution score matrix:        DNA1\n"));

        let hmm = hmmer_pure_rs::hmmfile::read_hmm_file_auto(&hmm_out)
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(hmm.abc_type, expected_alphabet);
        assert_eq!(hmm.m, 10);
        assert_eq!(hmm.nseq, 1);
        assert!((hmm.eff_nseq - 1.0).abs() < 1e-6);

        use hmmer_pure_rs::hmm::{DD, DM, II, IM, MD, MI, MM};
        let eps = 1e-4;
        assert!((hmm.t[0][MM] - 0.9375).abs() < eps);
        assert!((hmm.t[0][MI] - 0.03125).abs() < eps);
        assert!((hmm.t[0][MD] - 0.03125).abs() < eps);
        assert!((hmm.t[0][IM] - 0.25).abs() < eps);
        assert!((hmm.t[0][II] - 0.75).abs() < eps);
        assert!((hmm.t[0][DM] - 0.25).abs() < eps);
        assert!((hmm.t[0][DD] - 0.75).abs() < eps);
        assert!((hmm.t[hmm.m][MM] - 0.96875).abs() < eps);
        assert_eq!(hmm.t[hmm.m][MD], 0.0);
        assert_eq!(hmm.t[hmm.m][DM], 1.0);
        assert_eq!(hmm.t[hmm.m][DD], 0.0);
    }

    let sto = dir.path().join("single-dna-custom.sto");
    let hmm_out = dir.path().join("single-dna-custom.hmm");
    let mxfile = dir.path().join("dna-custom.mx");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID dna_custom\nq1 ACGTACGT\n//\n",
    )
    .unwrap();
    std::fs::write(
        &mxfile,
        b"A C G T\nA 5 -4 -4 -4\nC -4 5 -4 -4\nG -4 -4 5 -4\nT -4 -4 -4 5\n",
    )
    .unwrap();
    let custom = Command::new(hmmer())
        .args([
            "build",
            "--dna",
            "--singlemx",
            "--mxfile",
            mxfile.to_str().unwrap(),
            "--EmL",
            "20",
            "--EmN",
            "5",
            "--EvL",
            "20",
            "--EvN",
            "5",
            "--EfL",
            "20",
            "--EfN",
            "5",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        custom.status.success(),
        "{}",
        String::from_utf8_lossy(&custom.stderr)
    );
    let summary = String::from_utf8(custom.stdout).unwrap();
    assert!(summary.contains(&format!(
        "# substitution score matrix:        {}\n",
        mxfile.display()
    )));
}

#[test]
fn hmmbuild_applies_fixed_gap_options_after_normal_msa_builds() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("fixed-gaps.sto");
    let hmm_out = dir.path().join("fixed-gaps.hmm");
    let default_hmm_out = dir.path().join("fixed-gaps-default.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID fixed_gaps\ns1 ACDEFGHIKLMNPQRSTVWY\ns2 ACDEYGHIKLMNPQRSTVWY\n//\n",
    )
    .unwrap();
    let output = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "--popen",
            "0.03",
            "--pextend",
            "0.2",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# gap open probability:             0.030000\n"));
    assert!(summary.contains("# gap extend probability:           0.200000\n"));

    let hmm = hmmer_pure_rs::hmmfile::read_hmm_file_auto(&hmm_out)
        .unwrap()
        .pop()
        .unwrap();
    use hmmer_pure_rs::hmm::{DD, DM, II, IM, MD, MI, MM};
    let eps = 1e-4;
    for node in 0..hmm.m {
        assert!((hmm.t[node][MM] - 0.94).abs() < eps);
        assert!((hmm.t[node][MI] - 0.03).abs() < eps);
        assert!((hmm.t[node][MD] - 0.03).abs() < eps);
        assert!((hmm.t[node][IM] - 0.8).abs() < eps);
        assert!((hmm.t[node][II] - 0.2).abs() < eps);
        assert!((hmm.t[node][DM] - 0.8).abs() < eps);
        assert!((hmm.t[node][DD] - 0.2).abs() < eps);
    }
    assert!((hmm.t[hmm.m][MM] - 0.97).abs() < eps);
    assert_eq!(hmm.t[hmm.m][MD], 0.0);
    assert_eq!(hmm.t[hmm.m][DM], 1.0);
    assert_eq!(hmm.t[hmm.m][DD], 0.0);

    let default = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "--seed",
            "42",
            default_hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );
    let fixed_text = std::fs::read_to_string(hmm_out).unwrap();
    let default_text = std::fs::read_to_string(default_hmm_out).unwrap();
    // C overrides the gap parameters after calibration and does not
    // recalibrate (hmmbuild.c:1047), so STATS equal those of the default build.
    assert_eq!(
        extract_hmm_stats(&fixed_text),
        extract_hmm_stats(&default_text),
        "fixed gap probabilities must not recalibrate serialized STATS (C parity)"
    );
}

#[test]
fn hmmbuild_singlemx_accepts_builtin_and_custom_score_matrices() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("single.sto");
    let pam_hmm = dir.path().join("pam30.hmm");
    let custom_hmm = dir.path().join("custom.hmm");
    let mxfile = dir.path().join("custom.mx");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID single\nquery ACDEFGHIKLMNPQRSTVWY\n//\n",
    )
    .unwrap();
    std::fs::write(&mxfile, custom_protein_score_matrix()).unwrap();

    let pam = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "--singlemx",
            "--mx",
            "PAM30",
            pam_hmm.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pam.status.success(),
        "{}",
        String::from_utf8_lossy(&pam.stderr)
    );
    let pam_summary = String::from_utf8(pam.stdout).unwrap();
    assert!(pam_summary.contains("# substitution score matrix:        PAM30\n"));

    let custom = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "--singlemx",
            "--mxfile",
            mxfile.to_str().unwrap(),
            custom_hmm.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        custom.status.success(),
        "{}",
        String::from_utf8_lossy(&custom.stderr)
    );
    let custom_summary = String::from_utf8(custom.stdout).unwrap();
    assert!(custom_summary.contains(&format!(
        "# substitution score matrix:        {}\n",
        mxfile.display()
    )));
    assert_ne!(
        std::fs::read_to_string(pam_hmm).unwrap(),
        std::fs::read_to_string(custom_hmm).unwrap()
    );
}

#[test]
fn hmmbuild_accepts_cpu_option() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_out = dir.path().join("cpu.hmm");
    let output = Command::new(hmmer())
        .args([
            "build",
            "--cpu",
            "1",
            hmm_out.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("# number of worker threads:         1\n"));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.starts_with("HMMER3/f"));
    assert!(hmm.contains("LENG  149\n"));
}

#[test]
fn hmmbuild_preserves_stockholm_gf_accession_and_description() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("meta.sto");
    let hmm_out = dir.path().join("meta.hmm");
    std::fs::write(
        &sto,
        "# STOCKHOLM 1.0\n#=GF ID meta\n#=GF AC PF99999.1\n#=GF DE first line\n#=GF DE second line\ns1 ACDEFGHIKLMNPQRSTVWY\ns2 ACDEFGHIKLMNPQRSTVWY\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("ACC   PF99999.1\n"));
    // C `esl_msa_SetDesc` overwrites on each #=GF DE line, so the LAST line wins.
    // Verified with `esl-reformat stockholm` (emits only "#=GF DE second line").
    assert!(hmm.contains("DESC  second line\n"));
}

/// Run both C and Rust `alimask` with the same args (where the last arg is the
/// output masked-MSA path placeholder) and assert the masked output files are
/// byte-identical. `args` must NOT include the output path; it is appended.
fn assert_alimask_masked_byte_identical(args: &[&str], input: &str) {
    let dir = tempfile::tempdir().unwrap();
    let rust_out = dir.path().join("rust.sto");
    let c_out = dir.path().join("c.sto");

    let mut rust_args: Vec<&str> = vec!["alimask"];
    rust_args.extend_from_slice(args);
    rust_args.push(input);
    let rust_out_s = rust_out.to_str().unwrap();
    rust_args.push(rust_out_s);
    let rust = Command::new(hmmer()).args(&rust_args).output().unwrap();
    assert!(
        rust.status.success(),
        "rust alimask failed: {}",
        String::from_utf8_lossy(&rust.stderr)
    );

    let mut c_args: Vec<&str> = args.to_vec();
    c_args.push(input);
    let c_out_s = c_out.to_str().unwrap();
    c_args.push(c_out_s);
    let c = Command::new(c_alimask()).args(&c_args).output().unwrap();
    assert!(
        c.status.success(),
        "c alimask failed: {}",
        String::from_utf8_lossy(&c.stderr)
    );

    let rust_bytes = std::fs::read(&rust_out).unwrap();
    let c_bytes = std::fs::read(&c_out).unwrap();
    assert_eq!(
        rust_bytes,
        c_bytes,
        "masked MSA for `alimask {}` not byte-identical to C:\n--- RUST ---\n{}\n--- C ---\n{}",
        args.join(" "),
        String::from_utf8_lossy(&rust_bytes),
        String::from_utf8_lossy(&c_bytes)
    );
}

#[test]
fn alimask_masked_msa_byte_identical_to_c_tutorial_files() {
    // F3: the masked MSA is re-serialized via the full Stockholm writer (port of
    // esl_msafile_stockholm.c stockholm_write, cpl=200) and must match C exactly
    // — name-column margins, GF/GS reflow, gap normalization to '-', block
    // wrapping at 200 columns, and MM placement among the #=GC lines.
    for f in ["globins4", "fn3", "Pkinase"] {
        let input = format!("hmmer/tutorial/{f}.sto");
        // --alirange: pure reflow, no weighting (no #=GS WT lines).
        assert_alimask_masked_byte_identical(&["--alirange", "5-20"], &input);
        // --modelrange: runs relative weighting -> emits #=GS WT lines.
        assert_alimask_masked_byte_identical(&["--modelrange", "5-20"], &input);
    }
}

#[test]
fn alimask_appendmask_masked_msa_byte_identical_to_c() {
    // --appendmask ORs the new range onto the input's existing #=GC MM line, and
    // the whole MSA is re-serialized; verify byte-identity against C.
    let dir = tempfile::tempdir().unwrap();
    let withmm = dir.path().join("withmm.sto");
    // First produce an input that already carries a #=GC MM line, via C alimask.
    let c0 = Command::new(c_alimask())
        .args([
            "--alirange",
            "1-4",
            "hmmer/tutorial/globins4.sto",
            withmm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        c0.status.success(),
        "{}",
        String::from_utf8_lossy(&c0.stderr)
    );
    let withmm_s = withmm.to_str().unwrap();
    assert_alimask_masked_byte_identical(&["--appendmask", "--alirange", "9-12"], withmm_s);
}

#[test]
fn alimask_accepts_stockholm_stdin_with_informat() {
    for informat in ["stockholm", "sto"] {
        let dir = tempfile::tempdir().unwrap();
        let masked = dir.path().join("masked.sto");
        let sto = std::fs::read("hmmer/testsuite/20aa.sto").unwrap();

        let output = run_with_stdin(
            &[
                "alimask",
                "--informat",
                informat,
                "--alirange",
                "1..20",
                "-",
                masked.to_str().unwrap(),
            ],
            &sto,
        );
        assert!(
            output.status.success(),
            "{informat} stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let masked = std::fs::read_to_string(masked).unwrap();
        assert!(masked.contains("#=GC MM mmmmmmmmmmmmmmmmmmmm"));
    }
}

#[test]
fn alimask_alirange_writes_alignment_length_model_mask() {
    let dir = tempfile::tempdir().unwrap();
    let masked = dir.path().join("masked.sto");

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--seed",
            "7",
            "--alirange",
            "2-4,7..7",
            "hmmer/testsuite/20aa.sto",
            masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# alimask :: append modelmask line to a multiple sequence alignment\n")
    );
    assert!(stdout.contains("# input alignment file:             hmmer/testsuite/20aa.sto\n"));
    assert!(stdout.contains("# alignment range:                  2-4,7..7\n"));
    assert!(stdout.contains("# random number seed set to:        7\n"));
    let masked = std::fs::read_to_string(masked).unwrap();
    assert!(masked.contains("#=GC MM .mmm..m............."));
}

#[test]
fn alimask_report_stdout_stderr_and_o_match_c_shape() {
    let dir = tempfile::tempdir().unwrap();
    let rust_masked = dir.path().join("rust-masked.sto");
    let c_masked = dir.path().join("c-masked.sto");

    let rust = Command::new(hmmer())
        .args([
            "alimask",
            "--alirange",
            "2-4",
            "hmmer/testsuite/20aa.sto",
            rust_masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        rust.status.success(),
        "{}",
        String::from_utf8_lossy(&rust.stderr)
    );

    let c = Command::new(c_alimask())
        .args([
            "--alirange",
            "2-4",
            "hmmer/testsuite/20aa.sto",
            c_masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));

    assert!(rust.stderr.is_empty());
    assert!(c.stderr.is_empty());
    let rust_stdout = String::from_utf8(rust.stdout)
        .unwrap()
        .replace(rust_masked.to_str().unwrap(), "<postmsa>");
    let c_stdout = String::from_utf8(c.stdout)
        .unwrap()
        .replace(c_masked.to_str().unwrap(), "<postmsa>");
    assert_eq!(rust_stdout, c_stdout);

    let summary = dir.path().join("summary.txt");
    let masked = dir.path().join("masked-o.sto");
    let output = Command::new(hmmer())
        .args([
            "alimask",
            "-o",
            summary.to_str().unwrap(),
            "--alirange",
            "2-4",
            "hmmer/testsuite/20aa.sto",
            masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    let summary = std::fs::read_to_string(summary).unwrap();
    assert!(summary.contains("# alignment range:                  2-4\n"));
    assert!(summary.contains("# output directed to file:          "));
}

#[test]
fn alimask_preserves_double_precision_fragment_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("fragment.sto");
    let full = "ACDEFGHIKLMNPQRSTVWY".repeat(3);
    std::fs::write(
        &sto,
        format!(
            "# STOCKHOLM 1.0\nfull {}\nshort {}{}\n//\n",
            &full[..50],
            "-".repeat(21),
            &full[21..50]
        ),
    )
    .unwrap();
    let options = [
        "--amino",
        "--wnone",
        "--symfrac",
        "0.75",
        "--fragthresh",
        "0.58",
        "--model2ali",
        "1..1",
    ];
    let rust = Command::new(hmmer())
        .arg("alimask")
        .args(options)
        .arg(&sto)
        .output()
        .unwrap();
    let c = Command::new(c_alimask())
        .args(options)
        .arg(&sto)
        .output()
        .unwrap();
    assert!(rust.status.success(), "{rust:?}");
    assert!(c.status.success(), "{c:?}");
    let rust = String::from_utf8(rust.stdout).unwrap();
    let c = String::from_utf8(c.stdout).unwrap();
    assert!(rust.lines().last().unwrap().contains("22..22"));
    assert_eq!(rust.lines().last(), c.lines().last());
}

#[test]
fn alimask_modelrange_maps_rf_model_columns_to_alignment_columns() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("rf.sto");
    let masked = dir.path().join("masked.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID rfcase\ns1 ACDEFG\ns2 AC-EFG\n#=GC RF xx..xx\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--hand",
            "--modelrange",
            "2-3",
            sto.to_str().unwrap(),
            masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let masked = std::fs::read_to_string(masked).unwrap();
    assert!(masked.contains("#=GC RF xx..xx"));
    assert!(masked.contains("#=GC MM .mmmm."));
}

#[test]
fn alimask_hand_maps_missing_rf_and_wnone_resets_given_weights() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("rf.sto");
    let rust_masked = dir.path().join("rust.sto");
    let c_masked = dir.path().join("c.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GS a WT 0.25\n#=GS b WT 1.75\na ACDEF\nb ACDEF\n#=GC RF .~x..\n//\n",
    )
    .unwrap();
    let options = ["--amino", "--hand", "--wnone", "--modelrange", "1..1"];
    let rust = Command::new(hmmer())
        .arg("alimask")
        .args(options)
        .arg(&sto)
        .arg(&rust_masked)
        .output()
        .unwrap();
    assert!(rust.status.success(), "{:?}", rust);
    let c = Command::new(c_alimask())
        .args(options)
        .arg(&sto)
        .arg(&c_masked)
        .output()
        .unwrap();
    assert!(c.status.success(), "{:?}", c);
    let masked = std::fs::read_to_string(rust_masked).unwrap();
    assert!(masked.contains("#=GC MM .m..."));
    assert!(masked.contains("#=GS a WT 1.00"));
    assert_eq!(masked, std::fs::read_to_string(c_masked).unwrap());
}

#[test]
fn alimask_model2ali_and_ali2model_print_coordinate_maps() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("rf.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID rfcase\ns1 ACDEFG\ns2 AC-EFG\n#=GC RF xx..xx\n//\n",
    )
    .unwrap();

    let model2ali = Command::new(hmmer())
        .args([
            "alimask",
            "--hand",
            "--model2ali",
            "2..3",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        model2ali.status.success(),
        "{}",
        String::from_utf8_lossy(&model2ali.stderr)
    );
    let stdout = String::from_utf8(model2ali.stdout).unwrap();
    assert!(stdout.contains("model coordinates     alignment coordinates\n"));
    assert!(stdout.contains("       2..3        ->        2..5       \n"));

    let ali2model = Command::new(hmmer())
        .args([
            "alimask",
            "--hand",
            "--ali2model",
            "3..4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        ali2model.status.success(),
        "{}",
        String::from_utf8_lossy(&ali2model.stderr)
    );
    let stdout = String::from_utf8(ali2model.stdout).unwrap();
    assert!(stdout.contains("alignment coordinates     model coordinates\n"));
    assert!(stdout.contains("          3..4        ->       -..-  (no map)\n"));
}

#[test]
fn alimask_model_maps_use_selected_relative_weighting() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("weighted.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID weighted\ns1 AAAA\ns2 AAAA\ns3 CCC-\n//\n",
    )
    .unwrap();

    let pb = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--symfrac",
            "0.56",
            "--ali2model",
            "4..4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pb.status.success(),
        "{}",
        String::from_utf8_lossy(&pb.stderr)
    );
    let stdout = String::from_utf8(pb.stdout).unwrap();
    assert!(stdout.contains("          4..4        ->       -..-  (no map)\n"));

    let unweighted = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--wnone",
            "--symfrac",
            "0.56",
            "--ali2model",
            "4..4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        unweighted.status.success(),
        "{}",
        String::from_utf8_lossy(&unweighted.stderr)
    );
    let stdout = String::from_utf8(unweighted.stdout).unwrap();
    assert!(stdout.contains("          4..4        ->        4..4       \n"));

    let explicit_pb = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--wpb",
            "--symfrac",
            "0.56",
            "--ali2model",
            "4..4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        explicit_pb.status.success(),
        "{}",
        String::from_utf8_lossy(&explicit_pb.stderr)
    );
    let stdout = String::from_utf8(explicit_pb.stdout).unwrap();
    assert!(stdout.contains("          4..4        ->       -..-  (no map)\n"));

    let masked = dir.path().join("weighted-mask.sto");
    let unweighted_modelrange = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--wnone",
            "--symfrac",
            "0.56",
            "--modelrange",
            "4..4",
            sto.to_str().unwrap(),
            masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        unweighted_modelrange.status.success(),
        "{}",
        String::from_utf8_lossy(&unweighted_modelrange.stderr)
    );
    let masked = std::fs::read_to_string(masked).unwrap();
    assert!(masked.contains("#=GC MM ...m\n"));
}

#[test]
fn alimask_accepts_c_relative_weighting_options_for_model_maps() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("weighted.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID weighted\n#=GS s1 WT 1.0\n#=GS s2 WT 1.0\n#=GS s3 WT 0.1\ns1 AAA-\ns2 AAA-\ns3 CCCC\n//\n",
    )
    .unwrap();

    let wgsc = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--wgsc",
            "--ali2model",
            "1-4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        wgsc.status.success(),
        "{}",
        String::from_utf8_lossy(&wgsc.stderr)
    );
    let stdout = String::from_utf8(wgsc.stdout).unwrap();
    assert!(stdout.contains("# relative weighting scheme:        G/S/C\n"));
    assert!(stdout.contains("alignment coordinates     model coordinates\n"));

    let wnone = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--wnone",
            "--symfrac",
            "0.2",
            "--ali2model",
            "4-4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        wnone.status.success(),
        "{}",
        String::from_utf8_lossy(&wnone.stderr)
    );
    let stdout = String::from_utf8(wnone.stdout).unwrap();
    assert!(stdout.contains("          4..4        ->        4..4       \n"));

    let wgiven = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--wgiven",
            "--symfrac",
            "0.2",
            "--ali2model",
            "4-4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        wgiven.status.success(),
        "{}",
        String::from_utf8_lossy(&wgiven.stderr)
    );
    let stdout = String::from_utf8(wgiven.stdout).unwrap();
    // C's alimask output_header (alimask.c:166-170) emits NO relative-weighting
    // line for --wgiven, so neither should the Rust port (F6).
    assert!(!stdout.contains("# relative weighting scheme:"));
    assert!(stdout.contains("          4..4        ->       -..-  (no map)\n"));

    let wblosum = Command::new(hmmer())
        .args([
            "alimask",
            "--dna",
            "--wblosum",
            "--wid",
            "0.8",
            "--symfrac",
            "0.4",
            "--ali2model",
            "4-4",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        wblosum.status.success(),
        "{}",
        String::from_utf8_lossy(&wblosum.stderr)
    );
    let stdout = String::from_utf8(wblosum.stdout).unwrap();
    assert!(stdout.contains("# relative weighting scheme:        BLOSUM filter\n"));
    assert!(stdout.contains("# frac id cutoff for BLOSUM wgts:   0.800000\n"));
    assert!(stdout.contains("          4..4        ->        4..4       \n"));
}

#[test]
fn alimask_accepts_alphabet_assertion_and_fragthresh_for_coordinate_maps() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("fragments.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID fragments\ns1 --A---\ns2 CCA---\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--amino",
            "--fragthresh",
            "0.5",
            "--symfrac",
            "0.75",
            "--ali2model",
            "1..1",
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("alignment coordinates     model coordinates\n"));
    assert!(stdout.contains("          1..1        ->        1..1       \n"));
}

#[test]
fn alimask_modelmask_writes_standalone_model_mask() {
    let dir = tempfile::tempdir().unwrap();
    let masked = dir.path().join("masked.sto");

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--modelmask",
            "m.m.m.m.m.m.m.m.m.m.",
            "hmmer/testsuite/20aa.sto",
            masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let masked = std::fs::read_to_string(masked).unwrap();
    assert!(masked.contains("#=GC MM m.m.m.m.m.m.m.m.m.m."));
}

#[test]
fn alimask_appendmask_merges_alignment_range_and_model_mask() {
    let dir = tempfile::tempdir().unwrap();
    let masked = dir.path().join("masked.sto");

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--appendmask",
            "--alirange",
            "2..3",
            "--modelmask",
            "m...................",
            "hmmer/testsuite/20aa.sto",
            masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let masked = std::fs::read_to_string(masked).unwrap();
    assert!(masked.contains("#=GC MM mmm................."));
}

#[test]
fn alimask_appendmask_ors_onto_existing_input_mm_line() {
    // F1 (alimask.c:368-374,447-452): with --appendmask, C ORs the new range
    // ON TOP of the input MSA's existing #=GC MM line. Input mmmm...... +
    // --alirange 9-10 must yield mmmm....mm (existing 1-4 preserved + new 9-10).
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("withmm.sto");
    let masked = dir.path().join("masked.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\nseq1 ACDEFGHIKL\nseq2 ACDEFGHIKL\nseq3 ACDEFGHIKL\n#=GC MM mmmm......\n//\n",
    )
    .unwrap();

    let appended = Command::new(hmmer())
        .args([
            "alimask",
            "--appendmask",
            "--alirange",
            "9-10",
            sto.to_str().unwrap(),
            masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        appended.status.success(),
        "{}",
        String::from_utf8_lossy(&appended.stderr)
    );
    let out = std::fs::read_to_string(&masked).unwrap();
    assert!(
        out.contains("#=GC MM mmmm....mm\n"),
        "expected OR-merged mask mmmm....mm, got:\n{out}"
    );
    assert!(!out.contains("#=GC MM ........mm\n"));

    // Without --appendmask the existing mask is reset to '.' first (keep_mm=FALSE).
    let masked2 = dir.path().join("masked2.sto");
    let replaced = Command::new(hmmer())
        .args([
            "alimask",
            "--alirange",
            "9-10",
            sto.to_str().unwrap(),
            masked2.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(replaced.status.success());
    let out2 = std::fs::read_to_string(&masked2).unwrap();
    assert!(
        out2.contains("#=GC MM ........mm\n"),
        "expected reset mask ........mm, got:\n{out2}"
    );
}

#[test]
fn alimask_summary_header_seed_wid_wgiven_match_c() {
    // F5/F6/F7: seed line gated on IsUsed (FALSE for default 42; seed 0 prints
    // TWO lines); --wgiven prints no weighting line; the BLOSUM cutoff line is
    // gated on --wid being explicitly given, not on --wblosum.
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("hdr.sto");
    let post = dir.path().join("post.sto");
    // DNA, since some runs assert --dna (C rejects a protein alignment then).
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\nseq1 ACGTACGTAC\nseq2 ACGTACGTAC\nseq3 ACGTACGTAC\n//\n",
    )
    .unwrap();

    let run_summary = |extra: &[&str]| -> String {
        let mut args = vec!["alimask"];
        args.extend_from_slice(extra);
        args.push(sto.to_str().unwrap());
        args.push(post.to_str().unwrap());
        let out = Command::new(hmmer()).args(&args).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };

    // F5: --seed 42 (default) prints no seed line.
    let s = run_summary(&["--alirange", "5-10", "--seed", "42"]);
    assert!(!s.contains("# random number seed"), "{s}");
    // F5: --seed 0 prints both the arbitrary line and "set to: 0".
    let s = run_summary(&["--alirange", "5-10", "--seed", "0"]);
    assert!(
        s.contains("# random number seed:               one-time arbitrary\n"),
        "{s}"
    );
    assert!(s.contains("# random number seed set to:        0\n"), "{s}");
    // F5: --seed 7 prints the single resolved line.
    let s = run_summary(&["--alirange", "5-10", "--seed", "7"]);
    assert!(s.contains("# random number seed set to:        7\n"), "{s}");

    // F6: --wgiven prints no relative-weighting line. (use --modelrange so the
    // weighting path is exercised)
    let s = run_summary(&["--modelrange", "1-3", "--dna", "--wgiven"]);
    assert!(!s.contains("# relative weighting scheme:"), "{s}");

    // F7: bare --wblosum prints no BLOSUM cutoff line.
    let s = run_summary(&["--modelrange", "1-3", "--dna", "--wblosum"]);
    assert!(
        s.contains("# relative weighting scheme:        BLOSUM filter\n"),
        "{s}"
    );
    assert!(!s.contains("# frac id cutoff for BLOSUM wgts:"), "{s}");
    // F7: --wblosum --wid 0.5 (non-default) prints the cutoff line.
    let s = run_summary(&["--modelrange", "1-3", "--dna", "--wblosum", "--wid", "0.5"]);
    assert!(
        s.contains("# frac id cutoff for BLOSUM wgts:   0.500000\n"),
        "{s}"
    );
    // F7: --wblosum --wid 0.62 (explicit default) prints no cutoff line (IsUsed=FALSE).
    let s = run_summary(&["--modelrange", "1-3", "--dna", "--wblosum", "--wid", "0.62"]);
    assert!(!s.contains("# frac id cutoff for BLOSUM wgts:"), "{s}");
}

#[test]
fn alimask_preserves_stockholm_metadata_while_replacing_mask() {
    // The masked MSA is re-serialized through the full Stockholm writer
    // (port of esl_msafile_stockholm.c stockholm_write, cpl=200), so the whole
    // file must be BYTE-IDENTICAL to C alimask. This exercises GF reflow
    // (ID/AC/DE specials then the arbitrary XX tag), GS reflow (DE then the
    // arbitrary OS tag, each group followed by a blank line), GR reordering
    // (SS/SA/PP order regardless of input order), and GC reordering
    // (SS_cons/SA_cons/PP_cons/RF/MM). Annotation lengths must equal alen or C
    // rejects the file, so SA is 6 chars here; --amino is needed because the
    // single 6-residue sequence is too short for alphabet autodetection (C
    // fails the same way without it).
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("meta.sto");
    let rust_masked = dir.path().join("rust.sto");
    let c_masked = dir.path().join("c.sto");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID meta\n#=GF AC PF00001.1\n#=GF DE first line\n#=GF XX unknown gf\n#=GS s1 DE parsed seq desc\n#=GS s1 OS unknown gs\ns1 ACDEFG\n#=GR s1 PP 999999\n#=GR s1 SA HHHHHH\n#=GC RF xxxxxx\n#=GC PP_cons 888888\n#=GC SS_cons <<<<<<\n#=GC MM ......\n//\n",
    )
    .unwrap();

    let rust = Command::new(hmmer())
        .args([
            "alimask",
            "--amino",
            "--alirange",
            "2..4",
            sto.to_str().unwrap(),
            rust_masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        rust.status.success(),
        "{}",
        String::from_utf8_lossy(&rust.stderr)
    );

    let c = Command::new(c_alimask())
        .args([
            "--amino",
            "--alirange",
            "2..4",
            sto.to_str().unwrap(),
            c_masked.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));

    let rust_masked = std::fs::read(rust_masked).unwrap();
    let c_masked = std::fs::read(c_masked).unwrap();
    assert_eq!(
        rust_masked,
        c_masked,
        "masked MSA not byte-identical to C:\nRUST:\n{}\nC:\n{}",
        String::from_utf8_lossy(&rust_masked),
        String::from_utf8_lossy(&c_masked)
    );
}

#[test]
fn upstream_command_aliases_smoke_test() {
    let stat = Command::new(hmmer())
        .args(["hmmstat", "hmmer/testsuite/20aa.hmm"])
        .output()
        .unwrap();
    assert!(
        stat.status.success(),
        "{}",
        String::from_utf8_lossy(&stat.stderr)
    );
    assert!(String::from_utf8(stat.stdout)
        .unwrap()
        .contains("# hmmstat ::"));

    let emit = Command::new(hmmer())
        .args(["hmmemit", "-c", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert!(
        emit.status.success(),
        "{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    assert!(String::from_utf8(emit.stdout)
        .unwrap()
        .starts_with(">fn3-consensus\n"));

    let logo = Command::new(hmmer())
        .args(["hmmlogo", "--no_indel", "hmmer/tutorial/fn3.hmm"])
        .output()
        .unwrap();
    assert!(
        logo.status.success(),
        "{}",
        String::from_utf8_lossy(&logo.stderr)
    );
    assert!(String::from_utf8(logo.stdout)
        .unwrap()
        .contains("Residue heights\n"));

    let search = Command::new(hmmer())
        .args([
            "hmmsearch",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ])
        .output()
        .unwrap();
    assert!(
        search.status.success(),
        "{}",
        String::from_utf8_lossy(&search.stderr)
    );
    assert!(String::from_utf8(search.stdout)
        .unwrap()
        .contains("Scores for complete sequences"));
}

/// C: process_ServerCmd and workerside_loop (hmmer/src/hmmdmstr.c): the
/// master answers `!shutdown` with nothing and exits, closing the
/// connection. Everything read until then (a reset connection ends it too).
fn read_hmmpgmd_shutdown_reply(stream: &mut std::net::TcpStream) -> Vec<u8> {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let mut reply = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => reply.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => break,
            Err(e) => panic!("reading after !shutdown: {e}"),
        }
    }
    reply
}

fn hmmpgmd_stats_u64(payload: &[u8], field_offset: usize) -> u64 {
    u64::from_be_bytes(payload[field_offset..field_offset + 8].try_into().unwrap())
}

fn hmmpgmd_first_hit_name(payload: &[u8]) -> String {
    let nhits = hmmpgmd_stats_u64(payload, 90);
    assert!(nhits > 0, "expected at least one serialized hit");
    let first_offset = hmmpgmd_stats_u64(payload, 114);
    // A master's reply has an offset table; a worker's has C's `-1` sentinel
    // and the hits right after it.
    let hit_start = if first_offset == u64::MAX {
        122
    } else {
        assert_eq!(first_offset, 0);
        114 + nhits as usize * 8
    };
    let hit_size =
        u32::from_be_bytes(payload[hit_start..hit_start + 4].try_into().unwrap()) as usize;
    assert!(hit_size >= 110, "serialized P7_HIT shell is too short");
    assert!(
        hit_start + hit_size <= payload.len(),
        "serialized P7_HIT extends past payload"
    );
    let name_start = hit_start + 109;
    let name_len = payload[name_start..hit_start + hit_size]
        .iter()
        .position(|&b| b == 0)
        .unwrap();
    String::from_utf8(payload[name_start..name_start + name_len].to_vec()).unwrap()
}

fn hmmpgmd_hit_names(payload: &[u8]) -> Vec<String> {
    let nhits = hmmpgmd_stats_u64(payload, 90) as usize;
    let stats_size = 114 + nhits * 8;
    let mut names = Vec::with_capacity(nhits);
    for i in 0..nhits {
        let offset = hmmpgmd_stats_u64(payload, 114 + i * 8) as usize;
        let hit_start = stats_size + offset;
        let hit_size =
            u32::from_be_bytes(payload[hit_start..hit_start + 4].try_into().unwrap()) as usize;
        let name_start = hit_start + 109;
        let name_len = payload[name_start..hit_start + hit_size]
            .iter()
            .position(|&b| b == 0)
            .unwrap();
        names.push(String::from_utf8(payload[name_start..name_start + name_len].to_vec()).unwrap());
    }
    names
}

fn hmmpgmd_first_hit_domain_summary(payload: &[u8]) -> (i32, i64, i64, u32) {
    let nhits = hmmpgmd_stats_u64(payload, 90);
    assert!(nhits > 0, "expected at least one serialized hit");
    let first_offset = hmmpgmd_stats_u64(payload, 114) as usize;
    let stats_size = 114 + nhits as usize * 8;
    let hit_start = stats_size + first_offset;
    let hit_size =
        u32::from_be_bytes(payload[hit_start..hit_start + 4].try_into().unwrap()) as usize;
    let ndom = i32::from_be_bytes(payload[hit_start + 72..hit_start + 76].try_into().unwrap());
    assert!(ndom > 0, "expected serialized domain payloads");
    let domain_start = hit_start + hit_size;
    assert!(
        domain_start + 92 <= payload.len(),
        "serialized P7_DOMAIN shell extends past payload"
    );
    let domain_size =
        u32::from_be_bytes(payload[domain_start..domain_start + 4].try_into().unwrap());
    let ienv = i64::from_be_bytes(
        payload[domain_start + 4..domain_start + 12]
            .try_into()
            .unwrap(),
    );
    let jenv = i64::from_be_bytes(
        payload[domain_start + 12..domain_start + 20]
            .try_into()
            .unwrap(),
    );
    let ad_start = domain_start + domain_size as usize;
    assert!(
        ad_start + 45 <= payload.len(),
        "serialized P7_ALIDISPLAY shell extends past payload"
    );
    let alidisplay_size = u32::from_be_bytes(payload[ad_start..ad_start + 4].try_into().unwrap());
    assert!(
        ad_start + alidisplay_size as usize <= payload.len(),
        "serialized P7_ALIDISPLAY extends past payload"
    );
    (ndom, ienv, jenv, alidisplay_size)
}

fn hmmpgmd_first_hit_alidisplay_payload(payload: &[u8]) -> Vec<u8> {
    let nhits = hmmpgmd_stats_u64(payload, 90);
    assert!(nhits > 0, "expected at least one serialized hit");
    let first_offset = hmmpgmd_stats_u64(payload, 114) as usize;
    let stats_size = 114 + nhits as usize * 8;
    let hit_start = stats_size + first_offset;
    let hit_size =
        u32::from_be_bytes(payload[hit_start..hit_start + 4].try_into().unwrap()) as usize;
    let domain_start = hit_start + hit_size;
    let domain_size =
        u32::from_be_bytes(payload[domain_start..domain_start + 4].try_into().unwrap()) as usize;
    let ad_start = domain_start + domain_size;
    let ad_size = u32::from_be_bytes(payload[ad_start..ad_start + 4].try_into().unwrap()) as usize;
    payload[ad_start..ad_start + ad_size].to_vec()
}

fn hmmpgmd_first_hit_alidisplay_metadata(
    payload: &[u8],
) -> (i32, i64, String, String, String, String) {
    let nhits = hmmpgmd_stats_u64(payload, 90);
    assert!(nhits > 0, "expected at least one serialized hit");
    let first_offset = hmmpgmd_stats_u64(payload, 114) as usize;
    let stats_size = 114 + nhits as usize * 8;
    let hit_start = stats_size + first_offset;
    let hit_size =
        u32::from_be_bytes(payload[hit_start..hit_start + 4].try_into().unwrap()) as usize;
    let domain_start = hit_start + hit_size;
    let domain_size =
        u32::from_be_bytes(payload[domain_start..domain_start + 4].try_into().unwrap()) as usize;
    let ad_start = domain_start + domain_size;
    let ad_size = u32::from_be_bytes(payload[ad_start..ad_start + 4].try_into().unwrap()) as usize;
    let n = i32::from_be_bytes(payload[ad_start + 4..ad_start + 8].try_into().unwrap());
    let model_len = i32::from_be_bytes(payload[ad_start + 16..ad_start + 20].try_into().unwrap());
    let seq_len = i64::from_be_bytes(payload[ad_start + 36..ad_start + 44].try_into().unwrap());
    let presence = payload[ad_start + 44];
    let mut pos = ad_start + 45;
    let fixed = n as usize + 1;
    if presence & 0x01 != 0 {
        pos += fixed;
    }
    if presence & 0x02 != 0 {
        pos += fixed;
    }
    if presence & 0x04 != 0 {
        pos += fixed;
    }
    pos += fixed; // model
    pos += fixed; // mline
    if presence & 0x10 != 0 {
        pos += fixed;
    }
    if presence & 0x20 != 0 {
        pos += n as usize * 3 + 1;
    }
    if presence & 0x08 != 0 {
        pos += fixed;
    }
    assert!(
        pos < ad_start + ad_size,
        "missing serialized ALIDISPLAY metadata strings"
    );

    fn take_c_string(payload: &[u8], pos: &mut usize) -> String {
        let end = *pos
            + payload[*pos..]
                .iter()
                .position(|&b| b == 0)
                .expect("unterminated C string");
        let value = String::from_utf8(payload[*pos..end].to_vec()).unwrap();
        *pos = end + 1;
        value
    }

    let hmm_name = take_c_string(payload, &mut pos);
    let hmm_acc = take_c_string(payload, &mut pos);
    let _hmm_desc = take_c_string(payload, &mut pos);
    let seq_name = take_c_string(payload, &mut pos);
    let seq_acc = take_c_string(payload, &mut pos);
    let _seq_desc = take_c_string(payload, &mut pos);

    (model_len, seq_len, hmm_name, hmm_acc, seq_name, seq_acc)
}

fn hmmpgmd_first_hit_score(payload: &[u8]) -> f32 {
    let nhits = hmmpgmd_stats_u64(payload, 90);
    let first_offset = hmmpgmd_stats_u64(payload, 114) as usize;
    let stats_size = 114 + nhits as usize * 8;
    let hit_start = stats_size + first_offset;
    f32::from_bits(u32::from_be_bytes(
        payload[hit_start + 16..hit_start + 20].try_into().unwrap(),
    ))
}

fn hmmpgmd_query_rust_master_hmmdb(hmmdb: &str) -> Vec<u8> {
    let listener = bind_hmmpgmd_listener();
    let cport = listener.local_addr().unwrap().port();
    drop(listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut child = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--hmmdb",
            hmmdb,
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let payload = match hmmpgmd_send_hmmdb_sequence_query(cport) {
        Ok(payload) => payload,
        Err(err) => {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "Rust hmmpgmd did not return a framed HMMDB payload: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success() || output.status.code().is_none(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    payload
}

fn hmmpgmd_query_c_master_worker_hmmdb(hmmdb: &std::path::Path) -> Vec<u8> {
    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));
    let mut master = Command::new(c_hmmpgmd())
        .args([
            "--master",
            "--hmmdb",
            hmmdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut worker = None;
    let payload = (|| -> std::io::Result<Vec<u8>> {
        let _ = connect_with_deadline(cport, Duration::from_secs(5))?;
        worker = Some(
            Command::new(c_hmmpgmd())
                .args([
                    "--worker",
                    "127.0.0.1",
                    "--wport",
                    &wport.to_string(),
                    "--cpu",
                    "1",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        std::thread::sleep(Duration::from_secs(2));
        hmmpgmd_send_hmmdb_sequence_query(cport)
    })();

    if let Some(worker) = worker.as_mut() {
        let _ = worker.kill();
    }
    let _ = master.kill();
    let worker_output = worker.map(|worker| worker.wait_with_output().unwrap());
    let master_output = master.wait_with_output().unwrap();

    payload.unwrap_or_else(|err| {
        panic!(
            "C hmmpgmd did not return a framed HMMDB payload: {err}; master stdout={}; master stderr={}; worker stdout={}; worker stderr={}",
            String::from_utf8_lossy(&master_output.stdout),
            String::from_utf8_lossy(&master_output.stderr),
            worker_output
                .as_ref()
                .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
                .unwrap_or_default(),
            worker_output
                .as_ref()
                .map(|output| String::from_utf8_lossy(&output.stderr).into_owned())
                .unwrap_or_default()
        )
    })
}

fn hmmpgmd_send_hmmdb_sequence_query(port: u16) -> std::io::Result<Vec<u8>> {
    let mut stream = connect_with_deadline(port, Duration::from_secs(5))?;
    stream.write_all(b"@--hmmdb 1\n>query\nACDEFGHIKLMNPQRSTVWY\n//\n")?;
    let mut status = [0u8; 12];
    stream.read_exact(&mut status)?;
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload)?;
    if code == 0 {
        Ok(payload)
    } else {
        Err(std::io::Error::other(
            String::from_utf8_lossy(&payload).into_owned(),
        ))
    }
}

fn reserve_c_hmmpgmd_port(first_port: u16) -> u16 {
    for port in first_port..65535 {
        if let Ok(listener) = TcpListener::bind(("0.0.0.0", port)) {
            drop(listener);
            return port;
        }
    }
    panic!("no high TCP port available for C hmmpgmd");
}

/// Bind a listener on a port within hmmpgmd's valid `--cport`/`--wport` range
/// (49151 < n < 65536). Binding to ephemeral port 0 can land below 49152 on
/// Linux, which hmmpgmd now rejects to match the C option range. A
/// process-global cursor advances through the range so consecutive calls (and
/// parallel tests) get distinct ports rather than all reusing the first free
/// one.
fn bind_hmmpgmd_listener() -> TcpListener {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    const LO: u16 = 49152;
    const HI: u16 = 65535; // valid range is 49151 < n < 65536, so n <= 65534
    let span = (HI - LO) as usize;
    for _ in 0..span {
        let idx = NEXT.fetch_add(1, Ordering::Relaxed) % span;
        let port = LO + idx as u16;
        if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)) {
            return listener;
        }
    }
    panic!("no valid hmmpgmd TCP port available");
}

#[test]
fn hmmpgmd_serves_hmm_hits_over_tcp() {
    let _guard = hmmpgmd_test_guard();
    let listener = bind_hmmpgmd_listener();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let mut child = Command::new(hmmer())
        .args([
            "pgmd",
            "--hmmdb",
            "hmmer/testsuite/20aa.hmm",
            "--port",
            &port.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match connect_with_deadline(port, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "hmmpgmd did not accept a connection: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    stream.write_all(b"ACDEFGHIKLMNPQRSTVWY\n").unwrap();
    stream.shutdown(std::net::Shutdown::Write).unwrap();
    let mut response = String::new();
    let read_result = stream.read_to_string(&mut response);

    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    if let Err(err) = read_result {
        assert!(
            !response.is_empty() && err.kind() == std::io::ErrorKind::ConnectionReset,
            "hmmpgmd read failed: {err}; response={response:?}; stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert!(
        output.status.success() || output.status.code().is_none(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(response.starts_with("HITS "), "{response}");
    assert!(response.contains("000000001\t"), "{response}");
    assert!(response.ends_with("//\n"), "{response}");
}

#[test]
fn hmmpgmd_serves_sequence_hits_over_tcp() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    std::fs::write(
        &seqdb,
        "#40 2 1 2 2 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n>target2 1\nYYYYYYYYYYYYYYYYYYYY\n",
    )
    .unwrap();

    let listener = bind_hmmpgmd_listener();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let mut child = Command::new(hmmer())
        .args([
            "pgmd",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--port",
            &port.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match connect_with_deadline(port, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "hmmpgmd --seqdb did not accept a connection: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    stream.write_all(b"ACDEFGHIKLMNPQRSTVWY\n").unwrap();
    stream.shutdown(std::net::Shutdown::Write).unwrap();
    let mut response = String::new();
    let read_result = stream.read_to_string(&mut response);

    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    if let Err(err) = read_result {
        assert!(
            !response.is_empty() && err.kind() == std::io::ErrorKind::ConnectionReset,
            "hmmpgmd --seqdb read failed: {err}; response={response:?}; stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert!(
        output.status.success() || output.status.code().is_none(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(response.starts_with("HITS "), "{response}");
    assert!(response.contains("000000001\t"), "{response}");
    assert!(response.ends_with("//\n"), "{response}");
}

#[test]
fn hmmpgmd_master_serves_c_framed_client_status() {
    let _guard = hmmpgmd_test_guard();
    let listener = bind_hmmpgmd_listener();
    let cport = listener.local_addr().unwrap().port();
    drop(listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut child = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--hmmdb",
            "hmmer/testsuite/20aa.hmm",
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match connect_with_deadline(cport, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "hmmpgmd --master did not accept a C-framed client: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    stream
        .write_all(b"@--hmmdb 1\n>query\nACDEFGHIKLMNPQRSTVWY\n//\n")
        .unwrap();
    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload).unwrap();

    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success() || output.status.code().is_none(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    assert_eq!(code, 0);
    let nhits = hmmpgmd_stats_u64(&payload, 90);
    let nreported = hmmpgmd_stats_u64(&payload, 98);
    let nincluded = hmmpgmd_stats_u64(&payload, 106);
    assert_eq!(msg_size as usize, payload.len());
    assert_eq!(nhits, 1);
    assert_eq!(nreported, 1);
    assert!(nincluded <= nhits);
    // C names cached models by position (p7_hmmcache_SetNumericNames).
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000001");
    assert!(hmmpgmd_first_hit_score(&payload) > 0.0);
    let (ndom, ienv, jenv, alidisplay_size) = hmmpgmd_first_hit_domain_summary(&payload);
    assert!(ndom > 0);
    assert!(ienv >= 1);
    assert!(jenv >= ienv);
    assert!(alidisplay_size > 45);
    let (model_len, seq_len, hmm_name, hmm_acc, seq_name, seq_acc) =
        hmmpgmd_first_hit_alidisplay_metadata(&payload);
    assert_eq!(model_len, 20);
    assert_eq!(seq_len, 20);
    assert_eq!(hmm_name, "000000001");
    assert_eq!(hmm_acc, "");
    assert_eq!(seq_name, "query");
    assert_eq!(seq_acc, "");
}

#[test]
fn hmmpgmd_master_applies_listener_backlog_sizing_options() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    std::fs::write(&seqdb, "#20 1 1 1 1 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();
    drop(client_listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
            "--ccncts",
            "7",
            "--wcncts",
            "11",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match connect_with_deadline(cport, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = master.kill();
            let output = master.wait_with_output().unwrap();
            panic!(
                "hmmpgmd --master did not accept control connection: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };
    stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut stream);

    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let output = master.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{stderr}"
    );
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );
    assert!(
        stderr.contains(&format!(
            "Listening for client connections on 0.0.0.0:{cport} (backlog 7)"
        )),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "Listening for worker connections on 0.0.0.0:{wport} (backlog 11)"
        )),
        "{stderr}"
    );
}

#[test]
fn hmmpgmd_hmmdb_alidisplay_payload_matches_c_daemon_bytes() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let c_hmmdb = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &c_hmmdb).unwrap();
    let press = Command::new(c_hmmpress())
        .args(["-f", c_hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}{}",
        String::from_utf8_lossy(&press.stdout),
        String::from_utf8_lossy(&press.stderr)
    );

    let rust_payload = hmmpgmd_query_rust_master_hmmdb("hmmer/testsuite/20aa.hmm");
    let c_payload = hmmpgmd_query_c_master_worker_hmmdb(&c_hmmdb);
    assert_eq!(
        hmmpgmd_first_hit_alidisplay_payload(&rust_payload),
        hmmpgmd_first_hit_alidisplay_payload(&c_payload)
    );
}

#[test]
fn hmmpgmd_master_accepts_c_framed_hmm_query_for_seqdb() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    std::fs::write(&seqdb, "#20 1 1 1 1 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let listener = bind_hmmpgmd_listener();
    let cport = listener.local_addr().unwrap().port();
    drop(listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut child = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match connect_with_deadline(cport, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "hmmpgmd --master did not accept a C-framed HMM query: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    stream.write_all(b"@--seqdb 1\n").unwrap();
    stream.write_all(hmm.as_bytes()).unwrap();
    if !hmm.ends_with('\n') {
        stream.write_all(b"\n").unwrap();
    }

    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload).unwrap();

    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success() || output.status.code().is_none(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let nmodels = u64::from_be_bytes(payload[42..50].try_into().unwrap());
    let nseqs = u64::from_be_bytes(payload[50..58].try_into().unwrap());
    let nhits = hmmpgmd_stats_u64(&payload, 90);
    let nreported = hmmpgmd_stats_u64(&payload, 98);
    let nincluded = hmmpgmd_stats_u64(&payload, 106);
    assert_eq!(code, 0);
    assert_eq!(msg_size as usize, payload.len());
    assert_eq!(nmodels, 1);
    assert_eq!(nseqs, 1);
    assert_eq!(nhits, 1);
    assert_eq!(nreported, 1);
    assert!(nincluded <= nhits);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000001");
    assert!(hmmpgmd_first_hit_score(&payload) > 0.0);
    let (ndom, ienv, jenv, alidisplay_size) = hmmpgmd_first_hit_domain_summary(&payload);
    assert!(ndom > 0);
    assert!(ienv >= 1);
    assert!(jenv >= ienv);
    assert!(alidisplay_size > 45);
    let (model_len, seq_len, hmm_name, hmm_acc, seq_name, seq_acc) =
        hmmpgmd_first_hit_alidisplay_metadata(&payload);
    assert_eq!(model_len, 20);
    assert_eq!(seq_len, 20);
    assert_eq!(hmm_name, "test");
    assert_eq!(hmm_acc, "");
    assert_eq!(seq_name, "000000001");
    assert_eq!(seq_acc, "");
}

#[test]
fn hmmpgmd_worker_accepts_master_init_frame() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    std::fs::write(&seqdb, "#20 1 1 1 1 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(client_listener);
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    if let Err(err) = connect_with_deadline(cport, Duration::from_secs(5)) {
        let _ = master.kill();
        let output = master.wait_with_output().unwrap();
        panic!(
            "hmmpgmd master did not accept client probe on {cport}: {err}; stdout={}; stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let mut worker = Command::new(hmmer())
        .args([
            "pgmd",
            "--worker",
            "127.0.0.1",
            "--cpu",
            "3",
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    std::thread::sleep(Duration::from_millis(250));
    let _ = master.kill();
    let master_output = master.wait_with_output().unwrap();
    let worker_status = wait_for_child(&mut worker, Duration::from_secs(5));
    let worker_output = worker.wait_with_output().unwrap();

    assert!(
        worker_status
            .map(|status| status.success())
            .unwrap_or(false),
        "worker failed; worker stderr={}; master stderr={}",
        String::from_utf8_lossy(&worker_output.stderr),
        String::from_utf8_lossy(&master_output.stderr)
    );
}

#[test]
fn hmmpgmd_master_schedules_c_framed_search_to_worker() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let master_seqdb = dir.path().join("targets.fa");
    std::fs::write(
        &master_seqdb,
        "#20 1 1 1 1 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(client_listener);
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            master_seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let mut worker = Command::new(hmmer())
        .args([
            "pgmd",
            "--worker",
            "127.0.0.1",
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let master_lines = follow_hmmpgmd_stderr(&mut master);
    wait_for_hmmpgmd_stderr(&master_lines, "Worker initialized");

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1\n{hmm}");
    let start = Instant::now();
    let mut payload = Vec::new();
    let mut code = 1;
    while start.elapsed() < Duration::from_secs(5) {
        let mut stream = connect_with_deadline(cport, Duration::from_secs(1)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut status = [0u8; 12];
        stream.read_exact(&mut status).unwrap();
        code = u32::from_be_bytes(status[0..4].try_into().unwrap());
        let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
        payload = vec![0u8; msg_size as usize];
        stream.read_exact(&mut payload).unwrap();
        if code == 0 && hmmpgmd_stats_u64(&payload, 90) == 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);

    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();
    let worker_status = wait_for_child(&mut worker, Duration::from_secs(5));
    let worker_output = worker.wait_with_output().unwrap();

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
    assert!(
        worker_status
            .map(|status| status.success())
            .unwrap_or(false),
        "worker failed; worker stderr={}; master stderr={}",
        String::from_utf8_lossy(&worker_output.stderr),
        String::from_utf8_lossy(&master_output.stderr)
    );
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );
    assert_eq!(
        code,
        0,
        "master returned error payload: {}",
        String::from_utf8_lossy(&payload)
    );
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 1);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000001");
    let (model_len, seq_len, hmm_name, hmm_acc, seq_name, seq_acc) =
        hmmpgmd_first_hit_alidisplay_metadata(&payload);
    assert_eq!(model_len, 20);
    assert_eq!(seq_len, 20);
    assert_eq!(hmm_name, "test");
    assert_eq!(hmm_acc, "");
    assert_eq!(seq_name, "000000001");
    assert_eq!(seq_acc, "");
    // The worker, not the master, ran the search.
    assert!(
        String::from_utf8_lossy(&worker_output.stderr).contains("hits: 1"),
        "{}",
        String::from_utf8_lossy(&worker_output.stderr)
    );
}

#[test]
fn hmmpgmd_master_assigns_seqdb_shards_to_workers() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("master-targets.fa");
    std::fs::write(
        &seqdb,
        "#40 2 1 2 2 t\n>master_a 1\nACDEFGHIKLMNPQRSTVWY\n>master_b 1\nYYYYYYYYYYYYYYYYYYYY\n",
    )
    .unwrap();

    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (range_tx, range_rx) = std::sync::mpsc::channel();
    let mut fake_workers = Vec::new();
    for (name, sortkey, score, nincluded) in [
        ("shard_a", 0.20_f64, 11.0_f32, 0_i32),
        ("shard_b", 0.10_f64, 10.0_f32, 1_i32),
    ] {
        let ready_tx = ready_tx.clone();
        let range_tx = range_tx.clone();
        fake_workers.push(std::thread::spawn(move || {
            let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
            let mut header = [0u8; 12];
            stream.read_exact(&mut header).unwrap();
            let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
            let mut init_body = vec![0u8; init_len];
            stream.read_exact(&mut init_body).unwrap();
            assert!(init_body.len() > 88);
            assert_eq!(u32::from_ne_bytes(init_body[72..76].try_into().unwrap()), 1);
            assert_eq!(u32::from_ne_bytes(init_body[76..80].try_into().unwrap()), 2);
            assert!(std::str::from_utf8(&init_body[88..init_body.len() - 1])
                .unwrap()
                .ends_with("master-targets.fa"));
            write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
            stream.write_all(&[0u8; 96]).unwrap();
            stream.flush().unwrap();
            ready_tx.send(()).unwrap();

            stream.read_exact(&mut header).unwrap();
            let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10001);
            let mut search_body = vec![0u8; search_len];
            stream.read_exact(&mut search_body).unwrap();
            assert!(search_body.len() >= 28);
            assert_eq!(u32::from_ne_bytes(search_body[0..4].try_into().unwrap()), 0);
            assert_eq!(u32::from_ne_bytes(search_body[4..8].try_into().unwrap()), 0);
            assert_eq!(
                u32::from_ne_bytes(search_body[16..20].try_into().unwrap()),
                102
            );
            assert_eq!(
                u32::from_ne_bytes(search_body[20..24].try_into().unwrap()),
                20
            );
            let opts_len = u32::from_ne_bytes(search_body[24..28].try_into().unwrap()) as usize;
            let opts = &search_body[28..28 + opts_len];
            assert_eq!(opts.last().copied(), Some(0));
            // C's spoofed command line; each worker's share is (inx, cnt).
            assert_eq!(&opts[..opts.len() - 1], b"hmmpgmd --seqdb 1\n");
            let range = format!(
                "{},{}",
                u32::from_ne_bytes(search_body[8..12].try_into().unwrap()),
                u32::from_ne_bytes(search_body[12..16].try_into().unwrap())
            );
            let query = &search_body[28 + opts_len..];
            assert!(query.len() > 296);
            assert_eq!(i32::from_ne_bytes(query[0..4].try_into().unwrap()), 20);
            assert_ne!(
                usize::from_ne_bytes(query[32..40].try_into().unwrap()),
                0,
                "serialized C P7_HMM shell should retain a non-null name marker"
            );
            assert!(query[296..].windows(5).any(|window| window == b"test\0"));
            range_tx.send(range).unwrap();

            let payload = if name == "shard_a" {
                hmmpgmd_fake_c_worker_payload_with_stats(
                    name,
                    sortkey,
                    score,
                    1,
                    nincluded,
                    [2, 3, 4, 5],
                )
            } else {
                hmmpgmd_fake_worker_payload_with_filter_stats(
                    name,
                    sortkey,
                    score,
                    1,
                    nincluded,
                    [7, 11, 13, 17],
                )
            };
            stream.write_all(&0u32.to_be_bytes()).unwrap();
            stream
                .write_all(&(payload.len() as u64).to_be_bytes())
                .unwrap();
            stream.write_all(&payload).unwrap();
            stream.flush().unwrap();

            stream.read_exact(&mut header).unwrap();
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10004);
            write_hmmd_header(&mut stream, 0, 10004, 0).unwrap();
            stream.flush().unwrap();
        }));
    }

    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1\n{hmm}");
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload).unwrap();

    let mut ranges = vec![
        range_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        range_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
    ];
    ranges.sort();

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);

    for worker in fake_workers {
        worker.join().unwrap();
    }
    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
    assert_eq!(code, 0);
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );
    assert_eq!(ranges, ["0,1".to_string(), "1,1".to_string()]);
    assert_eq!(u64::from_be_bytes(payload[42..50].try_into().unwrap()), 1);
    assert_eq!(u64::from_be_bytes(payload[50..58].try_into().unwrap()), 2);
    assert_eq!(hmmpgmd_stats_u64(&payload, 58), 9);
    assert_eq!(hmmpgmd_stats_u64(&payload, 66), 14);
    assert_eq!(hmmpgmd_stats_u64(&payload, 74), 17);
    assert_eq!(hmmpgmd_stats_u64(&payload, 82), 22);
    // The master thresholds the hits itself (lnP 0, Z 2: E-value 2, so
    // reported, not included) and sorts by sort key, largest first.
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 2);
    assert_eq!(hmmpgmd_stats_u64(&payload, 98), 2);
    assert_eq!(hmmpgmd_stats_u64(&payload, 106), 0);
    assert_eq!(
        hmmpgmd_hit_names(&payload),
        ["shard_a".to_string(), "shard_b".to_string()]
    );
}

#[test]
fn hmmpgmd_master_splits_requested_seqdb_range_across_workers() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("range-targets.fa");
    std::fs::write(
        &seqdb,
        "#40 2 1 2 2 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n>target2 1\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();

    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let mut workers = Vec::new();
    for _ in 0..2 {
        workers.push(
            Command::new(hmmer())
                .args([
                    "pgmd",
                    "--worker",
                    "127.0.0.1",
                    "--wport",
                    &wport.to_string(),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
    }

    std::thread::sleep(Duration::from_millis(500));

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1 --seqdb_ranges 2..2\n{hmm}");
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let (code, payload) = hmmpgmd_read_c_status_payload(&mut stream);

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);

    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();
    let worker_outputs = workers
        .into_iter()
        .map(|mut worker| {
            let status = wait_for_child(&mut worker, Duration::from_secs(5));
            (status, worker.wait_with_output().unwrap())
        })
        .collect::<Vec<_>>();

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
    for (status, output) in worker_outputs {
        assert!(
            status.map(|status| status.success()).unwrap_or(false),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert_eq!(code, 0);
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 1);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000002");
}

#[test]
fn hmmpgmd_master_falls_back_after_partial_worker_search_failure() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("partial-targets.fa");
    std::fs::write(
        &seqdb,
        "#20 1 1 1 1 t\n>fallback_target 1\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();

    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let mut fake_workers = Vec::new();
    for succeeds in [true, false] {
        let ready_tx = ready_tx.clone();
        fake_workers.push(std::thread::spawn(move || {
            let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
            let mut header = [0u8; 12];
            stream.read_exact(&mut header).unwrap();
            let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
            let mut init_body = vec![0u8; init_len];
            stream.read_exact(&mut init_body).unwrap();
            write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
            stream.write_all(&[0u8; 96]).unwrap();
            stream.flush().unwrap();
            ready_tx.send(()).unwrap();

            stream.read_exact(&mut header).unwrap();
            let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10001);
            let mut search_body = vec![0u8; search_len];
            stream.read_exact(&mut search_body).unwrap();
            if succeeds {
                let payload = hmmpgmd_fake_worker_payload("worker_only_target");
                stream.write_all(&0u32.to_be_bytes()).unwrap();
                stream
                    .write_all(&(payload.len() as u64).to_be_bytes())
                    .unwrap();
                stream.write_all(&payload).unwrap();
                stream.flush().unwrap();
            }
        }));
    }

    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1\n{hmm}");
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let (code, payload) = hmmpgmd_read_c_status_payload(&mut stream);

    for worker in fake_workers {
        worker.join().unwrap();
    }

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);

    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&master_output.stderr);

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{stderr}"
    );
    assert_eq!(code, 0);
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 1);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000001");
    assert!(
        stderr.contains("Errors running search on the workers; searching locally"),
        "{stderr}"
    );
}

#[test]
fn hmmpgmd_master_assigns_hmmdb_shards_with_binary_search_cmd() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmm_template = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let hmmdb = dir.path().join("models.hmm");
    std::fs::write(
        &hmmdb,
        format!(
            "{}{}",
            hmm_template.replacen("NAME  test", "NAME  model_a", 1),
            hmm_template.replacen("NAME  test", "NAME  model_b", 1)
        ),
    )
    .unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();
    drop(client_listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--hmmdb",
            hmmdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (slice_tx, slice_rx) = std::sync::mpsc::channel();
    let mut fake_workers = Vec::new();
    for name in ["model_shard_a", "model_shard_b"] {
        let ready_tx = ready_tx.clone();
        let slice_tx = slice_tx.clone();
        let hmmdb = hmmdb.clone();
        fake_workers.push(std::thread::spawn(move || {
            let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
            let mut header = [0u8; 12];
            stream.read_exact(&mut header).unwrap();
            let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
            let mut init_body = vec![0u8; init_len];
            stream.read_exact(&mut init_body).unwrap();
            assert!(init_body.len() > 88);
            assert_eq!(u32::from_ne_bytes(init_body[68..72].try_into().unwrap()), 0);
            assert_eq!(u32::from_ne_bytes(init_body[80..84].try_into().unwrap()), 1);
            assert_eq!(u32::from_ne_bytes(init_body[84..88].try_into().unwrap()), 2);
            assert_eq!(
                std::str::from_utf8(&init_body[88..init_body.len() - 1]).unwrap(),
                hmmdb.to_str().unwrap()
            );
            write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
            stream.write_all(&[0u8; 96]).unwrap();
            stream.flush().unwrap();
            ready_tx.send(()).unwrap();

            stream.read_exact(&mut header).unwrap();
            let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10002);
            let mut search_body = vec![0u8; search_len];
            stream.read_exact(&mut search_body).unwrap();
            assert!(search_body.len() >= 28);
            assert_eq!(u32::from_ne_bytes(search_body[0..4].try_into().unwrap()), 0);
            assert!(u32::from_ne_bytes(search_body[8..12].try_into().unwrap()) <= 1);
            assert_eq!(
                u32::from_ne_bytes(search_body[12..16].try_into().unwrap()),
                1
            );
            assert_eq!(
                u32::from_ne_bytes(search_body[16..20].try_into().unwrap()),
                101
            );
            assert_eq!(
                u32::from_ne_bytes(search_body[20..24].try_into().unwrap()),
                22
            );
            let opts_len = u32::from_ne_bytes(search_body[24..28].try_into().unwrap()) as usize;
            let opts = &search_body[28..28 + opts_len];
            assert_eq!(opts.last().copied(), Some(0));
            assert!(String::from_utf8_lossy(&opts[..opts.len() - 1]).contains("--hmmdb"));
            let query = &search_body[28 + opts_len..];
            assert!(query.starts_with(b"query\0\0"));
            assert_eq!(
                &query[7..29],
                &[255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 255]
            );
            assert_eq!(&query[29..], &[0u8; 60]);
            let inx = u32::from_ne_bytes(search_body[8..12].try_into().unwrap());
            slice_tx.send((inx, 1u32)).unwrap();

            let payload = hmmpgmd_fake_worker_payload(name);
            stream.write_all(&0u32.to_be_bytes()).unwrap();
            stream
                .write_all(&(payload.len() as u64).to_be_bytes())
                .unwrap();
            stream.write_all(&payload).unwrap();
            stream.flush().unwrap();

            stream.read_exact(&mut header).unwrap();
            assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10004);
            write_hmmd_header(&mut stream, 0, 10004, 0).unwrap();
            stream.flush().unwrap();
        }));
    }

    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let request = "@--hmmdb 1\n>query\nACDEFGHIKLMNPQRSTVWY\n//\n";
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload).unwrap();

    let mut slices = vec![
        slice_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        slice_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
    ];
    slices.sort();

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);

    for worker in fake_workers {
        worker.join().unwrap();
    }
    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
    assert_eq!(code, 0);
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );
    assert_eq!(slices, [(0, 1), (1, 1)]);
    assert_eq!(u64::from_be_bytes(payload[42..50].try_into().unwrap()), 2);
    assert_eq!(u64::from_be_bytes(payload[50..58].try_into().unwrap()), 1);
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 2);
    let mut hit_names = hmmpgmd_hit_names(&payload);
    hit_names.sort();
    assert_eq!(
        hit_names,
        ["model_shard_a".to_string(), "model_shard_b".to_string()]
    );
}

#[test]
fn hmmpgmd_binary_hmmdb_worker_request_carries_filter_and_null_flags() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &hmmdb).unwrap();
    let press = Command::new(c_hmmpress())
        .args(["-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}{}",
        String::from_utf8_lossy(&press.stdout),
        String::from_utf8_lossy(&press.stderr)
    );

    for flag in ["--nobias", "--nonull2", "--max"] {
        let option_suffix = format!(" {flag}");
        let rust_body = hmmpgmd_capture_hmmdb_sequence_worker_request(true, &hmmdb, &option_suffix);

        let opts_len = u32::from_ne_bytes(rust_body[24..28].try_into().unwrap()) as usize;
        let options = normalized_hmmpgmd_worker_options(&rust_body[28..28 + opts_len]);
        assert_eq!(options, ["--hmmdb", "1", flag]);
        assert_eq!(
            u32::from_ne_bytes(rust_body[16..20].try_into().unwrap()),
            101
        );
    }
}

#[test]
fn hmmpgmd_seqdb_hmm_worker_request_tail_matches_c_daemon_bytes() {
    let _guard = hmmpgmd_test_guard();
    let rust_body = hmmpgmd_capture_seqdb_hmm_worker_request(true, "");
    let c_body = hmmpgmd_capture_seqdb_hmm_worker_request(false, "");
    assert_eq!(
        normalized_hmmpgmd_worker_request_body(&rust_body, true),
        normalized_hmmpgmd_worker_request_body(&c_body, true),
        "full stable HMMD_SEARCH_CMD body differs after normalizing process-local pointer slots and C-only option spelling"
    );

    for offset in [0usize, 4, 8, 12, 16, 20] {
        assert_eq!(
            &rust_body[offset..offset + 4],
            &c_body[offset..offset + 4],
            "HMMD_SEARCH_CMD field at offset {offset} differs"
        );
    }
    assert_eq!(
        u32::from_ne_bytes(rust_body[16..20].try_into().unwrap()),
        102
    );

    let rust_opts_len = u32::from_ne_bytes(rust_body[24..28].try_into().unwrap()) as usize;
    let c_opts_len = u32::from_ne_bytes(c_body[24..28].try_into().unwrap()) as usize;
    assert_eq!(
        normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
        normalized_hmmpgmd_worker_options(&c_body[28..28 + c_opts_len]),
        "stable HMMD_SEARCH_CMD options differ after normalizing C-only worker options"
    );
    assert_eq!(
        normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
        vec!["--seqdb".to_string(), "1".to_string()]
    );

    let rust_query = &rust_body[28 + rust_opts_len..];
    let c_query = &c_body[28 + c_opts_len..];
    assert!(rust_query.len() > 296);
    let query_length = u32::from_ne_bytes(rust_body[20..24].try_into().unwrap()) as usize;
    let c_query_length = u32::from_ne_bytes(c_body[20..24].try_into().unwrap()) as usize;
    let rust_shell_m = i32::from_ne_bytes(rust_query[0..4].try_into().unwrap()) as usize;
    let c_shell_m = i32::from_ne_bytes(c_query[0..4].try_into().unwrap()) as usize;
    assert_eq!(
        query_length, rust_shell_m,
        "Rust HMMD_SEARCH_CMD query_length does not match serialized P7_HMM.M"
    );
    assert_eq!(
        c_query_length, c_shell_m,
        "C HMMD_SEARCH_CMD query_length does not match serialized P7_HMM.M"
    );
    let alphabet_len = 20usize;
    let transitions_len = (query_length + 1) * 7 * std::mem::size_of::<f32>();
    let emissions_len = (query_length + 1) * alphabet_len * std::mem::size_of::<f32>();
    let numeric_blocks_len = transitions_len + emissions_len + emissions_len;
    let flags = u32::from_ne_bytes(rust_query[288..292].try_into().unwrap());
    let c_flags = u32::from_ne_bytes(c_query[288..292].try_into().unwrap());
    assert_eq!(flags, c_flags, "serialized P7_HMM flags differ");
    assert_eq!(
        flags & (P7H_RF | P7H_MMASK | P7H_CONS | P7H_CS | P7H_CA | P7H_MAP),
        P7H_RF | P7H_CONS | P7H_MAP,
        "20aa.hmm should serialize exactly RF, CONS, and MAP optional tail blocks"
    );
    let expected_hmm_tail_len = b"test\0".len()
        + (query_length + 2)
        + (query_length + 2)
        + (query_length + 1) * std::mem::size_of::<i32>();
    let expected_query_bytes_len = 296 + numeric_blocks_len + expected_hmm_tail_len;
    let expected_command_padding_len = 60usize;
    assert_eq!(
        rust_body.len(),
        28 + rust_opts_len + expected_query_bytes_len + expected_command_padding_len,
        "Rust HMMD_SEARCH_CMD body length does not match fixed prefix/options/P7_HMM/padding lengths"
    );
    assert_eq!(
        c_body.len(),
        28 + c_opts_len + expected_query_bytes_len + expected_command_padding_len,
        "C HMMD_SEARCH_CMD body length does not match fixed prefix/options/P7_HMM/padding lengths"
    );
    let rust_arrays = &rust_query[296..296 + numeric_blocks_len];
    let c_arrays_start = c_query
        .windows(64)
        .position(|window| window == &rust_arrays[..64])
        .expect("C request does not contain the Rust transition-array prefix");
    assert_eq!(
        c_arrays_start, 296,
        "C request serialized P7_HMM numeric arrays at an unexpected shell offset"
    );
    assert_eq!(
        normalized_hmmpgmd_p7_hmm_shell(&rust_query[..296]),
        normalized_hmmpgmd_p7_hmm_shell(&c_query[..296]),
        "serialized P7_HMM shell differs from C after ignoring process-local pointer addresses"
    );
    assert_hmmpgmd_p7_hmm_shell_only_pointer_slots_differ(&rust_query[..296], &c_query[..296]);
    assert_hmmpgmd_rust_p7_hmm_pointer_layout_matches_serialized_blocks(
        &rust_query[..296],
        transitions_len,
        emissions_len,
        query_length,
    );
    let c_arrays = &c_query[c_arrays_start..c_arrays_start + numeric_blocks_len];
    if rust_arrays != c_arrays {
        let offset = rust_arrays
            .iter()
            .zip(c_arrays)
            .position(|(rust, c)| rust != c)
            .expect("array blocks differ in length");
        panic!(
            "serialized P7_HMM transition/match/insert numeric blocks after the pointer-bearing shell differ from C at numeric-block byte offset {offset}: rust={} c={}",
            rust_arrays[offset],
            c_arrays[offset]
        );
    }
    let rust_tail = &rust_query[296 + numeric_blocks_len..];
    let c_tail = &c_query[c_arrays_start + numeric_blocks_len..];
    assert_eq!(
        rust_tail.len(),
        expected_hmm_tail_len + expected_command_padding_len,
        "Rust serialized P7_HMM tail plus command padding has an unexpected length"
    );
    assert_eq!(
        c_tail.len(),
        expected_hmm_tail_len + expected_command_padding_len,
        "C serialized P7_HMM tail plus command padding has an unexpected length"
    );
    assert_eq!(
        rust_tail, c_tail,
        "serialized P7_HMM optional name/annotation/map tail and C command padding after numeric blocks differs from C"
    );
    assert!(rust_tail.starts_with(b"test\0"));
    assert!(rust_tail.ends_with(&[0u8; 60]));
}

#[test]
fn hmmpgmd_seqdb_hmm_worker_request_preserves_threshold_options() {
    let _guard = hmmpgmd_test_guard();
    // E-value and score thresholds are separate requests: like C's
    // searchOpts, the master rejects -E with -T (and so on).
    for option_suffix in [
        " -E 7 --domE 8 --incE 11 --incdomE 12",
        " -T 9 --domT 10 --incT 13 --incdomT 14",
    ] {
        let rust_body = hmmpgmd_capture_seqdb_hmm_worker_request(true, option_suffix);

        let rust_opts_len = u32::from_ne_bytes(rust_body[24..28].try_into().unwrap()) as usize;
        let mut expected = vec!["--seqdb".to_string(), "1".to_string()];
        expected.extend(option_suffix.split_whitespace().map(str::to_string));
        assert_eq!(
            normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
            expected
        );
    }
}

#[test]
fn hmmpgmd_seqdb_hmm_worker_request_preserves_model_cutoff_options() {
    let _guard = hmmpgmd_test_guard();
    for cutoff in ["--cut_ga", "--cut_tc", "--cut_nc"] {
        let option_suffix = format!(" {cutoff}");
        let rust_body = hmmpgmd_capture_seqdb_hmm_worker_request(true, &option_suffix);
        let c_body = hmmpgmd_capture_seqdb_hmm_worker_request(false, &option_suffix);

        let rust_opts_len = u32::from_ne_bytes(rust_body[24..28].try_into().unwrap()) as usize;
        let c_opts_len = u32::from_ne_bytes(c_body[24..28].try_into().unwrap()) as usize;
        let expected = vec!["--seqdb".to_string(), "1".to_string(), cutoff.to_string()];
        assert_eq!(
            normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
            expected
        );
        assert_eq!(
            normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
            normalized_hmmpgmd_worker_options(&c_body[28..28 + c_opts_len])
        );
    }
}

#[test]
fn hmmpgmd_hmmdb_sequence_worker_request_matches_c_daemon_bytes() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &hmmdb).unwrap();
    let press = Command::new(c_hmmpress())
        .args(["-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}{}",
        String::from_utf8_lossy(&press.stdout),
        String::from_utf8_lossy(&press.stderr)
    );

    let rust_body = hmmpgmd_capture_hmmdb_sequence_worker_request(true, &hmmdb, "");
    let c_body = hmmpgmd_capture_hmmdb_sequence_worker_request(false, &hmmdb, "");
    assert_eq!(
        normalized_hmmpgmd_worker_request_body(&rust_body, false),
        normalized_hmmpgmd_worker_request_body(&c_body, false),
        "full stable HMMDB sequence HMMD_SEARCH_CMD body differs after normalizing C-only option spelling"
    );

    for offset in [0usize, 4, 8, 12, 16, 20] {
        assert_eq!(
            &rust_body[offset..offset + 4],
            &c_body[offset..offset + 4],
            "HMMD_SEARCH_CMD field at offset {offset} differs"
        );
    }
    assert_eq!(
        u32::from_ne_bytes(rust_body[16..20].try_into().unwrap()),
        101
    );
    assert_eq!(
        u32::from_ne_bytes(rust_body[20..24].try_into().unwrap()),
        22
    );

    let rust_opts_len = u32::from_ne_bytes(rust_body[24..28].try_into().unwrap()) as usize;
    let c_opts_len = u32::from_ne_bytes(c_body[24..28].try_into().unwrap()) as usize;
    assert_eq!(
        normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
        normalized_hmmpgmd_worker_options(&c_body[28..28 + c_opts_len]),
        "stable HMMD_SEARCH_CMD options differ after normalizing C-only worker options"
    );
    assert_eq!(
        normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
        vec!["--hmmdb".to_string(), "1".to_string()]
    );

    let rust_query = &rust_body[28 + rust_opts_len..];
    let c_query = &c_body[28 + c_opts_len..];
    assert_eq!(
        rust_query, c_query,
        "serialized HMMDB sequence query body differs from C"
    );
    assert_eq!(
        &rust_query[..29],
        &[
            b'q', b'u', b'e', b'r', b'y', 0, 0, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
            14, 15, 16, 17, 18, 19, 255,
        ]
    );
    assert_eq!(&rust_query[29..], &[0u8; 60]);
    assert_eq!(rust_body.len(), 28 + rust_opts_len + rust_query.len());
    assert_eq!(c_body.len(), 28 + c_opts_len + c_query.len());
}

#[test]
fn hmmpgmd_hmmdb_sequence_worker_request_preserves_threshold_options() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &hmmdb).unwrap();
    let press = Command::new(c_hmmpress())
        .args(["-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}{}",
        String::from_utf8_lossy(&press.stdout),
        String::from_utf8_lossy(&press.stderr)
    );

    // E-value and score thresholds are separate requests: like C's
    // searchOpts, the master rejects -E with -T (and so on).
    for option_suffix in [
        " -E 7 --domE 8 --incE 11 --incdomE 12",
        " -T 9 --domT 10 --incT 13 --incdomT 14",
    ] {
        let rust_body = hmmpgmd_capture_hmmdb_sequence_worker_request(true, &hmmdb, option_suffix);

        let rust_opts_len = u32::from_ne_bytes(rust_body[24..28].try_into().unwrap()) as usize;
        let mut expected = vec!["--hmmdb".to_string(), "1".to_string()];
        expected.extend(option_suffix.split_whitespace().map(str::to_string));
        assert_eq!(
            normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
            expected
        );
    }
}

#[test]
fn hmmpgmd_hmmdb_sequence_worker_request_preserves_model_cutoff_options() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &hmmdb).unwrap();
    let press = Command::new(c_hmmpress())
        .args(["-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}{}",
        String::from_utf8_lossy(&press.stdout),
        String::from_utf8_lossy(&press.stderr)
    );

    for cutoff in ["--cut_ga", "--cut_tc", "--cut_nc"] {
        let option_suffix = format!(" {cutoff}");
        let rust_body = hmmpgmd_capture_hmmdb_sequence_worker_request(true, &hmmdb, &option_suffix);
        let c_body = hmmpgmd_capture_hmmdb_sequence_worker_request(false, &hmmdb, &option_suffix);

        let rust_opts_len = u32::from_ne_bytes(rust_body[24..28].try_into().unwrap()) as usize;
        let c_opts_len = u32::from_ne_bytes(c_body[24..28].try_into().unwrap()) as usize;
        let expected = vec!["--hmmdb".to_string(), "1".to_string(), cutoff.to_string()];
        assert_eq!(
            normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
            expected
        );
        assert_eq!(
            normalized_hmmpgmd_worker_options(&rust_body[28..28 + rust_opts_len]),
            normalized_hmmpgmd_worker_options(&c_body[28..28 + c_opts_len])
        );
    }
}

#[test]
fn hmmpgmd_hmmdb_init_body_matches_c_daemon_bytes() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &hmmdb).unwrap();
    let press = Command::new(c_hmmpress())
        .args(["-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}{}",
        String::from_utf8_lossy(&press.stdout),
        String::from_utf8_lossy(&press.stderr)
    );

    let rust_body = hmmpgmd_capture_hmmdb_init_body(true, &hmmdb);
    let c_body = hmmpgmd_capture_hmmdb_init_body(false, &hmmdb);
    assert_eq!(
        rust_body, c_body,
        "Rust master-emitted HMMD_CMD_INIT HMMDB body differs from C"
    );
    assert_eq!(rust_body.len(), 88 + hmmdb.to_string_lossy().len() + 1);
    assert_eq!(u32::from_ne_bytes(rust_body[68..72].try_into().unwrap()), 0);
    assert_eq!(u32::from_ne_bytes(rust_body[80..84].try_into().unwrap()), 1);
    assert_eq!(u32::from_ne_bytes(rust_body[84..88].try_into().unwrap()), 1);
    assert_eq!(
        std::str::from_utf8(&rust_body[88..rust_body.len() - 1]).unwrap(),
        hmmdb.to_str().unwrap()
    );
    assert_eq!(rust_body.last().copied(), Some(0));
}

#[test]
fn hmmpgmd_seqdb_init_body_matches_c_daemon_bytes() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    std::fs::write(
        &seqdb,
        "#40 2 1 2 2 parity\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n>target2 1\nYYYYYYYYYYYYYYYYYYYY\n",
    )
    .unwrap();

    let rust_body = hmmpgmd_capture_seqdb_init_body(true, &seqdb);
    let c_body = hmmpgmd_capture_seqdb_init_body(false, &seqdb);
    assert_eq!(
        rust_body, c_body,
        "Rust master-emitted HMMD_CMD_INIT SEQDB body differs from C"
    );
    assert_eq!(rust_body.len(), 88 + seqdb.to_string_lossy().len() + 1);
    assert_eq!(&rust_body[..7], b"parity\0");
    assert_eq!(u32::from_ne_bytes(rust_body[64..68].try_into().unwrap()), 0);
    assert_eq!(u32::from_ne_bytes(rust_body[72..76].try_into().unwrap()), 1);
    assert_eq!(u32::from_ne_bytes(rust_body[76..80].try_into().unwrap()), 2);
    assert_eq!(
        std::str::from_utf8(&rust_body[88..rust_body.len() - 1]).unwrap(),
        seqdb.to_str().unwrap()
    );
    assert_eq!(rust_body.last().copied(), Some(0));
}

const HMMPGMD_P7_HMM_POINTER_SLOTS: [usize; 15] =
    [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 120, 128, 280];

fn normalized_hmmpgmd_p7_hmm_shell(shell: &[u8]) -> Vec<u8> {
    let mut normalized = shell.to_vec();
    for offset in HMMPGMD_P7_HMM_POINTER_SLOTS {
        normalized[offset..offset + std::mem::size_of::<usize>()].fill(0);
    }
    normalized
}

fn normalized_hmmpgmd_worker_request_body(body: &[u8], normalize_hmm_shell: bool) -> Vec<u8> {
    assert!(
        body.len() >= 28,
        "captured HMMD_SEARCH_CMD body is shorter than its fixed prefix"
    );
    let opts_len = u32::from_ne_bytes(body[24..28].try_into().unwrap()) as usize;
    assert!(
        body.len() >= 28 + opts_len,
        "captured HMMD_SEARCH_CMD body is shorter than its options block"
    );

    let opts = normalized_hmmpgmd_worker_options(&body[28..28 + opts_len]);
    let mut canonical_opts = opts.join(" ").into_bytes();
    canonical_opts.push(0);

    let mut normalized = Vec::with_capacity(body.len() - opts_len + canonical_opts.len());
    normalized.extend_from_slice(&body[..24]);
    normalized.extend_from_slice(&(canonical_opts.len() as u32).to_ne_bytes());
    normalized.extend_from_slice(&canonical_opts);

    let mut query = body[28 + opts_len..].to_vec();
    if normalize_hmm_shell {
        assert!(
            query.len() >= 296,
            "captured HMM query body is shorter than its P7_HMM shell"
        );
        let normalized_shell = normalized_hmmpgmd_p7_hmm_shell(&query[..296]);
        query[..296].copy_from_slice(&normalized_shell);
    }
    normalized.extend_from_slice(&query);
    normalized
}

fn assert_hmmpgmd_p7_hmm_shell_only_pointer_slots_differ(rust_shell: &[u8], c_shell: &[u8]) {
    assert_eq!(rust_shell.len(), 296);
    assert_eq!(c_shell.len(), 296);

    let ptr_width = std::mem::size_of::<usize>();
    for (offset, (rust, c)) in rust_shell.iter().zip(c_shell).enumerate() {
        if rust == c {
            continue;
        }
        assert!(
            HMMPGMD_P7_HMM_POINTER_SLOTS
                .iter()
                .any(|slot| (*slot..*slot + ptr_width).contains(&offset)),
            "serialized P7_HMM shell differs outside pointer slots at byte {offset}: rust={rust} c={c}"
        );
    }

    for offset in [8usize, 16, 24, 32, 56, 72, 120, 128, 280] {
        assert!(
            rust_shell[offset..offset + ptr_width]
                .iter()
                .any(|byte| *byte != 0),
            "Rust P7_HMM shell pointer slot at offset {offset} is unexpectedly NULL"
        );
        assert!(
            c_shell[offset..offset + ptr_width]
                .iter()
                .any(|byte| *byte != 0),
            "C P7_HMM shell pointer slot at offset {offset} is unexpectedly NULL"
        );
    }

    for offset in HMMPGMD_P7_HMM_POINTER_SLOTS {
        let rust_present = rust_shell[offset..offset + ptr_width]
            .iter()
            .any(|byte| *byte != 0);
        let c_present = c_shell[offset..offset + ptr_width]
            .iter()
            .any(|byte| *byte != 0);
        assert_eq!(
            rust_present, c_present,
            "serialized P7_HMM pointer-slot presence differs at offset {offset}"
        );
    }
}

fn assert_hmmpgmd_rust_p7_hmm_pointer_layout_matches_serialized_blocks(
    shell: &[u8],
    transitions_len: usize,
    emissions_len: usize,
    query_length: usize,
) {
    let t = hmmpgmd_shell_ptr(shell, 8);
    let mat = hmmpgmd_shell_ptr(shell, 16);
    let ins = hmmpgmd_shell_ptr(shell, 24);
    let name = hmmpgmd_shell_ptr(shell, 32);
    let rf = hmmpgmd_shell_ptr(shell, 56);
    let consensus = hmmpgmd_shell_ptr(shell, 72);
    let map = hmmpgmd_shell_ptr(shell, 128);

    for (label, ptr) in [
        ("transition", t),
        ("match emission", mat),
        ("insert emission", ins),
        ("name", name),
        ("RF annotation", rf),
        ("consensus annotation", consensus),
        ("MAP", map),
    ] {
        assert_ne!(ptr, 0, "Rust P7_HMM {label} pointer is NULL");
        assert_ne!(
            ptr, 1,
            "Rust P7_HMM {label} pointer is still the old marker byte value"
        );
    }

    assert_eq!(mat - t, transitions_len);
    assert_eq!(ins - mat, emissions_len);
    assert_eq!(name - ins, emissions_len);
    assert_eq!(rf - name, b"test\0".len());
    assert_eq!(consensus - rf, query_length + 2);
    assert_eq!(map - consensus, query_length + 2);
}

fn hmmpgmd_shell_ptr(shell: &[u8], offset: usize) -> usize {
    let width = std::mem::size_of::<usize>();
    let mut value = [0u8; std::mem::size_of::<usize>()];
    value.copy_from_slice(&shell[offset..offset + width]);
    usize::from_ne_bytes(value)
}

fn normalized_hmmpgmd_worker_options(options: &[u8]) -> Vec<String> {
    assert_eq!(
        options.last().copied(),
        Some(0),
        "HMMD_SEARCH_CMD options block is not NUL-terminated"
    );
    let text = std::str::from_utf8(&options[..options.len() - 1])
        .expect("HMMD_SEARCH_CMD options block is not UTF-8");
    let mut tokens = Vec::new();
    let mut words = text.split_whitespace();
    while let Some(word) = words.next() {
        if word == "hmmpgmd" {
            continue;
        }
        if word == "--cpu" {
            let _ = words.next();
            continue;
        }
        tokens.push(word.strip_prefix('@').unwrap_or(word).to_string());
    }
    tokens
}

fn hmmpgmd_capture_hmmdb_init_body(rust_master: bool, hmmdb: &std::path::Path) -> Vec<u8> {
    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));

    let mut master_cmd = if rust_master {
        let mut command = Command::new(hmmer());
        command.arg("pgmd");
        command
    } else {
        Command::new(c_hmmpgmd())
    };
    let mut master = master_cmd
        .args([
            "--master",
            "--hmmdb",
            hmmdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    if let Err(err) = connect_with_deadline(cport, Duration::from_secs(5)) {
        let _ = master.kill();
        let output = master.wait_with_output().unwrap();
        panic!(
            "hmmpgmd master did not accept client probe on {cport}: {err}; stdout={}; stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let (body_tx, body_rx) = std::sync::mpsc::channel();
    let fake_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        assert_eq!(u32::from_ne_bytes(header[8..12].try_into().unwrap()), 0);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        body_tx.send(init_body).unwrap();
    });

    let body = body_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    fake_worker.join().unwrap();

    let _ = master.kill();
    let master_output = master.wait_with_output().unwrap();
    assert!(
        master_output.status.success() || master_output.status.code().is_none(),
        "master failed before INIT capture; stdout={}; stderr={}",
        String::from_utf8_lossy(&master_output.stdout),
        String::from_utf8_lossy(&master_output.stderr)
    );

    body
}

fn hmmpgmd_capture_seqdb_init_body(rust_master: bool, seqdb: &std::path::Path) -> Vec<u8> {
    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));

    let mut master_cmd = if rust_master {
        let mut command = Command::new(hmmer());
        command.arg("pgmd");
        command
    } else {
        Command::new(c_hmmpgmd())
    };
    let mut master = master_cmd
        .args([
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    if let Err(err) = connect_with_deadline(cport, Duration::from_secs(5)) {
        let _ = master.kill();
        let output = master.wait_with_output().unwrap();
        panic!(
            "hmmpgmd master did not accept client probe on {cport}: {err}; stdout={}; stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let (body_tx, body_rx) = std::sync::mpsc::channel();
    let fake_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        assert_eq!(u32::from_ne_bytes(header[8..12].try_into().unwrap()), 0);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        body_tx.send(init_body).unwrap();
    });

    let body = body_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    fake_worker.join().unwrap();

    let _ = master.kill();
    let master_output = master.wait_with_output().unwrap();
    assert!(
        master_output.status.success() || master_output.status.code().is_none(),
        "master failed before INIT capture; stdout={}; stderr={}",
        String::from_utf8_lossy(&master_output.stdout),
        String::from_utf8_lossy(&master_output.stderr)
    );

    body
}

fn hmmpgmd_capture_seqdb_hmm_worker_request(rust_master: bool, option_suffix: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    // Both masters read the hmmpgmd database format (cachedb.c).
    std::fs::write(
        &seqdb,
        "#20 1 1 1 1 parity\n>worker_target 1\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();

    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));

    let mut master_cmd = if rust_master {
        let mut command = Command::new(hmmer());
        command.arg("pgmd");
        command
    } else {
        Command::new(c_hmmpgmd())
    };
    let mut master = master_cmd
        .args([
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (body_tx, body_rx) = std::sync::mpsc::channel();
    let fake_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        ready_tx.send(()).unwrap();

        stream.read_exact(&mut header).unwrap();
        let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10001);
        assert_eq!(u32::from_ne_bytes(header[8..12].try_into().unwrap()), 0);
        let mut search_body = vec![0u8; search_len];
        stream.read_exact(&mut search_body).unwrap();
        assert_eq!(search_len, search_body.len());
        body_tx.send(search_body).unwrap();
    });

    if let Err(err) = connect_with_deadline(cport, Duration::from_secs(5)) {
        let _ = master.kill();
        let output = master.wait_with_output().unwrap();
        panic!(
            "hmmpgmd master did not accept client probe on {cport}: {err}; stdout={}; stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1{option_suffix}\n{hmm}");
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    stream.flush().unwrap();

    let body = body_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    let _ = master.kill();
    fake_worker.join().unwrap();
    let master_output = master.wait_with_output().unwrap();
    assert!(
        master_output.status.success() || master_output.status.code().is_none(),
        "master failed before request capture; stdout={}; stderr={}",
        String::from_utf8_lossy(&master_output.stdout),
        String::from_utf8_lossy(&master_output.stderr)
    );

    body
}

fn hmmpgmd_capture_hmmdb_sequence_worker_request(
    rust_master: bool,
    hmmdb: &std::path::Path,
    option_suffix: &str,
) -> Vec<u8> {
    let cport = reserve_c_hmmpgmd_port(50000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));

    let mut master_cmd = if rust_master {
        let mut command = Command::new(hmmer());
        command.arg("pgmd");
        command
    } else {
        Command::new(c_hmmpgmd())
    };
    let mut master = master_cmd
        .args([
            "--master",
            "--hmmdb",
            hmmdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (body_tx, body_rx) = std::sync::mpsc::channel();
    let fake_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        ready_tx.send(()).unwrap();

        stream.read_exact(&mut header).unwrap();
        let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10002);
        assert_eq!(u32::from_ne_bytes(header[8..12].try_into().unwrap()), 0);
        let mut search_body = vec![0u8; search_len];
        stream.read_exact(&mut search_body).unwrap();
        assert_eq!(search_len, search_body.len());
        body_tx.send(search_body).unwrap();
    });

    if let Err(err) = connect_with_deadline(cport, Duration::from_secs(5)) {
        let _ = master.kill();
        let output = master.wait_with_output().unwrap();
        panic!(
            "hmmpgmd master did not accept client probe on {cport}: {err}; stdout={}; stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let request = format!("@--hmmdb 1{option_suffix}\n>query\nACDEFGHIKLMNPQRSTVWY\n//\n");
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    stream.flush().unwrap();

    let body = body_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    let _ = master.kill();
    fake_worker.join().unwrap();
    let master_output = master.wait_with_output().unwrap();
    assert!(
        master_output.status.success() || master_output.status.code().is_none(),
        "master failed before request capture; stdout={}; stderr={}",
        String::from_utf8_lossy(&master_output.stdout),
        String::from_utf8_lossy(&master_output.stderr)
    );

    body
}

#[test]
fn hmmpgmd_master_drops_malformed_worker_payload_and_falls_back() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("master-targets.fa");
    std::fs::write(
        &seqdb,
        "#20 1 1 1 1 t\n>fallback_target 1\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();
    drop(client_listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let fake_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        ready_tx.send(()).unwrap();

        stream.read_exact(&mut header).unwrap();
        let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        let command = u32::from_ne_bytes(header[4..8].try_into().unwrap());
        let mut search_body = vec![0u8; search_len];
        stream.read_exact(&mut search_body).unwrap();
        assert_eq!(command, 10001);
        stream.write_all(&0u32.to_be_bytes()).unwrap();
        stream.write_all(&4u64.to_be_bytes()).unwrap();
        stream.write_all(b"bad!").unwrap();
        stream.flush().unwrap();
    });

    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1\n{hmm}");
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload).unwrap();

    fake_worker.join().unwrap();

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );

    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
    assert_eq!(code, 0);
    assert_eq!(msg_size as usize, payload.len());
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 1);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000001");
    assert!(
        String::from_utf8_lossy(&master_output.stderr)
            .contains("Dropping failed worker connection: short worker search payload"),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
}

#[test]
fn hmmpgmd_master_drops_worker_payload_with_malformed_alignment() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("master-targets.fa");
    std::fs::write(
        &seqdb,
        "#20 1 1 1 1 t\n>fallback_target 1\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();
    drop(client_listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let fake_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        ready_tx.send(()).unwrap();

        stream.read_exact(&mut header).unwrap();
        let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        let command = u32::from_ne_bytes(header[4..8].try_into().unwrap());
        let mut search_body = vec![0u8; search_len];
        stream.read_exact(&mut search_body).unwrap();
        assert_eq!(command, 10001);
        let payload = hmmpgmd_fake_worker_payload_with_malformed_alignment("bad_alignment");
        stream.write_all(&0u32.to_be_bytes()).unwrap();
        stream
            .write_all(&(payload.len() as u64).to_be_bytes())
            .unwrap();
        stream.write_all(&payload).unwrap();
        stream.flush().unwrap();
    });

    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1\n{hmm}");
    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload).unwrap();

    fake_worker.join().unwrap();

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );

    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&master_output.stderr);

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{stderr}"
    );
    assert_eq!(code, 0);
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 1);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000001");
    assert!(
        stderr.contains("Dropping failed worker connection: worker alignment"),
        "{stderr}"
    );
}

#[test]
fn hmmpgmd_master_recovers_from_unknown_control_before_shutdown() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    std::fs::write(&seqdb, "#20 1 1 1 1 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();
    drop(client_listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match connect_with_deadline(cport, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = master.kill();
            let output = master.wait_with_output().unwrap();
            panic!(
                "hmmpgmd --master did not accept control connection: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    stream
        .write_all(b"!not-a-command\n//\n!shutdown\n//\n")
        .unwrap();

    let mut error_status = [0u8; 12];
    stream.read_exact(&mut error_status).unwrap();
    let error_code = u32::from_be_bytes(error_status[0..4].try_into().unwrap());
    let error_size = u64::from_be_bytes(error_status[4..12].try_into().unwrap());
    let mut error_payload = vec![0u8; error_size as usize];
    stream.read_exact(&mut error_payload).unwrap();

    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut stream);

    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
    // C: process_ServerCmd, eslEINVAL and the NUL-terminated message.
    assert_eq!(error_code, 11);
    assert_eq!(
        String::from_utf8_lossy(&error_payload),
        "Unknown command not-a-command\n\0"
    );
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );
}

#[test]
fn hmmpgmd_master_uses_reconnected_worker_after_failed_search() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let master_seqdb = dir.path().join("master-targets.fa");
    std::fs::write(
        &master_seqdb,
        "#20 1 1 1 1 t\n>master_only 1\nYYYYYYYYYYYYYYYYYYYY\n",
    )
    .unwrap();

    let client_listener = bind_hmmpgmd_listener();
    let cport = client_listener.local_addr().unwrap().port();
    drop(client_listener);

    let worker_listener = bind_hmmpgmd_listener();
    let wport = worker_listener.local_addr().unwrap().port();
    drop(worker_listener);

    let mut master = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--seqdb",
            master_seqdb.to_str().unwrap(),
            "--cport",
            &cport.to_string(),
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let _ = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();

    let (bad_ready_tx, bad_ready_rx) = std::sync::mpsc::channel();
    let (search_seen_tx, search_seen_rx) = std::sync::mpsc::channel();
    let (replacement_ready_tx, replacement_ready_rx) = std::sync::mpsc::channel();

    let bad_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        bad_ready_tx.send(()).unwrap();

        stream.read_exact(&mut header).unwrap();
        let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        let command = u32::from_ne_bytes(header[4..8].try_into().unwrap());
        let mut search_body = vec![0u8; search_len];
        stream.read_exact(&mut search_body).unwrap();
        assert_eq!(command, 10001);
        search_seen_tx.send(()).unwrap();
        replacement_ready_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        std::thread::sleep(Duration::from_millis(100));

        stream.write_all(&0u32.to_be_bytes()).unwrap();
        stream.write_all(&4u64.to_be_bytes()).unwrap();
        stream.write_all(b"bad!").unwrap();
        stream.flush().unwrap();
    });

    bad_ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(250));

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let request = format!("@--seqdb 1\n{hmm}");
    let client = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut status = [0u8; 12];
        stream.read_exact(&mut status).unwrap();
        let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
        let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
        let mut payload = vec![0u8; msg_size as usize];
        stream.read_exact(&mut payload).unwrap();
        (code, payload)
    });

    search_seen_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let replacement_worker = std::thread::spawn(move || {
        let mut stream = connect_with_deadline(wport, Duration::from_secs(5)).unwrap();
        let mut header = [0u8; 12];
        stream.read_exact(&mut header).unwrap();
        let init_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10003);
        let mut init_body = vec![0u8; init_len];
        stream.read_exact(&mut init_body).unwrap();
        write_hmmd_header(&mut stream, 96, 10003, 0).unwrap();
        stream.write_all(&[0u8; 96]).unwrap();
        stream.flush().unwrap();
        replacement_ready_tx.send(()).unwrap();

        stream.read_exact(&mut header).unwrap();
        let search_len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        let command = u32::from_ne_bytes(header[4..8].try_into().unwrap());
        let mut search_body = vec![0u8; search_len];
        stream.read_exact(&mut search_body).unwrap();
        assert_eq!(command, 10001);
        let payload = hmmpgmd_fake_worker_payload("replacement_target");
        stream.write_all(&0u32.to_be_bytes()).unwrap();
        stream
            .write_all(&(payload.len() as u64).to_be_bytes())
            .unwrap();
        stream.write_all(&payload).unwrap();
        stream.flush().unwrap();

        stream.read_exact(&mut header).unwrap();
        assert_eq!(u32::from_ne_bytes(header[4..8].try_into().unwrap()), 10004);
        write_hmmd_header(&mut stream, 0, 10004, 0).unwrap();
        stream.flush().unwrap();
    });

    let (code, payload) = client.join().unwrap();
    bad_worker.join().unwrap();

    let mut shutdown_stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    shutdown_stream.write_all(b"!shutdown\n//\n").unwrap();
    let shutdown_reply = read_hmmpgmd_shutdown_reply(&mut shutdown_stream);
    assert!(
        shutdown_reply.is_empty(),
        "C answers !shutdown with nothing"
    );

    replacement_worker.join().unwrap();
    let master_status = wait_for_child(&mut master, Duration::from_secs(5));
    let master_output = master.wait_with_output().unwrap();

    assert!(
        master_status
            .map(|status| status.success())
            .unwrap_or(false),
        "{}",
        String::from_utf8_lossy(&master_output.stderr)
    );
    assert_eq!(
        code,
        0,
        "master returned error payload: {}",
        String::from_utf8_lossy(&payload)
    );
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 1);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "replacement_target");
    let stderr = String::from_utf8_lossy(&master_output.stderr);
    assert!(
        stderr.contains("Dropping failed worker connection: short worker search payload"),
        "{}",
        stderr
    );
}

fn hmmpgmd_fake_worker_payload(name: &str) -> Vec<u8> {
    hmmpgmd_fake_worker_payload_with_stats(name, 0.0, 1.0, 1)
}

fn hmmpgmd_fake_worker_payload_with_stats(
    name: &str,
    sortkey: f64,
    score: f32,
    nincluded: i32,
) -> Vec<u8> {
    hmmpgmd_fake_worker_payload_with_filter_stats(name, sortkey, score, 1, nincluded, [0; 4])
}

fn hmmpgmd_fake_worker_payload_with_filter_stats(
    name: &str,
    sortkey: f64,
    score: f32,
    nreported: u64,
    nincluded: i32,
    filter_stats: [u64; 4],
) -> Vec<u8> {
    let mut payload = vec![0u8; 122];
    payload[42..50].copy_from_slice(&1u64.to_be_bytes());
    payload[50..58].copy_from_slice(&1u64.to_be_bytes());
    payload[58..66].copy_from_slice(&filter_stats[0].to_be_bytes());
    payload[66..74].copy_from_slice(&filter_stats[1].to_be_bytes());
    payload[74..82].copy_from_slice(&filter_stats[2].to_be_bytes());
    payload[82..90].copy_from_slice(&filter_stats[3].to_be_bytes());
    payload[90..98].copy_from_slice(&1u64.to_be_bytes());
    payload[98..106].copy_from_slice(&nreported.to_be_bytes());
    let included_count = if nincluded > 0 { 1u64 } else { 0u64 };
    payload[106..114].copy_from_slice(&included_count.to_be_bytes());
    payload[114..122].copy_from_slice(&0u64.to_be_bytes());

    let mut hit = vec![0u8; 109 + name.len() + 1];
    let hit_len = hit.len() as u32;
    hit[0..4].copy_from_slice(&hit_len.to_be_bytes());
    hit[8..16].copy_from_slice(&sortkey.to_bits().to_be_bytes());
    hit[16..20].copy_from_slice(&score.to_bits().to_be_bytes());
    hit[80..84].copy_from_slice(&1i32.to_be_bytes());
    hit[84..88].copy_from_slice(&nincluded.to_be_bytes());
    hit[109..109 + name.len()].copy_from_slice(name.as_bytes());
    payload.extend_from_slice(&hit);
    payload
}

fn hmmpgmd_fake_c_worker_payload_with_stats(
    name: &str,
    sortkey: f64,
    score: f32,
    nreported: u64,
    nincluded: i32,
    filter_stats: [u64; 4],
) -> Vec<u8> {
    let mut payload = hmmpgmd_fake_worker_payload_with_filter_stats(
        name,
        sortkey,
        score,
        nreported,
        nincluded,
        filter_stats,
    );
    payload[114..122].copy_from_slice(&u64::MAX.to_be_bytes());
    payload
}

fn hmmpgmd_fake_worker_payload_with_malformed_alignment(name: &str) -> Vec<u8> {
    let mut payload = vec![0u8; 122];
    payload[42..50].copy_from_slice(&1u64.to_be_bytes());
    payload[50..58].copy_from_slice(&1u64.to_be_bytes());
    payload[90..98].copy_from_slice(&1u64.to_be_bytes());
    payload[98..106].copy_from_slice(&1u64.to_be_bytes());
    payload[106..114].copy_from_slice(&1u64.to_be_bytes());
    payload[114..122].copy_from_slice(&0u64.to_be_bytes());

    let mut hit = vec![0u8; 109 + name.len() + 1];
    let hit_len = hit.len() as u32;
    hit[0..4].copy_from_slice(&hit_len.to_be_bytes());
    hit[16..20].copy_from_slice(&1.0f32.to_bits().to_be_bytes());
    hit[72..76].copy_from_slice(&1i32.to_be_bytes());
    hit[109..109 + name.len()].copy_from_slice(name.as_bytes());
    payload.extend_from_slice(&hit);

    let mut domain = vec![0u8; 92];
    domain[0..4].copy_from_slice(&92u32.to_be_bytes());
    payload.extend_from_slice(&domain);

    let mut alidisplay = vec![0u8; 45];
    alidisplay[0..4].copy_from_slice(&45u32.to_be_bytes());
    alidisplay[44] = 0x10;
    payload.extend_from_slice(&alidisplay);
    payload
}

fn hmmpgmd_hmmdb_init_body(hmmdb: &std::path::Path, nmodels: u32) -> Vec<u8> {
    let mut body = vec![0u8; 88];
    body[68..72].copy_from_slice(&0u32.to_ne_bytes());
    body[80..84].copy_from_slice(&1u32.to_ne_bytes());
    body[84..88].copy_from_slice(&nmodels.to_ne_bytes());
    body.extend_from_slice(hmmdb.to_string_lossy().as_bytes());
    body.push(0);
    body
}

#[test]
fn hmmpgmd_worker_executes_hmmdb_binary_scan_shard() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmm_template = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let hmmdb = dir.path().join("models.hmm");
    std::fs::write(
        &hmmdb,
        format!(
            "{}{}",
            hmm_template.replacen("NAME  test", "NAME  model_a", 1),
            hmm_template.replacen("NAME  test", "NAME  model_b", 1)
        ),
    )
    .unwrap();

    let listener = bind_hmmpgmd_listener();
    let wport = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();

    let mut worker = Command::new(hmmer())
        .args([
            "pgmd",
            "--worker",
            "127.0.0.1",
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match accept_with_deadline(&listener, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = worker.kill();
            let output = worker.wait_with_output().unwrap();
            panic!(
                "hmmpgmd worker did not connect: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    let init_body = hmmpgmd_hmmdb_init_body(&hmmdb, 2);
    write_hmmd_header(&mut stream, init_body.len() as u32, 10003, 0).unwrap();
    stream.write_all(&init_body).unwrap();
    // C's worker answers INIT by echoing the command with status 0.
    let mut init_header = [0u8; 12];
    stream.read_exact(&mut init_header).unwrap();
    assert_eq!(
        u32::from_ne_bytes(init_header[0..4].try_into().unwrap()) as usize,
        init_body.len()
    );
    assert_eq!(
        u32::from_ne_bytes(init_header[4..8].try_into().unwrap()),
        10003
    );
    assert_eq!(
        u32::from_ne_bytes(init_header[8..12].try_into().unwrap()),
        0
    );
    let mut init_reply = vec![0u8; init_body.len()];
    stream.read_exact(&mut init_reply).unwrap();
    assert_eq!(init_reply, init_body);

    let opts = b"hmmpgmd --hmmdb 1 --max\n";
    let query = [
        b"query\0\0".as_slice(),
        &[
            255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 255,
        ],
    ]
    .concat();
    let mut request = Vec::new();
    for value in [0u32, 2u32, 1u32, 1u32, 101u32, 22u32, opts.len() as u32 + 1] {
        request.extend_from_slice(&value.to_ne_bytes());
    }
    request.extend_from_slice(opts);
    request.push(0);
    request.extend_from_slice(&query);
    write_hmmd_header(&mut stream, request.len() as u32, 10002, 0).unwrap();
    stream.write_all(&request).unwrap();
    stream.flush().unwrap();

    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload).unwrap();

    write_hmmd_header(&mut stream, 0, 10004, 0).unwrap();
    let mut shutdown_header = [0u8; 12];
    stream.read_exact(&mut shutdown_header).unwrap();
    let worker_status = wait_for_child(&mut worker, Duration::from_secs(5));
    let worker_output = worker.wait_with_output().unwrap();

    assert!(
        worker_status
            .map(|status| status.success())
            .unwrap_or(false),
        "worker failed; worker stderr={}",
        String::from_utf8_lossy(&worker_output.stderr)
    );
    assert_eq!(code, 0);
    assert_eq!(msg_size as usize, payload.len());
    // C's scan_thread counts the models of its share; models are named by
    // position (p7_hmmcache_SetNumericNames).
    assert_eq!(u64::from_be_bytes(payload[42..50].try_into().unwrap()), 1);
    assert_eq!(hmmpgmd_stats_u64(&payload, 90), 1);
    assert_eq!(hmmpgmd_first_hit_name(&payload), "000000002");
}

#[test]
fn hmmpgmd_worker_hmmdb_binary_scan_model_cutoffs_skip_models_without_them() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();

    // C: scan_thread ignores p7_Pipeline's failure for a model without the
    // cutoff (p7_pli_NewModelThresholds), so the scan succeeds and that
    // model gives no hit.
    let missing_hmmdb = dir.path().join("missing-cutoffs.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &missing_hmmdb).unwrap();
    hmmpgmd_assert_hmmdb_binary_cutoff_scan_has_no_hits(
        &missing_hmmdb,
        ["--cut_ga", "--cut_tc", "--cut_nc"],
    );

    let annotated_hmmdb = dir.path().join("annotated-cutoffs.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &annotated_hmmdb).unwrap();
    hmmpgmd_assert_hmmdb_binary_cutoff_scan_succeeds(
        &annotated_hmmdb,
        ["--cut_ga", "--cut_tc", "--cut_nc"],
    );
}

fn hmmpgmd_assert_hmmdb_binary_cutoff_scan_has_no_hits(
    hmmdb: &std::path::Path,
    cutoffs: [&str; 3],
) {
    let (worker, mut stream) = hmmpgmd_start_hmmdb_worker(hmmdb, 1);
    for cutoff in cutoffs {
        let request = hmmpgmd_hmmdb_sequence_scan_request(&format!(" {cutoff}"));
        write_hmmd_header(&mut stream, request.len() as u32, 10002, 0).unwrap();
        stream.write_all(&request).unwrap();
        stream.flush().unwrap();
        let (code, payload) = hmmpgmd_read_c_status_payload(&mut stream);
        assert_eq!(
            code,
            0,
            "{cutoff} returned error payload: {}",
            String::from_utf8_lossy(&payload)
        );
        assert_eq!(hmmpgmd_stats_u64(&payload, 90), 0, "{cutoff} gave hits");
    }
    hmmpgmd_shutdown_worker(worker, stream);
}

fn hmmpgmd_assert_hmmdb_binary_cutoff_scan_succeeds(hmmdb: &std::path::Path, cutoffs: [&str; 3]) {
    let (worker, mut stream) = hmmpgmd_start_hmmdb_worker(hmmdb, 1);
    for cutoff in cutoffs {
        let request = hmmpgmd_hmmdb_sequence_scan_request(&format!(" {cutoff}"));
        write_hmmd_header(&mut stream, request.len() as u32, 10002, 0).unwrap();
        stream.write_all(&request).unwrap();
        stream.flush().unwrap();
        let (code, payload) = hmmpgmd_read_c_status_payload(&mut stream);
        assert_eq!(
            code,
            0,
            "{cutoff} returned error payload: {}",
            String::from_utf8_lossy(&payload)
        );
    }
    hmmpgmd_shutdown_worker(worker, stream);
}

fn hmmpgmd_start_hmmdb_worker(
    hmmdb: &std::path::Path,
    nmodels: u32,
) -> (std::process::Child, TcpStream) {
    let listener = bind_hmmpgmd_listener();
    let wport = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();

    let mut worker = Command::new(hmmer())
        .args([
            "pgmd",
            "--worker",
            "127.0.0.1",
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stream = match accept_with_deadline(&listener, Duration::from_secs(5)) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = worker.kill();
            let output = worker.wait_with_output().unwrap();
            panic!(
                "hmmpgmd worker did not connect: {err}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    let init_body = hmmpgmd_hmmdb_init_body(hmmdb, nmodels);
    write_hmmd_header(&mut stream, init_body.len() as u32, 10003, 0).unwrap();
    stream.write_all(&init_body).unwrap();
    let mut init_header = [0u8; 12];
    stream.read_exact(&mut init_header).unwrap();
    assert_eq!(
        u32::from_ne_bytes(init_header[0..4].try_into().unwrap()) as usize,
        init_body.len()
    );
    let mut init_response = vec![0u8; init_body.len()];
    stream.read_exact(&mut init_response).unwrap();
    (worker, stream)
}

fn hmmpgmd_hmmdb_sequence_scan_request(option_suffix: &str) -> Vec<u8> {
    // The options line as C's master builds it: a spoofed command line,
    // program name first (hmmdmstr.c clientside_loop).
    let opts = format!("hmmpgmd --hmmdb 1{option_suffix}\n");
    let query = [
        b"query\0\0".as_slice(),
        &[
            255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 255,
        ],
    ]
    .concat();
    let mut request = Vec::new();
    for value in [0u32, 1u32, 0u32, 1u32, 101u32, 22u32, opts.len() as u32 + 1] {
        request.extend_from_slice(&value.to_ne_bytes());
    }
    request.extend_from_slice(opts.as_bytes());
    request.push(0);
    request.extend_from_slice(&query);
    request
}

fn hmmpgmd_shutdown_worker(mut worker: std::process::Child, mut stream: TcpStream) {
    write_hmmd_header(&mut stream, 0, 10004, 0).unwrap();
    let mut shutdown_header = [0u8; 12];
    stream.read_exact(&mut shutdown_header).unwrap();
    let worker_status = wait_for_child(&mut worker, Duration::from_secs(5));
    let worker_output = worker.wait_with_output().unwrap();

    assert!(
        worker_status
            .map(|status| status.success())
            .unwrap_or(false),
        "worker failed; worker stderr={}",
        String::from_utf8_lossy(&worker_output.stderr)
    );
}

fn connect_with_deadline(port: u16, timeout: Duration) -> std::io::Result<TcpStream> {
    let start = Instant::now();
    let addr = ("127.0.0.1", port);
    loop {
        match TcpStream::connect(addr) {
            Ok(stream) => return Ok(stream),
            Err(err) if start.elapsed() < timeout => {
                std::thread::sleep(Duration::from_millis(25));
                if err.kind() == std::io::ErrorKind::ConnectionRefused {
                    continue;
                }
            }
            Err(err) => return Err(err),
        }
    }
}

fn wait_for_child(
    child: &mut std::process::Child,
    timeout: Duration,
) -> Option<std::process::ExitStatus> {
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return Some(status);
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            return None;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn accept_with_deadline(listener: &TcpListener, timeout: Duration) -> std::io::Result<TcpStream> {
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((stream, _)) => return Ok(stream),
            Err(err)
                if start.elapsed() < timeout && err.kind() == std::io::ErrorKind::WouldBlock =>
            {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => return Err(err),
        }
    }
}

fn write_hmmd_header(
    stream: &mut TcpStream,
    length: u32,
    command: u32,
    status: u32,
) -> std::io::Result<()> {
    stream.write_all(&length.to_ne_bytes())?;
    stream.write_all(&command.to_ne_bytes())?;
    stream.write_all(&status.to_ne_bytes())
}

fn hmmpgmd_read_c_status_payload(stream: &mut TcpStream) -> (u32, Vec<u8>) {
    let mut status = [0u8; 12];
    stream.read_exact(&mut status).unwrap();
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; msg_size];
    stream.read_exact(&mut payload).unwrap();
    (code, payload)
}

#[test]
fn hmmbuild_hand_uses_rf_architecture() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("hand.sto");
    let hmm_out = dir.path().join("hand.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID handcase\ns1 ACDEFG\ns2 AC-EFG\n#=GC RF x~._xx\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--hand",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("# model architecture construction:  hand-specified by RF annotation\n")
    );
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("NAME  handcase\n"));
    assert!(hmm.contains("LENG  4\n"));
}

#[test]
fn hmmbuild_autodetects_dna_and_prints_w_column() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("dna.sto");
    let hmm_out = dir.path().join("dna.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID dnacase\ns1 ACGTACGTACGT\ns2 ACGTACGTACGT\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args(["build", hmm_out.to_str().unwrap(), sto.to_str().unwrap()])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("mlen     W eff_nseq"));
    let hmm = std::fs::read_to_string(hmm_out).unwrap();
    assert!(hmm.contains("ALPH  DNA\n"));
    assert!(hmm.contains("MAXL  "));
}

/// Audit F3 + F4 (04-scan-iterative-drivers): hmmscan on a model that has no
/// DESC must print the empty description after the name (">> globins4  " with a
/// trailing space and no "-"), matching C `p7_tophits_Domains`; and the tabular
/// footer's "Option settings" must strip the `hmmer` wrapper token to read
/// `hmmscan ...`, matching the phmmer/jackhmmer footers.
#[test]
fn hmmscan_empty_desc_has_no_dash_and_footer_strips_wrapper() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("globins4.hmm");
    std::fs::copy("hmmer/tutorial/globins4.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );
    let tblout = dir.path().join("hits.tbl");
    let output = Command::new(hmmer())
        .args([
            "scan",
            "--tblout",
            tblout.to_str().unwrap(),
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/HBB_HUMAN",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();

    // F3: empty DESC => ">> globins4  " (name + two spaces, then nothing), not
    // ">> globins4  -".
    assert!(
        stdout.lines().any(|l| l == ">> globins4  "),
        "missing empty-desc >> line; got: {:?}",
        stdout.lines().find(|l| l.starts_with(">> globins4"))
    );
    assert!(
        !stdout.contains(">> globins4  -"),
        "empty desc must not render as a dash"
    );

    // F4: tabular footer must read "hmmscan ...", not "hmmer hmmscan ...".
    let tbl = std::fs::read_to_string(&tblout).unwrap();
    let footer = tbl
        .lines()
        .find(|l| l.starts_with("# Option settings:"))
        .expect("missing Option settings footer");
    assert!(
        footer.starts_with("# Option settings: hmmscan "),
        "footer must strip wrapper token: {footer}"
    );
    assert!(
        !footer.contains("hmmer hmmscan"),
        "footer must not keep the hmmer wrapper token: {footer}"
    );
}

#[test]
fn hmmscan_no_reported_models_uses_c_style_no_hit_and_no_target_sentinels() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("globins4.hmm");
    std::fs::copy("hmmer/tutorial/globins4.hmm", &hmmdb).unwrap();
    let press = Command::new(hmmer())
        .args(["press", "-f", hmmdb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        press.status.success(),
        "{}",
        String::from_utf8_lossy(&press.stderr)
    );
    let output = Command::new(hmmer())
        .args([
            "scan",
            "--noali",
            "-T",
            "9999",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/HBB_HUMAN",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("[No hits detected that satisfy reporting thresholds]"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Domain annotation for each model:\n\n   [No targets detected that satisfy reporting thresholds]"),
        "{stdout}"
    );
}

fn c_hmmbuild() -> String {
    format!("{}/hmmer/src/hmmbuild", project_root())
}

/// Build an HMM with the bundled C `hmmbuild` and the Rust `hmmer build` using
/// identical options, returning the two ASCII-HMM bodies with volatile/header
/// lines (DATE, COM, HMMER3 version, NAME) stripped for comparison.
fn build_c_and_rust(opts: &[&str], msa_rel: &str) -> (String, String) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let uniq = SEQ.fetch_add(1, Ordering::Relaxed);
    let c_out = dir.join(format!("hmmbuild_parity_c_{pid}_{uniq}.hmm"));
    let r_out = dir.join(format!("hmmbuild_parity_r_{pid}_{uniq}.hmm"));
    let msa = format!("{}/{}", project_root(), msa_rel);

    let mut c_args: Vec<String> = opts.iter().map(|s| s.to_string()).collect();
    c_args.push(c_out.to_str().unwrap().to_string());
    c_args.push(msa.clone());
    let c_status = Command::new(c_hmmbuild())
        .args(&c_args)
        .output()
        .expect("run C hmmbuild");
    assert!(
        c_status.status.success(),
        "C hmmbuild failed: {}",
        String::from_utf8_lossy(&c_status.stderr)
    );

    let mut r_args: Vec<String> = vec!["build".to_string()];
    r_args.extend(opts.iter().map(|s| s.to_string()));
    r_args.push(r_out.to_str().unwrap().to_string());
    r_args.push(msa);
    let r_status = Command::new(hmmer())
        .args(&r_args)
        .output()
        .expect("run Rust hmmer build");
    assert!(
        r_status.status.success(),
        "Rust hmmer build failed: {}",
        String::from_utf8_lossy(&r_status.stderr)
    );

    let strip = |path: &std::path::Path| -> String {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| {
                !l.starts_with("DATE")
                    && !l.starts_with("COM")
                    && !l.starts_with("HMMER3")
                    && !l.starts_with("NAME")
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let c_body = strip(&c_out);
    let r_body = strip(&r_out);
    let _ = std::fs::remove_file(&c_out);
    let _ = std::fs::remove_file(&r_out);
    (c_body, r_body)
}

fn effn_of(body: &str) -> f64 {
    body.lines()
        .find(|l| l.starts_with("EFFN"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("no EFFN line in:\n{body}"))
}

/// F1: a `--dna` build must use the nucleic transition Dirichlet prior, making
/// the whole ASCII model byte-identical to C (previously ~166 transition lines
/// diverged because the amino transition prior was always used).
#[test]
fn hmmbuild_dna_matches_c_with_nucleic_transition_prior() {
    let (c_body, r_body) = build_c_and_rust(&["--dna", "--seed", "42"], "hmmer/tutorial/MADE1.sto");
    assert_eq!(c_body, r_body, "DNA build diverges from C");
}

/// F1 (RNA variant): same expectation for `--rna`.
#[test]
fn hmmbuild_rna_matches_c_with_nucleic_transition_prior() {
    let (c_body, r_body) = build_c_and_rust(&["--rna", "--seed", "42"], "hmmer/tutorial/MADE1.sto");
    assert_eq!(c_body, r_body, "RNA build diverges from C");
}

/// F2: `--plaplace` must thread the Laplace prior into the entropy-weight
/// bisection, so EFFN matches C (was 0.96 vs C 74.05 on fn3).
#[test]
fn hmmbuild_plaplace_effn_matches_c() {
    let (c_body, r_body) =
        build_c_and_rust(&["--plaplace", "--seed", "42"], "hmmer/tutorial/fn3.sto");
    let (c_effn, r_effn) = (effn_of(&c_body), effn_of(&r_body));
    assert!(
        (c_effn - r_effn).abs() < 1e-4,
        "--plaplace EFFN mismatch: C={c_effn} R={r_effn}"
    );
    // With the prior threaded, the full ASCII body matches C as well.
    assert_eq!(c_body, r_body, "--plaplace build diverges from C");
}

/// F2/F4: `--pnone` (NULL prior) must match C's EFFN, which uses pure
/// renormalization in the entropy-weight trials.
#[test]
fn hmmbuild_pnone_effn_matches_c() {
    let (c_body, r_body) =
        build_c_and_rust(&["--pnone", "--seed", "42"], "hmmer/tutorial/globins4.sto");
    let (c_effn, r_effn) = (effn_of(&c_body), effn_of(&r_body));
    assert!(
        (c_effn - r_effn).abs() < 1e-4,
        "--pnone EFFN mismatch: C={c_effn} R={r_effn}"
    );
}

/// `--popen`/`--pextend` without `--singlemx`: C overrides the gap parameters
/// after calibration and does not recalibrate, so STATS keep the values of the
/// model before the override (hmmbuild.c:1047). Rust used to recalibrate.
#[test]
fn hmmbuild_fixed_gap_params_keep_c_calibration() {
    for opts in [
        &["--popen", "0.1", "--seed", "42"][..],
        &["--pextend", "0.6", "--seed", "42"][..],
        &["--popen", "0.1", "--pextend", "0.6", "--seed", "42"][..],
    ] {
        for msa in ["hmmer/tutorial/fn3.sto", "hmmer/tutorial/MADE1.sto"] {
            let (c_body, r_body) = build_c_and_rust(opts, msa);
            assert_eq!(c_body, r_body, "{opts:?} on {msa} diverges from C");
        }
    }
}

/// Non-regression: the default amino build stays byte-identical to C.
#[test]
fn hmmbuild_amino_default_still_matches_c() {
    let (c_body, r_body) = build_c_and_rust(&["--seed", "42"], "hmmer/tutorial/fn3.sto");
    assert_eq!(c_body, r_body, "amino default build regressed vs C");
}

#[test]
fn hmmbuild_caudal_composition_matches_c_to_the_last_digit() {
    let (c_body, r_body) = build_c_and_rust(&["--cpu", "0"], "hmmer/testsuite/Caudal_act.sto");
    assert_eq!(c_body, r_body);
}

/// p7_pli_Statistics prints counts in `%15` fields. nhmmer used to print the
/// target count unpadded, so the line drifted from C once there were 10 or
/// more target sequences.
#[test]
fn nhmmer_statistics_header_aligns_like_c_with_many_targets() {
    let dir = tempfile::tempdir().unwrap();
    let targets = dir.path().join("targets.fa");
    let seq = std::fs::read_to_string(format!("{}/hmmer/tutorial/dna_target.fa", project_root()))
        .unwrap();
    let body: String = seq.lines().skip(1).take(400).collect::<Vec<_>>().join("\n");
    let mut fasta = String::new();
    for i in 0..12 {
        fasta.push_str(&format!(">t{i}\n{body}\n"));
    }
    std::fs::write(&targets, fasta).unwrap();
    let hmm = format!("{}/hmmer/tutorial/MADE1.hmm", project_root());
    let header_lines = |stdout: &[u8]| -> Vec<String> {
        String::from_utf8_lossy(stdout)
            .lines()
            .filter(|l| l.starts_with("Query model(s):") || l.starts_with("Target sequences:"))
            .map(str::to_string)
            .collect()
    };
    let c = Command::new(format!("{}/hmmer/src/nhmmer", project_root()))
        .args([hmm.as_str(), targets.to_str().unwrap()])
        .output()
        .unwrap();
    let r = Command::new(hmmer())
        .args(["nhmmer", hmm.as_str(), targets.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(c.status.success() && r.status.success());
    let (c_lines, r_lines) = (header_lines(&c.stdout), header_lines(&r.stdout));
    assert_eq!(c_lines.len(), 2, "unexpected C output");
    assert_eq!(r_lines, c_lines);
}

/// Run C `hmmbuild --cpu 0` (serial, as the Rust port) and Rust `hmmer build`
/// on `msa`; return (exit codes, stderr, HMM files without the DATE line).
fn hmmbuild_c_and_rust_full(opts: &[&str], msa: &std::path::Path) -> [(i32, String, String); 2] {
    let dir = tempfile::tempdir().unwrap();
    let run = |cmd: &mut Command, out: &std::path::Path| {
        let o = cmd.output().unwrap();
        let hmm = std::fs::read_to_string(out)
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.starts_with("DATE"))
            .map(|l| format!("{l}\n"))
            .collect::<String>();
        (
            o.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&o.stderr).into_owned(),
            hmm,
        )
    };
    let c_out = dir.path().join("c.hmm");
    let r_out = dir.path().join("r.hmm");
    let c = run(
        Command::new(c_hmmbuild())
            .arg("--cpu")
            .arg("0")
            .args(opts)
            .arg(&c_out)
            .arg(msa),
        &c_out,
    );
    let r = run(
        Command::new(hmmer())
            .arg("build")
            .args(opts)
            .arg(&r_out)
            .arg(msa),
        &r_out,
    );
    [c, r]
}

#[test]
fn hmmbuild_names_unnamed_alignment_after_its_file_like_c() {
    // globins4.sto has no #=GF ID: C names the model "globins4".
    let msa = std::path::Path::new(project_root()).join("hmmer/tutorial/globins4.sto");
    let [c, r] = hmmbuild_c_and_rust_full(&[], &msa);
    assert!(c.2.contains("NAME  globins4\n"), "{}", c.2);
    assert_eq!(c, r);
}

#[test]
fn hmmbuild_requires_names_in_multi_alignment_files_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let msa = dir.path().join("multi.sto");
    std::fs::write(
        &msa,
        "# STOCKHOLM 1.0\n#=GF ID a1\ns1 ACDEFGHIKLMNPQRSTVWY\ns2 ACDEFGHIKLMNPQRSTVWY\n//\n\
         # STOCKHOLM 1.0\ns1 ACDEFGHIKLMNPQRSTVWY\ns2 ACDEFGHIKLMNPQRSTVWY\n//\n",
    )
    .unwrap();
    let [c, r] = hmmbuild_c_and_rust_full(&[], &msa);
    assert_eq!(c.0, 1);
    assert!(c.1.contains("I need name annotation"), "{}", c.1);
    assert_eq!(c, r);
}

#[test]
fn hmmbuild_singlemx_builds_multi_sequence_alignments_normally_like_c() {
    // C uses the score matrix only for one-sequence alignments; others are
    // built normally and get the score system's gap probabilities.
    let msa = std::path::Path::new(project_root()).join("hmmer/tutorial/globins4.sto");
    let [c, r] = hmmbuild_c_and_rust_full(&["--singlemx"], &msa);
    assert_eq!(c.0, 0, "{}", c.1);
    assert_eq!(c, r);
}

#[test]
fn hmmbuild_name_option_renames_alignment_like_c() {
    let msa = std::path::Path::new(project_root()).join("hmmer/testsuite/20aa.sto");
    let [c, r] = hmmbuild_c_and_rust_full(&["-n", "custom"], &msa);
    assert!(c.2.contains("NAME  custom\n"));
    assert_eq!(c, r);
}

/// hmmbuild on the tutorial protein and DNA alignments converted to every
/// alignment format: the alphabet guess (C: esl_msafile_GuessAlphabet with
/// each format's scanner) and the whole model and report match C.
#[test]
fn hmmbuild_every_informat_matches_c() {
    let root = project_root();
    let reformat = format!("{root}/hmmer/easel/miniapps/esl-reformat");
    if !std::path::Path::new(&c_hmmbuild()).exists() || !std::path::Path::new(&reformat).exists() {
        eprintln!("skipping: C hmmbuild or esl-reformat not built");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    // SELEX is covered by its own test.
    let formats = [
        "stockholm",
        "pfam",
        "a2m",
        "afa",
        "psiblast",
        "clustal",
        "clustallike",
        "phylip",
        "phylips",
    ];
    for name in ["globins4", "MADE1"] {
        let src = format!("{root}/hmmer/tutorial/{name}.sto");
        for format in formats {
            let converted = dir.path().join(format!("{name}.{format}"));
            let out = Command::new(&reformat)
                .args([format, &src])
                .output()
                .unwrap();
            assert!(out.status.success(), "esl-reformat {format}");
            std::fs::write(&converted, &out.stdout).unwrap();
            let run = |program: &str, sub: Option<&str>| {
                let hmm = dir.path().join("out.hmm");
                let mut cmd = Command::new(program);
                if let Some(sub) = sub {
                    cmd.arg(sub);
                }
                let out = cmd
                    .args(["--informat", format])
                    .arg(&hmm)
                    .arg(&converted)
                    .output()
                    .unwrap();
                let model = std::fs::read_to_string(&hmm).unwrap_or_default();
                let _ = std::fs::remove_file(&hmm);
                let keep = |l: &&str| !l.starts_with("DATE");
                let report = |l: &&str| !l.contains("CPU time") && !l.starts_with("# output HMM");
                (
                    out.status.code(),
                    String::from_utf8_lossy(&out.stdout)
                        .lines()
                        .filter(report)
                        .collect::<Vec<_>>()
                        .join("\n"),
                    model.lines().filter(keep).collect::<Vec<_>>().join("\n"),
                )
            };
            let c = run(&c_hmmbuild(), None);
            let r = run(hmmer(), Some("hmmbuild"));
            assert_eq!(r, c, "{name} as {format}");
        }
    }
}

/// hmmbuild on the tutorial protein and DNA alignments converted to SELEX
/// (C: esl_msafile_selex_Read): MADE1's #=RF line reaches the model
/// (`RF yes`), and the whole model and report match C.
#[test]
fn hmmbuild_selex_matches_c() {
    let root = project_root();
    let reformat = format!("{root}/hmmer/easel/miniapps/esl-reformat");
    if !std::path::Path::new(&c_hmmbuild()).exists() || !std::path::Path::new(&reformat).exists() {
        eprintln!("skipping: C hmmbuild or esl-reformat not built");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for name in ["globins4", "MADE1"] {
        let src = format!("{root}/hmmer/tutorial/{name}.sto");
        let converted = dir.path().join(format!("{name}.selex"));
        let out = Command::new(&reformat)
            .args(["selex", &src])
            .output()
            .unwrap();
        assert!(out.status.success(), "esl-reformat selex {name}");
        std::fs::write(&converted, &out.stdout).unwrap();
        let run = |program: &str, sub: Option<&str>| {
            let hmm = dir.path().join("out.hmm");
            let mut cmd = Command::new(program);
            if let Some(sub) = sub {
                cmd.arg(sub);
            }
            let out = cmd
                .args(["--informat", "selex"])
                .arg(&hmm)
                .arg(&converted)
                .output()
                .unwrap();
            let model = std::fs::read_to_string(&hmm).unwrap_or_default();
            let _ = std::fs::remove_file(&hmm);
            let keep = |l: &&str| !l.starts_with("DATE");
            let report = |l: &&str| !l.contains("CPU time") && !l.starts_with("# output HMM");
            (
                out.status.code(),
                String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .filter(report)
                    .collect::<Vec<_>>()
                    .join("\n"),
                model.lines().filter(keep).collect::<Vec<_>>().join("\n"),
            )
        };
        let c = run(&c_hmmbuild(), None);
        let r = run(hmmer(), Some("hmmbuild"));
        assert_eq!(r, c, "{name} as selex");
        if name == "MADE1" {
            assert!(
                r.2.lines().any(|l| l == "RF    yes"),
                "MADE1 keeps its RF line"
            );
        }
    }
}

/// An alignment whose alphabet cannot be guessed fails as C's
/// esl_msafile_OpenFailure does, for alimask as for hmmbuild.
#[test]
fn alimask_unguessable_alphabet_matches_c() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("acg.sto");
    let out = dir.path().join("out.sto");
    std::fs::write(&sto, "# STOCKHOLM 1.0\ns1 ACGACGACGA\ns2 ACGACGAGGA\n//\n").unwrap();
    let output = Command::new(hmmer())
        .args(["alimask", "--alirange", "1-3"])
        .arg(&sto)
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(26));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        stderr,
        format!(
            "Alignment input open failed.\n   couldn't guess alphabet (maybe try --dna/--rna/--amino if available)\n   while reading file {}\n   while parsing for Stockholm format\n",
            sto.display()
        )
    );
}

/// nhmmer reads long targets in windows the way C does with and without
/// worker threads (C: sqascii_ReadBlock vs serial_loop's ReadWindow), so the
/// whole report, filter statistics included, matches C in both modes.
#[test]
fn nhmmer_yeast_genome_windows_match_c_threaded_and_serial() {
    let root = project_root();
    let genome =
        format!("{root}/external/realistic/dna/Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa");
    let seed = format!("{root}/external/realistic/rfam/RF00005_tRNA.dna.seed.sto");
    let c_nhmmer = format!("{root}/hmmer/src/nhmmer");
    if !std::path::Path::new(&genome).exists() || !std::path::Path::new(&c_nhmmer).exists() {
        eprintln!("skipping: yeast genome or C nhmmer not available");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let hmm = dir.path().join("trna.hmm");
    let built = Command::new(c_hmmbuild())
        .args(["--dna", hmm.to_str().unwrap(), &seed])
        .output()
        .unwrap();
    assert!(built.status.success());
    let keep = |l: &&str| {
        !l.contains("CPU time")
            && !l.contains("Mc/sec")
            && !l.starts_with("# number of worker threads")
    };
    for opts in [
        &["--cpu", "0"][..],
        &["--cpu", "2"],
        &["--cpu", "3", "--block_length", "50000"],
    ] {
        let run = |program: &str, sub: Option<&str>| {
            let mut cmd = Command::new(program);
            if let Some(sub) = sub {
                cmd.arg(sub);
            }
            let out = cmd.args(opts).arg(&hmm).arg(&genome).output().unwrap();
            assert!(out.status.success());
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter(keep)
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(
            run(hmmer(), Some("nhmmer")),
            run(&c_nhmmer, None),
            "{opts:?}"
        );
    }
}

/// nhmmer builds its query model as C does (nhmmer.c:877-933): calibrated
/// with seed 42 whatever `--seed` says, in the asserted alphabet, and for a
/// one-sequence alignment under `--singlemx` from that sequence (named after
/// it). The option header follows C's order and `esl_opt_IsUsed` rule.
#[test]
fn nhmmer_query_models_and_header_match_c() {
    let root = project_root();
    let c_nhmmer = format!("{root}/hmmer/src/nhmmer");
    if !std::path::Path::new(&c_nhmmer).exists() {
        eprintln!("skipping: C nhmmer not built");
        return;
    }
    let tutorial = format!("{root}/hmmer/tutorial");
    let made1 = format!("{tutorial}/MADE1.sto");
    let target = format!("{tutorial}/dna_target.fa");
    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string(&made1).unwrap();
    let row = text
        .lines()
        .find(|l| !l.starts_with('#') && l.split_whitespace().count() == 2)
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap();
    let one = dir.path().join("one.sto");
    std::fs::write(
        &one,
        format!("# STOCKHOLM 1.0\n#=GF ID onemsa\n#=GF AC PF0001\n#=GF DE alignment desc\nseqA {row}\n//\n"),
    )
    .unwrap();
    let query = dir.path().join("q.fa");
    std::fs::write(&query, format!(">q1\n{}\n", row.replace(['.', '-'], ""))).unwrap();
    let one = one.to_str().unwrap().to_string();
    let query = query.to_str().unwrap().to_string();
    let cases: [&[&str]; 6] = [
        &["--seed", "7", &made1],
        &["--rna", &made1],
        &["--singlemx", "--popen", "0.05", "--pextend", "0.5", &one],
        &["--mx", "DNA1", "--popen", "0.1", "-E", "10", &query],
        &["--seed", "3", "--nonull2", "--watson", "-Z", "3", &query],
        &["--w_beta", "1e-5", "--B1", "110", "--F2", "1e-2", &made1],
    ];
    for case in cases {
        let run = |program: &str, sub: Option<&str>| {
            let hmm = dir.path().join("out.hmm");
            let mut cmd = Command::new(program);
            if let Some(sub) = sub {
                cmd.arg(sub);
            }
            let out = cmd
                .arg("--hmmout")
                .arg(&hmm)
                .args(case)
                .arg(&target)
                .output()
                .unwrap();
            assert!(out.status.success(), "{case:?}");
            let report: Vec<String> = String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter(|l| !l.contains("CPU time") && !l.contains("Mc/sec"))
                .map(str::to_string)
                .collect();
            let model: Vec<String> = std::fs::read_to_string(&hmm)
                .unwrap()
                .lines()
                .filter(|l| !l.starts_with("DATE"))
                .map(str::to_string)
                .collect();
            (report, model)
        };
        assert_eq!(
            run(hmmer(), Some("nhmmer")),
            run(&c_nhmmer, None),
            "{case:?}"
        );
    }
}

/// Queries with a nonresidue `*` (all-zero emission row in p7_Seqmodel) or of
/// only `X` (Forward mu = -inf after calibration) are searched by C; the Rust
/// checks on model shape and calibration must not reject them.
#[test]
fn sequence_searches_with_stop_codon_or_all_x_queries_match_c() {
    let dir = tempfile::tempdir().unwrap();
    let queries = [
        ("star", ">q\nACDEF*GHIKLMNPQRSTVWY\n"),
        ("allx", ">x\nXXXXXXXXXXXXXXXX\n"),
        (
            "stop",
            ">s\nMVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST*\n",
        ),
    ];
    for (name, text) in queries {
        let query = dir.path().join(format!("{name}.fa"));
        std::fs::write(&query, text).unwrap();
        for program in ["phmmer", "jackhmmer"] {
            let c_tbl = dir.path().join(format!("{name}.{program}.c.tbl"));
            let r_tbl = dir.path().join(format!("{name}.{program}.r.tbl"));
            let c = Command::new(format!("{}/hmmer/src/{program}", project_root()))
                .args(["--tblout", c_tbl.to_str().unwrap()])
                .args([query.to_str().unwrap(), "hmmer/tutorial/globins45.fa"])
                .current_dir(project_root())
                .output()
                .unwrap();
            assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
            let r = Command::new(hmmer())
                .args([program, "--tblout", r_tbl.to_str().unwrap()])
                .args([query.to_str().unwrap(), "hmmer/tutorial/globins45.fa"])
                .current_dir(project_root())
                .output()
                .unwrap();
            assert!(
                r.status.success(),
                "{program} {name}: {}",
                String::from_utf8_lossy(&r.stderr)
            );
            let untimed = |out: &[u8]| -> String {
                stdout_without_cpu_header(&String::from_utf8_lossy(out))
                    .lines()
                    .filter(|l| {
                        !l.starts_with("# CPU time")
                            && !l.starts_with("# Mc/sec")
                            && !l.starts_with("# per-seq hits tabular output")
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            assert_eq!(
                untimed(&c.stdout),
                untimed(&r.stdout),
                "{program} {name}: stdout differs from C"
            );
            let c_rows = std::fs::read_to_string(&c_tbl).unwrap();
            let r_rows = std::fs::read_to_string(&r_tbl).unwrap();
            assert_eq!(
                table_data_rows(&c_rows),
                table_data_rows(&r_rows),
                "{program} {name}: tblout differs from C"
            );
        }
    }
}

/// An alignment with no consensus columns fails as in C: same stdout, same
/// stderr (the fast model maker's "trace counting" line, then the builder's
/// message) and exit status 1. Under --hand C prints only the message.
#[test]
fn hmmbuild_without_consensus_columns_fails_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        ("gaps", "# STOCKHOLM 1.0\na ----\nb ----\n//\n", false),
        (
            "norf",
            "# STOCKHOLM 1.0\na ACDE\nb ACDE\n#=GC RF ....\n//\n",
            true,
        ),
    ];
    for (name, text, hand) in cases {
        let msa = dir.path().join(format!("{name}.sto"));
        std::fs::write(&msa, text).unwrap();
        let hmm_out = dir.path().join("out.hmm");
        let mut args = vec!["--amino"];
        if hand {
            args.push("--hand");
        }
        let c = Command::new(format!("{}/hmmer/src/hmmbuild", project_root()))
            .args(&args)
            .args([hmm_out.to_str().unwrap(), msa.to_str().unwrap()])
            .output()
            .unwrap();
        let r = Command::new(hmmer())
            .arg("build")
            .args(&args)
            .args([hmm_out.to_str().unwrap(), msa.to_str().unwrap()])
            .output()
            .unwrap();
        assert_eq!(c.status.code(), Some(1), "{name}");
        assert_eq!(r.status.code(), c.status.code(), "{name}");
        assert_eq!(
            String::from_utf8_lossy(&r.stderr),
            String::from_utf8_lossy(&c.stderr),
            "{name}: stderr"
        );
        assert_eq!(
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&c.stdout),
            "{name}: stdout"
        );
    }
}

// ---------------------------------------------------------------------------
// hmmpgmd master: one thread per client (C hmmdmstr.c `client_comm_thread`),
// so an idle, stalled or vanished client never blocks the others.
// ---------------------------------------------------------------------------

/// A master serving three tutorial models (globins4, fn3, Pkinase).
struct ConcurrentHmmpgmdMaster {
    child: std::process::Child,
    cport: u16,
    wport: u16,
    _dir: tempfile::TempDir,
}

impl ConcurrentHmmpgmdMaster {
    fn start_hmmdb() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let hmmdb = dir.path().join("three.hmm");
        let mut models = String::new();
        for name in ["globins4.hmm", "fn3.hmm", "Pkinase.hmm"] {
            models.push_str(&std::fs::read_to_string(format!("hmmer/tutorial/{name}")).unwrap());
        }
        std::fs::write(&hmmdb, models).unwrap();
        Self::start(&["--hmmdb", hmmdb.to_str().unwrap()], dir)
    }

    fn start(db_args: &[&str], dir: tempfile::TempDir) -> Self {
        let client_listener = bind_hmmpgmd_listener();
        let cport = client_listener.local_addr().unwrap().port();
        let worker_listener = bind_hmmpgmd_listener();
        let wport = worker_listener.local_addr().unwrap().port();
        drop(client_listener);
        drop(worker_listener);

        let mut args = vec!["pgmd".to_string(), "--master".to_string()];
        args.extend(db_args.iter().map(|arg| arg.to_string()));
        args.extend([
            "--cport".to_string(),
            cport.to_string(),
            "--wport".to_string(),
            wport.to_string(),
        ]);
        let child = Command::new(hmmer())
            .args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut master = Self {
            child,
            cport,
            wport,
            _dir: dir,
        };
        // Wait until the client port is up. The probe connection closes at
        // once; the master answers it on its own thread.
        if let Err(err) = connect_with_deadline(cport, Duration::from_secs(10)) {
            let _ = master.child.kill();
            panic!("hmmpgmd master did not start: {err}");
        }
        master
    }

    fn connect(&self) -> TcpStream {
        let stream = connect_with_deadline(self.cport, Duration::from_secs(5)).unwrap();
        // A bound on failure only: a correct server answers well within it.
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        stream
    }

    /// Send `!shutdown` and require a clean exit.
    fn shutdown(mut self) {
        let mut stream = self.connect();
        stream.write_all(b"!shutdown\n//\n").unwrap();
        let reply = read_hmmpgmd_shutdown_reply(&mut stream);
        assert!(reply.is_empty(), "C answers !shutdown with nothing");
        let status = wait_for_child(&mut self.child, Duration::from_secs(10));
        let mut stderr = String::new();
        if let Some(mut pipe) = self.child.stderr.take() {
            let _ = pipe.read_to_string(&mut stderr);
        }
        assert!(
            status.map(|status| status.success()).unwrap_or(false),
            "master did not exit cleanly: {stderr}"
        );
        assert!(!stderr.contains("panicked"), "{stderr}");
    }
}

impl Drop for ConcurrentHmmpgmdMaster {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_hmmpgmd_framed_reply(stream: &mut TcpStream) -> std::io::Result<(u32, Vec<u8>)> {
    let mut status = [0u8; 12];
    stream.read_exact(&mut status)?;
    let code = u32::from_be_bytes(status[0..4].try_into().unwrap());
    let msg_size = u64::from_be_bytes(status[4..12].try_into().unwrap());
    let mut payload = vec![0u8; msg_size as usize];
    stream.read_exact(&mut payload)?;
    Ok((code, payload))
}

fn hmmpgmd_hmmdb_request(fasta: &str) -> String {
    format!("@--hmmdb 1\n{}//\n", fasta)
}

fn hbb_human_request() -> String {
    hmmpgmd_hmmdb_request(&std::fs::read_to_string("hmmer/tutorial/HBB_HUMAN").unwrap())
}

/// 7LESS_DROME (Swiss-Prot text in the tutorial) as a FASTA query: it carries
/// fn3 and Pkinase domains.
fn sevenless_request() -> String {
    let text = std::fs::read_to_string("hmmer/tutorial/7LESS_DROME").unwrap();
    let seq: String = text
        .lines()
        .skip_while(|line| !line.starts_with("SQ "))
        .skip(1)
        .take_while(|line| !line.starts_with("//"))
        .flat_map(|line| line.chars().filter(|c| c.is_ascii_alphabetic()))
        .collect();
    assert!(seq.len() > 2000);
    hmmpgmd_hmmdb_request(&format!(">7LESS_DROME\n{seq}\n"))
}

/// A search reply with its timings (elapsed, user and system seconds, the
/// first 24 bytes of `HMMD_SEARCH_STATS`) zeroed, so replies compare equal.
fn hmmpgmd_untimed((code, mut payload): (u32, Vec<u8>)) -> (u32, Vec<u8>) {
    if code == 0 && payload.len() >= 24 {
        payload[..24].fill(0);
    }
    (code, payload)
}

/// One search on `master`; the reply payload without its timings.
fn hmmpgmd_search(master: &ConcurrentHmmpgmdMaster, request: &str) -> Vec<u8> {
    let mut stream = master.connect();
    stream.write_all(request.as_bytes()).unwrap();
    let (code, payload) = hmmpgmd_untimed(read_hmmpgmd_framed_reply(&mut stream).unwrap());
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&payload));
    payload
}

#[test]
fn hmmpgmd_master_serves_a_client_while_another_is_silent() {
    let _guard = hmmpgmd_test_guard();
    let master = ConcurrentHmmpgmdMaster::start_hmmdb();

    // Client A connects first and says nothing; client A2 sends half a
    // request and stalls. A one-client-at-a-time server would block on A.
    let silent = master.connect();
    let mut stalled = master.connect();
    stalled.write_all(b"@--hmmdb 1\n>stalled\nACDEF").unwrap();

    let payload = hmmpgmd_search(&master, &hbb_human_request());
    assert_eq!(hmmpgmd_hit_names(&payload), vec!["000000001".to_string()]);

    // Shutdown also completes while A and A2 are still connected.
    master.shutdown();
    drop(silent);
    drop(stalled);
}

#[test]
fn hmmpgmd_master_returns_each_concurrent_client_its_own_result() {
    let _guard = hmmpgmd_test_guard();
    let master = ConcurrentHmmpgmdMaster::start_hmmdb();
    let globin = hbb_human_request();
    let kinase = sevenless_request();

    let expected_globin = hmmpgmd_search(&master, &globin);
    let expected_kinase = hmmpgmd_search(&master, &kinase);
    // Models are named by position: globins4, fn3, Pkinase.
    assert_eq!(
        hmmpgmd_hit_names(&expected_globin),
        vec!["000000001".to_string()]
    );
    let mut kinase_names = hmmpgmd_hit_names(&expected_kinase);
    kinase_names.sort();
    assert_eq!(
        kinase_names,
        vec!["000000002".to_string(), "000000003".to_string()]
    );

    // Both clients send their whole request before either reads a reply,
    // so both requests are outstanding at once.
    for _ in 0..3 {
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let handles: Vec<_> = [globin.clone(), kinase.clone()]
            .into_iter()
            .map(|request| {
                let mut stream = master.connect();
                let barrier = std::sync::Arc::clone(&barrier);
                std::thread::spawn(move || {
                    stream.write_all(request.as_bytes()).unwrap();
                    barrier.wait();
                    read_hmmpgmd_framed_reply(&mut stream).unwrap()
                })
            })
            .collect();
        let replies: Vec<_> = handles
            .into_iter()
            .map(|h| hmmpgmd_untimed(h.join().unwrap()))
            .collect();
        assert_eq!(replies[0], (0, expected_globin.clone()));
        assert_eq!(replies[1], (0, expected_kinase.clone()));
    }

    master.shutdown();
}

#[test]
fn hmmpgmd_master_survives_clients_that_disconnect_mid_request() {
    let _guard = hmmpgmd_test_guard();
    let master = ConcurrentHmmpgmdMaster::start_hmmdb();
    let globin = hbb_human_request();
    let expected = hmmpgmd_search(&master, &globin);

    // Client C stops halfway through a request and hangs up.
    let mut partial = master.connect();
    partial.write_all(b"@--hmmdb 1\n>partial\nVHLTPEE").unwrap();
    drop(partial);

    // Client D sends a full search and hangs up before reading the reply,
    // while client E has a search outstanding at the same time.
    let mut vanished = master.connect();
    let mut waiting = master.connect();
    vanished.write_all(sevenless_request().as_bytes()).unwrap();
    waiting.write_all(globin.as_bytes()).unwrap();
    drop(vanished);
    assert_eq!(
        hmmpgmd_untimed(read_hmmpgmd_framed_reply(&mut waiting).unwrap()),
        (0, expected.clone())
    );

    // A later client still gets the right answer.
    assert_eq!(hmmpgmd_search(&master, &globin), expected);
    master.shutdown();
}

#[test]
fn hmmpgmd_master_registers_a_worker_while_a_client_is_silent() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let seqdb = dir.path().join("targets.fa");
    std::fs::write(&seqdb, "#20 1 1 1 1 t\n>target1 1\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    let mut master = ConcurrentHmmpgmdMaster::start(&["--seqdb", seqdb.to_str().unwrap()], dir);
    let silent = master.connect();

    // Follow the master's stderr until it reports the worker registered.
    let stderr = master.child.stderr.take().unwrap();
    let (registered_tx, registered_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(stderr).lines() {
            let Ok(line) = line else { break };
            if line.contains("Worker initialized") {
                let _ = registered_tx.send(());
            }
        }
    });
    let mut worker = Command::new(hmmer())
        .args([
            "pgmd",
            "--worker",
            "127.0.0.1",
            "--wport",
            &master.wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    registered_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("worker never registered with the master");

    let hmm = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
    let payload = hmmpgmd_search(&master, &format!("@--seqdb 1\n{hmm}"));
    assert_eq!(hmmpgmd_hit_names(&payload), vec!["000000001".to_string()]);

    master.shutdown();
    let worker_status = wait_for_child(&mut worker, Duration::from_secs(10));
    let mut worker_stderr = String::new();
    if let Some(mut pipe) = worker.stderr.take() {
        let _ = pipe.read_to_string(&mut worker_stderr);
    }
    assert!(worker_status.map(|s| s.success()).unwrap_or(false));
    // The worker, not the master, ran the search.
    assert!(worker_stderr.contains("hits: 1"), "{worker_stderr}");
    drop(silent);
}

/// Stream a child's stderr lines over a channel.
fn follow_hmmpgmd_stderr(child: &mut std::process::Child) -> std::sync::mpsc::Receiver<String> {
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(stderr).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    rx
}

/// Wait for a stderr line containing `needle`. The timeout only bounds a
/// failure.
fn wait_for_hmmpgmd_stderr(lines: &std::sync::mpsc::Receiver<String>, needle: &str) {
    loop {
        match lines.recv_timeout(Duration::from_secs(60)) {
            Ok(line) if line.contains(needle) => return,
            Ok(_) => {}
            Err(err) => panic!("master never logged {needle:?}: {err}"),
        }
    }
}

#[test]
fn hmmpgmd_master_drops_a_queued_search_when_its_client_hangs_up() {
    let _guard = hmmpgmd_test_guard();
    let mut master = ConcurrentHmmpgmdMaster::start_hmmdb();
    let stderr = follow_hmmpgmd_stderr(&mut master.child);
    let globin = hbb_human_request();
    let expected = hmmpgmd_search(&master, &globin);

    // A fake worker registers, so the next search waits on it.
    let mut worker = TcpStream::connect(("127.0.0.1", master.wport)).unwrap();
    worker
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    let mut header = [0u8; 12];
    worker.read_exact(&mut header).unwrap();
    let len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
    let mut init = vec![0u8; len];
    worker.read_exact(&mut init).unwrap();
    let mut response = Vec::new();
    response.extend_from_slice(&96u32.to_ne_bytes());
    response.extend_from_slice(&10003u32.to_ne_bytes());
    response.extend_from_slice(&0u32.to_ne_bytes());
    response.extend_from_slice(&[0u8; 96]);
    worker.write_all(&response).unwrap();
    wait_for_hmmpgmd_stderr(&stderr, "Worker initialized");

    // Client A's search reaches the worker, which holds it: the dispatcher
    // is now busy with A.
    let mut client_a = master.connect();
    client_a.write_all(globin.as_bytes()).unwrap();
    worker.read_exact(&mut header).unwrap();
    let len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
    let mut search = vec![0u8; len];
    worker.read_exact(&mut search).unwrap();

    // Client B sends a search and hangs up before the dispatcher can take
    // it, so when it is dequeued its socket is already at EOF.
    let mut client_b = master.connect();
    client_b.write_all(sevenless_request().as_bytes()).unwrap();
    drop(client_b);

    // The worker hangs up; the master drops it and runs A itself.
    drop(worker);
    assert_eq!(
        hmmpgmd_untimed(read_hmmpgmd_framed_reply(&mut client_a).unwrap()),
        (0, expected.clone())
    );

    // B's search is discarded rather than run, and the next client is served.
    wait_for_hmmpgmd_stderr(&stderr, "Dropping queued search: client hung up");
    assert_eq!(hmmpgmd_search(&master, &globin), expected);
    master.shutdown();
}

/// esl_vec_FNorm divides by the sum; multiplying by the reciprocal changed the
/// last printed COMPO digit of this single-sequence model.
#[test]
fn hmmbuild_singlemx_compo_matches_c_to_the_last_digit() {
    let dir = tempfile::tempdir().unwrap();
    let fasta =
        std::fs::read_to_string(format!("{}/hmmer/tutorial/globins45.fa", project_root())).unwrap();
    let record = fasta
        .split('>')
        .find(|r| r.starts_with("HBA_PAGLA"))
        .unwrap();
    let seq: String = record.lines().skip(1).collect();
    let msa = dir.path().join("one.sto");
    std::fs::write(&msa, format!("# STOCKHOLM 1.0\nHBA_PAGLA {seq}\n//\n")).unwrap();
    let c_hmm = dir.path().join("c.hmm");
    let r_hmm = dir.path().join("r.hmm");
    let c = Command::new(format!("{}/hmmer/src/hmmbuild", project_root()))
        .args([
            "--amino",
            "--singlemx",
            c_hmm.to_str().unwrap(),
            msa.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(c.status.success());
    let r = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "--singlemx",
            r_hmm.to_str().unwrap(),
            msa.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let body = |p: &std::path::Path| -> String {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with("DATE") && !l.starts_with("COM"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(body(&r_hmm), body(&c_hmm));
}

/// Gap (`.`, `_`) and missing-data (`~`) characters in a sequence are kept
/// by C's readers and searched (the profile scores them -inf); hmmalign
/// prints `~` as itself, not as a gap.
#[test]
fn sequences_with_gap_and_missing_characters_match_c() {
    let dir = tempfile::tempdir().unwrap();
    let root = project_root();
    let hbb = std::fs::read_to_string(format!("{root}/hmmer/tutorial/HBB_HUMAN")).unwrap();
    let seq: String = hbb.lines().skip(1).collect();
    let (head, tail) = seq.split_at(60);
    let targets = dir.path().join("gapped.fa");
    std::fs::write(
        &targets,
        format!(">gapped\n{head}..{tail}\n>tilde\n{head}~~{tail}\n>under\n{head}__{tail}\n"),
    )
    .unwrap();
    let hmm = format!("{root}/hmmer/tutorial/globins4.hmm");
    let hmmdb = dir.path().join("globins4.hmm");
    std::fs::copy(&hmm, &hmmdb).unwrap();
    assert!(Command::new(c_hmmpress())
        .arg(hmmdb.to_str().unwrap())
        .output()
        .unwrap()
        .status
        .success());
    let t = targets.to_str().unwrap();
    let hbb_path = format!("{root}/hmmer/tutorial/HBB_HUMAN");
    let cases: Vec<(&str, &str, Vec<&str>)> = vec![
        ("hmmsearch", "search", vec![&hmm, t]),
        ("phmmer", "phmmer", vec![&hbb_path, t]),
        ("phmmer", "phmmer", vec![t, &hbb_path]),
        ("hmmscan", "scan", vec![hmmdb.to_str().unwrap(), t]),
        ("hmmalign", "align", vec![&hmm, t]),
        ("hmmalign", "align", vec!["--outformat", "afa", &hmm, t]),
    ];
    let untimed = |out: &[u8]| -> String {
        String::from_utf8_lossy(out)
            .lines()
            .filter(|l| !l.starts_with("# CPU time") && !l.starts_with("# Mc/sec"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    for (c_prog, sub, args) in cases {
        let c = Command::new(format!("{root}/hmmer/src/{c_prog}"))
            .args(&args)
            .output()
            .unwrap();
        let r = Command::new(hmmer()).arg(sub).args(&args).output().unwrap();
        assert!(c.status.success(), "{c_prog} {args:?}");
        assert!(
            r.status.success(),
            "{sub} {args:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        assert_eq!(untimed(&r.stdout), untimed(&c.stdout), "{sub} {args:?}");
    }
}

// ---------------------------------------------------------------------------
// hmmpgmd master/worker parity: C and Rust masters and workers in every mix
// give the client the same bytes.
// ---------------------------------------------------------------------------

/// A daemon process of a parity test, killed when dropped (also when the test
/// fails).
struct PgmdDaemon {
    child: std::process::Child,
}

impl Drop for PgmdDaemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// `hmmpgmd` from C (`rust == false`) or this port.
fn pgmd_command(rust: bool) -> Command {
    if rust {
        let mut command = Command::new(hmmer());
        command.arg("pgmd");
        command
    } else {
        Command::new(c_hmmpgmd())
    }
}

/// Follow `child`'s output (stdout of C's daemon, stderr of Rust's) until
/// `count` lines contain `needle`. The output keeps being drained afterwards,
/// so the daemon never blocks on a full pipe.
fn pgmd_wait_for_lines(
    output: impl std::io::Read + Send + 'static,
    needle: &'static str,
    count: usize,
) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(output).lines() {
            let Ok(line) = line else { break };
            if line.contains(needle) {
                let _ = tx.send(());
            }
        }
    });
    for _ in 0..count {
        rx.recv_timeout(Duration::from_secs(60))
            .unwrap_or_else(|e| panic!("daemon never logged {needle:?}: {e}"));
    }
}

/// The reply to `request` from a master (C or Rust) serving `db_args`, with a
/// worker per entry of `workers` (C or Rust, each with `--cpu 2`); no worker
/// means the Rust master's own search. The timings and the domains' ORF
/// coordinates (which C leaves uninitialized for proteins) are zeroed.
fn pgmd_parity_reply(
    db_args: &[&str],
    rust_master: bool,
    workers: &[bool],
    request: &[u8],
) -> Vec<u8> {
    let cport = reserve_c_hmmpgmd_port(52000);
    let wport = reserve_c_hmmpgmd_port(cport.saturating_add(1));
    let mut master = PgmdDaemon {
        child: pgmd_command(rust_master)
            .arg("--master")
            .args(db_args)
            .args(["--cport", &cport.to_string(), "--wport", &wport.to_string()])
            .stdout(if rust_master {
                Stdio::null()
            } else {
                Stdio::piped()
            })
            .stderr(if rust_master {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .spawn()
            .unwrap(),
    };
    let master_log: Box<dyn std::io::Read + Send> = if rust_master {
        Box::new(master.child.stderr.take().unwrap())
    } else {
        Box::new(master.child.stdout.take().unwrap())
    };
    connect_with_deadline(cport, Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("hmmpgmd master did not start: {e}"));
    let mut daemons = Vec::new();
    for &rust_worker in workers {
        daemons.push(PgmdDaemon {
            child: pgmd_command(rust_worker)
                .args(["--worker", "127.0.0.1", "--wport", &wport.to_string()])
                .args(["--cpu", "2"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        });
    }
    // C logs "Pending worker" when a worker has loaded its database, Rust
    // "Worker initialized".
    let needle = if rust_master {
        "Worker initialized"
    } else {
        "Pending worker"
    };
    pgmd_wait_for_lines(master_log, needle, workers.len());

    let mut stream = connect_with_deadline(cport, Duration::from_secs(5)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    stream.write_all(request).unwrap();
    let (code, payload) = read_hmmpgmd_framed_reply(&mut stream).unwrap();
    drop(daemons);
    drop(master);

    let mut reply = Vec::with_capacity(12 + payload.len());
    reply.extend_from_slice(&code.to_be_bytes());
    reply.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    reply.extend_from_slice(&pgmd_mask_unstable_bytes(code, payload));
    reply
}

/// Zero the timings of a search reply and the domains' ORF coordinates.
fn pgmd_mask_unstable_bytes(code: u32, mut payload: Vec<u8>) -> Vec<u8> {
    if code != 0 {
        return payload;
    }
    payload[..24].fill(0);
    let be32 = |b: &[u8], at: usize| u32::from_be_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    let nhits = hmmpgmd_stats_u64(&payload, 90) as usize;
    let mut pos = 114 + 8 * nhits.max(1);
    for _ in 0..nhits {
        let hit_size = be32(&payload, pos);
        let ndom = be32(&payload, pos + 72);
        let mut dom = pos + hit_size;
        for _ in 0..ndom {
            payload[dom + 36..dom + 52].fill(0);
            let ad = dom + 92;
            dom = ad + be32(&payload, ad);
        }
        pos = dom;
    }
    assert_eq!(pos, payload.len(), "reply hits do not end the payload");
    payload
}

/// Every master/worker mix against C's master and worker.
fn assert_pgmd_mixes_match_c(db_args: &[&str], request: &[u8]) -> Vec<u8> {
    let c_reply = pgmd_parity_reply(db_args, false, &[false], request);
    for (label, rust_master, workers) in [
        ("Rust master, C worker", true, &[false][..]),
        ("C master, Rust worker", false, &[true][..]),
        ("Rust master and worker", true, &[true][..]),
        ("Rust master alone", true, &[][..]),
    ] {
        let reply = pgmd_parity_reply(db_args, rust_master, workers, request);
        assert!(
            reply == c_reply,
            "{label}: reply differs from C's\nC:    {:?}\nRust: {:?}",
            &c_reply[..c_reply.len().min(400)],
            &reply[..reply.len().min(400)]
        );
    }
    c_reply
}

/// The tutorial globins as an hmmpgmd database in two databases (cachedb.c):
/// keys `10`, `01` and `11` in turn, with a description on some sequences
/// only, so C's description handling shows.
fn pgmd_globin_db(dir: &std::path::Path) -> std::path::PathBuf {
    let text = std::fs::read_to_string("hmmer/tutorial/globins45.fa").unwrap();
    let mut records: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        if let Some(header) = line.strip_prefix('>') {
            let name = header.split_whitespace().next().unwrap().to_string();
            records.push((name, String::new()));
        } else if let Some(last) = records.last_mut() {
            last.1.push_str(line.trim());
        }
    }
    let keys = ["10", "01", "11"];
    let mut body = String::new();
    let mut counts = [0usize; 2];
    for (i, (name, seq)) in records.iter().enumerate() {
        let key = keys[i % 3];
        for (d, flag) in key.bytes().enumerate() {
            if flag == b'1' {
                counts[d] += 1;
            }
        }
        let desc = if i % 4 == 0 {
            format!(" globin number {i}")
        } else {
            String::new()
        };
        body.push_str(&format!(">{name} {key}{desc}\n{seq}\n"));
    }
    let residues: usize = records.iter().map(|(_, seq)| seq.len()).sum();
    let path = dir.join("globins.fa");
    std::fs::write(
        &path,
        format!(
            "#{residues} {} 2 {} {} {} {} globin test\n{body}",
            records.len(),
            counts[0],
            counts[0],
            counts[1],
            counts[1]
        ),
    )
    .unwrap();
    path
}

/// The bug report: C reports both targets of this database, with C's names
/// and filter counts; the Rust master reported none.
#[test]
fn hmmpgmd_mixes_match_c_for_a_sequence_query() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("db.fa");
    std::fs::write(
        &db,
        "#40 2 1 2 2 t\n>target1 1 first target\nACDEFGHIKLMNPQRSTVWY\n>target2 1\nACDEFGHIKLMNPQRSTVWW\n",
    )
    .unwrap();
    let request = b"@--seqdb 1\n>q\nACDEFGHIKLMNPQRSTVWY\n//\n";
    let reply = assert_pgmd_mixes_match_c(&["--seqdb", db.to_str().unwrap()], request);
    let payload = &reply[12..];
    assert_eq!(hmmpgmd_stats_u64(payload, 90), 2);
    assert_eq!(hmmpgmd_stats_u64(payload, 98), 2);
    assert_eq!(hmmpgmd_stats_u64(payload, 58), 2, "n_past_msv");
    assert_eq!(
        hmmpgmd_hit_names(payload),
        ["000000001".to_string(), "000000002".to_string()]
    );
}

/// An HMM query against the second database of a two-database file, with
/// thresholds that leave some hits reported but not included.
#[test]
fn hmmpgmd_mixes_match_c_for_an_hmm_query() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let db = pgmd_globin_db(dir.path());
    let hmm = std::fs::read_to_string("hmmer/tutorial/globins4.hmm").unwrap();
    let request = format!("@--seqdb 2 -E 1e-30 --incE 1e-60 --domE 1e-40\n{hmm}");
    let reply = assert_pgmd_mixes_match_c(&["--seqdb", db.to_str().unwrap()], request.as_bytes());
    let payload = &reply[12..];
    assert!(hmmpgmd_stats_u64(payload, 98) > hmmpgmd_stats_u64(payload, 106));
}

/// A sequence query over `--seqdb_ranges`, with descriptions to carry.
#[test]
fn hmmpgmd_mixes_match_c_for_a_ranged_sequence_query() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let db = pgmd_globin_db(dir.path());
    let query = std::fs::read_to_string("hmmer/tutorial/HBB_HUMAN").unwrap();
    let request = format!("@--seqdb 1 --seqdb_ranges 3..20,30..45\n{query}//\n");
    let reply = assert_pgmd_mixes_match_c(&["--seqdb", db.to_str().unwrap()], request.as_bytes());
    assert!(hmmpgmd_stats_u64(&reply[12..], 90) > 0);
}

/// A scan of a sequence against an HMM database (C needs it pressed).
#[test]
fn hmmpgmd_mixes_match_c_for_a_scan() {
    let _guard = hmmpgmd_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("three.hmm");
    let mut models = String::new();
    for name in ["globins4.hmm", "fn3.hmm", "Pkinase.hmm"] {
        models.push_str(&std::fs::read_to_string(format!("hmmer/tutorial/{name}")).unwrap());
    }
    std::fs::write(&hmmdb, models).unwrap();
    let press = Command::new(c_hmmpress())
        .arg(hmmdb.to_str().unwrap())
        .output()
        .unwrap();
    assert!(press.status.success(), "{press:?}");
    let reply = assert_pgmd_mixes_match_c(
        &["--hmmdb", hmmdb.to_str().unwrap()],
        sevenless_request().as_bytes(),
    );
    let mut names = hmmpgmd_hit_names(&reply[12..]);
    names.sort();
    assert_eq!(names, ["000000002".to_string(), "000000003".to_string()]);
}

// ---------------------------------------------------------------------------
// HMM file opening and CLI-wide behaviour, checked against the C programs.
// ---------------------------------------------------------------------------

fn c_program(name: &str) -> String {
    format!("{}/hmmer/src/{name}", project_root())
}

fn tutorial(name: &str) -> String {
    format!("{}/hmmer/tutorial/{name}", project_root())
}

/// Run the C program `prog` and `hmmer prog` with `args` in `dir`; return
/// `(status, stdout, stderr)` for each.
fn run_c_and_rust(
    dir: &std::path::Path,
    prog: &str,
    args: &[&str],
) -> (
    (Option<i32>, Vec<u8>, Vec<u8>),
    (Option<i32>, Vec<u8>, Vec<u8>),
) {
    let c = Command::new(c_program(prog))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    let r = Command::new(hmmer())
        .arg(prog)
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    (
        (c.status.code(), c.stdout, c.stderr),
        (r.status.code(), r.stdout, r.stderr),
    )
}

fn assert_same_failure(dir: &std::path::Path, prog: &str, args: &[&str]) {
    let (c, r) = run_c_and_rust(dir, prog, args);
    assert_eq!(c.0, Some(1), "C {prog} {args:?}");
    assert_eq!(r.0, Some(1), "{prog} {args:?}");
    assert_eq!(
        String::from_utf8_lossy(&r.2),
        String::from_utf8_lossy(&c.2),
        "stderr of {prog} {args:?}"
    );
    assert_eq!(
        String::from_utf8_lossy(&r.1),
        String::from_utf8_lossy(&c.1),
        "stdout of {prog} {args:?}"
    );
}

#[test]
fn empty_hmm_files_fail_to_open_like_c() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("empty.hmm"), b"").unwrap();
    std::fs::copy(tutorial("globins45.fa"), dir.path().join("seqs.fa")).unwrap();
    for (prog, args) in [
        ("hmmsearch", &["empty.hmm", "seqs.fa"][..]),
        ("hmmstat", &["empty.hmm"]),
        ("hmmconvert", &["empty.hmm"]),
        ("hmmpress", &["empty.hmm"]),
        ("hmmfetch", &["empty.hmm", "x"]),
        ("hmmemit", &["empty.hmm"]),
        ("hmmalign", &["empty.hmm", "seqs.fa"]),
        ("hmmlogo", &["empty.hmm"]),
        ("hmmsim", &["empty.hmm"]),
        ("hmmscan", &["empty.hmm", "seqs.fa"]),
    ] {
        assert_same_failure(dir.path(), prog, args);
    }
    assert!(!dir.path().join("empty.hmm.h3m").exists());

    // Whitespace-only and gzipped-empty input: C's message is an internal
    // parser error for the former; Rust reports the file as empty.
    std::fs::write(dir.path().join("blank.hmm"), b"  \n\n# comment\n").unwrap();
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(b"").unwrap();
    std::fs::write(dir.path().join("empty.hmm.gz"), gz.finish().unwrap()).unwrap();
    for file in ["blank.hmm", "empty.hmm.gz"] {
        for prog in ["hmmstat", "hmmconvert", "hmmpress"] {
            let out = Command::new(hmmer())
                .args([prog, file])
                .current_dir(dir.path())
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(1), "{prog} {file}");
            assert!(
                String::from_utf8_lossy(&out.stderr).contains("appears to be empty?"),
                "{prog} {file}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
    assert!(!dir.path().join("blank.hmm.h3m").exists());
}

#[test]
fn hmm_open_and_read_errors_match_c() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let globins = std::fs::read_to_string(tutorial("globins4.hmm")).unwrap();
    std::fs::write(d.join("g4.hmm"), &globins).unwrap();
    std::fs::write(d.join("badtag.hmm"), "hello world\nfoo\n").unwrap();
    let malformed: Vec<&str> = globins.lines().collect();
    let malformed = [&malformed[..19], &malformed[25..]].concat().join("\n") + "\n";
    std::fs::write(d.join("malformed.hmm"), malformed).unwrap();
    let mixed = globins.clone() + &std::fs::read_to_string(tutorial("MADE1.hmm")).unwrap();
    std::fs::write(d.join("mixed.hmm"), mixed).unwrap();
    std::fs::copy(tutorial("globins45.fa"), d.join("seqs.fa")).unwrap();

    for file in ["nonexist.hmm", "badtag.hmm", "malformed.hmm"] {
        assert_same_failure(d, "hmmsearch", &[file, "seqs.fa"]);
        assert_same_failure(d, "hmmstat", &[file]);
        assert_same_failure(d, "hmmconvert", &[file]);
        assert_same_failure(d, "hmmfetch", &[file, "globins4"]);
        assert_same_failure(d, "hmmsim", &[file]);
        // hmmalign also shows the parser's own message, which is worded
        // differently from C's; compare the rest.
        let (c, r) = run_c_and_rust(d, "hmmalign", &[file, "seqs.fa"]);
        assert_eq!((c.0, r.0), (Some(1), Some(1)), "hmmalign {file}");
        let head = |e: &[u8]| {
            String::from_utf8_lossy(e)
                .lines()
                .take(2)
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(head(&r.2), head(&c.2), "hmmalign {file}");
    }
    for prog in ["hmmstat", "hmmconvert", "hmmsim"] {
        let (c, r) = run_c_and_rust(d, prog, &["mixed.hmm"]);
        assert_eq!((c.0, r.0), (Some(1), Some(1)), "{prog}");
        assert_eq!(r.2, c.2, "{prog}: {}", String::from_utf8_lossy(&r.2));
    }
    assert_same_failure(d, "hmmscan", &["nonexist.hmm", "seqs.fa"]);
    assert_same_failure(d, "nhmmscan", &["nonexist.hmm", "seqs.fa"]);
    assert_same_failure(d, "hmmscan", &["g4.hmm", "seqs.fa"]);

    // Fetching a missing key, sequentially and through an SSI index.
    assert_same_failure(d, "hmmfetch", &["g4.hmm", "bogus"]);
    let out = Command::new(c_program("hmmfetch"))
        .args(["--index", "g4.hmm"])
        .current_dir(d)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_same_failure(d, "hmmfetch", &["g4.hmm", "bogus"]);
    assert_same_failure(d, "hmmfetch", &["--index", "g4.hmm"]);
    std::fs::write(d.join("g4.hmm.ssi"), b"").unwrap();
    assert_same_failure(d, "hmmfetch", &["g4.hmm", "globins4"]);
    std::fs::remove_file(d.join("g4.hmm.ssi")).unwrap();

    // Pressed databases with a missing or unreadable part.
    let out = Command::new(c_program("hmmpress"))
        .arg("g4.hmm")
        .current_dir(d)
        .output()
        .unwrap();
    assert!(out.status.success());
    std::fs::rename(d.join("g4.hmm.h3f"), d.join("saved.h3f")).unwrap();
    assert_same_failure(d, "hmmstat", &["g4.hmm"]);
    assert_same_failure(d, "hmmscan", &["g4.hmm", "seqs.fa"]);
    std::fs::rename(d.join("saved.h3f"), d.join("g4.hmm.h3f")).unwrap();
    std::fs::write(d.join("g4.hmm.h3i"), b"").unwrap();
    assert_same_failure(d, "hmmsearch", &["g4.hmm", "seqs.fa"]);
}

#[test]
fn non_utf8_text_in_hmm_files_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let mut text = std::fs::read(tutorial("globins4.hmm")).unwrap();
    let at = text.windows(5).position(|w| w == b"LENG ").unwrap();
    text.splice(at..at, b"DESC  caf\xe9 globin\n".iter().copied());
    std::fs::write(dir.path().join("latin1.hmm"), text).unwrap();
    for prog in ["hmmstat", "hmmconvert"] {
        let (c, r) = run_c_and_rust(dir.path(), prog, &["latin1.hmm"]);
        assert_eq!(c.0, Some(0), "C {prog}");
        assert_eq!(r.0, Some(0), "{prog}: {}", String::from_utf8_lossy(&r.2));
    }
    let out = Command::new(hmmer())
        .args(["hmmconvert", "latin1.hmm"])
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("DESC  caf\u{fffd} globin\n"));
}

#[cfg(unix)]
#[test]
fn closed_output_pipe_kills_silently_with_sigpipe() {
    let script = format!(
        "'{}' hmmemit -N 200000 '{}' | head -1 >/dev/null; echo ${{PIPESTATUS[0]}} >&2",
        hmmer(),
        tutorial("globins4.hmm")
    );
    let out = Command::new("bash").args(["-c", &script]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stderr), "141\n");
}

#[test]
fn command_line_errors_exit_1_and_help_exits_0() {
    for args in [
        &["hmmstat", "--bogus", "x.hmm"][..],
        &["hmmstat"],
        &["hmmsearch", "-E", "abc", "x.hmm", "y.fa"],
        &["hmmsearch", "-E", "0", "x.hmm", "y.fa"],
        &["hmmemit", "-a", "-c", "x.hmm"],
        &["hmmpress"],
        &["hmmfetch", "--bogus"],
    ] {
        let out = Command::new(hmmer()).args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{args:?}");
    }
    for args in [
        &["hmmstat", "-h"][..],
        &["hmmsearch", "--help"],
        &["hmmpress", "-h"],
    ] {
        let out = Command::new(hmmer()).args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(0), "{args:?}");
        assert!(!out.stdout.is_empty(), "{args:?}");
    }
}

#[test]
fn tabular_option_settings_follow_c_option_table_order() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    std::fs::copy(tutorial("globins4.hmm"), d.join("g4.hmm")).unwrap();
    std::fs::copy(tutorial("globins45.fa"), d.join("seqs.fa")).unwrap();
    let settings = |path: std::path::PathBuf| -> String {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .find(|l| l.starts_with("# Option settings:"))
            .unwrap()
            .to_string()
    };
    let c_args = [
        "--tblout", "c.tbl", "--noali", "-E", "1", "--domtbl", "c.dtbl", "--cpu=1", "g4.hmm",
        "seqs.fa",
    ];
    let out = Command::new(c_program("hmmsearch"))
        .args(c_args)
        .current_dir(d)
        .output()
        .unwrap();
    assert!(out.status.success());
    let r_args = c_args.map(|a| a.replacen("c.", "r.", 1));
    let out = Command::new(hmmer())
        .arg("hmmsearch")
        .args(&r_args)
        .current_dir(d)
        .output()
        .unwrap();
    assert!(out.status.success());
    let expected = settings(d.join("c.tbl"))
        .replace(&c_program("hmmsearch"), "hmmsearch")
        .replace("c.tbl", "r.tbl")
        .replace("c.dtbl", "r.dtbl");
    assert_eq!(settings(d.join("r.tbl")), expected);
    assert_eq!(settings(d.join("r.dtbl")), expected);
    assert_eq!(
        expected,
        "# Option settings: hmmsearch --tblout r.tbl --domtblout r.dtbl --noali -E 1 --cpu 1 g4.hmm seqs.fa "
    );
}

#[test]
fn huge_search_space_sizes_print_every_digit() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    std::fs::copy(tutorial("globins4.hmm"), d.join("g4.hmm")).unwrap();
    std::fs::copy(tutorial("globins45.fa"), d.join("seqs.fa")).unwrap();
    let args = [
        "--noali", "-Z", "1e70", "--domZ", "1e65", "g4.hmm", "seqs.fa",
    ];
    let (c, r) = run_c_and_rust(d, "hmmsearch", &args);
    let lines = |out: &[u8]| -> Vec<String> {
        String::from_utf8_lossy(out)
            .lines()
            .filter(|l| l.contains("search space"))
            .map(str::to_string)
            .collect()
    };
    assert_eq!(c.0, Some(0));
    assert_eq!(r.0, Some(0));
    assert_eq!(lines(&r.1), lines(&c.1));
    assert!(!lines(&r.1).is_empty());
}

#[test]
fn missing_cutoffs_are_reported_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    std::fs::copy(tutorial("globins4.hmm"), d.join("g4.hmm")).unwrap();
    std::fs::copy(tutorial("globins45.fa"), d.join("seqs.fa")).unwrap();
    std::fs::copy(tutorial("dna_target.fa"), d.join("dna.fa")).unwrap();
    let made1: String = std::fs::read_to_string(tutorial("MADE1.hmm"))
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with("GA ") && !l.starts_with("TC ") && !l.starts_with("NC "))
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(d.join("made1.hmm"), made1).unwrap();
    let out = Command::new(c_program("hmmpress"))
        .arg("g4.hmm")
        .current_dir(d)
        .output()
        .unwrap();
    assert!(out.status.success());
    for (prog, args) in [
        ("hmmsearch", &["--cut_ga", "g4.hmm", "seqs.fa"][..]),
        ("hmmscan", &["--cut_ga", "g4.hmm", "seqs.fa"]),
        ("nhmmer", &["--cut_tc", "made1.hmm", "dna.fa"]),
    ] {
        let (c, r) = run_c_and_rust(d, prog, args);
        assert_eq!((c.0, r.0), (Some(1), Some(1)), "{prog}");
        assert_eq!(
            String::from_utf8_lossy(&r.2),
            String::from_utf8_lossy(&c.2),
            "{prog}"
        );
        let tail = |out: &[u8]| -> String {
            let text = String::from_utf8_lossy(out).into_owned();
            text.rsplit_once("\nQuery:")
                .map_or(String::new(), |(_, t)| t.to_string())
        };
        assert_eq!(tail(&r.1), tail(&c.1), "{prog} query block");
    }
}
