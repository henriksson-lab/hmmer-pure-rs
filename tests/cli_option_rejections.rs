use std::io::Write;
use std::process::Command;
use std::process::Stdio;

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

/// Run `sub args` with the Rust binary and `c_name args` with the C binary
/// (from the crate root, `stdin` piped in when given); both must exit with
/// the same status and print the same stdout and stderr, apart from the
/// `# CPU time` and `# Mc/sec` lines. Returns the Rust run.
fn assert_matches_c(
    c_name: &str,
    sub: &str,
    args: &[&str],
    stdin: Option<&[u8]>,
) -> std::process::Output {
    let run = |program: &str, sub: Option<&str>| {
        let mut cmd = Command::new(program);
        if let Some(s) = sub {
            cmd.arg(s);
        }
        let mut child = cmd
            .args(args)
            .stdin(if stdin.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        if let Some(input) = stdin {
            let _ = child.stdin.take().unwrap().write_all(input);
        }
        child.wait_with_output().unwrap()
    };
    let c = run(&format!("hmmer/src/{c_name}"), None);
    let r = run(hmmer(), Some(sub));
    let filter = |b: &[u8]| -> String {
        String::from_utf8_lossy(b)
            .lines()
            .filter(|l| !l.starts_with("# CPU time") && !l.starts_with("# Mc/sec"))
            .map(|l| format!("{l}\n"))
            .collect()
    };
    assert_eq!(
        c.status.code(),
        r.status.code(),
        "{c_name} {args:?}: exit status"
    );
    assert_eq!(
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&r.stderr),
        "{c_name} {args:?}: stderr"
    );
    assert_eq!(
        filter(&c.stdout),
        filter(&r.stdout),
        "{c_name} {args:?}: stdout"
    );
    r
}

fn write_bad_sequence_pair(dir: &tempfile::TempDir) -> (std::path::PathBuf, std::path::PathBuf) {
    let good = dir.path().join("good.fa");
    let bad = dir.path().join("bad.fa");
    std::fs::write(&good, ">q\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    std::fs::write(&bad, ">bad\nACD#EF\n").unwrap();
    (good, bad)
}

#[test]
fn search_output_file_open_failures_use_c_style_messages() {
    let dir = tempfile::tempdir().unwrap();
    let unwritable = dir.path();
    let unwritable_s = unwritable.to_str().unwrap();

    for (args, message) in [
        (
            vec![
                "search",
                "--tblout",
                unwritable_s,
                "hmmer/testsuite/20aa.hmm",
                "hmmer/testsuite/20aa-alitest.fa",
            ],
            "Failed to open tabular per-seq output file",
        ),
        (
            vec![
                "search",
                "--domtblout",
                unwritable_s,
                "hmmer/testsuite/20aa.hmm",
                "hmmer/testsuite/20aa-alitest.fa",
            ],
            "Failed to open tabular per-dom output file",
        ),
        (
            vec![
                "search",
                "--pfamtblout",
                unwritable_s,
                "hmmer/testsuite/20aa.hmm",
                "hmmer/testsuite/20aa-alitest.fa",
            ],
            "Failed to open pfam-style tabular output file",
        ),
        (
            vec![
                "search",
                "-A",
                unwritable_s,
                "hmmer/testsuite/20aa.hmm",
                "hmmer/testsuite/20aa-alitest.fa",
            ],
            "Failed to open alignment file",
        ),
        (
            vec![
                "phmmer",
                "-A",
                unwritable_s,
                "hmmer/testsuite/20aa-alitest.fa",
                "hmmer/testsuite/20aa-alitest.fa",
            ],
            "Failed to open alignment output file",
        ),
        (
            vec![
                "jackhmmer",
                "--domtblout",
                unwritable_s,
                "hmmer/testsuite/20aa-alitest.fa",
                "hmmer/testsuite/20aa-alitest.fa",
            ],
            "Failed to open tabular per-dom output file",
        ),
    ] {
        let output = Command::new(hmmer()).args(args).output().unwrap();

        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(message), "{stderr}");
        assert!(stderr.contains(unwritable_s), "{stderr}");
        assert!(stderr.contains("for writing"), "{stderr}");
    }
}

#[test]
fn hmmsearch_tformat_rejects_unknown_formats_explicitly() {
    // C: p7_Fail("%s is not a recognized sequence database file format").
    let r = assert_matches_c(
        "hmmsearch",
        "search",
        &[
            "--tformat",
            "bogus",
            "missing-query.hmm",
            "missing-targets.fa",
        ],
        None,
    );
    assert!(!r.status.success());
    // selex is an Easel format: the missing file is what fails.
    assert_matches_c(
        "hmmsearch",
        "search",
        &[
            "--tformat",
            "selex",
            "missing-query.hmm",
            "missing-targets.fa",
        ],
        None,
    );
}

#[test]
fn phmmer_qformat_tformat_reject_unknown_formats_explicitly() {
    for flag in ["--qformat", "--tformat"] {
        let r = assert_matches_c(
            "phmmer",
            "phmmer",
            &[flag, "bogus", "missing-query.fa", "missing-targets.fa"],
            None,
        );
        assert!(!r.status.success(), "phmmer accepted {flag} bogus");
    }
}

#[test]
fn jackhmmer_qformat_tformat_reject_unknown_formats_explicitly() {
    for flag in ["--qformat", "--tformat"] {
        let r = assert_matches_c(
            "jackhmmer",
            "jackhmmer",
            &[flag, "bogus", "missing-query.fa", "missing-targets.fa"],
            None,
        );
        assert!(!r.status.success(), "jackhmmer accepted {flag} bogus");
    }
}

#[test]
fn jackhmmer_accepts_then_rejects_hidden_prohibited_c_options() {
    for (args, expected) in [
        (
            vec![
                "jackhmmer",
                "--cut_ga",
                "missing-query.fa",
                "missing-targets.fa",
            ],
            "Failed to parse command line: jackhmmer does not accept a --cut-ga option",
        ),
        (
            vec![
                "jackhmmer",
                "--cut_nc",
                "missing-query.fa",
                "missing-targets.fa",
            ],
            "Failed to parse command line: jackhmmer does not accept a --cut-nc option",
        ),
        (
            vec![
                "jackhmmer",
                "--cut_tc",
                "missing-query.fa",
                "missing-targets.fa",
            ],
            "Failed to parse command line: jackhmmer does not accept a --cut-tc option",
        ),
        (
            vec![
                "jackhmmer",
                "--fast",
                "missing-query.fa",
                "missing-targets.fa",
            ],
            "Failed to parse command line: jackhmmer does not accept a --fast option",
        ),
        (
            vec![
                "jackhmmer",
                "--hand",
                "missing-query.fa",
                "missing-targets.fa",
            ],
            "Failed to parse command line: jackhmmer does not accept a --hand option",
        ),
        (
            vec![
                "jackhmmer",
                "--symfrac",
                "0.7",
                "missing-query.fa",
                "missing-targets.fa",
            ],
            "Failed to parse command line: jackhmmer does not accept a --symfrac option",
        ),
        (
            vec![
                "jackhmmer",
                "--wgiven",
                "missing-query.fa",
                "missing-targets.fa",
            ],
            "Failed to parse command line: jackhmmer does not accept a --wgiven option",
        ),
    ] {
        let output = Command::new(hmmer()).args(args).output().unwrap();
        assert!(!output.status.success());
        let combined = format!(
            "{}{}",
            String::from_utf8(output.stdout).unwrap(),
            String::from_utf8(output.stderr).unwrap()
        );
        assert!(
            combined.contains(expected),
            "{expected:?} missing from:\n{combined}"
        );
    }
}

#[test]
fn scan_qformat_rejects_unknown_formats_explicitly() {
    for (c_name, sub) in [("hmmscan", "scan"), ("nhmmscan", "nhmmscan")] {
        let r = assert_matches_c(
            c_name,
            sub,
            &[
                "--qformat",
                "bogus",
                "missing-models.hmm",
                "missing-query.fa",
            ],
            None,
        );
        assert!(!r.status.success(), "{c_name} accepted --qformat bogus");
    }
}

#[test]
fn hmmsearch_tformat_fasta_rejects_swissprot_input() {
    // C: "Parse failed (sequence file ...): Line 1: unexpected char I;
    // expected FASTA to start with >", after the query header.
    let r = assert_matches_c(
        "hmmsearch",
        "search",
        &[
            "--tformat",
            "fasta",
            "--noali",
            "hmmer/tutorial/fn3.hmm",
            "hmmer/tutorial/7LESS_DROME",
        ],
        None,
    );
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stdout).contains("Query:       fn3"));
}

#[test]
fn hmmsearch_rejects_conflicting_model_cutoffs_before_io() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--cut_ga",
            "--cut_tc",
            "missing-query.hmm",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("cannot be used with"));
}

#[test]
fn hmmscan_rejects_conflicting_model_cutoffs_before_io() {
    let output = Command::new(hmmer())
        .args([
            "scan",
            "--cut_ga",
            "--cut_nc",
            "missing-models.hmm",
            "missing-queries.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("cannot be used with"));
}

#[test]
fn nhmmer_tformat_rejects_non_fasta_explicitly() {
    for fmt in ["stockholm", "bogus"] {
        let r = assert_matches_c(
            "nhmmer",
            "nhmmer",
            &[
                "--tformat",
                fmt,
                "hmmer/tutorial/MADE1.hmm",
                "missing-targets.fa",
            ],
            None,
        );
        assert!(!r.status.success());
    }
}

#[test]
fn nhmmer_and_nhmmscan_reject_missing_bgfile() {
    let nhmmer = Command::new(hmmer())
        .args([
            "nhmmer",
            "--dna",
            "--bgfile",
            "missing-bg.txt",
            "hmmer/testsuite/3box.hmm",
            "hmmer/testsuite/3box-alitest.fa",
        ])
        .output()
        .unwrap();
    assert!(!nhmmer.status.success());
    assert!(String::from_utf8_lossy(&nhmmer.stderr).contains("couldn't open bg file"));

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
    let nhmmscan = Command::new(hmmer())
        .args([
            "nhmmscan",
            "--bgfile",
            "missing-bg.txt",
            hmmdb.to_str().unwrap(),
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(!nhmmscan.status.success());
    assert!(String::from_utf8_lossy(&nhmmscan.stderr).contains("couldn't open bg file"));
}

#[test]
fn nhmmer_rejects_max_with_fmindex_targets() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dna_target.fm");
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

    for args in [
        vec![
            "nhmmer",
            "--max",
            "--tformat",
            "fmindex",
            "hmmer/tutorial/MADE1.hmm",
            db.to_str().unwrap(),
        ],
        vec![
            "nhmmer",
            "--max",
            "hmmer/tutorial/MADE1.hmm",
            db.to_str().unwrap(),
        ],
    ] {
        let explicit = args.contains(&"--tformat");
        let output = Command::new(hmmer()).args(args).output().unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        // nhmmer.c:741-746: the message depends on whether fmindex was given.
        let expected = if explicit {
            "--max flag is incompatible with the fmindex target type"
        } else {
            "Failed to autodetect target sequence format; --max flag is compatible only with sequence formats"
        };
        assert!(stderr.contains(expected), "{stderr}");
    }
}

#[test]
fn nhmmer_qformat_rejects_unknown_query_format() {
    let r = assert_matches_c(
        "nhmmer",
        "nhmmer",
        &[
            "--qformat",
            "bogus",
            "missing-query.fa",
            "missing-targets.fa",
        ],
        None,
    );
    assert!(
        String::from_utf8_lossy(&r.stderr).contains("bogus is not a recognized input file format")
    );
}

#[test]
fn nhmmer_qformat_rejects_explicit_hmm_like_c() {
    let r = assert_matches_c(
        "nhmmer",
        "nhmmer",
        &[
            "--qformat",
            "hmm",
            "missing-query.hmm",
            "missing-targets.fa",
        ],
        None,
    );
    assert!(!r.status.success());
}

#[test]
fn nhmmer_autodetect_rejects_ambiguous_same_length_fasta_query() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("ambiguous.fa");
    std::fs::write(&query, ">q1\nGAATTC\n>q2\nGAATTC\n").unwrap();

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

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(
            "Query file type could be either aligned or unaligned; please specify (--qformat [afa|fasta])"
        ),
        "{stderr}"
    );
}

#[test]
fn nhmmer_qformat_afa_rejects_unequal_aligned_fasta_rows() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("bad.afa");
    std::fs::write(&query, ">q1\nGAATTC\n>q2\nGAATT\n").unwrap();
    // C: "Error reading msa from the aligned FASTA-formatted file ... (7)".
    let r = assert_matches_c(
        "nhmmer",
        "nhmmer",
        &[
            "--qformat",
            "afa",
            "--dna",
            "--noali",
            query.to_str().unwrap(),
            "hmmer/testsuite/ecori.fa",
        ],
        None,
    );
    assert!(!r.status.success());
}

#[test]
fn nhmmer_requires_qformat_for_non_hmm_query_stdin() {
    let output = run_with_stdin(
        &["nhmmer", "-", "hmmer/testsuite/ecori.fa"],
        b"# STOCKHOLM 1.0\n#=GF ID q\nq1 GAATTC\n//\n",
    );

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr
            .contains("Must specify query file format (--qformat) to read <query file> from stdin"),
        "{stderr}"
    );
}

#[test]
fn nhmmer_tformat_fasta_rejects_non_fasta_target_without_panic() {
    let r = assert_matches_c(
        "nhmmer",
        "nhmmer",
        &[
            "--tformat",
            "fasta",
            "--noali",
            "hmmer/testsuite/ecori.hmm",
            "hmmer/easel/formats/genbank",
        ],
        None,
    );
    assert!(!r.status.success());
    assert!(!String::from_utf8_lossy(&r.stderr).contains("panicked"));
}

#[test]
fn fasta_headers_require_nonempty_names() {
    let dir = tempfile::tempdir().unwrap();
    let blank = dir.path().join("blank-name.fa");
    std::fs::write(&blank, ">\nACDEFGHIK\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "search",
            "--noali",
            "hmmer/testsuite/20aa.hmm",
            blank.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("no FASTA name found"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

#[test]
fn nhmmer_rejects_conflicting_alphabet_assertions_before_io() {
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--dna",
            "--rna",
            "missing-query.hmm",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("options --dna and --rna are mutually exclusive"));
}

#[test]
fn nhmmer_rejects_invalid_window_length_before_io() {
    for subcmd in ["nhmmer", "nhmmscan"] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--w_length",
                "3",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted --w_length 3");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("Invalid window length value"), "{stderr}");
    }
}

#[test]
fn nhmmer_rejects_invalid_window_beta_before_io() {
    for subcmd in ["nhmmer", "nhmmscan"] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--w_beta=-0.1",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted --w_beta -0.1");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("Invalid window-length beta value"),
            "{stderr}"
        );
    }
}

#[test]
fn search_commands_reject_text_width_conflicts_before_io() {
    for subcmd in ["search", "nhmmer"] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--notextw",
                "--textw",
                "120",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(
            !output.status.success(),
            "{subcmd} accepted --notextw --textw"
        );
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("cannot be used with"), "{stderr}");
    }
}

#[test]
fn commands_reject_too_narrow_text_width_before_io() {
    for subcmd in ["search", "scan", "nhmmer", "nhmmscan", "phmmer"] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--textw",
                "80",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted --textw 80");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("120"), "{stderr}");
    }
}

#[test]
fn nhmmer_rejects_conflicting_strand_options_before_io() {
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--watson",
            "--crick",
            "missing-query.hmm",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("cannot be used with"));
}

#[test]
fn search_commands_reject_threshold_conflicts_before_io() {
    for subcmd in ["search", "scan", "nhmmer", "phmmer", "jackhmmer"] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "-E",
                "1",
                "-T",
                "10",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted -E with -T");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("cannot be used with"), "{stderr}");
    }

    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--cut_ga",
            "missing-query.fa",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!stderr.contains("unexpected argument"), "{stderr}");
}

#[test]
fn search_commands_reject_nonpositive_evalue_space_before_io() {
    for subcmd in [
        "search",
        "scan",
        "nhmmer",
        "nhmmscan",
        "phmmer",
        "jackhmmer",
    ] {
        let output = Command::new(hmmer())
            .args([subcmd, "-E", "0", "missing-query.hmm", "missing-targets.fa"])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted -E 0");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("value must be > 0"), "{stderr}");
    }

    for subcmd in [
        "search",
        "scan",
        "nhmmer",
        "nhmmscan",
        "phmmer",
        "jackhmmer",
    ] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--domZ",
                "0",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted --domZ 0");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("value must be > 0"), "{stderr}");
    }
}

#[test]
fn nucleotide_model_cutoffs_conflict_with_domain_threshold_options() {
    for command in ["nhmmer", "nhmmscan"] {
        for flag in ["--domE", "--domT", "--incdomE", "--incdomT"] {
            let output = Command::new(hmmer())
                .args([command, "--cut_ga", flag, "1", "models.hmm", "queries.fa"])
                .output()
                .unwrap();
            assert!(!output.status.success(), "{command} accepted {flag}");
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(stderr.contains("cannot be used with"), "{stderr}");
        }
    }
}

#[test]
fn nhmmer_rejects_invalid_block_length_before_io() {
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--block_length",
            "49999",
            "missing-query.hmm",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("value must be >= 50000"), "{stderr}");
}

#[test]
fn nhmmer_hidden_bias_windows_preserve_c_conflicts() {
    for subcmd in ["nhmmer", "nhmmscan"] {
        for conflict in ["--max", "--nobias"] {
            let output = Command::new(hmmer())
                .args([
                    subcmd,
                    "--B1",
                    "111",
                    conflict,
                    "missing-query.hmm",
                    "missing-targets.fa",
                ])
                .output()
                .unwrap();

            assert!(
                !output.status.success(),
                "{subcmd} accepted --B1 with {conflict}"
            );
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(stderr.contains("cannot be used with"), "{stderr}");
        }
    }
}

#[test]
fn search_commands_reject_filter_and_cutoff_conflicts_before_io() {
    for subcmd in [
        "search",
        "scan",
        "nhmmer",
        "nhmmscan",
        "phmmer",
        "jackhmmer",
    ] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--max",
                "--F1",
                "0.1",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted --max --F1");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("cannot be used with"), "{stderr}");
    }

    for subcmd in ["search", "scan", "nhmmer", "nhmmscan"] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--cut_ga",
                "-E",
                "1",
                "missing-query.hmm",
                "missing-targets.fa",
            ])
            .output()
            .unwrap();

        assert!(!output.status.success(), "{subcmd} accepted --cut_ga -E");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("cannot be used with"), "{stderr}");
    }
}

#[test]
fn search_commands_fail_on_missing_requested_model_cutoffs() {
    let output = Command::new(hmmer())
        .args([
            "search",
            "--cut_ga",
            "hmmer/testsuite/20aa.hmm",
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("GA bit thresholds unavailable on model test"),
        "{stderr}"
    );

    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--cut_ga",
            "hmmer/tutorial/MADE1.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("GA bit thresholds unavailable on model MADE1"),
        "{stderr}"
    );
}

#[test]
fn phmmer_and_jackhmmer_reject_gap_probability_ranges_before_io() {
    for subcmd in ["phmmer", "jackhmmer"] {
        for (flag, value) in [("--popen", "0.5"), ("--pextend", "1")] {
            let output = Command::new(hmmer())
                .args([
                    subcmd,
                    flag,
                    value,
                    "missing-query.fa",
                    "missing-targets.fa",
                ])
                .output()
                .unwrap();

            assert!(!output.status.success(), "{subcmd} accepted {flag} {value}");
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(stderr.contains("must be"), "{stderr}");
        }
    }
}

#[test]
fn phmmer_rejects_unknown_substitution_matrix_before_io() {
    let output = Command::new(hmmer())
        .args([
            "phmmer",
            "--mx",
            "NO_SUCH_MATRIX",
            "missing-query.fa",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("no matrix named NO_SUCH_MATRIX is available as a built-in"),
        "{stderr}"
    );
}

#[test]
fn jackhmmer_rejects_unknown_substitution_matrix_before_io() {
    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "--mx",
            "NO_SUCH_MATRIX",
            "missing-query.fa",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("no matrix named NO_SUCH_MATRIX is available as a built-in"),
        "{stderr}"
    );
}

#[test]
fn jackhmmer_rejects_zero_iterations_before_io() {
    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "-N",
            "0",
            "missing-query.fa",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("value must be > 0"));
}

#[test]
fn phmmer_and_jackhmmer_reject_too_narrow_text_width_before_io() {
    for subcmd in ["phmmer", "jackhmmer"] {
        let output = Command::new(hmmer())
            .args([
                subcmd,
                "--textw",
                "119",
                "missing-query.fa",
                "missing-target.fa",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{subcmd} accepted --textw 119");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("--textw must be >= 120"), "{stderr}");
    }
}

#[test]
fn protein_searches_reject_two_stdin_roles_before_opening_inputs() {
    for (command, query) in [("hmmsearch", "hmmfile"), ("phmmer", "seqfile")] {
        let output = run_with_stdin(&[command, "-", "-"], b"");
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stderr.is_empty());
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            stdout.starts_with(&format!(
                "Either <{query}> or <seqdb> may be '-' (to read from stdin), but not both.\nUsage: {command}"
            )),
            "{stdout}"
        );
    }
}

#[test]
fn phmmer_rejects_unrewindable_stdin() {
    let target = std::fs::read("hmmer/testsuite/20aa-alitest.fa").unwrap();
    let output = run_with_stdin(&["phmmer", "hmmer/testsuite/20aa-alitest.fa", "-"], &target);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("isn't rewindable"), "{stderr}");
}

#[test]
fn jackhmmer_rejects_target_stdin() {
    // C rejects `-` as <seqdb> on the command line (with its usage); Rust
    // reports the C message for a database that cannot be rewound.
    let target = std::fs::read("hmmer/testsuite/20aa-alitest.fa").unwrap();
    let output = run_with_stdin(
        &["jackhmmer", "hmmer/testsuite/20aa-alitest.fa", "-"],
        &target,
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("isn't rewindable; jackhmmer requires that it is"),
        "{stderr}"
    );
}

#[test]
fn hmmpgmd_master_accepts_both_served_databases_at_parse_time() {
    // C `hmmpgmd.c`: `--seqdb` and `--hmmdb` are NOT mutually exclusive (each
    // has `incomp = "--worker"` only); the canonical master invocation
    // `--master --seqdb X --hmmdb Y` is explicitly supported. So clap must NOT
    // reject this combination with a conflict error.
    let output = Command::new(hmmer())
        .args([
            "pgmd",
            "--master",
            "--hmmdb",
            "missing.hmm",
            "--seqdb",
            "missing.fa",
            "--port",
            "9",
        ])
        .output()
        .unwrap();

    let stderr = String::from_utf8(output.stderr).unwrap();
    // Must not be rejected by clap's conflict machinery.
    assert!(
        !stderr.contains("cannot be used with"),
        "--seqdb/--hmmdb must not be mutually exclusive: {stderr}"
    );
}

#[test]
fn hmmpgmd_requires_served_database() {
    let output = Command::new(hmmer())
        .args(["pgmd", "--port", "51371"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("hmmpgmd requires --hmmdb or --seqdb"),
        "{stderr}"
    );
}

#[test]
fn hmmpgmd_rejects_master_worker_conflict() {
    let output = Command::new(hmmer())
        .args(["pgmd", "--master", "--worker", "127.0.0.1"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("cannot be used with"), "{stderr}");
}

#[test]
fn hmmpgmd_worker_rejects_served_databases() {
    // C `hmmpgmd.c` declares `--seqdb` and `--hmmdb` `incomp = "--worker"`:
    // a worker gets its databases from the master's HMMD_CMD_INIT.
    for db in ["--hmmdb", "--seqdb"] {
        let output = Command::new(hmmer())
            .args(["pgmd", "--worker", "127.0.0.1", db, "missing"])
            .output()
            .unwrap();

        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("cannot be used with"), "{stderr}");
    }
}

#[test]
fn hmmpgmd_worker_accepts_c_sizing_options_before_socket_failure() {
    let output = Command::new(hmmer())
        .args([
            "pgmd",
            "--worker",
            "127.0.0.1",
            "--cpu",
            "1",
            "--wport",
            "51372",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!stderr.contains("unexpected argument"), "{stderr}");
    assert!(
        stderr.contains("Cannot connect to master worker port"),
        "{stderr}"
    );
}

#[test]
fn hmmpgmd_rejects_out_of_range_ports() {
    // C `hmmpgmd.c`: `--cport`/`--wport` carry range "49151<n<65536", so the
    // valid range is 49152..=65535. Values on or outside the exclusive bounds
    // (80, 49151, 65536, 70000) are rejected at parse time. Audit M2 / 01-cli-args.
    for (flag, value) in [
        ("--cport", "80"),
        ("--cport", "49151"),
        ("--cport", "65536"),
        ("--wport", "49151"),
        ("--wport", "65536"),
        ("--wport", "70000"),
        ("--port", "1024"),
    ] {
        let output = Command::new(hmmer())
            .args(["pgmd", "--master", flag, value, "--seqdb", "missing.fa"])
            .output()
            .unwrap();
        assert!(
            !output.status.success(),
            "{flag} {value} should be rejected"
        );
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("range 49151<n<65536"),
            "{flag} {value}: {stderr}"
        );
    }
}

#[test]
fn hmmpgmd_accepts_in_range_ports() {
    // The valid boundary values 49152 and 65535 parse successfully; failure
    // happens later (loading the missing DB), not at the port range check.
    for value in ["49152", "65535"] {
        let output = Command::new(hmmer())
            .args([
                "pgmd",
                "--master",
                "--cport",
                value,
                "--seqdb",
                "missing.fa",
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            !stderr.contains("range 49151<n<65536"),
            "--cport {value} must be accepted: {stderr}"
        );
    }
}

#[test]
fn hmmsim_rejects_conflicting_scoring_modes_before_io() {
    let output = Command::new(hmmer())
        .args(["sim", "--vit", "--fwd", "missing.hmm"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr
        .contains("hmmsim scoring options --vit, --fwd, --hyb, and --msv are mutually exclusive"));
}

#[test]
fn hmmsim_rejects_zero_sample_or_length_before_io() {
    let output = Command::new(hmmer())
        .args(["sim", "-N", "0", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("-N must be > 0"));

    let output = Command::new(hmmer())
        .args(["sim", "-L", "0", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("-L must be > 0"));
}

#[test]
fn hmmsim_rejects_invalid_nu_before_io() {
    let output = Command::new(hmmer())
        .args(["sim", "--nu", "3.0", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--nu is only supported with --msv"));

    let output = Command::new(hmmer())
        .args(["sim", "--msv", "--nu", "0.9", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--nu must be finite and >= 1.0"));

    let output = Command::new(hmmer())
        .args(["sim", "--msv", "--fast", "--nu", "3.0", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--nu cannot be used with --fast"));
}

#[test]
fn hmmsim_rejects_missing_required_flags_before_io() {
    let output = Command::new(hmmer())
        .args(["sim", "--afile", "align.tsv", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--afile requires -a"));

    let output = Command::new(hmmer())
        .args(["sim", "--pthresh", "0.02", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--pthresh requires --ffile"));

    let output = Command::new(hmmer())
        .args(["sim", "-a", "--fwd", "missing.hmm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("-a requires Viterbi scoring"));
}

#[test]
fn hmmsim_rejects_invalid_calibration_options_before_io() {
    // C: --EmL/--EmN/--EvL/--EvN/--EfL/--EfN are eslARG_INT with range "n>0".
    // (--tpoints, --tmin, --tmax carry NO range in C — see the acceptance test
    // hmmsim_accepts_unranged_tail_options_like_c below.)
    for option in ["--EmL", "--EmN", "--EvL", "--EvN", "--EfL", "--EfN"] {
        let output = Command::new(hmmer())
            .args(["sim", option, "0", "missing.hmm"])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{option}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("value must be > 0"), "{option}: {stderr}");
    }

    for bad in ["0", "1"] {
        let output = Command::new(hmmer())
            .args(["sim", "--Eft", bad, "missing.hmm"])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{bad}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("value must be > 0 and < 1"),
            "{bad}: {stderr}"
        );
    }
}

#[test]
fn hmmsim_accepts_unranged_tail_options_like_c() {
    // C hmmsim.c: --tmin/--tmax are eslARG_REAL and --tpoints is eslARG_INT, all
    // with range NULL (no constraint). The bundled C binary accepts --tmin 0,
    // --tmax 0, and --tpoints 0 (verified by running hmmer/src/hmmsim). Rust must
    // not reject them at parse/validation time. Use --fwd so the forward tail
    // path actually consumes these options, and a real model so the run reaches IO.
    for arg in [
        vec!["sim", "--fwd", "--tmin", "0", "hmmer/tutorial/fn3.hmm"],
        vec!["sim", "--fwd", "--tmax", "0", "hmmer/tutorial/fn3.hmm"],
        vec!["sim", "--fwd", "--tpoints", "0", "hmmer/tutorial/fn3.hmm"],
        vec![
            "sim",
            "--fwd",
            "--tmin",
            "0",
            "-N",
            "10",
            "-L",
            "10",
            "hmmer/tutorial/fn3.hmm",
        ],
    ] {
        let output = Command::new(hmmer()).args(&arg).output().unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        // Must not be rejected for being out of range / non-positive.
        assert!(
            !stderr.contains("value must be"),
            "{arg:?} should not be rejected by a positivity guard: {stderr}"
        );
        assert!(
            !stderr.contains("takes integer arg") && !stderr.contains("invalid"),
            "{arg:?} should parse: {stderr}"
        );
    }
}

#[test]
fn hmmsim_rejects_conflicting_alignment_styles_before_io() {
    // C hmmsim.c STYLES = "--fs,--sw,--ls,--s" is a mutually-exclusive toggle group.
    for pair in [["--fs", "--sw"], ["--ls", "--s"], ["--fs", "--ls"]] {
        let output = Command::new(hmmer())
            .args(["sim", pair[0], pair[1], "missing.hmm"])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{pair:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("alignment options --fs, --sw, --ls, and --s are mutually exclusive"),
            "{pair:?}: {stderr}"
        );
    }
}

#[test]
fn hmmsim_rejects_a_without_viterbi_scoring() {
    // C hmmsim.c: -a has reqs "--vit". With another algorithm selected (which
    // toggles --vit off), C errors. (-a alone is fine because --vit is the
    // default-on algorithm.)
    for algo in ["--fwd", "--hyb", "--msv"] {
        let output = Command::new(hmmer())
            .args(["sim", "-a", algo, "missing.hmm"])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{algo}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("-a requires Viterbi scoring"),
            "{algo}: {stderr}"
        );
    }
}

#[test]
fn makehmmerdb_rejects_invalid_index_options_before_io() {
    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--bin_length",
            "33",
            "missing.fa",
            "out.hmmerdb",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--bin_length must be a power of 2"));

    let output = Command::new(hmmer())
        .args(["makehmmerdb", "--sa_freq", "0", "missing.fa", "out.hmmerdb"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--sa_freq must be a power of 2"));

    let output = Command::new(hmmer())
        .args([
            "makehmmerdb",
            "--cstream",
            "--container",
            "missing.fa",
            "out.hmmerdb",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--cstream and --container are mutually exclusive"));
}

#[test]
fn hmmconvert_rejects_conflicting_ascii_binary_before_io() {
    let output = Command::new(hmmer())
        .args(["convert", "-a", "-b", "missing.hmm"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    // C rejects the -a/-b/-2 toggle group at parse time ("Options -a and -b
    // conflict, toggling each other."); the Rust port enforces the same
    // mutual exclusion via clap's conflicts_with.
    assert!(stderr.contains("cannot be used with"));
    assert!(stderr.contains("-a") && stderr.contains("-b"));
}

#[test]
fn hmmconvert_unknown_outfmt_fails_explicitly_before_io() {
    let output = Command::new(hmmer())
        .args(["convert", "--outfmt", "4/a", "missing.hmm"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("No such 3.x output format code 4/a"));
}

#[test]
fn hmmconvert_hmmer2_output_is_supported_and_fails_only_on_missing_input() {
    // `-2` (HMMER2 ASCII output) is now implemented; a missing input file must
    // fail with a file-read error, NOT the old "unsupported" rejection.
    let output = Command::new(hmmer())
        .args(["convert", "-2", "missing.hmm"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        !stderr.contains("intentionally unsupported"),
        "stderr: {stderr}"
    );
    assert!(
        stderr
            .contains("File existence/permissions problem in trying to open HMM file missing.hmm"),
        "stderr: {stderr}"
    );
}

#[test]
fn truncated_hmmer2_ascii_input_reports_missing_model_body() {
    let dir = tempfile::tempdir().unwrap();
    let hmm = dir.path().join("legacy.hmm");
    std::fs::write(&hmm, "HMMER2.0\nNAME  legacy\n//\n").unwrap();

    // The sequence file is opened first, as in C.
    let output = Command::new(hmmer())
        .args([
            "search",
            hmm.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    // hmmsearch.c:588 names the file, not the parser's reason.
    assert!(stderr.contains("bad file format in HMM file"), "{stderr}");
}

#[test]
fn search_commands_reject_empty_sequence_input() {
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty.fa");
    std::fs::write(&empty, "").unwrap();
    // C: "Sequence file %s is empty or misformatted"; nhmmer then tries an
    // FM index: "Failed to autodetect format for target sequence database".
    assert_matches_c(
        "hmmsearch",
        "search",
        &["hmmer/tutorial/fn3.hmm", empty.to_str().unwrap()],
        None,
    );
    assert_matches_c(
        "nhmmer",
        "nhmmer",
        &["hmmer/tutorial/MADE1.hmm", empty.to_str().unwrap()],
        None,
    );
}

#[test]
fn nhmmscan_rejects_empty_sequence_input() {
    let dir = tempfile::tempdir().unwrap();
    let hmmdb = dir.path().join("made1.hmm");
    std::fs::copy("hmmer/tutorial/MADE1.hmm", &hmmdb).unwrap();
    let press = Command::new("hmmer/src/hmmpress")
        .arg(hmmdb.to_str().unwrap())
        .output()
        .unwrap();
    assert!(press.status.success());
    let empty = dir.path().join("empty.fa");
    std::fs::write(&empty, "").unwrap();
    let r = assert_matches_c(
        "nhmmscan",
        "nhmmscan",
        &[hmmdb.to_str().unwrap(), empty.to_str().unwrap()],
        None,
    );
    assert!(!r.status.success());
}

#[test]
fn nhmmer_rejects_amino_hmm_without_panic() {
    let output = Command::new(hmmer())
        .args([
            "nhmmer",
            "--noali",
            "hmmer/testsuite/20aa.hmm",
            "hmmer/tutorial/dna_target.fa",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Invalid alphabet type in query for nhmmer"),
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
}

#[test]
fn nhmmer_rna_assertion_rejects_dna_hmm() {
    // C: p7_hmmfile_Read with an RNA alphabet fails with eslEINCOMPAT.
    let r = assert_matches_c(
        "nhmmer",
        "nhmmer",
        &[
            "--rna",
            "--noali",
            "hmmer/testsuite/ecori.hmm",
            "hmmer/testsuite/ecori.fa",
        ],
        None,
    );
    assert!(!r.status.success());
}

#[test]
fn phmmer_rejects_empty_sequence_input() {
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty.fa");
    std::fs::write(&empty, "").unwrap();
    for args in [
        [empty.to_str().unwrap(), "hmmer/testsuite/20aa-alitest.fa"],
        ["hmmer/testsuite/20aa-alitest.fa", empty.to_str().unwrap()],
    ] {
        let r = assert_matches_c("phmmer", "phmmer", &args, None);
        assert!(!r.status.success());
    }
}

#[test]
fn sequence_commands_reject_malformed_records_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let (good, bad) = write_bad_sequence_pair(&dir);
    let good = good.to_string_lossy().into_owned();
    let bad = bad.to_string_lossy().into_owned();

    // C: "Parse failed (sequence file ...):\nLine 2: illegal character #".
    for (c_name, sub, args) in [
        ("phmmer", "phmmer", vec![bad.as_str(), good.as_str()]),
        ("phmmer", "phmmer", vec![good.as_str(), bad.as_str()]),
        (
            "hmmalign",
            "align",
            vec!["hmmer/testsuite/20aa.hmm", bad.as_str()],
        ),
        (
            "jackhmmer",
            "jackhmmer",
            vec!["-N", "1", bad.as_str(), good.as_str()],
        ),
    ] {
        let r = assert_matches_c(c_name, sub, &args, None);
        assert!(!r.status.success(), "{c_name} {args:?} succeeded");
        assert!(String::from_utf8_lossy(&r.stderr).contains("illegal character #"));
    }

    let hmmdb = dir.path().join("models.hmm");
    std::fs::copy("hmmer/tutorial/fn3.hmm", &hmmdb).unwrap();
    let press = Command::new("hmmer/src/hmmpress")
        .arg(hmmdb.to_str().unwrap())
        .output()
        .unwrap();
    assert!(press.status.success());
    let r = assert_matches_c("hmmscan", "scan", &[hmmdb.to_str().unwrap(), &bad], None);
    assert!(!r.status.success());
}

#[test]
fn hmmalign_empty_hmm_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let hmm = dir.path().join("empty.hmm");
    let seq = dir.path().join("seq.fa");
    std::fs::write(&hmm, "").unwrap();
    std::fs::write(&seq, ">s\nACDE\n").unwrap();

    let output = Command::new(hmmer())
        .args(["align", hmm.to_str().unwrap(), seq.to_str().unwrap()])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("File exists, but appears to be empty?"),
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"));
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
fn hmmalign_rejects_double_stdin_before_reading() {
    let output = run_with_stdin(&["align", "-", "-"], b"");

    assert!(!output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("Either <hmmfile> or <seqfile> may be '-'"));
    assert!(!stderr.contains("panicked"));
}

#[test]
fn hmmbuild_rejects_stdout_hmm_and_requires_informat_for_stdin_alignment() {
    let output = Command::new(hmmer())
        .args(["build", "-", "hmmer/testsuite/20aa.sto"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("cannot write <hmmfile_out> to stdout"));

    let output = run_with_stdin(&["build", "missing-output.hmm", "-"], b"");
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Must specify --informat"));
}

#[test]
fn hmmfetch_rejects_invalid_stdin_combinations() {
    let output = run_with_stdin(&["fetch", "--index", "-"], b"");
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("Can't use - with --index"));

    let output = run_with_stdin(&["fetch", "-f", "-", "-"], b"");
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("Either <hmmfile> or <keyfile> can be - but not both"));
}

#[test]
fn hmmfetch_index_rejects_records_rejected_by_full_parser() {
    let dir = tempfile::tempdir().unwrap();
    let hmm = dir.path().join("incomplete.hmm");
    std::fs::write(&hmm, b"HMMER3/f\nNAME  bad\nLENG  1\n//\n").unwrap();

    let output = Command::new(hmmer())
        .args(["fetch", "--index", hmm.to_str().unwrap()])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("bad file format in HMM file"), "{stderr}");
    assert!(!hmmer_pure_rs::ssi::path_with_appended_suffix(&hmm, ".ssi").exists());
}

#[test]
fn alimask_requires_informat_for_stdin_alignment() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("masked.sto");
    let output = run_with_stdin(
        &["alimask", "--alirange", "1..2", "-", out.to_str().unwrap()],
        b"",
    );

    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Must specify --informat"));
}

#[test]
fn alimask_rejects_invalid_ranges_and_mask_lengths() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("masked.sto");

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--alirange",
            "21..22",
            "hmmer/testsuite/20aa.sto",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("exceeds alignment length"));

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--alirange",
            "1..2",
            "--modelmask",
            "mmm",
            "hmmer/testsuite/20aa.sto",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("does not match alignment length"));

    let no_rf = dir.path().join("no-rf.sto");
    std::fs::write(&no_rf, b"# STOCKHOLM 1.0\ns1 ACDE\ns2 ACDE\n//\n").unwrap();
    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--amino",
            "--hand",
            "--modelrange",
            "1..2",
            no_rf.to_str().unwrap(),
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("required for --hand"));
}

#[test]
fn alimask_rejects_missing_or_unsupported_modes_before_io() {
    let output = Command::new(hmmer())
        .args(["alimask", "missing.sto", "out.sto"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(
        "Must specify mask range with --modelrange, --alirange, --model2ali, or --ali2model"
    ));

    let output = Command::new(hmmer())
        .args(["alimask", "--alirange", "1..3", "hmmer/testsuite/20aa.sto"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("requires <postmsafile>"));
}

#[test]
fn alimask_rejects_conflicting_weighting_options() {
    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--wpb",
            "--wnone",
            "--ali2model",
            "1..1",
            "hmmer/testsuite/20aa.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--wpb"));
    assert!(stderr.contains("--wnone"));

    let output = Command::new(hmmer())
        .args([
            "alimask",
            "--wid",
            "0.8",
            "--ali2model",
            "1..1",
            "hmmer/testsuite/20aa.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--wid"));
    assert!(stderr.contains("--wblosum"));
}

#[test]
fn hmmbuild_rejects_conflicting_weighting_options_and_stray_wid() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("input.sto");
    let hmm_out = dir.path().join("out.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\ns1 ACDEFGHIKLM\ns2 ACDEYGHIKLM\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--wpb",
            "--wgsc",
            "--amino",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--wpb"));
    assert!(stderr.contains("--wgsc"));

    let output = Command::new(hmmer())
        .args([
            "build",
            "--wid",
            "0.8",
            "--amino",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--wid"));
    assert!(stderr.contains("--wblosum"));
}

#[test]
fn hmmbuild_rejects_conflicting_effective_number_options_and_stray_eid() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("input.sto");
    let hmm_out = dir.path().join("out.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\ns1 ACDEFGHIKLM\ns2 ACDEYGHIKLM\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--eent",
            "--eclust",
            "--amino",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--eent"));
    assert!(stderr.contains("--eclust"));

    let output = Command::new(hmmer())
        .args([
            "build",
            "--eent",
            "--eentexp",
            "--amino",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--eent"), "{stderr}");
    assert!(stderr.contains("--eentexp"), "{stderr}");

    let output = Command::new(hmmer())
        .args([
            "jackhmmer",
            "--eent",
            "--eentexp",
            "missing-query.fa",
            "missing-targets.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--eent"), "{stderr}");
    assert!(stderr.contains("--eentexp"), "{stderr}");

    let output = Command::new(hmmer())
        .args([
            "build",
            "--eid",
            "0.8",
            "--amino",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--eid"));
    assert!(stderr.contains("--eclust"));
}

#[test]
fn hmmbuild_rejects_hand_without_rf_and_invalid_architecture_options() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("no-rf.sto");
    let hmm_out = dir.path().join("out.hmm");
    std::fs::write(&sto, b"# STOCKHOLM 1.0\ns1 ACDE\ns2 ACDE\n//\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--hand",
            "--amino",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("RF line"));

    let output = Command::new(hmmer())
        .args([
            "build",
            "--hand",
            "--fast",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    // C: --fast/--hand are a toggle group (rejected at parse time); the Rust
    // port enforces this via clap's conflicts_with.
    assert!(stderr.contains("cannot be used with"));
    assert!(stderr.contains("--fast") || stderr.contains("--hand"));

    let output = Command::new(hmmer())
        .args([
            "build",
            "--symfrac",
            "1.5",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    // C: "Option --symfrac takes real-valued arg in range 0<=x<=1; got 1.5".
    // The Rust port enforces the same 0<=x<=1 range via a clap value_parser.
    assert!(stderr.contains("--symfrac") && stderr.contains("1.5"));

    let output = Command::new(hmmer())
        .args([
            "build",
            "--fragthresh",
            "1.5",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--fragthresh") && stderr.contains("1.5"));
}

#[test]
fn hmmbuild_rejects_conflicting_prior_options() {
    let dir = tempfile::tempdir().unwrap();
    let hmm_out = dir.path().join("out.hmm");
    let output = Command::new(hmmer())
        .args([
            "build",
            "--pnone",
            "--plaplace",
            hmm_out.to_str().unwrap(),
            "hmmer/tutorial/globins4.sto",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("--pnone"));
    assert!(stderr.contains("--plaplace"));
}

#[test]
fn hmmbuild_rejects_invalid_calibration_options_before_io() {
    for option in ["--EmL", "--EmN", "--EvL", "--EvN", "--EfL", "--EfN"] {
        let output = Command::new(hmmer())
            .args([
                "build",
                option,
                "0",
                "missing-output.hmm",
                "missing-input.sto",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{option}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("value must be > 0"), "{option}: {stderr}");
    }

    for bad in ["0", "1"] {
        let output = Command::new(hmmer())
            .args([
                "build",
                "--Eft",
                bad,
                "missing-output.hmm",
                "missing-input.sto",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{bad}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("value must be > 0 and < 1"),
            "{bad}: {stderr}"
        );
    }
}

#[test]
fn hmmbuild_rejects_invalid_window_and_maxinsert_options_before_io() {
    let output = Command::new(hmmer())
        .args([
            "build",
            "--w_length",
            "3",
            "missing-output.hmm",
            "missing-input.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("Invalid window length value"), "{stderr}");

    let output = Command::new(hmmer())
        .args([
            "build",
            "--w_beta=-0.1",
            "missing-output.hmm",
            "missing-input.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Invalid window-length beta value"),
        "{stderr}"
    );

    let output = Command::new(hmmer())
        .args([
            "build",
            "--maxinsertlen",
            "4",
            "missing-output.hmm",
            "missing-input.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("value must be >= 5"), "{stderr}");
}

#[test]
fn hmmbuild_rejects_invalid_singlemx_options_before_io() {
    let output = Command::new(hmmer())
        .args([
            "build",
            "--mx",
            "UNKNOWN",
            "--singlemx",
            "missing-output.hmm",
            "missing-input.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("no matrix named UNKNOWN is available as a built-in"),
        "{stderr}"
    );

    let output = Command::new(hmmer())
        .args([
            "build",
            "--mxfile",
            "missing-custom.mx",
            "--singlemx",
            "missing-output.hmm",
            "missing-input.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Failed to find or open matrix file missing-custom.mx"),
        "{stderr}"
    );

    for option in ["--mx", "--mxfile"] {
        let mut args = vec!["build", option];
        args.push(if option == "--mxfile" {
            "custom.mx"
        } else {
            "PAM30"
        });
        args.extend(["missing-output.hmm", "missing-input.sto"]);
        let output = Command::new(hmmer()).args(args).output().unwrap();
        assert!(!output.status.success(), "{option}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("currently require --singlemx"), "{stderr}");
    }
}

#[test]
fn hmmbuild_rejects_mx_and_mxfile_together() {
    let output = Command::new(hmmer())
        .args([
            "build",
            "--singlemx",
            "--mx",
            "BLOSUM62",
            "--mxfile",
            "custom.mx",
            "missing-output.hmm",
            "missing-input.sto",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("cannot be used with") || stderr.contains("conflicts with"),
        "{stderr}"
    );
}

#[test]
fn hmmalign_rejects_multi_hmm_input() {
    let dir = tempfile::tempdir().unwrap();
    let multi_hmm = dir.path().join("multi.hmm");
    let one = std::fs::read("hmmer/testsuite/20aa.hmm").unwrap();
    let mut both = one.clone();
    both.extend_from_slice(&one);
    std::fs::write(&multi_hmm, both).unwrap();

    let output = Command::new(hmmer())
        .args([
            "align",
            multi_hmm.to_str().unwrap(),
            "hmmer/testsuite/20aa-alitest.fa",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("does not contain just one HMM"));
}

#[test]
fn hmmbuild_rejects_name_for_alignment_database() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("multi.sto");
    let hmm_out = dir.path().join("out.hmm");
    std::fs::write(
        &sto,
        b"# STOCKHOLM 1.0\n#=GF ID a\ns1 ACDE\n//\n# STOCKHOLM 1.0\n#=GF ID b\ns1 ACDE\n//\n",
    )
    .unwrap();

    let output = Command::new(hmmer())
        .args([
            "build",
            "--amino",
            "-n",
            "forced",
            hmm_out.to_str().unwrap(),
            sto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("can't use -n with an alignment database"));
}

#[test]
fn hmmbuild_rejects_ambiguous_short_alphabet_without_assertion() {
    let dir = tempfile::tempdir().unwrap();
    let sto = dir.path().join("short.sto");
    let hmm_out = dir.path().join("short.hmm");
    std::fs::write(&sto, b"# STOCKHOLM 1.0\ns1 ACGT\ns2 ACGT\n//\n").unwrap();

    let output = Command::new(hmmer())
        .args(["build", hmm_out.to_str().unwrap(), sto.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!output.status.success());
    // C: esl_msafile_OpenFailure, status eslENOALPHABET (26).
    assert_eq!(output.status.code(), Some(26));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("couldn't guess alphabet (maybe try --dna/--rna/--amino if available)"));
}

#[test]
fn hmmbuild_rejects_illegal_stockholm_alignment_symbols() {
    let dir = tempfile::tempdir().unwrap();
    let msa = dir.path().join("bad.sto");
    let hmm = dir.path().join("out.hmm");
    std::fs::write(&msa, "# STOCKHOLM 1.0\ns1 AC#D\n//\n").unwrap();

    let output = Command::new(hmmer())
        .args([
            "hmmbuild",
            "--amino",
            hmm.to_str().unwrap(),
            msa.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    // C: esl_msafile_ReadFailure, eslEFORMAT (7). The model file was
    // already opened, so it exists but is empty.
    assert_eq!(output.status.code(), Some(7));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Alignment input parse error:\n   invalid sequence character(s) on line\n")
    );
    assert!(stderr.contains("   at or near line 2\n"));
    assert_eq!(std::fs::read(&hmm).map(|b| b.len()).unwrap_or(0), 0);
}

/// Easel accepts any unambiguous prefix of a long option and rejects an
/// ambiguous one with exit status 1.
#[test]
fn long_options_can_be_abbreviated_like_easel() {
    let root = env!("CARGO_MANIFEST_DIR");
    let dir = tempfile::tempdir().unwrap();
    let hmm = format!("{root}/hmmer/tutorial/globins4.hmm");
    let db = format!("{root}/hmmer/tutorial/globins45.fa");
    let run = |c: bool, extra: &[&str]| {
        let mut cmd = if c {
            Command::new(format!("{root}/hmmer/src/hmmsearch"))
        } else {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_hmmer"));
            cmd.arg("search");
            cmd
        };
        cmd.args(extra)
            .args([&hmm, &db])
            .current_dir(dir.path())
            .output()
            .unwrap()
    };
    let strip = |out: &[u8]| -> String {
        String::from_utf8_lossy(out)
            .lines()
            .filter(|l| !l.starts_with("# CPU time") && !l.starts_with("# Mc/sec"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let abbreviated = [
        "--domtbl",
        "d.tbl",
        "--noal",
        "--tbl=t.tbl",
        "--incE",
        "0.5",
    ];
    let c = run(true, &abbreviated);
    let r = run(false, &abbreviated);
    assert!(c.status.success());
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(strip(&r.stdout), strip(&c.stdout));

    for ambiguous in ["--no", "--inc", "--incd"] {
        let c = run(true, &[ambiguous, "1"]);
        let r = run(false, &[ambiguous, "1"]);
        assert_eq!(c.status.code(), Some(1));
        assert_eq!(r.status.code(), Some(1), "{ambiguous}");
        let first = |out: &[u8]| {
            String::from_utf8_lossy(out)
                .lines()
                .next()
                .map(str::to_owned)
        };
        assert_eq!(first(&r.stdout), first(&c.stdout), "{ambiguous}");
    }
}
