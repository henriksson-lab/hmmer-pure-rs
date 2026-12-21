//! The `Searcher` API gives exactly what the `hmmsearch` command prints.

mod common;

use std::path::Path;

use common::{query_blocks, read_seqs as read_targets, root, run_cli, scratch, table_rows};
use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::pipeline::{ModelCutoff, Threshold};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{hmmfile, Alphabet, Hmm, SearchOptions, Searcher, Sequence};

/// Run the CLI; return stdout and the contents of `--tblout`, `--domtblout`
/// and `-A`.
fn cli(tag: &str, opts: &[&str], hmm: &Path, seqs: &Path) -> [String; 4] {
    let tbl = scratch(&format!("hmmsearch_api_{tag}.tbl"));
    let dom = scratch(&format!("hmmsearch_api_{tag}.dom"));
    let ali = scratch(&format!("hmmsearch_api_{tag}.sto"));
    let mut args: Vec<&std::ffi::OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    args.extend([
        "--tblout".as_ref(),
        tbl.as_os_str(),
        "--domtblout".as_ref(),
        dom.as_os_str(),
        "-A".as_ref(),
        ali.as_os_str(),
        hmm.as_os_str(),
        seqs.as_os_str(),
    ]);
    let stdout = run_cli("hmmsearch", &args);
    let read = |p: &Path| std::fs::read_to_string(p).unwrap();
    [stdout, read(&tbl), read(&dom), read(&ali)]
}

/// Search every model with the API; return report, tblout, domtblout and
/// the concatenated `-A` alignments.
fn api(models: &[Hmm], targets: &[Sequence], options: &SearchOptions) -> [String; 4] {
    let mut report = Vec::new();
    let mut tbl = Vec::new();
    let mut dom = Vec::new();
    let mut ali = Vec::new();
    for (i, hmm) in models.iter().enumerate() {
        let mut searcher = Searcher::with_options(hmm, options.clone()).unwrap();
        let results = searcher.search(targets).unwrap();
        results
            .write_report(&mut report, &ReportOptions::default())
            .unwrap();
        results.write_tblout(&mut tbl, i == 0).unwrap();
        results.write_domtblout(&mut dom, i == 0).unwrap();
        if let Some(msa) = results.included_alignment().unwrap() {
            let amino = hmm.abc_type == AlphabetType::Amino;
            write_msa(&mut ali, &msa, MsaFormat::Stockholm, amino).unwrap();
        }
    }
    [report, tbl, dom, ali].map(|b| String::from_utf8(b).unwrap())
}

fn assert_same_as_cli(cli: &[String; 4], api: &[String; 4]) {
    assert_eq!(query_blocks(&cli[0]), api[0], "text report");
    assert_eq!(table_rows(&cli[1]), api[1], "--tblout");
    assert_eq!(table_rows(&cli[2]), api[2], "--domtblout");
    assert_eq!(cli[3], api[3], "-A alignment");
}

#[test]
fn missing_restricted_start_key_is_reported_before_the_query() {
    let dir = tempfile::tempdir().unwrap();
    let sequence_query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    std::fs::write(&sequence_query, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    std::fs::write(&target, ">present\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    hmmer_pure_rs::ssi::write_hmm_ssi_records(
        &target,
        &target.with_extension("fa.ssi"),
        [("present".into(), None, 0)],
        false,
    )
    .unwrap();

    let model_query = root().join("hmmer/testsuite/20aa.hmm");
    for (command, query) in [("hmmsearch", &model_query), ("phmmer", &sequence_query)] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .args([command, "--cpu", "0", "--restrictdb_stkey", "absent"])
            .arg(query)
            .arg(&target)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{command}: {stderr}");
        assert!(stderr.contains("sequence absent not found"), "{stderr}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            !stdout.lines().any(|line| line.starts_with("Query:")),
            "{stdout}"
        );
    }
}

#[test]
fn tutorial_globins_match_cli() {
    let hmm_path = root().join("hmmer/tutorial/globins4.hmm");
    let seq_path = root().join("hmmer/tutorial/globins45.fa");
    let models = hmmfile::read_hmm_file_auto(&hmm_path).unwrap();
    let targets = read_targets(&seq_path, &Alphabet::new(models[0].abc_type).unwrap());

    let cli_out = cli("globins", &[], &hmm_path, &seq_path);
    assert_same_as_cli(&cli_out, &api(&models, &targets, &SearchOptions::default()));
}

#[test]
fn pfam_models_with_gathering_cutoffs_match_cli() {
    // Two queries in one file, as `hmmsearch --cut_ga` runs them.
    let mut models = Vec::new();
    for name in ["Globin_pfam.hmm", "zf_C2H2_pfam.hmm", "Pkinase_pfam.hmm"] {
        models.extend(hmmfile::read_hmm_file_auto(&root().join("test_data").join(name)).unwrap());
    }
    let hmm_path = scratch("hmmsearch_api_pfam3.hmm");
    let mut text = String::new();
    for name in ["Globin_pfam.hmm", "zf_C2H2_pfam.hmm", "Pkinase_pfam.hmm"] {
        text.push_str(&std::fs::read_to_string(root().join("test_data").join(name)).unwrap());
    }
    std::fs::write(&hmm_path, text).unwrap();
    let seq_path = root().join("test_data/human_swissprot_2k.fasta");
    let targets = read_targets(&seq_path, &Alphabet::new(models[0].abc_type).unwrap());

    let cli_out = cli("pfam3", &["--cut_ga", "--cpu", "4"], &hmm_path, &seq_path);
    let mut options = SearchOptions::default();
    options.pipeline.model_cutoff = Some(ModelCutoff::Gathering);
    assert_same_as_cli(&cli_out, &api(&models, &targets, &options));
}

#[test]
fn thread_count_and_batch_size_do_not_change_results() {
    let hmm = &hmmfile::read_hmm_file_auto(&root().join("test_data/zf_C2H2_pfam.hmm")).unwrap()[0];
    let targets = read_targets(
        &root().join("test_data/human_swissprot_2k.fasta"),
        &Alphabet::new(hmm.abc_type).unwrap(),
    );
    let mut expected = None;
    for (threads, batch_size) in [(1, 4096), (0, 4096), (3, 7), (2, 1)] {
        let mut options = SearchOptions::default();
        options.threads = threads;
        options.batch_size = batch_size;
        options.pipeline.report = Threshold::Evalue(100.0);
        let report = api(std::slice::from_ref(hmm), &targets, &options);
        match &expected {
            None => expected = Some(report),
            Some(e) => assert_eq!(e, &report, "threads={threads} batch_size={batch_size}"),
        }
    }
}

#[test]
fn missing_model_cutoff_is_an_error() {
    let hmm = &hmmfile::read_hmm_file_auto(&root().join("hmmer/tutorial/globins4.hmm")).unwrap()[0];
    let mut options = SearchOptions::default();
    options.pipeline.model_cutoff = Some(ModelCutoff::Trusted);
    match Searcher::with_options(hmm, options) {
        Err(HmmerError::MissingCutoff(_)) => {}
        other => panic!("expected MissingCutoff, got {:?}", other.err()),
    }
}

#[test]
fn restricted_protein_searches_do_not_parse_targets_past_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let targets = dir.path().join("targets.fa");
    let query = dir.path().join("query.fa");
    std::fs::write(
        &targets,
        ">inside\nACDEFGHIKLMNPQRSTVWY\n>outside\nACD?EFG\n",
    )
    .unwrap();
    std::fs::write(&query, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    let model = root().join("hmmer/testsuite/20aa.hmm");
    for (command, query) in [("hmmsearch", &model), ("phmmer", &query)] {
        for threads in ["0", "2"] {
            let report = run_cli(
                command,
                &[
                    "--cpu".as_ref(),
                    threads.as_ref(),
                    "--restrictdb_stkey".as_ref(),
                    "0".as_ref(),
                    "--restrictdb_n".as_ref(),
                    "1".as_ref(),
                    query.as_os_str(),
                    targets.as_os_str(),
                ],
            );
            assert!(report.contains("inside"), "{command}: {report}");
            assert!(report.contains("[ok]"), "{command}: {report}");
        }
    }
}

#[test]
fn restricted_protein_searches_accept_a_renamed_indexed_database() {
    let dir = tempfile::tempdir().unwrap();
    let model = root().join("hmmer/testsuite/20aa.hmm");
    let query = dir.path().join("query.fa");
    let original = dir.path().join("original.fa");
    let renamed = dir.path().join("renamed.fa");
    let index = dir.path().join("original.ssi");
    let skip = ">skip\nACDEFGHIKLMNPQRSTVWY\n";
    let wanted = ">wanted\nACDEFGHIKLMNPQRSTVWY\n";
    std::fs::write(&query, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    std::fs::write(&original, format!("{skip}{wanted}")).unwrap();
    hmmer_pure_rs::ssi::write_hmm_ssi_records(
        &original,
        &index,
        [
            ("skip".into(), None, 0),
            ("wanted".into(), None, skip.len() as u64),
            ("outside".into(), None, (skip.len() + wanted.len()) as u64),
        ],
        false,
    )
    .unwrap();
    std::fs::rename(&original, &renamed).unwrap();
    std::fs::copy(&index, renamed.with_extension("fa.ssi")).unwrap();

    for (command, query) in [("hmmsearch", &model), ("phmmer", &query)] {
        for explicit in [false, true] {
            let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"));
            child.args([
                command,
                "--cpu",
                "0",
                "--restrictdb_stkey",
                "wanted",
                "--restrictdb_n",
                "1",
            ]);
            if explicit {
                child.arg("--ssifile").arg(&index);
            }
            let output = child.arg(query).arg(&renamed).output().unwrap();
            assert!(
                output.status.success(),
                "{command}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let report = String::from_utf8(output.stdout).unwrap();
            assert!(report.contains(">> wanted"), "{report}");
            assert!(!report.contains(">> skip"), "{report}");
        }

        let output = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .args([command, "--cpu", "0", "--restrictdb_stkey", "outside"])
            .arg(query)
            .arg(&renamed)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("points outside sequence file"), "{stderr}");
    }
}

#[test]
fn cli_comparison_pipeline_rejects_sequences_above_one_hundred_thousand_residues() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.hmm");
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    std::fs::copy(root().join("hmmer/testsuite/20aa.hmm"), &model).unwrap();
    std::fs::write(&query, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    run_cli("hmmpress", &[model.as_os_str()]);

    for len in [100_000, 100_001] {
        std::fs::write(&target, format!(">target\n{}\n", "A".repeat(len))).unwrap();
        for (command, input) in [
            ("hmmscan", &model),
            ("hmmsearch", &model),
            ("phmmer", &query),
            ("jackhmmer", &query),
        ] {
            let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"));
            child.args([command, "--cpu", "0", "--noali", "--F1", "-1"]);
            if command == "jackhmmer" {
                child.args(["-N", "1"]);
            }
            let output = child.arg(input).arg(&target).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            if len == 100_000 {
                assert!(output.status.success(), "{command}: {stderr}");
            } else {
                assert_eq!(output.status.code(), Some(1), "{command}: {stderr}");
                assert!(
                    stderr.contains("Target sequence length > 100K")
                        && stderr.contains("Did you mean to use nhmmer/nhmmscan?"),
                    "{command}: {stderr}"
                );
            }
        }
    }

    let hmm = &hmmfile::read_hmm_file_auto(&model).unwrap()[0];
    let mut options = SearchOptions::default();
    options.threads = 1;
    options.pipeline.f1 = 1e-50;
    let mut searcher = Searcher::with_options(hmm, options).unwrap();
    let targets = read_targets(&target, searcher.alphabet());
    assert_eq!(targets[0].n, 100_001);
    assert_eq!(searcher.search(&targets).unwrap().stats().residues, 100_001);
}

#[test]
fn cli_searches_use_blastdb_only_when_the_local_database_cannot_open() {
    let database_dir = tempfile::tempdir().unwrap();
    let working_dir = tempfile::tempdir().unwrap();
    let sequence_query = working_dir.path().join("queries.fa");
    let model_queries = working_dir.path().join("queries.hmm");
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    std::fs::write(
        &model_queries,
        format!("{model}{}", model.replace("NAME  test", "NAME  second")),
    )
    .unwrap();
    std::fs::write(
        &sequence_query,
        ">first\nACDEFGHIKLMNPQRSTVWY\n>second\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();
    let database_name = "database.fa";
    let database = database_dir.path().join(database_name);
    let outside = ">outside\nACDEFGHIKLMNPQRSTVWY\n";
    std::fs::write(
        &database,
        format!("{outside}>env_hit\nACDEFGHIKLMNPQRSTVWY\n"),
    )
    .unwrap();
    hmmer_pure_rs::ssi::write_hmm_ssi_records(
        &database,
        &database.with_extension("fa.ssi"),
        [
            ("outside".into(), None, 0),
            ("env_hit".into(), None, outside.len() as u64),
        ],
        false,
    )
    .unwrap();
    let paths = std::env::join_paths([working_dir.path(), database_dir.path()]).unwrap();
    for (command, query) in [
        ("hmmsearch", &model_queries),
        ("phmmer", &sequence_query),
        ("jackhmmer", &sequence_query),
    ] {
        let run = |extra: &[&str]| {
            let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"));
            child
                .current_dir(working_dir.path())
                .env("BLASTDB", &paths)
                .args([command, "--cpu", "0", "--noali"]);
            if command == "jackhmmer" {
                child.args(["-N", "1"]);
            }
            let output = child
                .args(extra)
                .arg(query)
                .arg(database_name)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let report = String::from_utf8(output.stdout).unwrap();
            assert!(report.contains(database_name), "{report}");
            assert!(
                !report.contains(database_dir.path().to_str().unwrap()),
                "{report}"
            );
            assert_eq!(
                report
                    .lines()
                    .filter(|line| line.starts_with("Query:"))
                    .count(),
                2
            );
            report
        };
        let env_report = run(&[]);
        assert_eq!(env_report.matches(">> env_hit").count(), 2, "{env_report}");
        assert_eq!(env_report.matches(">> outside").count(), 2, "{env_report}");
        if command != "jackhmmer" {
            let restricted = run(&["--restrictdb_stkey", "env_hit", "--restrictdb_n", "1"]);
            assert_eq!(restricted.matches(">> env_hit").count(), 2, "{restricted}");
            assert!(!restricted.contains(">> outside"), "{restricted}");
        }
        let local = working_dir.path().join(database_name);
        std::fs::write(&local, ">local_hit\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
        let local_report = run(&[]);
        assert_eq!(
            local_report.matches(">> local_hit").count(),
            2,
            "{local_report}"
        );
        std::fs::remove_file(local).unwrap();
    }
}

#[test]
fn a_malformed_later_query_preserves_completed_reports() {
    let dir = tempfile::tempdir().unwrap();
    let queries = dir.path().join("queries.hmm");
    let targets = dir.path().join("targets.fa");
    let table = dir.path().join("hits.tbl");
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    let bad_model = model
        .lines()
        .map(|line| {
            if line.starts_with("LENG") {
                "LENG  broken"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&queries, format!("{model}{bad_model}\n")).unwrap();
    std::fs::write(&targets, ">first_hit\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["hmmsearch", "--cpu", "0", "--tblout"])
        .arg(&table)
        .arg(&queries)
        .arg(&targets)
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(1));
    let report = String::from_utf8(run.stdout).unwrap();
    assert_eq!(
        report
            .lines()
            .filter(|line| line.starts_with("Query:"))
            .count(),
        1
    );
    assert!(report.contains("//\n"), "{report}");
    let rows = std::fs::read_to_string(&table).unwrap();
    assert!(
        rows.lines().any(|line| line.starts_with("first_hit")),
        "{rows}"
    );
}

#[test]
fn cutoff_and_rewind_failures_preserve_completed_reports() {
    let dir = tempfile::tempdir().unwrap();
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    let first = model
        .replace("NAME  test", "NAME  first")
        .replace("STATS LOCAL MSV", "GA    10.00   10.00;\nSTATS LOCAL MSV");
    let second = model.replace("NAME  test", "NAME  second");
    let queries = dir.path().join("queries.hmm");
    let targets = dir.path().join("targets.fa");
    std::fs::write(&queries, format!("{first}{second}")).unwrap();
    std::fs::write(&targets, ">first_hit\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    for cutoff_failure in [true, false] {
        let report = dir.path().join("report.txt");
        let table = dir.path().join("hits.tbl");
        let domains = dir.path().join("domains.tbl");
        let pfam = dir.path().join("pfam.tbl");
        let alignment = dir.path().join("hits.sto");
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"));
        command.args(["hmmsearch", "--cpu", "0"]);
        for (flag, path) in [
            ("-o", &report),
            ("--tblout", &table),
            ("--domtblout", &domains),
            ("--pfamtblout", &pfam),
            ("-A", &alignment),
        ] {
            command.arg(flag).arg(path);
        }
        if cutoff_failure {
            command.arg("--cut_ga").arg(&queries).arg(&targets);
        } else {
            command
                .arg(&queries)
                .arg("-")
                .stdin(std::fs::File::open(&targets).unwrap());
        }
        let run = command.output().unwrap();
        assert_eq!(run.status.code(), Some(1));
        let stderr = String::from_utf8(run.stderr).unwrap();
        let expected = if cutoff_failure {
            "\nError: GA bit thresholds unavailable on model second\n\n"
        } else {
            "Target sequence file - isn't rewindable; can't search it with multiple queries\n"
        };
        assert_eq!(stderr, expected);
        let report = std::fs::read_to_string(&report).unwrap();
        assert_eq!(report.contains("Query:       second"), cutoff_failure);
        assert_eq!(report.lines().filter(|line| *line == "//").count(), 1);
        for path in [table, domains, pfam, alignment] {
            let content = std::fs::read_to_string(&path).unwrap();
            assert!(
                content.contains("first_hit"),
                "{}: {content}",
                path.display()
            );
        }
    }
}

#[test]
fn cli_search_without_composition_uses_c_bias_filter() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("model.hmm");
    let targets_path = dir.path().join("targets.fa");
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    let text = model
        .lines()
        .filter(|line| !line.trim_start().starts_with("COMPO"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&model_path, format!("{text}\n")).unwrap();
    let flank = "C".repeat(102);
    std::fs::write(
        &targets_path,
        format!(">biased\n{flank}ACDEFGHIKCMNPQCSTVWY{flank}\n"),
    )
    .unwrap();
    let [_, table, _, _] = cli("missing_compo", &["--cpu", "0"], &model_path, &targets_path);
    let row = table
        .lines()
        .find(|line| line.starts_with("biased"))
        .unwrap();
    let fields: Vec<_> = row.split_whitespace().collect();
    assert_eq!(&fields[4..6], &["2.8e-19", "54.8"]);

    // The Rust-only constructor's documented fallback remains available.
    let model = hmmfile::read_hmm_file_auto(&model_path).unwrap().remove(0);
    let mut searcher = Searcher::new(&model).unwrap();
    let targets = read_targets(&targets_path, searcher.alphabet());
    assert_eq!(searcher.search(&targets).unwrap().stats().past_forward, 0);
}

#[test]
fn cli_search_accepts_a_legacy_hmmer2_model_without_composition() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("legacy.hmm");
    let targets_path = dir.path().join("targets.fa");
    let model = root().join("hmmer/testsuite/20aa.hmm");
    let legacy = run_cli("hmmconvert", &["-2".as_ref(), model.as_os_str()]);
    std::fs::write(&model_path, legacy).unwrap();
    std::fs::write(
        &targets_path,
        ">same\nACDEFGHIKLMNPQRSTVWY\n>near\nACDEFGHIKLMNPQASTVWY\n>different\nWQHWPE\n",
    )
    .unwrap();

    let [report, table, domains, alignment] =
        cli("legacy_hmmer2", &["--cpu", "0"], &model_path, &targets_path);
    let row = table.lines().find(|line| line.starts_with("same")).unwrap();
    let fields: Vec<_> = row.split_whitespace().collect();
    assert_eq!(&fields[4..6], &["3.2e-24", "72.1"]);
    for output in [&table, &domains] {
        let hits = output
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'));
        assert_eq!(hits.count(), 2);
    }
    assert!(report.contains("ACDEFGHIKLMNPQRSTVWY"));
    assert!(alignment.contains("same/1-20"));
    assert!(alignment.contains("near/1-20"));
}

#[test]
fn cli_search_continues_after_a_model_without_optional_statistics() {
    let dir = tempfile::tempdir().unwrap();
    let models_path = dir.path().join("queries.hmm");
    let targets_path = dir.path().join("targets.fa");
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    let uncalibrated = model
        .replace("NAME  test", "NAME  uncalibrated")
        .lines()
        .filter(|line| !line.starts_with("STATS"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&models_path, format!("{uncalibrated}\n{model}")).unwrap();
    std::fs::write(&targets_path, ">exact\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    for (args, expected_msv) in [
        (&["--cpu", "0"][..], ["0", "1"]),
        (&["--cpu", "0", "--max"][..], ["1", "1"]),
    ] {
        let [report, table, _, _] = cli("missing_stats", args, &models_path, &targets_path);
        let counts = |prefix| {
            report
                .lines()
                .filter_map(|line| line.strip_prefix(prefix))
                .filter_map(|line| line.split_whitespace().next())
                .collect::<Vec<_>>()
        };
        assert_eq!(counts("Passed MSV filter:"), expected_msv, "{report}");
        assert_eq!(counts("Passed Fwd filter:"), ["0", "1"], "{report}");
        let rows = table_rows(&table);
        assert!(rows.contains("exact"), "{rows}");
        assert!(!rows.contains("uncalibrated"), "{rows}");
    }

    let models = hmmfile::read_hmm_file_auto(&models_path).unwrap();
    assert!(matches!(
        Searcher::new(&models[0]),
        Err(HmmerError::NotCalibrated(_))
    ));
}

#[test]
fn cli_keeps_results_across_recycled_target_batches() {
    let dir = tempfile::tempdir().unwrap();
    let model = root().join("hmmer/testsuite/20aa.hmm");
    let targets = dir.path().join("targets.fa");
    let mut fasta = String::new();
    for i in 0..4200 {
        use std::fmt::Write as _;
        let residues = if i % 1024 == 0 {
            "ACDEFGHIKLMNPQRSTVWY"
        } else {
            "WQHWPE"
        };
        writeln!(fasta, ">target{i} record {i}\n{residues}").unwrap();
    }
    std::fs::write(&targets, fasta).unwrap();
    let [_, serial, _, _] = cli("recycled_serial", &["--cpu", "0"], &model, &targets);
    let [_, parallel, _, _] = cli("recycled_parallel", &["--cpu", "4"], &model, &targets);
    assert!(parallel.lines().any(|line| line.starts_with("target4096 ")));
    assert_eq!(table_rows(&serial), table_rows(&parallel));
}

#[test]
fn cli_accepts_finite_nonpositive_filter_thresholds() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.hmm");
    let target = dir.path().join("target.fa");
    std::fs::copy(root().join("hmmer/testsuite/20aa.hmm"), &model).unwrap();
    std::fs::write(&target, ">target\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    run_cli("hmmpress", &[model.as_os_str()]);

    for (command, query) in [
        ("hmmsearch", &model),
        ("hmmscan", &model),
        ("phmmer", &target),
        ("jackhmmer", &target),
    ] {
        for (flag, stage) in [("--F1", "MSV"), ("--F2", "Vit"), ("--F3", "Fwd")] {
            let mut args = vec!["--cpu".as_ref(), "0".as_ref(), flag.as_ref(), "-1".as_ref()];
            if command == "jackhmmer" {
                args.extend([std::ffi::OsStr::new("-N"), std::ffi::OsStr::new("1")]);
            }
            args.extend([query.as_os_str(), target.as_os_str()]);
            let report = run_cli(command, &args);
            let stage_prefix = format!("Passed {stage} filter:");
            let count = report
                .lines()
                .find_map(|line| line.strip_prefix(&stage_prefix))
                .and_then(|line| line.split_whitespace().next());
            assert_eq!(count, Some("0"), "{command} {flag}\n{report}");
        }
    }

    let mut defaults = SearchOptions::default();
    defaults.pipeline.f1 = -1.0;
    assert!(matches!(
        defaults.validate(),
        Err(HmmerError::InvalidArg(_))
    ));
}

#[test]
fn sharded_search_preserves_target_positions_across_batches() {
    let model = hmmfile::read_hmm_file_auto(&root().join("hmmer/testsuite/20aa.hmm"))
        .unwrap()
        .remove(0);
    let abc = Alphabet::amino();
    let hit = Sequence::from_text("hit", b"ACDEFGHIKLMNPQRSTVWY", &abc).unwrap();
    let empty = Sequence::from_text("empty", b"", &abc).unwrap();
    let positions = [65_537, 65_999, 131_073, 139_999];
    let targets = || {
        (1..=140_000).map(|position| {
            let target = if positions.contains(&position) {
                &hit
            } else {
                &empty
            };
            (position, target)
        })
    };
    let mut options = SearchOptions::default();
    options.threads = 1;
    let mut serial = Searcher::with_options(&model, options.clone()).unwrap();
    options.threads = 2;
    let mut parallel = Searcher::with_options(&model, options).unwrap();

    let expected = serial.search_shard(targets()).unwrap();
    let actual = parallel.search_shard(targets()).unwrap();
    assert_eq!(actual.stats(), expected.stats());
    assert_eq!(actual.stats().targets, 140_000);
    let actual_positions: Vec<_> = actual
        .hits()
        .hits
        .iter()
        .map(|hit| hit.seqidx as u64)
        .collect();
    assert_eq!(actual_positions, positions);
    for (a, b) in actual.hits().hits.iter().zip(&expected.hits().hits) {
        assert_eq!((a.score, a.lnp), (b.score, b.lnp));
    }
}

#[test]
fn parallel_search_workers_can_be_reused_across_batches_and_sessions() {
    let model = hmmfile::read_hmm_file_auto(&root().join("hmmer/testsuite/20aa.hmm"))
        .unwrap()
        .remove(0);
    let abc = Alphabet::amino();
    let pattern = b"ACDEFGHIKLMNPQRSTVWY";
    let targets: Vec<_> = (0..137)
        .map(|i| {
            let repeats = if i < 38 { i % 5 } else { 0 };
            Sequence::from_text(format!("target{i}"), &pattern.repeat(repeats), &abc).unwrap()
        })
        .collect();
    let mut options = SearchOptions::default();
    options.threads = 3;
    options.batch_size = 73;
    let mut reused = Searcher::with_options(&model, options).unwrap();
    let mut serial_options = SearchOptions::default();
    serial_options.threads = 1;
    let mut serial = Searcher::with_options(&model, serial_options).unwrap();
    // An intervening uneven session should not leak counters, target indices,
    // thresholds or matrix data into the next use of the same workers.
    for batch in [&targets[..], &targets[7..32], &targets[..]] {
        let expected = serial.search(batch).unwrap();
        let actual = reused.search(batch).unwrap();
        assert_eq!(actual.stats(), expected.stats());
        let mut serial_table = Vec::new();
        let mut parallel_table = Vec::new();
        expected.write_domtblout(&mut serial_table, true).unwrap();
        actual.write_domtblout(&mut parallel_table, true).unwrap();
        assert_eq!(parallel_table, serial_table);
    }
}
