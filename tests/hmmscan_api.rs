//! `Scanner` gives exactly what the `hmmscan` command prints, from a database
//! pressed in memory.

mod common;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use common::{query_blocks, read_seqs, root, run_cli, scratch, table_rows};
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::pipeline::ModelCutoff;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{hmmfile, HmmDatabase, ScanOptions, Scanner};

const MODELS: [&str; 3] = ["Globin_pfam.hmm", "zf_C2H2_pfam.hmm", "Pkinase_pfam.hmm"];

/// The three models in one file, pressed with the CLI.
fn pressed_file(tag: &str) -> PathBuf {
    let path = scratch(&format!("hmmscan_api_{tag}.hmm"));
    let text: String = MODELS
        .iter()
        .map(|m| std::fs::read_to_string(root().join("test_data").join(m)).unwrap())
        .collect();
    std::fs::write(&path, text).unwrap();
    run_cli("hmmpress", &["-f".as_ref(), path.as_os_str()]);
    path
}

fn queries() -> PathBuf {
    root().join("hmmer/tutorial/globins45.fa")
}

fn cli(tag: &str, opts: &[&str], db: &Path) -> [String; 4] {
    let files = ["tbl", "dom", "pfam"].map(|e| scratch(&format!("hmmscan_api_{tag}.{e}")));
    let mut args: Vec<&OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    for (flag, file) in ["--tblout", "--domtblout", "--pfamtblout"]
        .iter()
        .zip(&files)
    {
        args.push(flag.as_ref());
        args.push(file.as_os_str());
    }
    let q = queries();
    args.extend([db.as_os_str(), q.as_os_str()]);
    let stdout = run_cli("hmmscan", &args);
    let [a, b, c] = files.map(|f| std::fs::read_to_string(f).unwrap());
    [stdout, a, b, c]
}

fn api(db: HmmDatabase, options: ScanOptions) -> [String; 4] {
    let mut scanner = Scanner::with_options(db, options).unwrap();
    let queries = read_seqs(&queries(), scanner.alphabet());
    let mut out: [Vec<u8>; 4] = Default::default();
    for (i, q) in queries.iter().enumerate() {
        let results = scanner.scan(q).unwrap();
        results
            .write_report(&mut out[0], &ReportOptions::default())
            .unwrap();
        results.write_tblout(&mut out[1], i == 0).unwrap();
        results.write_domtblout(&mut out[2], i == 0).unwrap();
        results.write_pfamtblout(&mut out[3]).unwrap();
    }
    out.map(|b| String::from_utf8(b).unwrap())
}

fn in_memory_db() -> HmmDatabase {
    let hmms = MODELS
        .iter()
        .flat_map(|m| hmmfile::read_hmm_file_auto(&root().join("test_data").join(m)).unwrap())
        .collect();
    HmmDatabase::press(hmms).unwrap()
}

fn assert_same_as_cli(cli: &[String; 4], api: &[String; 4]) {
    assert_eq!(query_blocks(&cli[0]), api[0], "text report");
    assert_eq!(table_rows(&cli[1]), api[1], "--tblout");
    assert_eq!(table_rows(&cli[2]), api[2], "--domtblout");
    assert_eq!(table_rows(&cli[3]), api[3], "--pfamtblout");
}

#[test]
fn in_memory_database_matches_cli() {
    let db_path = pressed_file("default");
    let cli_out = cli("default", &[], &db_path);
    assert_same_as_cli(&cli_out, &api(in_memory_db(), ScanOptions::default()));
    // And the files hmmpress wrote give the same scan.
    let from_files = HmmDatabase::read_pressed(&db_path).unwrap();
    assert_same_as_cli(&cli_out, &api(from_files, ScanOptions::default()));
}

#[test]
fn cli_finds_pressed_database_on_pfamdb_path() {
    let database_dir = tempfile::tempdir().unwrap();
    let working_dir = tempfile::tempdir().unwrap();
    let database = database_dir.path().join("models.hmm");
    let query = working_dir.path().join("query.fa");
    std::fs::copy(root().join("hmmer/testsuite/20aa.hmm"), &database).unwrap();
    std::fs::write(&query, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    run_cli("hmmpress", &[database.as_os_str()]);
    let paths = std::env::join_paths([working_dir.path(), database_dir.path()]).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .current_dir(working_dir.path())
        .env("PFAMDB", paths)
        .args(["hmmscan", "--cpu", "0", "models.hmm", "query.fa"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains(">> test"), "{report}");
    assert!(report.contains("models.hmm"), "{report}");
    assert!(
        !report.contains(database_dir.path().to_str().unwrap()),
        "{report}"
    );
}

#[test]
fn cli_rejects_an_incomplete_pressed_index_before_searching() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("model.hmm");
    let query_path = dir.path().join("query.fa");
    std::fs::copy(root().join("hmmer/testsuite/20aa.hmm"), &model_path).unwrap();
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    run_cli("hmmpress", &[model_path.as_os_str()]);
    std::fs::write(model_path.with_extension("hmm.h3i"), []).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["hmmscan", "--cpu", "0"])
        .arg(&model_path)
        .arg(&query_path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(
        output.stdout.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("Error reading HMM database"));
}

#[test]
fn cli_rejects_a_mismatched_msv_record_offset() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("model.hmm");
    let query_path = dir.path().join("query.fa");
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    std::fs::write(
        &model_path,
        format!("{model}{}", model.replace("NAME  test", "NAME  second")),
    )
    .unwrap();
    std::fs::write(&query_path, ">query\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    run_cli("hmmpress", &[model_path.as_os_str()]);

    let filters = model_path.with_extension("hmm.h3f");
    let mut records = std::io::Cursor::new(std::fs::read(&filters).unwrap());
    hmmer_pure_rs::pressed::read_h3f_record(&mut records)
        .unwrap()
        .unwrap();
    let second_position = records.position();
    let second = hmmer_pure_rs::pressed::read_h3f_record(&mut records)
        .unwrap()
        .unwrap();
    assert_eq!(second.offsets[1] as u64, second_position);
    // The .h3f tail stores three 64-bit offsets, composition floats, and
    // the footer magic, in that order.
    let offset_end = records.position() as usize - (second.compo.len() + 1) * size_of::<u32>();
    let second_filter_offset = offset_end - 2 * size_of::<i64>();
    records.get_mut()[second_filter_offset..second_filter_offset + size_of::<i64>()]
        .copy_from_slice(&0i64.to_ne_bytes());
    std::fs::write(filters, records.into_inner()).unwrap();

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["hmmscan", "--cpu", "0"])
        .arg(&model_path)
        .arg(&query_path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Pressed MSV record second has an inconsistent offset"),
        "{stderr}"
    );
}

#[test]
fn omitted_composition_is_zero_in_pressed_archive_and_scan() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("model.hmm");
    let query_path = dir.path().join("query.fa");
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    let text = model
        .lines()
        .filter(|line| !line.trim_start().starts_with("COMPO"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&model_path, format!("{text}\n")).unwrap();
    let flank = "C".repeat(102);
    std::fs::write(
        &query_path,
        format!(">biased\n{flank}ACDEFGHIKCMNPQCSTVWY{flank}\n"),
    )
    .unwrap();
    run_cli("hmmpress", &[model_path.as_os_str()]);
    let mut filters = std::fs::File::open(model_path.with_extension("hmm.h3f")).unwrap();
    let msv = hmmer_pure_rs::pressed::read_h3f_record(&mut filters)
        .unwrap()
        .unwrap();
    assert_eq!(msv.compo, [0.0; 20]);

    for cpu in ["0", "3"] {
        let report = run_cli(
            "hmmscan",
            &[
                "--cpu".as_ref(),
                cpu.as_ref(),
                model_path.as_os_str(),
                query_path.as_os_str(),
            ],
        );
        assert!(report.contains(">> test"), "{report}");
    }

    let db = HmmDatabase::read_pressed(&model_path).unwrap();
    let mut scanner = Scanner::new(db).unwrap();
    let query = read_seqs(&query_path, scanner.alphabet()).remove(0);
    assert_eq!(scanner.scan(&query).unwrap().stats().past_forward, 1);
}

#[test]
fn pressed_scan_matches_c_across_batches_with_optional_missing_statistics() {
    let dir = tempfile::tempdir().unwrap();
    let models_path = dir.path().join("models.hmm");
    let query_path = dir.path().join("query.fa");
    let model = std::fs::read_to_string(root().join("hmmer/testsuite/20aa.hmm")).unwrap();
    let uncalibrated = model
        .lines()
        .filter(|line| !line.starts_with("STATS"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut models = String::new();
    for i in 0..65 {
        models.push_str(&uncalibrated.replace("NAME  test", &format!("NAME  uncalibrated{i}")));
        models.push('\n');
    }
    models.push_str(&model);
    std::fs::write(&models_path, models).unwrap();
    std::fs::write(
        &query_path,
        ">exact\nACDEFGHIKLMNPQRSTVWY\n>unrelated\nWQHWPE\n>exact_again\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();
    run_cli("hmmpress", &[models_path.as_os_str()]);
    for cpu in ["0", "3"] {
        let report = run_cli(
            "hmmscan",
            &[
                "--cpu".as_ref(),
                cpu.as_ref(),
                models_path.as_os_str(),
                query_path.as_os_str(),
            ],
        );
        let counts = report
            .lines()
            .filter_map(|line| line.strip_prefix("Passed MSV filter:"))
            .filter_map(|line| line.split_whitespace().next())
            .collect::<Vec<_>>();
        assert_eq!(counts, ["1", "0", "1"], "{report}");
        assert_eq!(report.matches(">> test").count(), 2, "{report}");
        assert!(!report.contains(">> uncalibrated"), "{report}");
    }
}

#[test]
fn gathering_cutoffs_and_threads_match_cli() {
    let db_path = pressed_file("ga");
    let cli_out = cli("ga", &["--cut_ga", "--cpu", "3"], &db_path);
    for threads in [1, 0, 2] {
        let mut options = ScanOptions::default();
        options.pipeline.model_cutoff = Some(ModelCutoff::Gathering);
        options.threads = threads;
        assert_same_as_cli(&cli_out, &api(in_memory_db(), options));
    }
}

#[test]
fn parallel_scan_preserves_pressed_profile_lengths() {
    let mut options = ScanOptions::default();
    options.threads = 2;
    let mut scanner = Scanner::with_options(in_memory_db(), options).unwrap();
    let lengths = |scanner: &Scanner| {
        scanner
            .database()
            .profiles()
            .iter()
            .map(|om| (om.l, om.tjb_b, om.xw, om.xf, om.nj))
            .collect::<Vec<_>>()
    };
    let before = lengths(&scanner);
    let query = read_seqs(&queries(), scanner.alphabet()).remove(0);
    scanner.scan(&query).unwrap();
    assert_eq!(lengths(&scanner), before);
}

#[test]
fn missing_cutoff_names_the_model() {
    let hmms = hmmfile::read_hmm_file_auto(&root().join("hmmer/tutorial/globins4.hmm")).unwrap();
    let mut options = ScanOptions::default();
    options.pipeline.model_cutoff = Some(ModelCutoff::Trusted);
    match Scanner::with_options(HmmDatabase::press(hmms).unwrap(), options) {
        Err(HmmerError::MissingCutoff(m)) => assert!(m.contains("globins4"), "{m}"),
        other => panic!("expected MissingCutoff, got {:?}", other.err()),
    }
}

#[test]
fn cli_checks_cutoffs_only_for_models_that_pass_early_filters() {
    use hmmer_pure_rs::{seqmodel, Alphabet, Bg};
    use std::{fs, process::Command};

    let dir = tempfile::tempdir().unwrap();
    let alphabet = Alphabet::amino();
    let bg = Bg::new(&alphabet);
    let positive = b"ISLLFQGYFYCKNYTHPVETTYFRLYSAWTGYEWNATHCECLGWIDARDYSNNGWHDNVYIFLDNFGSWPGWNNKTHEIHEDQFVQTQCTAKTMWMSIHPLISIWMKYMIPMAFGPLKHSIEFSHHDAYAGFGVCYLLMVELERFVNY";
    let unrelated = b"NEVYKPWNPVMVAQTLGVQAAVAQKVEVMPIGKAKKLWVEPLSHHMMCMSPQKLKVMWEYADGMMRSPCVGWPCKWMLYWFGTKTAEHRYFASLQLFLFRFCWWCRKDVAEEDCPMPFWEPEAPAKPMTSLPRKDTSVDPITRMARPY";
    let build = |name, sequence: &[u8]| {
        seqmodel::build_single_seq_hmm(
            name,
            &alphabet.digitize(sequence),
            sequence.len(),
            &alphabet,
            &bg,
            0.02,
            0.4,
        )
        .unwrap()
    };
    let mut matched = build("positive", positive);
    matched.cutoff[hmmer_pure_rs::hmm::P7_GA1] = 20.0;
    matched.cutoff[hmmer_pure_rs::hmm::P7_GA2] = 20.0;
    matched.flags |= hmmer_pure_rs::hmm::P7H_GA;
    let database = dir.path().join("model.hmm");
    hmmfile::write_hmms(
        &mut fs::File::create(&database).unwrap(),
        &[matched, build("unrelated", unrelated)],
        hmmfile::HmmOutputFormat::Ascii(hmmfile::HmmAsciiFormat::Hmmer3f),
    )
    .unwrap();
    run_cli("hmmpress", &[database.as_os_str()]);
    let query_file = dir.path().join("query.fa");
    let table = dir.path().join("hits.tbl");
    fs::write(
        &query_file,
        [b">query\n".as_slice(), positive, b"\n"].concat(),
    )
    .unwrap();
    let run = |cpu: &str| {
        Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .args(["hmmscan", "--cpu", cpu, "--cut_ga", "--tblout"])
            .arg(&table)
            .arg(&database)
            .arg(&query_file)
            .output()
            .unwrap()
    };
    for cpu in ["0", "2"] {
        let output = run(cpu);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let table = fs::read_to_string(&table).unwrap();
        let hits: Vec<_> = table.lines().filter(|row| !row.starts_with('#')).collect();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].split_whitespace().next(), Some("positive"));
    }
    fs::write(
        &query_file,
        [b">query\n".as_slice(), unrelated, b"\n"].concat(),
    )
    .unwrap();
    let output = run("0");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("GA cutoff not set in model for model unrelated"));
}
