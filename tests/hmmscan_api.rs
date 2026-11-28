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
fn missing_cutoff_names_the_model() {
    let hmms = hmmfile::read_hmm_file_auto(&root().join("hmmer/tutorial/globins4.hmm")).unwrap();
    let mut options = ScanOptions::default();
    options.pipeline.model_cutoff = Some(ModelCutoff::Trusted);
    match Scanner::with_options(HmmDatabase::press(hmms).unwrap(), options) {
        Err(HmmerError::MissingCutoff(m)) => assert!(m.contains("globins4"), "{m}"),
        other => panic!("expected MissingCutoff, got {:?}", other.err()),
    }
}
