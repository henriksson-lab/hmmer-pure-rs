//! `NucleotideScanner` gives exactly what the `nhmmscan` command prints.

mod common;

use std::ffi::OsStr;
use std::path::PathBuf;

use common::{query_blocks, read_seqs, root, run_cli, scratch, table_rows};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{hmmfile, HmmDatabase, NucleotideScanOptions, NucleotideScanner, Strands};

/// MADE1 pressed with the CLI.
fn pressed_made1(tag: &str) -> PathBuf {
    let path = scratch(&format!("nhmmscan_api_{tag}.hmm"));
    std::fs::copy(root().join("hmmer/tutorial/MADE1.hmm"), &path).unwrap();
    run_cli("hmmpress", &["-f".as_ref(), path.as_os_str()]);
    path
}

fn cli(tag: &str, opts: &[&str]) -> [String; 3] {
    let db = pressed_made1(tag);
    let files = ["tbl", "dfam"].map(|e| scratch(&format!("nhmmscan_api_{tag}.{e}")));
    let q = root().join("hmmer/tutorial/dna_target.fa");
    let mut args: Vec<&OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    for (flag, file) in ["--tblout", "--dfamtblout"].iter().zip(&files) {
        args.push(flag.as_ref());
        args.push(file.as_os_str());
    }
    args.extend([db.as_os_str(), q.as_os_str()]);
    let stdout = run_cli("nhmmscan", &args);
    let [a, b] = files.map(|f| std::fs::read_to_string(f).unwrap());
    [stdout, a, b]
}

fn api(options: NucleotideScanOptions) -> [String; 3] {
    let hmms = hmmfile::read_hmm_file_auto(&root().join("hmmer/tutorial/MADE1.hmm")).unwrap();
    let scanner =
        NucleotideScanner::with_options(HmmDatabase::press(hmms).unwrap(), options).unwrap();
    let queries = read_seqs(
        &root().join("hmmer/tutorial/dna_target.fa"),
        scanner.alphabet(),
    );
    let mut out: [Vec<u8>; 3] = Default::default();
    for (i, q) in queries.iter().enumerate() {
        let results = scanner.scan(q).unwrap();
        results
            .write_report(&mut out[0], &ReportOptions::default())
            .unwrap();
        results.write_tblout(&mut out[1], i == 0).unwrap();
        results.write_dfamtblout(&mut out[2]).unwrap();
    }
    out.map(|b| String::from_utf8(b).unwrap())
}

fn assert_same_as_cli(cli: &[String; 3], api: &[String; 3]) {
    assert_eq!(query_blocks(&cli[0]), api[0], "text report");
    assert_eq!(table_rows(&cli[1]), api[1], "--tblout");
    assert_eq!(cli[2], api[2], "--dfamtblout");
}

#[test]
fn defaults_match_cli() {
    assert_same_as_cli(&cli("default", &[]), &api(NucleotideScanOptions::default()));
}

#[test]
fn crick_strand_with_threads_matches_cli() {
    let cli_out = cli("crick", &["--crick", "-E", "100", "--cpu", "2"]);
    for threads in [1, 0, 3] {
        let mut options = NucleotideScanOptions::default();
        options.strands = Strands::Reverse;
        options.pipeline.report = hmmer_pure_rs::pipeline::Threshold::Evalue(100.0);
        options.threads = threads;
        assert_same_as_cli(&cli_out, &api(options));
    }
}

#[test]
fn protein_database_is_rejected() {
    let mut hmms =
        hmmfile::read_hmm_file_auto(&root().join("hmmer/tutorial/globins4.hmm")).unwrap();
    // Protein models have no window length; give one so the alphabet check
    // (which nhmmscan makes after the MAXL check) is reached.
    hmms[0].max_length = 200;
    let err = NucleotideScanner::new(HmmDatabase::press(hmms).unwrap()).err();
    assert!(
        matches!(err, Some(hmmer_pure_rs::errors::HmmerError::Alphabet(_))),
        "{err:?}"
    );
}
