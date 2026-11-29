//! `NucleotideSearcher` gives exactly what the `nhmmer` command prints, for
//! sequence and FM-index targets.

mod common;

use std::ffi::OsStr;
use std::path::Path;

use common::{query_blocks, read_seqs, root, run_cli, scratch, table_rows};
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{
    hmmfile, FmDatabase, NucleotideSearchOptions, NucleotideSearchResults, NucleotideSearcher,
    Strands,
};

fn made1() -> hmmer_pure_rs::Hmm {
    hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/MADE1.hmm")).unwrap()
}

/// Run nhmmer; return stdout, `--tblout`, `--dfamtblout`, `--aliscoresout`
/// and `-A`.
fn cli(tag: &str, opts: &[&str], targets: &Path) -> [String; 5] {
    let files = ["tbl", "dfam", "scores", "sto"].map(|e| scratch(&format!("nhmmer_api_{tag}.{e}")));
    let hmm = root().join("hmmer/tutorial/MADE1.hmm");
    let mut args: Vec<&OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    for (flag, file) in ["--tblout", "--dfamtblout", "--aliscoresout", "-A"]
        .iter()
        .zip(&files)
    {
        args.push(flag.as_ref());
        args.push(file.as_os_str());
    }
    args.extend([hmm.as_os_str(), targets.as_os_str()]);
    let stdout = run_cli("nhmmer", &args);
    let [a, b, c, d] = files.map(|f| std::fs::read_to_string(f).unwrap());
    [stdout, a, b, c, d]
}

fn outputs(results: &NucleotideSearchResults) -> [String; 5] {
    let mut out: [Vec<u8>; 5] = Default::default();
    results
        .write_report(&mut out[0], &ReportOptions::default())
        .unwrap();
    results.write_tblout(&mut out[1], true).unwrap();
    results.write_dfamtblout(&mut out[2]).unwrap();
    results.write_aliscoresout(&mut out[3]).unwrap();
    if let Some(msa) = results.included_alignment().unwrap() {
        write_msa(&mut out[4], &msa, MsaFormat::Stockholm, false).unwrap();
    }
    out.map(|b| String::from_utf8(b).unwrap())
}

fn assert_same_as_cli(cli: &[String; 5], api: &[String; 5]) {
    assert_eq!(query_blocks(&cli[0]), api[0], "text report");
    assert_eq!(table_rows(&cli[1]), api[1], "--tblout");
    assert_eq!(cli[2], api[2], "--dfamtblout");
    assert_eq!(cli[3], api[3], "--aliscoresout");
    assert_eq!(cli[4], api[4], "-A alignment");
}

#[test]
fn fasta_targets_match_cli() {
    let targets = root().join("hmmer/tutorial/dna_target.fa");
    let hmm = made1();
    let searcher = NucleotideSearcher::new(&hmm).unwrap();
    let seqs = read_seqs(&targets, searcher.alphabet());
    let api = outputs(&searcher.search(&seqs).unwrap());
    assert_same_as_cli(&cli("fasta", &[], &targets), &api);
}

#[test]
fn fasta_targets_with_options_match_cli() {
    let targets = root().join("hmmer/tutorial/dna_target.fa");
    let hmm = made1();
    let mut options = NucleotideSearchOptions::default();
    options.strands = Strands::Forward;
    options.window_beta = Some(1e-5);
    options.pipeline.report = hmmer_pure_rs::pipeline::Threshold::Evalue(100.0);
    options.pipeline.f2 = 0.01;
    options.pipeline.database_size = Some(5e6);
    let searcher = NucleotideSearcher::with_options(&hmm, options).unwrap();
    let seqs = read_seqs(&targets, searcher.alphabet());
    let api = outputs(&searcher.search(&seqs).unwrap());
    let cli_out = cli(
        "fasta_opts",
        &[
            "--watson", "--w_beta", "1e-5", "-E", "100", "--F2", "0.01", "-Z", "5",
        ],
        &targets,
    );
    assert_same_as_cli(&cli_out, &api);
}

#[test]
fn fm_index_targets_match_cli_and_load_identically_from_memory() {
    let fasta = root().join("hmmer/tutorial/dna_target.fa");
    let db_path = scratch("nhmmer_api_dna_target.fmdb");
    run_cli("makehmmerdb", &[fasta.as_os_str(), db_path.as_os_str()]);
    let hmm = made1();
    let searcher = NucleotideSearcher::new(&hmm).unwrap();

    let mapped = FmDatabase::open(&db_path).unwrap();
    let in_memory = FmDatabase::from_bytes(&std::fs::read(&db_path).unwrap()).unwrap();
    assert_eq!(mapped.sequence_count(), in_memory.sequence_count());
    assert_eq!(mapped.residues(), in_memory.residues());

    let api = outputs(&searcher.search_fm(&mapped).unwrap());
    assert_eq!(api, outputs(&searcher.search_fm(&in_memory).unwrap()));
    assert_same_as_cli(&cli("fm", &["--tformat", "fmindex"], &db_path), &api);
}

#[test]
fn fm_index_rejects_max_sensitivity() {
    let db_path = scratch("nhmmer_api_reject.fmdb");
    run_cli(
        "makehmmerdb",
        &[
            root().join("hmmer/tutorial/dna_target.fa").as_os_str(),
            db_path.as_os_str(),
        ],
    );
    let hmm = made1();
    let mut options = NucleotideSearchOptions::default();
    options.pipeline.max_sensitivity = true;
    let searcher = NucleotideSearcher::with_options(&hmm, options).unwrap();
    let db = FmDatabase::open(&db_path).unwrap();
    assert!(matches!(
        searcher.search_fm(&db),
        Err(hmmer_pure_rs::errors::HmmerError::Unsupported(_))
    ));
}
