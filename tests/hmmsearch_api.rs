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
