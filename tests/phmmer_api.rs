//! `Searcher::for_sequence` gives exactly what the `phmmer` command prints.

mod common;

use std::path::Path;

use common::{query_blocks, read_seqs, root, run_cli, scratch, table_rows};
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{
    Alphabet, ScoreMatrixSource, SearchOptions, Searcher, Sequence, SequenceModelBuilder,
    SequenceScoring,
};

/// Run phmmer; return stdout, `--tblout`, `--domtblout`, `--pfamtblout`, `-A`.
fn cli(tag: &str, opts: &[&str], queries: &Path, targets: &Path) -> [String; 5] {
    let files =
        ["tbl", "dom", "pfam", "sto"].map(|ext| scratch(&format!("phmmer_api_{tag}.{ext}")));
    let mut args: Vec<&std::ffi::OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    for (flag, file) in ["--tblout", "--domtblout", "--pfamtblout", "-A"]
        .iter()
        .zip(&files)
    {
        args.push(flag.as_ref());
        args.push(file.as_os_str());
    }
    args.extend([queries.as_os_str(), targets.as_os_str()]);
    let stdout = run_cli("phmmer", &args);
    let [a, b, c, d] = files.map(|f| std::fs::read_to_string(f).unwrap());
    [stdout, a, b, c, d]
}

fn api(
    queries: &[Sequence],
    targets: &[Sequence],
    scoring: &SequenceScoring,
    options: &SearchOptions,
) -> [String; 5] {
    let models = SequenceModelBuilder::new(
        hmmer_pure_rs::alphabet::AlphabetType::Amino,
        scoring,
        options.pipeline.seed,
    )
    .unwrap();
    let mut out: [Vec<u8>; 5] = Default::default();
    for (i, query) in queries.iter().enumerate() {
        let mut searcher = Searcher::for_sequence(query, &models, options.clone()).unwrap();
        let results = searcher.search(targets).unwrap();
        results
            .write_report(&mut out[0], &ReportOptions::default())
            .unwrap();
        results.write_tblout(&mut out[1], i == 0).unwrap();
        results.write_domtblout(&mut out[2], i == 0).unwrap();
        results.write_pfamtblout(&mut out[3]).unwrap();
        if let Some(msa) = results.included_alignment().unwrap() {
            write_msa(&mut out[4], &msa, MsaFormat::Stockholm, true).unwrap();
        }
    }
    out.map(|b| String::from_utf8(b).unwrap())
}

fn assert_same_as_cli(cli: &[String; 5], api: &[String; 5]) {
    assert_eq!(query_blocks(&cli[0]), api[0], "text report");
    assert_eq!(table_rows(&cli[1]), api[1], "--tblout");
    assert_eq!(table_rows(&cli[2]), api[2], "--domtblout");
    assert_eq!(table_rows(&cli[3]), api[3], "--pfamtblout");
    assert_eq!(cli[4], api[4], "-A alignment");
}

#[test]
fn hbb_human_against_tutorial_globins_matches_cli() {
    let query = root().join("hmmer/tutorial/HBB_HUMAN");
    let targets = root().join("hmmer/tutorial/globins45.fa");
    let abc = Alphabet::amino();
    let cli_out = cli("hbb", &[], &query, &targets);
    let api_out = api(
        &read_seqs(&query, &abc),
        &read_seqs(&targets, &abc),
        &SequenceScoring::default(),
        &SearchOptions::phmmer(),
    );
    assert_same_as_cli(&cli_out, &api_out);
}

#[test]
fn two_queries_with_options_match_cli() {
    let abc = Alphabet::amino();
    // The first two globins of the tutorial set.
    let globins = std::fs::read_to_string(root().join("hmmer/tutorial/globins45.fa")).unwrap();
    // "", ">seq1...>", ">seq2...>" : keep two records, drop the third's '>'.
    let fasta: String = globins.split_inclusive('>').take(3).collect();
    let fasta = fasta.trim_end_matches('>');
    let queries = scratch("phmmer_api_two.fa");
    std::fs::write(&queries, fasta).unwrap();
    let targets = root().join("test_data/human_swissprot_2k.fasta");

    let cli_out = cli(
        "two",
        &[
            "--mx", "BLOSUM45", "--popen", "0.03", "-E", "1", "--cpu", "4", "--seed", "7",
        ],
        &queries,
        &targets,
    );
    let mut scoring = SequenceScoring::protein();
    scoring.matrix = ScoreMatrixSource::Builtin("BLOSUM45".into());
    scoring.popen = 0.03;
    let mut options = SearchOptions::phmmer();
    options.pipeline.report = hmmer_pure_rs::pipeline::Threshold::Evalue(1.0);
    options.pipeline.seed = 7;
    let api_out = api(
        &read_seqs(&queries, &abc),
        &read_seqs(&targets, &abc),
        &scoring,
        &options,
    );
    assert_same_as_cli(&cli_out, &api_out);
}

#[test]
fn unknown_matrix_is_an_error() {
    let mut scoring = SequenceScoring::protein();
    scoring.matrix = ScoreMatrixSource::Builtin("NOPE62".into());
    assert!(
        SequenceModelBuilder::new(hmmer_pure_rs::alphabet::AlphabetType::Amino, &scoring, 42)
            .is_err()
    );
    scoring = SequenceScoring::protein();
    scoring.popen = 0.5;
    assert!(
        SequenceModelBuilder::new(hmmer_pure_rs::alphabet::AlphabetType::Amino, &scoring, 42)
            .is_err()
    );
}
