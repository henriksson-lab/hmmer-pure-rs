//! `IterativeSearch` gives exactly what the `jackhmmer` command prints.

mod common;

use std::ffi::OsStr;

use common::{query_blocks, read_seqs, root, run_cli, scratch, table_rows};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{Alphabet, IterationState, IterativeSearch, IterativeSearchOptions};

/// Run jackhmmer; return the per-query report (without the `Query:` lines),
/// `--tblout`, `--domtblout` and `-A`.
fn cli(tag: &str, opts: &[&str]) -> [String; 4] {
    let files = ["tbl", "dom", "sto"].map(|e| scratch(&format!("jackhmmer_api_{tag}.{e}")));
    let q = root().join("hmmer/tutorial/HBB_HUMAN");
    let t = root().join("test_data/human_swissprot_2k.fasta");
    let mut args: Vec<&OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    for (flag, file) in ["--tblout", "--domtblout", "-A"].iter().zip(&files) {
        args.push(flag.as_ref());
        args.push(file.as_os_str());
    }
    args.extend([q.as_os_str(), t.as_os_str()]);
    let stdout = run_cli("jackhmmer", &args);
    // Drop the Query/Accession/Description lines and the blank after them.
    let blocks = query_blocks(&stdout);
    let body = &blocks[blocks.find("\n\n").unwrap() + 2..];
    let [a, b, c] = files.map(|f| std::fs::read_to_string(f).unwrap());
    [body.to_string(), a, b, c]
}

fn api(options: IterativeSearchOptions) -> ([String; 4], IterationState) {
    let abc = Alphabet::amino();
    let query = &read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc)[0];
    let targets = read_seqs(&root().join("test_data/human_swissprot_2k.fasta"), &abc);
    let mut search = IterativeSearch::new(query, options).unwrap();
    let mut out: [Vec<u8>; 4] = Default::default();
    let mut last = None;
    while let Some(round) = search.begin_round().unwrap() {
        round.write_banner(&mut out[0]).unwrap();
        let results = round.search(&targets).unwrap();
        results
            .write_report(&mut out[0], &ReportOptions::default())
            .unwrap();
        last = Some(results);
    }
    out[0].extend_from_slice(b"//\n");
    let last = last.unwrap();
    last.results().write_tblout(&mut out[1], true).unwrap();
    last.results().write_domtblout(&mut out[2], true).unwrap();
    last.write_alignment(&mut out[3], Some(120)).unwrap();
    (out.map(|b| String::from_utf8(b).unwrap()), search.state())
}

fn assert_same_as_cli(cli: &[String; 4], api: &[String; 4]) {
    assert_eq!(cli[0], api[0], "text report");
    assert_eq!(table_rows(&cli[1]), api[1], "--tblout");
    assert_eq!(table_rows(&cli[2]), api[2], "--domtblout");
    assert_eq!(cli[3], api[3], "-A alignment");
}

#[test]
fn hbb_human_converges_like_cli() {
    let (api_out, state) = api(IterativeSearchOptions::default());
    assert!(
        matches!(state, IterationState::Converged { .. }),
        "{state:?}"
    );
    assert_same_as_cli(&cli("default", &[]), &api_out);
}

#[test]
fn round_limit_and_options_match_cli() {
    let mut options = IterativeSearchOptions::default();
    options.max_rounds = 2;
    options.search.pipeline.include = hmmer_pure_rs::pipeline::Threshold::Evalue(1.0);
    options.search.pipeline.report = hmmer_pure_rs::pipeline::Threshold::Evalue(5.0);
    options.fragment_threshold = 0.3;
    options.search.threads = 2;
    let (api_out, state) = api(options);
    assert!(
        matches!(
            state,
            IterationState::MaxRounds | IterationState::Converged { .. }
        ),
        "{state:?}"
    );
    let cli_out = cli(
        "opts",
        &["-N", "2", "--incE", "1", "-E", "5", "--fragthresh", "0.3"],
    );
    assert_same_as_cli(&cli_out, &api_out);
}
