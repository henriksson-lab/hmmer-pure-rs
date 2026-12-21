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

#[test]
fn checkpoints_keep_every_query_in_each_round() {
    let dir = tempfile::tempdir().unwrap();
    let queries = dir.path().join("queries.fa");
    let targets = dir.path().join("targets.fa");
    let prefix = dir.path().join("checkpoint");
    std::fs::write(
        &queries,
        ">first\nACDEFGHIKLMNPQRSTVWY\n>second\nACDEFGHIKLMNPQRSTVWY\n",
    )
    .unwrap();
    std::fs::write(&targets, ">hit\nACDEFGHIKLMNPQRSTVWY\n").unwrap();

    // Both invocations must leave exactly one record per query and round.
    for _ in 0..2 {
        run_cli(
            "jackhmmer",
            &[
                "--cpu".as_ref(),
                "0".as_ref(),
                "-N".as_ref(),
                "2".as_ref(),
                "--chkhmm".as_ref(),
                prefix.as_os_str(),
                "--chkali".as_ref(),
                prefix.as_os_str(),
                queries.as_os_str(),
                targets.as_os_str(),
            ],
        );
        for round in 1..=2 {
            let hmm_path = dir.path().join(format!("checkpoint-{round}.hmm"));
            let alignment_path = dir.path().join(format!("checkpoint-{round}.sto"));
            let models = hmmer_pure_rs::hmmfile::read_hmm_file_auto(&hmm_path).unwrap();
            let names: Vec<_> = models.iter().map(|model| model.name.as_str()).collect();
            let alignment = std::fs::read_to_string(alignment_path).unwrap();
            let ids: Vec<_> = alignment
                .lines()
                .filter_map(|line| line.strip_prefix("#=GF ID "))
                .collect();
            let expected = [format!("first-i{round}"), format!("second-i{round}")];
            assert_eq!(ids, expected);
            if round == 1 {
                assert_eq!(names, ["first", "second"]);
            } else {
                assert_eq!(names, ["first-i1", "second-i1"]);
            }
        }
    }
}

#[test]
fn sequence_search_and_iteration_use_the_calibration_background() {
    use hmmer_pure_rs::{
        alphabet::AlphabetType, builder, simd::oprofile::OProfile, Bg, Hmm, Pipeline, Profile,
        SearchMode, Searcher, Sequence, SequenceModelBuilder, TopHits,
    };

    let abc = Alphabet::amino();
    let mut bg = Bg::new(&abc);
    bg.f[0] += 0.045;
    bg.f[9] -= 0.025;
    bg.f[16] -= 0.020;
    let query = Sequence::from_text(
        "query",
        b"ACDEFGHIKLMNPQRSTVWYAAAAATTTTACDEFGHIKLMNPQRSTVWY",
        &abc,
    )
    .unwrap();
    let mut options = IterativeSearchOptions::default();
    options.search.threads = 1;
    options.scoring.background = Some(bg.clone());
    let models = SequenceModelBuilder::new(
        AlphabetType::Amino,
        &options.scoring,
        options.search.pipeline.seed,
    )
    .unwrap();
    let score_with = |hmm: &Hmm, mut bg: Bg| {
        let mut gm = Profile::from_hmm(hmm, &bg, query.n, SearchMode::LocalMultihit).unwrap();
        let mut om = OProfile::convert(&gm).unwrap();
        let mut pipeline = Pipeline::from_options(&options.search.pipeline, false);
        pipeline.new_model(&gm);
        bg.set_filter(hmm.m, &hmm.compo);
        bg.set_length(query.n);
        let mut hits = TopHits::new();
        pipeline
            .run(&mut gm, &mut om, &bg, hmm, &query, &mut hits)
            .unwrap();
        hits.hits[0].score
    };

    let mut searcher = Searcher::for_sequence(&query, &models, options.search.clone()).unwrap();
    let expected = score_with(searcher.hmm(), bg.clone());
    assert_ne!(expected, score_with(searcher.hmm(), Bg::new(&abc)));
    let result = searcher.search([&query]).unwrap();
    assert_eq!(result.reported_hits().next().unwrap().score, expected);

    let mut iterative = IterativeSearch::with_models(&query, &models, options.clone()).unwrap();
    let first = iterative.run_round([&query]).unwrap().unwrap();
    assert_eq!(
        first.results().reported_hits().next().unwrap().score,
        expected
    );

    let expected_model = builder::build_hmm_from_msa_with_prior(
        first.alignment().unwrap(),
        &abc,
        &bg,
        0.5,
        options.fragment_threshold,
        true,
        options.weighting,
        options.effective_seqs,
        options.prior,
        options.scoring.calibration,
        options.search.pipeline.seed,
    )
    .unwrap();
    let second = iterative.run_round([&query]).unwrap().unwrap();
    assert_eq!(second.hmm().evparam, expected_model.evparam);
    assert_eq!(
        second.results().reported_hits().next().unwrap().score,
        score_with(second.hmm(), bg),
    );
}
