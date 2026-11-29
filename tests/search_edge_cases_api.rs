//! Odd but legal inputs to the search and scan APIs must give results or an
//! `Err`, never a panic: M=1 models, empty and very short targets, an empty
//! database, empty and non-ASCII names, every thread setting.

mod common;

use common::{read_seqs, root};
use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::pipeline::Threshold;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{
    Alphabet, HmmDatabase, ScanOptions, Scanner, SearchOptions, SearchResults, Searcher, Sequence,
    SequenceModelBuilder, SequenceScoring,
};

fn models() -> SequenceModelBuilder {
    SequenceModelBuilder::new(AlphabetType::Amino, &SequenceScoring::default(), 42).unwrap()
}

/// Default layout, unlimited and 1-column line width, accessions.
fn report_options() -> Vec<ReportOptions> {
    let mut out = Vec::new();
    for (width, acc) in [
        (Some(120), false),
        (None, false),
        (Some(1), false),
        (Some(120), true),
    ] {
        let mut o = ReportOptions::default();
        o.line_width = width;
        o.show_accessions = acc;
        out.push(o);
    }
    out
}

fn write_all(results: &SearchResults) {
    for opts in report_options() {
        let mut out = Vec::new();
        results.write_report(&mut out, &opts).unwrap();
    }
    let mut out = Vec::new();
    results.write_tblout(&mut out, true).unwrap();
    results.write_domtblout(&mut out, true).unwrap();
    results.write_pfamtblout(&mut out).unwrap();
    if let Some(msa) = results.included_alignment().unwrap() {
        write_msa(&mut out, &msa, MsaFormat::Stockholm, true).unwrap();
    }
}

fn seq(name: &str, text: &[u8], desc: &str, acc: &str) -> Sequence {
    let mut sq = Sequence::from_text(name, text, &Alphabet::amino()).unwrap();
    sq.desc = desc.into();
    sq.acc = acc.into();
    sq
}

fn odd_targets() -> Vec<Sequence> {
    let abc = Alphabet::amino();
    let globins = read_seqs(&root().join("hmmer/tutorial/globins45.fa"), &abc);
    let mut targets = vec![
        seq("", b"", "", ""),
        seq("", b"W", "", ""),
        seq("é", b"WW", "ü", "ä"),
        seq("ω", b"WWWWWWWWWWWWWWWWWWWW", "", ""),
    ];
    for (i, g) in globins.iter().take(6).enumerate() {
        let mut g = g.clone();
        match i {
            0 => g.name.clear(),
            1 => {
                g.name = "日本語の名前".repeat(10);
                g.desc = "ü".repeat(300);
                g.acc = "ä".repeat(30);
            }
            2 => g.desc = "x".repeat(500),
            3 => {
                g.name = "e\u{301}".repeat(40);
                g.desc = "€".repeat(77);
            }
            _ => {}
        }
        targets.push(g);
    }
    targets
}

#[test]
fn m1_query_from_one_residue_searches_and_reports() {
    // A query of one `X` or `*` cannot be calibrated: an error, not a panic.
    for query in [b"W".as_slice(), b"X", b"*", b"WW", b"WCHWMY"] {
        let q = Sequence::from_text("q", query, &Alphabet::amino()).unwrap();
        for threads in [0, 1, 3] {
            let mut options = SearchOptions::phmmer();
            options.threads = threads;
            options.pipeline.max_sensitivity = true;
            options.pipeline.report = Threshold::Evalue(1e30);
            options.pipeline.domain_report = Threshold::Evalue(1e30);
            options.pipeline.include = Threshold::Evalue(1e30);
            options.pipeline.domain_include = Threshold::Evalue(1e30);
            let Ok(mut s) = Searcher::for_sequence(&q, &models(), options) else {
                assert!(query == b"X" || query == b"*");
                continue;
            };
            let results = s.search(&odd_targets()).unwrap();
            write_all(&results);
        }
    }
}

#[test]
fn odd_names_and_empty_targets_report() {
    let abc = Alphabet::amino();
    let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc);
    let mut q = query[0].clone();
    q.name = "ü".repeat(50);
    q.desc = "日本".repeat(100);
    for threads in [0, 1, 2] {
        let mut options = SearchOptions::phmmer();
        options.threads = threads;
        let mut s = Searcher::for_sequence(&q, &models(), options.clone()).unwrap();
        let results = s.search(&odd_targets()).unwrap();
        assert!(results.reported_hits().count() > 0);
        write_all(&results);
        let hmm = s.hmm().clone();
        let mut s2 = Searcher::with_options(&hmm, options).unwrap();
        write_all(&s2.search(&odd_targets()).unwrap());
    }
}

#[test]
fn empty_database_search_reports() {
    let abc = Alphabet::amino();
    let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc);
    for threads in [0, 1, 2] {
        let mut options = SearchOptions::phmmer();
        options.threads = threads;
        let mut s = Searcher::for_sequence(&query[0], &models(), options).unwrap();
        let results = s.search(&[]).unwrap();
        assert_eq!(results.reported_hits().count(), 0);
        write_all(&results);
        let only_empty = [seq("e", b"", "", "")];
        write_all(&s.search(&only_empty).unwrap());
    }
}

#[test]
fn long_target_searches() {
    let abc = Alphabet::amino();
    let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc);
    let globin = read_seqs(&root().join("hmmer/tutorial/globins45.fa"), &abc);
    let mut text = Vec::new();
    let mut x: u32 = 1;
    while text.len() < 300_000 {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
        text.push(b"ACDEFGHIKLMNPQRSTVWY"[(x >> 16) as usize % 20]);
    }
    text.extend(globin[0].residue_text(&abc));
    let target = Sequence::from_text("long", &text, &abc).unwrap();
    let mut options = SearchOptions::phmmer();
    options.threads = 1;
    let mut s = Searcher::for_sequence(&query[0], &models(), options).unwrap();
    let results = s.search([&target]).unwrap();
    write_all(&results);
}

#[test]
fn bad_options_are_errors() {
    let abc = Alphabet::amino();
    let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc);
    let bad: Vec<fn(&mut SearchOptions)> = vec![
        |o| o.pipeline.database_size = Some(0.0),
        |o| o.pipeline.database_size = Some(-1.0),
        |o| o.pipeline.database_size = Some(f64::NAN),
        |o| o.pipeline.domain_database_size = Some(0.0),
        |o| o.pipeline.domain_database_size = Some(f64::NAN),
        |o| o.pipeline.report = Threshold::Evalue(0.0),
        |o| o.pipeline.report = Threshold::Evalue(f64::NAN),
        |o| o.pipeline.domain_include = Threshold::Evalue(-1.0),
        |o| o.pipeline.include = Threshold::Bits(f64::NAN),
        |o| o.pipeline.f1 = 0.0,
        |o| o.pipeline.f2 = f64::NAN,
        |o| o.pipeline.f3 = -1.0,
        |o| o.batch_size = 0,
    ];
    for f in bad {
        let mut options = SearchOptions::phmmer();
        f(&mut options);
        assert!(Searcher::for_sequence(&query[0], &models(), options).is_err());
    }
    // Negative bit thresholds are legal.
    let mut options = SearchOptions::phmmer();
    options.pipeline.report = Threshold::Bits(-1000.0);
    options.pipeline.domain_report = Threshold::Bits(-1000.0);
    let mut s = Searcher::for_sequence(&query[0], &models(), options).unwrap();
    write_all(&s.search(&odd_targets()).unwrap());
}

#[test]
fn foreign_alphabet_targets_are_errors_or_scored() {
    let abc = Alphabet::amino();
    let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc);
    let mut s = Searcher::for_sequence(&query[0], &models(), SearchOptions::phmmer()).unwrap();
    // Codes outside the alphabet (Kp = 29) are errors.
    for code in [29u8, 30, 200, 254] {
        let t = Sequence::from_digital("t", vec![255, 1, code, 2, 255]).unwrap();
        assert!(s.search([&t]).is_err(), "code {code}");
    }
    // Gap (20) and missing data (28) are searched, as in C.
    for code in [20u8, 28] {
        let t = Sequence::from_digital("t", vec![255, 1, code, 2, 255]).unwrap();
        s.search([&t]).unwrap();
    }
    // A DNA target digitized with the DNA alphabet has codes legal in amino.
    let dna = Sequence::from_text("d", b"ACGTNRY", &Alphabet::dna()).unwrap();
    s.search([&dna]).unwrap();
    // Inconsistent lengths.
    let mut t = Sequence::from_text("t", b"ACDE", &abc).unwrap();
    t.n = 10;
    assert!(s.search([&t]).is_err());
    t.n = 4;
    t.l = 2;
    assert!(s.search([&t]).is_err());
}

fn m1_and_globin_db() -> HmmDatabase {
    let abc = Alphabet::amino();
    let mut q1 = Sequence::from_text("one", b"W", &abc).unwrap();
    q1.name = "ö".into();
    let mut a = models().build(&q1).unwrap();
    a.name = "ö".into();
    a.desc = Some("日本".repeat(80));
    let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc);
    let mut b = models().build(&query[0]).unwrap();
    b.name = "β-globin-ü".repeat(4);
    b.acc = Some("ä".into());
    b.desc = Some(String::new());
    HmmDatabase::press(vec![a, b]).unwrap()
}

#[test]
fn scanner_handles_m1_models_odd_names_and_empty_queries() {
    for threads in [0, 1, 2] {
        let mut options = ScanOptions::default();
        options.threads = threads;
        options.pipeline.report = Threshold::Evalue(1e30);
        options.pipeline.domain_report = Threshold::Evalue(1e30);
        let mut scanner = Scanner::with_options(m1_and_globin_db(), options).unwrap();
        for t in odd_targets() {
            let results = scanner.scan(&t).unwrap();
            for opts in report_options() {
                let mut out = Vec::new();
                results.write_report(&mut out, &opts).unwrap();
            }
            let mut out = Vec::new();
            results.write_tblout(&mut out, true).unwrap();
            results.write_domtblout(&mut out, true).unwrap();
            results.write_pfamtblout(&mut out).unwrap();
        }
    }
}

#[test]
fn scanner_rejects_empty_database_and_bad_shards() {
    assert!(Scanner::new(HmmDatabase::press(Vec::new()).unwrap()).is_err());
    let mut scanner = Scanner::new(m1_and_globin_db()).unwrap();
    let q = seq("q", b"ACDE", "", "");
    assert!(scanner.scan_shard(&q, 1..5).is_err());
    #[allow(clippy::reversed_empty_ranges)]
    let r = scanner.scan_shard(&q, 2..1);
    assert!(r.is_err());
    scanner.scan_shard(&q, 1..1).unwrap();
}

mod low_level {
    use super::*;
    use hmmer_pure_rs::profile::{hmm_average_match_composition, hmm_calculate_occupancy};
    use hmmer_pure_rs::profile::{profile_config, P7_LOCAL};
    use hmmer_pure_rs::{Bg, Hmm, OProfile, Pipeline, Profile, TopHits};

    fn globin_model() -> Hmm {
        let abc = Alphabet::amino();
        let query = read_seqs(&root().join("hmmer/tutorial/HBB_HUMAN"), &abc);
        models().build(&query[0]).unwrap()
    }

    struct Parts {
        hmm: Hmm,
        bg: Bg,
        gm: Profile,
        om: OProfile,
    }

    fn parts(hmm: &Hmm) -> Parts {
        let abc = Alphabet::new(hmm.abc_type).unwrap();
        let mut bg = Bg::new(&abc);
        bg.set_filter(hmm.m, &hmm.compo);
        let mut gm = Profile::new(hmm.m, &abc);
        profile_config(hmm, &bg, &mut gm, 400, P7_LOCAL).unwrap();
        let om = OProfile::convert(&gm).unwrap();
        Parts {
            hmm: hmm.clone(),
            bg,
            gm,
            om,
        }
    }

    fn run(p: &mut Parts, target: &Sequence) -> hmmer_pure_rs::errors::HmmerResult<bool> {
        let mut pipeline = Pipeline::new();
        pipeline.new_model(&p.gm);
        p.bg.set_length(target.n);
        pipeline.run(
            &mut p.gm,
            &mut p.om,
            &p.bg,
            &p.hmm,
            target,
            &mut TopHits::new(),
        )
    }

    #[test]
    fn pipeline_run_rejects_inconsistent_inputs() {
        let hmm = globin_model();
        let target = read_seqs(
            &root().join("hmmer/tutorial/globins45.fa"),
            &Alphabet::amino(),
        )
        .swap_remove(0);
        assert!(run(&mut parts(&hmm), &target).unwrap());

        // Residue codes past the alphabet, and a dsq shorter than n.
        for code in [29u8, 200, 254] {
            let t = Sequence::from_digital("t", vec![255, 1, code, 2, 255]).unwrap();
            assert!(run(&mut parts(&hmm), &t).is_err(), "code {code}");
        }
        let mut short = target.clone();
        short.n += 10;
        assert!(run(&mut parts(&hmm), &short).is_err());
        let mut short = target.clone();
        short.dsq.truncate(3);
        assert!(run(&mut parts(&hmm), &short).is_err());

        // Profiles of another model or alphabet.
        let other = models()
            .build(&Sequence::from_text("s", b"ACDEFGHIK", &Alphabet::amino()).unwrap())
            .unwrap();
        let mut p = parts(&hmm);
        p.om = parts(&other).om;
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.hmm = other.clone();
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.bg = Bg::new(&Alphabet::dna());
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.hmm.abc_type = AlphabetType::Dna;
        assert!(run(&mut p, &target).is_err());

        // Tables that do not fit the declared sizes.
        let mut p = parts(&hmm);
        p.om.rbv.pop();
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.om.sbv[3].pop();
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.om.tfv.clear();
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.gm.rsc[5].truncate(4);
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.gm.m += 1;
        assert!(run(&mut p, &target).is_err());
        let mut p = parts(&hmm);
        p.bg.f.truncate(3);
        assert!(run(&mut p, &target).is_err());

        // An empty target is fine.
        let empty = Sequence::from_text("e", b"", &Alphabet::amino()).unwrap();
        assert!(!run(&mut parts(&hmm), &empty).unwrap());
    }

    #[test]
    fn profile_config_rejects_bad_shapes() {
        let hmm = globin_model();
        let abc = Alphabet::amino();
        let bg = Bg::new(&abc);
        let config =
            |hmm: &Hmm, bg: &Bg, gm: &mut Profile, l: i32| profile_config(hmm, bg, gm, l, P7_LOCAL);
        let mut gm = Profile::new(hmm.m, &abc);
        config(&hmm, &bg, &mut gm, 400).unwrap();
        // Output profile too small, or for another alphabet.
        assert!(config(&hmm, &bg, &mut Profile::new(hmm.m - 1, &abc), 400).is_err());
        assert!(config(&hmm, &bg, &mut Profile::new(hmm.m, &Alphabet::dna()), 400).is_err());
        // Negative length.
        assert!(config(&hmm, &bg, &mut Profile::new(hmm.m, &abc), -1).is_err());
        // Background of another alphabet.
        assert!(config(&hmm, &Bg::new(&Alphabet::dna()), &mut gm, 400).is_err());
        // Zero nodes, short tables.
        let mut empty = hmm.clone();
        empty.m = 0;
        assert!(config(&empty, &bg, &mut Profile::new(1, &abc), 400).is_err());
        assert!(hmm_calculate_occupancy(&empty).iter().all(|&p| p == 0.0));
        assert!(hmm_average_match_composition(&empty)
            .iter()
            .all(|&p| p == 0.0));
        let mut short = hmm.clone();
        short.mat.truncate(3);
        short.t.truncate(3);
        assert!(config(&short, &bg, &mut Profile::new(hmm.m, &abc), 400).is_err());
        hmm_calculate_occupancy(&short);
        hmm_average_match_composition(&short);
        let mut narrow = hmm.clone();
        narrow.mat[2].truncate(4);
        assert!(config(&narrow, &bg, &mut Profile::new(hmm.m, &abc), 400).is_err());
        hmm_average_match_composition(&narrow);
    }

    #[test]
    fn background_tolerates_short_inputs() {
        let mut bg = Bg::new(&Alphabet::amino());
        bg.set_filter(10, &[0.5, 0.5]);
        bg.set_filter(10, &[]);
        assert!(bg.filter_score(&[255], 5).is_finite());
        assert!(bg.filter_score(&[255, 3], 5).is_finite());
        let mut bg = Bg::new(&Alphabet::amino());
        bg.f.truncate(5);
        bg.set_filter(10, &[0.05; 20]);
    }

    #[test]
    fn scanner_rejects_mismatched_pressed_profiles() {
        let db = m1_and_globin_db();
        let (hmms, mut oms) = (db.hmms().to_vec(), db.profiles().to_vec());
        oms[1].rwv[0].pop();
        // Rejected when the parts are joined, or at the latest by the Scanner.
        if let Ok(bad) = HmmDatabase::from_pressed_parts(hmms.clone(), oms) {
            assert!(Scanner::new(bad).is_err());
        }
        let mut oms = db.profiles().to_vec();
        oms[0].abc_kp = 18;
        if let Ok(bad) = HmmDatabase::from_pressed_parts(hmms, oms) {
            assert!(Scanner::new(bad).is_err());
        }
    }

    #[test]
    fn alignment_display_with_short_rows_prints() {
        let mut ad = hmmer_pure_rs::tophits::AliDisplay::default();
        ad.model = "ACDEFGHIKL".repeat(10);
        ad.aseq = "AC".into();
        ad.mline = "A".into();
        ad.ppline = "9".repeat(3);
        ad.rfline = "x".into();
        (ad.hmmfrom, ad.hmmto, ad.sqfrom, ad.sqto) = (1, 100, 1, 2);
        for width in [0, 1, 50, 120] {
            let mut out = Vec::new();
            hmmer_pure_rs::tophits::print_alidisplay_blocks(
                &mut out,
                "ü",
                "",
                &ad,
                Some("é"),
                width,
            )
            .unwrap();
        }
    }

    #[test]
    fn hits_with_nan_sort_keys_sort() {
        let mut th = TopHits::new();
        for i in 0..200 {
            let hit = th.create_next_hit();
            hit.name = format!("h{}", i % 7);
            hit.sortkey = match i % 3 {
                0 => f64::NAN,
                1 => -(i as f64),
                _ => i as f64,
            };
        }
        th.sort_by_sortkey();
        let keys: Vec<f64> = th.hits.iter().map(|h| h.sortkey).collect();
        let first_nan = keys.iter().position(|k| k.is_nan()).unwrap();
        assert!(keys[first_nan..].iter().all(|k| k.is_nan()));
        assert!(keys[..first_nan].windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn non_ascii_model_annotation_reports_and_aligns() {
        let mut hmm = globin_model();
        let n = hmm.m + 2;
        hmm.consensus = Some((0..n).map(|i| [0xE9, b'a', 0xFF][i % 3]).collect());
        hmm.cs = Some(vec![0xC3; n]);
        hmm.rf = Some((0..n).map(|i| [b'x', 0x80][i % 2]).collect());
        hmm.name = "ü".into();
        let mut searcher = Searcher::with_options(&hmm, SearchOptions::default()).unwrap();
        let targets = read_seqs(
            &root().join("hmmer/tutorial/globins45.fa"),
            &Alphabet::amino(),
        );
        let results = searcher.search(&targets).unwrap();
        assert!(results.included_hits().count() > 0);
        write_all(&results);
        assert!(results.included_alignment().unwrap().is_some());
    }

    #[test]
    fn far_future_footer_date() {
        let t = std::time::UNIX_EPOCH + std::time::Duration::from_secs(u64::MAX / 2);
        let s = hmmer_pure_rs::output::format_hmmer_date(t);
        assert!(s.ends_with("9999"), "{s}");
    }
}
