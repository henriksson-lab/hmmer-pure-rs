//! makehmmerdb and nhmmer on FM-index databases, compared byte for byte
//! with the C programs built in hmmer/.

use std::path::Path;
use std::process::Command;

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

fn c_prog(name: &str) -> String {
    format!("{}/hmmer/src/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn run(prog: &str, args: &[&str]) -> Vec<u8> {
    let out = Command::new(prog).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{prog} {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// Report lines without timings and without the output file names.
fn comparable(report: &[u8]) -> String {
    String::from_utf8_lossy(report)
        .lines()
        .filter(|l| {
            !(l.starts_with("# CPU time")
                || l.starts_with("# Mc/sec")
                || l.contains("Elapsed")
                || l.starts_with("# hits tabular output")
                || l.starts_with("run time"))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn table_rows(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn makehmmerdb_writes_native_bytes_for_a_full_single_base_superblock() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("plain.fa");
    let c_db = dir.path().join("c.fm");
    let rust_db = dir.path().join("rust.fm");
    let mut input = b">plain\n".to_vec();
    // The first occurrence superblock fills with A before the terminal symbol.
    input.resize(input.len() + 65_536, b'A');
    input.push(b'\n');
    std::fs::write(&fasta, input).unwrap();

    let common = ["--dna", "--block_size", "1", fasta.to_str().unwrap()];
    let mut c = common.to_vec();
    c.push(c_db.to_str().unwrap());
    run(&c_prog("makehmmerdb"), &c);
    let mut rust = vec!["makehmmerdb"];
    rust.extend(common);
    rust.push(rust_db.to_str().unwrap());
    run(hmmer(), &rust);
    assert!(std::fs::read(&rust_db).unwrap() == std::fs::read(&c_db).unwrap());

    let mapped = hmmer_pure_rs::FmDatabase::open(&rust_db).unwrap();
    assert_eq!(mapped.sequence_count(), 1);
    assert_eq!(mapped.residues(), 65_536);
}

#[test]
fn makehmmerdb_preserves_empty_target_records_in_input_order() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let fasta = dir.path().join("target.fa");
    let c_db = dir.path().join("c.fm");
    let rust_db = dir.path().join("rust.fm");
    let c_table = dir.path().join("c.tbl");
    let rust_table = dir.path().join("rust.tbl");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    std::fs::write(
        &fasta,
        format!(">first-empty\n>first\n{motif}\n>middle-empty\n>ambiguous\nNRYN\n>second\n{motif}\n>last-empty\n"),
    )
    .unwrap();
    let build = ["--dna", "--block_size", "1", fasta.to_str().unwrap()];
    let [c_path, rust_path] = [&c_db, &rust_db].map(|p| p.to_str().unwrap());
    run(&c_prog("makehmmerdb"), &[&build[..], &[c_path]].concat());
    run(
        hmmer(),
        &[&["makehmmerdb"][..], &build, &[rust_path]].concat(),
    );
    let rust_bytes = std::fs::read(&rust_db).unwrap();
    assert_eq!(rust_bytes, std::fs::read(&c_db).unwrap());
    let mapped = hmmer_pure_rs::FmDatabase::open(&rust_db).unwrap();
    let owned = hmmer_pure_rs::FmDatabase::from_bytes(&rust_bytes).unwrap();
    for db in [mapped, owned] {
        assert_eq!(db.sequence_count(), 6);
        assert_eq!(db.residues(), (2 * motif.len() + 4) as u64);
    }

    let search = [
        "--cpu",
        "0",
        "--noali",
        "--watson",
        "--tformat",
        "fmindex",
        "--tblout",
    ];
    let query = query.to_str().unwrap();
    let c_report = run(
        &c_prog("nhmmer"),
        &[&search[..], &[c_table.to_str().unwrap(), query, c_path]].concat(),
    );
    let rust_report = run(
        hmmer(),
        &[
            &["nhmmer"][..],
            &search,
            &[rust_table.to_str().unwrap(), query, rust_path],
        ]
        .concat(),
    );
    assert_eq!(
        comparable(&rust_report).replace(rust_path, c_path),
        comparable(&c_report)
    );
    let rows = table_rows(&rust_table);
    assert_eq!(rows.lines().count(), 2);
    assert_eq!(rows, table_rows(&c_table));
}

#[test]
fn c_fm_index_accepts_non_utf8_target_labels() {
    use hmmer_pure_rs::{hmmfile, FmDatabase, NucleotideSearchOptions, NucleotideSearcher};

    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let model = dir.path().join("query.hmm");
    let target = dir.path().join("target.fa");
    let fm = dir.path().join("target.fm");
    let c_tbl = dir.path().join("c.tbl");
    let rust_tbl = dir.path().join("rust.tbl");
    let motif =
        b"GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG\n";
    let mut fasta = b">query\n".to_vec();
    fasta.extend_from_slice(motif);
    std::fs::write(&query, fasta).unwrap();
    let mut fasta = b">caf\xe9 description-na\xefve\n".to_vec();
    fasta.extend_from_slice(motif);
    std::fs::write(&target, fasta).unwrap();
    let query_name = query.to_str().unwrap();
    let model_name = model.to_str().unwrap();
    let fm_name = fm.to_str().unwrap();
    run(
        &c_prog("nhmmer"),
        &[
            "--cpu", "0", "--noali", "--hmmout", model_name, query_name, query_name,
        ],
    );
    run(
        &c_prog("makehmmerdb"),
        &["--block_size", "1", target.to_str().unwrap(), fm_name],
    );
    let common = ["--cpu", "0", "--noali", "--tformat", "fmindex", "--tblout"];
    let mut c = common.to_vec();
    c.extend([c_tbl.to_str().unwrap(), model_name, fm_name]);
    run(&c_prog("nhmmer"), &c);
    let normalized = |bytes: &[u8]| {
        String::from_utf8_lossy(bytes)
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split_ascii_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
    };
    let expected = normalized(&std::fs::read(c_tbl).unwrap());
    assert_eq!(expected.len(), 1);
    assert!(expected[0].starts_with("caf� "));
    assert!(expected[0].ends_with("description-na�ve"));

    let mut rust = vec!["nhmmer"];
    rust.extend(common);
    rust.extend([rust_tbl.to_str().unwrap(), model_name, fm_name]);
    run(hmmer(), &rust);
    assert_eq!(normalized(&std::fs::read(rust_tbl).unwrap()), expected);

    let hmm = hmmfile::read_first_hmm_file_auto(&model).unwrap();
    let mut options = NucleotideSearchOptions::default();
    options.threads = 1;
    let searcher = NucleotideSearcher::with_options(&hmm, options).unwrap();
    let mapped = FmDatabase::open(&fm).unwrap();
    let owned = FmDatabase::from_bytes(&std::fs::read(&fm).unwrap()).unwrap();
    for db in [mapped, owned] {
        let results = searcher.search_fm(&db).unwrap();
        let mut table = Vec::new();
        results.write_tblout(&mut table, true).unwrap();
        assert_eq!(normalized(&table), expected);
    }
}

#[test]
fn fm_terminal_sample_keeps_tuned_crick_seed_at_block_end() {
    use hmmer_pure_rs::{hmmfile, FmDatabase, NucleotideSearchOptions, NucleotideSearcher};

    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let model = dir.path().join("query.hmm");
    let target = dir.path().join("target.fa");
    let fm = dir.path().join("target.fm");
    let c_tbl = dir.path().join("c.tbl");
    let rust_tbl = dir.path().join("rust.tbl");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    let reverse: String = motif
        .bytes()
        .rev()
        .map(|base| match base {
            b'A' => 'T',
            b'C' => 'G',
            b'G' => 'C',
            _ => 'A',
        })
        .collect();
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    std::fs::write(&target, format!(">forward\n{motif}\n>reverse\n{reverse}\n")).unwrap();
    let query_name = query.to_str().unwrap();
    let model_name = model.to_str().unwrap();
    let fm_name = fm.to_str().unwrap();
    run(
        &c_prog("nhmmer"),
        &[
            "--cpu", "0", "--noali", "--hmmout", model_name, query_name, query_name,
        ],
    );
    run(
        &c_prog("makehmmerdb"),
        &["--block_size", "1", target.to_str().unwrap(), fm_name],
    );

    let hmm = hmmfile::read_first_hmm_file_auto(&model).unwrap();
    let mapped = FmDatabase::open(&fm).unwrap();
    let owned = FmDatabase::from_bytes(&std::fs::read(&fm).unwrap()).unwrap();
    for (flags, density) in [(&[][..], 0.75), (&["--seed_sc_density", "1.2"][..], 1.2)] {
        let common = ["--noali", "--tformat", "fmindex", "--tblout"];
        let mut c = vec!["--cpu", "0"];
        c.extend(flags);
        c.extend(common);
        c.extend([c_tbl.to_str().unwrap(), model_name, fm_name]);
        let c_report = comparable(&run(&c_prog("nhmmer"), &c));
        let expected = table_rows(&c_tbl);
        let coordinates: Vec<_> = expected
            .lines()
            .map(|line| {
                let columns: Vec<_> = line.split_ascii_whitespace().collect();
                (columns[0], columns[6], columns[7], columns[11])
            })
            .collect();
        assert_eq!(
            coordinates,
            [("forward", "1", "80", "+"), ("reverse", "80", "1", "-")]
        );

        for workers in ["0", "2"] {
            let mut rust = vec!["nhmmer", "--cpu", workers];
            rust.extend(flags);
            rust.extend(common);
            rust.extend([rust_tbl.to_str().unwrap(), model_name, fm_name]);
            let rust_report = comparable(&run(hmmer(), &rust)).replace(
                &format!("worker threads:        {workers}"),
                "worker threads:        0",
            );
            assert_eq!(table_rows(&rust_tbl), expected);
            assert_eq!(rust_report, c_report);
        }

        let mut options = NucleotideSearchOptions::default();
        options.threads = 1;
        options.fm_seeds.score_density = density;
        let searcher = NucleotideSearcher::with_options(&hmm, options).unwrap();
        for db in [&mapped, &owned] {
            let results = searcher.search_fm(db).unwrap();
            let mut table = Vec::new();
            results.write_tblout(&mut table, false).unwrap();
            assert_eq!(String::from_utf8(table).unwrap().trim_end(), expected);
        }
    }
}

#[test]
fn sparse_fm_candidates_preserve_order_and_counts() {
    use std::fmt::Write;

    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let model = dir.path().join("query.hmm");
    let target = dir.path().join("target.fa");
    let fm = dir.path().join("target.fm");
    let c_tbl = dir.path().join("c.tbl");
    let rust_tbl = dir.path().join("rust.tbl");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    let reverse: String = motif
        .bytes()
        .rev()
        .map(|base| match base {
            b'A' => 'T',
            b'C' => 'G',
            b'G' => 'C',
            _ => 'A',
        })
        .collect();
    let mut fasta = String::new();
    for index in 0..2500 {
        let sequence = match index {
            0 | 199 | 1200 => motif,
            202 | 1201 | 2499 => &reverse,
            _ => "A",
        };
        writeln!(fasta, ">t{index:05}\n{sequence}").unwrap();
    }
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    std::fs::write(&target, fasta).unwrap();
    let query = query.to_str().unwrap();
    let model = model.to_str().unwrap();
    let fm = fm.to_str().unwrap();
    run(
        &c_prog("nhmmer"),
        &["--cpu", "0", "--noali", "--hmmout", model, query, query],
    );
    run(
        &c_prog("makehmmerdb"),
        &["--block_size", "1", target.to_str().unwrap(), fm],
    );

    let common = ["--noali", "--tformat", "fmindex", "--tblout"];
    for (flags, hits) in [
        (&[][..], 4),
        (&["-Z", "0.0000005"][..], 4),
        (&["-Z", "0.0000005", "--F1", "0"][..], 0),
    ] {
        let mut c = vec!["--cpu", "0"];
        c.extend(flags);
        c.extend(common);
        c.extend([c_tbl.to_str().unwrap(), model, fm]);
        let c_report = comparable(&run(&c_prog("nhmmer"), &c));
        let expected = table_rows(&c_tbl);
        assert_eq!(expected.lines().count(), hits);

        for workers in ["0", "2"] {
            let mut rust = vec!["nhmmer", "--cpu", workers];
            rust.extend(flags);
            rust.extend(common);
            rust.extend([rust_tbl.to_str().unwrap(), model, fm]);
            let rust_report = comparable(&run(hmmer(), &rust)).replace(
                &format!("worker threads:        {workers}"),
                "worker threads:        0",
            );
            assert_eq!(table_rows(&rust_tbl), expected);
            assert_eq!(rust_report, c_report);
        }
    }
}

#[test]
fn fm_ambiguity_lookup_matches_c_after_many_earlier_runs() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let model = dir.path().join("query.hmm");
    let fasta = dir.path().join("target.fa");
    let fm = dir.path().join("target.fm");
    let container = dir.path().join("target.hmmerdb");
    let c_tbl = dir.path().join("c.tbl");
    let rust_tbl = dir.path().join("rust.tbl");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    let ambiguous = format!("{}N{}NNN{}", &motif[..18], &motif[19..36], &motif[39..]);
    let reverse: String = ambiguous
        .chars()
        .rev()
        .map(|base| match base {
            'A' => 'T',
            'C' => 'G',
            'G' => 'C',
            'T' => 'A',
            _ => 'N',
        })
        .collect();
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    std::fs::write(
        &fasta,
        format!(
            ">target\n{}{ambiguous}{}{reverse}{}\n",
            "NA".repeat(800),
            "NA".repeat(300),
            "NA".repeat(800),
        ),
    )
    .unwrap();
    let query = query.to_str().unwrap();
    let model = model.to_str().unwrap();
    let fm = fm.to_str().unwrap();
    let container = container.to_str().unwrap();
    run(
        &c_prog("nhmmer"),
        &["--cpu", "0", "--noali", "--hmmout", model, query, query],
    );
    run(&c_prog("makehmmerdb"), &[fasta.to_str().unwrap(), fm]);
    run(
        hmmer(),
        &[
            "makehmmerdb",
            "--container",
            "--block_size",
            "1",
            fasta.to_str().unwrap(),
            container,
        ],
    );
    let statistics = |report: &[u8]| {
        String::from_utf8_lossy(report)
            .lines()
            .filter(|line| {
                line.starts_with("Target sequences:")
                    || line.starts_with("Residues passing")
                    || line.starts_with("Total number of hits:")
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    for (strand, count) in [(&[][..], 2), (&["--watson"][..], 1), (&["--crick"][..], 1)] {
        let mut common = vec!["--cpu", "0", "--noali", "--tformat", "fmindex"];
        common.extend_from_slice(strand);
        let mut c = common.clone();
        c.extend(["--tblout", c_tbl.to_str().unwrap(), model, fm]);
        let report = run(&c_prog("nhmmer"), &c);
        let expected = table_rows(&c_tbl);
        assert_eq!(expected.lines().count(), count);
        for index in [fm, container] {
            let mut rust = vec!["nhmmer"];
            rust.extend(&common);
            rust.extend(["--tblout", rust_tbl.to_str().unwrap(), model, index]);
            let rust_report = run(hmmer(), &rust);
            assert_eq!(table_rows(&rust_tbl), expected);
            assert_eq!(statistics(&rust_report), statistics(&report));
        }
    }
}

#[test]
fn nhmmer_tuning_options_match_easel_at_signed_filter_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("query.fa");
    let hmm = dir.path().join("query.hmm");
    let fm = dir.path().join("query.fm");
    let c_tbl = dir.path().join("c.tbl");
    let rust_tbl = dir.path().join("rust.tbl");
    std::fs::write(
        &fasta,
        b">query\nGGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG\n",
    )
    .unwrap();
    let fasta = fasta.to_str().unwrap();
    let hmm = hmm.to_str().unwrap();
    let fm = fm.to_str().unwrap();
    run(
        &c_prog("nhmmer"),
        &["--cpu", "0", "--noali", "--hmmout", hmm, fasta, fasta],
    );
    run(&c_prog("makehmmerdb"), &[fasta, fm]);

    let filter_counts = |report: &[u8]| {
        String::from_utf8_lossy(report)
            .lines()
            .filter(|line| line.starts_with("Residues passing"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    for (target, options) in [
        (fasta, ["--F1", "-1"]),
        (fasta, ["--F1", "2"]),
        (fasta, ["--F2", "0"]),
        (fasta, ["--F3", "-1"]),
        (fasta, ["--B1", "0"]),
        (fasta, ["--B2", "0"]),
        (fasta, ["--B3", "0"]),
        (fm, ["--F1", "-1"]),
        (fm, ["--F1", "2"]),
        (fm, ["--B1", "0"]),
        (fm, ["--B2", "0"]),
        (fm, ["--B3", "0"]),
        (fm, ["--seed_sc_thresh", "-1"]),
        (fm, ["--seed_sc_density", "-1"]),
        (fm, ["--seed_drop_lim", "-1"]),
        (fm, ["--seed_drop_max_len", "-1"]),
        (fm, ["--seed_req_pos", "-1"]),
        (fm, ["--seed_consens_match", "-1"]),
        (fm, ["--seed_ssv_length", "-1"]),
    ] {
        let mut common = vec!["--cpu", "0", "--noali"];
        common.extend(options);
        if target == fm {
            common.extend(["--tformat", "fmindex"]);
        }
        common.push("--tblout");
        let mut c = common.clone();
        c.extend([c_tbl.to_str().unwrap(), hmm, target]);
        let c = run(&c_prog("nhmmer"), &c);
        let mut rust = vec!["nhmmer"];
        rust.extend(common);
        rust.extend([rust_tbl.to_str().unwrap(), hmm, target]);
        let rust = run(hmmer(), &rust);
        assert_eq!(table_rows(&rust_tbl), table_rows(&c_tbl), "{options:?}");
        assert_eq!(filter_counts(&rust), filter_counts(&c), "{options:?}");
    }
}

#[test]
fn nhmmer_fm_seed_thresholds_and_consensus_rng_match_easel() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("weak.fa");
    let db = dir.path().join("weak.fm");
    let base_hmm = dir.path().join("base.hmm");
    std::fs::write(
        &fasta,
        b">weak\nGGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG\n",
    )
    .unwrap();
    let fasta = fasta.to_str().unwrap();
    let db = db.to_str().unwrap();
    run(&c_prog("makehmmerdb"), &[fasta, db]);
    run(
        &c_prog("nhmmer"),
        &[
            "--cpu",
            "0",
            "--hmmout",
            base_hmm.to_str().unwrap(),
            fasta,
            fasta,
        ],
    );
    let base = std::fs::read_to_string(base_hmm).unwrap();
    let c_tbl = dir.path().join("c.tbl");
    let rust_tbl = dir.path().join("rust.tbl");
    let query = dir.path().join("query.hmm");
    for (ambiguous, expected_hits, extra) in [
        (false, 1, &[][..]),
        (true, 0, &[][..]),
        (true, 1, &["--seed_consens_match", "3", "--seed", "1"][..]),
        (true, 0, &["--seed_consens_match", "3", "--seed", "3"][..]),
        (
            false,
            1,
            &[
                "--seed_consens_match",
                "0",
                "--seed_sc_density",
                "0",
                "--seed_sc_thresh",
                "15.7177028",
            ][..],
        ),
        (
            false,
            0,
            &[
                "--seed_consens_match",
                "0",
                "--seed_sc_density",
                "0",
                "--seed_sc_thresh",
                "15.7177031",
            ][..],
        ),
    ] {
        let model = weak_match_model(&base, 80, 0.42, |_| ambiguous);
        std::fs::write(&query, model).unwrap();
        let mut args = vec!["--cpu", "0", "--noali", "--tformat", "fmindex"];
        args.extend_from_slice(extra);
        args.push("--tblout");
        let mut c_args = args.clone();
        c_args.extend([c_tbl.to_str().unwrap(), query.to_str().unwrap(), db]);
        run(&c_prog("nhmmer"), &c_args);
        let mut rust_args = vec!["nhmmer"];
        rust_args.extend(args);
        rust_args.extend([rust_tbl.to_str().unwrap(), query.to_str().unwrap(), db]);
        run(hmmer(), &rust_args);
        let expected = table_rows(&c_tbl);
        assert_eq!(expected.lines().count(), expected_hits);
        assert_eq!(table_rows(&rust_tbl), expected);
    }
}

fn weak_match_model(
    base: &str,
    model_len: usize,
    consensus_probability: f64,
    ambiguous: impl Fn(usize) -> bool,
) -> String {
    let best = format!("{:.5}", -consensus_probability.ln());
    let other = format!("{:.5}", -((1.0 - consensus_probability) / 3.0).ln());
    let mut model = String::new();
    let mut nodes = 0;
    for line in base.lines() {
        let mut fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() == 10 {
            if let Ok(node) = fields[0].parse::<usize>() {
                let consensus = fields[6].as_bytes()[0].to_ascii_uppercase();
                let strongest = b"ACGT".iter().position(|&base| base == consensus).unwrap();
                // Weak enough for the FM seed gate to depend on a run of
                // matches to the consensus. The annotation is varied separately.
                fields[1..5].fill(&other);
                fields[strongest + 1] = &best;
                if ambiguous(node) {
                    fields[6] = "N";
                }
                model.push_str(&fields.join(" "));
                model.push('\n');
                nodes += 1;
                continue;
            }
        }
        model.push_str(line);
        model.push('\n');
    }
    assert_eq!(nodes, model_len);
    model
}

#[test]
fn nhmmer_fm_domain_sampling_advances_the_next_blocks_consensus_rng() {
    let dir = tempfile::tempdir().unwrap();
    let query_seq = dir.path().join("query.fa");
    let base_hmm = dir.path().join("base.hmm");
    let query = dir.path().join("query.hmm");
    let target = dir.path().join("tandem.fa");
    let db = dir.path().join("tandem.fm");
    let c_tbl = dir.path().join("c.tbl");
    let rust_tbl = dir.path().join("rust.tbl");

    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    let repeat = &motif[..40];
    let model_sequence = repeat.repeat(3);
    std::fs::write(
        &query_seq,
        format!(">tandem100\n{}\n", &model_sequence[..100]),
    )
    .unwrap();
    let query_seq = query_seq.to_str().unwrap();
    run(
        &c_prog("nhmmer"),
        &[
            "--cpu",
            "0",
            "--hmmout",
            base_hmm.to_str().unwrap(),
            query_seq,
            query_seq,
        ],
    );
    let base = std::fs::read_to_string(base_hmm).unwrap();
    std::fs::write(
        &query,
        weak_match_model(&base, 100, 0.40, |node| node % 11 == 0),
    )
    .unwrap();

    // The tandem sequence triggers stochastic domain clustering in the
    // first FM block. Its RNG draws change the ambiguous-consensus seed
    // decisions for the short hit in the next block.
    let first = format!(
        "{}{}{}",
        "A".repeat(1000),
        repeat.repeat(12),
        "A".repeat(1_048_520)
    );
    let second = format!("{}{}{}", "A".repeat(1000), motif, "A".repeat(1_048_920));
    std::fs::write(&target, format!(">first\n{first}\n>second\n{second}\n")).unwrap();
    let db = db.to_str().unwrap();
    run(
        &c_prog("makehmmerdb"),
        &["--block_size", "1", target.to_str().unwrap(), db],
    );

    let query = query.to_str().unwrap();
    let args = ["--noali", "--tformat", "fmindex", "--tblout"];
    let mut c_args = vec!["--cpu", "0"];
    c_args.extend(args);
    c_args.extend([c_tbl.to_str().unwrap(), query, db]);
    run(&c_prog("nhmmer"), &c_args);
    let expected = table_rows(&c_tbl);
    assert_eq!(expected.lines().count(), 6);
    assert!(expected.lines().all(|line| line.starts_with("first ")));
    for workers in ["0", "2"] {
        let mut rust_args = vec!["nhmmer", "--cpu", workers];
        rust_args.extend(args);
        rust_args.extend([rust_tbl.to_str().unwrap(), query, db]);
        run(hmmer(), &rust_args);
        assert_eq!(table_rows(&rust_tbl), expected);
    }
}

/// Four copies of the tutorial DNA target (1.32 Mb) with 1 Mb blocks, so one
/// copy is split across two index blocks: hits in its second half need C's
/// target_start offset, whole-sequence length and target id, and the
/// database size is C's `char_count`, not a sum over block segments.
#[test]
fn nhmmer_on_a_multi_block_fm_index_matches_c() {
    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string("hmmer/tutorial/dna_target.fa").unwrap();
    let body: String = text.lines().skip(1).map(|l| format!("{l}\n")).collect();
    let fasta = dir.path().join("copies.fa");
    let mut all = String::new();
    for i in 0..4 {
        all.push_str(&format!(">copy{i} copy number {i}\n{body}"));
    }
    std::fs::write(&fasta, all).unwrap();
    let fasta = fasta.to_str().unwrap();

    let c_db = dir.path().join("c.fmdb");
    let r_db = dir.path().join("r.fmdb");
    let c_out = run(
        &c_prog("makehmmerdb"),
        &["--block_size", "1", fasta, c_db.to_str().unwrap()],
    );
    let r_out = run(
        hmmer(),
        &[
            "makehmmerdb",
            "--block_size",
            "1",
            fasta,
            r_db.to_str().unwrap(),
        ],
    );
    assert_eq!(
        std::fs::read(&c_db).unwrap(),
        std::fs::read(&r_db).unwrap(),
        "makehmmerdb databases differ"
    );
    assert_eq!(
        comparable(&c_out).replace("c.fmdb", "DB"),
        comparable(&r_out).replace("r.fmdb", "DB")
    );

    for (workers, opts) in [
        ("4", &[][..]),
        ("1", &["--watson"][..]),
        ("1", &["--crick"][..]),
        ("1", &["-Z", "5"][..]),
        ("1", &["-Z", "5", "--watson"][..]),
    ] {
        let c_tbl = dir.path().join("c.tbl");
        let r_tbl = dir.path().join("r.tbl");
        let mut c_args = vec!["--cpu", workers, "--tblout", c_tbl.to_str().unwrap()];
        c_args.extend_from_slice(opts);
        c_args.extend(["hmmer/tutorial/MADE1.hmm", c_db.to_str().unwrap()]);
        let mut r_args = vec![
            "nhmmer",
            "--cpu",
            workers,
            "--tblout",
            r_tbl.to_str().unwrap(),
        ];
        r_args.extend_from_slice(opts);
        r_args.extend(["hmmer/tutorial/MADE1.hmm", c_db.to_str().unwrap()]);

        let c_report = run(&c_prog("nhmmer"), &c_args);
        let r_report = run(hmmer(), &r_args);
        let c_rows = table_rows(&c_tbl);
        assert!(c_rows.contains("copy3"), "no hit in the split copy");
        assert_eq!(c_rows, table_rows(&r_tbl), "tblout differs with {opts:?}");
        assert_eq!(
            comparable(&c_report),
            comparable(&r_report),
            "report differs with {opts:?}"
        );
    }
}

#[test]
fn reverse_hit_at_the_fm_block_boundary_matches_c_and_fasta() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    // This is one positional argument. The filename must not be treated as
    // an explicit --F1 or change the default SSV threshold for FM targets.
    let index = dir.path().join("target --F1 index.fm");
    let mut state = 813u64;
    let bases: Vec<u8> = (0..300)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            b"ACGT"[((state >> 33) & 3) as usize]
        })
        .collect();
    let reverse: String = bases
        .iter()
        .rev()
        .map(|base| match base {
            b'A' => 'T',
            b'C' => 'G',
            b'G' => 'C',
            _ => 'A',
        })
        .collect();
    std::fs::write(
        &query,
        format!(">query\n{}\n", std::str::from_utf8(&bases).unwrap()),
    )
    .unwrap();
    std::fs::write(&target, format!(">reverse\n{reverse}\n")).unwrap();
    let query = query.to_str().unwrap();
    let target = target.to_str().unwrap();
    let index = index.to_str().unwrap();
    run(&c_prog("makehmmerdb"), &[target, index]);

    // C and Rust use the same index file. With both strands selected, both
    // formats also use the same database size for E-value scaling.
    for strand_args in [&[][..], &["--crick"][..]] {
        let c_tbl = dir.path().join("c-edge.tbl");
        let r_tbl = dir.path().join("rust-edge.tbl");
        let mut c_args = vec![
            "--cpu",
            "0",
            "--qformat",
            "fasta",
            "--tblout",
            c_tbl.to_str().unwrap(),
        ];
        c_args.extend_from_slice(strand_args);
        c_args.extend([query, index]);
        let c_report = run(&c_prog("nhmmer"), &c_args);
        let expected = table_rows(&c_tbl);
        assert!(expected.contains("reverse"), "C returned no reverse hit");
        for threads in ["0", "4"] {
            let mut r_args = vec![
                "nhmmer",
                "--cpu",
                threads,
                "--qformat",
                "fasta",
                "--tblout",
                r_tbl.to_str().unwrap(),
            ];
            r_args.extend_from_slice(strand_args);
            r_args.extend([query, index]);
            let r_report = run(hmmer(), &r_args);
            assert_eq!(
                table_rows(&r_tbl),
                expected,
                "FM hit with {threads} workers"
            );
            assert_eq!(
                comparable(&r_report).replace(
                    &format!("worker threads:        {threads}"),
                    "worker threads:        0"
                ),
                comparable(&c_report),
            );
            if strand_args.is_empty() {
                *r_args.last_mut().unwrap() = target;
                run(hmmer(), &r_args);
                assert_eq!(
                    table_rows(&r_tbl),
                    expected,
                    "FASTA hit with {threads} workers"
                );
            }
        }
    }
}
