//! `NucleotideScanner` gives exactly what the `nhmmscan` command prints.

mod common;

use std::ffi::OsStr;
use std::path::PathBuf;

use common::{query_blocks, read_seqs, root, run_cli, scratch, table_rows};
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::{hmmfile, HmmDatabase, NucleotideScanOptions, NucleotideScanner, Strands};

#[test]
fn cli_finds_pressed_database_on_pfamdb_path() {
    use std::{fs, process::Command};

    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("db");
    fs::create_dir(&bin).unwrap();
    let database = bin.join("models.hmm");
    fs::copy(root().join("hmmer/tutorial/MADE1.hmm"), &database).unwrap();
    run_cli("hmmpress", &[database.as_os_str()]);
    let fasta = dir.path().join("query.fa");
    fs::write(&fasta, b">query\nACGTACGTACGTACGTACGTACGTACGTACGT\n").unwrap();
    let paths = std::env::join_paths([dir.path().join("missing"), bin]).unwrap();
    for pressed_only in [false, true] {
        if pressed_only {
            fs::remove_file(&database).unwrap();
        }
        let run = |program: &std::path::Path, command: &[&str]| {
            let output = Command::new(program)
                .args(command)
                .args(["--cpu", "0", "--noali", "models.hmm", "query.fa"])
                .current_dir(dir.path())
                .env("PFAMDB", &paths)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap()
        };
        let c = run(&root().join("hmmer/src/nhmmscan"), &[]);
        let rust = run(
            std::path::Path::new(env!("CARGO_BIN_EXE_hmmer")),
            &["nhmmscan"],
        );
        for output in [c, rust] {
            assert!(output.contains("# target HMM database:             models.hmm"));
            assert!(output.contains("Target model(s):                           1"));
        }
    }
}

#[test]
fn cli_keeps_nucleotide_evalue_order_with_bit_cutoffs() {
    use hmmer_pure_rs::hmm::{P7H_GA, P7_FTAU, P7_GA1, P7_GA2};
    use hmmer_pure_rs::{seqmodel, Alphabet, Bg};
    use std::{fs, process::Command};

    let dir = tempfile::tempdir().unwrap();
    let query = b"GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    let abc = Alphabet::dna();
    let mut alpha = seqmodel::build_single_seq_hmm(
        "alpha",
        &abc.digitize(query),
        query.len(),
        &abc,
        &Bg::new(&abc),
        0.03125,
        0.75,
    )
    .unwrap();
    alpha.flags |= P7H_GA;
    alpha.cutoff[P7_GA1] = 20.0;
    alpha.cutoff[P7_GA2] = 20.0;
    // Both models score identically. Only the calibrated E-value differs.
    let mut zeta = alpha.clone();
    zeta.name = "zeta".into();
    zeta.evparam[P7_FTAU] -= 20.0;
    let models = dir.path().join("rank.hmm");
    hmmfile::write_hmms(
        &mut fs::File::create(&models).unwrap(),
        &[alpha, zeta],
        hmmfile::HmmOutputFormat::Ascii(hmmfile::HmmAsciiFormat::Hmmer3f),
    )
    .unwrap();
    run_cli("hmmpress", &[models.as_os_str()]);
    let fasta = dir.path().join("query.fa");
    fs::write(&fasta, [b">query\n".as_slice(), query, b"\n"].concat()).unwrap();

    let names = |path: &std::path::Path| {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#'))
            .filter_map(|line| line.split_whitespace().next().map(str::to_owned))
            .collect::<Vec<_>>()
    };
    let c_table = dir.path().join("c.tbl");
    let rust_table = dir.path().join("rust.tbl");
    for opts in [
        &["--cut_ga"][..],
        &["--incT", "20"][..],
        &["--cut_ga", "--domZ", "100"][..],
        &["--domE", "1", "--incdomT", "-5"][..],
        &["--B1", "0", "--B2", "0", "--B3", "0"][..],
    ] {
        let c_output = Command::new(root().join("hmmer/src/nhmmscan"))
            .args(["--cpu", "0", "--noali", "--watson"])
            .args(opts)
            .arg("--tblout")
            .arg(&c_table)
            .arg(&models)
            .arg(&fasta)
            .output()
            .unwrap();
        assert!(
            c_output.status.success(),
            "{}",
            String::from_utf8_lossy(&c_output.stderr),
        );
        let mut rust_args = ["--cpu", "0", "--noali", "--watson"]
            .map(OsStr::new)
            .to_vec();
        rust_args.extend(opts.iter().map(OsStr::new));
        rust_args.extend([
            OsStr::new("--tblout"),
            rust_table.as_os_str(),
            models.as_os_str(),
            fasta.as_os_str(),
        ]);
        run_cli("nhmmscan", &rust_args);
        assert_eq!(names(&c_table), ["zeta", "alpha"]);
        assert_eq!(names(&rust_table), names(&c_table));
    }
}

#[test]
fn cli_scores_only_active_models_in_reused_partial_filter_batches() {
    use hmmer_pure_rs::{seqmodel, Alphabet, Bg};
    use std::{fs, process::Command};

    let dir = tempfile::tempdir().unwrap();
    let abc = Alphabet::dna();
    let bg = Bg::new(&abc);
    let motif = b"GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    let make_model = |name, residues: &[u8]| {
        seqmodel::build_single_seq_hmm(
            name,
            &abc.digitize(residues),
            residues.len(),
            &abc,
            &bg,
            0.03125,
            0.75,
        )
        .unwrap()
    };
    let decoy = make_model("decoy", &[b'A'; 80]);
    let mut models = (0..64)
        .map(|index| {
            let mut model = decoy.clone();
            model.name = format!("decoy{index}");
            model
        })
        .collect::<Vec<_>>();
    models.push(make_model("only_hit", motif));
    let db = dir.path().join("batch.hmm");
    hmmfile::write_hmms(
        &mut fs::File::create(&db).unwrap(),
        &models,
        hmmfile::HmmOutputFormat::Ascii(hmmfile::HmmAsciiFormat::Hmmer3f),
    )
    .unwrap();
    run_cli("hmmpress", &[db.as_os_str()]);
    let fasta = dir.path().join("query.fa");
    let motif = std::str::from_utf8(motif).unwrap();
    fs::write(
        &fasta,
        format!(">hit\n{motif}\n>empty\n>hit_again\n{motif}\n"),
    )
    .unwrap();
    let c_table = dir.path().join("c.tbl");
    let rust_table = dir.path().join("rust.tbl");
    for (program, command, table) in [
        (root().join("hmmer/src/nhmmscan"), None, &c_table),
        (
            PathBuf::from(env!("CARGO_BIN_EXE_hmmer")),
            Some("nhmmscan"),
            &rust_table,
        ),
    ] {
        let output = Command::new(program)
            .args(command)
            .args(["--cpu", "2", "--noali", "--watson", "--tblout"])
            .arg(table)
            .arg(&db)
            .arg(&fasta)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = String::from_utf8(output.stdout).unwrap();
        let model_counts: Vec<_> = report
            .lines()
            .filter_map(|line| line.strip_prefix("Target model(s):"))
            .map(|counts| counts.split_whitespace().next().unwrap())
            .collect();
        assert_eq!(model_counts, ["65"; 3]);
    }
    let rows = table_rows(&fs::read_to_string(rust_table).unwrap());
    let hits: Vec<_> = rows.lines().filter(|line| !line.starts_with('#')).collect();
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().all(|row| row.starts_with("only_hit")));
    assert_eq!(rows, table_rows(&fs::read_to_string(c_table).unwrap()));
}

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

#[test]
fn cli_rebases_pressed_profiles_and_defers_cutoff_checks() {
    use hmmer_pure_rs::{seqmodel, Alphabet, Bg};
    use std::{fs, process::Command};

    let dir = tempfile::tempdir().unwrap();
    let mut state = 42u64;
    let target: Vec<_> = (0..3000)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            b"ACGT"[((state >> 33) & 3) as usize]
        })
        .collect();
    let query = [&target[2800..], &target[..100]].concat();
    let abc = Alphabet::dna();
    let hmm = seqmodel::build_single_seq_hmm(
        "junction",
        &abc.digitize(&query),
        query.len(),
        &abc,
        &Bg::new(&abc),
        0.03125,
        0.75,
    )
    .unwrap();
    let model = dir.path().join("model.hmm");
    hmmfile::write_hmms(
        &mut fs::File::create(&model).unwrap(),
        std::slice::from_ref(&hmm),
        hmmfile::HmmOutputFormat::Ascii(hmmfile::HmmAsciiFormat::Hmmer3f),
    )
    .unwrap();
    run_cli("hmmpress", &[model.as_os_str()]);
    let centered = dir.path().join("centered.fa");
    let centered_seq = [&target[..1200], &query, &target[1500..]].concat();
    fs::write(
        &centered,
        [b">centered\n".as_slice(), &centered_seq, b"\n"].concat(),
    )
    .unwrap();
    let no_hit = dir.path().join("no_hit.fa");
    fs::write(&no_hit, format!(">negative\n{}\n", "ACGT".repeat(30))).unwrap();
    let bg = dir.path().join("bg");
    fs::write(&bg, b"DNA\nA 0.4\nC 0.2\nG 0.2\nT 0.2\n").unwrap();
    let table = dir.path().join("hits.tbl");
    run_cli(
        "nhmmscan",
        &[
            "--cpu".as_ref(),
            "2".as_ref(),
            "--noali".as_ref(),
            "--bgfile".as_ref(),
            bg.as_os_str(),
            "--tblout".as_ref(),
            table.as_os_str(),
            model.as_os_str(),
            centered.as_os_str(),
        ],
    );
    let output = fs::read_to_string(&table).unwrap();
    let first_hit: Vec<_> = output
        .lines()
        .find(|line| !line.starts_with('#'))
        .unwrap()
        .split_whitespace()
        .collect();
    // HMMER 3.4 on this synthetic input gives a full-length interior hit.
    assert_eq!(
        &first_hit[4..14],
        ["1", "300", "1201", "1500", "1201", "1500", "300", "+", "4.4e-95", "306.8"]
    );
    let edges = dir.path().join("edges.fa");
    let mut rc = target.clone();
    rc.reverse();
    for residue in &mut rc {
        *residue = match *residue {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            _ => unreachable!(),
        };
    }
    fs::write(
        &edges,
        [b">fwd\n".as_slice(), &target, b"\n>rev\n", &rc, b"\n"].concat(),
    )
    .unwrap();
    fs::write(&bg, b"DNA\nA 0.7\nC 0.1\nG 0.1\nT 0.1\n").unwrap();
    let report = run_cli(
        "nhmmscan",
        &[
            "--cpu".as_ref(),
            "0".as_ref(),
            "--noali".as_ref(),
            "--bgfile".as_ref(),
            bg.as_os_str(),
            "--tblout".as_ref(),
            table.as_os_str(),
            model.as_os_str(),
            edges.as_os_str(),
        ],
    );
    let output = fs::read_to_string(&table).unwrap();
    let hits: Vec<Vec<_>> = output
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split_whitespace().collect())
        .collect();
    // A heavily biased background overflows the signed Viterbi threshold
    // conversion: match C's returned hit at each end of the synthetic query.
    assert_eq!(hits.len(), 38);
    assert!(hits
        .iter()
        .any(|hit| hit[2] == "fwd" && hit[6..8] == ["2801", "3000"] && hit[13] == "199.8"));
    assert!(hits
        .iter()
        .any(|hit| hit[2] == "fwd" && hit[6..8] == ["1", "100"] && hit[13] == "92.1"));
    assert!(report.lines().any(|line| {
        let fields: Vec<_> = line.split_whitespace().collect();
        fields.get(7..13) == Some(&["1", "100", "[.", "1", "100", "[."])
    }));

    run_cli(
        "nhmmscan",
        &["--cut_ga".as_ref(), model.as_os_str(), no_hit.as_os_str()],
    );
    let custom_bg_with_missing_cutoff = Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["nhmmscan", "--cut_ga", "--bgfile"])
        .arg(&bg)
        .arg(&model)
        .arg(&no_hit)
        .output()
        .unwrap();
    assert!(!custom_bg_with_missing_cutoff.status.success());
    assert!(
        String::from_utf8_lossy(&custom_bg_with_missing_cutoff.stderr)
            .contains("GA bit thresholds unavailable on model")
    );
    let hit_with_missing_cutoff = Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["nhmmscan", "--cut_ga"])
        .arg(model)
        .arg(centered)
        .output()
        .unwrap();
    assert!(!hit_with_missing_cutoff.status.success());
    assert!(String::from_utf8_lossy(&hit_with_missing_cutoff.stderr)
        .contains("GA bit thresholds unavailable on model"));

    let unrelated: Vec<_> = (0..300)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            b"ACGT"[((state >> 33) & 3) as usize]
        })
        .collect();
    let unrelated = seqmodel::build_single_seq_hmm(
        "unrelated",
        &abc.digitize(&unrelated),
        unrelated.len(),
        &abc,
        &Bg::new(&abc),
        0.03125,
        0.75,
    )
    .unwrap();
    let mixed = dir.path().join("mixed.hmm");
    hmmfile::write_hmms(
        &mut fs::File::create(&mixed).unwrap(),
        &[unrelated, hmm],
        hmmfile::HmmOutputFormat::Ascii(hmmfile::HmmAsciiFormat::Hmmer3f),
    )
    .unwrap();
    run_cli("hmmpress", &[mixed.as_os_str()]);
    let c_table = dir.path().join("c.tbl");
    let c_output = Command::new(root().join("hmmer/src/nhmmscan"))
        .args(["--cpu", "0", "--noali", "--tblout"])
        .arg(&c_table)
        .arg(&mixed)
        .arg(&edges)
        .output()
        .unwrap();
    assert!(
        c_output.status.success(),
        "{}",
        String::from_utf8_lossy(&c_output.stderr),
    );
    let expected = table_rows(&fs::read_to_string(c_table).unwrap());
    assert!(expected.contains("junction"));
    assert!(!expected.contains("unrelated"));
    let statistics = |report: &str| {
        report
            .lines()
            .filter(|line| {
                line.starts_with("Residues passing")
                    || line.starts_with("Total number of hits:")
                    || line.starts_with("Target model(s):")
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    for workers in ["0", "3"] {
        let rust = run_cli(
            "nhmmscan",
            &[
                OsStr::new("--cpu"),
                OsStr::new(workers),
                OsStr::new("--noali"),
                OsStr::new("--tblout"),
                table.as_os_str(),
                mixed.as_os_str(),
                edges.as_os_str(),
            ],
        );
        assert_eq!(table_rows(&fs::read_to_string(&table).unwrap()), expected);
        assert_eq!(
            statistics(&rust),
            statistics(&String::from_utf8(c_output.stdout.clone()).unwrap())
        );
    }

    for (suffix, message) in [
        (".h3m", "Bad pressed HMM magic"),
        (".h3i", ".h3i file unrecognized"),
    ] {
        let path = hmmer_pure_rs::ssi::path_with_appended_suffix(&mixed, suffix);
        let original = fs::read(&path).unwrap();
        fs::write(&path, [0; 128]).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg("nhmmscan")
            .arg(&mixed)
            .arg(&edges)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(message),
            "{}",
            String::from_utf8_lossy(&output.stderr),
        );
        fs::write(&path, original).unwrap();
    }
}
