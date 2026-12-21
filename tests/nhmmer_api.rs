//! `NucleotideSearcher` gives exactly what the `nhmmer` command prints, for
//! sequence and FM-index targets.

mod common;

use std::ffi::{OsStr, OsString};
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

#[cfg(unix)]
#[test]
fn cli_autodetects_a_named_pipe_with_one_writer() {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target");
    let query = dir.path().join("query.fa");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    assert!(Command::new("mkfifo")
        .arg(&target)
        .status()
        .unwrap()
        .success());

    let run = |program: &Path, prefix: &[&str], query: &Path| {
        let mut child = Command::new(program)
            .args(prefix)
            .args(["--cpu", "0", "--noali", "--watson"])
            .arg(query)
            .arg(&target)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let send = loop {
            match OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&target)
            {
                Ok(mut writer) => break writeln!(writer, ">target\n{motif}"),
                Err(e) if e.raw_os_error() == Some(libc::ENXIO) && Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => break Err(e),
            }
        };
        if let Err(e) = send {
            let _ = child.kill();
            let _ = child.wait();
            panic!("writing to {program:?}: {e}");
        }
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("{program:?} did not finish after the only writer closed");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        child.wait_with_output().unwrap()
    };
    let report = |output: std::process::Output| {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with("# CPU time") && !line.starts_with("# Mc/sec"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let c = report(run(&root().join("hmmer/src/nhmmer"), &[], &query));
    assert!(c.contains("Total number of hits:                      1"));
    let rust_cli = Path::new(env!("CARGO_BIN_EXE_hmmer"));
    let rust = report(run(rust_cli, &["nhmmer"], &query));
    assert_eq!(rust, c);

    let queries = dir.path().join("queries.fa");
    std::fs::write(&queries, format!(">query1\n{motif}\n>query2\n{motif}\n")).unwrap();
    let output = run(rust_cli, &["nhmmer", "--qsingle_seqs"], &queries);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stdout).contains("\n//\n"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("isn't rewindable"));
}

#[test]
fn max_search_accepts_one_node_model() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("one.hmm");
    let query = dir.path().join("one.fa");
    let targets = dir.path().join("targets.fa");
    let table = dir.path().join("table.txt");
    std::fs::write(&query, ">one\nA\n").unwrap();
    std::fs::write(
        &targets,
        format!(">control\n{}\n>short\nACGT\n", "ACGT".repeat(40)),
    )
    .unwrap();
    run_cli(
        "hmmbuild",
        &[
            "--dna".as_ref(),
            "--seed".as_ref(),
            "23".as_ref(),
            model.as_os_str(),
            query.as_os_str(),
        ],
    );
    run_cli(
        "nhmmer",
        &[
            "--max".as_ref(),
            "--cpu".as_ref(),
            "0".as_ref(),
            "--noali".as_ref(),
            "-T".as_ref(),
            "-100".as_ref(),
            "--incT".as_ref(),
            "-100".as_ref(),
            "--tblout".as_ref(),
            table.as_os_str(),
            model.as_os_str(),
            targets.as_os_str(),
        ],
    );
    assert!(std::fs::read_to_string(table)
        .unwrap()
        .lines()
        .all(|line| line.starts_with('#')));
}

#[test]
fn cli_reopens_blastdb_target_and_keeps_local_precedence() {
    use std::{fs, process::Command};

    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fs::create_dir(&db_dir).unwrap();
    let paths = std::env::join_paths([dir.path().join("missing"), db_dir.clone()]).unwrap();
    fs::write(
        db_dir.join("target.fa"),
        format!(">environment\n{}\n", "ACGT".repeat(12)),
    )
    .unwrap();
    let model = root().join("hmmer/tutorial/MADE1.hmm");
    let input = fs::read_to_string(model).unwrap();
    fs::write(dir.path().join("queries.hmm"), input.repeat(2)).unwrap();

    let run = || {
        Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .args([
                "nhmmer",
                "--cpu",
                "0",
                "--noali",
                "queries.hmm",
                "target.fa",
            ])
            .env("BLASTDB", &paths)
            .current_dir(dir.path())
            .output()
            .unwrap()
    };
    let check_residues = |residues| {
        let output = run();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("Target sequences:") && line.contains(residues))
                .count(),
            2,
            "{text}"
        );
    };
    check_residues("(96 residues searched)");
    let local = dir.path().join("target.fa");
    fs::write(&local, format!(">local\n{}\n", "ACGT".repeat(16))).unwrap();
    check_residues("(128 residues searched)");
    fs::write(local, b"this is not a sequence database\n").unwrap();
    let output = run();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("target.fa"));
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

fn run_c(prog: &str, args: &[&OsStr]) -> String {
    let output = std::process::Command::new(root().join(prog))
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{prog}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn compare_c_fasta_tables(dir: &Path, opts: &[&OsStr], query: &Path, target: &Path) -> String {
    let c_table = dir.join("c.tbl");
    let rust_table = dir.join("rust.tbl");
    let args = |table: &Path| {
        let mut args: Vec<OsString> = opts.iter().map(|arg| arg.to_os_string()).collect();
        args.extend([
            "--tblout".into(),
            table.as_os_str().to_os_string(),
            query.as_os_str().to_os_string(),
            target.as_os_str().to_os_string(),
        ]);
        args
    };
    let c_args = args(&c_table);
    let r_args = args(&rust_table);
    let c_report = run_c(
        "hmmer/src/nhmmer",
        &c_args.iter().map(|arg| arg.as_os_str()).collect::<Vec<_>>(),
    );
    let r_report = run_cli(
        "nhmmer",
        &r_args.iter().map(|arg| arg.as_os_str()).collect::<Vec<_>>(),
    );
    let expected = table_rows(&std::fs::read_to_string(c_table).unwrap());
    assert_eq!(
        table_rows(&std::fs::read_to_string(rust_table).unwrap()),
        expected
    );
    let counters = |report: &str| {
        report
            .lines()
            .filter(|line| {
                line.starts_with("Target sequences:")
                    || line.starts_with("Residues passing")
                    || line.starts_with("Total number of hits:")
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(counters(&r_report), counters(&c_report));
    expected
}

#[test]
fn nucleotide_hmm_cutoffs_use_the_first_ascii_value_like_c() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("target.fa");
    let model = dir.path().join("query.hmm");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    for (asserted, sequence) in [
        ("--dna", motif.to_string()),
        ("--rna", motif.replace('T', "U")),
    ] {
        std::fs::write(&fasta, format!(">fixture\n{sequence}\n")).unwrap();
        run_c(
            "hmmer/src/nhmmer",
            &[
                "--cpu".as_ref(),
                "0".as_ref(),
                "--noali".as_ref(),
                asserted.as_ref(),
                "--hmmout".as_ref(),
                model.as_os_str(),
                fasta.as_os_str(),
                fasta.as_os_str(),
            ],
        );
        let text = std::fs::read_to_string(&model).unwrap().replacen(
            "\nSTATS LOCAL MSV",
            "\nGA    20.0 200.0\nTC    25.0 200.0\nNC    30.0 200.0\nSTATS LOCAL MSV",
            1,
        );
        std::fs::write(&model, text).unwrap();
        let hmm = hmmfile::read_first_hmm_file_auto(&model).unwrap();
        assert_eq!(hmm.cutoff, [20., 20., 25., 25., 30., 30.]);
        for flag in ["--cut_ga", "--cut_tc", "--cut_nc"] {
            let opts = ["--cpu", "0", "--noali", flag].map(OsStr::new);
            let table = compare_c_fasta_tables(dir.path(), &opts, &model, &fasta);
            assert_eq!(
                table.lines().filter(|line| !line.starts_with('#')).count(),
                1
            );
        }
    }
}

#[test]
fn nhmmer_stockholm_hit_and_alignment_cutoffs_are_independent() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.sto");
    let target = dir.path().join("target.fa");
    let table = dir.path().join("hits.tbl");
    let alignment = dir.path().join("hits.sto");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    std::fs::write(&target, format!(">fixture\n{motif}\n")).unwrap();
    let args = [
        "--cpu".as_ref(),
        "0".as_ref(),
        "--noali".as_ref(),
        "--qformat".as_ref(),
        "stockholm".as_ref(),
        "--cut_ga".as_ref(),
        "--tblout".as_ref(),
        table.as_os_str(),
        "-A".as_ref(),
        alignment.as_os_str(),
        query.as_os_str(),
        target.as_os_str(),
    ];
    for (cutoffs, reports, includes) in [
        ("20.0 200.0", 1, false),
        ("200.0 20.0", 0, false),
        ("20.0 25.0", 1, true),
    ] {
        std::fs::write(
            &query,
            format!("# STOCKHOLM 1.0\n#=GF ID query\n#=GF GA {cutoffs}\nfirst {motif}\nsecond {motif}\n//\n"),
        )
        .unwrap();
        let c = run_c("hmmer/src/nhmmer", &args);
        let expected = table_rows(&std::fs::read_to_string(&table).unwrap());
        let expected_alignment = std::fs::read(&alignment).unwrap();
        assert_eq!(
            expected
                .lines()
                .filter(|line| !line.starts_with('#'))
                .count(),
            reports
        );
        assert_eq!(
            c.contains("No hits satisfy inclusion thresholds"),
            !includes
        );
        assert_eq!(!expected_alignment.is_empty(), includes);
        let rust = run_cli("nhmmer", &args);
        assert_eq!(
            table_rows(&std::fs::read_to_string(&table).unwrap()),
            expected
        );
        assert_eq!(
            rust.contains("No hits satisfy inclusion thresholds"),
            !includes
        );
        assert_eq!(std::fs::read(&alignment).unwrap(), expected_alignment);
    }
}

#[test]
fn threaded_fasta_windows_follow_the_c_record_limit() {
    fn dna(state: &mut u64, length: usize) -> String {
        (0..length)
            .map(|_| {
                *state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                char::from(b"ACGT"[((*state >> 33) & 3) as usize])
            })
            .collect()
    }
    let dir = tempfile::tempdir().unwrap();
    let mut state = 813u64;
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    let model = dna(&mut state, 300);
    std::fs::write(&query, format!(">query\n{model}\n")).unwrap();
    let sequence = format!(
        "{}{model}{}",
        dna(&mut state, 39_850),
        dna(&mut state, 10_000)
    );
    let opts = [
        "--cpu",
        "2",
        "--watson",
        "--dna",
        "--w_length",
        "40",
        "--block_length",
        "50000",
    ]
    .map(OsStr::new);
    for records in [999, 1000] {
        let mut fasta: String = (0..records)
            .map(|i| format!(">small{i}\nACGTACGTAC\n"))
            .collect();
        fasta.push_str(&format!(">long\n{sequence}\n"));
        std::fs::write(&target, fasta).unwrap();
        let hits = compare_c_fasta_tables(dir.path(), &opts, &query, &target);
        assert_eq!(
            hits.lines()
                .filter(|l| !l.starts_with('#') && !l.is_empty())
                .count(),
            if records == 999 { 2 } else { 1 }
        );
    }
}

#[test]
fn threaded_fasta_scores_short_partials_before_reusing_them_as_overlap() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    // The first record leaves 100 residues in the block. The C reader
    // nevertheless requests 2,500 residues for the next record, and retains
    // that entire fragment as context when continuing with MAXL = 3,000.
    std::fs::write(
        &target,
        format!(
            ">first\n{}\n>long\n{}{motif}{}\n",
            "A".repeat(49_900),
            "A".repeat(1000),
            "A".repeat(3600),
        ),
    )
    .unwrap();
    let options = [
        "--cpu",
        "1",
        "--watson",
        "--dna",
        "--w_length",
        "3000",
        "--block_length",
        "50000",
    ]
    .map(OsStr::new);
    let rows = compare_c_fasta_tables(dir.path(), &options, &query, &target);
    assert!(rows.lines().any(|line| line.starts_with("long ")));
}

#[test]
fn genbank_and_embl_targets_stream_across_search_windows() {
    use std::fmt::Write;
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target");
    let motif = "GGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG";
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    let first = "A".repeat(49_900);
    let second = format!(
        "{}{motif}{}{motif}{}",
        "A".repeat(1000),
        "A".repeat(48_880),
        "A".repeat(800),
    );
    for format in ["genbank", "embl"] {
        let mut file = String::new();
        for (name, residues) in [("first", &first), ("long", &second)] {
            if format == "genbank" {
                writeln!(file, "LOCUS       {name} {} bp DNA\nORIGIN", residues.len()).unwrap();
            } else {
                writeln!(
                    file,
                    "ID   {name}; SV 1; linear; genomic DNA; STD; UNC; {} BP.\nSQ   Sequence {} BP;",
                    residues.len(),
                    residues.len()
                )
                .unwrap();
            }
            for (i, chunk) in residues.as_bytes().chunks(60).enumerate() {
                let bases = std::str::from_utf8(chunk).unwrap();
                if format == "genbank" {
                    writeln!(file, "{:>9} {bases}", i * 60 + 1).unwrap();
                } else {
                    writeln!(file, "     {bases} {}", i * 60 + chunk.len()).unwrap();
                }
            }
            writeln!(file, "//").unwrap();
        }
        std::fs::write(&target, file).unwrap();
        for cpu in ["0", "1"] {
            let opts = [
                "--cpu",
                cpu,
                "--dna",
                "--block_length",
                "50000",
                "--tformat",
                format,
            ]
            .map(OsStr::new);
            let hits = compare_c_fasta_tables(dir.path(), &opts, &query, &target);
            assert_eq!(
                hits.lines()
                    .filter(|line| line.starts_with("long "))
                    .count(),
                2
            );
        }
    }
}

#[test]
fn nhmmer_reads_commented_and_gzipped_hmm_queries() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let target = root().join("hmmer/tutorial/dna_target.fa");
    let mut commented = b"\n# comment before the first model\n".to_vec();
    commented.extend(std::fs::read(root().join("hmmer/tutorial/MADE1.hmm")).unwrap());
    let plain = dir.path().join("commented.hmm");
    std::fs::write(&plain, &commented).unwrap();
    let gz = dir.path().join("commented.hmm.gz");
    let mut writer = flate2::write::GzEncoder::new(
        std::fs::File::create(&gz).unwrap(),
        flate2::Compression::default(),
    );
    writer.write_all(&commented).unwrap();
    writer.finish().unwrap();
    let opts = ["--cpu", "0", "-Z", "0.0000015"].map(OsStr::new);
    assert_eq!(
        compare_c_fasta_tables(dir.path(), &opts, &plain, &target),
        compare_c_fasta_tables(dir.path(), &opts, &gz, &target)
    );
}

#[test]
fn cli_accepts_models_without_optional_stats_on_fasta_and_fm_targets() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("query.fa");
    let calibrated = dir.path().join("calibrated.hmm");
    let query = dir.path().join("query.hmm");
    let fm = dir.path().join("target.fm");
    std::fs::write(
        &fasta,
        b">query\nGGGTTGGACCACTCAGGTACTCTAGATTCGTTGGCCAGTATAATGTGATTATGTAAAAAACAGTGTCCCTTTGTCATGCG\n",
    )
    .unwrap();
    let build = ["--cpu", "0", "--noali", "--hmmout"].map(OsStr::new);
    let mut args = build.to_vec();
    args.extend([calibrated.as_os_str(), fasta.as_os_str(), fasta.as_os_str()]);
    run_c("hmmer/src/nhmmer", &args);
    run_c(
        "hmmer/src/makehmmerdb",
        &[fasta.as_os_str(), fm.as_os_str()],
    );
    let model = std::fs::read_to_string(calibrated).unwrap();
    let model: String = model
        .split_inclusive('\n')
        .filter(|line| !line.starts_with("STATS "))
        .collect();
    std::fs::write(&query, model).unwrap();
    let model = hmmfile::read_first_hmm_file_auto(&query).unwrap();
    assert!(matches!(
        NucleotideSearcher::new(&model).err(),
        Some(hmmer_pure_rs::errors::HmmerError::NotCalibrated(_))
    ));

    for (target, format) in [(&fasta, "fasta"), (&fm, "fmindex")] {
        for extra in [
            &[][..],
            &["--F1", "1", "--F2", "1", "--F3", "1", "-T", "0"][..],
        ] {
            let mut args = ["--cpu", "0", "--noali", "--tformat", format]
                .map(OsStr::new)
                .to_vec();
            args.extend(extra.iter().map(OsStr::new));
            let hits = compare_c_fasta_tables(dir.path(), &args, &query, target);
            assert!(
                hits.lines()
                    .all(|line| line.starts_with('#') || line.is_empty()),
                "{hits}"
            );
        }
    }
}

const MASKED_QUERY: &str =
    "TTTAGCGAACACAAGCGGCATGGGTCTCGGCACGGCGAACTAAAACGTCCCCTGCATGTAGTGTATACATGTTTGTGCTCAACATTAA";

#[test]
fn nucleotide_background_files_match_c_rounding_tolerance() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("query.hmm");
    let target = dir.path().join("target.fa");
    let bgfile = dir.path().join("rounded.bg");
    std::fs::write(&target, format!(">query\n{MASKED_QUERY}\n")).unwrap();
    let mut build = ["--cpu", "0", "--dna", "--seed", "23"]
        .map(OsStr::new)
        .to_vec();
    build.extend([model.as_os_str(), target.as_os_str()]);
    run_c("hmmer/src/hmmbuild", &build);

    let c_table = dir.path().join("c.tbl");
    let r_table = dir.path().join("rust.tbl");
    let arg_prefix = ["--cpu", "0", "--max", "--bgfile"].map(OsStr::new);
    let abc = hmmer_pure_rs::Alphabet::dna();
    // Float bit patterns from the bundled p7_bg_Read on accepted files.
    for (last, normalized) in [
        (".399", None),
        (
            ".399001",
            Some([0x3dcd013a, 0x3e4d013a, 0x3e99c0ec, 0x3ecc7e28]),
        ),
        (
            ".3995",
            Some([0x3dcce707, 0x3e4ce707, 0x3e99ad45, 0x3ecca575]),
        ),
        (
            ".401",
            Some([0x3dcc986c, 0x3e4c986c, 0x3e997251, 0x3ecd1b5c]),
        ),
        (".401001", None),
        ("nan", None),
        ("inf", None),
    ] {
        std::fs::write(&bgfile, format!("DNA\nA .1\nC .2\nG .3\nT {last}\n")).unwrap();
        let run = |program: &mut std::process::Command, table: &Path| {
            program
                .args(arg_prefix)
                .arg(&bgfile)
                .arg("--tblout")
                .arg(table)
                .arg(&model)
                .arg(&target)
                .output()
                .unwrap()
        };
        let c_run = run(
            &mut std::process::Command::new(root().join("hmmer/src/nhmmer")),
            &c_table,
        );
        let rust_run = run(
            std::process::Command::new(env!("CARGO_BIN_EXE_hmmer")).arg("nhmmer"),
            &r_table,
        );
        assert_eq!(c_run.status.success(), normalized.is_some(), "C, T={last}");
        assert_eq!(
            rust_run.status.success(),
            normalized.is_some(),
            "Rust, T={last}"
        );

        let mut bg = hmmer_pure_rs::Bg::new(&abc);
        let read = bg.read_file(&abc, &bgfile);
        if let Some(bits) = normalized {
            read.unwrap();
            assert!(bg.f.iter().map(|p| p.to_bits()).eq(bits), "T={last}");
            assert_eq!(
                table_rows(&std::fs::read_to_string(&r_table).unwrap()),
                table_rows(&std::fs::read_to_string(&c_table).unwrap()),
                "T={last}"
            );
        } else {
            assert!(read.is_err(), "T={last}");
        }
    }
}

#[test]
fn nucleotide_clis_preserve_model_masks_when_rescoring_envelopes() {
    let dir = tempfile::tempdir().unwrap();
    let msa = dir.path().join("query.sto");
    let model = dir.path().join("masked.hmm");
    let target = dir.path().join("target.fa");
    let query = MASKED_QUERY;
    let mask = format!("{}{}{}", ".".repeat(17), "m".repeat(49), ".".repeat(22));
    std::fs::write(
        &msa,
        format!("# STOCKHOLM 1.0\n#=GF ID masked\nquery   {query}\n#=GC MM {mask}\n//\n"),
    )
    .unwrap();
    let biased = format!("{}{}{}", &query[..17], "A".repeat(49), &query[66..]);
    std::fs::write(&target, format!(">original\n{query}\n>biased\n{biased}\n")).unwrap();

    let mut build = ["--cpu", "0", "--dna", "--seed", "23"]
        .map(OsStr::new)
        .to_vec();
    build.extend([model.as_os_str(), msa.as_os_str()]);
    run_c("hmmer/src/hmmbuild", &build);
    run_c("hmmer/src/hmmpress", &[model.as_os_str()]);

    let c_table = dir.path().join("c.tbl");
    let r_table = dir.path().join("rust.tbl");
    for program in ["nhmmer", "nhmmscan"] {
        let args = |table: &Path| {
            let mut args = [
                "--cpu", "0", "--max", "--watson", "--seed", "23", "--tblout",
            ]
            .map(OsStr::new)
            .to_vec();
            args.extend([table.as_os_str(), model.as_os_str(), target.as_os_str()]);
            args.into_iter()
                .map(OsStr::to_os_string)
                .collect::<Vec<_>>()
        };
        run_c(
            &format!("hmmer/src/{program}"),
            &args(&c_table)
                .iter()
                .map(OsString::as_os_str)
                .collect::<Vec<_>>(),
        );
        run_cli(
            program,
            &args(&r_table)
                .iter()
                .map(OsString::as_os_str)
                .collect::<Vec<_>>(),
        );
        let expected = table_rows(&std::fs::read_to_string(&c_table).unwrap());
        let rows: Vec<_> = expected
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect();
        assert_eq!(rows.len(), 2, "{program}: {expected}");
        assert!(
            rows.iter()
                .all(|row| { row.split_whitespace().skip(6).take(2).eq(["1", "87"]) }),
            "{program}: {expected}"
        );
        assert_eq!(
            table_rows(&std::fs::read_to_string(&r_table).unwrap()),
            expected
        );
    }
}

#[test]
fn nucleotide_mask_is_preserved_in_default_envelope_scoring() {
    let dir = tempfile::tempdir().unwrap();
    let msa = dir.path().join("query.sto");
    let model = dir.path().join("end.hmm");
    let target = dir.path().join("target.fa");
    let query = MASKED_QUERY;
    let mask = format!("{}m", ".".repeat(query.len() - 1));
    std::fs::write(
        &msa,
        format!("# STOCKHOLM 1.0\n#=GF ID end\nquery   {query}\n#=GC MM {mask}\n//\n"),
    )
    .unwrap();
    std::fs::write(
        &target,
        format!(
            ">original\n{query}\n>end-mismatch\n{}C\n>biased-end\n{}{}C\n",
            &query[..query.len() - 1],
            &query[..38],
            "A".repeat(49),
        ),
    )
    .unwrap();
    let mut build = ["--cpu", "0", "--dna", "--seed", "23"]
        .map(OsStr::new)
        .to_vec();
    build.extend([model.as_os_str(), msa.as_os_str()]);
    run_c("hmmer/src/hmmbuild", &build);

    let opts = [
        "--cpu", "0", "--max", "--watson", "--seed", "23", "-E", "2.25e-27",
    ]
    .map(OsStr::new);
    let hits = compare_c_fasta_tables(dir.path(), &opts, &model, &target);
    let rows: Vec<_> = hits.lines().filter(|line| !line.starts_with('#')).collect();
    assert_eq!(rows.len(), 1, "{hits}");
    assert!(rows[0].starts_with("end-mismatch "), "{hits}");
}

#[test]
fn nucleotide_clis_match_c_bias_filtering_without_compo_annotation() {
    let dir = tempfile::tempdir().unwrap();
    let query = dir.path().join("query.fa");
    let target = dir.path().join("target.fa");
    let annotated = dir.path().join("annotated.hmm");
    let model = dir.path().join("unannotated.hmm");
    let motif = "AAAATAAATAAAATTACAAAAGAAAAAAATTAAAAGTAAAAAAAACAAAAAACATAAATCAAAATGCAAAAAACGAATAAATAAGAATAACAATATACGTCAATAAGGAACGGAAAAAGA";
    let flank = "A".repeat(200);
    std::fs::write(&query, format!(">query\n{motif}\n")).unwrap();
    std::fs::write(
        &target,
        format!(
            ">match\n{flank}{motif}{flank}\n>poly\n{}\n",
            "A".repeat(520)
        ),
    )
    .unwrap();
    let mut args = ["--cpu", "0", "--dna", "--noali", "--hmmout"]
        .map(OsStr::new)
        .to_vec();
    args.extend([annotated.as_os_str(), query.as_os_str(), target.as_os_str()]);
    run_c("hmmer/src/nhmmer", &args);
    let original = std::fs::read_to_string(annotated).unwrap();
    let unannotated: String = original
        .split_inclusive('\n')
        .filter(|line| !line.trim_start().starts_with("COMPO "))
        .collect();
    assert!(unannotated.len() < original.len());
    std::fs::write(&model, unannotated).unwrap();

    let opts = ["--cpu", "0", "--noali"].map(OsStr::new);
    let hits = compare_c_fasta_tables(dir.path(), &opts, &model, &target);
    assert_eq!(
        hits.lines()
            .filter(|line| line.starts_with("match "))
            .count(),
        1
    );
    let fm = dir.path().join("target.fm");
    run_c(
        "hmmer/src/makehmmerdb",
        &[target.as_os_str(), fm.as_os_str()],
    );
    let mut fm_opts = opts.to_vec();
    fm_opts.extend(["--tformat", "fmindex"].map(OsStr::new));
    compare_c_fasta_tables(dir.path(), &fm_opts, &model, &fm);

    run_c("hmmer/src/hmmpress", &[model.as_os_str()]);
    let c_table = dir.path().join("scan-c.tbl");
    let rust_table = dir.path().join("scan-rust.tbl");
    let scan_args = |table: &Path| {
        let mut args = opts.map(OsStr::to_os_string).to_vec();
        args.extend([
            OsString::from("--tblout"),
            table.as_os_str().to_os_string(),
            model.as_os_str().to_os_string(),
            target.as_os_str().to_os_string(),
        ]);
        args
    };
    let c_args = scan_args(&c_table);
    let rust_args = scan_args(&rust_table);
    run_c(
        "hmmer/src/nhmmscan",
        &c_args.iter().map(OsString::as_os_str).collect::<Vec<_>>(),
    );
    run_cli(
        "nhmmscan",
        &rust_args
            .iter()
            .map(OsString::as_os_str)
            .collect::<Vec<_>>(),
    );
    let expected = table_rows(&std::fs::read_to_string(c_table).unwrap());
    assert_eq!(
        expected
            .lines()
            .filter(|line| line.starts_with("query "))
            .count(),
        1
    );
    assert_eq!(
        table_rows(&std::fs::read_to_string(rust_table).unwrap()),
        expected
    );
}

#[test]
fn restricted_nhmmer_reads_standard_easel_sequence_index() {
    let dir = tempfile::tempdir().unwrap();
    let query = root().join("hmmer/tutorial/MADE1.hmm");
    let fasta = dir.path().join("indexed.fa");
    let ssi = dir.path().join("indexed.fa.ssi");
    std::fs::write(
        &fasta,
        b">exclude\nACGTACGTACGTACGTACGTACGT\n>start\nACGTACGTACGTACGTACGTACGT\n>last\nACGTACGTACGTACGTACGTACGT\n",
    )
    .unwrap();
    run_c(
        "hmmer/easel/miniapps/esl-sfetch",
        &[OsStr::new("--index"), fasta.as_os_str()],
    );
    let opts = [
        OsStr::new("--cpu"),
        OsStr::new("0"),
        OsStr::new("--dna"),
        OsStr::new("--restrictdb_stkey"),
        OsStr::new("start"),
        OsStr::new("--restrictdb_n=-1"),
        OsStr::new("--ssifile"),
        ssi.as_os_str(),
    ];
    compare_c_fasta_tables(dir.path(), &opts, &query, &fasta);
}
