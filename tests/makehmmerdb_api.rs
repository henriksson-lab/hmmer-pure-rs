//! `build_fm_database` writes the bytes `makehmmerdb` writes, and the result
//! can be searched without touching disk.

mod common;

use common::{root, run_cli, scratch};
use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::fm_build::{build_fm_database, FmBuildOptions};
use hmmer_pure_rs::{hmmfile, FmDatabase, NucleotideSearcher};

#[test]
fn in_memory_database_matches_cli_file() {
    let fasta = root().join("hmmer/tutorial/dna_target.fa");
    for (tag, opts) in [("default", vec![]), ("fwd", vec!["--fwd_only"])] {
        let out = scratch(&format!("makehmmerdb_api_{tag}.db"));
        let mut args: Vec<&std::ffi::OsStr> = opts.iter().map(|o| o.as_ref()).collect();
        args.extend([fasta.as_os_str(), out.as_os_str()]);
        run_cli("makehmmerdb", &args);

        let mut options = FmBuildOptions::default();
        options.forward_only = tag == "fwd";
        let bytes = build_fm_database(&std::fs::read(&fasta).unwrap(), &options).unwrap();
        assert!(bytes == std::fs::read(&out).unwrap(), "{tag}");
    }
}

#[test]
fn search_an_index_built_in_memory() {
    let fasta = std::fs::read(root().join("hmmer/tutorial/dna_target.fa")).unwrap();
    let mut options = FmBuildOptions::default();
    options.alphabet = Some(AlphabetType::Dna);
    let db = FmDatabase::from_bytes(&build_fm_database(&fasta, &options).unwrap()).unwrap();
    let hmm = hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/MADE1.hmm")).unwrap();
    let results = NucleotideSearcher::new(&hmm)
        .unwrap()
        .search_fm(&db)
        .unwrap();
    let mut tbl = Vec::new();
    results.write_tblout(&mut tbl, true).unwrap();

    let db_path = scratch("makehmmerdb_api_search.db");
    std::fs::write(&db_path, build_fm_database(&fasta, &options).unwrap()).unwrap();
    let cli_tbl = scratch("makehmmerdb_api_search.tbl");
    run_cli(
        "nhmmer",
        &[
            "--tblout".as_ref(),
            cli_tbl.as_os_str(),
            root().join("hmmer/tutorial/MADE1.hmm").as_os_str(),
            db_path.as_os_str(),
        ],
    );
    let cli = std::fs::read_to_string(cli_tbl).unwrap();
    let rows = &cli[..cli.find("#\n# Program:").unwrap()];
    assert_eq!(rows, String::from_utf8(tbl).unwrap());
    assert!(results.reported_hits().count() > 0);
}

#[test]
fn bad_options_and_empty_input_are_errors() {
    let mut options = FmBuildOptions::default();
    options.sa_freq = 3;
    assert!(build_fm_database(b">a\nACGT\n", &options).is_err());
    assert!(build_fm_database(b"", &FmBuildOptions::default()).is_err());
}
