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

fn made1_tblout(db: &[u8]) -> String {
    let hmm = hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/MADE1.hmm")).unwrap();
    let results = NucleotideSearcher::new(&hmm)
        .unwrap()
        .search_fm(&FmDatabase::from_bytes(db).unwrap())
        .unwrap();
    let mut tbl = Vec::new();
    results.write_tblout(&mut tbl, false).unwrap();
    String::from_utf8(tbl).unwrap()
}

/// The occurrence-table block width (`--bin_length`) is read from the file:
/// 4096 used to index past the tables, 32 and 128 to give no hits.
#[test]
fn every_bin_length_searches_like_the_default() {
    let fasta = std::fs::read(root().join("hmmer/tutorial/dna_target.fa")).unwrap();
    let mut options = FmBuildOptions::default();
    options.alphabet = Some(AlphabetType::Dna);
    let expected = made1_tblout(&build_fm_database(&fasta, &options).unwrap());
    assert!(!expected.is_empty());
    for (bin_length, sa_freq) in [(32, 1), (128, 2), (4096, 1024)] {
        options.bin_length = bin_length;
        options.sa_freq = sa_freq;
        let db = build_fm_database(&fasta, &options).unwrap();
        assert_eq!(made1_tblout(&db), expected, "bin_length {bin_length}");
    }
}

/// Truncated or corrupted databases are rejected or searched, never panic.
#[test]
fn damaged_databases_do_not_panic() {
    let hmm = hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/MADE1.hmm")).unwrap();
    let searcher = NucleotideSearcher::new(&hmm).unwrap();
    let fasta = b">a\nACGTTGCAAGGCTTAACCGGTTAAACCCGGGTTTNNNACGTAGCTAGCTAGGATCGA\n>b\nTTGACCA\n";
    let mut options = FmBuildOptions::default();
    options.alphabet = Some(AlphabetType::Dna);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for forward_only in [false, true] {
        options.forward_only = forward_only;
        let db = build_fm_database(fasta, &options).unwrap();
        for cut in 0..db.len() {
            if let Ok(d) = FmDatabase::from_bytes(&db[..cut]) {
                let _ = searcher.search_fm(&d);
            }
        }
        for _ in 0..2000 {
            let mut bad = db.clone();
            for _ in 0..1 + next() % 3 {
                let at = next() as usize % bad.len();
                let value = [0u32, 1, 0xffff_ffff, 0x8000_0000, next() as u32][next() as usize % 5];
                for (i, b) in value.to_le_bytes().iter().enumerate() {
                    if let Some(slot) = bad.get_mut(at + i) {
                        *slot = *b;
                    }
                }
            }
            if let Ok(d) = FmDatabase::from_bytes(&bad) {
                let _ = searcher.search_fm(&d);
            }
        }
    }
}

#[test]
fn protein_database_is_rejected() {
    let mut options = FmBuildOptions::default();
    options.alphabet = Some(AlphabetType::Amino);
    let db = build_fm_database(b">p\nACDEFGHIKLMNPQRSTVWY\n", &options).unwrap();
    assert!(FmDatabase::from_bytes(&db).is_err());
}
