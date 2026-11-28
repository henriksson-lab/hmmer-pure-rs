//! Helpers shared by the `<command>_api.rs` tests, which check that a library
//! API produces exactly what the corresponding CLI command prints.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{Alphabet, Sequence};

pub fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// A path for a test output file, under the cargo target directory.
pub fn scratch(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

pub fn read_seqs(path: &Path, abc: &Alphabet) -> Vec<Sequence> {
    let mut file = open_seq_file(path, abc).unwrap();
    let mut sq = Sequence::new();
    let mut out = Vec::new();
    while file.read(&mut sq).unwrap() {
        out.push(sq.clone());
    }
    out
}

/// Run `hmmer <command> <args>`; panic unless it succeeds; return stdout.
pub fn run_cli(command: &str, args: &[&std::ffi::OsStr]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .arg(command)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// The per-query blocks of a search report: from the first `Query:` line to
/// the end, minus the `-A` confirmation lines and the final `[ok]`.
pub fn query_blocks(stdout: &str) -> String {
    let start = stdout.find("Query:").unwrap();
    stdout[start..]
        .lines()
        .filter(|l| !l.starts_with("# Alignment of") && !l.starts_with("# No hits satisfy"))
        .filter(|l| *l != "[ok]")
        .map(|l| format!("{l}\n"))
        .collect()
}

/// Table rows without the provenance footer, which names files and dates.
pub fn table_rows(table: &str) -> String {
    let end = table.find("#\n# Program:").unwrap();
    table[..end].to_string()
}
