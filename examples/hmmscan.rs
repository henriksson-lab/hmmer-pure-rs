//! The library form of `hmmscan`: compare query sequences with a database of
//! profile HMMs.
//!
//! ```text
//! cargo run --release --example hmmscan -- [models.hmm] [queries.fa]
//! ```
//!
//! Defaults to the tutorial models (globins4, fn3, Pkinase) and globin
//! sequences. The models are read from text and pressed in memory, so no
//! `hmmpress` files are needed; to use a database `hmmpress` already wrote,
//! use `HmmDatabase::read_pressed(path)` instead. Writes the text report to
//! stdout, as `hmmscan` does (minus its banner), and the per-domain table to
//! stderr.

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{hmmfile, HmmDatabase, ScanOptions, Scanner, Sequence};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let models = match args.get(1) {
        Some(path) => hmmfile::read_hmm_file_auto(Path::new(path))?,
        None => ["globins4.hmm", "fn3.hmm", "Pkinase.hmm"]
            .iter()
            .map(|m| hmmfile::read_first_hmm_file_auto(&Path::new("hmmer/tutorial").join(m)))
            .collect::<HmmerResult<_>>()?,
    };
    let query_path = args
        .get(2)
        .map_or("hmmer/tutorial/globins45.fa", String::as_str);

    // Models within a query are scored in parallel (`options.threads`).
    let mut scanner = Scanner::with_options(HmmDatabase::press(models)?, ScanOptions::default())?;

    let mut queries = open_seq_file(Path::new(query_path), scanner.alphabet())?;
    let mut query = Sequence::new();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut domtbl = io::stderr().lock();
    let mut first = true;
    while queries.read(&mut query)? {
        let results = scanner.scan(&query)?;
        results.write_report(&mut out, &ReportOptions::default())?;
        results.write_domtblout(&mut domtbl, first)?;
        first = false;
    }
    out.flush()?;
    Ok(())
}
