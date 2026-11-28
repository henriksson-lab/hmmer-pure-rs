//! The library form of `nhmmer`: search a DNA model against DNA sequences
//! or an FM-index database, and write nhmmer's reports.
//!
//! ```text
//! cargo run --release --example nhmmer -- [query.hmm] [targets.fa | targets.fmdb]
//! ```
//!
//! Defaults to the tutorial MADE1 model and `dna_target.fa`. Writes the text
//! report to stdout and the hit table (`--tblout`) to stderr. A target file
//! made by `makehmmerdb` is searched as an FM index.
//!
//! Notes:
//! - `NucleotideSearchOptions::default()` equals the nhmmer defaults; change
//!   `options.pipeline` for thresholds and filters, `options.strands` for
//!   `--watson`/`--crick`, `options.window_length` for `--w_length`.
//! - Sequence targets are streamed: `add` buffers them and searches each
//!   batch in parallel, so a genome need not be loaded whole. An FM index is
//!   searched in one call.
//! - A DNA query sequence (rather than a model) can be turned into a model
//!   with `SequenceModelBuilder` and `SequenceScoring::nucleotide()`.

use std::io::{self, Read, Write};
use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::report::ReportOptions;
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{hmmfile, FmDatabase, NucleotideSearchOptions, NucleotideSearcher, Sequence};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let hmm_path = args
        .get(1)
        .map_or("hmmer/tutorial/MADE1.hmm", String::as_str);
    let target_path = args
        .get(2)
        .map_or("hmmer/tutorial/dna_target.fa", String::as_str);

    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(hmm_path))?;
    let searcher = NucleotideSearcher::with_options(&hmm, NucleotideSearchOptions::default())?;

    let results = if is_fm_database(target_path)? {
        searcher.search_fm(&FmDatabase::open(Path::new(target_path))?)?
    } else {
        let mut targets = open_seq_file(Path::new(target_path), searcher.alphabet())?;
        let mut target = Sequence::new();
        let mut session = searcher.begin_search();
        while targets.read(&mut target)? {
            session.add(&target)?;
        }
        session.finish()?
    };

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    results.write_report(&mut out, &ReportOptions::default())?;
    out.flush()?;
    let mut table = io::stderr().lock();
    results.write_tblout(&mut table, true)?;
    Ok(())
}

/// Recognise `makehmmerdb` output by its first bytes, as nhmmer does.
fn is_fm_database(path: &str) -> io::Result<bool> {
    let mut prefix = [0u8; 8];
    let n = std::fs::File::open(path)?.read(&mut prefix)?;
    Ok(FmDatabase::detect(&prefix[..n]))
}
