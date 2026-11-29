//! The library form of `hmmfetch`: pick models out of a set by name or
//! accession.
//!
//! ```text
//! cargo run --release --example hmmfetch -- [models.hmm] [key ...]
//! ```
//!
//! Defaults to the tutorial Pkinase model and key `Pkinase`. Writes the
//! matching models in HMMER3 format.

use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::hmmdb::{find_hmms, HmmIndex};
use hmmer_pure_rs::hmmfile;

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .map_or("hmmer/tutorial/Pkinase.hmm", String::as_str);
    let keys: Vec<&str> = if args.len() > 2 {
        args[2..].iter().map(String::as_str).collect()
    } else {
        vec!["Pkinase"]
    };
    let hmms = hmmfile::read_hmm_file_auto(Path::new(path))?;

    // One lookup at a time (an index makes repeated lookups cheap)...
    let index = HmmIndex::new(&hmms)?;
    for key in &keys {
        match index.get(key) {
            Some(i) => eprintln!("{key}: model #{} ({})", i + 1, hmms[i].name),
            None => eprintln!("{key}: not found"),
        }
    }
    // ...or all matches at once, in file order.
    let found: Vec<_> = find_hmms(&hmms, &keys)?.into_iter().cloned().collect();
    let mut out = std::io::stdout().lock();
    hmmfile::write_hmms(&mut out, &found, Default::default())?;
    Ok(())
}
