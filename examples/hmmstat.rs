//! The library form of `hmmstat`: summary statistics of each model.
//!
//! ```text
//! cargo run --release --example hmmstat -- [models.hmm]
//! ```
//!
//! Defaults to the tutorial Pkinase model.

use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::hmm_stats::hmm_stats;
use hmmer_pure_rs::hmmfile;

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .map_or("hmmer/tutorial/Pkinase.hmm", String::as_str);
    println!("name\tM\teff_nseq\trelent\tinfo\tpos_relent\tcompKL");
    for hmm in hmmfile::read_hmm_file_auto(Path::new(path))? {
        let s = hmm_stats(&hmm)?;
        println!(
            "{}\t{}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
            hmm.name,
            s.m,
            s.eff_nseq,
            s.relative_entropy,
            s.information,
            s.position_relative_entropy,
            s.composition_kl
        );
    }
    Ok(())
}
