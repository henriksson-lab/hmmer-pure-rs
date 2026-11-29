//! The library form of `alimask`: mask model positions of an alignment so
//! that `hmmbuild` gives them background emission probabilities.
//!
//! ```text
//! cargo run --release --example alimask -- [alignment.sto] [from-to]
//! ```
//!
//! Defaults to the tutorial fn3 alignment and model positions 10-20. Prints
//! where the model positions are in the alignment, then the masked
//! alignment, then the consensus of the model built from it (masked
//! positions show as `x`).

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::emit::consensus;
use hmmer_pure_rs::errors::{HmmerError, HmmerResult};
use hmmer_pure_rs::mask::{self, ModelColumnOptions};
use hmmer_pure_rs::msa::{self, write_msa, MsaFormat};
use hmmer_pure_rs::{BuildOptions, ModelBuilder};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or("hmmer/tutorial/fn3.sto", String::as_str);
    let range = args.get(2).map_or("10-20", String::as_str);
    let (from, to) = range
        .split_once('-')
        .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
        .ok_or_else(|| HmmerError::InvalidArg(format!("bad range {range}")))?;

    let mut alignment = msa::read_stockholm(Path::new(path))?.remove(0);
    let alphabet = alignment
        .guess_alphabet()
        .ok_or_else(|| HmmerError::Alphabet("can't guess the alphabet".into()))?;

    // Model position -> alignment column, as hmmbuild would assign them.
    let columns = mask::model_columns(&alignment, alphabet, &ModelColumnOptions::default())?;
    let ali_ranges = mask::model_ranges_to_alignment(&[(from, to)], &columns)?;
    eprintln!("model {from}..{to} -> alignment {:?}", ali_ranges[0]);

    alignment.mm = Some(mask::range_mask(alignment.alen, &ali_ranges, None)?);

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    write_msa(&mut out, &alignment, MsaFormat::Stockholm, true)?;

    let hmm = ModelBuilder::new(alphabet, BuildOptions::default())?.build(&alignment)?;
    writeln!(
        out,
        "consensus: {}",
        String::from_utf8_lossy(&consensus(&hmm)?)
    )?;
    out.flush()?;
    Ok(())
}
