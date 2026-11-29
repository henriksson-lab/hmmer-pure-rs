//! The library form of `hmmalign`: align sequences to a profile HMM.
//!
//! ```text
//! cargo run --release --example hmmalign -- [model.hmm] [sequences.fa] [format]
//! ```
//!
//! Defaults to the tutorial globin model and sequences, written in Stockholm
//! format (also: pfam, a2m, psiblast, afa, clustal, selex, phylip, ...).
//! The result is an ordinary `Msa`: rows with per-residue posterior
//! probabilities (`pp`), the model's consensus columns (`rf`) and their mean
//! posterior probability (`pp_cons`); it can be inspected or written.

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::align::{align_sequences, AlignOptions};
use hmmer_pure_rs::alphabet::AlphabetType;
use hmmer_pure_rs::errors::{HmmerError, HmmerResult};
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::sequence::open_seq_file;
use hmmer_pure_rs::{hmmfile, Alphabet, Sequence};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let hmm_path = args
        .get(1)
        .map_or("hmmer/tutorial/globins4.hmm", String::as_str);
    let seq_path = args
        .get(2)
        .map_or("hmmer/tutorial/globins45.fa", String::as_str);
    let format_name = args.get(3).map_or("stockholm", String::as_str);
    let format = MsaFormat::from_name(format_name)
        .ok_or_else(|| HmmerError::InvalidArg(format!("unknown format {format_name}")))?;

    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(hmm_path))?;
    let abc = Alphabet::new(hmm.abc_type).unwrap();
    let mut file = open_seq_file(Path::new(seq_path), &abc)?;
    let (mut sq, mut sequences) = (Sequence::new(), Vec::new());
    while file.read(&mut sq)? {
        sequences.push(sq.clone());
    }

    let msa = align_sequences(&hmm, &sequences, &AlignOptions::default())?;
    eprintln!("{} sequences, {} columns", msa.nseq, msa.alen);

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    write_msa(&mut out, &msa, format, hmm.abc_type == AlphabetType::Amino)?;
    out.flush()?;
    Ok(())
}
