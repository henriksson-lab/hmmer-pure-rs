//! The library form of `hmmbuild`: build profile HMMs from alignments.
//!
//! ```text
//! cargo run --release --example hmmbuild -- [alignment.sto] [out.hmm]
//! ```
//!
//! Without arguments, builds a model from an alignment made in memory and
//! one from the tutorial `fn3.sto`, and prints both in HMMER3 format. With
//! arguments, builds every alignment of a Stockholm file and writes the
//! models (as `hmmbuild out.hmm alignment.sto`, minus its summary table).
//!
//! `BuildOptions::default()` equals the hmmbuild defaults; set
//! `architecture`, `weighting`, `effective_seqs`, `prior`, ... for the other
//! hmmbuild options. Models are named after their alignment, so name an
//! alignment before building it.

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::errors::{HmmerError, HmmerResult};
use hmmer_pure_rs::msa::{self, Msa};
use hmmer_pure_rs::{hmmfile, BuildOptions, ModelBuilder};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    if let [_, alignment, out] = args.as_slice() {
        return build_file(Path::new(alignment), Path::new(out));
    }

    // An alignment in memory.
    let toy = Msa::from_rows(
        "toy",
        [
            ("seq1", "ACDEFGHIKLMNPQRSTVWY-ACDEFGHIK"),
            ("seq2", "ACDEFGHIKLMNPQRSTVWYYACDEFGHIK"),
            ("seq3", "ACDEFGHIKL-NPQRSTVWY-ACDEFGHIK"),
        ],
    )?;
    // And one from a file.
    let fn3 = msa::read_stockholm(Path::new("hmmer/tutorial/fn3.sto"))?.remove(0);

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for alignment in [&toy, &fn3] {
        let alphabet = alignment
            .guess_alphabet()
            .ok_or_else(|| HmmerError::Alphabet("can't guess the alphabet".into()))?;
        let builder = ModelBuilder::new(alphabet, BuildOptions::default())?;
        let hmm = builder.build(alignment)?;
        hmmfile::write_hmm(&mut out, &hmm)?;
    }
    out.flush()?;
    Ok(())
}

fn build_file(alignment: &Path, out_path: &Path) -> HmmerResult<()> {
    let alignments = msa::read_stockholm(alignment)?;
    let Some(first) = alignments.first() else {
        return Err(HmmerError::Format("no alignments in file".into()));
    };
    let alphabet = first
        .guess_alphabet()
        .ok_or_else(|| HmmerError::Alphabet("can't guess the alphabet".into()))?;
    let builder = ModelBuilder::new(alphabet, BuildOptions::default())?;
    let mut out = io::BufWriter::new(std::fs::File::create(out_path)?);
    for (i, msa) in alignments.iter().enumerate() {
        let mut msa = msa.clone();
        if msa.name.is_empty() {
            msa.name = format!("model{}", i + 1);
        }
        let hmm = builder.build(&msa)?;
        println!(
            "{}\t{} positions\t{:.2} effective seqs",
            hmm.name, hmm.m, hmm.eff_nseq
        );
        hmmfile::write_hmm(&mut out, &hmm)?;
    }
    out.flush()?;
    Ok(())
}
