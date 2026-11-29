//! The library form of `hmmemit`: sample sequences from a profile HMM.
//!
//! ```text
//! cargo run --release --example hmmemit -- [model.hmm] [n] [seed]
//! ```
//!
//! Defaults to the tutorial fn3 model, 5 sequences, seed 42. Prints the
//! consensus, samples from the core model, samples from the local search
//! profile (with flanking sequence for a 400-residue target), and an
//! alignment of core-model samples. A given seed reproduces the output
//! (`hmmemit --seed`); seed 0 picks one at random.

use std::io::{self, Write};
use std::path::Path;

use hmmer_pure_rs::emit::{consensus, EmitSource, Emitter};
use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::profile::SearchMode;
use hmmer_pure_rs::util::random::MersenneTwister;
use hmmer_pure_rs::{hmmfile, Sequence};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or("hmmer/tutorial/fn3.hmm", String::as_str);
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let seed: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(42);

    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(path))?;
    let mut rng = MersenneTwister::new(seed);
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    writeln!(
        out,
        ">{}-consensus\n{}",
        hmm.name,
        String::from_utf8_lossy(&consensus(&hmm)?)
    )?;

    let core = Emitter::new(&hmm, EmitSource::Model)?;
    let profile = Emitter::new(
        &hmm,
        EmitSource::Profile {
            mode: SearchMode::LocalMultihit,
            target_length: 400,
        },
    )?;
    for (label, emitter) in [("core", &core), ("profile", &profile)] {
        for i in 1..=n {
            let sq = emitter.emit(&mut rng)?;
            writeln!(out, ">{}-{label}{i}\n{}", hmm.name, text(emitter, &sq))?;
        }
    }

    let msa = core.emit_alignment(n, &mut rng)?;
    write_msa(&mut out, &msa, MsaFormat::Stockholm, true)?;
    out.flush()?;
    Ok(())
}

fn text(emitter: &Emitter<'_>, sq: &Sequence) -> String {
    let abc = emitter.alphabet();
    sq.dsq[1..=sq.n]
        .iter()
        .map(|&x| abc.sym[x as usize] as char)
        .collect()
}
