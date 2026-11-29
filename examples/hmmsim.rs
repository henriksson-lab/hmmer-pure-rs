//! The library form of `hmmsim`: the score distribution of random sequences
//! against a model, compared with what the model's calibration predicts.
//!
//! ```text
//! cargo run --release --example hmmsim -- [model.hmm] [samples] [seed]
//! ```
//!
//! Defaults to the tutorial fn3 model, 1000 samples of 100 residues, seed 42.
//! Prints the expected Gumbel location and scale, and how many random
//! sequences scored above a few thresholds against how many the Gumbel
//! predicts.

use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::simulate::{simulate, SimulateOptions};
use hmmer_pure_rs::stats::gumbel;
use hmmer_pure_rs::util::random::Mt19937;

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or("hmmer/tutorial/fn3.hmm", String::as_str);
    let mut options = SimulateOptions::default();
    options.samples = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let seed: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(42);

    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(path))?;
    let sim = simulate(&hmm, &options, &mut Mt19937::new(seed))?;
    let (mu, lambda) = (sim.expected.mu, sim.expected.lambda);
    println!("{}: Viterbi mu {mu:.3}, lambda {lambda:.3}", hmm.name);
    println!("threshold  observed  expected");
    for t in [mu, mu + 2.0, mu + 5.0, mu + 8.0] {
        let observed = sim.scores.iter().filter(|&&s| s >= t).count();
        let expected = sim.scores.len() as f64 * gumbel::surv(t, mu, lambda);
        println!("{t:9.1}  {observed:8}  {expected:8.1}");
    }
    Ok(())
}
