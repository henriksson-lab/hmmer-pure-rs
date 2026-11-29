//! `simulate` produces the scores `hmmsim -v` prints.

mod common;

use common::{root, run_cli};
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::simulate::{simulate, SimAlgorithm, SimulateOptions};
use hmmer_pure_rs::util::random::Mt19937;

fn cli_scores(opts: &[&str], samples: usize) -> Vec<String> {
    let path = root().join("hmmer/tutorial/fn3.hmm");
    let mut args: Vec<&std::ffi::OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    args.push(path.as_os_str());
    run_cli("hmmsim", &args)
        .lines()
        .take(samples)
        .map(str::to_string)
        .collect()
}

fn api_scores(algorithm: SimAlgorithm, samples: usize, seed: u32) -> Vec<String> {
    let hmm = hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/fn3.hmm")).unwrap();
    let mut options = SimulateOptions::default();
    options.samples = samples;
    options.algorithm = algorithm;
    let sim = simulate(&hmm, &options, &mut Mt19937::new(seed)).unwrap();
    assert_eq!(sim.scores.len(), samples);
    assert!(sim.expected.lambda > 0.0);
    sim.scores.iter().map(|s| format!("{s:.3}")).collect()
}

#[test]
fn viterbi_and_forward_scores_match_cli() {
    assert_eq!(
        cli_scores(&["-v", "-N", "50", "--seed", "7"], 50),
        api_scores(SimAlgorithm::Viterbi, 50, 7)
    );
    assert_eq!(
        cli_scores(&["-v", "-N", "50", "--seed", "11", "--fwd"], 50),
        api_scores(SimAlgorithm::Forward, 50, 11)
    );
}

#[test]
fn invalid_options_are_errors() {
    let hmm = hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/fn3.hmm")).unwrap();
    let mut options = SimulateOptions::default();
    options.samples = 0;
    assert!(simulate(&hmm, &options, &mut Mt19937::new(1)).is_err());
}
