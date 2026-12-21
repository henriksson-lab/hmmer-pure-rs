//! The `emit` API gives exactly what `hmmemit` prints.

mod common;

use common::{root, run_cli};
use hmmer_pure_rs::emit::{consensus, fancy_consensus, EmitSource, Emitter};
use hmmer_pure_rs::msa::{write_msa, MsaFormat};
use hmmer_pure_rs::profile::SearchMode;
use hmmer_pure_rs::util::random::MersenneTwister;
use hmmer_pure_rs::{hmmfile, Alphabet, Hmm};

fn fn3() -> Hmm {
    hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/fn3.hmm")).unwrap()
}

fn cli(opts: &[&str]) -> String {
    let path = root().join("hmmer/tutorial/fn3.hmm");
    let mut args: Vec<&std::ffi::OsStr> = opts.iter().map(|o| o.as_ref()).collect();
    args.push(path.as_os_str());
    run_cli("hmmemit", &args)
}

/// FASTA as hmmemit writes it (60 residues per line).
fn fasta(name: &str, text: &[u8]) -> String {
    let mut out = format!(">{name}\n");
    for chunk in text.chunks(60) {
        out.push_str(std::str::from_utf8(chunk).unwrap());
        out.push('\n');
    }
    out
}

fn sequences(source: EmitSource, n: usize, seed: u32) -> String {
    let hmm = fn3();
    let abc = Alphabet::new(hmm.abc_type).unwrap();
    let emitter = Emitter::new(&hmm, source).unwrap();
    let mut rng = MersenneTwister::new(seed);
    (1..=n)
        .map(|i| {
            let sq = emitter.emit(&mut rng).unwrap();
            let text: Vec<u8> = sq.dsq[1..=sq.n]
                .iter()
                .map(|&x| abc.sym[x as usize])
                .collect();
            fasta(&format!("fn3-sample{i}"), &text)
        })
        .collect()
}

#[test]
fn model_and_profile_samples_match_cli() {
    assert_eq!(
        cli(&["-N", "7", "--seed", "3"]),
        sequences(EmitSource::Model, 7, 3)
    );
    let profile = EmitSource::Profile {
        mode: SearchMode::GlocalUnihit,
        target_length: 50,
    };
    assert_eq!(
        cli(&["-p", "--uniglocal", "-L", "50", "-N", "5", "--seed", "11"]),
        sequences(profile, 5, 11)
    );
    assert_eq!(
        cli(&["-p", "--unig", "-L", "50", "-N", "5", "--seed", "11"]),
        sequences(profile, 5, 11)
    );
}

#[test]
fn alignment_and_consensus_match_cli() {
    let hmm = fn3();
    let emitter = Emitter::new(&hmm, EmitSource::Model).unwrap();
    let msa = emitter
        .emit_alignment(12, &mut MersenneTwister::new(5))
        .unwrap();
    let mut out = Vec::new();
    write_msa(&mut out, &msa, MsaFormat::Stockholm, true).unwrap();
    assert_eq!(
        cli(&["-a", "-N", "12", "--seed", "5"]),
        String::from_utf8(out).unwrap()
    );

    assert_eq!(
        cli(&["-c"]),
        fasta("fn3-consensus", &consensus(&hmm).unwrap())
    );
    assert_eq!(
        cli(&["-C", "--minl", "0.3", "--minu", "0.7"]),
        fasta("fn3-consensus", &fancy_consensus(&hmm, 0.3, 0.7).unwrap())
    );
}
