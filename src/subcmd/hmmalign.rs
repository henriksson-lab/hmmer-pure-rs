//! hmmalign — align sequences to a profile HMM.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::PathBuf;

use clap::{ArgAction, Parser};

use hmmer_pure_rs::align::{align_sequences, align_sequences_with_mapali, AlignOptions};
use hmmer_pure_rs::alphabet::{Alphabet, AlphabetType};
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::msa;
use hmmer_pure_rs::sequence::{self, Sequence, SequenceFormat};

#[derive(Parser)]
#[command(name = "hmmalign", about = "Align sequences to a profile HMM")]
struct Args {
    /// Output alignment to file instead of stdout
    #[arg(short = 'o')]
    output: Option<PathBuf>,

    /// Trim terminal tails of nonaligned residues from the alignment
    #[arg(long = "trim")]
    trim: bool,

    /// Include alignment in file <f> that the HMM was originally built from
    #[arg(long = "mapali")]
    mapali: Option<PathBuf>,

    /// HMM file
    hmmfile: PathBuf,
    /// Sequence file (FASTA format)
    seqfile: PathBuf,

    /// Output alignment format
    #[arg(long = "outformat", default_value = "Stockholm")]
    outformat: String,

    /// Assert input sequence file format
    #[arg(long = "informat")]
    informat: Option<String>,

    /// Assert protein alphabet
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["dna", "rna"])]
    amino: bool,

    /// Assert DNA alphabet
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["amino", "rna"])]
    dna: bool,

    /// Assert RNA alphabet
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["amino", "dna"])]
    rna: bool,
}

/// Entry point for `hmmalign`: align sequences to a profile HMM.
///
/// Reads an HMM and a sequence file, runs Forward/Backward + posterior decoding +
/// optimal-accuracy traceback per sequence, then assembles a multiple alignment
/// (Stockholm or A2M). Optionally merges a `--mapali` source alignment via the
/// HMM's map and checksum. Corresponds to `main()` in hmmer/src/hmmalign.c.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = Args::parse_from(&args);
    if args.hmmfile == std::path::Path::new("-") && args.seqfile == std::path::Path::new("-") {
        eprintln!(
            "ERROR: Either <hmmfile> or <seqfile> may be '-' (to read from stdin), but not both."
        );
        std::process::exit(1);
    }
    // --amino/--dna/--rna mutual exclusion (C: ALPHOPTS toggle group) is
    // enforced at parse time by clap.
    let informat = args.informat.as_ref().map(|informat| {
        SequenceFormat::from_name(informat).unwrap_or_else(|| {
            eprintln!("{informat} is not a recognized input sequence file format");
            std::process::exit(1);
        })
    });

    // Easel's esl_msafile_EncodeFormat() names, as hmmalign passes them to
    // esl_msafile_Write(). "pfam" is Stockholm in a single block.
    let Some(outformat) = msa::MsaFormat::from_name(&args.outformat) else {
        eprintln!(
            "{} is not a recognized output MSA file format",
            args.outformat
        );
        return std::process::ExitCode::from(2);
    };

    logsum::p7_flogsuminit();

    let hmms = read_hmms_maybe_stdin(&args.hmmfile).unwrap_or_else(|e| {
        eprintln!("Error reading HMM file: {}", e);
        std::process::exit(1);
    });
    if hmms.is_empty() {
        eprintln!("Error: no HMMs found in {}", args.hmmfile.display());
        std::process::exit(1);
    }
    if hmms.len() != 1 {
        eprintln!(
            "Error: HMM file {} does not contain just one HMM",
            args.hmmfile.display()
        );
        std::process::exit(1);
    }

    let hmm = &hmms[0];
    // hmmalign.c:138-153: an asserted alphabet must be the model's.
    let asserted = if args.amino {
        Some(AlphabetType::Amino)
    } else if args.dna {
        Some(AlphabetType::Dna)
    } else if args.rna {
        Some(AlphabetType::Rna)
    } else {
        None
    };
    if let Some(asserted) = asserted.filter(|&t| t != hmm.abc_type) {
        let name = match asserted {
            AlphabetType::Amino => "amino",
            AlphabetType::Dna => "DNA",
            _ => "RNA",
        };
        eprintln!(
            "\nError: HMM in {} is not in the expected {name} alphabet\n",
            args.hmmfile.display()
        );
        std::process::exit(1);
    }
    let abc = Alphabet::new(hmm.abc_type).unwrap_or_else(|e| crate::subcmd::exit_on_error(e));

    // C: map_alignment (hmmalign.c), before the sequence file is opened:
    // open with the model's alphabet and the format guessed, read one MSA.
    let mapped = args.mapali.as_ref().map(|mapali_path| {
        let mut afp = msa::MsaFile::open(mapali_path, None, Some(hmm.abc_type))
            .unwrap_or_else(|e| crate::subcmd::exit_on_msa_error(e));
        let m = match afp.read() {
            Ok(Some(m)) => m,
            Ok(None) => crate::subcmd::exit_on_msa_error(afp.empty_error()),
            Err(e) => crate::subcmd::exit_on_msa_error(e),
        };
        if hmm.flags & hmmer_pure_rs::hmm::P7H_CHKSUM == 0 {
            eprintln!("HMM has no checksum. --mapali unreliable without it.");
            std::process::exit(1);
        }
        if hmm.flags & hmmer_pure_rs::hmm::P7H_MAP == 0 || hmm.map.is_none() {
            eprintln!("HMM has no map. --mapali can't work without it.");
            std::process::exit(1);
        }
        if msa::checksum(&m, &abc) != hmm.checksum {
            eprintln!(
                "--mapali MSA {} isn't same as the one HMM came from (checksum mismatch)",
                mapali_path.display()
            );
            std::process::exit(1);
        }
        m
    });

    let mut sequences = Vec::new();
    let mut sqf = open_seq_file_maybe_stdin(&args.seqfile, &abc, informat).unwrap_or_else(|e| {
        eprintln!("Error opening sequence file: {}", e);
        std::process::exit(1);
    });
    let mut sq = Sequence::new();
    while sqf.read(&mut sq).unwrap_or_else(|e| {
        eprintln!("Error reading sequence file: {}", e);
        std::process::exit(1);
    }) {
        sequences.push(sq.clone());
    }

    let options = AlignOptions {
        trim: args.trim,
        ..AlignOptions::default()
    };
    let aligned = if let Some(mapped) = &mapped {
        align_sequences_with_mapali(hmm, &sequences, mapped, &options)
    } else {
        align_sequences(hmm, &sequences, &options)
    };
    let aligned = aligned.unwrap_or_else(|e| {
        eprintln!("{}", crate::subcmd::error_detail(&e));
        std::process::exit(1);
    });

    let mut output_file = args.output.as_ref().map(|path| {
        File::create(path).unwrap_or_else(|e| {
            eprintln!("Error opening output file {}: {}", path.display(), e);
            std::process::exit(1);
        })
    });
    let stdout = std::io::stdout();
    let mut stdout_lock = stdout.lock();
    let out: &mut dyn Write = match output_file.as_mut() {
        Some(file) => file,
        None => &mut stdout_lock,
    };
    msa::write_msa(
        out,
        &aligned,
        outformat,
        hmm.abc_type == AlphabetType::Amino,
    )
    .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    std::process::ExitCode::SUCCESS
}

fn read_hmms_maybe_stdin(
    path: &std::path::Path,
) -> hmmer_pure_rs::errors::HmmerResult<Vec<hmmer_pure_rs::Hmm>> {
    if path == std::path::Path::new("-") {
        let stdin = std::io::stdin();
        hmmfile::read_hmms_auto(BufReader::new(stdin.lock()))
    } else {
        hmmfile::read_hmm_file_auto(path)
    }
}

fn open_seq_file_maybe_stdin(
    path: &std::path::Path,
    abc: &Alphabet,
    format: Option<SequenceFormat>,
) -> hmmer_pure_rs::errors::HmmerResult<sequence::SeqFile<Box<dyn Read>>> {
    if path == std::path::Path::new("-") {
        let sqf = sequence::SeqFile::new(Box::new(std::io::stdin()) as Box<dyn Read>, abc.clone());
        Ok(if let Some(format) = format {
            sqf.with_format(format)
        } else {
            sqf
        })
    } else if let Some(format) = format {
        sequence::open_seq_file_with_format(path, abc, format)
    } else {
        sequence::open_seq_file(path, abc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmalign_rejects_conflicting_alphabet_flags() {
        // C: ALPHOPTS toggle group -> "Options --amino and --dna conflict".
        assert!(Args::try_parse_from(["hmmalign", "--amino", "--dna", "m.hmm", "s.fa"]).is_err());
        assert!(Args::try_parse_from(["hmmalign", "--dna", "--rna", "m.hmm", "s.fa"]).is_err());
        assert!(Args::try_parse_from(["hmmalign", "--amino", "--rna", "m.hmm", "s.fa"]).is_err());
        // A single alphabet flag is fine.
        assert!(Args::try_parse_from(["hmmalign", "--dna", "m.hmm", "s.fa"]).is_ok());
    }
}
