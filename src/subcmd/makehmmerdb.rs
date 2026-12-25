//! makehmmerdb — create an FM-index database for nhmmer.

use std::io::Write;
use std::path::PathBuf;

use clap::Parser;
use hmmer_pure_rs::alphabet::{Alphabet, AlphabetType};
use hmmer_pure_rs::errors::HmmerError;
use hmmer_pure_rs::fm_build::{FmBuildOptions, PreparedFmDatabase};
use hmmer_pure_rs::sequence::{SeqFile, SeqFileErrorKind, SequenceFormat};

use crate::fm_build::{validate_bin_length, validate_sa_freq};

#[derive(Parser)]
#[command(name = "makehmmerdb", about = "Create an FM-index database for nhmmer")]
struct Args {
    /// Input sequence file (FASTA)
    seqfile: PathBuf,

    /// Output database file
    binaryfile: PathBuf,

    /// Specify input file format
    #[arg(long = "informat")]
    informat: Option<String>,

    /// Bin length (power of 2; 32<=n<=4096)
    #[arg(long = "bin_length", default_value = "256")]
    bin_length: usize,

    /// Suffix array sample rate (power of 2)
    #[arg(long = "sa_freq", default_value = "8")]
    sa_freq: usize,

    /// Input sequence block size in Mbases
    #[arg(long = "block_size", default_value = "50")]
    block_size: usize,

    /// Assert input alphabet is amino acid
    #[arg(long = "amino", conflicts_with_all = ["dna", "rna"])]
    amino: bool,

    /// Assert input alphabet is DNA
    #[arg(long = "dna", conflicts_with_all = ["amino", "rna"])]
    dna: bool,

    /// Assert input alphabet is RNA
    #[arg(long = "rna", conflicts_with_all = ["amino", "dna"])]
    rna: bool,

    /// Build a forward-strand-only database
    #[arg(long = "fwd_only")]
    fwd_only: bool,

    /// Write the C-layout FM stream directly instead of the Rust HMMERDB container
    #[arg(long = "cstream")]
    cstream: bool,

    /// Write the legacy Rust HMMERDB container instead of the native C stream
    #[arg(long = "container")]
    container: bool,
}

/// Entry point for `makehmmerdb`: turn a (DNA) FASTA into an FM-index database
/// consumable by `nhmmer`'s SSV pre-filter.
///
/// Concatenates every sequence into a single `$`-separated text, partitions it
/// into FM-index blocks via `build_readblock_like_records()` (which mirrors C
/// `esl_sqio_ReadBlock()` per-sequence windowing — see that function), builds
/// BWT + suffix array records, and by default serializes the native C FM-index
/// stream as the top-level file (byte-faithful `FM_METADATA` header from
/// `fwrite()` in makehmmerdb.c:726-763 followed by per-block `FM_DATA` records
/// from buildAndWriteFMIndex(), makehmmerdb.c:315-340). `--container` preserves
/// the older Rust `HMMERDB` wrapper with custom per-block FM indexes, metadata
/// for descriptions/accessions, block windows, overlap, ambiguity ranges, and
/// the same C-layout metadata/FM-record extensions appended after it.
///
/// Faithfulness notes (what matches C byte-for-byte vs. what still differs):
///   * MATCHES C: the metadata header field order/widths (fwd_only, alph_type,
///     alph_size, charBits, freq_SA, freq_cnt_sb, freq_cnt_b, block_count(u16),
///     seq_count, ambig count, char_count(u64)); per-sequence metadata
///     (target_id, target_start(u64), fm_start, length, name/acc/source/desc
///     lengths(u16) and NUL-terminated strings written in name,acc,source,desc
///     order); ambiguity ranges (int lower/upper); and each block's FM record
///     (N, term_loc, seq_offset, ambig_offset, overlap, seq_cnt, ambig_cnt,
///     then packed T (forward record only), packed BWT, SA samples (forward
///     only), occCnts_b, occCnts_sb). Within a block, sequences are
///     concatenated with NO inter-sequence separator and one trailing `$`/0.
///   * MATCHES C: per-sequence block windowing — short sequences read whole,
///     long sequences split with FM_BLOCK_OVERLAP leading context, the
///     `max(block_size-size, block_size*0.05)` request-size shortening.
///   * MATCHES C: degenerate (ambiguous) DNA residues are replaced by a
///     canonical base drawn from a faithful MT19937 port of `esl_random()`
///     (see `Mt19937`), seeded 42 exactly as `esl_randomness_Create(42)`
///     (makehmmerdb.c:426) and consumed in block order at block-build time
///     (makehmmerdb.c:656-674), with overlap residues of split sequences
///     re-drawn just as C re-reads them into the next block. The substituted
///     bases — and therefore the BWT/SA of degenerate blocks — are intended to
///     be bit-identical to a C build. (The MT19937 stream and the per-block
///     draw order are reproduced exactly; this has been unit-tested for
///     determinism and ordering but not yet diffed against a live C build.)
///   * MATCHES C: alphabet auto-guess. When no --amino/--dna/--rna is asserted,
///     the alphabet is guessed by a faithful port of
///     `esl_sqfile_GuessAlphabet` -> `esl_abc_GuessAlphabet` over the first
///     sequence's leading 4000-residue window (see `guess_alphabet`), rather
///     than blindly defaulting to DNA. Unguessable input is rejected as C does.
///   * DIFFERS from C (build mechanism only, NOT output bytes): the FM-index
///     *temp-file two-pass* (esl_tmpfile + rewind/copy, makehmmerdb.c:561,
///     767-837) is not reproduced; the metadata and per-block FM records are
///     assembled in memory and streamed directly. C's two-pass exists purely
///     because it must know block_count/seq_count/ambig_count for the metadata
///     header before it can write the FM records that follow — it buffers the
///     records in a temp file during pass 1, then writes header + replays the
///     temp file in pass 2. We compute the same counts up front and emit header
///     then records in one pass, producing byte-identical output without the
///     temp file. This is an internal implementation detail with no observable
///     effect on the output file.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = crate::subcmd::parse_cli::<Args, _, _>(&args);

    // Validate the options before reading the input, in C's order.
    if let Err(msg) = validate_bin_length(args.bin_length) {
        eprintln!("{msg}");
        return std::process::ExitCode::FAILURE;
    }
    if let Err(msg) = validate_sa_freq(args.sa_freq) {
        eprintln!("{msg}");
        return std::process::ExitCode::FAILURE;
    }
    if args.block_size == 0 {
        eprintln!("Invalid block size: --block_size must be > 0");
        return std::process::ExitCode::FAILURE;
    }
    if args.seqfile == std::path::Path::new("-") && args.binaryfile == std::path::Path::new("-") {
        eprintln!("Either <seqfile> or <binaryfile> can be - but not both.");
        return std::process::ExitCode::FAILURE;
    }
    if args.cstream && args.container {
        eprintln!("makehmmerdb --cstream and --container are mutually exclusive");
        return std::process::ExitCode::FAILURE;
    }
    let mut options = FmBuildOptions::default();
    options.alphabet = if args.amino {
        Some(AlphabetType::Amino)
    } else if args.rna {
        Some(AlphabetType::Rna)
    } else if args.dna {
        Some(AlphabetType::Dna)
    } else {
        None
    };
    options.forward_only = args.fwd_only;
    options.block_size = args.block_size;
    options.sa_freq = args.sa_freq;
    options.bin_length = args.bin_length;

    // makehmmerdb.c:476: the header goes to stdout before the input is read.
    write_output_header(&args).unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));

    // makehmmerdb.c:479-486: decode --informat and open the input.
    let informat = args.informat.as_deref().map(|f| {
        SequenceFormat::from_name(f).unwrap_or_else(|| {
            crate::subcmd::esl_fatal(format!(
                "{f} is not a valid input sequence file format for --informat"
            ))
        })
    });
    let seqfile_name = args.seqfile.display().to_string();
    let mut sqf = SeqFile::open(&args.seqfile, informat).unwrap_or_else(|e| match e {
        HmmerError::SeqFile(se) => match se.kind {
            SeqFileErrorKind::NotFound => {
                crate::subcmd::esl_fatal(format!("No such file {seqfile_name}"))
            }
            SeqFileErrorKind::BadFormat => {
                crate::subcmd::esl_fatal(format!("Format of seqfile {seqfile_name} unrecognized."))
            }
            _ => crate::subcmd::esl_fatal(format!("Open failed, code {}.", se.exit_status())),
        },
        e => crate::subcmd::exit_on_error(e),
    });

    // makehmmerdb.c:491-515: the asserted alphabet, or a guess from the
    // first sequence (RNA is indexed as DNA).
    let amino = match options.alphabet {
        Some(t) => t == AlphabetType::Amino,
        None => match sqf.guess_alphabet() {
            Ok(AlphabetType::Amino) => true,
            Ok(AlphabetType::Dna) | Ok(AlphabetType::Rna) => false,
            _ => crate::subcmd::esl_fatal("Unable to guess alphabet. Try '--dna' or '--amino'\n"),
        },
    };
    let abc = if amino {
        Alphabet::amino()
    } else {
        Alphabet::dna()
    };
    sqf.set_digital(&abc)
        .unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
    // esl_sqio_ReadBlock reads DNA in windows (makehmmerdb.c:605).
    let sqf = if amino { sqf } else { sqf.with_window_reads() };

    let prepared = match PreparedFmDatabase::from_seq_file(sqf, &abc, &options) {
        Ok(p) => p,
        Err(HmmerError::SeqFile(se)) => {
            // makehmmerdb.c:607-608.
            let mut msg = format!(
                "Parse failed (sequence file {}): status:{}\n",
                se.file,
                se.exit_status()
            )
            .into_bytes();
            msg.extend_from_slice(se.message_bytes());
            msg.push(b'\n');
            crate::subcmd::esl_fatal(msg)
        }
        Err(HmmerError::NotFound(_)) => {
            eprintln!("Error: no sequences found in {}", args.seqfile.display());
            return std::process::ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!(
                "Error reading sequence file: {}",
                crate::subcmd::error_detail(&e)
            );
            std::process::exit(1);
        }
    };

    let stderr = std::io::stderr();
    let mut err = stderr.lock();
    let mut progress = |line: String| {
        writeln!(err, "{line}").unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e))
    };
    progress(format!(
        "Read {} sequences ({} residues total)",
        prepared.sequence_count(),
        prepared.residue_count()
    ));
    progress("Building FM-index blocks...".to_string());

    let outpath = args.binaryfile;
    let mut out: Box<dyn Write> = if outpath == std::path::Path::new("-") {
        Box::new(std::io::stdout())
    } else {
        Box::new(std::fs::File::create(&outpath).unwrap_or_else(|e| {
            eprintln!("Error creating output: {}", e);
            std::process::exit(1);
        }))
    };

    if !args.container {
        prepared
            .write_native(&mut out)
            .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
        progress(format!(
            "FM-index built: {} block(s), {} C-stream record(s)",
            prepared.block_count(),
            prepared.block_count() * if prepared.forward_only() { 1 } else { 2 }
        ));
        progress(format!("Database written to: {}", outpath.display()));
        return std::process::ExitCode::SUCCESS;
    }

    let records = prepared
        .write_container(&mut out)
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    progress(format!(
        "FM-index built: {} block(s), {} index record(s)",
        prepared.block_count(),
        records
    ));
    progress(format!("Database written to: {}", outpath.display()));
    std::process::ExitCode::SUCCESS
}

/// C: output_header (makehmmerdb.c): the banner and the run's settings,
/// on stdout.
fn write_output_header(args: &Args) -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "# makehmmerdb :: build a HMMER binary-formatted database from an input sequence file"
    )?;
    writeln!(out, "# HMMER 3.4 (Aug 2023); http://hmmer.org/")?;
    writeln!(out, "# Copyright (C) 2023 Howard Hughes Medical Institute.")?;
    writeln!(
        out,
        "# Freely distributed under the BSD open source license."
    )?;
    writeln!(out, "{}", crate::subcmd::HEADER_RULE)?;
    writeln!(
        out,
        "# input sequence file:                     {}",
        args.seqfile.display()
    )?;
    writeln!(
        out,
        "# output binary-formatted HMMER database:  {}",
        args.binaryfile.display()
    )?;
    writeln!(
        out,
        "# bin_length:                              {}",
        args.bin_length
    )?;
    writeln!(
        out,
        "# suffix array sample rate:                {}",
        args.sa_freq
    )?;
    if args.amino {
        writeln!(out, "# input is asserted to be:                 protein")?;
    }
    if args.dna {
        writeln!(out, "# input is asserted to be:                 DNA")?;
    }
    if args.rna {
        writeln!(out, "# input is asserted to be:                 RNA")?;
    }
    writeln!(out, "{}\n", crate::subcmd::HEADER_RULE)?;
    out.flush()
}
