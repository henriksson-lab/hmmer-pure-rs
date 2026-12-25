//! alimask — add/modify mask annotation on a Stockholm alignment.

use std::io::{BufReader, Write};
use std::path::PathBuf;

use clap::{ArgAction, Parser};

use hmmer_pure_rs::alphabet::{Alphabet, AlphabetType};
use hmmer_pure_rs::builder::RelativeWeighting;
use hmmer_pure_rs::mask::{self, ModelColumnOptions};
use hmmer_pure_rs::msa;
use hmmer_pure_rs::output::fmt_fixed3;
use hmmer_pure_rs::Architecture;

#[derive(Parser)]
#[command(
    name = "alimask",
    about = "Add mask annotation to a Stockholm alignment"
)]
struct Args {
    /// Input alignment file (Stockholm)
    msafile: PathBuf,

    /// Output alignment file
    outfile: Option<PathBuf>,

    /// Direct summary output to file, not stdout
    #[arg(short = 'o')]
    summary_out: Option<PathBuf>,

    /// Assert input alignment format
    #[arg(long = "informat")]
    informat: Option<String>,

    /// Output alignment format
    #[arg(long = "outformat", default_value = "Stockholm")]
    outformat: String,

    /// Use protein alphabet
    #[arg(long, action = ArgAction::SetTrue)]
    amino: bool,

    /// Use DNA alphabet
    #[arg(long, action = ArgAction::SetTrue)]
    dna: bool,

    /// Use RNA alphabet
    #[arg(long, action = ArgAction::SetTrue)]
    rna: bool,

    /// Assign columns with >= symfrac residues as consensus
    #[arg(long = "fast", conflicts_with = "hand")]
    fast: bool,

    /// Use RF annotation as consensus columns
    #[arg(long = "hand", conflicts_with = "fast")]
    hand: bool,

    /// Consensus residue fraction for --fast construction
    #[arg(long = "symfrac", default_value = "0.5", value_parser = parse_fraction)]
    symfrac: f64,

    /// Sequence is called a fragment if L <= x*alignment_length
    #[arg(long = "fragthresh", default_value = "0.5", value_parser = parse_fraction)]
    fragthresh: f64,

    /// Random number seed
    #[arg(long = "seed", default_value = "42")]
    seed: u32,

    /// Henikoff position-based weights for model-coordinate construction
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wgsc", "wblosum", "wnone", "wgiven"])]
    wpb: bool,

    /// Gerstein/Sonnhammer/Chothia tree weights for model-coordinate construction
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wblosum", "wnone", "wgiven"])]
    wgsc: bool,

    /// Henikoff simple filter weights for model-coordinate construction
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wnone", "wgiven"])]
    wblosum: bool,

    /// No relative sequence weighting for model-coordinate construction
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wblosum", "wgiven"])]
    wnone: bool,

    /// Use weights as given in the MSA file for model-coordinate construction
    #[arg(long, action = ArgAction::SetTrue, conflicts_with_all = ["wpb", "wgsc", "wblosum", "wnone"])]
    wgiven: bool,

    /// For --wblosum: set identity cutoff
    #[arg(long = "wid", default_value = "0.62", value_parser = parse_fraction)]
    wid: f64,

    /// Mask alignment-coordinate range(s), for example 3..8,12..15
    #[arg(long = "alirange")]
    alirange: Option<String>,

    /// Mask model-coordinate range(s)
    #[arg(long = "modelrange")]
    modelrange: Option<String>,

    /// Map model-coordinate range(s) to alignment coordinates
    #[arg(long = "model2ali")]
    model2ali: Option<String>,

    /// Map alignment-coordinate range(s) to model coordinates
    #[arg(long = "ali2model")]
    ali2model: Option<String>,

    /// Add to existing mask annotation instead of replacing it
    #[arg(long = "appendmask", action = ArgAction::SetTrue)]
    appendmask: bool,

    /// Model mask to apply (string of 'm' and '.' characters)
    #[arg(long = "modelmask")]
    modelmask: Option<String>,
}

fn parse_fraction(s: &str) -> Result<f64, String> {
    let value = s
        .parse::<f64>()
        .map_err(|e| format!("invalid fraction: {e}"))?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("value must be between 0 and 1".to_string())
    }
}

/// Entry point for the `alimask` subcommand: append a modelmask line to a Stockholm MSA.
///
/// Parses the command line, reads the input alignment, and writes a Stockholm output
/// optionally augmented with a `#=GC MM` model mask line. Corresponds to `main()` in
/// hmmer/src/alimask.c, with the Rust port focused on the simple mask-annotation flow.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> std::process::ExitCode {
    let wid_on_cmdline = args
        .iter()
        .any(|arg| arg == "--wid" || arg.starts_with("--wid="));
    let seed_on_cmdline = args
        .iter()
        .any(|arg| arg == "--seed" || arg.starts_with("--seed="));
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = crate::subcmd::parse_cli::<Args, _, _>(&args);
    // C uses esl_opt_IsUsed("--seed"/"--wid"), which is FALSE when the supplied
    // value equals the option default (42 / 0.62 respectively). So `--seed 42`
    // and `--wid 0.62` print no header line, matching the no-flag case.
    let seed_was_requested = seed_on_cmdline && args.seed != 42;
    let wid_was_requested = wid_on_cmdline && args.wid != 0.62;
    if [args.amino, args.dna, args.rna]
        .into_iter()
        .filter(|v| *v)
        .count()
        > 1
    {
        eprintln!("Error: options --amino, --dna, and --rna are mutually exclusive");
        std::process::exit(1);
    }
    let mode_count = [
        args.alirange.is_some(),
        args.modelrange.is_some(),
        args.model2ali.is_some(),
        args.ali2model.is_some(),
    ]
    .into_iter()
    .filter(|enabled| *enabled)
    .count();
    if mode_count == 0 && args.modelmask.is_none() {
        // alimask.c: esl_fatal (this port's --modelmask also suffices).
        eprintln!(
            "Must specify mask range with --modelrange, --alirange, --model2ali, or --ali2model"
        );
        std::process::exit(1);
    }
    if mode_count > 1 {
        eprintln!(
            "Options --modelrange, --alirange, --model2ali, and --ali2model are mutually exclusive"
        );
        std::process::exit(1);
    }
    if wid_was_requested && !args.wblosum {
        eprintln!("Error: --wid only works in combination with --wblosum");
        std::process::exit(1);
    }
    let mapping_mode = args.model2ali.is_some() || args.ali2model.is_some();
    let outfile = args.outfile.as_ref();
    if !mapping_mode && outfile.is_none() {
        eprintln!("alimask --alirange requires <postmsafile>");
        std::process::exit(1);
    }
    if args.msafile == std::path::Path::new("-") && args.informat.is_none() {
        crate::subcmd::outln!("Must specify --informat to read <alifile> from stdin ('-')");
        std::process::exit(1);
    }
    let informat = args.informat.as_ref().map(|informat| {
        alignment_format(informat).unwrap_or_else(|| {
            eprintln!("{informat} is not a recognized input sequence file format");
            std::process::exit(1);
        })
    });
    let Some(outformat) = alignment_format(&args.outformat) else {
        eprintln!(
            "{} is not a recognized output MSA file format",
            args.outformat
        );
        std::process::exit(1);
    };
    // C parses the ranges before opening the alignment.
    let coordinate_ranges = args
        .alirange
        .as_deref()
        .or(args.modelrange.as_deref())
        .or(args.model2ali.as_deref())
        .or(args.ali2model.as_deref())
        .map(parse_ranges)
        .transpose();
    let coordinate_ranges = coordinate_ranges.unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });

    // C: esl_msafile_Open with an asserted or guessed alphabet and an
    // asserted or guessed format.
    let asserted = if args.dna {
        Some(AlphabetType::Dna)
    } else if args.rna {
        Some(AlphabetType::Rna)
    } else if args.amino {
        Some(AlphabetType::Amino)
    } else {
        None
    };
    let mut afp = msa::MsaFile::open(&args.msafile, informat, asserted)
        .unwrap_or_else(|e| crate::subcmd::exit_on_msa_error(e));
    let file_abc = afp.alphabet().clone();
    let needs_model_map = args.modelrange.is_some() || mapping_mode;
    let weighting_strategy = if args.wnone {
        RelativeWeighting::None
    } else if args.wgsc {
        RelativeWeighting::Gsc
    } else if args.wblosum {
        RelativeWeighting::Blosum {
            identity_cutoff: args.wid,
        }
    } else if args.wgiven {
        RelativeWeighting::Given
    } else {
        RelativeWeighting::PositionBased
    };

    let mut model_options = ModelColumnOptions::default();
    model_options.architecture = if args.hand {
        Architecture::Hand
    } else {
        Architecture::Fast {
            symfrac: args.symfrac as f32,
        }
    };
    model_options.weighting = weighting_strategy;

    if mapping_mode {
        write_summary_report(&args, seed_was_requested, wid_was_requested).unwrap_or_else(|e| {
            eprintln!("Error writing summary output: {}", e);
            std::process::exit(1);
        });
        {
            let alignment = read_one(&mut afp);
            let ranges = coordinate_ranges.as_deref().unwrap_or(&[]);
            // C validates every range before printing any of the map
            // (alimask.c:360-363, 402-403).
            check_alignment_ranges(ranges, alignment.alen, args.ali2model.is_some())
                .unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(1);
                });
            let (model_to_ali, _) = mask::model_columns_and_weights(
                &alignment,
                file_abc.abc_type,
                &model_options,
                args.fragthresh,
                false,
            )
            .unwrap_or_else(|e| {
                eprintln!("{}", crate::subcmd::error_detail(&e));
                std::process::exit(1);
            });
            if args.model2ali.is_some() {
                check_model_ranges(ranges, model_to_ali.len()).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(1);
                });
                write_model_to_alignment_map(ranges, &model_to_ali).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(1);
                });
            } else {
                write_alignment_to_model_map(ranges, &model_to_ali, alignment.alen).unwrap_or_else(
                    |e| {
                        eprintln!("{e}");
                        std::process::exit(1);
                    },
                );
            }
        }
        return std::process::ExitCode::SUCCESS;
    }

    let outfile = outfile.expect("checked above");
    let file = std::fs::File::create(outfile).unwrap_or_else(|e| {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    });
    let mut out = std::io::BufWriter::new(file);
    write_summary_report(&args, seed_was_requested, wid_was_requested).unwrap_or_else(|e| {
        eprintln!("Error writing summary output: {}", e);
        std::process::exit(1);
    });

    {
        let mut alignment = read_one(&mut afp);
        if let Some(ref mask) = args.modelmask {
            if mask.len() != alignment.alen {
                eprintln!(
                    "Model mask length {} does not match alignment length {}",
                    mask.len(),
                    alignment.alen
                );
                std::process::exit(1);
            }
            if !mask.bytes().all(|b| b == b'm' || b == b'.') {
                eprintln!("Model mask may only contain 'm' and '.' characters");
                std::process::exit(1);
            }
        }

        check_alignment_ranges(
            coordinate_ranges.as_deref().unwrap_or(&[]),
            alignment.alen,
            args.alirange.is_some(),
        )
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });

        let mut computed_weights = None;
        let ali_ranges = if args.modelrange.is_some() {
            let (model_to_ali, weights) = mask::model_columns_and_weights(
                &alignment,
                file_abc.abc_type,
                &model_options,
                args.fragthresh,
                true,
            )
            .unwrap_or_else(|e| {
                eprintln!("{}", crate::subcmd::error_detail(&e));
                std::process::exit(1);
            });
            computed_weights = weights;
            check_model_ranges(
                coordinate_ranges.as_deref().unwrap_or(&[]),
                model_to_ali.len(),
            )
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
            coordinate_ranges
                .as_ref()
                .map(|ranges| model_ranges_to_alignment_ranges(ranges, &model_to_ali))
                .transpose()
                .unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(1);
                })
        } else {
            coordinate_ranges.clone()
        };

        let mut range_mask = ali_ranges.as_ref().map(|ranges| {
            // C (alimask.c:368-374): keep_mm = IsUsed("--appendmask"). If the
            // input MSA has no #=GC MM line, msa->mm is freshly allocated and
            // keep_mm forced FALSE. When !keep_mm the mask is reset to all '.'.
            let base = if args.appendmask {
                alignment.mm.as_deref()
            } else {
                None
            };
            mask::range_mask(alignment.alen, ranges, base).unwrap_or_else(|e| {
                eprintln!("{}", crate::subcmd::error_detail(&e));
                std::process::exit(1);
            })
        });

        if args.appendmask {
            if let (Some(range_mask), Some(modelmask)) = (&mut range_mask, &args.modelmask) {
                for (dst, src) in range_mask.iter_mut().zip(modelmask.bytes()) {
                    if src == b'm' {
                        *dst = b'm';
                    }
                }
            }
        } else if range_mask.is_none() {
            range_mask = args.modelmask.as_ref().map(|mask| mask.as_bytes().to_vec());
        }

        // C re-serializes the whole MSA via esl_msafile_Write(...
        // eslMSAFILE_STOCKHOLM) -> stockholm_write(fp, msa, cpl=200). C opens
        // the input through esl_msafile_Open(&abc, ...) with an explicit or
        // autodetected alphabet (digital mode), so stockholm_write textizes the
        // sequences: gap chars normalize to '-' and residues become canonical.
        // For model-coordinate modes, C first calls esl_msa_MarkFragments_old(),
        // which rewrites leading/trailing non-residues in short fragments to
        // missing data '~'. We apply the same mutation to the full-fidelity
        // text model before writing.
        match outformat {
            msa::MsaFormat::Stockholm | msa::MsaFormat::Pfam | msa::MsaFormat::Selex => {
                let mut full = match afp.format() {
                    msa::MsaFormat::Stockholm | msa::MsaFormat::Pfam => {
                        msa::read_stockholm_full_from_reader(BufReader::new(afp.last_record_text()))
                            .ok()
                            .and_then(|v| v.into_iter().next())
                    }
                    _ => None,
                }
                .unwrap_or_else(|| msa::FullStockholm::from_msa(&alignment));
                if afp.format() == msa::MsaFormat::Selex {
                    msa::retain_selex_row_annotations(&mut full, afp.last_record_text())
                        .unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
                }
                if let Some(weights) = computed_weights {
                    // --wnone replaces the values but preserves the input weight flag.
                    full.has_wgts |= weighting_strategy != RelativeWeighting::None;
                    full.wgt = weights;
                }
                if needs_model_map {
                    mark_fragment_rows(&mut full.aseq, full.alen, &file_abc, args.fragthresh);
                }
                if range_mask.is_some() {
                    full.mm = range_mask;
                }
                if outformat == msa::MsaFormat::Selex {
                    msa::textize_alignment_rows(&mut full.aseq, &file_abc);
                    msa::write_selex_full(&mut out, &full)
                } else {
                    let cpl = if outformat == msa::MsaFormat::Pfam {
                        full.alen
                    } else {
                        200
                    };
                    msa::write_stockholm_full(&mut out, &full, cpl, Some(&file_abc))
                }
            }
            _ => {
                if needs_model_map {
                    mark_fragment_rows(
                        &mut alignment.aseq,
                        alignment.alen,
                        &file_abc,
                        args.fragthresh,
                    );
                }
                msa::textize_alignment_rows(&mut alignment.aseq, &file_abc);
                if range_mask.is_some() {
                    alignment.mm = range_mask;
                }
                // C reads the alignment digitally (alimask.c:336), so Easel
                // writes it with the alphabet (e.g. CLUSTAL's digital
                // consensus line).
                msa::write_msa_digital(&mut out, &alignment, outformat, &file_abc)
            }
        }
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    }

    out.flush()
        .unwrap_or_else(|e| crate::subcmd::exit_on_write_error(e));
    std::process::ExitCode::SUCCESS
}

fn parse_ranges(spec: &str) -> Result<Vec<(usize, usize)>, String> {
    let mut ranges = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        let Some((start, end)) = part.split_once("..").or_else(|| part.split_once('-')) else {
            return Err(format!(
                "Range flags take coords <from>..<to>; {part} not recognized"
            ));
        };
        let start: usize = start
            .parse()
            .map_err(|_| format!("Failed to find <from> or <to> coord in {part}"))?;
        let end: usize = end
            .parse()
            .map_err(|_| format!("Failed to find <from> or <to> coord in {part}"))?;
        if start > end {
            return Err(format!(
                "In range ({part}) <from> can not be larger than <to>"
            ));
        }
        ranges.push((start, end));
    }
    Ok(ranges)
}

fn write_summary_report(
    args: &Args,
    seed_was_requested: bool,
    wid_was_requested: bool,
) -> std::io::Result<()> {
    let mut file;
    let stdout;
    let out: &mut dyn Write = if let Some(ref path) = args.summary_out {
        file = std::fs::File::create(path)?;
        &mut file
    } else {
        stdout = std::io::stdout();
        let mut lock = stdout.lock();
        write_summary_report_to(&mut lock, args, seed_was_requested, wid_was_requested)?;
        lock.flush()?;
        return Ok(());
    };

    write_summary_report_to(out, args, seed_was_requested, wid_was_requested)
}

fn write_summary_report_to<W: Write + ?Sized>(
    out: &mut W,
    args: &Args,
    seed_was_requested: bool,
    wid_was_requested: bool,
) -> std::io::Result<()> {
    writeln!(
        out,
        "# alimask :: append modelmask line to a multiple sequence alignment"
    )?;
    writeln!(out, "# HMMER 3.4 (Aug 2023); http://hmmer.org/")?;
    writeln!(out, "# Copyright (C) 2023 Howard Hughes Medical Institute.")?;
    writeln!(
        out,
        "# Freely distributed under the BSD open source license."
    )?;
    writeln!(
        out,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )?;
    writeln!(
        out,
        "# input alignment file:             {}",
        args.msafile.display()
    )?;
    if let (true, Some(outfile)) = (
        args.alirange.is_some() || args.modelrange.is_some(),
        args.outfile.as_ref(),
    ) {
        writeln!(
            out,
            "# output alignment file:            {}",
            outfile.display()
        )?;
    }
    if let Some(ref range) = args.alirange {
        writeln!(out, "# alignment range:                  {range}")?;
    }
    if let Some(ref range) = args.modelrange {
        writeln!(out, "# model range:                      {range}")?;
    }
    if args.appendmask {
        writeln!(out, "# add to existing mask:             [on]")?;
    }
    if let Some(ref range) = args.model2ali {
        writeln!(out, "# ali ranges for model range:      {range}")?;
    }
    if let Some(ref range) = args.ali2model {
        writeln!(out, "# model ranges for ali range:      {range}")?;
    }
    if let Some(ref path) = args.summary_out {
        writeln!(
            out,
            "# output directed to file:          {}",
            path.display()
        )?;
    }
    if args.amino {
        writeln!(out, "# input alignment is asserted as:   protein")?;
    }
    if args.dna {
        writeln!(out, "# input alignment is asserted as:   DNA")?;
    }
    if args.rna {
        writeln!(out, "# input alignment is asserted as:   RNA")?;
    }
    if args.hand {
        writeln!(
            out,
            "# model architecture construction:  hand-specified by RF annotation"
        )?;
    }
    if args.symfrac != 0.5 {
        writeln!(
            out,
            "# sym fraction for model structure: {}",
            fmt_fixed3(args.symfrac)
        )?;
    }
    if args.fragthresh != 0.5 {
        writeln!(
            out,
            "# seq called frag if L <= x*alen:   {}",
            fmt_fixed3(args.fragthresh)
        )?;
    }
    // C (alimask.c:171-174): gated on IsUsed("--seed"), which is FALSE when the
    // supplied value equals the default (42). For seed 0 C prints BOTH lines:
    // the first `if (seed==0 && fprintf(...)<0)` actually evaluates the fprintf
    // (printing "one-time arbitrary"), the condition is false, so the `else if`
    // fprintf("set to: 0") also fires.
    if seed_was_requested {
        if args.seed == 0 {
            writeln!(
                out,
                "# random number seed:               one-time arbitrary"
            )?;
            writeln!(out, "# random number seed set to:        0")?;
        } else {
            writeln!(out, "# random number seed set to:        {}", args.seed)?;
        }
    }
    // C (alimask.c) gates the scheme line on esl_opt_IsUsed of a NON-default
    // weighting: --wpb is the default, so it never prints a scheme line (even
    // when given explicitly); only --wgsc/--wblosum/--wnone do.
    if args.wgsc {
        writeln!(out, "# relative weighting scheme:        G/S/C")?;
    }
    if args.wblosum {
        writeln!(out, "# relative weighting scheme:        BLOSUM filter")?;
    }
    if args.wnone {
        writeln!(out, "# relative weighting scheme:        none")?;
    }
    // C (alimask.c:170): the BLOSUM identity-cutoff line is gated on
    // IsUsed("--wid"), i.e. printed only when --wid is explicitly supplied,
    // NOT on --wblosum. (--wgiven has no header line in C at all, F6.)
    if wid_was_requested {
        writeln!(out, "# frac id cutoff for BLOSUM wgts:   {:.6}", args.wid)?;
    }
    writeln!(
        out,
        "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    )?;
    writeln!(out)?;
    Ok(())
}

fn mark_fragment_rows(rows: &mut [Vec<u8>], alen: usize, abc: &Alphabet, fragthresh: f64) {
    for row in rows {
        let rlen = row
            .iter()
            .filter(|&&ch| {
                let code = abc.digitize_symbol(ch);
                code != hmmer_pure_rs::alphabet::DSQ_ILLEGAL
                    && code != hmmer_pure_rs::alphabet::DSQ_IGNORED
                    && abc.is_residue(code)
            })
            .count();
        if (rlen as f64) > fragthresh * (alen as f64) {
            continue;
        }

        for ch in row.iter_mut() {
            let code = abc.digitize_symbol(*ch);
            if code != hmmer_pure_rs::alphabet::DSQ_ILLEGAL
                && code != hmmer_pure_rs::alphabet::DSQ_IGNORED
                && abc.is_residue(code)
            {
                break;
            }
            *ch = b'~';
        }
        for ch in row.iter_mut().rev() {
            let code = abc.digitize_symbol(*ch);
            if code != hmmer_pure_rs::alphabet::DSQ_ILLEGAL
                && code != hmmer_pure_rs::alphabet::DSQ_IGNORED
                && abc.is_residue(code)
            {
                break;
            }
            *ch = b'~';
        }
    }
}

fn model_ranges_to_alignment_ranges(
    ranges: &[(usize, usize)],
    model_to_ali: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    mask::model_ranges_to_alignment(ranges, model_to_ali)
        .map_err(|e| crate::subcmd::error_detail(&e))
}

fn write_model_to_alignment_map(
    ranges: &[(usize, usize)],
    model_to_ali: &[usize],
) -> Result<(), String> {
    check_alignment_ranges(ranges, 0, false)?;
    check_model_ranges(ranges, model_to_ali.len())?;
    crate::subcmd::outln!("model coordinates     alignment coordinates");
    for &(start, end) in ranges {
        crate::subcmd::outln!(
            "{:8}..{:<8} -> {:8}..{:<8}",
            start,
            end,
            model_to_ali[start - 1],
            model_to_ali[end - 1]
        );
    }
    Ok(())
}

fn write_alignment_to_model_map(
    ranges: &[(usize, usize)],
    model_to_ali: &[usize],
    alen: usize,
) -> Result<(), String> {
    check_alignment_ranges(ranges, alen, true)?;
    crate::subcmd::outln!("alignment coordinates     model coordinates");
    for &(start, end) in ranges {
        let Some(((ali_first, ali_last), (model_first, model_last))) =
            mask::alignment_range_to_model((start, end), model_to_ali)
        else {
            crate::subcmd::outln!("   {:8}..{:<8} ->       -..-  (no map)", start, end);
            continue;
        };
        crate::subcmd::outln!(
            "   {:8}..{:<8} -> {:8}..{:<8}",
            ali_first,
            ali_last,
            model_first,
            model_last
        );
    }
    Ok(())
}

/// C: the range checks of alimask.c:360-363, made on the whole range list
/// (its smallest start and largest end) before any output: no range may
/// start at 0, and with `check_alen` (`--alirange`, `--ali2model`) none may
/// end past the alignment's `alen` columns.
fn check_alignment_ranges(
    ranges: &[(usize, usize)],
    alen: usize,
    check_alen: bool,
) -> Result<(), String> {
    if let Some(min_start) = ranges.iter().map(|r| r.0).min() {
        if min_start == 0 {
            return Err(format!(
                "Mask ranges can not start before position 1; start {min_start} is invalid"
            ));
        }
    }
    let max_end = ranges.iter().map(|r| r.1).max().unwrap_or(0);
    if check_alen && max_end > alen {
        return Err(format!(
            "Maximum mask range {max_end} exceeds alignment length {alen}"
        ));
    }
    Ok(())
}

/// C: the model-length check of alimask.c:402-403 (`--modelrange`,
/// `--model2ali`): no range may end past the computed model length.
fn check_model_ranges(ranges: &[(usize, usize)], model_len: usize) -> Result<(), String> {
    let max_end = ranges.iter().map(|r| r.1).max().unwrap_or(0);
    if max_end > model_len {
        return Err(format!(
            "Maximum mask range {max_end} exceeds computed model length {model_len}"
        ));
    }
    Ok(())
}

/// Read the one alignment alimask masks, as esl_msafile_ReadFailure does.
fn read_one(afp: &mut msa::MsaFile) -> msa::Msa {
    match afp.read() {
        Ok(Some(m)) => m,
        Ok(None) => crate::subcmd::exit_on_msa_error(afp.empty_error()),
        Err(e) => crate::subcmd::exit_on_msa_error(e),
    }
}

fn alignment_format(name: &str) -> Option<msa::MsaFormat> {
    msa::MsaFormat::from_name(name).or_else(|| {
        name.eq_ignore_ascii_case("sto")
            .then_some(msa::MsaFormat::Stockholm)
    })
}
