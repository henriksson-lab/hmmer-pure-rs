//! hmmfetch — retrieve an HMM from an HMM file by name.
//! Uses SSI-like index for fast lookup on large databases.

use std::collections::HashSet;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;

use clap::{ArgAction, Parser};

use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::ssi;

#[derive(Parser)]
#[command(name = "hmmfetch", about = "Retrieve HMM(s) from an HMM file by name")]
struct Args {
    /// Second command line arg is a file of names to retrieve
    #[arg(short = 'f', action = ArgAction::SetTrue, conflicts_with_all = ["output_key", "index"])]
    key_file_mode: bool,

    /// Output HMM to file <f> instead of stdout
    #[arg(short = 'o', conflicts_with_all = ["output_key", "index"])]
    output: Option<PathBuf>,

    /// Output HMM to file named <key>
    #[arg(short = 'O', action = ArgAction::SetTrue, conflicts_with_all = ["output", "key_file_mode", "index"])]
    output_key: bool,

    /// Create an SSI index for the HMM file
    #[arg(long = "index")]
    index: bool,

    /// HMM file
    hmmfile: PathBuf,
    /// Name of HMM to retrieve, or file of names with -f
    key: Option<String>,
}

/// Entry point for `hmmfetch`: retrieve one HMM from an HMM database by name,
/// accession, or a file of names with `-f`.
///
/// `--index` writes a C/Easel-compatible SSI index (`<hmmfile>.ssi`). Normal
/// lookup builds an SSI-style in-memory lookup table, then re-scans the file to
/// locate the matching HMM by name or accession before writing it.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run_os(args: Vec<OsString>) -> std::process::ExitCode {
    run_from(args)
}

fn run_from<I, T>(args: I) -> std::process::ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let args = crate::subcmd::expand_long_option_abbrevs_os(
        &<Args as clap::CommandFactory>::command(),
        args.into_iter().map(Into::into).collect(),
    );
    let args = Args::parse_from(args);

    if args.index {
        if args.key.is_some() {
            eprintln!("Error: --index takes only <hmmfile>");
            std::process::exit(1);
        }
        if args.hmmfile == std::path::Path::new("-") {
            eprintln!("Can't use - with --index, can't index <stdin>.");
            std::process::exit(1);
        }
        // C's create_ssi_index (hmmfetch.c:182-187) reads every HMM through one
        // shared ESL_ALPHABET; a differing alphabet yields eslEINCOMPAT and
        // p7_Fail with "HMM file <f> contains different alphabets" (exit 1).
        // C opens the new SSI file (esl_newssi_Open -> fopen "w", esl_ssi.c:670)
        // *before* the read loop, so the failed index leaves a 0-byte <f>.ssi
        // on disk. Reproduce both: detect the mixed alphabet up front, leave a
        // 0-byte stub, and fail. (Detected by re-using the uniform-alphabet
        // whole-file reader purely as a validator.)
        if !ssi::path_with_appended_suffix(&args.hmmfile, ".ssi").exists() {
            if let Err(hmmer_pure_rs::errors::HmmerError::Format(ref msg)) =
                hmmfile::read_hmm_file_auto(&args.hmmfile)
            {
                if msg.contains("mixed alphabets") {
                    // Match C: create the empty .ssi stub esl_newssi_Open
                    // would have left behind, then fail.
                    let ssi_path = ssi::path_with_appended_suffix(&args.hmmfile, ".ssi");
                    let _ = std::fs::File::create(&ssi_path);
                    crate::subcmd::outp!("Working...    ");
                    let _ = std::io::stdout().flush();
                    eprintln!(
                        "\nError: HMM file {} contains different alphabets",
                        args.hmmfile.display()
                    );
                    std::process::exit(1);
                }
            }
        }
        match ssi::write_hmm_ssi(&args.hmmfile) {
            Ok((ssi_path, names, accessions)) => {
                crate::subcmd::outln!("Working...    done.");
                if accessions > 0 {
                    crate::subcmd::outln!(
                        "Indexed {} HMMs ({} names and {} accessions).",
                        names,
                        names,
                        accessions
                    );
                } else {
                    crate::subcmd::outln!("Indexed {} HMMs ({} names).", names, names);
                }
                crate::subcmd::outln!("SSI index written to file {}", ssi_path.display());
            }
            Err(e) => {
                eprintln!("Error creating SSI index: {}", e);
                std::process::exit(1);
            }
        }
    } else if args.key_file_mode {
        let Some(ref keyfile) = args.key else {
            eprintln!("Usage: hmmfetch -f <hmmfile> <keyfile>");
            std::process::exit(1);
        };
        if args.hmmfile == std::path::Path::new("-") && keyfile == "-" {
            eprintln!("Either <hmmfile> or <keyfile> can be - but not both.");
            std::process::exit(1);
        }
        // Open the output file up front (F5: 0-byte file left on failure),
        // before parsing the keyfile — matching C main() ordering.
        precreate_output(output_target(&args, None).as_ref());
        let keys = read_keys(keyfile);
        if args.hmmfile != std::path::Path::new("-") {
            match ssi::read_hmm_ssi(&args.hmmfile) {
                Ok(Some(index)) => {
                    let mut out = open_output(args.output.as_ref());
                    let mut fetched = 0usize;
                    for key in &keys {
                        let Some(offset) = index.lookup(key) else {
                            eprintln!(
                                "Error: HMM '{}' not found in {}",
                                key,
                                args.hmmfile.display()
                            );
                            std::process::exit(1);
                        };
                        let hmm = read_indexed_hmm(&args.hmmfile, key, offset);
                        hmmfile::write_hmm(&mut out, &hmm)
                            .unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
                        fetched += 1;
                    }
                    if args.output.is_some() {
                        crate::subcmd::outln!("\nRetrieved {} HMMs.", fetched);
                    }
                    return std::process::ExitCode::SUCCESS;
                }
                Ok(None) => {}
                Err(e) => {
                    eprintln!("Error reading SSI index: {}", e);
                    std::process::exit(1);
                }
            }
        }
        let hmms = read_hmms_maybe_stdin(&args.hmmfile).unwrap_or_else(|e| {
            eprintln!("Error reading HMM file: {}", e);
            std::process::exit(1);
        });
        // read_keys already rejected repeated keys.
        let found = hmmer_pure_rs::hmmdb::find_hmms(&hmms, &keys).unwrap_or_else(|e| {
            eprintln!("Error: {}", crate::subcmd::error_detail(&e));
            std::process::exit(1);
        });
        let mut out = open_output(args.output.as_ref());
        let mut fetched = 0usize;
        for hmm in found {
            hmmfile::write_hmm(&mut out, hmm).unwrap_or_else(|e| {
                eprintln!("Error writing HMM: {e}");
                std::process::exit(1);
            });
            fetched += 1;
        }
        if args.output.is_some() {
            crate::subcmd::outln!("\nRetrieved {} HMMs.", fetched);
        }
    } else if let Some(ref key) = args.key {
        // Open the output file up front (F5: 0-byte file left on failure).
        precreate_output(output_target(&args, Some(key)).as_ref());
        if args.hmmfile == std::path::Path::new("-") {
            let hmms = read_hmms_maybe_stdin(&args.hmmfile).unwrap_or_else(|e| {
                eprintln!("Error reading HMM file: {}", e);
                std::process::exit(1);
            });
            fetch_one(&args, key, &hmms);
        } else {
            match ssi::read_hmm_ssi(&args.hmmfile) {
                Ok(Some(index)) => {
                    let Some(offset) = index.lookup(key) else {
                        eprintln!(
                            "Error: HMM '{}' not found in {}",
                            key,
                            args.hmmfile.display()
                        );
                        std::process::exit(1);
                    };
                    let hmm = read_indexed_hmm(&args.hmmfile, key, offset);
                    write_one(&args, key, &hmm);
                    return std::process::ExitCode::SUCCESS;
                }
                Ok(None) => {}
                Err(e) => {
                    eprintln!("Error reading SSI index: {}", e);
                    std::process::exit(1);
                }
            }
            // No SSI index. C's onefetch (hmmfetch.c:309-326) scans the file
            // record-by-record with p7_hmmfile_Read and breaks on the first
            // name/accession match, so it never reads past the matched record.
            // Fetching the first (e.g. amino) model from a mixed amino+DNA file
            // therefore succeeds in C, while fetching a later model (or a
            // missing key) fails with "contains different alphabets" once the
            // scan threads the differing record. `fetch_one_sequential`
            // reproduces that alphabet-stateful, break-on-match behavior,
            // instead of loading the whole file under a single-alphabet gate
            // (which rejected the mixed file outright — the old F1 bug).
            match hmmfile::fetch_one_sequential(&args.hmmfile, key).unwrap_or_else(|e| {
                eprintln!("Error reading HMM file: {}", e);
                std::process::exit(1);
            }) {
                hmmfile::FetchOutcome::Found(hmm) => write_one(&args, key, &hmm),
                hmmfile::FetchOutcome::NotFound => {
                    eprintln!(
                        "Error: HMM '{}' not found in {}",
                        key,
                        args.hmmfile.display()
                    );
                    std::process::exit(1);
                }
            }
        }
    } else {
        eprintln!("Usage: hmmfetch <hmmfile> <key>");
        std::process::exit(1);
    }
    std::process::ExitCode::SUCCESS
}

fn fetch_one(args: &Args, key: &str, hmms: &[hmmer_pure_rs::Hmm]) {
    match hmmer_pure_rs::hmmdb::find_hmm(hmms, key) {
        Some(hmm) => write_one(args, key, hmm),
        None => {
            eprintln!(
                "Error: HMM '{}' not found in {}",
                key,
                args.hmmfile.display()
            );
            std::process::exit(1);
        }
    }
}

fn write_one(args: &Args, key: &str, hmm: &hmmer_pure_rs::Hmm) {
    let output_name = if args.output_key {
        Some(PathBuf::from(key))
    } else {
        args.output.clone()
    };
    let mut out = open_output(output_name.as_ref());
    hmmfile::write_hmm(&mut out, hmm).unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
    if output_name.is_some() {
        crate::subcmd::outln!("\n\nRetrieved HMM {}.", key);
    }
}

fn read_indexed_hmm(path: &std::path::Path, key: &str, offset: u64) -> hmmer_pure_rs::Hmm {
    let hmm = hmmfile::read_hmm_file_record_at(path, offset).unwrap_or_else(|e| {
        eprintln!("Error reading indexed HMM record: {}", e);
        std::process::exit(1);
    });
    if hmm.name != key && hmm.acc.as_deref() != Some(key) {
        eprintln!(
            "Error: SSI index for '{}' points to HMM '{}' in {}",
            key,
            hmm.name,
            path.display()
        );
        std::process::exit(1);
    }
    hmm
}

fn read_keys(path: &str) -> Vec<String> {
    fn parse_lines<I>(path: &str, lines: I) -> Vec<String>
    where
        I: Iterator<Item = std::io::Result<String>>,
    {
        let mut seen = HashSet::new();
        let mut keys = Vec::new();
        for line in lines {
            let line = line.unwrap_or_else(|e| {
                eprintln!("Error reading key file {}: {}", path, e);
                std::process::exit(1);
            });
            let line = line.split('#').next().unwrap_or("").trim();
            let Some(key) = line.split_whitespace().next() else {
                continue;
            };
            if !seen.insert(key.to_string()) {
                eprintln!(
                    "Error: key {} occurs more than once in key file {}",
                    key, path
                );
                std::process::exit(1);
            }
            keys.push(key.to_string());
        }
        keys
    }

    if path == "-" {
        return parse_lines(path, std::io::stdin().lock().lines());
    }
    let file = std::fs::File::open(path).unwrap_or_else(|e| {
        eprintln!("Error opening key file {}: {}", path, e);
        std::process::exit(1);
    });
    parse_lines(path, std::io::BufReader::new(file).lines())
}

fn read_hmms_maybe_stdin(
    path: &std::path::Path,
) -> hmmer_pure_rs::errors::HmmerResult<Vec<hmmer_pure_rs::Hmm>> {
    if path == std::path::Path::new("-") {
        let stdin = std::io::stdin();
        hmmfile::read_hmms_allow_mixed_formats(BufReader::new(stdin.lock()))
    } else {
        hmmfile::read_hmm_file_auto_allow_mixed_formats(path)
    }
}

/// Resolve the `-o <file>` / `-O <key>` output destination, if any.
fn output_target(args: &Args, key: Option<&str>) -> Option<PathBuf> {
    if args.output_key {
        key.map(PathBuf::from)
    } else {
        args.output.clone()
    }
}

/// Create (truncate) the `-o`/`-O` output file *before* attempting the fetch,
/// matching C's main() (hmmfetch.c:126-136): C `fopen(..., "w")`s the output
/// stream up front, so a fetch that fails later (e.g. key not found) still
/// leaves an empty 0-byte output file behind. We mirror that side effect.
fn precreate_output(target: Option<&PathBuf>) {
    if let Some(path) = target {
        std::fs::File::create(path).unwrap_or_else(|e| {
            eprintln!("Failed to open output file {}: {}", path.display(), e);
            std::process::exit(1);
        });
    }
}

fn open_output(path: Option<&PathBuf>) -> Box<dyn Write> {
    match path {
        Some(path) => Box::new(std::fs::File::create(path).unwrap_or_else(|e| {
            eprintln!("Failed to open output file {}: {}", path.display(), e);
            std::process::exit(1);
        })),
        None => Box::new(std::io::stdout()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmfetch_parses_output_modes_like_c() {
        let args =
            Args::try_parse_from(["hmmfetch", "-o", "out.hmm", "models.hmm", "PF00001"]).unwrap();
        assert_eq!(args.output, Some(PathBuf::from("out.hmm")));
        assert_eq!(args.hmmfile, PathBuf::from("models.hmm"));
        assert_eq!(args.key.as_deref(), Some("PF00001"));

        let args = Args::try_parse_from(["hmmfetch", "-O", "models.hmm", "PF00001"]).unwrap();
        assert!(args.output_key);
    }

    #[test]
    fn hmmfetch_parses_multifetch_mode() {
        let args = Args::try_parse_from(["hmmfetch", "-f", "models.hmm", "keys.txt"]).unwrap();
        assert!(args.key_file_mode);
        assert_eq!(args.key.as_deref(), Some("keys.txt"));
    }

    #[test]
    fn hmmfetch_index_mode_takes_only_hmmfile() {
        let args = Args::try_parse_from(["hmmfetch", "--index", "models.hmm"]).unwrap();
        assert!(args.index);
        assert_eq!(args.hmmfile, PathBuf::from("models.hmm"));
        assert!(args.key.is_none());
    }

    #[test]
    fn hmmfetch_keyfile_parsing_matches_c_token_comments_and_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let keys = dir.path().join("keys.txt");
        std::fs::write(&keys, "  first extra # comment\n# skip\nsecond\n\n").unwrap();
        assert_eq!(
            read_keys(keys.to_str().unwrap()),
            vec!["first".to_string(), "second".to_string()]
        );
    }
}
