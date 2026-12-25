//! hmmfetch — retrieve an HMM from an HMM file by name.
//! Uses SSI-like index for fast lookup on large databases.

use std::collections::HashSet;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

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
/// lookup seeks through a sidecar when present, or scans the HMM file directly.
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
    let args = crate::subcmd::parse_cli::<Args, _, _>(args);
    // Command-line checks come before C opens the HMM file (hmmfetch.c:88-115).
    if args.index {
        if args.key.is_some() {
            eprintln!("Error: --index takes only <hmmfile>");
            std::process::exit(1);
        }
        if args.hmmfile == std::path::Path::new("-") {
            eprintln!("Can't use - with --index, can't index <stdin>.");
            std::process::exit(1);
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
    } else if args.key.is_none() {
        eprintln!("Usage: hmmfetch <hmmfile> <key>");
        std::process::exit(1);
    }

    // C: p7_hmmfile_Open (hmmfetch.c:120-123).
    let model_path = crate::subcmd::resolve_hmm_cli_path_c(&args.hmmfile)
        .unwrap_or_else(|e| e.fail(&args.hmmfile));
    let mut models = Some(
        crate::subcmd::open_hmm_models(&args.hmmfile).unwrap_or_else(|e| e.fail(&args.hmmfile)),
    );
    // C's `hfp->fname`, which the messages below name.
    let fname = if args.hmmfile == std::path::Path::new("-") {
        PathBuf::from("[STDIN]")
    } else {
        model_path.to_path_buf()
    };
    let mut open_fetch_models = || models.take().expect("HMM file is read once");

    if args.index {
        match ssi::write_hmm_ssi_for_cli(&model_path) {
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
            Err(hmmer_pure_rs::errors::HmmerError::Alphabet(message))
                if message == "HMM file contains different alphabets" =>
            {
                // C opens the SSI before checking the shared alphabet. Leave
                // the same empty sidecar without clobbering a concurrent writer.
                let ssi_path = ssi::path_with_appended_suffix(&model_path, ".ssi");
                let _ = std::fs::File::create_new(ssi_path);
                crate::subcmd::outp!("Working...    ");
                let _ = std::io::stdout().flush();
                eprintln!(
                    "\nError: HMM file {} contains different alphabets",
                    args.hmmfile.display()
                );
                std::process::exit(1);
            }
            Err(hmmer_pure_rs::errors::HmmerError::Format(message))
                if message.starts_with("SSI index ")
                    && message.ends_with("already exists; delete or rename it") =>
            {
                crate::subcmd::esl_fatal(message)
            }
            Err(e @ hmmer_pure_rs::errors::HmmerError::Format(_)) => {
                crate::subcmd::outp!("Working...    ");
                crate::subcmd::fail_hmm_read(&e, &fname)
            }
            Err(e) => {
                eprintln!("Error creating SSI index: {}", e);
                std::process::exit(1);
            }
        }
    } else if args.key_file_mode {
        let Some(ref keyfile) = args.key else {
            unreachable!("checked above")
        };
        let mut out = BufWriter::new(open_output(args.output.as_ref()));
        let mut fetched = 0usize;
        if let Some((index_path, expected_path)) = sparse_index_path(&args.hmmfile, &model_path) {
            let mut index = open_index(&index_path, expected_path);
            let mut models = BufReader::new(
                std::fs::File::open(&model_path)
                    .unwrap_or_else(|e| crate::subcmd::fail_hmm_read(&e.into(), &fname)),
            );
            read_keys(keyfile, |key| {
                let offset = find_offset(&mut index, &fname, key);
                let hmm = check_indexed_hmm(
                    hmmfile::read_hmm_record_at(&mut models, offset),
                    &fname,
                    key,
                );
                write_model(&mut out, &hmm);
                fetched += 1;
            });
        } else {
            let requested = read_keys(keyfile, |_| {});
            // Without the index the output follows model order, including
            // duplicate model names if present.
            for record in open_fetch_models() {
                let hmm =
                    record.unwrap_or_else(|error| crate::subcmd::fail_hmm_read(&error, &fname));
                if requested.contains(hmm.name.as_str())
                    || hmm
                        .acc
                        .as_deref()
                        .is_some_and(|acc| requested.contains(acc))
                {
                    write_model(&mut out, &hmm);
                    fetched += 1;
                }
            }
        }
        if args.output.is_some() {
            crate::subcmd::outln!("\nRetrieved {} HMMs.", fetched);
        }
    } else if let Some(ref key) = args.key {
        // Open the output file up front (F5: 0-byte file left on failure).
        precreate_output(output_target(&args, Some(key)).as_ref());
        if let Some((index_path, expected_path)) = sparse_index_path(&args.hmmfile, &model_path) {
            let mut index = open_index(&index_path, expected_path);
            let offset = find_offset(&mut index, &fname, key);
            let hmm = check_indexed_hmm(
                hmmfile::read_hmm_file_record_at(&model_path, offset),
                &fname,
                key,
            );
            write_one(&args, key, &hmm);
            return std::process::ExitCode::SUCCESS;
        }
        for record in open_fetch_models() {
            let hmm = record.unwrap_or_else(|error| crate::subcmd::fail_hmm_read(&error, &fname));
            if hmm.name == *key || hmm.acc.as_deref() == Some(key) {
                write_one(&args, key, &hmm);
                return std::process::ExitCode::SUCCESS;
            }
        }
        crate::subcmd::p7_fail(format!("HMM {key} not found in file {}\n", fname.display()));
    } else {
        unreachable!("checked above")
    }
    std::process::ExitCode::SUCCESS
}

fn sparse_index_path<'a>(
    source: &Path,
    model_path: &'a Path,
) -> Option<(PathBuf, Option<&'a Path>)> {
    if source != model_path {
        let [_, _, h3i, _] = crate::pressed::pressed_sidecar_paths(source);
        return Some((h3i, None));
    }
    if source == Path::new("-") {
        return None;
    }
    let path = ssi::path_with_appended_suffix(model_path, ".ssi");
    path.exists().then_some((path, Some(model_path)))
}

fn open_index<'a>(path: &'a Path, expected_path: Option<&Path>) -> ssi::SparseIndex<'a> {
    ssi::SparseIndex::open(path, expected_path).unwrap_or_else(|error| {
        eprintln!("Error reading SSI index: {error}");
        std::process::exit(1);
    })
}

fn find_offset(index: &mut ssi::SparseIndex<'_>, path: &Path, key: &str) -> u64 {
    index
        .lookup(key)
        .unwrap_or_else(|error| {
            eprintln!("Error reading SSI index: {error}");
            std::process::exit(1);
        })
        .unwrap_or_else(|| missing_model(path, key))
}

/// C: onefetch (hmmfetch.c), a key the SSI index does not hold.
fn missing_model(path: &Path, key: &str) -> ! {
    crate::subcmd::p7_fail(format!(
        "HMM {key} not found in SSI index for file {}\n",
        path.display()
    ))
}

fn write_one(args: &Args, key: &str, hmm: &hmmer_pure_rs::Hmm) {
    let output_name = if args.output_key {
        Some(PathBuf::from(key))
    } else {
        args.output.clone()
    };
    let mut out = BufWriter::new(open_output(output_name.as_ref()));
    write_model(&mut out, hmm);
    if output_name.is_some() {
        crate::subcmd::outln!("\n\nRetrieved HMM {}.", key);
    }
}

fn write_model(out: &mut impl Write, hmm: &hmmer_pure_rs::Hmm) {
    hmmfile::write_hmm(out, hmm).unwrap_or_else(|e| crate::subcmd::exit_on_error(e));
    // A later key may fail. Leave every already fetched record in the output.
    out.flush()
        .unwrap_or_else(|e| crate::subcmd::exit_on_error(e.into()));
}

fn check_indexed_hmm(
    result: crate::errors::HmmerResult<hmmer_pure_rs::Hmm>,
    path: &Path,
    key: &str,
) -> hmmer_pure_rs::Hmm {
    let hmm = result.unwrap_or_else(|e| crate::subcmd::fail_hmm_read(&e, path));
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

fn read_keys(path: &str, mut on_key: impl FnMut(&str)) -> HashSet<String> {
    fn parse_lines(
        path: &str,
        lines: impl Iterator<Item = std::io::Result<String>>,
        on_key: &mut impl FnMut(&str),
    ) -> HashSet<String> {
        let mut seen = HashSet::new();
        for line in lines {
            let line = line.unwrap_or_else(|e| {
                eprintln!("Error reading key file {}: {}", path, e);
                std::process::exit(1);
            });
            let Some(key) = line
                .split_ascii_whitespace()
                .next()
                .filter(|key| !key.starts_with('#'))
            else {
                continue;
            };
            if !seen.insert(key.to_string()) {
                crate::subcmd::p7_fail(format!(
                    "HMM key {key} occurs more than once in file {path}\n"
                ));
            }
            on_key(key);
        }
        seen
    }

    if path == "-" {
        return parse_lines(path, std::io::stdin().lock().lines(), &mut on_key);
    }
    let file = std::fs::File::open(path).unwrap_or_else(|e| {
        eprintln!("Error opening key file {}: {}", path, e);
        std::process::exit(1);
    });
    parse_lines(path, BufReader::new(file).lines(), &mut on_key)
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
        std::fs::write(&keys, "  first extra # comment\n# skip\nsecond#variant\n\n").unwrap();
        let mut order = Vec::new();
        let unique = read_keys(keys.to_str().unwrap(), |key| order.push(key.to_owned()));
        assert_eq!(order, ["first", "second#variant"]);
        assert_eq!(unique, HashSet::from_iter(order));
    }
}
