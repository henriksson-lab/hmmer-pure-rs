//! hmmpress - prepare an HMM database for hmmscan/nhmmscan.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::{ArgAction, Parser};
use hmmer_pure_rs::errors::{HmmerError, HmmerResult};
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::ssi;
use hmmer_pure_rs::HmmDatabase;

#[derive(Parser)]
#[command(
    name = "hmmpress",
    about = "Prepare an HMM database for hmmscan/nhmmscan"
)]
struct Args {
    /// Force: overwrite any previous pressed sidecars
    #[arg(short = 'f', action = ArgAction::SetTrue)]
    force: bool,

    /// HMM file to press
    hmmfile: PathBuf,
}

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

    match press_database(&args) {
        Ok(summary) => {
            crate::subcmd::outln!("Working...    done.");
            if summary.nsecondary > 0 {
                crate::subcmd::outln!(
                    "Pressed and indexed {} HMMs ({} names and {} accessions).",
                    summary.nmodels,
                    summary.nprimary,
                    summary.nsecondary
                );
            } else {
                crate::subcmd::outln!(
                    "Pressed and indexed {} HMMs ({} names).",
                    summary.nmodels,
                    summary.nprimary
                );
            }
            crate::subcmd::outln!(
                "Models pressed into binary file:   {}",
                summary.h3m.display()
            );
            crate::subcmd::outln!(
                "SSI index for binary model file:   {}",
                summary.h3i.display()
            );
            crate::subcmd::outln!(
                "Profiles (MSV part) pressed into:  {}",
                summary.h3f.display()
            );
            crate::subcmd::outln!(
                "Profiles (remainder) pressed into: {}",
                summary.h3p.display()
            );
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::ExitCode::FAILURE
        }
    }
}

struct PressSummary {
    nmodels: usize,
    nprimary: usize,
    nsecondary: usize,
    h3m: PathBuf,
    h3i: PathBuf,
    h3f: PathBuf,
    h3p: PathBuf,
}

fn create_sidecar(path: &PathBuf, force: bool) -> HmmerResult<BufWriter<File>> {
    let mut opts = OpenOptions::new();
    opts.write(true);
    if force {
        opts.create(true).truncate(true);
    } else {
        opts.create_new(true);
    }
    let file = opts.open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            HmmerError::Format(format!(
                "{} already exists; delete old hmmpress sidecars or use -f",
                path.display()
            ))
        } else {
            HmmerError::Io(e)
        }
    })?;
    Ok(BufWriter::new(file))
}

fn ensure_sidecars_creatable(paths: [&PathBuf; 4], force: bool) -> HmmerResult<()> {
    if force {
        return Ok(());
    }

    for path in paths {
        if path.exists() {
            return Err(HmmerError::Format(format!(
                "{} already exists; delete old hmmpress sidecars or use -f",
                path.display()
            )));
        }
    }
    Ok(())
}

fn press_database(args: &Args) -> HmmerResult<PressSummary> {
    if args.hmmfile.as_os_str() == "-" {
        return Err(HmmerError::Format(
            "Can't use - for <hmmfile> argument: can't index standard input".to_string(),
        ));
    }

    let h3m = ssi::path_with_appended_suffix(&args.hmmfile, ".h3m");
    let h3f = ssi::path_with_appended_suffix(&args.hmmfile, ".h3f");
    let h3p = ssi::path_with_appended_suffix(&args.hmmfile, ".h3p");
    let h3i = ssi::path_with_appended_suffix(&args.hmmfile, ".h3i");

    let db = HmmDatabase::press(hmmfile::read_hmm_file_auto(&args.hmmfile)?)?;
    ensure_sidecars_creatable([&h3m, &h3f, &h3p, &h3i], args.force)?;
    let mut mfp = create_sidecar(&h3m, args.force)?;
    let mut ffp = create_sidecar(&h3f, args.force)?;
    let mut pfp = create_sidecar(&h3p, args.force)?;
    let mut ifp = create_sidecar(&h3i, args.force)?;
    let counts = db.write_pressed(&mut mfp, &mut ffp, &mut pfp, &mut ifp, &args.hmmfile)?;
    for w in [&mut mfp, &mut ffp, &mut pfp, &mut ifp] {
        w.flush().map_err(HmmerError::Io)?;
    }
    let (nprimary, nsecondary) = (counts.names, counts.accessions);
    let hmms = db.hmms();

    Ok(PressSummary {
        nmodels: hmms.len(),
        nprimary,
        nsecondary,
        h3m,
        h3i,
        h3f,
        h3p,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmmpress_accepts_force_flag_like_c() {
        let args = Args::try_parse_from(["hmmpress", "-f", "models.hmm"]).unwrap();
        assert!(args.force);
        assert_eq!(args.hmmfile, PathBuf::from("models.hmm"));
    }

    #[test]
    fn hmmpress_existing_h3i_does_not_leave_partial_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let src = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        ));
        let hmm_path = dir.path().join("fn3.hmm");
        std::fs::copy(src, &hmm_path).unwrap();
        std::fs::write(
            ssi::path_with_appended_suffix(&hmm_path, ".h3i"),
            b"old index",
        )
        .unwrap();

        let args = Args {
            force: false,
            hmmfile: hmm_path.clone(),
        };
        let err = match press_database(&args) {
            Ok(_) => panic!("hmmpress unexpectedly succeeded with existing .h3i"),
            Err(err) => err,
        };

        assert!(err.to_string().contains("already exists"));
        assert!(!ssi::path_with_appended_suffix(&hmm_path, ".h3m").exists());
        assert!(!ssi::path_with_appended_suffix(&hmm_path, ".h3f").exists());
        assert!(!ssi::path_with_appended_suffix(&hmm_path, ".h3p").exists());
    }

    #[test]
    fn hmmpress_rejects_duplicate_keys_before_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let src = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        ))
        .unwrap();
        let hmm_path = dir.path().join("dupe.hmm");
        let mut data = src.clone();
        data.extend_from_slice(&src);
        std::fs::write(&hmm_path, data).unwrap();

        let args = Args {
            force: false,
            hmmfile: hmm_path.clone(),
        };
        let err = match press_database(&args) {
            Ok(_) => panic!("hmmpress unexpectedly succeeded with duplicate keys"),
            Err(err) => err,
        };

        assert!(err.to_string().contains("occurs more than once"));
        assert!(!ssi::path_with_appended_suffix(&hmm_path, ".h3m").exists());
        assert!(!ssi::path_with_appended_suffix(&hmm_path, ".h3f").exists());
        assert!(!ssi::path_with_appended_suffix(&hmm_path, ".h3p").exists());
        assert!(!ssi::path_with_appended_suffix(&hmm_path, ".h3i").exists());
    }

    #[cfg(unix)]
    #[test]
    fn hmmpress_preserves_non_utf8_path_bytes_for_sidecars() {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};

        let dir = tempfile::tempdir().unwrap();
        let src = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        ));
        let hmm_path = dir
            .path()
            .join(std::ffi::OsString::from_vec(b"fn3-\xff.hmm".to_vec()));
        std::fs::copy(src, &hmm_path).unwrap();

        let args = Args {
            force: false,
            hmmfile: hmm_path.clone(),
        };
        let summary = press_database(&args).unwrap();

        for (path, suffix) in [
            (&summary.h3m, b".h3m".as_slice()),
            (&summary.h3f, b".h3f".as_slice()),
            (&summary.h3p, b".h3p".as_slice()),
            (&summary.h3i, b".h3i".as_slice()),
        ] {
            assert!(path.exists(), "missing sidecar {}", path.display());
            assert!(path.as_os_str().as_bytes().ends_with(suffix));
            assert!(path.as_os_str().as_bytes().contains(&0xff));
        }
    }

    #[test]
    fn hmmpress_h3i_file_table_matches_easel_basename_behavior() {
        let dir = tempfile::tempdir().unwrap();
        let src = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        ));
        let hmm_path = dir.path().join("fn3.hmm");
        std::fs::copy(src, &hmm_path).unwrap();

        let args = Args {
            force: false,
            hmmfile: hmm_path.clone(),
        };
        let summary = press_database(&args).unwrap();
        let bytes = std::fs::read(&summary.h3i).unwrap();
        let flen = u32::from_be_bytes(bytes[30..34].try_into().unwrap()) as usize;
        let foffset = u64::from_be_bytes(bytes[54..62].try_into().unwrap()) as usize;
        let stored = &bytes[foffset..foffset + flen];

        assert_eq!(flen, hmm_path.as_os_str().len() + 1);
        assert_eq!(
            &stored[..b"fn3.hmm".len() + 1],
            b"fn3.hmm\0",
            "{}",
            String::from_utf8_lossy(stored)
        );
    }
}
