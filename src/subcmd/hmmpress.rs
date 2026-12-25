//! hmmpress - prepare an HMM database for hmmscan/nhmmscan.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::{ArgAction, Parser};
use hmmer_pure_rs::errors::{HmmerError, HmmerResult};
use hmmer_pure_rs::hmmdb::write_pressed_stream;
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::ssi;

#[derive(Parser)]
#[command(
    name = "hmmpress",
    about = "Prepare an HMM database for hmmscan/nhmmscan"
)]
struct Args {
    /// Force: overwrite any previous pressed sidecars
    #[arg(short = 'f', action = ArgAction::SetTrue)]
    force: bool,

    /// HMM file to press (optionally gzip-compressed)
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
    let args = crate::subcmd::parse_cli::<Args, _, _>(args);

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
        Err(PressFailure::Open(e)) => e.fail(&args.hmmfile),
        Err(PressFailure::Fail(message)) => crate::subcmd::p7_fail(message),
        Err(PressFailure::Read(message)) => {
            // hmmpress.c: "Working...    " is out, then `ERROR:` prints errbuf.
            crate::subcmd::outp!("Working...    ");
            let _ = io::stdout().flush();
            eprintln!("{message}");
            std::process::ExitCode::FAILURE
        }
        Err(PressFailure::Other(e)) => {
            eprintln!("Error: {}", e);
            std::process::ExitCode::FAILURE
        }
    }
}

/// How `hmmpress` fails, by the way C reports it.
#[derive(Debug)]
enum PressFailure {
    /// C: the `p7_Fail` calls after `p7_hmmfile_OpenNoDB`.
    Open(crate::subcmd::HmmOpenError),
    /// C: `p7_Fail(message)`.
    Fail(String),
    /// C: an `errbuf` message printed after "Working...    ".
    Read(String),
    Other(HmmerError),
}

impl From<HmmerError> for PressFailure {
    fn from(e: HmmerError) -> Self {
        Self::Other(e)
    }
}

impl std::fmt::Display for PressFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(e) => f.write_str(e.errbuf()),
            Self::Fail(m) | Self::Read(m) => f.write_str(m),
            Self::Other(e) => write!(f, "{e}"),
        }
    }
}

impl From<io::Error> for PressFailure {
    fn from(e: io::Error) -> Self {
        Self::Other(e.into())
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

const SIDECARS: [&str; 4] = ["h3m", "h3f", "h3p", "h3i"];

/// Keep all output private until parsing, scoring profile conversion, and
/// index validation have completed. The staging directory lives alongside
/// the destinations so publication never has to copy across filesystems.
struct StagedPress {
    path: PathBuf,
    keep_backups: bool,
}

impl StagedPress {
    fn new(parent: &Path) -> HmmerResult<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let number = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".hmmpress-{}-{number}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Ok(Self {
                        path,
                        keep_backups: false,
                    })
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.into()),
            }
        }
    }

    fn create(&self, name: &str) -> HmmerResult<BufWriter<File>> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.path.join(name))?;
        Ok(BufWriter::new(file))
    }

    fn backup(&self, name: &str) -> PathBuf {
        self.path.join(format!("{name}.previous"))
    }

    fn publish(&mut self, destinations: [&Path; 4], force: bool) -> HmmerResult<()> {
        if !force {
            check_absent_sidecars(&destinations)?;
        }
        let mut backups = [false; 4];
        let mut installed = 0;
        let result = (|| -> HmmerResult<()> {
            if force {
                // Check all destinations before moving any existing files.
                for (path, name) in destinations.into_iter().zip(SIDECARS) {
                    if let Some(metadata) = sidecar_metadata(path)? {
                        if !metadata.is_file() {
                            return Err(HmmerError::InvalidArg(format!(
                                "pressed destination {} is not a regular file",
                                path.display()
                            )));
                        }
                        fs::set_permissions(self.path.join(name), metadata.permissions())?;
                    }
                }
                for (i, (path, name)) in destinations.into_iter().zip(SIDECARS).enumerate() {
                    match fs::rename(path, self.backup(name)) {
                        Ok(()) => backups[i] = true,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e.into()),
                    }
                }
            }

            // Publish the index last. Without -f, never replace a destination
            // that appeared while this process was building the database.
            for (path, name) in destinations.into_iter().zip(SIDECARS) {
                let staged = self.path.join(name);
                if force {
                    fs::rename(&staged, path)?;
                } else {
                    publish_new_sidecar(&staged, path)?;
                }
                installed += 1;
            }
            Ok(())
        })();

        if let Err(error) = result {
            let mut rollback_error = None;
            for (i, (path, name)) in destinations.into_iter().zip(SIDECARS).enumerate().rev() {
                let restore = if backups[i] {
                    fs::rename(self.backup(name), path)
                } else if i < installed {
                    fs::remove_file(path)
                } else {
                    continue;
                };
                if let Err(restore) = restore {
                    rollback_error.get_or_insert(restore);
                }
            }
            if let Some(restore) = rollback_error {
                self.keep_backups = true;
                return Err(HmmerError::Format(format!(
                    "failed to publish pressed database: {error}; rollback failed: {restore}; staging files retained in {}",
                    self.path.display()
                )));
            }
            return Err(error);
        }
        Ok(())
    }
}

impl Drop for StagedPress {
    fn drop(&mut self) {
        if !self.keep_backups {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn sidecar_metadata(path: &Path) -> HmmerResult<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn sidecar_exists(path: &Path) -> HmmerError {
    HmmerError::Format(format!(
        "{} already exists; delete old hmmpress sidecars or use -f",
        path.display()
    ))
}

fn check_absent_sidecars(destinations: &[&Path]) -> HmmerResult<()> {
    for path in destinations {
        if sidecar_metadata(path)?.is_some() {
            return Err(sidecar_exists(path));
        }
    }
    Ok(())
}

fn publish_new_sidecar(staged: &Path, path: &Path) -> HmmerResult<()> {
    match fs::hard_link(staged, path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(sidecar_exists(path)),
        Err(e) if e.kind() == io::ErrorKind::Unsupported => {
            // Some filesystems lack hard links. Reserve the destination
            // without clobbering, then replace the reservation.
            let reserved = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .map_err(|e| {
                    if e.kind() == io::ErrorKind::AlreadyExists {
                        sidecar_exists(path)
                    } else {
                        e.into()
                    }
                })?;
            drop(reserved);
            if let Err(e) = fs::rename(staged, path) {
                let _ = fs::remove_file(path);
                return Err(e.into());
            }
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

fn press_database(args: &Args) -> Result<PressSummary, PressFailure> {
    use crate::subcmd::HmmOpenError;
    if args.hmmfile.as_os_str() == "-" {
        return Err(PressFailure::Fail(
            "Can't use - for <hmmfile> argument: can't index standard input\n".to_string(),
        ));
    }
    let name = args.hmmfile.display();

    let h3m = ssi::path_with_appended_suffix(&args.hmmfile, ".h3m");
    let h3f = ssi::path_with_appended_suffix(&args.hmmfile, ".h3f");
    let h3p = ssi::path_with_appended_suffix(&args.hmmfile, ".h3p");
    let h3i = ssi::path_with_appended_suffix(&args.hmmfile, ".h3i");

    let destinations = [h3m.as_path(), h3f.as_path(), h3p.as_path(), h3i.as_path()];
    // Lock the input handle used by the reader. Both forms of hmmpress
    // use this same lock, and replacing sidecars leaves it in place.
    // C: p7_hmmfile_OpenNoDB (hmmpress.c:61-66).
    let gzipped = args.hmmfile.extension().is_some_and(|ext| ext == "gz");
    let source = File::open(&args.hmmfile).map_err(|_| {
        PressFailure::Open(HmmOpenError::NotFound(if gzipped {
            format!(".gz file {name} not found or not readable")
        } else {
            format!("HMM file {name} not found (nor an .h3m binary of it)")
        }))
    })?;
    source.lock()?;
    let mut models = hmmfile::HmmReader::new(&source)?;
    models
        .check_format_tag()
        .map_err(|e| PressFailure::Open(HmmOpenError::Format(e)))?;
    // C rejects gzipped input here; Rust presses it (BUGS.md).
    if !args.force {
        check_absent_sidecars(&destinations)?;
    }
    // hmmpress.c:107-110 reports a failure to read the next HMM.
    let read_error = std::cell::RefCell::new(None);
    let models = models.require_uniform_binary_format().map(|model| {
        model.inspect_err(|e| {
            read_error.replace(Some(crate::subcmd::hmm_read_error_message(
                e,
                &args.hmmfile,
            )));
        })
    });
    let directory = args.hmmfile.parent().unwrap_or_else(|| Path::new("."));
    let mut staged = StagedPress::new(directory)?;
    let counts = {
        let mut mfp = staged.create("h3m")?;
        let mut ffp = staged.create("h3f")?;
        let mut pfp = staged.create("h3p")?;
        let mut ifp = staged.create("h3i")?;
        let counts = write_pressed_stream(
            models,
            &mut mfp,
            &mut ffp,
            &mut pfp,
            &mut ifp,
            &args.hmmfile,
        )
        .map_err(|e| match read_error.take() {
            Some(message) => PressFailure::Read(message),
            None => e.into(),
        })?;
        if counts.names == 0 {
            // A file with no models presses into an unusable database.
            return Err(PressFailure::Open(HmmOpenError::Format(
                "File exists, but appears to be empty?".to_string(),
            )));
        }
        for w in [&mut mfp, &mut ffp, &mut pfp, &mut ifp] {
            w.flush()?;
        }
        counts
    };
    staged.publish(destinations, args.force)?;

    Ok(PressSummary {
        nmodels: counts.names,
        nprimary: counts.names,
        nsecondary: counts.accessions,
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
        let mut contents = std::fs::read(src).unwrap();
        contents.extend_from_slice(b"HMMER3/f\nNAME truncated\n");
        std::fs::write(&hmm_path, contents).unwrap();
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

        // The existing sidecar is reported before reading the rest of the
        // database, so conversion never reaches the truncated second model.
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

    #[test]
    fn hmmpress_failed_forced_rebuild_preserves_existing_database() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.hmm");
        let text = include_str!("../../test_data/fn3.hmm");
        fs::write(&model, text).unwrap();
        let mut args = Args {
            force: false,
            hmmfile: model.clone(),
        };
        let summary = press_database(&args).unwrap();
        let files = [summary.h3m, summary.h3f, summary.h3p, summary.h3i];
        let before = files.each_ref().map(|file| fs::read(file).unwrap());
        fs::write(&model, format!("{text}HMMER3/f\nLENG bad\n")).unwrap();
        args.force = true;
        assert!(press_database(&args).is_err());
        assert_eq!(files.each_ref().map(|file| fs::read(file).unwrap()), before);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 5);
    }

    #[test]
    fn rejected_publication_rolls_back_new_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let paths = SIDECARS.map(|name| dir.path().join(name));
        let mut staged = StagedPress::new(dir.path()).unwrap();
        for name in SIDECARS {
            staged.create(name).unwrap().write_all(b"new").unwrap();
        }
        // A non-force publisher hits this existing index after linking the
        // other three files. The links must be removed while it stays intact.
        fs::write(&paths[3], b"existing").unwrap();
        assert!(staged
            .publish(paths.each_ref().map(PathBuf::as_path), false)
            .is_err());
        assert_eq!(fs::read(&paths[3]).unwrap(), b"existing");
        assert!(paths[..3].iter().all(|path| !path.exists()));
    }

    #[test]
    fn forced_publication_rolls_back_overwrites_on_late_failure() {
        let dir = tempfile::tempdir().unwrap();
        let paths = SIDECARS.map(|name| dir.path().join(name));
        let mut staged = StagedPress::new(dir.path()).unwrap();
        for i in [0, 1, 3] {
            fs::write(&paths[i], SIDECARS[i].as_bytes()).unwrap();
            staged
                .create(SIDECARS[i])
                .unwrap()
                .write_all(b"new")
                .unwrap();
        }
        // Missing staged h3p lets publication move the old files aside and
        // install the first two replacements before failing.
        assert!(staged
            .publish(paths.each_ref().map(PathBuf::as_path), true)
            .is_err());
        for i in [0, 1, 3] {
            assert_eq!(fs::read(&paths[i]).unwrap(), SIDECARS[i].as_bytes());
        }
        assert!(!paths[2].exists());
    }

    #[test]
    fn hmmpress_supports_gzipped_sources() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.hmm.gz");
        let mut encoded = flate2::write::GzEncoder::new(
            File::create(&model).unwrap(),
            flate2::Compression::fast(),
        );
        encoded
            .write_all(include_bytes!("../../test_data/fn3.hmm"))
            .unwrap();
        encoded.finish().unwrap();
        let summary = press_database(&Args {
            force: false,
            hmmfile: model.clone(),
        })
        .unwrap();
        let db = hmmer_pure_rs::HmmDatabase::read_pressed(&model).unwrap();
        assert_eq!(db.len(), summary.nmodels);
        assert_eq!(db.hmms().first().unwrap().name, "fn3");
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
