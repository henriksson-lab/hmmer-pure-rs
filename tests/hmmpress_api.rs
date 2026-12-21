//! `HmmDatabase` writes exactly what `hmmpress` writes, and reads it back.

mod common;

use std::io::Cursor;

use common::{root, run_cli, scratch};
use hmmer_pure_rs::{hmmfile, HmmDatabase};

/// Three Pfam models in one file (one without an accession would be fine too).
fn models_file(tag: &str) -> std::path::PathBuf {
    let path = scratch(&format!("hmmpress_api_{tag}.hmm"));
    let mut text = String::new();
    for name in ["Globin_pfam.hmm", "zf_C2H2_pfam.hmm", "Pkinase_pfam.hmm"] {
        text.push_str(&std::fs::read_to_string(root().join("test_data").join(name)).unwrap());
    }
    std::fs::write(&path, text).unwrap();
    for ext in ["h3m", "h3f", "h3p", "h3i"] {
        let _ = std::fs::remove_file(path.with_extension(format!("hmm.{ext}")));
    }
    path
}

fn press_to_memory(db: &HmmDatabase, hmm_file: &std::path::Path) -> [Vec<u8>; 4] {
    let mut out: [Vec<u8>; 4] = Default::default();
    let [m, f, p, i] = &mut out;
    db.write_pressed(m, f, p, i, hmm_file).unwrap();
    out
}

#[test]
fn in_memory_press_matches_cli_files_and_reads_back() {
    let path = models_file("three");
    run_cli("hmmpress", &[path.as_os_str()]);
    let on_disk = ["h3m", "h3f", "h3p", "h3i"]
        .map(|ext| std::fs::read(format!("{}.{ext}", path.display())).unwrap());

    let db = HmmDatabase::press(hmmfile::read_hmm_file_auto(&path).unwrap()).unwrap();
    assert_eq!(db.len(), 3);
    let in_memory = press_to_memory(&db, &path);
    for (ext, (a, b)) in ["h3m", "h3f", "h3p", "h3i"]
        .iter()
        .zip(on_disk.iter().zip(&in_memory))
    {
        assert!(a == b, ".{ext} differs from hmmpress output");
    }

    // Reading back, from files or from memory, gives the same database.
    let from_files = HmmDatabase::read_pressed(&path).unwrap();
    let [m, f, p, _] = &in_memory;
    let from_bytes = HmmDatabase::read_pressed_from(
        &mut Cursor::new(m),
        &mut Cursor::new(f),
        &mut Cursor::new(p),
    )
    .unwrap();
    assert_eq!(press_to_memory(&from_files, &path), in_memory);
    assert_eq!(press_to_memory(&from_bytes, &path), in_memory);
}

#[test]
fn duplicate_names_and_missing_names_are_errors() {
    let globin = hmmfile::read_hmm_file_auto(&root().join("test_data/Globin_pfam.hmm")).unwrap();
    let twice = vec![globin[0].clone(), globin[0].clone()];
    let err = HmmDatabase::press(twice).unwrap_err().to_string();
    assert!(err.contains("occurs more than once"), "{err}");

    let mut unnamed = globin[0].clone();
    unnamed.name.clear();
    assert!(HmmDatabase::press(vec![unnamed]).is_err());
}

#[test]
fn concurrent_forced_and_normal_presses_leave_one_complete_database() {
    use std::{
        fs,
        process::{Command, Stdio},
    };

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.hmm");
    fs::copy(root().join("hmmer/tutorial/fn3.hmm"), &path).unwrap();
    let start = |force| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hmmer"));
        command.arg("hmmpress");
        if force {
            command.arg("-f");
        }
        command
            .arg(&path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let children = [
        (true, start(true)),
        (false, start(false)),
        (true, start(true)),
    ];
    for (force, child) in children {
        let output = child.wait_with_output().unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        if force {
            assert!(output.status.success(), "{error}");
        } else if !output.status.success() {
            assert!(error.contains("already exists"), "{error}");
        }
    }

    let expected = HmmDatabase::press(hmmfile::read_hmm_file_auto(&path).unwrap()).unwrap();
    let actual = ["h3m", "h3f", "h3p", "h3i"]
        .map(|ext| fs::read(path.with_extension(format!("hmm.{ext}"))).unwrap());
    assert_eq!(actual, press_to_memory(&expected, &path));
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 5);
}

#[test]
fn cli_press_separates_primary_names_and_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("models.hmm");
    let mut first = hmmfile::read_hmm_file_auto(&root().join("test_data/Globin_pfam.hmm"))
        .unwrap()
        .remove(0);
    let mut second = first.clone();
    first.name = "first".into();
    second.name = "second".into();
    second.acc = Some("first".into());

    // The documented public constructor retains its global uniqueness rule.
    let models = [first, second];
    assert!(HmmDatabase::press(models.to_vec()).is_err());
    let mut source = std::fs::File::create(&path).unwrap();
    for model in &models {
        hmmfile::write_hmm(&mut source, model).unwrap();
    }
    drop(source);
    run_cli("hmmpress", &[path.as_os_str()]);
    let fetched = run_cli("hmmfetch", &[path.as_os_str(), "first".as_ref()]);
    let fetched = hmmfile::read_hmms_from_bytes(fetched.as_bytes()).unwrap();
    assert_eq!(fetched[0].name, "first");
    assert_eq!(fetched[0].acc, models[0].acc);
    let db = HmmDatabase::read_pressed(&path).unwrap();
    assert_eq!(db.len(), 2);
    assert_eq!(db.hmms()[1].acc.as_deref(), Some("first"));
}

#[test]
fn pressed_reader_visits_each_model_once_and_rejects_an_extra_model() {
    use std::io::{self, Read, Seek, SeekFrom};
    struct CountReads<R> {
        reader: R,
        bytes: usize,
    }
    impl<R: Read> Read for CountReads<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let count = self.reader.read(buf)?;
            self.bytes += count;
            Ok(count)
        }
    }
    impl<R: Seek> Seek for CountReads<R> {
        fn seek(&mut self, offset: SeekFrom) -> io::Result<u64> {
            self.reader.seek(offset)
        }
    }

    let path = models_file("read_once");
    let db = HmmDatabase::press(hmmfile::read_hmm_file_auto(&path).unwrap()).unwrap();
    let [m, f, p, _] = press_to_memory(&db, &path);
    let mut models = CountReads {
        reader: Cursor::new(&m),
        bytes: 0,
    };
    let hydrated =
        HmmDatabase::read_pressed_from(&mut models, &mut Cursor::new(&f), &mut Cursor::new(&p))
            .unwrap();
    assert_eq!(hydrated.len(), 3);
    assert_eq!(models.bytes, m.len());

    let mut trailing = m.clone();
    hmmer_pure_rs::hmmfile_binary::write_binary_hmm(&mut trailing, &db.hmms()[0]).unwrap();
    let err = HmmDatabase::read_pressed_from(
        &mut Cursor::new(trailing),
        &mut Cursor::new(&f),
        &mut Cursor::new(&p),
    )
    .unwrap_err();
    assert!(err.to_string().contains("additional records"), "{err}");
}
