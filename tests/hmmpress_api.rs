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
