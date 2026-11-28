//! The library form of `hmmpress`: prepare an HMM database for scanning.
//!
//! ```text
//! cargo run --release --example hmmpress -- [models.hmm] [output-prefix]
//! ```
//!
//! Defaults to the tutorial Pfam-style models. Presses them in memory, then
//! writes `<prefix>.h3m/.h3f/.h3p/.h3i` (default prefix: a file under the
//! system temporary directory), byte for byte what `hmmpress` writes, and
//! reads the database back from those bytes without touching the files.
//!
//! A pressed database is what `Scanner` (hmmscan) takes; pressing in memory
//! skips the files entirely.

use std::fs::File;
use std::io::{BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::{hmmfile, HmmDatabase};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let hmm_path = args
        .get(1)
        .map_or("hmmer/tutorial/Pkinase.hmm", String::as_str);
    let prefix = args.get(2).map_or_else(
        || std::env::temp_dir().join("hmmpress_example.hmm"),
        PathBuf::from,
    );

    let models = hmmfile::read_hmm_file_auto(Path::new(hmm_path))?;
    let db = HmmDatabase::press(models)?;

    // In memory: any `Write` will do.
    let mut bytes: [Vec<u8>; 4] = Default::default();
    let [m, f, p, i] = &mut bytes;
    let counts = db.write_pressed(m, f, p, i, &prefix)?;

    // To files, as hmmpress names them.
    for (ext, data) in ["h3m", "h3f", "h3p", "h3i"].iter().zip(&bytes) {
        let path = format!("{}.{ext}", prefix.display());
        let mut out = BufWriter::new(File::create(&path)?);
        out.write_all(data)?;
        out.flush()?;
        println!("wrote {path} ({} bytes)", data.len());
    }
    println!(
        "pressed {} models ({} names, {} accessions)",
        db.len(),
        counts.names,
        counts.accessions
    );

    // Back from memory (the .h3i index is only needed for lookups by name).
    let [m, f, p, _] = &bytes;
    let again = HmmDatabase::read_pressed_from(
        &mut Cursor::new(m),
        &mut Cursor::new(f),
        &mut Cursor::new(p),
    )?;
    println!("read back {} models", again.len());
    Ok(())
}
