//! The library form of `hmmconvert`: write models in another format.
//!
//! ```text
//! cargo run --release --example hmmconvert -- [models.hmm] [3/a..3/f | 2 | binary]
//! ```
//!
//! Defaults to the tutorial fn3 model written as HMMER2 text. Binary output
//! goes to `<models>.bin` rather than the terminal.

use std::path::Path;

use hmmer_pure_rs::errors::{HmmerError, HmmerResult};
use hmmer_pure_rs::hmmfile::{self, HmmAsciiFormat, HmmOutputFormat};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or("hmmer/tutorial/fn3.hmm", String::as_str);
    let format = match args.get(2).map_or("2", String::as_str) {
        "2" => HmmOutputFormat::Hmmer2,
        "binary" => HmmOutputFormat::Binary(HmmAsciiFormat::Hmmer3f),
        v => HmmOutputFormat::Ascii(
            HmmAsciiFormat::parse(v)
                .ok_or_else(|| HmmerError::InvalidArg(format!("unknown format {v}")))?,
        ),
    };
    let hmms = hmmfile::read_hmm_file_auto(Path::new(path))?;
    if let HmmOutputFormat::Binary(_) = format {
        let out_path = format!("{path}.bin");
        let mut out = std::io::BufWriter::new(std::fs::File::create(&out_path)?);
        hmmfile::write_hmms(&mut out, &hmms, format)?;
        eprintln!("wrote {out_path}");
    } else {
        hmmfile::write_hmms(&mut std::io::stdout().lock(), &hmms, format)?;
    }
    Ok(())
}
