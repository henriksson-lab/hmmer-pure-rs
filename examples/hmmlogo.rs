//! The library form of `hmmlogo`: letter heights for a sequence logo.
//!
//! ```text
//! cargo run --release --example hmmlogo -- [model.hmm]
//! ```
//!
//! Defaults to the tutorial MADE1 model. Prints, for each position, the
//! tallest letter, the stack height and the occupancy.

use std::path::Path;

use hmmer_pure_rs::errors::HmmerResult;
use hmmer_pure_rs::hmm_stats::{logo_data, LogoHeight};
use hmmer_pure_rs::{hmmfile, Alphabet};

fn main() -> HmmerResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .map_or("hmmer/tutorial/MADE1.hmm", String::as_str);
    let hmm = hmmfile::read_first_hmm_file_auto(Path::new(path))?;
    let abc = Alphabet::new(hmm.abc_type).unwrap();
    let logo = logo_data(&hmm, LogoHeight::RelentAll)?;
    println!("max height {:.2} bits", logo.max_height);
    for (i, pos) in logo.positions.iter().enumerate() {
        let (best, _) = pos
            .heights
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (x, &h)| if h > b.1 { (x, h) } else { b });
        println!(
            "{:4} {} {:6.3} bits  occupancy {:.2}",
            i + 1,
            abc.sym[best] as char,
            pos.relative_entropy,
            pos.occupancy
        );
    }
    Ok(())
}
