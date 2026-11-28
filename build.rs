//! Build-time generated tables.
//!
//! `logsum_table.rs`: the `p7_flogsum()` lookup table (C `p7_FLogsumInit`,
//! hmmer/src/logsum.c). Generating it at build time makes it a plain
//! read-only static: no initialisation call, no per-lookup check, no unsafe.
//! The values use the same f64 `exp`/`ln` as `util::cmath::{c_exp_f64,
//! c_log_f64}`; a unit test in `logsum.rs` verifies every entry.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const LOGSUM_SCALE: f32 = 1000.0;
const LOGSUM_TBL: usize = 16000;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let mut out = String::with_capacity(LOGSUM_TBL * 24);
    out.push_str("[\n");
    for i in 0..LOGSUM_TBL {
        let v = (1.0_f64 + (-(i as f64) / LOGSUM_SCALE as f64).exp()).ln() as f32;
        let _ = writeln!(out, "    f32::from_bits(0x{:08x}),", v.to_bits());
    }
    out.push_str("]\n");

    let dir = env::var("OUT_DIR").expect("cargo sets OUT_DIR for build scripts");
    fs::write(Path::new(&dir).join("logsum_table.rs"), out)
        .expect("write logsum_table.rs to OUT_DIR");
}
