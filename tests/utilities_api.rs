//! The hmmfetch, hmmconvert, hmmstat and hmmlogo library functions give what
//! the commands print.

mod common;

use common::{root, run_cli};
use hmmer_pure_rs::hmm_stats::{hmm_stats, logo_data, LogoHeight};
use hmmer_pure_rs::hmmdb::{find_hmm, find_hmms, HmmIndex};
use hmmer_pure_rs::hmmfile::{self, HmmAsciiFormat, HmmOutputFormat};
use hmmer_pure_rs::Hmm;

fn models(tag: &str) -> (Vec<Hmm>, std::path::PathBuf) {
    let path = common::scratch(&format!("utilities_api_{tag}.hmm"));
    let text: String = ["Globin_pfam.hmm", "zf_C2H2_pfam.hmm", "fn3.hmm"]
        .iter()
        .map(|m| {
            let p = if *m == "fn3.hmm" {
                root().join("hmmer/tutorial").join(m)
            } else {
                root().join("test_data").join(m)
            };
            std::fs::read_to_string(p).unwrap()
        })
        .collect();
    std::fs::write(&path, text).unwrap();
    (hmmfile::read_hmm_file_auto(&path).unwrap(), path)
}

fn text(hmms: &[&Hmm], format: HmmOutputFormat) -> Vec<u8> {
    let owned: Vec<Hmm> = hmms.iter().map(|h| (*h).clone()).collect();
    let mut out = Vec::new();
    hmmfile::write_hmms(&mut out, &owned, format).unwrap();
    out
}

#[test]
fn fetch_matches_cli() {
    let (hmms, path) = models("fetch");
    let globin = find_hmm(&hmms, "Globin").unwrap();
    let cli = run_cli("hmmfetch", &[path.as_os_str(), "Globin".as_ref()]);
    assert_eq!(
        cli.into_bytes(),
        text(&[globin], HmmOutputFormat::default())
    );
    // By accession too, and several at once in file order.
    let fn3 = find_hmm(&hmms, "PF00041.13").unwrap();
    assert_eq!(fn3.name, "fn3");
    let found = find_hmms(&hmms, &["fn3", "Globin"]).unwrap();
    assert_eq!(found[0].name, "Globin");
    assert!(find_hmms(&hmms, &["fn3", "fn3"]).is_err());
    let index = HmmIndex::new(&hmms).unwrap();
    assert_eq!(index.get("PF00041.13"), Some(2));
}

#[test]
fn convert_matches_cli() {
    let (hmms, path) = models("convert");
    let all: Vec<&Hmm> = hmms.iter().collect();
    for (flags, format) in [
        (vec!["-2"], HmmOutputFormat::Hmmer2),
        (
            vec!["--outfmt", "3/b"],
            HmmOutputFormat::Ascii(HmmAsciiFormat::Hmmer3b),
        ),
        (vec!["-b"], HmmOutputFormat::Binary(HmmAsciiFormat::Hmmer3f)),
    ] {
        let mut args: Vec<&std::ffi::OsStr> = flags.iter().map(|f| f.as_ref()).collect();
        args.push(path.as_os_str());
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg("hmmconvert")
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(out.stdout, text(&all, format), "{flags:?}");
    }
}

#[test]
fn stats_match_cli() {
    let (hmms, path) = models("stats");
    let cli = run_cli("hmmstat", &[path.as_os_str()]);
    let rows: Vec<&str> = cli.lines().filter(|l| !l.starts_with('#')).collect();
    for (row, hmm) in rows.iter().zip(&hmms) {
        let st = hmm_stats(hmm).unwrap();
        let cols: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(cols[1], hmm.name);
        assert_eq!(cols[5].parse::<usize>().unwrap(), st.m);
        assert_eq!(cols[6], format!("{:.2}", st.relative_entropy));
        assert_eq!(cols[9], format!("{:.2}", st.composition_kl));
    }
}

#[test]
fn logo_matches_cli() {
    let path = root().join("hmmer/tutorial/fn3.hmm");
    let hmm = hmmfile::read_first_hmm_file_auto(&path).unwrap();
    let logo = logo_data(&hmm, LogoHeight::RelentAll).unwrap();
    let cli = run_cli("hmmlogo", &[path.as_os_str()]);
    assert!(cli.starts_with(&format!("max expected height = {:.2}\n", logo.max_height)));
    let first = cli.lines().nth(2).unwrap();
    let expected: String = logo.positions[0]
        .heights
        .iter()
        .map(|h| format!("{h:6.3} "))
        .collect();
    assert_eq!(
        first,
        format!("1: {expected} ({:6.3})", logo.positions[0].relative_entropy)
    );
    assert_eq!(logo.positions.len(), hmm.m);
}
