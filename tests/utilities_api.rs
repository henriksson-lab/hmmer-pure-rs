//! The hmmfetch, hmmconvert, hmmstat and hmmlogo library functions give what
//! the commands print.

mod common;

use std::fs::File;
use std::process::{Command, Stdio};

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
fn indexed_keyfile_writes_models_in_key_order_and_keeps_completed_records_on_error() {
    let dir = tempfile::tempdir().unwrap();
    let (hmms, _) = models("indexed_keyfile");
    let keys_path = dir.path().join("keys");
    let output_path = dir.path().join("fetched.hmm");
    for format in [
        HmmOutputFormat::default(),
        HmmOutputFormat::Binary(HmmAsciiFormat::Hmmer3f),
    ] {
        let path = dir.path().join("indexed.hmm");
        let ssi_path = path.with_extension("hmm.ssi");
        hmmfile::write_hmms(&mut File::create(&path).unwrap(), &hmms, format).unwrap();
        run_cli("hmmfetch", &["--index".as_ref(), path.as_os_str()]);
        let first = text(&[&hmms[2]], HmmOutputFormat::default());
        let both = text(&[&hmms[2], &hmms[0]], HmmOutputFormat::default());
        for (contents, expected, success, error) in [
            ("# key list\nPF00041.13\nGlobin\n", &both, true, ""),
            ("PF00041.13\nPF00041.13\n", &first, false, "more than once"),
            ("PF00041.13\nmissing\n", &first, false, "not found"),
        ] {
            std::fs::write(&keys_path, contents).unwrap();
            let args = [
                "-f".as_ref(),
                "-o".as_ref(),
                output_path.as_os_str(),
                path.as_os_str(),
                keys_path.as_os_str(),
            ];
            let output = Command::new(env!("CARGO_BIN_EXE_hmmer"))
                .arg("hmmfetch")
                .args(args)
                .output()
                .unwrap();
            assert_eq!(output.status.success(), success, "{:?}", output.stderr);
            assert!(String::from_utf8_lossy(&output.stderr).contains(error));
            assert_eq!(&std::fs::read(&output_path).unwrap(), expected);
            let c = root().join("hmmer/src/hmmfetch");
            if c.is_file() {
                let output = Command::new(c).args(args).output().unwrap();
                assert_eq!(output.status.success(), success, "{:?}", output.stderr);
                assert_eq!(&std::fs::read(&output_path).unwrap(), expected);
            }
        }
        std::fs::remove_file(ssi_path).unwrap();
    }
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
fn legacy_hmmer3_conversion_restores_consensus() {
    let dir = tempfile::tempdir().unwrap();
    let mut model = hmmfile::read_hmm_file_auto(&root().join("hmmer/tutorial/fn3.hmm"))
        .unwrap()
        .remove(0);
    let abc = hmmer_pure_rs::alphabet::Alphabet::new(model.abc_type).unwrap();
    hmmer_pure_rs::hmm::set_consensus(&mut model, &abc, None);
    let expected = model.consensus.take().unwrap();
    model.flags &= !hmmer_pure_rs::hmm::P7H_CONS;
    for version in [
        HmmAsciiFormat::Hmmer3a,
        HmmAsciiFormat::Hmmer3b,
        HmmAsciiFormat::Hmmer3c,
        HmmAsciiFormat::Hmmer3d,
    ] {
        for format in [
            HmmOutputFormat::Ascii(version),
            HmmOutputFormat::Binary(version),
        ] {
            let path = dir.path().join("legacy.hmm");
            std::fs::write(&path, text(&[&model], format)).unwrap();
            let restored = hmmfile::read_hmm_file_auto(&path).unwrap().remove(0);
            assert_ne!(restored.flags & hmmer_pure_rs::hmm::P7H_CONS, 0);
            let consensus = restored.consensus.unwrap();
            assert_eq!(consensus[..=model.m], expected[..=model.m], "{format:?}");
            let c = root().join("hmmer/src/hmmconvert");
            if c.is_file() {
                let reference = Command::new(c).arg("-b").arg(&path).output().unwrap();
                assert!(reference.status.success(), "{:?}", reference.stderr);
                let rust = Command::new(env!("CARGO_BIN_EXE_hmmer"))
                    .args(["hmmconvert", "-b"])
                    .arg(&path)
                    .output()
                    .unwrap();
                assert!(rust.status.success(), "{:?}", rust.stderr);
                assert!(rust.stdout == reference.stdout, "{format:?}");
            }
        }
    }
}

#[test]
fn convert_and_index_legacy_hmmer2_models() {
    let dir = tempfile::tempdir().unwrap();
    let fixtures =
        std::fs::read_to_string(root().join("hmmer/testsuite/i15-hmmconvert.pl")).unwrap();
    let mut count = 0;
    for (record, name) in fixtures.split("\nHMMER2.0").skip(1).zip(["ecori", "test"]) {
        let (record, _) = record.split_once("\nEOF\n").unwrap();
        let path = dir.path().join(format!("{name}.hmm"));
        let legacy = format!("HMMER2.0{record}\n");
        std::fs::write(&path, &legacy).unwrap();

        let model = hmmfile::read_hmm_file_auto(&path).unwrap();
        assert_eq!(model.len(), 1);
        assert_eq!(model[0].name, name);
        let converted = run_cli("hmmconvert", &[path.as_os_str()]);
        let c = root().join("hmmer/src/hmmconvert");
        if c.is_file() {
            let reference = Command::new(c).arg(&path).output().unwrap();
            assert!(reference.status.success(), "{:?}", reference.stderr);
            assert_eq!(converted.as_bytes(), reference.stdout);
        }

        run_cli("hmmfetch", &["--index".as_ref(), path.as_os_str()]);
        let indexed = run_cli("hmmfetch", &[path.as_os_str(), name.as_ref()]);
        assert_eq!(indexed, converted);
        count += 1;
    }
    assert_eq!(count, 2);
}

#[test]
fn cli_ascii_index_matches_c_offsets_and_rejects_junk_between_records() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("models.hmm");
    let sidecar = path.with_extension("hmm.ssi");
    let first = include_str!("../test_data/Globin_pfam.hmm");
    let second = include_str!("../test_data/zf_C2H2_pfam.hmm");
    let prefix = "# Start of database\n\n";
    let separator = "\n# Next record\n";
    std::fs::write(&path, format!("{prefix}{first}{separator}{second}")).unwrap();
    run_cli("hmmfetch", &["--index".as_ref(), path.as_os_str()]);
    let index = hmmer_pure_rs::ssi::read_hmm_ssi(&path).unwrap().unwrap();
    assert_eq!(index.lookup("Globin"), Some(0));
    assert_eq!(
        index.lookup("zf-C2H2"),
        Some((prefix.len() + first.len()) as u64)
    );
    let indexed = run_cli("hmmfetch", &[path.as_os_str(), "zf-C2H2".as_ref()]);
    assert!(indexed.contains("NAME  zf-C2H2"));
    let c = root().join("hmmer/src/hmmfetch");
    let index_bytes = std::fs::read(&sidecar).unwrap();
    std::fs::remove_file(&sidecar).unwrap();
    if c.is_file() {
        let reference = Command::new(c).arg("--index").arg(&path).output().unwrap();
        assert!(reference.status.success(), "{:?}", reference.stderr);
        assert_eq!(std::fs::read(&sidecar).unwrap(), index_bytes);
        std::fs::remove_file(&sidecar).unwrap();
    }

    for malformed in [format!("{first}\ninvalid record\n{second}"), prefix.into()] {
        std::fs::write(&path, malformed).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .args(["hmmfetch", "--index"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(!sidecar.exists());
    }
}

#[test]
fn cli_fetch_and_index_reject_mixed_save_versions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.hmm");
    let (models, _) = models("mixed_version");
    for (old, new) in [
        (
            HmmOutputFormat::Ascii(HmmAsciiFormat::Hmmer3e),
            HmmOutputFormat::Ascii(HmmAsciiFormat::Hmmer3f),
        ),
        (
            HmmOutputFormat::Binary(HmmAsciiFormat::Hmmer3e),
            HmmOutputFormat::Binary(HmmAsciiFormat::Hmmer3f),
        ),
    ] {
        let records = [text(&[&models[0]], old), text(&[&models[1]], new)].concat();
        std::fs::write(&path, records).unwrap();
        let cli = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .args(["hmmfetch", "--index"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(!cli.status.success());
        assert!(String::from_utf8_lossy(&cli.stderr).contains("bad file format in HMM file"));
        let early = run_cli("hmmfetch", &[path.as_os_str(), models[0].name.as_ref()]);
        assert!(early.contains("NAME  Globin"));
        let late = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg("hmmfetch")
            .arg(&path)
            .arg(&models[1].name)
            .output()
            .unwrap();
        assert!(!late.status.success());
        assert!(String::from_utf8_lossy(&late.stderr).contains("mixed"));
        // The library index supports record-by-record lookup across versions.
        let index = hmmer_pure_rs::ssi::Index::build_from_hmm_file(&path).unwrap();
        assert_eq!(index.len(), 2);
    }
}

#[test]
fn convert_writes_completed_records_before_a_later_parse_error() {
    let path = common::scratch("utilities_api_convert_truncated.hmm");
    let source = include_str!("../test_data/Globin_pfam.hmm");
    let model = hmmfile::read_hmms_from_bytes(source.as_bytes()).unwrap();
    std::fs::write(&path, format!("{source}\nHMMER3/f\nNAME truncated\n")).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .arg("hmmconvert")
        .arg(path)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(out.stdout, text(&[&model[0]], HmmOutputFormat::default()));
}

#[test]
fn utilities_prefer_pressed_models_even_if_the_source_is_stale_or_absent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("models.hmm");
    let original = include_bytes!("../test_data/Globin_pfam.hmm");
    let other = include_bytes!("../test_data/zf_C2H2_pfam.hmm");
    let model = hmmfile::read_hmms_from_bytes(original).unwrap().remove(0);
    let other_model = hmmfile::read_hmms_from_bytes(other).unwrap().remove(0);
    std::fs::write(&path, [original.as_slice(), other].concat()).unwrap();
    run_cli("hmmpress", &[path.as_os_str()]);
    std::fs::write(&path, other).unwrap();
    let keys = dir.path().join("keys");
    std::fs::write(&keys, "zf-C2H2\nPF00042.29\n").unwrap();

    for remove_source in [false, true] {
        if remove_source {
            std::fs::remove_file(&path).unwrap();
        }
        let stats = run_cli("hmmstat", &[path.as_os_str()]);
        let row = stats.lines().find(|line| !line.starts_with('#')).unwrap();
        assert_eq!(row.split_ascii_whitespace().nth(1), Some("Globin"));
        let converted = run_cli("hmmconvert", &[path.as_os_str()]);
        assert_eq!(
            converted.as_bytes(),
            text(&[&model, &other_model], HmmOutputFormat::default())
        );
        let fetched = run_cli("hmmfetch", &[path.as_os_str(), "Globin".as_ref()]);
        assert_eq!(
            fetched.as_bytes(),
            text(&[&model], HmmOutputFormat::default())
        );
        let fetched = run_cli(
            "hmmfetch",
            &["-f".as_ref(), path.as_os_str(), keys.as_os_str()],
        );
        assert_eq!(
            fetched.as_bytes(),
            text(&[&other_model, &model], HmmOutputFormat::default())
        );
    }
}

#[test]
fn only_consumers_of_later_models_report_a_truncated_binary_record() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("partial.hmm");
    let model = hmmfile::read_hmms_from_bytes(include_bytes!("../test_data/Globin_pfam.hmm"))
        .unwrap()
        .remove(0);
    let binary = text(&[&model], HmmOutputFormat::Binary(HmmAsciiFormat::Hmmer3f));
    std::fs::write(&input, [binary.as_slice(), &binary[..100]].concat()).unwrap();
    assert!(hmmfile::read_first_hmm_file_auto(&input).is_err());

    let logo = run_cli("hmmlogo", &[input.as_os_str()]);
    assert!(logo.contains("Residue heights"));

    let fetched = Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .args(["hmmfetch", "-", "Globin"])
        .stdin(Stdio::from(File::open(&input).unwrap()))
        .output()
        .unwrap();
    assert!(fetched.status.success());
    assert_eq!(fetched.stdout, text(&[&model], HmmOutputFormat::default()));

    for (command, flags) in [("hmmstat", &[][..]), ("hmmemit", &["-c"][..])] {
        let result = Command::new(env!("CARGO_BIN_EXE_hmmer"))
            .arg(command)
            .args(flags)
            .arg(&input)
            .output()
            .unwrap();
        assert!(!result.status.success());
        let stdout = std::str::from_utf8(&result.stdout).unwrap();
        assert!(stdout.contains("Globin"), "{stdout}");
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
fn stats_report_undefined_c_position_entropy_for_unobserved_transitions() {
    use hmmer_pure_rs::hmm::{DD, DM};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse.hmm");
    let mut hmm =
        hmmfile::read_first_hmm_file_auto(&root().join("hmmer/tutorial/fn3.hmm")).unwrap();
    hmm.t[1][DM] = 0.0;
    hmm.t[1][DD] = 1.0;
    assert!(hmm_stats(&hmm)
        .unwrap()
        .position_relative_entropy
        .is_finite());
    hmmfile::write_hmm(&mut File::create(&path).unwrap(), &hmm).unwrap();
    let report = run_cli("hmmstat", &[path.as_os_str()]);
    let row = report.lines().find(|line| !line.starts_with('#')).unwrap();
    assert_eq!(row.split_ascii_whitespace().nth(8), Some("-nan"));

    let c = root().join("hmmer/src/hmmstat");
    if c.is_file() {
        let output = Command::new(c).arg(path).output().unwrap();
        assert!(output.status.success());
        let report = String::from_utf8(output.stdout).unwrap();
        assert_eq!(
            report.lines().find(|line| !line.starts_with('#')),
            Some(row)
        );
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
