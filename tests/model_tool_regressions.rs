//! Regressions for alimask/hmmbuild behaviour that once differed from C
//! HMMER 3.4. Expected texts were taken from the C programs; when the C
//! binaries are built in `hmmer/src`, the tests also compare against them.

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::root;

fn rust(cmd: &str, args: &[&str], dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_hmmer"))
        .current_dir(dir)
        .arg(cmd)
        .args(args)
        .output()
        .unwrap()
}

/// The C program, when it has been built.
fn c_prog(name: &str) -> Option<PathBuf> {
    let p = root().join("hmmer/src").join(name);
    p.is_file().then_some(p)
}

fn c(name: &str, args: &[&str], dir: &Path) -> Option<Output> {
    let prog = c_prog(name)?;
    Some(
        Command::new(prog)
            .current_dir(dir)
            .args(args)
            .output()
            .unwrap(),
    )
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

/// Drop the lines that legitimately differ between runs (DATE, timings).
fn stable(text: &str) -> String {
    text.lines()
        .filter(|l| !l.starts_with("DATE") && !l.starts_with("# CPU time"))
        .map(|l| format!("{l}\n"))
        .collect()
}

fn write(dir: &Path, name: &str, text: &str) {
    std::fs::write(dir.join(name), text).unwrap();
}

fn read(dir: &Path, name: &str) -> String {
    std::fs::read_to_string(dir.join(name)).unwrap()
}

const T1: &str = "# STOCKHOLM 1.0\ns1 -AcDXaNHY\ns2 SA-DXsKQH\ns3 TAcDXtNQH\n//\n";

/// Without `#=GC RF`, A2M output takes consensus columns from the first
/// sequence's residues (esl_msafile_a2m.c), instead of failing.
#[test]
fn alimask_a2m_output_without_rf_uses_first_sequence() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "t1.sto", T1);
    let args = [
        "--amino",
        "--alirange",
        "2-3",
        "--outformat",
        "a2m",
        "t1.sto",
    ];
    let run = rust("alimask", &[&args[..], &["r.a2m"]].concat(), dir.path());
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let got = read(dir.path(), "r.a2m");
    assert_eq!(got, ">s1\nACDXANHY\n>s2\nsA-DXSKQH\n>s3\ntACDXTNQH\n");
    if let Some(c_run) = c("alimask", &[&args[..], &["c.a2m"]].concat(), dir.path()) {
        assert!(c_run.status.success());
        assert_eq!(got, read(dir.path(), "c.a2m"));
    }
}

/// alimask reads digitally, so CLUSTAL output uses Easel's digital consensus
/// line: `:`/`.` for related protein residues, and degenerate residues (X)
/// never count as conserved.
#[test]
fn alimask_clustal_uses_digital_consensus_line() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "t1.sto", T1);
    for (format, header) in [
        ("clustal", "CLUSTAL 2.1 multiple sequence alignment\n"),
        ("clustallike", "EASEL (0.49) multiple sequence alignment\n"),
    ] {
        let args = [
            "--amino",
            "--alirange",
            "2-3",
            "--outformat",
            format,
            "t1.sto",
        ];
        let run = rust("alimask", &[&args[..], &["r.aln"]].concat(), dir.path());
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let got = read(dir.path(), "r.aln");
        assert_eq!(
            got,
            format!("{header}\ns1 -ACDXANHY\ns2 SA-DXSKQH\ns3 TACDXTNQH\n    * * ::::\n"),
            "{format}"
        );
        if let Some(c_run) = c("alimask", &[&args[..], &["c.aln"]].concat(), dir.path()) {
            assert!(c_run.status.success());
            assert_eq!(got, read(dir.path(), "c.aln"), "{format}");
        }
    }
}

/// The library's digital writer gives the same consensus line; the text-mode
/// writer (used where C writes a text-mode MSA, e.g. hmmalign) keeps Easel's
/// text consensus (only `*`, and X counts as a symbol).
#[test]
fn write_msa_digital_and_text_clustal_consensus() {
    use hmmer_pure_rs::msa::{write_msa, write_msa_digital, Msa, MsaFormat};
    use hmmer_pure_rs::Alphabet;
    let msa = Msa::from_rows(
        "t",
        [
            ("s1", "-ACDXANHY"),
            ("s2", "SA-DXSKQH"),
            ("s3", "TACDXTNQH"),
        ],
    )
    .unwrap();
    let mut digital = Vec::new();
    write_msa_digital(&mut digital, &msa, MsaFormat::Clustal, &Alphabet::amino()).unwrap();
    assert!(String::from_utf8(digital)
        .unwrap()
        .ends_with("\n    * * ::::\n"));
    let mut text = Vec::new();
    write_msa(&mut text, &msa, MsaFormat::Clustal, true).unwrap();
    assert!(String::from_utf8(text)
        .unwrap()
        .ends_with("\n    * **    \n"));
}

/// C validates every range before printing any of the --model2ali or
/// --ali2model map, and reports the largest range end.
#[test]
fn alimask_map_modes_validate_all_ranges_before_output() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "t1.sto", T1);
    for (mode, ranges, msg) in [
        (
            "--model2ali",
            "1-2,3-50,1-20",
            "Maximum mask range 50 exceeds computed model length 9\n",
        ),
        (
            "--ali2model",
            "1-2,3-50,1-20",
            "Maximum mask range 50 exceeds alignment length 9\n",
        ),
        (
            "--ali2model",
            "1-2,0-3",
            "Mask ranges can not start before position 1; start 0 is invalid\n",
        ),
    ] {
        let args = ["--amino", mode, ranges, "t1.sto"];
        let run = rust("alimask", &args, dir.path());
        assert_eq!(run.status.code(), Some(1), "{mode} {ranges}");
        let out = stdout(&run);
        assert!(!out.contains("coordinates"), "{mode} {ranges}: {out}");
        assert_eq!(String::from_utf8_lossy(&run.stderr), msg, "{mode} {ranges}");
        if let Some(c_run) = c("alimask", &args, dir.path()) {
            assert_eq!(c_run.status.code(), Some(1));
            assert_eq!(stdout(&c_run), out, "{mode} {ranges}");
            assert_eq!(c_run.stderr, run.stderr, "{mode} {ranges}");
        }
    }
}

/// hmmbuild accepts --mx/--mxfile without --singlemx: the model is the
/// default build, and the header echoes the matrix.
#[test]
fn hmmbuild_mx_without_singlemx_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let sto = root().join("hmmer/tutorial/globins4.sto");
    let sto = sto.to_str().unwrap();
    let base = rust("hmmbuild", &["base.hmm", sto], dir.path());
    assert!(base.status.success());
    let mxfile = root().join("hmmer/easel/formats/BLOSUM62");
    let mxfile = mxfile.to_str().unwrap();
    for (opt, value, line) in [
        (
            "--mx",
            "BLOSUM45",
            "# subst score matrix (built-in):    BLOSUM45\n".to_string(),
        ),
        (
            "--mxfile",
            mxfile,
            format!("# subst score matrix (file):        {mxfile}\n"),
        ),
    ] {
        let run = rust("hmmbuild", &[opt, value, "mx.hmm", sto], dir.path());
        assert!(
            run.status.success(),
            "{opt}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(stdout(&run).contains(&line), "{opt}: {}", stdout(&run));
        assert_eq!(
            stable(&read(dir.path(), "mx.hmm")),
            stable(&read(dir.path(), "base.hmm")),
            "{opt}"
        );
    }
}

/// The hmmbuild header lines mirror C's output_header(): order, wording, and
/// esl_opt_IsUsed() (given with a value whose text differs from the default).
#[test]
fn hmmbuild_header_matches_c_output_header() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        root().join("hmmer/tutorial/globins4.sto"),
        dir.path().join("globins4.sto"),
    )
    .unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["--fragthresh", "0.3"], "# seq called frag if L <= x*alen:   0.300\n"),
        (&["--fragthresh", "0.5"], ""),
        (&["--plaplace"], "# prior scheme:                     Laplace +1\n"),
        (&["--wgiven"], ""),
        (&["--wpb", "--eent", "--fast"], ""),
        (&["--wblosum"], "# relative weighting scheme:        BLOSUM filter\n"),
        (&["--eclust"], "# effective seq number scheme:      single linkage clusters\n"),
        (&["--singlemx"], "# use score matrix for 1-seq MSAs:  on\n"),
        (&["--mx", "BLOSUM62"], ""),
        (&["--w_beta", "1e-5"], "# window length tail mass:          1e-05 bits\n"),
        (&["--esigma", "45"], "# entropy target sigma parameter:   45.000000 bits\n"),
        (&["--esigma", "45.0"], ""),
        (
            &["--seed", "0"],
            "# random number seed:               one-time arbitrary\n# random number seed set to:        0\n",
        ),
        (
            &[
                "--seed", "3", "--cpu", "1", "--maxinsertlen", "20", "--mx", "PAM30",
                "--pextend", "0.3", "--popen", "0.1", "--singlemx", "--EmL", "50", "--plaplace",
                "--eid", "0.4", "--esigma", "30", "--ere", "0.6", "--eclust", "--wid", "0.5",
                "--wblosum",
            ],
            "# relative weighting scheme:        BLOSUM filter\n\
             # frac id cutoff for BLOSUM wgts:   0.500000\n\
             # effective seq number scheme:      single linkage clusters\n\
             # minimum rel entropy target:       0.600000 bits\n\
             # entropy target sigma parameter:   30.000000 bits\n\
             # frac id cutoff for --eclust:      0.400000\n\
             # prior scheme:                     Laplace +1\n\
             # seq length for MSV Gumbel mu fit: 50\n\
             # use score matrix for 1-seq MSAs:  on\n\
             # gap open probability:             0.100000\n\
             # gap extend probability:           0.300000\n\
             # subst score matrix (built-in):    PAM30\n\
             # max insert length:                20\n\
             # number of worker threads:         1\n\
             # random number seed set to:        3\n",
        ),
    ];
    for (opts, expected) in cases {
        let args: Vec<&str> = opts
            .iter()
            .copied()
            .chain(["out.hmm", "globins4.sto"])
            .collect();
        let run = rust("hmmbuild", &args, dir.path());
        assert!(
            run.status.success(),
            "{opts:?}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let out = stdout(&run);
        let start = out.find("# output HMM file:").unwrap();
        let body = &out[start..];
        let body = &body[body.find('\n').unwrap() + 1..];
        let end = body.find("# - - - -").unwrap();
        assert_eq!(&body[..end], *expected, "{opts:?}");
        if let Some(c_run) = c("hmmbuild", &args, dir.path()) {
            let c_out = stdout(&c_run);
            let header = |s: &str| s[..s.find("# idx").unwrap()].to_string();
            assert_eq!(header(&out), header(&c_out), "{opts:?}");
        }
    }
}

/// An A2M alignment with no consensus (upper-case or '-') columns is read as
/// all insert columns, as Easel does, and hmmbuild builds from it.
#[test]
fn a2m_without_consensus_columns_builds_like_c() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "lc.a2m", ">s1\nacdef\n>s2\nacdef\n");
    let args = ["--amino", "--informat", "a2m", "out.hmm", "lc.a2m"];
    let run = rust("hmmbuild", &args, dir.path());
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let model = read(dir.path(), "out.hmm");
    assert!(model.contains("\nLENG  5\n"), "{model}");
    assert!(model.contains("\nRF    yes\n"), "{model}");
    if let Some(c_run) = c(
        "hmmbuild",
        &[&args[..3], &["c.hmm", "lc.a2m"]].concat(),
        dir.path(),
    ) {
        assert!(c_run.status.success());
        assert_eq!(stable(&model), stable(&read(dir.path(), "c.hmm")));
    }
}
