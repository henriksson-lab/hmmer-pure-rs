//! The `hmmer` binary on bad input: malformed files, failed writes and
//! hostile hmmpgmd peers. Each case must end in an error message and C's exit
//! status (or, for the daemon, an error reply), never a panic.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

fn assert_no_panic(stderr: &[u8], what: &str) {
    let stderr = String::from_utf8_lossy(stderr);
    assert!(!stderr.contains("panicked"), "{what} panicked: {stderr}");
}

/// A free port in hmmpgmd's accepted range (49151 < n < 65536).
fn free_hmmpgmd_port() -> u16 {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    const LO: u16 = 52000;
    const SPAN: usize = 13000;
    let offset = std::process::id() as usize % SPAN;
    for _ in 0..SPAN {
        let idx = (offset + NEXT.fetch_add(2, Ordering::Relaxed)) % SPAN;
        let port = LO + idx as u16;
        let free = |p: u16| TcpListener::bind(("0.0.0.0", p)).is_ok();
        if free(port) && free(port + 1) {
            return port;
        }
    }
    panic!("no free hmmpgmd port pair");
}

struct Daemon {
    child: Child,
    cport: u16,
    wport: u16,
}

impl Daemon {
    fn start(db_flag: &str, db: &str) -> Self {
        let cport = free_hmmpgmd_port();
        let wport = cport + 1;
        let child = Command::new(hmmer())
            .args([
                "pgmd",
                "--master",
                db_flag,
                db,
                "--cport",
                &cport.to_string(),
                "--wport",
                &wport.to_string(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let daemon = Daemon {
            child,
            cport,
            wport,
        };
        daemon.connect().unwrap();
        daemon
    }

    fn connect(&self) -> std::io::Result<TcpStream> {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match TcpStream::connect(("127.0.0.1", self.cport)) {
                Ok(stream) => {
                    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
                    return Ok(stream);
                }
                Err(e) if Instant::now() >= deadline => return Err(e),
                Err(_) => std::thread::sleep(Duration::from_millis(50)),
            }
        }
    }

    /// Send one request; the reply's status code and body.
    fn request(&self, request: &[u8]) -> (u32, Vec<u8>) {
        let mut stream = self.connect().unwrap();
        stream.write_all(request).unwrap();
        // Every request ends in `//`, so the write side stays open: like C,
        // the master drops a queued search once the client's socket reads EOF.
        let mut header = [0u8; 12];
        stream
            .read_exact(&mut header)
            .unwrap_or_else(|e| panic!("no reply to {:?}: {e}", String::from_utf8_lossy(request)));
        let code = u32::from_be_bytes(header[0..4].try_into().unwrap());
        let size = u64::from_be_bytes(header[4..12].try_into().unwrap());
        let mut body = vec![0u8; size as usize];
        stream.read_exact(&mut body).unwrap();
        (code, body)
    }

    fn assert_alive(&mut self) {
        assert!(self.child.try_wait().unwrap().is_none(), "hmmpgmd exited");
    }

    fn finish(mut self) {
        self.assert_alive();
        let _ = self.child.kill();
        let output = self.child.wait_with_output().unwrap();
        assert_no_panic(&output.stderr, "hmmpgmd");
    }
}

/// `hmmer/testsuite/20aa-alitest.fa` in the hmmpgmd database format
/// (cachedb.c): a `#<residues> <seqs> <dbs> <count> <K> <id>` line, and a
/// database-membership key opening each description.
fn pgmd_seqdb(dir: &tempfile::TempDir) -> String {
    let fasta = std::fs::read_to_string("hmmer/testsuite/20aa-alitest.fa").unwrap();
    let mut body = String::new();
    let (mut nseq, mut nres) = (0usize, 0usize);
    for line in fasta.lines() {
        if line.starts_with('>') {
            nseq += 1;
            body.push_str(&format!("{line} 1\n"));
        } else {
            nres += line.trim().len();
            body.push_str(line);
            body.push('\n');
        }
    }
    let path = dir.path().join("20aa-alitest.pgmd.fa");
    std::fs::write(&path, format!("#{nres} {nseq} 1 {nseq} {nseq} t\n{body}")).unwrap();
    path.to_str().unwrap().to_string()
}

#[test]
fn hmmpgmd_answers_malformed_client_requests_with_errors() {
    let dir = tempfile::tempdir().unwrap();
    let mut daemon = Daemon::start("--seqdb", &pgmd_seqdb(&dir));
    let good = b"@--seqdb 1\n>q\nACDEFGHIKLMNPQRSTVWY\n//\n";

    for (request, message) in [
        (
            &b"@--seqdb 1\n>q\nAC1D#E\n//\n"[..],
            "Error parsing FASTA sequence",
        ),
        (
            b"@--seqdb 1\n>q\nAC--DE\n//\n",
            "Error parsing FASTA sequence",
        ),
        (
            b"@--seqdb 1\n>q\nAC\xff\xfeDE\n//\n",
            "Error parsing FASTA sequence",
        ),
        (b"@--seqdb 1\n>q\n//\n", "Error zero length FASTA sequence"),
        (
            b"@--seqdb 2\n>q\nACDEFG\n//\n",
            "Specified sequence database has not been loaded into the daemon.",
        ),
        (
            b"@--seqdb abc\n>q\nACDEFG\n//\n",
            "Failed to parse options string: Option --seqdb takes integer arg; got abc",
        ),
        (
            b"@--seqdb 0\n>q\nACDEFG\n//\n",
            "Failed to parse options string: option --seqdb takes integer arg in range n>0; got 0",
        ),
        (
            b"@--seqdb 1 -E abc\n>q\nACDEFG\n//\n",
            "Failed to parse options string: Option -E takes real-valued arg; got abc on cmdline",
        ),
        (
            b"@--seqdb 1 -E -5\n>q\nACDEFG\n//\n",
            "Failed to parse options string: Option -E takes real-valued arg in range x>0; got -5 on cmdline",
        ),
        (b"@--seqdb 1\nHMM\n//\n", "Error reading query hmm"),
        (
            b"@--seqdb 1\nfoo\n//\n",
            "Unknown query sequence/hmm format",
        ),
    ] {
        let (code, body) = daemon.request(request);
        let body = String::from_utf8_lossy(&body);
        assert_ne!(
            code,
            0,
            "{:?} was accepted",
            String::from_utf8_lossy(request)
        );
        assert!(
            body.contains(message),
            "{:?}: expected {message:?}, got {body:?}",
            String::from_utf8_lossy(request)
        );
        daemon.assert_alive();
    }

    // A client that disconnects in the middle of a request.
    let mut stream = daemon.connect().unwrap();
    stream.write_all(b"@--seqdb 1\n>q\nACD").unwrap();
    drop(stream);

    let (code, _) = daemon.request(good);
    assert_eq!(code, 0);
    daemon.finish();
}

#[test]
fn hmmpgmd_drops_a_worker_that_sends_garbage() {
    let dir = tempfile::tempdir().unwrap();
    let daemon = Daemon::start("--seqdb", &pgmd_seqdb(&dir));
    let good = b"@--seqdb 1\n>q\nACDEFGHIKLMNPQRSTVWY\n//\n";
    let (code, expected) = daemon.request(good);
    assert_eq!(code, 0);

    // Each fake worker accepts INIT, then answers the search with a bad reply.
    let replies: Vec<Vec<u8>> = vec![
        // A payload size far beyond the limit.
        [0u32.to_be_bytes().as_slice(), &(1u64 << 40).to_be_bytes()].concat(),
        // A short payload, then the connection closes.
        [
            0u32.to_be_bytes().as_slice(),
            &5000u64.to_be_bytes(),
            &[b'x'; 100],
        ]
        .concat(),
        // A complete payload of garbage.
        [
            0u32.to_be_bytes().as_slice(),
            &300u64.to_be_bytes(),
            &[0xffu8; 300],
        ]
        .concat(),
    ];
    for reply in replies {
        let mut worker = TcpStream::connect(("127.0.0.1", daemon.wport)).unwrap();
        worker
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let mut header = [0u8; 12];
        worker.read_exact(&mut header).unwrap();
        let len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
        let mut init = vec![0u8; len];
        worker.read_exact(&mut init).unwrap();
        let mut response = Vec::new();
        response.extend_from_slice(&96u32.to_ne_bytes());
        response.extend_from_slice(&10003u32.to_ne_bytes());
        response.extend_from_slice(&0u32.to_ne_bytes());
        response.extend_from_slice(&[0u8; 96]);
        worker.write_all(&response).unwrap();
        // Let the master add the worker to its pool.
        std::thread::sleep(Duration::from_millis(500));

        let fake = std::thread::spawn(move || {
            let mut header = [0u8; 12];
            if worker.read_exact(&mut header).is_ok() {
                let len = u32::from_ne_bytes(header[0..4].try_into().unwrap()) as usize;
                let mut body = vec![0u8; len];
                let _ = worker.read_exact(&mut body);
                let _ = worker.write_all(&reply);
            }
        });
        // The master drops the worker and searches by itself.
        let (code, payload) = daemon.request(good);
        assert_eq!(code, 0);
        // The first 24 bytes are the search's timings.
        assert_eq!(payload[24..], expected[24..]);
        fake.join().unwrap();
    }
    daemon.finish();
}

/// C phmmer.c:531 and jackhmmer.c:582 skip zero-length query sequences.
#[test]
fn sequence_searches_skip_zero_length_queries() {
    let dir = tempfile::tempdir().unwrap();
    let queries = dir.path().join("q.fa");
    std::fs::write(&queries, ">empty\n\n>b\nACDEFGHIKL\n").unwrap();
    let only_empty = dir.path().join("empty.fa");
    std::fs::write(&only_empty, ">empty\n\n").unwrap();

    for program in [&["phmmer"][..], &["jackhmmer", "-N", "1"]] {
        let output = Command::new(hmmer())
            .args(program)
            .arg(&queries)
            .arg("hmmer/testsuite/20aa-alitest.fa")
            .output()
            .unwrap();
        assert_no_panic(&output.stderr, program[0]);
        assert!(output.status.success(), "{}", program[0]);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(!stdout.contains("Query:       empty"), "{}", program[0]);
        assert!(stdout.contains("Query:       b  [L=10]"), "{}", program[0]);

        let output = Command::new(hmmer())
            .args(program)
            .arg(&only_empty)
            .arg("hmmer/testsuite/20aa-alitest.fa")
            .output()
            .unwrap();
        assert_no_panic(&output.stderr, program[0]);
        assert!(output.status.success(), "{}", program[0]);
        assert!(String::from_utf8_lossy(&output.stdout).ends_with("[ok]\n"));
    }
}

/// A failed write to stdout (here a full disk) ends with C's "write failed"
/// error and exit status 1.
#[cfg(target_os = "linux")]
#[test]
fn failed_stdout_writes_are_errors() {
    let dir = tempfile::tempdir().unwrap();
    let hmm = dir.path().join("20aa.hmm");
    std::fs::copy("hmmer/testsuite/20aa.hmm", &hmm).unwrap();
    let hmm = hmm.to_str().unwrap();
    let out_hmm = dir.path().join("out.hmm");
    let out_hmm = out_hmm.to_str().unwrap();

    for args in [
        vec!["stat", "hmmer/testsuite/20aa.hmm"],
        vec!["emit", "hmmer/testsuite/20aa.hmm"],
        vec!["fetch", "hmmer/testsuite/20aa.hmm", "test"],
        vec!["fetch", "--index", hmm],
        vec!["sim", "-N", "5", "hmmer/testsuite/20aa.hmm"],
        vec!["build", out_hmm, "hmmer/testsuite/20aa.sto"],
        vec!["press", "-f", hmm],
        vec![
            "phmmer",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ],
        vec![
            "jackhmmer",
            "-N",
            "1",
            "hmmer/testsuite/20aa-alitest.fa",
            "hmmer/testsuite/20aa-alitest.fa",
        ],
        vec![
            "nhmmer",
            "hmmer/testsuite/3box.hmm",
            "hmmer/testsuite/3box-alitest.fa",
        ],
    ] {
        let output = Command::new(hmmer())
            .args(&args)
            .stdout(std::fs::File::create("/dev/full").unwrap())
            .output()
            .unwrap();
        assert_no_panic(&output.stderr, &args.join(" "));
        assert_eq!(output.status.code(), Some(1), "{}", args.join(" "));
    }
}
