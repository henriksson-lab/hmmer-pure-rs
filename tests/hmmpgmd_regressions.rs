//! hmmpgmd behaviour that follows C's master and worker
//! (hmmer/src/hmmdmstr.c, hmmdwrkr.c): several requests on one client
//! connection, `!` server commands, request option checking, model cutoffs
//! that a model lacks, and the worker's connection and command handling.
//! Where the C daemon is built, results are compared with it.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn hmmer() -> &'static str {
    env!("CARGO_BIN_EXE_hmmer")
}

fn c_hmmpgmd() -> Option<PathBuf> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("hmmer/src");
    (src.join("hmmpgmd").is_file() && src.join("hmmpress").is_file()).then(|| src.join("hmmpgmd"))
}

fn tutorial(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("hmmer/tutorial")
        .join(name)
}

/// A free port pair in hmmpgmd's accepted range (49151 < n < 65536).
fn free_port_pair() -> u16 {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    const LO: u16 = 53000;
    const SPAN: usize = 12000;
    let offset = (std::process::id() as usize * 7) % SPAN;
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

/// The test databases: the globin sequences in hmmpgmd's format, and an
/// HMM database whose first model (globins4) has no GA/TC/NC cutoffs while
/// the second (fn3) has them.
struct Fixture {
    dir: tempfile::TempDir,
    seqdb: PathBuf,
    hmmdb: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let fasta = std::fs::read_to_string(tutorial("globins45.fa")).unwrap();
        let mut body = String::new();
        let (mut nseq, mut nres) = (0usize, 0usize);
        for line in fasta.lines() {
            if line.starts_with('>') {
                nseq += 1;
                body.push_str(&format!(">{nseq} 1\n"));
            } else {
                nres += line.trim().len();
                body.push_str(line.trim());
                body.push('\n');
            }
        }
        let seqdb = dir.path().join("globins.pgmd.fa");
        std::fs::write(&seqdb, format!("#{nres} {nseq} 1 {nseq} {nseq} t\n{body}")).unwrap();
        let hmmdb = dir.path().join("mixed.hmm");
        let mut hmms = std::fs::read_to_string(tutorial("globins4.hmm")).unwrap();
        hmms.push_str(&std::fs::read_to_string(tutorial("fn3.hmm")).unwrap());
        std::fs::write(&hmmdb, hmms).unwrap();
        // C's master reads the pressed files.
        let press = Path::new(env!("CARGO_MANIFEST_DIR")).join("hmmer/src/hmmpress");
        if press.is_file() {
            let status = Command::new(press)
                .arg(&hmmdb)
                .stdout(Stdio::null())
                .status()
                .unwrap();
            assert!(status.success(), "hmmpress failed");
        }
        Fixture { dir, seqdb, hmmdb }
    }
}

/// A master (and optionally a worker) of either implementation.
struct Daemon {
    master: Child,
    worker: Option<Child>,
    cport: u16,
}

impl Daemon {
    fn command(c: bool) -> Command {
        if c {
            Command::new(c_hmmpgmd().expect("C hmmpgmd is built"))
        } else {
            let mut cmd = Command::new(hmmer());
            cmd.arg("pgmd");
            cmd
        }
    }

    fn start(fixture: &Fixture, c_master: bool, worker: Option<bool>) -> Self {
        let cport = free_port_pair();
        let wport = cport + 1;
        let master = Self::command(c_master)
            .args(["--master", "--seqdb"])
            .arg(&fixture.seqdb)
            .arg("--hmmdb")
            .arg(&fixture.hmmdb)
            .args(["--cport", &cport.to_string(), "--wport", &wport.to_string()])
            .current_dir(fixture.dir.path())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut daemon = Daemon {
            master,
            worker: None,
            cport,
        };
        // The master is ready once it accepts clients.
        drop(daemon.connect());
        if let Some(c_worker) = worker {
            daemon.worker = Some(Self::spawn_worker(c_worker, wport));
            // Give the worker time to load the databases.
            std::thread::sleep(Duration::from_millis(1500));
        }
        daemon
    }

    fn spawn_worker(c: bool, wport: u16) -> Child {
        Self::command(c)
            .args([
                "--worker",
                "127.0.0.1",
                "--wport",
                &wport.to_string(),
                "--cpu",
                "1",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }

    fn connect(&self) -> TcpStream {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match TcpStream::connect(("127.0.0.1", self.cport)) {
                Ok(stream) => {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(120)))
                        .unwrap();
                    return stream;
                }
                Err(e) if Instant::now() >= deadline => panic!("cannot connect: {e}"),
                Err(_) => std::thread::sleep(Duration::from_millis(50)),
            }
        }
    }

    /// One request on a new connection; its status and payload.
    fn request(&self, request: &str) -> (u32, Vec<u8>) {
        let mut stream = self.connect();
        stream.write_all(request.as_bytes()).unwrap();
        read_reply(&mut stream).expect("a reply")
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.master.kill();
        let _ = self.master.wait();
        if let Some(worker) = &mut self.worker {
            let _ = worker.kill();
            let _ = worker.wait();
        }
    }
}

/// An `HMMD_SEARCH_STATUS` and its payload, or `None` at end of stream.
fn read_reply(stream: &mut TcpStream) -> Option<(u32, Vec<u8>)> {
    let mut header = [0u8; 12];
    let mut got = 0;
    while got < header.len() {
        match stream.read(&mut header[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => break,
            Err(e) => panic!("reading a reply: {e}"),
        }
    }
    if got == 0 {
        return None;
    }
    assert_eq!(got, header.len(), "truncated reply status");
    let code = u32::from_be_bytes(header[0..4].try_into().unwrap());
    let size = u64::from_be_bytes(header[4..12].try_into().unwrap());
    let mut body = vec![0u8; size as usize];
    stream.read_exact(&mut body).unwrap();
    Some((code, body))
}

fn be_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// A search reply reduced to what both implementations compute alike: the
/// counters of `HMMD_SEARCH_STATS` from `nmodels` on, and per hit its name,
/// score (to 3 decimals), flags and reported/included domain counts.
/// Per hit: name, score in thousandths of a bit, flags, reported and
/// included domains.
type HitSummary = (String, i64, u32, i32, i32);

fn summary(payload: &[u8]) -> (Vec<u64>, Vec<HitSummary>) {
    let stats = (0..9).map(|i| be_u64(payload, 42 + 8 * i)).collect();
    let nhits = be_u64(payload, 90) as usize;
    let base = 114 + 8 * nhits;
    let mut hits = Vec::with_capacity(nhits);
    for i in 0..nhits {
        let at = base + be_u64(payload, 114 + 8 * i) as usize;
        let score = f32::from_be_bytes(payload[at + 16..at + 20].try_into().unwrap());
        let flags = u32::from_be_bytes(payload[at + 76..at + 80].try_into().unwrap());
        let nreported = i32::from_be_bytes(payload[at + 80..at + 84].try_into().unwrap());
        let nincluded = i32::from_be_bytes(payload[at + 84..at + 88].try_into().unwrap());
        let name_end = at + 109 + payload[at + 109..].iter().position(|&b| b == 0).unwrap();
        let name = String::from_utf8_lossy(&payload[at + 109..name_end]).into_owned();
        hits.push((
            name,
            (f64::from(score) * 1000.0).round() as i64,
            flags,
            nreported,
            nincluded,
        ));
    }
    (stats, hits)
}

fn hbb_request(options: &str) -> String {
    let seq = std::fs::read_to_string(tutorial("HBB_HUMAN")).unwrap();
    format!("@{options}\n{seq}//\n")
}

fn hmm_request(options: &str, hmm: &str) -> String {
    let hmm = std::fs::read_to_string(tutorial(hmm)).unwrap();
    format!("@{options}\n{hmm}")
}

/// 7LESS_DROME (fn3 domains) as FASTA, from its Swiss-Prot entry.
fn sevenless_request(options: &str) -> String {
    let entry = std::fs::read_to_string(tutorial("7LESS_DROME")).unwrap();
    let mut seq = String::new();
    let mut in_seq = false;
    for line in entry.lines() {
        if line.starts_with("SQ ") {
            in_seq = true;
        } else if line.starts_with("//") {
            break;
        } else if in_seq {
            seq.extend(line.chars().filter(|c| c.is_ascii_alphabetic()));
        }
    }
    format!("@{options}\n>7LESS_DROME\n{seq}\n//\n")
}

#[test]
fn several_requests_on_one_connection_are_all_answered() {
    let fixture = Fixture::new();
    let daemon = Daemon::start(&fixture, false, None);
    let mut stream = daemon.connect();
    let requests = [
        hbb_request("--seqdb 1 -E 1e-30"),
        "!nosuchcommand\n//\n".to_string(),
        hbb_request("--hmmdb 1"),
        hbb_request("--seqdb 1 --cpu 2"),
        hbb_request("--seqdb 1"),
    ];
    let mut codes = Vec::new();
    for request in &requests {
        stream.write_all(request.as_bytes()).unwrap();
        let (code, _) = read_reply(&mut stream).expect("a reply on the same connection");
        codes.push(code);
    }
    assert_eq!(codes, [0, 11, 0, 15, 0]);
    // Requests sent back to back, without waiting, are answered in order.
    let mut stream = daemon.connect();
    let both = format!(
        "{}{}",
        hbb_request("--seqdb 1 -E 1e-30"),
        hbb_request("--hmmdb 1")
    );
    stream.write_all(both.as_bytes()).unwrap();
    let first = read_reply(&mut stream).unwrap();
    let second = read_reply(&mut stream).unwrap();
    assert_eq!((first.0, second.0), (0, 0));
    assert_eq!(summary(&second.1).1.len(), 1, "one globin model hit");
}

#[test]
fn server_commands_are_parsed_as_c_does_and_shutdown_is_not_answered() {
    let fixture = Fixture::new();
    let mut daemon = Daemon::start(&fixture, false, None);
    let mut stream = daemon.connect();
    for (command, word) in [
        ("!shutdownplease\n//\n", "shutdownplease"),
        ("!\n//\n", ""),
        ("!  foo bar\n//\n", "foo"),
    ] {
        stream.write_all(command.as_bytes()).unwrap();
        let (code, body) = read_reply(&mut stream).unwrap();
        assert_eq!(code, 11);
        assert_eq!(body, format!("Unknown command {word}\n\0").as_bytes());
    }
    // C: process_ServerCmd skips blanks after `!` and ignores words after
    // the command; the master shuts down without a reply.
    stream.write_all(b"! shutdown now\n//\n").unwrap();
    assert_eq!(read_reply(&mut stream), None, "no reply to !shutdown");
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = daemon.master.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "master did not exit");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success());
}

#[test]
fn search_options_are_checked_like_esl_getopts() {
    let fixture = Fixture::new();
    let daemon = Daemon::start(&fixture, false, None);
    for (options, status, message) in [
        ("--seqdb 1 --cpu 2", 15, "Failed to parse options string: No such option \"--cpu\"."),
        (
            "--seqdb 1 --hmmdb 1",
            15,
            "Failed to parse options string: Option --hmmdb is incompatible with option(s) --seqdb",
        ),
        (
            "--hmmdb 1 --seqdb_ranges 1..3",
            15,
            "Failed to parse options string: Option --seqdb_ranges requires (or has no effect without) option(s) --seqdb",
        ),
        (
            "--seqdb 1 -Z 0",
            15,
            "Failed to parse options string: Option -Z takes real-valued arg in range x>0; got 0 on cmdline",
        ),
        (
            "--seqdb 1 -Z nan",
            15,
            "Failed to parse options string: Option -Z takes real-valued arg in range x>0; got nan on cmdline",
        ),
        (
            "--seqdb 1 -E 1 -T 5",
            15,
            "Failed to parse options string: Option -E is incompatible with option(s) -E,-T,--cut_ga,--cut_nc,",
        ),
        ("--seqdb 1 extra", 1, "Incorrect number of command line arguments."),
    ] {
        let (code, body) = daemon.request(&hbb_request(options));
        assert_eq!(
            (code, String::from_utf8_lossy(&body).into_owned()),
            (status, format!("{message}\0")),
            "options {options:?}"
        );
    }
    // An abbreviated option, as Easel takes it.
    let (code, _) = daemon.request(&hbb_request("--hmm 1"));
    assert_eq!(code, 0);
}

#[test]
fn dna_hmm_query_against_a_protein_database_is_an_alphabet_error() {
    let fixture = Fixture::new();
    let daemon = Daemon::start(&fixture, false, None);
    let (code, body) = daemon.request(&hmm_request("--seqdb 1", "MADE1.hmm"));
    assert_eq!(code, 10);
    assert_eq!(
        String::from_utf8_lossy(&body),
        "Error reading query hmm: Alphabet type mismatch: was amino, but current HMM says DNA\0"
    );
}

#[test]
fn oversized_request_gets_its_error_reply() {
    let fixture = Fixture::new();
    let daemon = Daemon::start(&fixture, false, None);
    let mut stream = daemon.connect();
    stream.write_all(b"@--seqdb 1\n>x\n").unwrap();
    let chunk = vec![b'A'; 1 << 20];
    for _ in 0..66 {
        stream.write_all(&chunk).unwrap();
    }
    let (code, body) = read_reply(&mut stream).expect("the error reply, not a reset");
    assert_eq!(code, 1);
    assert!(
        String::from_utf8_lossy(&body).contains("client request is too large"),
        "{}",
        String::from_utf8_lossy(&body)
    );
}

/// C ignores p7_pli_NewModel's failure when a model lacks the requested
/// cutoff (hmmdwrkr.c): a query HMM without it searches with thresholds of
/// 0, and in a scan the models without it give no hits.
#[test]
fn missing_model_cutoffs_are_ignored_as_in_c() {
    let fixture = Fixture::new();
    let requests = [
        hmm_request("--seqdb 1 --cut_ga", "globins4.hmm"),
        hmm_request("--seqdb 1 --cut_nc", "globins4.hmm"),
        hbb_request("--seqdb 1 --cut_tc"),
        hbb_request("--hmmdb 1 --cut_ga"),
        hbb_request("--hmmdb 1 --cut_ga --max"),
        sevenless_request("--hmmdb 1 --cut_ga"),
        sevenless_request("--hmmdb 1 --cut_tc --max"),
    ];
    let rust = Daemon::start(&fixture, false, Some(false));
    let mut rust_results = Vec::new();
    for request in &requests {
        let (code, payload) = rust.request(request);
        assert_eq!(code, 0, "{}", String::from_utf8_lossy(&payload));
        rust_results.push(summary(&payload));
    }
    // The globin query HMM finds every globin with thresholds of 0.
    assert_eq!(rust_results[0].1.len(), 45);
    // 7LESS_DROME's fn3 hit is kept; globins4 has no cutoffs.
    assert_eq!(rust_results[5].1.len(), 1);
    assert_eq!(rust_results[5].1[0].0, "000000002");
    // No worker: the Rust master searches by itself, alike.
    let alone = Daemon::start(&fixture, false, None);
    for (request, want) in requests.iter().zip(&rust_results) {
        let (code, payload) = alone.request(request);
        assert_eq!(code, 0);
        assert_eq!(&summary(&payload).1, &want.1);
    }
    if c_hmmpgmd().is_none() {
        return;
    }
    let c = Daemon::start(&fixture, true, Some(true));
    for (request, want) in requests.iter().zip(&rust_results) {
        let (code, payload) = c.request(request);
        assert_eq!(code, 0);
        assert_eq!(
            &summary(&payload),
            want,
            "C differs on {}",
            request.lines().next().unwrap()
        );
    }
}

/// C's worker retries a refused connection to the master (hmmdwrkr.c
/// setup_masterside_comm), so a worker may start before its master.
#[test]
fn worker_started_before_master_connects_when_it_comes_up() {
    let fixture = Fixture::new();
    let cport = free_port_pair();
    let wport = cport + 1;
    let mut worker = Daemon::spawn_worker(false, wport);
    std::thread::sleep(Duration::from_millis(1500));
    assert!(worker.try_wait().unwrap().is_none(), "worker gave up");
    let master = Daemon::command(false)
        .args(["--master", "--seqdb"])
        .arg(&fixture.seqdb)
        .args(["--cport", &cport.to_string(), "--wport", &wport.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut daemon = Daemon {
        master,
        worker: Some(worker),
        cport,
    };
    // The worker retries after a second; then it loads the database.
    std::thread::sleep(Duration::from_millis(3000));
    let (code, _) = daemon.request(&hbb_request("--seqdb 1 -E 1e-30"));
    assert_eq!(code, 0);
    let mut stream = daemon.connect();
    stream.write_all(b"!shutdown\n//\n").unwrap();
    assert_eq!(read_reply(&mut stream), None);
    let worker = daemon.worker.as_mut().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while worker.try_wait().unwrap().is_none() {
        assert!(Instant::now() < deadline, "worker was not shut down");
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut stderr = String::new();
    worker
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert!(stderr.contains("Worker is ready"), "{stderr}");
}

/// C's worker logs an unknown command and goes on (hmmdwrkr.c
/// worker_process).
#[test]
fn worker_skips_unknown_commands() {
    // hmmpgmd takes ports above 49151 only.
    let (listener, wport) = loop {
        let port = free_port_pair();
        if let Ok(listener) = TcpListener::bind(("0.0.0.0", port)) {
            break (listener, port);
        }
    };
    let mut worker = Command::new(hmmer())
        .args([
            "pgmd",
            "--worker",
            "127.0.0.1",
            "--wport",
            &wport.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let (mut master, _) = listener.accept().unwrap();
    master
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let header = |length: u32, command: u32| {
        let mut bytes = Vec::new();
        for value in [length, command, 0] {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
        bytes
    };
    master.write_all(&header(5, 99)).unwrap();
    master.write_all(b"abcde").unwrap();
    master.write_all(&header(0, 1234)).unwrap();
    // HMMD_CMD_SHUTDOWN: the worker answers it and exits.
    master.write_all(&header(0, 10004)).unwrap();
    let mut reply = [0u8; 12];
    master.read_exact(&mut reply).unwrap();
    assert_eq!(u32::from_ne_bytes(reply[4..8].try_into().unwrap()), 10004);
    let status = worker.wait().unwrap();
    let mut stderr = String::new();
    worker
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert!(status.success(), "{stderr}");
    assert!(stderr.contains("unknown command 99 (5)"), "{stderr}");
    assert!(stderr.contains("unknown command 1234 (0)"), "{stderr}");
}
