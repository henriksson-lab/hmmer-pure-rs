//! hmmpgmd — HMMER search daemon.
//! Listens for search requests over TCP.

use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::net::{SocketAddrV4, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use socket2::{Domain as SocketDomain, Protocol, SockAddr, Socket, Type};

use hmmer_pure_rs::alphabet::{Alphabet, AlphabetType};
use hmmer_pure_rs::hmm::{
    Hmm, CUTOFF_UNSET, P7H_CA, P7H_CONS, P7H_CS, P7H_MAP, P7H_MMASK, P7H_RF, P7_GA1, P7_NC1, P7_TC1,
};
use hmmer_pure_rs::hmmfile;
use hmmer_pure_rs::logsum;
use hmmer_pure_rs::pipeline::{BitCutoff, ModelCutoff, PipelineOptions, Threshold};
use hmmer_pure_rs::sequence::{self, Sequence};
use hmmer_pure_rs::tophits::{AliDisplay, Domain, Hit, P7_IS_INCLUDED, P7_IS_REPORTED};
use hmmer_pure_rs::{
    HmmDatabase, ScanOptions, Scanner, ScoreMatrixSource, Searcher, SequenceModelBuilder,
    SequenceScoring,
};

#[derive(Parser)]
#[command(name = "hmmpgmd", about = "HMMER search daemon")]
struct Args {
    /// Run as the master server
    #[arg(long = "master", conflicts_with = "worker")]
    master: bool,

    /// Run as a worker connected to master host
    #[arg(long = "worker", value_name = "HOST", conflicts_with = "master")]
    worker: Option<String>,

    /// HMM database file to serve
    ///
    /// C `hmmpgmd.c` declares `--hmmdb` with `incomp = "--worker"`: a worker
    /// receives its databases from the master's `HMMD_CMD_INIT`. It is not
    /// exclusive with `--seqdb`; the master may cache both.
    #[arg(long = "hmmdb", conflicts_with = "worker")]
    hmmdb: Option<PathBuf>,

    /// Protein sequence database file to serve
    ///
    /// C `hmmpgmd.c` declares `--seqdb` with `incomp = "--worker"`; see
    /// `--hmmdb`.
    #[arg(long = "seqdb", conflicts_with = "worker")]
    seqdb: Option<PathBuf>,

    /// Legacy alias for --cport
    #[arg(long = "port", value_parser = parse_port)]
    port: Option<u16>,

    /// Port to use for client/server communication
    #[arg(long = "cport", default_value = "51371", value_parser = parse_port, conflicts_with = "worker")]
    cport: u16,

    /// Port to use for server/worker communication
    #[arg(long = "wport", default_value = "51372", value_parser = parse_port)]
    wport: u16,

    /// File to write the process id to
    #[arg(long = "pid")]
    pid: Option<PathBuf>,

    /// Maximum client-side listen backlog for master mode
    #[arg(long = "ccncts", default_value = "16", value_parser = parse_positive_usize, conflicts_with = "worker")]
    ccncts: usize,

    /// Maximum worker-side listen backlog for master mode
    #[arg(long = "wcncts", default_value = "32", value_parser = parse_positive_usize, conflicts_with = "worker")]
    wcncts: usize,

    /// Number of parallel worker CPU threads
    #[arg(long = "cpu", default_value = "2", value_parser = parse_positive_usize, conflicts_with = "master")]
    cpu: usize,
}

impl Args {
    fn client_port(&self) -> u16 {
        self.port.unwrap_or(self.cport)
    }
}

/// Parse a port value enforcing C's `49151<n<65536` range
/// (`hmmpgmd.c` `--cport`/`--wport`). C parses as a signed int, so values
/// outside the u16 range are rejected with the same range message rather than
/// a type error.
fn parse_port(s: &str) -> Result<u16, String> {
    let value = s
        .parse::<i64>()
        .map_err(|_| format!("takes integer arg in range 49151<n<65536; got {s}"))?;
    if value > 49151 && value < 65536 {
        Ok(value as u16)
    } else {
        Err(format!("takes integer arg in range 49151<n<65536; got {s}"))
    }
}

fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let value = s
        .parse::<usize>()
        .map_err(|e| format!("invalid positive integer: {e}"))?;
    if value > 0 {
        Ok(value)
    } else {
        Err("value must be > 0".to_string())
    }
}

const HMMD_CMD_SEARCH: u32 = 10001;
const HMMD_CMD_SCAN: u32 = 10002;
const HMMD_CMD_INIT: u32 = 10003;
const HMMD_CMD_SHUTDOWN: u32 = 10004;
const HMMD_HEADER_SIZE: usize = 12;
const HMMD_INIT_BODY_SIZE: usize = 88;
const HMMD_SEARCH_CMD_FIXED_SIZE: usize = 28;
const C_HMMD_COMMAND_SEARCH_PADDING_SIZE: usize = 60;
const HMMD_SEARCH_STATS_SIZE: usize = 122;
const C_P7_HMM_SHELL_SIZE: usize = 296;
const P7_HIT_BASE_SIZE: usize = 109;
const P7_DOMAIN_BASE_SIZE: usize = 92;
const P7_ALIDISPLAY_BASE_SIZE: usize = 45;
const HMMD_SEQUENCE: u32 = 101;
const HMMD_HMM: u32 = 102;
const P7_HIT_ACC_PRESENT: u8 = 1 << 0;
const P7_HIT_DESC_PRESENT: u8 = 1 << 1;
const P7_ALIDISPLAY_RFLINE_PRESENT: u8 = 1 << 0;
const P7_ALIDISPLAY_MMLINE_PRESENT: u8 = 1 << 1;
const P7_ALIDISPLAY_CSLINE_PRESENT: u8 = 1 << 2;
const P7_ALIDISPLAY_PPLINE_PRESENT: u8 = 1 << 3;
const P7_ALIDISPLAY_ASEQ_PRESENT: u8 = 1 << 4;
const P7_ALIDISPLAY_NTSEQ_PRESENT: u8 = 1 << 5;
const MAX_HMMD_HMM_QUERY_LENGTH: usize = 1_000_000;
const MAX_HMMPGMD_INIT_BODY: usize = 16 * 1024 * 1024;
const MAX_HMMPGMD_SEARCH_BODY: usize = 64 * 1024 * 1024;
const MAX_HMMPGMD_SEARCH_RESPONSE_BODY: usize = 512 * 1024 * 1024;
const MAX_HMMPGMD_SHUTDOWN_BODY: usize = 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct HmmdHeader {
    length: u32,
    command: u32,
    status: u32,
}

/// Size of a serialized `HMMD_SEARCH_STATUS`: status and message size.
const HMMD_SEARCH_STATUS_SIZE: usize = 12;

/// One search: a client request as the master parses it, or the
/// `HMMD_SEARCH_CMD` a worker receives.
///
/// C: `QUEUE_DATA` (hmmer/src/hmmpgmd.h).
#[derive(Debug)]
struct SearchCommand {
    /// `HMMD_CMD_SEARCH` (`--seqdb`) or `HMMD_CMD_SCAN` (`--hmmdb`).
    cmd: u32,
    /// The 0-based database index (`--seqdb <n>` minus one).
    dbx: usize,
    /// The worker's share of the database: list positions `inx..inx+cnt`.
    inx: usize,
    cnt: usize,
    /// C's spoofed command line for the options, `hmmpgmd <options>\n`.
    opts_line: String,
    query: ClientQuery,
    options: SearchOptions,
    /// `--seqdb_ranges`: 1-based database positions to search.
    ranges: Option<Vec<DbRange>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DbMode {
    Hmm,
    Seq,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
enum ClientQuery {
    Sequence {
        name: String,
        desc: String,
        seq: String,
    },
    Hmm(Hmm),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DbRange {
    start: usize,
    end: usize,
}

/// The per-request options (C: `searchOpts` in hmmer/src/hmmdutils.c).
#[derive(Clone, Debug)]
struct SearchOptions {
    e_value_threshold: f64,
    dom_e_value_threshold: f64,
    inc_e: f64,
    inc_dome: f64,
    t: Option<f64>,
    dom_t: Option<f64>,
    inc_t: Option<f64>,
    inc_dom_t: Option<f64>,
    bit_cutoff: BitCutoff,
    max: bool,
    f1: f64,
    f2: f64,
    f3: f64,
    nobias: bool,
    nonull2: bool,
    z: Option<f64>,
    domz: Option<f64>,
    seed: u32,
    popen: f64,
    pextend: f64,
    mx: String,
    mxfile: Option<String>,
    em_l: usize,
    em_n: usize,
    ev_l: usize,
    ev_n: usize,
    ef_l: usize,
    ef_n: usize,
    eft: f64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            e_value_threshold: 10.0,
            dom_e_value_threshold: 10.0,
            inc_e: 0.01,
            inc_dome: 0.01,
            t: None,
            dom_t: None,
            inc_t: None,
            inc_dom_t: None,
            bit_cutoff: BitCutoff::None,
            max: false,
            f1: 0.02,
            f2: 1e-3,
            f3: 1e-5,
            nobias: false,
            nonull2: false,
            z: None,
            domz: None,
            seed: 42,
            popen: 0.02,
            pextend: 0.4,
            mx: "BLOSUM62".to_string(),
            mxfile: None,
            em_l: 200,
            em_n: 200,
            ev_l: 200,
            ev_n: 200,
            ef_l: 100,
            ef_n: 200,
            eft: 0.04,
        }
    }
}

/// One hit of a worker's share, with the fields C's `p7_hit_Serialize`
/// writes (C: `P7_HIT` as `p7_Pipeline` creates it in a daemon worker).
#[derive(Debug)]
struct SearchHit {
    name: String,
    acc: String,
    desc: String,
    sortkey: f64,
    score: f32,
    pre_score: f32,
    sum_score: f32,
    lnp: f64,
    pre_lnp: f64,
    sum_lnp: f64,
    nexpected: f32,
    nregions: i32,
    nclustered: i32,
    noverlaps: i32,
    nenvelopes: i32,
    flags: u32,
    best_domain: i32,
    hmm_name: String,
    hmm_acc: String,
    hmm_desc: String,
    seq_name: String,
    seq_acc: String,
    seq_desc: String,
    model_length: i32,
    sequence_length: i64,
    /// C's `pli->do_null2`, which decides the serialized domain bias.
    null2: bool,
    /// The model's consensus structure annotation, for the alignments' CS
    /// lines.
    cs: Option<Vec<u8>>,
    domains: Vec<Domain>,
}

/// The databases a master or worker has cached.
///
/// C: the `P7_SEQCACHE`/`P7_HMMCACHE` pair of hmmer/src/hmmdmstr.c and
/// hmmdwrkr.c; either may be absent.
struct ServerState {
    seq: Option<SeqCache>,
    hmm: Option<HmmCache>,
    /// The threads that run this process's own searches.
    pool: rayon::ThreadPool,
    /// C's thread count for those searches (see [`worker_ncpus`]).
    ncpus: usize,
}

type WorkerPool = Arc<Mutex<Vec<WorkerConnection>>>;

struct WorkerConnection {
    stream: TcpStream,
}

/// C: P7_HMMCACHE (hmmer/src/p7_hmmcache.h). The models are renamed
/// `000000001`, `000000002`, ... as `p7_hmmcache_SetNumericNames` does.
struct HmmCache {
    path: PathBuf,
    /// The served models, prepared once; each request sets its options.
    scanner: Mutex<Scanner>,
    n: usize,
}

/// C: P7_SEQCACHE (hmmer/src/cachedb.h).
struct SeqCache {
    path: PathBuf,
    /// The unique id at the end of the `#` header line.
    id: String,
    /// The sequences in file order, named by their 1-based position
    /// (`000000001`, ...), with an empty description: the description C
    /// caches is in `descs`.
    seqs: Vec<Sequence>,
    /// The description after the database key word; `None` when the header
    /// has nothing after the key (C stores NULL).
    descs: Vec<Option<String>>,
    /// C's `cache->list` order: file positions in C's shuffled order.
    list: Vec<usize>,
    dbs: Vec<SeqCacheDb>,
    abc: Alphabet,
}

/// C: SEQ_DB (hmmer/src/cachedb.h).
struct SeqCacheDb {
    /// The sequence count from the header line.
    count: usize,
    /// The search-space size from the header line (`pli->Z`).
    k: i64,
    /// Its sequences (file positions) in `cache->list` order.
    list: Vec<usize>,
}

/// The default worker thread count, C's `p7_NCPU`.
const DEFAULT_NCPU: usize = 2;

/// C: none (Rust-only). A pool of `threads` search threads.
fn search_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(|_| hmmer_pure_rs::util::simd_env::init())
        .build()
        .unwrap_or_else(|e| {
            eprintln!("Error creating a thread pool: {e}");
            std::process::exit(1);
        })
}

/// C: worker_process (hmmer/src/hmmdwrkr.c): `MIN(--cpu, CPU count)`, the
/// number of search threads, which also decides how C splits a share into
/// blocks.
fn worker_ncpus(cpu: usize) -> usize {
    crate::subcmd::cap_worker_threads(cpu).max(1)
}

/// Entry point for `hmmpgmd`: HMMER search daemon.
///
/// Speaks C hmmpgmd's client and worker protocols. The master caches a
/// sequence database (`--seqdb`, the hmmpgmd format) and/or an HMM database
/// (`--hmmdb`); clients send `@--seqdb <n>` or `@--hmmdb <n>` option lines,
/// a FASTA (or, for `--seqdb`, ASCII HMM) query and `//`. The master splits
/// each search over its workers as C does, merges their hits, applies the
/// request's thresholds and replies with `HMMD_SEARCH_STATUS`,
/// `HMMD_SEARCH_STATS` and the serialized `P7_HIT`s, byte for byte as C.
///
/// Rust extensions: with no worker connected, the master runs the search
/// itself, as one worker with the default thread count would; and a client
/// may send one bare sequence line instead of a request block, answered with
/// a plain-text `HITS <n>` list of the reported targets.
///
/// `args` follows command-line conventions: include the program name as the
/// first element, followed by options and positional arguments. This is a CLI
/// entry point that reads/writes the selected files and standard streams.
/// Argument parsing may terminate the process for help or invalid arguments;
/// command errors may also exit the process instead of returning an error.
pub fn run(args: Vec<String>) -> ExitCode {
    let args =
        crate::subcmd::expand_long_option_abbrevs(&<Args as clap::CommandFactory>::command(), args);
    let args = crate::subcmd::parse_cli::<Args, _, _>(&args);

    if let Some(pid) = &args.pid {
        if let Err(e) = std::fs::write(pid, format!("{}\n", std::process::id())) {
            eprintln!(
                "Unable to open PID file {} for writing: {}",
                pid.display(),
                e
            );
            std::process::exit(1);
        }
    }

    if let Some(host) = &args.worker {
        return run_worker(host, args.wport, args.cpu);
    }

    if !args.master {
        eprintln!("hmmpgmd compatibility mode: treating invocation as --master");
    }

    if args.hmmdb.is_none() && args.seqdb.is_none() {
        eprintln!("hmmpgmd requires --hmmdb or --seqdb");
        std::process::exit(1);
    }
    logsum::p7_flogsuminit();
    let ncpus = worker_ncpus(DEFAULT_NCPU);
    let state = ServerState {
        seq: args.seqdb.as_deref().map(load_seqdb),
        hmm: args.hmmdb.as_deref().map(load_hmmdb),
        pool: search_pool(ncpus),
        ncpus,
    };
    run_master(
        state,
        args.client_port(),
        args.wport,
        args.ccncts,
        args.wcncts,
    )
}

/// C: p7_hmmcache_Open and p7_hmmcache_SetNumericNames
/// (hmmer/src/p7_hmmcache.c): the models, renamed by their 1-based position.
fn load_hmmdb(hmmdb: &Path) -> HmmCache {
    match open_hmmdb(hmmdb) {
        Ok(cache) => cache,
        Err(e) => {
            eprintln!("Error loading HMMs: {e}");
            std::process::exit(1);
        }
    }
}

/// C: none (Rust-only). [`load_hmmdb`] without exiting.
fn open_hmmdb(hmmdb: &Path) -> Result<HmmCache, String> {
    eprintln!("Loading HMM database: {}", hmmdb.display());
    let mut hmms = hmmfile::read_hmm_file_auto(hmmdb).map_err(|e| e.to_string())?;
    eprintln!("Loaded {} HMMs", hmms.len());
    for (i, hmm) in hmms.iter_mut().enumerate() {
        hmm.name = format!("{:09}", i + 1);
    }
    let n = hmms.len();
    let scanner = HmmDatabase::press(hmms)
        .and_then(|db| {
            let mut options = ScanOptions::default();
            // Scans run inside the request's pool.
            options.threads = 0;
            Scanner::with_options(db, options)
        })
        .map_err(|e| crate::subcmd::error_detail(&e))?;
    eprintln!("Profiles built");
    Ok(HmmCache {
        path: hmmdb.to_path_buf(),
        scanner: Mutex::new(scanner),
        n,
    })
}

/// C: p7_seqcache_Open (hmmer/src/cachedb.c), as hmmdmstr.c:529-533 calls
/// it: any failure is "Failed to cache %s (%d)" with Easel's status, after
/// the sanity-check lines C prints on stdout.
fn load_seqdb(seqdb: &Path) -> SeqCache {
    let name = seqdb.display().to_string();
    open_seqdb(seqdb).unwrap_or_else(|status| {
        crate::subcmd::p7_fail(format!("Failed to cache {name} ({status})"))
    })
}

/// C: strtol/strtoll (base 10) as cachedb.c reads the header line: skip
/// white space, read an optional sign and digits; with no digits the value
/// is 0 and nothing is consumed.
fn c_strtol(text: &str) -> (i64, &str) {
    let trimmed = text.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let bytes = trimmed.as_bytes();
    let mut pos = 0;
    let negative = match bytes.first() {
        Some(b'-') => {
            pos = 1;
            true
        }
        Some(b'+') => {
            pos = 1;
            false
        }
        _ => false,
    };
    let digits_start = pos;
    let mut value: i64 = 0;
    while let Some(d) = bytes.get(pos).filter(|b| b.is_ascii_digit()) {
        value = value.saturating_mul(10).saturating_add(i64::from(d - b'0'));
        pos += 1;
    }
    if pos == digits_start {
        return (0, text);
    }
    (if negative { -value } else { value }, &trimmed[pos..])
}

/// C: the LCG of `esl_randomness_CreateFast` (easel/esl_random.c), seeded
/// as `esl_randomness_Init` does: Bob Jenkins' `esl_mix3` of the seed.
fn esl_mix3(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 13);
    b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 8);
    c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 13);
    a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 12);
    b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 16);
    c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 5);
    a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 3);
    b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 10);
    c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 15)
}

/// C: p7_seqcache_Open (hmmer/src/cachedb.c); the error is Easel's status.
///
/// The database is the hmmpgmd format: a `#<residues> <sequences> <dbs>
/// <count> <K>... <id>` line, then FASTA whose description starts with a
/// word of `0`/`1` flags naming the databases each sequence belongs to.
/// Each sequence is named by its 1-based position and keeps the rest of the
/// description. As in C, the sequences are then put in a fixed shuffled
/// order, which decides how a search is split among workers.
fn open_seqdb(seqdb: &Path) -> Result<SeqCache, i32> {
    let abc = Alphabet::amino();
    // cachedb.c:72: esl_sqfile_Open(seqfile, eslSQFILE_FASTA).
    if let Err(e) = sequence::SeqFile::open(seqdb, Some(sequence::SequenceFormat::Fasta)) {
        match e {
            hmmer_pure_rs::errors::HmmerError::SeqFile(se) => return Err(se.exit_status()),
            e => crate::subcmd::exit_on_error(e),
        }
    }
    // cachedb.c:87-123: the header line.
    let mut first_line = String::new();
    if let Ok(file) = File::open(seqdb) {
        let _ = BufReader::new(file).read_line(&mut first_line);
    }
    let Some(rest) = first_line.strip_prefix('#') else {
        return Err(7);
    };
    let (res_cnt, rest) = c_strtol(rest);
    let (seq_cnt, rest) = c_strtol(rest);
    let (db_cnt, mut rest) = c_strtol(rest);
    if db_cnt > 32 {
        return Err(7);
    }
    let mut dbs = Vec::new();
    for _ in 0..db_cnt.max(0) {
        let (count, next) = c_strtol(rest);
        let (k, next) = c_strtol(next);
        rest = next;
        dbs.push(SeqCacheDb {
            count: usize::try_from(count).unwrap_or(0),
            k,
            list: Vec::new(),
        });
    }
    let id = rest
        .trim_start_matches(|c: char| c.is_ascii_whitespace())
        .trim_end_matches(|c: char| c.is_ascii_whitespace())
        .to_string();

    let format = sequence::SequenceFormat::Hmmpgmd;
    let mut sqf = match sequence::SeqFile::open_digital(seqdb, Some(format), &abc) {
        Ok(sqf) => sqf,
        Err(hmmer_pure_rs::errors::HmmerError::SeqFile(se)) => return Err(se.exit_status()),
        Err(e) => crate::subcmd::exit_on_error(e),
    };
    let mut res_size = res_cnt.saturating_add(seq_cnt).saturating_add(1);
    let mut seqs = Vec::new();
    let mut descs = Vec::new();
    let mut keys = Vec::new();
    let mut sq = Sequence::new();
    loop {
        match sqf.read(&mut sq) {
            Ok(true) => {}
            Ok(false) => break,
            Err(hmmer_pure_rs::errors::HmmerError::SeqFile(se)) => {
                println!("Unexpected error {} at {}", se.exit_status(), seqs.len());
                return Err(se.exit_status());
            }
            Err(e) => crate::subcmd::exit_on_error(e),
        }
        let inx = seqs.len();
        // cachedb.c:157-179: the sanity checks.
        if inx as i64 >= seq_cnt {
            println!("inx: {inx}");
            return Err(7);
        }
        let n1 = sq.n as i64 + 1;
        if n1 > res_size {
            println!("inx: {inx} size {n1} {res_size}");
            return Err(7);
        }
        // The key is the first word of the description; the rest, after
        // the first space, is the description C caches.
        let (key_word, desc) = match sq.desc.split_once(' ') {
            Some((key, desc)) => (key, Some(desc.to_string())),
            None => (sq.desc.as_str(), None),
        };
        let mut db_key: u32 = 0;
        for (bit, c) in key_word.bytes().enumerate() {
            if c == b'1' && bit < 32 {
                db_key = db_key.wrapping_add(1 << bit);
            }
        }
        if db_cnt < 31 && db_key >= (1u32 << (db_cnt + 1)) {
            println!("inx: {inx} db {db_key} {key_word}");
            return Err(7);
        }
        res_size -= n1;
        let mut cached = sq.clone();
        cached.name = format!("{:09}", inx + 1);
        cached.acc.clear();
        cached.desc.clear();
        seqs.push(cached);
        descs.push(desc);
        keys.push(db_key);
    }
    // cachedb.c:210-214.
    let inx = seqs.len();
    if inx as i64 != seq_cnt {
        println!("inx:: {inx} {seq_cnt}");
        return Err(7);
    }
    if res_size != 1 {
        println!("inx:: {inx} size 1 {res_size}");
        return Err(7);
    }

    // cachedb.c:222-231: shuffle with the LCG seeded by the sequence count,
    // sorting by the drawn key, largest first.
    let seed = seq_cnt as u32;
    let mut x = esl_mix3(
        if seed == 0 {
            hmmer_pure_rs::util::random::resolve_seed(0)
        } else {
            seed
        },
        87654321,
        12345678,
    );
    if x == 0 {
        x = 42;
    }
    let mut order: Vec<(u32, usize)> = (0..seqs.len())
        .map(|i| {
            x = x.wrapping_mul(69069).wrapping_add(1);
            (x, i)
        })
        .collect();
    order.sort_by_key(|&(key, _)| std::cmp::Reverse(key));
    let list: Vec<usize> = order.into_iter().map(|(_, i)| i).collect();

    // cachedb.c:233-249: each database's sequences, in that order.
    for &i in &list {
        let mut key = keys[i];
        let mut d = 0usize;
        while key != 0 {
            if key & 1 != 0 {
                let Some(db) = dbs.get_mut(d) else {
                    return Err(7);
                };
                if db.list.len() >= db.count {
                    println!("sort:: {} {}", db.list.len(), db.count);
                    return Err(7);
                }
                db.list.push(i);
            }
            key >>= 1;
            d += 1;
        }
    }
    if seqs.is_empty() {
        eprintln!("Error: no sequences found in {}", seqdb.display());
        std::process::exit(1);
    }
    eprintln!("Loading sequence database: {}", seqdb.display());
    eprintln!("Loaded {} sequences", seqs.len());

    Ok(SeqCache {
        path: seqdb.to_path_buf(),
        id,
        seqs,
        descs,
        list,
        dbs,
        abc,
    })
}

/// One unit of work for the search dispatcher. The job carries its own
/// reply channel, so its result goes back to the client thread that queued it.
type DispatchJob = Box<dyn FnOnce(&ServerState, &WorkerPool) + Send>;

/// C: none (Rust-only). Lock the worker pool, recovering it if a thread
/// panicked while holding the lock: the pool is a plain `Vec` of connections
/// and stays consistent, so a poisoned lock must not stop the server.
fn lock_worker_pool(worker_pool: &WorkerPool) -> std::sync::MutexGuard<'_, Vec<WorkerConnection>> {
    worker_pool
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// C: master_process (hmmer/src/hmmdmstr.c): start the worker listener, the
/// client listener (`client_comm_thread`), and the search loop that pops
/// queued commands (`workerside_loop`).
///
/// Like C, each client connection gets its own thread and there is no limit
/// on how many connections may be open at once (`--ccncts` is only the
/// listen backlog). Searches are serialized through one dispatcher thread,
/// as C serializes them through its command queue, so a client that is
/// idle or mid-request blocks nobody.
fn run_master(
    state: ServerState,
    cport: u16,
    wport: u16,
    ccncts: usize,
    wcncts: usize,
) -> ExitCode {
    let worker_listener = bind_listener("0.0.0.0", wport, "worker", wcncts);
    let worker_pool = Arc::new(Mutex::new(Vec::new()));
    let worker_init_body = Arc::new(master_init_body(&state));
    let spawned = thread::Builder::new()
        .name("hmmpgmd-workerside".to_string())
        .spawn({
            let worker_pool = Arc::clone(&worker_pool);
            let worker_init_body = Arc::clone(&worker_init_body);
            move || accept_workers(worker_listener, worker_pool, worker_init_body)
        });
    if let Err(e) = spawned {
        eprintln!("Error starting the worker listener thread: {e}");
        return ExitCode::FAILURE;
    }

    let listener = bind_listener("0.0.0.0", cport, "client", ccncts);
    let state = Arc::new(state);

    let (job_tx, job_rx) = mpsc::channel::<DispatchJob>();
    let spawned = thread::Builder::new()
        .name("hmmpgmd-dispatcher".to_string())
        .spawn({
            let state = Arc::clone(&state);
            let worker_pool = Arc::clone(&worker_pool);
            move || dispatch_loop(job_rx, &state, &worker_pool)
        });
    if let Err(e) = spawned {
        eprintln!("Error starting the search dispatcher thread: {e}");
        return ExitCode::FAILURE;
    }

    let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();
    let spawned = thread::Builder::new()
        .name("hmmpgmd-clientside".to_string())
        .spawn(move || accept_clients(listener, state, job_tx, shutdown_tx));
    if let Err(e) = spawned {
        eprintln!("Error starting the client listener thread: {e}");
        return ExitCode::FAILURE;
    }

    // Wait for a client's `!shutdown` to finish. The client listener never
    // returns, so the channel does not close in practice; if it did, stop
    // rather than hang.
    let _ = shutdown_rx.recv();
    ExitCode::SUCCESS
}

/// C: workerside_loop (hmmer/src/hmmdmstr.c): pop queued commands one at a
/// time and run them. Each job sends its result back to its own client
/// thread; a job whose client has gone away just drops its result.
fn dispatch_loop(jobs: mpsc::Receiver<DispatchJob>, state: &ServerState, worker_pool: &WorkerPool) {
    for job in jobs {
        let run = std::panic::AssertUnwindSafe(|| job(state, worker_pool));
        if std::panic::catch_unwind(run).is_err() {
            eprintln!("Search request failed unexpectedly; continuing");
        }
    }
}

/// C: none (Rust-only). Queue `work` on the search dispatcher and wait for
/// its result.
fn dispatch<T: Send + 'static>(
    jobs: &mpsc::Sender<DispatchJob>,
    work: impl FnOnce(&ServerState, &WorkerPool) -> T + Send + 'static,
) -> std::io::Result<T> {
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    jobs.send(Box::new(move |state, worker_pool| {
        // The client may have disconnected; then nobody wants the result.
        let _ = reply_tx.send(work(state, worker_pool));
    }))
    .map_err(|_| std::io::Error::other("search dispatcher is not running"))?;
    reply_rx
        .recv()
        .map_err(|_| std::io::Error::other("search request was dropped"))
}

/// C: client_comm_thread (hmmer/src/hmmdmstr.c): accept clients and give each
/// connection its own thread. If a thread cannot be started, that one
/// connection is closed and the server keeps accepting.
fn accept_clients(
    listener: TcpListener,
    state: Arc<ServerState>,
    jobs: mpsc::Sender<DispatchJob>,
    shutdown: mpsc::Sender<()>,
) {
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let state = Arc::clone(&state);
                let jobs = jobs.clone();
                let shutdown = shutdown.clone();
                let spawned = thread::Builder::new()
                    .name("hmmpgmd-client".to_string())
                    .spawn(move || clientside_thread(stream, &state, &jobs, &shutdown));
                if let Err(e) = spawned {
                    eprintln!("Error starting a client thread: {e}");
                }
            }
            Err(e) => eprintln!("Connection error: {}", e),
        }
    }
}

/// C: clientside_thread (hmmer/src/hmmdmstr.c): serve one client connection
/// until the client closes it. A `!shutdown` that completes stops the server.
fn clientside_thread(
    mut stream: TcpStream,
    state: &ServerState,
    jobs: &mpsc::Sender<DispatchJob>,
    shutdown: &mpsc::Sender<()>,
) {
    match handle_client(state, jobs, &mut stream) {
        Ok(true) => {}
        Ok(false) => {
            let _ = shutdown.send(());
        }
        Err(e) => eprintln!("Connection error: {}", e),
    }
}

/// An error reply to a client: C's status code and message.
#[derive(Debug)]
struct ClientError {
    status: u32,
    message: String,
}

impl ClientError {
    /// C: none (Rust-only). An error with Easel status `status`.
    fn new(status: u32, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

/// Easel's status codes that the daemon sends to clients (easel/easel.h).
const ESL_FAIL: u32 = 1;
const ESL_EFORMAT: u32 = 7;
const ESL_EINCOMPAT: u32 = 10;
const ESL_EINVAL: u32 = 11;
const ESL_ESYNTAX: u32 = 15;

/// C: clientside_thread and clientside_loop (hmmer/src/hmmdmstr.c): read
/// requests from one connection and answer each in turn until the client
/// closes it (`while (!eof) eof = clientside_loop(data)`). A `!` line is a
/// server command; an `@` block is a search, run by the dispatcher. A bare
/// sequence line is the Rust-only legacy protocol. Returns `false` when a
/// `!shutdown` has completed.
fn handle_client(
    state: &ServerState,
    jobs: &mpsc::Sender<DispatchJob>,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let mut reader = BufReader::new(stream.try_clone()?);
    loop {
        // C: clientside_loop returns 1 (end of connection) when read()
        // returns 0 before a request.
        if reader.fill_buf()?.is_empty() {
            return Ok(true);
        }
        let request = match read_client_request_from_reader(&mut reader) {
            Ok(request) => request,
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                write_c_error(stream, ESL_FAIL, &e.to_string())?;
                stream.flush()?;
                discard_client_input(stream, &mut reader);
                return Ok(true);
            }
            Err(e) => return Err(e),
        };
        if request.trim().is_empty() || request.trim() == "QUIT" {
            writeln!(stream, "BYE")?;
            stream.flush()?;
            return Ok(true);
        }

        if request.trim_start_matches(c_isspace).starts_with('!') {
            match server_command_word(&request) {
                // C: process_ServerCmd queues the shutdown; workerside_loop
                // shuts the workers down and the master exits without
                // answering the client.
                "shutdown" => {
                    dispatch(jobs, |_, worker_pool| shutdown_worker_pool(worker_pool))??;
                    return Ok(false);
                }
                word => {
                    write_c_error(stream, ESL_EINVAL, &format!("Unknown command {word}\n"))?;
                    stream.flush()?;
                }
            }
            continue;
        }

        let legacy = !request.trim_start().starts_with('@');
        let command = if legacy {
            legacy_command(state, &request)
        } else {
            parse_c_client_command(&request)
        };
        let command = match command {
            Ok(command) => command,
            Err(e) => {
                write_c_error(stream, e.status, &e.message)?;
                stream.flush()?;
                continue;
            }
        };
        let client = stream.try_clone()?;
        let search = dispatch(jobs, move |state, worker_pool| {
            // A legacy client may close its write side after its line.
            if !legacy && client_has_hung_up(&client) {
                eprintln!("Dropping queued search: client hung up");
                return None;
            }
            Some(run_client_search(state, worker_pool, &command))
        })?;
        match search {
            // The client is gone; close the connection quietly.
            None => return Ok(true),
            Some(Ok(reply)) if legacy => write_legacy_hits(stream, &reply)?,
            Some(Ok(reply)) => stream.write_all(&reply)?,
            Some(Err(e)) => write_c_error(stream, e.status, &e.message)?,
        }
        stream.flush()?;
    }
}

/// C's `isspace()` in the "C" locale.
fn c_isspace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

/// C: process_ServerCmd (hmmer/src/hmmdmstr.c): the command word of a `!`
/// request. C skips the `!` and any blanks after it, cuts the line at its
/// end, and takes the text up to the next blank (`strsep(&ptr, " \t")`),
/// so `! shutdown now` is `shutdown` and `!shutdownplease` is not.
fn server_command_word(request: &str) -> &str {
    let rest = request.trim_start_matches(c_isspace);
    let rest = rest.strip_prefix('!').unwrap_or(rest);
    let rest = rest.trim_start_matches([' ', '\t']);
    let line = rest.split(['\n', '\r']).next().unwrap_or_default();
    line.split([' ', '\t']).next().unwrap_or_default()
}

/// C: none (Rust-only). After refusing an oversized request, read and drop
/// what the client is still sending, with the write side shut down, until
/// it closes the connection (or goes quiet for a minute). Closing a socket
/// with unread input makes the kernel reset the connection, and the client
/// could then lose the error reply before reading it.
fn discard_client_input(stream: &TcpStream, reader: &mut BufReader<TcpStream>) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    if stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .is_err()
    {
        return;
    }
    let mut sink = [0u8; 64 * 1024];
    let buffered = reader.buffer().len();
    reader.consume(buffered);
    loop {
        match reader.get_mut().read(&mut sink) {
            Ok(0) => return,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return,
        }
    }
}

/// C: none (Rust-only). The legacy one-line protocol: the line is a query
/// sequence named `query`, searched against the first sequence database
/// (or the HMM database when no sequence database is loaded).
fn legacy_command(state: &ServerState, request: &str) -> Result<SearchCommand, ClientError> {
    let seq = request.trim().to_string();
    let dsq = Alphabet::amino()
        .digitize_checked(seq.as_bytes())
        .map_err(|_| ClientError::new(ESL_EFORMAT, "Error parsing FASTA sequence"))?;
    if dsq.len() <= 2 {
        return Err(ClientError::new(
            ESL_EFORMAT,
            "Error zero length FASTA sequence",
        ));
    }
    let (cmd, option) = if state.seq.is_some() {
        (HMMD_CMD_SEARCH, "--seqdb 1")
    } else {
        (HMMD_CMD_SCAN, "--hmmdb 1")
    };
    Ok(SearchCommand {
        cmd,
        dbx: 0,
        inx: 0,
        cnt: 0,
        opts_line: format!("hmmpgmd {option}\n"),
        query: ClientQuery::Sequence {
            name: "query".to_string(),
            desc: String::new(),
            seq,
        },
        options: SearchOptions::default(),
        ranges: None,
    })
}

/// C: none (Rust-only). Answer a legacy line query: `HITS <n>`, then the
/// name and bit score of each reported target, best first, then `//`.
fn write_legacy_hits(stream: &mut TcpStream, reply: &[u8]) -> std::io::Result<()> {
    let payload = reply.get(HMMD_SEARCH_STATUS_SIZE..).unwrap_or_default();
    let (_, hits) = parse_search_payload(payload)?;
    let reported: Vec<_> = hits
        .iter()
        .filter(|hit| hit.flags & C_IS_REPORTED != 0)
        .collect();
    writeln!(stream, "HITS {}", reported.len())?;
    for hit in reported {
        writeln!(
            stream,
            "{}\t{}",
            serialized_hit_name(&hit.bytes)?,
            hmmer_pure_rs::output::fmt_score(hit.score)
        )?;
    }
    writeln!(stream, "//")
}

/// C: clientside_thread and clientside_loop (hmmer/src/hmmdmstr.c). In C a
/// client's thread keeps reading after it queues a command; when `read()`
/// returns 0 or fails (`clientside_loop`, lines 1096-1101) the thread calls
/// `esl_stack_DiscardSelected()` (line 1385) and drops every command that
/// client still has queued. Here the client thread is waiting for the reply,
/// so the dispatcher checks the socket instead when it dequeues the search:
/// end of stream or a socket error means the client hung up.
///
/// A client that only shut down its write side cannot be told apart from
/// one that closed the connection, so its queued search is dropped too, as
/// C does once its read returns 0.
fn client_has_hung_up(client: &TcpStream) -> bool {
    if client.set_nonblocking(true).is_err() {
        return true;
    }
    let mut byte = [0u8; 1];
    let peeked = client.peek(&mut byte);
    // The client thread writes the reply through this socket; if blocking
    // mode cannot be restored, treat the connection as lost.
    if client.set_nonblocking(false).is_err() {
        return true;
    }
    match peeked {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => !matches!(
            e.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
        ),
    }
}

/// What a worker sends back for its share of a search (C: the
/// `HMMD_SEARCH_STATS` and hit list of `send_results` in hmmdwrkr.c).
struct WorkerReply {
    stats: WireStats,
    hits: Vec<SearchHit>,
}

/// One process's search time, matching Easel's process and child CPU ticks.
struct SearchClock {
    started: Instant,
    #[cfg(unix)]
    cpu_start: Option<[i128; 2]>,
}

impl SearchClock {
    fn start() -> Self {
        Self {
            started: Instant::now(),
            #[cfg(unix)]
            cpu_start: process_cpu_ticks(),
        }
    }

    fn finish(self, stats: &mut WireStats) {
        stats.elapsed = self.started.elapsed().as_secs_f64();
        #[cfg(unix)]
        if let (Some(start), Some(end)) = (self.cpu_start, process_cpu_ticks()) {
            // SAFETY: this POSIX clock frequency query takes no pointers.
            let frequency = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
            if frequency > 0 {
                stats.user = (end[0] - start[0]).max(0) as f64 / frequency as f64;
                stats.sys = (end[1] - start[1]).max(0) as f64 / frequency as f64;
            }
        }
    }
}

#[cfg(unix)]
fn process_cpu_ticks() -> Option<[i128; 2]> {
    let mut ticks = std::mem::MaybeUninit::<libc::tms>::uninit();
    // SAFETY: on success, POSIX times initializes the supplied tms structure.
    unsafe {
        // clock_t is signed on Linux and unsigned on macOS; `!0` is (clock_t)-1 on both.
        if libc::times(ticks.as_mut_ptr()) == !0 {
            return None;
        }
        let ticks = ticks.assume_init();
        Some([
            i128::from(ticks.tms_utime) + i128::from(ticks.tms_cutime),
            i128::from(ticks.tms_stime) + i128::from(ticks.tms_cstime),
        ])
    }
}

/// C: process_SearchCmd (hmmer/src/hmmdwrkr.c): search the share
/// `inx..inx+cnt` of the database `command` names.
///
/// C splits the share into blocks that its `ncpus` threads take in turn;
/// each thread reports its hits in the order it searched them, and the
/// threads' lists are concatenated. This port searches the share in
/// parallel but reproduces that order, assuming thread `t` takes blocks
/// `t`, `t + ncpus`, ... (C's threads race for blocks; the result is the
/// same whenever each thread gets at most one block).
fn worker_search(
    state: &ServerState,
    command: &SearchCommand,
    inx: usize,
    cnt: usize,
) -> Result<WorkerReply, String> {
    if command.cmd == HMMD_CMD_SCAN {
        let cache = state
            .hmm
            .as_ref()
            .ok_or_else(|| "No HMM database has been loaded into the daemon. \n".to_string())?;
        scan_hmmdb_share(cache, command, inx, cnt, &state.pool, state.ncpus)
    } else {
        let cache = state.seq.as_ref().ok_or_else(|| {
            "Specified sequence database has not been loaded into the daemon. \n".to_string()
        })?;
        search_seqdb_share(cache, command, inx, cnt, &state.pool, state.ncpus)
    }
}

/// C: the block schedule shared by search_thread and scan_thread
/// (hmmer/src/hmmdwrkr.c) for a share of `cnt` targets: the blocks
/// `(start, len)` in the order the threads take them.
fn c_worker_blocks(cnt: usize, ncpus: usize) -> Vec<(usize, usize)> {
    let ncpus = ncpus.max(1);
    let mut blk_size = 5000usize;
    let mut limit = cnt * 2 / 3;
    if cnt / ncpus / blk_size < 4 {
        blk_size /= 5;
        if cnt / ncpus / blk_size < 4 {
            blk_size = cnt / ncpus + 1;
            limit = cnt * 2;
        }
    }
    let mut blocks = Vec::new();
    let mut current = 0usize;
    while current < cnt {
        let inx = current;
        let mut blksz = blk_size;
        if inx > limit {
            blksz /= 5;
            if blksz < 1000 {
                limit = cnt * 2;
            } else {
                limit = inx + (cnt - inx) * 2 / 3;
            }
        }
        let blksz = blksz.max(1);
        blk_size = blksz;
        current += blksz;
        blocks.push((inx, blksz.min(cnt - inx)));
    }
    blocks
}

/// C: none (Rust-only). The share's positions grouped by thread: for each
/// thread in turn, the positions of its blocks in the order it searches
/// them (see [`worker_search`]).
fn c_thread_order(cnt: usize, ncpus: usize) -> Vec<Vec<usize>> {
    let ncpus = ncpus.max(1);
    let mut threads = vec![Vec::new(); ncpus];
    for (b, (start, len)) in c_worker_blocks(cnt, ncpus).into_iter().enumerate() {
        threads[b % ncpus].extend(start..start + len);
    }
    threads
}

/// C: search_thread (hmmer/src/hmmdwrkr.c): the query against the
/// sequences at list positions `inx..inx+cnt` of database `dbx` that are
/// within `--seqdb_ranges`.
///
/// C reuses one target object per thread and only replaces its description
/// when a sequence has one, so a sequence cached without a description
/// reports the previous sequence's description from the same thread; this
/// is reproduced.
fn search_seqdb_share(
    cache: &SeqCache,
    command: &SearchCommand,
    inx: usize,
    cnt: usize,
    pool: &rayon::ThreadPool,
    ncpus: usize,
) -> Result<WorkerReply, String> {
    let db = cache.dbs.get(command.dbx).ok_or_else(|| {
        "Specified sequence database has not been loaded into the daemon. \n".to_string()
    })?;
    let start = inx.min(db.list.len());
    let end = inx.saturating_add(cnt).min(db.list.len());
    let share = &db.list[start..end];

    // The targets in C's order, each with the description C reports.
    let mut targets: Vec<(usize, &str)> = Vec::with_capacity(share.len());
    for thread in c_thread_order(share.len(), ncpus) {
        let mut desc = "";
        for pos in thread {
            let file_index = share[pos];
            if !db_index_is_in_ranges(file_index + 1, command.ranges.as_deref()) {
                continue;
            }
            if let Some(d) = &cache.descs[file_index] {
                desc = d;
            }
            targets.push((file_index, desc));
        }
    }

    let options = &command.options;
    let z = options.z.unwrap_or(db.k as f64);
    let mut search = hmmer_pure_rs::SearchOptions::default();
    search.pipeline = hmmpgmd_pipeline_options(options);
    // C's worker pipeline keeps hits whose E-value with Z = K passes -E.
    search.pipeline.database_size = Some(if z > 0.0 { z } else { f64::MIN_POSITIVE });
    search.threads = 0;
    let mut searcher = match &command.query {
        ClientQuery::Sequence { name, desc, seq } => {
            let mut query = Sequence::from_text(name.as_str(), seq.as_bytes(), &cache.abc)
                .map_err(|e| e.to_string())?;
            query.desc = desc.clone();
            let builder = SequenceModelBuilder::new(
                AlphabetType::Amino,
                &sequence_scoring(options),
                options.seed,
            )
            .map_err(|e| crate::subcmd::error_detail(&e))?;
            pool.install(|| Searcher::for_sequence_cli(&query, &builder, search))
        }
        ClientQuery::Hmm(hmm) => {
            if hmm.abc_type != AlphabetType::Amino {
                return Err("Only amino HMM queries can search a protein sequence database".into());
            }
            let mut hmm = hmm.clone();
            // C: search_thread (hmmer/src/hmmdwrkr.c) ignores the failure of
            // p7_pli_NewModel when the query lacks the requested cutoff,
            // and the pipeline keeps the bit score thresholds of 0 that
            // p7_pipeline_Create set for --cut_ga/--cut_tc/--cut_nc.
            if let Some(slot) = model_cutoff_slot(options.bit_cutoff) {
                if hmm.cutoff[slot] == CUTOFF_UNSET {
                    hmm.cutoff[slot] = 0.0;
                    hmm.cutoff[slot + 1] = 0.0;
                }
            }
            Searcher::for_cli(hmm, search)
        }
    }
    .map_err(|e| crate::subcmd::error_detail(&e))?;
    let shard = pool
        .install(|| {
            searcher.search_shard(
                targets
                    .iter()
                    .enumerate()
                    .map(|(pos, &(file_index, _))| (pos as u64 + 1, &cache.seqs[file_index])),
            )
        })
        .map_err(|e| crate::subcmd::error_detail(&e))?;
    let hmm = searcher.hmm();
    let mut hits = Vec::with_capacity(shard.hits().hits.len());
    for hit in &shard.hits().hits {
        let Some(&(file_index, desc)) = usize::try_from(hit.seqidx)
            .ok()
            .and_then(|pos| pos.checked_sub(1))
            .and_then(|pos| targets.get(pos))
        else {
            continue;
        };
        let target = &cache.seqs[file_index];
        hits.push(SearchHit::from_pipeline_hit(
            hit,
            HitNames {
                name: &target.name,
                acc: "",
                desc,
                hmm_name: &hmm.name,
                seq_name: &target.name,
                seq_acc: "",
                seq_desc: desc,
            },
            hmm,
            target.n,
            options,
        ));
    }
    let stats = shard.stats();
    Ok(WorkerReply {
        stats: WireStats {
            z,
            domz: options.domz.unwrap_or(0.0),
            z_setby: u8::from(options.z.is_some()),
            domz_setby: u8::from(options.domz.is_some()),
            // Each thread starts the model once and counts no sequences.
            nmodels: ncpus as u64,
            nseqs: 0,
            n_past_msv: stats.past_msv,
            n_past_bias: stats.past_bias,
            n_past_vit: stats.past_viterbi,
            n_past_fwd: stats.past_forward,
            nhits: hits.len() as u64,
            ..WireStats::default()
        },
        hits,
    })
}

/// C: scan_thread (hmmer/src/hmmdwrkr.c): the query sequence against the
/// models at positions `inx..inx+cnt`.
///
/// C's pipeline counts the models each thread has started as the search
/// space, so a hit is kept when its E-value over that count passes `-E`.
fn scan_hmmdb_share(
    cache: &HmmCache,
    command: &SearchCommand,
    inx: usize,
    cnt: usize,
    pool: &rayon::ThreadPool,
    ncpus: usize,
) -> Result<WorkerReply, String> {
    let ClientQuery::Sequence {
        name: query_name,
        desc: query_desc,
        seq,
    } = &command.query
    else {
        return Err("A HMM cannot be used to search a hmm database".to_string());
    };
    let options = &command.options;
    // A search that panicked while holding the lock leaves the scanner
    // usable: each request sets its own pipeline options before scanning.
    let mut scanner = cache
        .scanner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut query = Sequence::from_text(query_name.as_str(), seq.as_bytes(), scanner.alphabet())
        .map_err(|e| e.to_string())?;
    query.desc = query_desc.clone();
    let start = inx.min(cache.n);
    let end = inx.saturating_add(cnt).min(cache.n);
    let scanner: &mut Scanner = &mut scanner;
    let (shard_hits, past) = match model_cutoff_slot(options.bit_cutoff) {
        Some(slot)
            if scanner.database().hmms().iter().any(|hmm| {
                hmm.cutoff[slot] == CUTOFF_UNSET || hmm.cutoff[slot + 1] == CUTOFF_UNSET
            }) =>
        {
            scan_with_missing_cutoffs(scanner, &query, start..end, options, slot, pool)?
        }
        _ => {
            let mut pipeline = hmmpgmd_pipeline_options(options);
            // Admit every hit here; C's running search space is applied below.
            pipeline.database_size = Some(options.z.unwrap_or(f64::MIN_POSITIVE));
            scanner
                .set_pipeline_options_for_cli(pipeline)
                .map_err(|e| crate::subcmd::error_detail(&e))?;
            let shard = pool
                .install(|| scanner.scan_shard(&query, start..end))
                .map_err(|e| crate::subcmd::error_detail(&e))?;
            let stats = shard.stats();
            let past = [
                stats.past_msv,
                stats.past_bias,
                stats.past_viterbi,
                stats.past_forward,
            ];
            (shard.into_hits().hits, past)
        }
    };

    // Each model's thread, its rank in C's output order, and the number of
    // models its thread has started by then.
    let mut place = vec![(0usize, 0usize); end - start];
    let mut rank = 0usize;
    for thread in c_thread_order(end - start, ncpus) {
        for (started, pos) in thread.into_iter().enumerate() {
            place[pos] = (rank, started + 1);
            rank += 1;
        }
    }
    let by_e = options.t.is_none() && options.bit_cutoff == BitCutoff::None;
    let hmms = scanner.database().hmms();
    let mut ranked = Vec::new();
    for hit in &shard_hits {
        let Some(index) = usize::try_from(hit.seqidx).ok() else {
            continue;
        };
        let (Some(hmm), Some(&(rank, started))) = (
            hmms.get(index),
            index.checked_sub(start).and_then(|p| place.get(p)),
        ) else {
            continue;
        };
        // C: p7_pli_TargetReportable with pli->Z = models started.
        let reportable = hit.lnp.exp() * started as f64 <= options.e_value_threshold;
        if by_e && options.z.is_none() && !reportable {
            continue;
        }
        ranked.push((
            rank,
            SearchHit::from_pipeline_hit(
                hit,
                HitNames {
                    name: &hmm.name,
                    acc: hmm.acc.as_deref().unwrap_or(""),
                    desc: hmm.desc.as_deref().unwrap_or(""),
                    hmm_name: &hmm.name,
                    seq_name: query_name,
                    seq_acc: "",
                    seq_desc: query_desc,
                },
                hmm,
                query.n,
                options,
            ),
        ));
    }
    ranked.sort_by_key(|(rank, _)| *rank);
    let hits: Vec<SearchHit> = ranked.into_iter().map(|(_, hit)| hit).collect();
    let nmodels = (end - start) as u64;
    Ok(WorkerReply {
        stats: WireStats {
            z: options.z.unwrap_or(nmodels as f64),
            domz: options.domz.unwrap_or(0.0),
            z_setby: u8::from(options.z.is_some()),
            domz_setby: u8::from(options.domz.is_some()),
            nmodels,
            // Each thread starts the query sequence once.
            nseqs: ncpus as u64,
            n_past_msv: past[0],
            n_past_bias: past[1],
            n_past_vit: past[2],
            n_past_fwd: past[3],
            nhits: hits.len() as u64,
            ..WireStats::default()
        },
        hits,
    })
}

/// The `hmm.cutoff` slot of the first score of a model-specific cutoff
/// (`--cut_ga`, `--cut_tc`, `--cut_nc`); the second score follows it.
fn model_cutoff_slot(cutoff: BitCutoff) -> Option<usize> {
    match cutoff {
        BitCutoff::None => None,
        BitCutoff::GA => Some(P7_GA1),
        BitCutoff::TC => Some(P7_TC1),
        BitCutoff::NC => Some(P7_NC1),
    }
}

/// C: scan_thread (hmmer/src/hmmdwrkr.c) with `--cut_ga`/`--cut_tc`/
/// `--cut_nc` on a database where some model lacks that cutoff.
///
/// C's scan pipeline loads a model's cutoffs once the model has passed the
/// MSV and bias filters (`p7_pli_NewModelThresholds` in `p7_Pipeline`). For
/// a model without them that call fails; the worker ignores the failure,
/// so the model is counted past MSV and bias and gives no hit, and the
/// search goes on. The library's scanner refuses such a database up front,
/// so this scans without model cutoffs, admitting every hit, and applies
/// each model's cutoffs here as C's pipeline does: a hit is kept when its
/// score reaches the first cutoff (it is then reported and included), and
/// a domain is reported and included when its score reaches the second.
fn scan_with_missing_cutoffs(
    scanner: &mut Scanner,
    query: &Sequence,
    models: std::ops::Range<usize>,
    options: &SearchOptions,
    slot: usize,
    pool: &rayon::ThreadPool,
) -> Result<(Vec<Hit>, [u64; 4]), String> {
    let mut pipeline = hmmpgmd_pipeline_options(options);
    pipeline.model_cutoff = None;
    pipeline.report = Threshold::Evalue(options.e_value_threshold);
    pipeline.database_size = Some(f64::MIN_POSITIVE);
    scanner
        .set_pipeline_options_for_cli(pipeline)
        .map_err(|e| crate::subcmd::error_detail(&e))?;
    let has_cutoff = |index: usize| {
        scanner
            .database()
            .hmms()
            .get(index)
            .is_some_and(|hmm| hmm.cutoff[slot] != CUTOFF_UNSET)
    };
    // Runs of consecutive models that do or do not have the cutoff.
    let mut runs: Vec<(std::ops::Range<usize>, bool)> = Vec::new();
    for index in models {
        let with = has_cutoff(index);
        match runs.last_mut() {
            Some((run, run_with)) if *run_with == with && run.end == index => run.end += 1,
            _ => runs.push((index..index + 1, with)),
        }
    }
    let mut hits = Vec::new();
    let mut past = [0u64; 4];
    for (run, with) in runs {
        let shard = pool
            .install(|| scanner.scan_shard(query, run))
            .map_err(|e| crate::subcmd::error_detail(&e))?;
        let stats = shard.stats();
        past[0] += stats.past_msv;
        past[1] += stats.past_bias;
        if !with {
            continue;
        }
        past[2] += stats.past_viterbi;
        past[3] += stats.past_forward;
        let hmms = scanner.database().hmms();
        for mut hit in shard.into_hits().hits {
            let Some(hmm) = usize::try_from(hit.seqidx)
                .ok()
                .and_then(|index| hmms.get(index))
            else {
                continue;
            };
            let (t, dom_t) = (f64::from(hmm.cutoff[slot]), f64::from(hmm.cutoff[slot + 1]));
            // C: p7_pli_TargetReportable, then TargetIncludable (incT = T).
            if f64::from(hit.score) < t {
                continue;
            }
            hit.flags |= P7_IS_REPORTED | P7_IS_INCLUDED;
            for dom in &mut hit.dcl {
                let passes = f64::from(dom.bitscore) >= dom_t;
                dom.is_reported = passes;
                dom.is_included = passes;
            }
            hits.push(hit);
        }
    }
    Ok((hits, past))
}

/// C: none (Rust-only). The score system for a sequence query from the
/// request's `--mx`/`--mxfile`, `--popen`, `--pextend` and calibration
/// options (C: search_thread in hmmer/src/hmmdwrkr.c).
fn sequence_scoring(options: &SearchOptions) -> SequenceScoring {
    let mut scoring = SequenceScoring::protein();
    scoring.matrix = match &options.mxfile {
        Some(path) => ScoreMatrixSource::File(PathBuf::from(path)),
        None => ScoreMatrixSource::Builtin(options.mx.clone()),
    };
    scoring.popen = options.popen;
    scoring.pextend = options.pextend;
    scoring.calibration.em_l = options.em_l;
    scoring.calibration.em_n = options.em_n;
    scoring.calibration.ev_l = options.ev_l;
    scoring.calibration.ev_n = options.ev_n;
    scoring.calibration.ef_l = options.ef_l;
    scoring.calibration.ef_n = options.ef_n;
    scoring.calibration.eft = options.eft;
    scoring
}

/// The search options of one hmmpgmd request as pipeline options (C: the
/// request's `go` options read by `p7_pipeline_Create` in the daemon worker).
fn hmmpgmd_pipeline_options(options: &SearchOptions) -> PipelineOptions {
    let threshold = |bits: Option<f64>, evalue: f64| match bits {
        Some(t) => Threshold::Bits(t),
        None => Threshold::Evalue(evalue),
    };
    let mut opts = PipelineOptions::hmmsearch();
    opts.report = threshold(options.t, options.e_value_threshold);
    opts.domain_report = threshold(options.dom_t, options.dom_e_value_threshold);
    opts.include = threshold(options.inc_t, options.inc_e);
    opts.domain_include = threshold(options.inc_dom_t, options.inc_dome);
    opts.model_cutoff = match options.bit_cutoff {
        BitCutoff::None => None,
        BitCutoff::GA => Some(ModelCutoff::Gathering),
        BitCutoff::TC => Some(ModelCutoff::Trusted),
        BitCutoff::NC => Some(ModelCutoff::Noise),
    };
    opts.database_size = options.z;
    opts.domain_database_size = options.domz;
    opts.f1 = options.f1;
    opts.f2 = options.f2;
    opts.f3 = options.f3;
    opts.max_sensitivity = options.max;
    opts.bias_filter = !options.nobias;
    opts.null2 = !options.nonull2;
    opts.seed = options.seed;
    opts
}

/// C: hmmpgmd_IsWithinRanges (hmmer/src/hmmdutils.c); no ranges means the
/// whole database.
fn db_index_is_in_ranges(index: usize, ranges: Option<&[DbRange]>) -> bool {
    ranges
        .map(|ranges| {
            ranges
                .iter()
                .any(|range| index >= range.start && index <= range.end)
        })
        .unwrap_or(true)
}

fn bind_listener(host: &str, port: u16, role: &str, backlog: usize) -> TcpListener {
    let addr = format!("{}:{}", host, port);
    let ip = host.parse::<std::net::Ipv4Addr>().unwrap_or_else(|e| {
        eprintln!("Cannot parse bind address {}: {}", host, e);
        std::process::exit(1);
    });
    let backlog = backlog.min(i32::MAX as usize) as i32;
    let socket =
        Socket::new(SocketDomain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap_or_else(|e| {
            eprintln!("Cannot create socket for {}: {}", addr, e);
            std::process::exit(1);
        });
    if let Err(e) = socket.set_reuse_address(true) {
        eprintln!("Cannot set SO_REUSEADDR on {}: {}", addr, e);
        std::process::exit(1);
    }
    let sockaddr = SockAddr::from(SocketAddrV4::new(ip, port));
    socket.bind(&sockaddr).unwrap_or_else(|e| {
        eprintln!("Cannot bind to {}: {}", addr, e);
        std::process::exit(1);
    });
    socket.listen(backlog).unwrap_or_else(|e| {
        eprintln!("Cannot listen on {}: {}", addr, e);
        std::process::exit(1);
    });
    let listener = TcpListener::from(socket);
    eprintln!("Listening for {role} connections on {addr} (backlog {backlog})");
    listener
}

/// Read one client request: an `@`/`!` command block through its `//` line,
/// or one legacy line. The request may hold at most
/// `MAX_HMMPGMD_SEARCH_BODY` bytes (a longer one is `InvalidData`); bytes
/// that are not UTF-8 are replaced, so they fail as illegal residues.
fn read_client_request_from_reader(reader: &mut impl BufRead) -> std::io::Result<String> {
    let mut remaining = MAX_HMMPGMD_SEARCH_BODY;
    let first = read_client_line(reader, &mut remaining)?;
    if first.trim_start().starts_with('@') || first.trim_start().starts_with('!') {
        let mut request = first;
        loop {
            let line = read_client_line(reader, &mut remaining)?;
            if line.is_empty() {
                break;
            }
            let done = line.trim_end() == "//";
            request.push_str(&line);
            if done {
                break;
            }
        }
        Ok(request)
    } else {
        Ok(first.trim().to_string())
    }
}

/// One line of a client request, counted against the request's `remaining`
/// byte budget; empty at end of stream.
fn read_client_line(reader: &mut impl BufRead, remaining: &mut usize) -> std::io::Result<String> {
    let mut line = Vec::new();
    let limit = u64::try_from(*remaining).unwrap_or(u64::MAX);
    let n = reader.by_ref().take(limit).read_until(b'\n', &mut line)?;
    if n >= *remaining && line.last() != Some(&b'\n') {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("client request is too large: more than {MAX_HMMPGMD_SEARCH_BODY} bytes"),
        ));
    }
    *remaining -= n;
    Ok(String::from_utf8_lossy(&line).into_owned())
}

/// The merged results of one search (C: SEARCH_RESULTS in hmmdmstr.c).
#[derive(Default)]
struct Gathered {
    stats: WireStats,
    hits: Vec<WireHit>,
}

impl Gathered {
    /// C: the per-worker part of gather_results (hmmer/src/hmmdmstr.c): sum
    /// the counts, take the search-space sizes, append the hits.
    fn add(&mut self, stats: WireStats, hits: Vec<WireHit>) {
        // C sums in uint64_t; a counter that overflows wraps there too.
        let total = &mut self.stats;
        total.nhits = total.nhits.wrapping_add(stats.nhits);
        total.nreported = total.nreported.wrapping_add(stats.nreported);
        total.nincluded = total.nincluded.wrapping_add(stats.nincluded);
        total.n_past_msv = total.n_past_msv.wrapping_add(stats.n_past_msv);
        total.n_past_bias = total.n_past_bias.wrapping_add(stats.n_past_bias);
        total.n_past_vit = total.n_past_vit.wrapping_add(stats.n_past_vit);
        total.n_past_fwd = total.n_past_fwd.wrapping_add(stats.n_past_fwd);
        total.z_setby = stats.z_setby;
        total.domz_setby = stats.domz_setby;
        total.domz = stats.domz;
        total.z = stats.z;
        self.hits.extend(hits);
    }
}

/// C: process_search (hmmer/src/hmmdmstr.c): run one search on the
/// workers and send the merged, thresholded result (`forward_results`).
/// The reply is the whole message: status, stats and hits.
///
/// Rust extension: when no worker is connected, or the workers fail where C
/// would answer "Errors running search", the master searches the database
/// itself, as one worker with the default thread count.
fn run_client_search(
    state: &ServerState,
    worker_pool: &WorkerPool,
    command: &SearchCommand,
) -> Result<Vec<u8>, ClientError> {
    let total = match command.cmd {
        HMMD_CMD_SEARCH => match &state.seq {
            Some(cache) if command.dbx < cache.dbs.len() => cache.dbs[command.dbx].count,
            _ => {
                return Err(ClientError::new(
                    ESL_FAIL,
                    "Specified sequence database has not been loaded into the daemon. \n",
                ))
            }
        },
        _ => match &state.hmm {
            Some(cache) => cache.n,
            None => {
                return Err(ClientError::new(
                    ESL_FAIL,
                    "No HMM database has been loaded into the daemon. \n",
                ))
            }
        },
    };
    let clock = SearchClock::start();
    let mut gathered = match search_on_workers(state, worker_pool, command, total)? {
        Some(gathered) => gathered,
        None => search_locally(state, command, total)?,
    };
    clock.finish(&mut gathered.stats);
    Ok(forward_results(state, command, gathered))
}

/// C: the database split of process_search (hmmer/src/hmmdmstr.c).
///
/// Splits the `cnt` targets left from list position `inx` into `workers`
/// shares `(inx, cnt)`. With `--seqdb_ranges`, `cnt` counts the targets in
/// range and each share is the run of list positions holding its part of
/// them; like C, positions are tested in the cache's global list.
struct ShareSplitter<'a> {
    ranges: Option<&'a [DbRange]>,
    list: &'a [usize],
}

impl ShareSplitter<'_> {
    /// C: the `hmmpgmd_IsWithinRanges(args->seq_db->list[i].idx, ...)` test.
    fn in_range(&self, pos: usize) -> bool {
        self.list
            .get(pos)
            .is_some_and(|&f| db_index_is_in_ranges(f + 1, self.ranges))
    }

    /// The number of targets to search among the first `total` positions.
    fn count(&self, total: usize) -> usize {
        match self.ranges {
            Some(_) => (0..total).filter(|&i| self.in_range(i)).count(),
            None => total,
        }
    }

    fn split(&self, mut inx: usize, mut cnt: usize, workers: usize) -> Vec<(usize, usize)> {
        let mut shares = Vec::with_capacity(workers);
        let mut ready = workers;
        while ready > 0 {
            let start = inx;
            let len;
            if self.ranges.is_some() {
                let goal = cnt / ready;
                let mut curr = 0;
                let mut n = 0;
                while curr < goal && inx < self.list.len() {
                    if self.in_range(inx) {
                        curr += 1;
                    }
                    n += 1;
                    inx += 1;
                }
                len = n;
                cnt -= curr;
            } else {
                len = cnt / ready;
                inx += len;
                cnt -= len;
            }
            shares.push((start, len));
            ready -= 1;
        }
        shares
    }
}

/// C: none (Rust-only). The splitter for `command`'s database.
fn share_splitter<'a>(state: &'a ServerState, command: &'a SearchCommand) -> ShareSplitter<'a> {
    let ranges = if command.cmd == HMMD_CMD_SEARCH {
        command.ranges.as_deref()
    } else {
        None
    };
    ShareSplitter {
        ranges,
        list: state
            .seq
            .as_ref()
            .map(|cache| cache.list.as_slice())
            .unwrap_or_default(),
    }
}

/// C: the worker loop of process_search (hmmer/src/hmmdmstr.c): send each
/// connected worker its share, gather the replies, and give the share of a
/// worker that failed to the others once. `None` when there is no worker,
/// or the search could not be completed on them.
fn search_on_workers(
    state: &ServerState,
    worker_pool: &WorkerPool,
    command: &SearchCommand,
    total: usize,
) -> Result<Option<Gathered>, ClientError> {
    let splitter = share_splitter(state, command);
    let mut cnt = splitter.count(total);
    let mut inx = 0;
    let body = worker_request_body(command);
    let mut gathered = Gathered::default();
    let mut tries = 0;
    loop {
        let workers = std::mem::take(&mut *lock_worker_pool(worker_pool));
        if workers.is_empty() {
            return Ok(None);
        }
        let shares = splitter.split(inx, cnt, workers.len());
        let (outcomes, mut survivors) = run_worker_shares(workers, command.cmd, &body, &shares);
        lock_worker_pool(worker_pool).append(&mut survivors);
        let mut errors = 0;
        let mut failed_share = (0, 0);
        for (outcome, share) in outcomes.into_iter().zip(shares) {
            match outcome {
                WorkerOutcome::Done(stats, hits) => gathered.add(stats, hits),
                WorkerOutcome::Error(message) => {
                    return Err(ClientError::new(ESL_FAIL, message));
                }
                WorkerOutcome::Failed => {
                    errors += 1;
                    failed_share = share;
                }
            }
        }
        if errors == 0 {
            return Ok(Some(gathered));
        }
        tries += 1;
        if errors > 1 || tries >= 2 {
            eprintln!("Errors running search on the workers; searching locally");
            return Ok(None);
        }
        (inx, cnt) = failed_share;
    }
}

/// C: none (Rust-only). Run the search in this process, as the only worker.
fn search_locally(
    state: &ServerState,
    command: &SearchCommand,
    total: usize,
) -> Result<Gathered, ClientError> {
    let splitter = share_splitter(state, command);
    let (inx, cnt) = splitter
        .split(0, splitter.count(total), 1)
        .first()
        .copied()
        .unwrap_or((0, 0));
    let reply =
        worker_search(state, command, inx, cnt).map_err(|m| ClientError::new(ESL_FAIL, m))?;
    let payload = serialize_worker_reply(&reply);
    let (stats, hits) =
        parse_search_payload(&payload).map_err(|e| ClientError::new(ESL_FAIL, e.to_string()))?;
    let mut gathered = Gathered::default();
    gathered.add(stats, hits);
    Ok(gathered)
}

/// What one worker did with its share.
enum WorkerOutcome {
    /// Its stats and hits.
    Done(WireStats, Vec<WireHit>),
    /// Rust worker extension: an error reply; the worker stays connected.
    Error(String),
    /// The connection failed, or the reply was malformed; the worker is
    /// dropped.
    Failed,
}

/// C: workerside_loop (hmmer/src/hmmdmstr.c): send every worker its share
/// (`inx`, `cnt` patched into the command), then read the replies. Returns
/// one outcome per share and the workers still connected.
fn run_worker_shares(
    workers: Vec<WorkerConnection>,
    cmd: u32,
    body: &[u8],
    shares: &[(usize, usize)],
) -> (Vec<WorkerOutcome>, Vec<WorkerConnection>) {
    let mut sent = Vec::with_capacity(workers.len());
    for (mut worker, &(inx, cnt)) in workers.into_iter().zip(shares) {
        let mut request = body.to_vec();
        write_u32_ne(&mut request, 8, inx.min(u32::MAX as usize) as u32);
        write_u32_ne(&mut request, 12, cnt.min(u32::MAX as usize) as u32);
        let ok = match send_worker_request(&mut worker.stream, cmd, &request) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("Dropping failed worker connection: {e}");
                false
            }
        };
        sent.push((worker, ok));
    }
    let mut outcomes = Vec::with_capacity(sent.len());
    let mut survivors = Vec::with_capacity(sent.len());
    for (mut worker, ok) in sent {
        if !ok {
            outcomes.push(WorkerOutcome::Failed);
            continue;
        }
        match read_worker_reply(&mut worker.stream) {
            Ok(Ok(payload)) => match parse_search_payload(&payload) {
                Ok((stats, hits)) => {
                    outcomes.push(WorkerOutcome::Done(stats, hits));
                    survivors.push(worker);
                }
                Err(e) => {
                    eprintln!("Dropping failed worker connection: {e}");
                    outcomes.push(WorkerOutcome::Failed);
                }
            },
            Ok(Err(message)) => {
                outcomes.push(WorkerOutcome::Error(message));
                survivors.push(worker);
            }
            Err(e) => {
                eprintln!("Dropping failed worker connection: {e}");
                outcomes.push(WorkerOutcome::Failed);
            }
        }
    }
    (outcomes, survivors)
}

/// C: the `HMMD_SEARCH_CMD` that clientside_loop (hmmer/src/hmmdmstr.c)
/// builds for the workers, after its header: `db_inx`, `db_type`, `inx`,
/// `cnt`, `query_type`, `query_length`, `opts_length` (native order), the
/// options line, the query, and the padding of C's `HMMD_COMMAND` union.
/// `inx` and `cnt` are zero; each worker's share is patched in.
fn worker_request_body(command: &SearchCommand) -> Vec<u8> {
    let opts = command.opts_line.as_bytes();
    let (query_type, query_length, query) = match &command.query {
        ClientQuery::Sequence { name, desc, seq } => (
            HMMD_SEQUENCE,
            // C `seq->n + 2`: the residues with both sentinels.
            Alphabet::amino().digitize(seq.as_bytes()).len(),
            serialize_hmmd_sequence_query(name, desc, seq),
        ),
        ClientQuery::Hmm(hmm) => (HMMD_HMM, hmm.m, serialize_hmmd_hmm_query(hmm)),
    };
    let mut body = Vec::with_capacity(
        HMMD_SEARCH_CMD_FIXED_SIZE
            + opts.len()
            + 1
            + query.len()
            + C_HMMD_COMMAND_SEARCH_PADDING_SIZE,
    );
    for value in [
        command.dbx.min(u32::MAX as usize) as u32,
        0,
        0,
        0,
        query_type,
        query_length.min(u32::MAX as usize) as u32,
        (opts.len() + 1).min(u32::MAX as usize) as u32,
    ] {
        body.extend_from_slice(&value.to_ne_bytes());
    }
    body.extend_from_slice(opts);
    body.push(0);
    body.extend_from_slice(&query);
    body.extend(std::iter::repeat_n(0, C_HMMD_COMMAND_SEARCH_PADDING_SIZE));
    body
}

fn serialize_hmmd_sequence_query(name: &str, desc: &str, seq: &str) -> Vec<u8> {
    let abc = Alphabet::amino();
    let dsq = abc.digitize(seq.as_bytes());
    let mut query = Vec::with_capacity(name.len() + desc.len() + dsq.len() + 2);
    query.extend_from_slice(name.as_bytes());
    query.push(0);
    query.extend_from_slice(desc.as_bytes());
    query.push(0);
    query.extend_from_slice(&dsq);
    query
}

fn serialize_hmmd_hmm_query(hmm: &Hmm) -> Vec<u8> {
    let mut query = vec![0u8; C_P7_HMM_SHELL_SIZE];
    let mut pointer_fixups = Vec::new();
    write_i32_ne(&mut query, 0, hmm.m.min(i32::MAX as usize) as i32);
    write_i32_ne(&mut query, 104, hmm.nseq);
    write_f32_ne(&mut query, 108, hmm.eff_nseq);
    write_i32_ne(&mut query, 112, hmm.max_length);
    write_u32_ne(&mut query, 136, hmm.checksum);
    for (idx, value) in hmm.evparam.iter().enumerate() {
        write_f32_ne(&mut query, 140 + idx * 4, *value);
    }
    for (idx, value) in hmm.cutoff.iter().enumerate() {
        write_f32_ne(&mut query, 164 + idx * 4, *value);
    }
    for (idx, value) in hmm.compo.iter().enumerate() {
        write_f32_ne(&mut query, 188 + idx * 4, *value);
    }
    record_hmmd_hmm_pointer(&mut pointer_fixups, 280, true, 0);
    write_i32_ne(&mut query, 288, hmm.flags as i32);

    let transition_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 8, !hmm.t.is_empty(), transition_offset);
    for row in &hmm.t {
        for value in row {
            query.extend_from_slice(&value.to_ne_bytes());
        }
    }
    let match_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 16, !hmm.mat.is_empty(), match_offset);
    for (node, row) in hmm.mat.iter().enumerate() {
        for (sym, value) in row.iter().take(hmm.abc_k).enumerate() {
            let value = if node == 0 {
                if sym == 0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                *value
            };
            query.extend_from_slice(&value.to_ne_bytes());
        }
    }
    let insert_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 24, !hmm.ins.is_empty(), insert_offset);
    for row in &hmm.ins {
        for value in row.iter().take(hmm.abc_k) {
            query.extend_from_slice(&value.to_ne_bytes());
        }
    }

    let name_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 32, !hmm.name.is_empty(), name_offset);
    append_c_string(&mut query, Some(&hmm.name));
    let acc_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 40, hmm.acc.is_some(), acc_offset);
    append_c_string(&mut query, hmm.acc.as_ref());
    let desc_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 48, hmm.desc.is_some(), desc_offset);
    append_c_string(&mut query, hmm.desc.as_ref());
    let rf_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 56, hmm.rf.is_some(), rf_offset);
    append_hmm_annotation(&mut query, hmm.rf.as_deref(), hmm.m);
    let mm_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 64, hmm.mm.is_some(), mm_offset);
    append_hmm_annotation(&mut query, hmm.mm.as_deref(), hmm.m);
    let consensus_offset = query.len();
    record_hmmd_hmm_pointer(
        &mut pointer_fixups,
        72,
        hmm.consensus.is_some(),
        consensus_offset,
    );
    append_hmm_annotation(&mut query, hmm.consensus.as_deref(), hmm.m);
    let cs_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 80, hmm.cs.is_some(), cs_offset);
    append_hmm_annotation(&mut query, hmm.cs.as_deref(), hmm.m);
    let ca_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 88, hmm.ca.is_some(), ca_offset);
    append_hmm_annotation(&mut query, hmm.ca.as_deref(), hmm.m);
    let map_offset = query.len();
    record_hmmd_hmm_pointer(&mut pointer_fixups, 128, hmm.map.is_some(), map_offset);
    if let Some(map) = &hmm.map {
        for idx in 0..=hmm.m {
            let value = map.get(idx).copied().unwrap_or_default();
            query.extend_from_slice(&value.to_ne_bytes());
        }
    }
    record_hmmd_hmm_pointer(&mut pointer_fixups, 96, hmm.comlog.is_some(), 0);
    record_hmmd_hmm_pointer(&mut pointer_fixups, 120, hmm.ctime.is_some(), 0);
    patch_hmmd_hmm_pointers(&mut query, &pointer_fixups);
    query
}

fn record_hmmd_hmm_pointer(
    pointer_fixups: &mut Vec<(usize, usize)>,
    shell_offset: usize,
    present: bool,
    data_offset: usize,
) {
    if present {
        pointer_fixups.push((shell_offset, data_offset));
    }
}

fn patch_hmmd_hmm_pointers(query: &mut [u8], pointer_fixups: &[(usize, usize)]) {
    let base = query.as_ptr() as usize;
    for &(shell_offset, data_offset) in pointer_fixups {
        // C serializes raw process-local pointers in this shell. Matching the
        // native address value is impossible across processes, but preserving
        // non-null native-width pointers keeps the wire shape and decoder
        // semantics byte-compatible after pointer-slot normalization.
        write_ptr_value(query, shell_offset, base.wrapping_add(data_offset));
    }
}

fn append_c_string(out: &mut Vec<u8>, value: Option<&String>) {
    if let Some(value) = value {
        out.extend_from_slice(value.as_bytes());
        out.push(0);
    }
}

fn append_hmm_annotation(out: &mut Vec<u8>, value: Option<&[u8]>, m: usize) {
    if let Some(value) = value {
        for idx in 0..m + 2 {
            let byte = if idx == m + 1 {
                0
            } else {
                value.get(idx).copied().unwrap_or(b' ')
            };
            out.push(byte);
        }
    }
}

/// C: the request half of workerside_loop (hmmer/src/hmmdmstr.c): the
/// header, then the `HMMD_SEARCH_CMD` body.
///
/// Like C, the master then waits for the reply however long the search
/// takes: there is no timeout on a worker's connection during a search.
fn send_worker_request(stream: &mut TcpStream, cmd: u32, body: &[u8]) -> std::io::Result<()> {
    stream.set_read_timeout(None)?;
    stream.set_write_timeout(None)?;
    write_header(
        stream,
        HmmdHeader {
            length: checked_u32_frame_len(body.len(), "worker request body")?,
            command: cmd,
            status: 0,
        },
    )?;
    stream.write_all(body)?;
    stream.flush()
}

/// C: the reply half of workerside_loop (hmmer/src/hmmdmstr.c): an
/// `HMMD_SEARCH_STATUS` and its payload. The outer error is a failed
/// connection; the inner one is a worker's error reply (a Rust worker
/// extension), after which the worker is still usable.
fn read_worker_reply(stream: &mut TcpStream) -> std::io::Result<Result<Vec<u8>, String>> {
    let mut status = [0; HMMD_SEARCH_STATUS_SIZE];
    stream.read_exact(&mut status)?;
    let [c0, c1, c2, c3, s0, s1, s2, s3, s4, s5, s6, s7] = status;
    let code = u32::from_be_bytes([c0, c1, c2, c3]);
    let msg_size = u64::from_be_bytes([s0, s1, s2, s3, s4, s5, s6, s7]);
    let payload = read_limited_u64_body(
        stream,
        msg_size,
        MAX_HMMPGMD_SEARCH_RESPONSE_BODY,
        "worker status payload",
    )?;
    if code == 0 {
        Ok(Ok(payload))
    } else {
        let message = payload.strip_suffix(&[0]).unwrap_or(&payload);
        Ok(Err(String::from_utf8_lossy(message).into_owned()))
    }
}

fn shutdown_worker_pool(worker_pool: &WorkerPool) -> std::io::Result<()> {
    let mut workers = lock_worker_pool(worker_pool);
    while !workers.is_empty() {
        match shutdown_worker_connection(&mut workers[0].stream) {
            Ok(()) => {
                workers.swap_remove(0);
            }
            Err(e) => {
                eprintln!("Dropping failed worker connection during shutdown: {}", e);
                workers.swap_remove(0);
            }
        }
    }
    Ok(())
}

fn shutdown_worker_connection(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    write_header(
        stream,
        HmmdHeader {
            length: 0,
            command: HMMD_CMD_SHUTDOWN,
            status: 0,
        },
    )?;
    stream.flush()?;

    let header = read_header(stream)?;
    if header.command != HMMD_CMD_SHUTDOWN || header.status != 0 {
        return Err(std::io::Error::other("worker rejected SHUTDOWN"));
    }
    if header.length > 0 {
        let _ = read_limited_header_body(
            stream,
            header,
            MAX_HMMPGMD_SHUTDOWN_BODY,
            "worker shutdown response body",
        )?;
    }
    Ok(())
}

/// C: HMMD_SEARCH_STATS (hmmer/src/hmmpgmd.h), without the hit offsets.
#[derive(Clone, Copy, Debug, Default)]
struct WireStats {
    elapsed: f64,
    user: f64,
    sys: f64,
    z: f64,
    domz: f64,
    /// `p7_ZSETBY_NTARGETS` (0), `_OPTION` (1) or `_FILEINFO` (2).
    z_setby: u8,
    domz_setby: u8,
    nmodels: u64,
    nseqs: u64,
    n_past_msv: u64,
    n_past_bias: u64,
    n_past_vit: u64,
    n_past_fwd: u64,
    nhits: u64,
    nreported: u64,
    nincluded: u64,
}

/// A serialized `P7_HIT`, with the fields the master's thresholds read and
/// write. The bytes are passed on as received, apart from those fields.
struct WireHit {
    bytes: Vec<u8>,
    sortkey: f64,
    score: f32,
    lnp: f64,
    flags: u32,
    noverlaps: i32,
    nreported: i32,
    nincluded: i32,
    domains: Vec<WireDomain>,
}

/// A serialized `P7_DOMAIN` of a [`WireHit`]: where it starts in the hit's
/// bytes and the fields thresholds use.
struct WireDomain {
    offset: usize,
    iali: i64,
    jali: i64,
    bitscore: f32,
    lnp: f64,
    is_reported: bool,
    is_included: bool,
}

/// C's `P7_HIT` flag bits (hmmer/src/hmmer.h), as they go over the wire;
/// the library's `P7_IS_REPORTED`/`P7_IS_INCLUDED` use other values.
const C_IS_INCLUDED: u32 = 1 << 0;
const C_IS_REPORTED: u32 = 1 << 1;
const C_IS_DUPLICATE: u32 = 1 << 4;

/// Offsets of the `P7_HIT` and `P7_DOMAIN` fields (C: p7_hit_Serialize,
/// p7_domain_Serialize).
const HIT_SORTKEY: usize = 8;
const HIT_SCORE: usize = 16;
const HIT_LNP: usize = 28;
const HIT_NOVERLAPS: usize = 64;
const HIT_NDOM: usize = 72;
const HIT_FLAGS: usize = 76;
const HIT_NREPORTED: usize = 80;
const HIT_NINCLUDED: usize = 84;
const DOMAIN_IALI: usize = 20;
const DOMAIN_JALI: usize = 28;
const DOMAIN_BITSCORE: usize = 68;
const DOMAIN_LNP: usize = 72;
const DOMAIN_IS_REPORTED: usize = 80;
const DOMAIN_IS_INCLUDED: usize = 84;

/// C: none (Rust-only). Big-endian fixed-width reads from validated bytes.
fn be_u32(bytes: &[u8], at: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[at..at + 4]);
    u32::from_be_bytes(b)
}

fn be_u64(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_be_bytes(b)
}

/// C: p7_hmmd_search_stats_Deserialize and p7_hit_Deserialize
/// (hmmer/src/p7_hmmd_search_stats.c, p7_hit.c): a worker's reply, or a
/// master's (whose hits follow an offset table).
fn parse_search_payload(payload: &[u8]) -> std::io::Result<(WireStats, Vec<WireHit>)> {
    if payload.len() < HMMD_SEARCH_STATS_SIZE {
        return Err(std::io::Error::other("short worker search payload"));
    }
    let f64_at = |at: usize| f64::from_bits(be_u64(payload, at));
    let stats = WireStats {
        elapsed: f64_at(0),
        user: f64_at(8),
        sys: f64_at(16),
        z: f64_at(24),
        domz: f64_at(32),
        z_setby: payload[40],
        domz_setby: payload[41],
        nmodels: be_u64(payload, 42),
        nseqs: be_u64(payload, 50),
        n_past_msv: be_u64(payload, 58),
        n_past_bias: be_u64(payload, 66),
        n_past_vit: be_u64(payload, 74),
        n_past_fwd: be_u64(payload, 82),
        nhits: be_u64(payload, 90),
        nreported: be_u64(payload, 98),
        nincluded: be_u64(payload, 106),
    };
    let nhits = usize::try_from(stats.nhits)
        .map_err(|_| std::io::Error::other("worker search payload hit count too large"))?;
    let first_offset = be_u64(payload, 114);
    let mut pos = if first_offset == u64::MAX {
        HMMD_SEARCH_STATS_SIZE
    } else {
        nhits
            .checked_mul(8)
            .and_then(|n| n.checked_add(114))
            .filter(|&end| end <= payload.len())
            .ok_or_else(|| std::io::Error::other("short worker hit offset table"))?
    };
    if nhits == 0 && first_offset != u64::MAX {
        return Err(std::io::Error::other(
            "zero-hit worker payload missing offset sentinel",
        ));
    }
    let mut hits = Vec::new();
    for _ in 0..nhits {
        let end = serialized_hit_payload_end(payload, pos)?;
        hits.push(parse_wire_hit(&payload[pos..end])?);
        pos = end;
    }
    if pos != payload.len() {
        return Err(std::io::Error::other("invalid worker hit trailing payload"));
    }
    Ok((stats, hits))
}

/// C: p7_hit_Deserialize (hmmer/src/p7_hit.c), keeping the bytes: one
/// validated hit with its domains.
fn parse_wire_hit(bytes: &[u8]) -> std::io::Result<WireHit> {
    let hit_size = be_u32(bytes, 0) as usize;
    let ndom = be_u32(bytes, HIT_NDOM) as i32;
    let mut domains = Vec::new();
    let mut pos = hit_size;
    for _ in 0..ndom {
        let end = validate_serialized_domain_payload(bytes, pos)?;
        domains.push(WireDomain {
            offset: pos,
            iali: be_u64(bytes, pos + DOMAIN_IALI) as i64,
            jali: be_u64(bytes, pos + DOMAIN_JALI) as i64,
            bitscore: f32::from_bits(be_u32(bytes, pos + DOMAIN_BITSCORE)),
            lnp: f64::from_bits(be_u64(bytes, pos + DOMAIN_LNP)),
            is_reported: be_u32(bytes, pos + DOMAIN_IS_REPORTED) != 0,
            is_included: be_u32(bytes, pos + DOMAIN_IS_INCLUDED) != 0,
        });
        pos = end;
    }
    Ok(WireHit {
        sortkey: f64::from_bits(be_u64(bytes, HIT_SORTKEY)),
        score: f32::from_bits(be_u32(bytes, HIT_SCORE)),
        lnp: f64::from_bits(be_u64(bytes, HIT_LNP)),
        flags: be_u32(bytes, HIT_FLAGS),
        noverlaps: be_u32(bytes, HIT_NOVERLAPS) as i32,
        nreported: be_u32(bytes, HIT_NREPORTED) as i32,
        nincluded: be_u32(bytes, HIT_NINCLUDED) as i32,
        domains,
        bytes: bytes.to_vec(),
    })
}

impl WireHit {
    /// C: none (Rust-only). Write the threshold fields back into the bytes.
    fn store_thresholds(&mut self) {
        let put = |bytes: &mut [u8], at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
        };
        put(&mut self.bytes, HIT_FLAGS, self.flags);
        put(&mut self.bytes, HIT_NREPORTED, self.nreported as u32);
        put(&mut self.bytes, HIT_NINCLUDED, self.nincluded as u32);
        for dom in &self.domains {
            put(
                &mut self.bytes,
                dom.offset + DOMAIN_IS_REPORTED,
                u32::from(dom.is_reported),
            );
            put(
                &mut self.bytes,
                dom.offset + DOMAIN_IS_INCLUDED,
                u32::from(dom.is_included),
            );
        }
    }
}

/// The reporting and inclusion thresholds of a request (C: the fields that
/// `p7_pipeline_Create` sets from the options, hmmer/src/p7_pipeline.c).
struct CThresholds {
    by_e: bool,
    e: f64,
    t: f64,
    dom_by_e: bool,
    dom_e: f64,
    dom_t: f64,
    inc_by_e: bool,
    inc_e: f64,
    inc_t: f64,
    incdom_by_e: bool,
    incdom_e: f64,
    incdom_t: f64,
    use_bit_cutoffs: bool,
}

impl CThresholds {
    /// C: p7_pipeline_Create (hmmer/src/p7_pipeline.c), the thresholds.
    fn new(options: &SearchOptions) -> Self {
        let mut th = Self {
            by_e: options.t.is_none(),
            e: options.e_value_threshold,
            t: options.t.unwrap_or(0.0),
            dom_by_e: options.dom_t.is_none(),
            dom_e: options.dom_e_value_threshold,
            dom_t: options.dom_t.unwrap_or(0.0),
            inc_by_e: options.inc_t.is_none(),
            inc_e: options.inc_e,
            inc_t: options.inc_t.unwrap_or(0.0),
            incdom_by_e: options.inc_dom_t.is_none(),
            incdom_e: options.inc_dome,
            incdom_t: options.inc_dom_t.unwrap_or(0.0),
            use_bit_cutoffs: options.bit_cutoff != BitCutoff::None,
        };
        if th.use_bit_cutoffs {
            th.by_e = false;
            th.dom_by_e = false;
            th.inc_by_e = false;
            th.incdom_by_e = false;
            th.t = 0.0;
            th.dom_t = 0.0;
            th.inc_t = 0.0;
            th.incdom_t = 0.0;
        }
        th
    }
}

/// C: p7_tophits_Threshold (hmmer/src/p7_tophits.c) for a protein search,
/// with `p7_pli_TargetReportable` and friends: flag the reported and
/// included hits and domains, count them, and set `domz` from the reported
/// count when it is not an option. Returns `(nreported, nincluded)`.
fn tophits_threshold(
    hits: &mut [WireHit],
    th: &CThresholds,
    z: f64,
    domz: &mut f64,
    domz_by_ntargets: bool,
) -> (u64, u64) {
    if !th.use_bit_cutoffs {
        for hit in hits.iter_mut() {
            let reportable = if th.by_e {
                hit.lnp.exp() * z <= th.e
            } else {
                f64::from(hit.score) >= th.t
            };
            if hit.flags & C_IS_DUPLICATE == 0 && reportable {
                hit.flags |= C_IS_REPORTED;
                let includable = if th.inc_by_e {
                    hit.lnp.exp() * z <= th.inc_e
                } else {
                    f64::from(hit.score) >= th.inc_t
                };
                if includable {
                    hit.flags |= C_IS_INCLUDED;
                }
            }
        }
    }
    let nreported = hits.iter().filter(|h| h.flags & C_IS_REPORTED != 0).count() as u64;
    let nincluded = hits.iter().filter(|h| h.flags & C_IS_INCLUDED != 0).count() as u64;
    if domz_by_ntargets {
        *domz = nreported as f64;
    }
    if !th.use_bit_cutoffs {
        for hit in hits.iter_mut() {
            if hit.flags & C_IS_REPORTED == 0 {
                continue;
            }
            let included = hit.flags & C_IS_INCLUDED != 0;
            for dom in &mut hit.domains {
                let reportable = if th.dom_by_e {
                    dom.lnp.exp() * *domz <= th.dom_e
                } else {
                    f64::from(dom.bitscore) >= th.dom_t
                };
                if reportable {
                    dom.is_reported = true;
                }
                let includable = if th.incdom_by_e {
                    dom.lnp.exp() * *domz <= th.incdom_e
                } else {
                    f64::from(dom.bitscore) >= th.incdom_t
                };
                if included && includable {
                    dom.is_included = true;
                }
            }
        }
    }
    for hit in hits.iter_mut() {
        hit.nreported = hit.domains.iter().filter(|d| d.is_reported).count() as i32;
        hit.nincluded = hit.domains.iter().filter(|d| d.is_included).count() as i32;
    }
    workaround_bug_h74(hits);
    for hit in hits.iter_mut() {
        hit.store_thresholds();
    }
    (nreported, nincluded)
}

/// C: workaround_bug_h74 (hmmer/src/p7_tophits.c): of two domains with the
/// same alignment, keep only the higher-scoring one reported and included.
fn workaround_bug_h74(hits: &mut [WireHit]) {
    for hit in hits.iter_mut() {
        if hit.noverlaps == 0 {
            continue;
        }
        let ndom = hit.domains.len();
        for d1 in 0..ndom {
            for d2 in d1 + 1..ndom {
                let (a, b) = (&hit.domains[d1], &hit.domains[d2]);
                if a.iali == b.iali && a.jali == b.jali {
                    let removed = if a.bitscore >= b.bitscore { d2 } else { d1 };
                    let dom = &mut hit.domains[removed];
                    if dom.is_reported {
                        dom.is_reported = false;
                        hit.nreported -= 1;
                    }
                    if dom.is_included {
                        dom.is_included = false;
                        hit.nincluded -= 1;
                    }
                }
            }
        }
    }
}

/// C: the end of gather_results and forward_results
/// (hmmer/src/hmmdmstr.c): set the database sizes, sort the hits, apply
/// the request's thresholds and serialize the reply (status, stats with the
/// hit offsets, hits).
fn forward_results(state: &ServerState, command: &SearchCommand, gathered: Gathered) -> Vec<u8> {
    let Gathered {
        mut stats,
        mut hits,
    } = gathered;
    if command.cmd == HMMD_CMD_SEARCH {
        stats.nmodels = 1;
        stats.nseqs = state
            .seq
            .as_ref()
            .and_then(|cache| cache.dbs.get(command.dbx))
            .map(|db| db.k as u64)
            .unwrap_or(0);
    } else {
        stats.nseqs = 1;
        stats.nmodels = state.hmm.as_ref().map(|cache| cache.n as u64).unwrap_or(0);
    }
    if stats.z_setby == 0 {
        stats.z = if command.cmd == HMMD_CMD_SEARCH {
            stats.nseqs as f64
        } else {
            stats.nmodels as f64
        };
    }
    if !hits.is_empty() {
        // C: qsort with hit_sorter2, largest sort key first.
        hits.sort_by(|a, b| {
            b.sortkey
                .partial_cmp(&a.sortkey)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut domz = stats.domz;
        let (nreported, nincluded) = tophits_threshold(
            &mut hits,
            &CThresholds::new(&command.options),
            stats.z,
            &mut domz,
            stats.domz_setby == 0,
        );
        stats.nreported = nreported;
        stats.nincluded = nincluded;
        stats.domz = domz;
    }
    stats.nhits = hits.len() as u64;

    let mut offsets = Vec::with_capacity(hits.len());
    let mut hit_bytes_len = 0;
    for hit in &hits {
        offsets.push(hit_bytes_len as u64);
        hit_bytes_len += hit.bytes.len();
    }
    // The fixed stats size already includes the first offset or sentinel.
    let payload_len = HMMD_SEARCH_STATS_SIZE + offsets.len().saturating_sub(1) * 8 + hit_bytes_len;
    let mut reply = Vec::with_capacity(HMMD_SEARCH_STATUS_SIZE + payload_len);
    reply.extend_from_slice(&0u32.to_be_bytes());
    reply.extend_from_slice(&(payload_len as u64).to_be_bytes());
    write_wire_stats(&mut reply, &stats, &offsets);
    for hit in hits {
        reply.extend_from_slice(&hit.bytes);
    }
    reply
}

/// C: p7_hmmd_search_stats_Serialize (hmmer/src/p7_hmmd_search_stats.c):
/// with no offsets, the `(uint64_t) -1` sentinel stands for the table.
fn write_wire_stats(out: &mut Vec<u8>, stats: &WireStats, offsets: &[u64]) {
    for value in [stats.elapsed, stats.user, stats.sys, stats.z, stats.domz] {
        out.extend_from_slice(&value.to_bits().to_be_bytes());
    }
    out.push(stats.z_setby);
    out.push(stats.domz_setby);
    for value in [
        stats.nmodels,
        stats.nseqs,
        stats.n_past_msv,
        stats.n_past_bias,
        stats.n_past_vit,
        stats.n_past_fwd,
        stats.nhits,
        stats.nreported,
        stats.nincluded,
    ] {
        out.extend_from_slice(&value.to_be_bytes());
    }
    if offsets.is_empty() {
        out.extend_from_slice(&u64::MAX.to_be_bytes());
    } else {
        for offset in offsets {
            out.extend_from_slice(&offset.to_be_bytes());
        }
    }
}

/// C: send_results (hmmer/src/hmmdwrkr.c): a worker's stats (without hit
/// offsets) followed by its hits; the `HMMD_SEARCH_STATUS` is sent first
/// by the caller.
fn serialize_worker_reply(reply: &WorkerReply) -> Vec<u8> {
    let mut out = Vec::new();
    write_wire_stats(&mut out, &reply.stats, &[]);
    for hit in &reply.hits {
        serialize_p7_hit(&mut out, hit);
    }
    out
}

fn serialized_hit_name(bytes: &[u8]) -> std::io::Result<String> {
    let hit_size = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let name_start = P7_HIT_BASE_SIZE;
    let Some(name_len) = bytes[name_start..hit_size].iter().position(|&b| b == 0) else {
        return Err(std::io::Error::other("worker hit name is unterminated"));
    };
    std::str::from_utf8(&bytes[name_start..name_start + name_len])
        .map(|name| name.to_string())
        .map_err(|e| std::io::Error::other(format!("worker hit name is not valid UTF-8: {e}")))
}

fn serialized_hit_payload_end(bytes: &[u8], start: usize) -> std::io::Result<usize> {
    if start > bytes.len() {
        return Err(std::io::Error::other("short worker hit payload"));
    }
    let bytes = &bytes[start..];
    if bytes.len() < P7_HIT_BASE_SIZE {
        return Err(std::io::Error::other("short worker hit payload"));
    }
    let hit_size = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
    if hit_size < P7_HIT_BASE_SIZE || hit_size > bytes.len() {
        return Err(std::io::Error::other("invalid worker hit size"));
    }

    let ndom = i32::from_be_bytes(bytes[72..76].try_into().unwrap());
    if ndom < 0 {
        return Err(std::io::Error::other("invalid worker domain count"));
    }

    let presence = bytes[108];
    let mut pos = P7_HIT_BASE_SIZE;
    take_serialized_c_string(bytes, &mut pos, hit_size, "worker hit name")?;
    if presence & P7_HIT_ACC_PRESENT != 0 {
        take_serialized_c_string(bytes, &mut pos, hit_size, "worker hit accession")?;
    }
    if presence & P7_HIT_DESC_PRESENT != 0 {
        take_serialized_c_string(bytes, &mut pos, hit_size, "worker hit description")?;
    }
    if pos != hit_size {
        return Err(std::io::Error::other("invalid worker hit string layout"));
    }

    for _ in 0..ndom {
        pos = validate_serialized_domain_payload(bytes, pos)?;
    }
    Ok(start + pos)
}

fn validate_serialized_domain_payload(bytes: &[u8], start: usize) -> std::io::Result<usize> {
    if start + P7_DOMAIN_BASE_SIZE > bytes.len() {
        return Err(std::io::Error::other("short worker domain payload"));
    }
    let domain_size = u32::from_be_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
    if domain_size != P7_DOMAIN_BASE_SIZE {
        return Err(std::io::Error::other("invalid worker domain size"));
    }
    validate_serialized_alidisplay_payload(bytes, start + domain_size)
}

fn validate_serialized_alidisplay_payload(bytes: &[u8], start: usize) -> std::io::Result<usize> {
    if start + P7_ALIDISPLAY_BASE_SIZE > bytes.len() {
        return Err(std::io::Error::other("short worker alignment payload"));
    }
    let ad_size = u32::from_be_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
    if ad_size < P7_ALIDISPLAY_BASE_SIZE || start + ad_size > bytes.len() {
        return Err(std::io::Error::other(
            "invalid worker alignment payload size",
        ));
    }
    let n = i32::from_be_bytes(bytes[start + 4..start + 8].try_into().unwrap());
    if n < 0 {
        return Err(std::io::Error::other("invalid worker alignment length"));
    }
    let n = n as usize;
    let end = start + ad_size;
    let presence = bytes[start + 44];
    let mut pos = start + P7_ALIDISPLAY_BASE_SIZE;
    if presence & P7_ALIDISPLAY_RFLINE_PRESENT != 0 {
        take_fixed_serialized_c_string(bytes, &mut pos, end, n, "worker alignment RF line")?;
    }
    if presence & P7_ALIDISPLAY_MMLINE_PRESENT != 0 {
        take_fixed_serialized_c_string(bytes, &mut pos, end, n, "worker alignment MM line")?;
    }
    if presence & P7_ALIDISPLAY_CSLINE_PRESENT != 0 {
        take_fixed_serialized_c_string(bytes, &mut pos, end, n, "worker alignment CS line")?;
    }
    take_fixed_serialized_c_string(bytes, &mut pos, end, n, "worker alignment model line")?;
    take_fixed_serialized_c_string(bytes, &mut pos, end, n, "worker alignment match line")?;
    if presence & P7_ALIDISPLAY_ASEQ_PRESENT != 0 {
        take_fixed_serialized_c_string(bytes, &mut pos, end, n, "worker alignment sequence line")?;
    }
    if presence & P7_ALIDISPLAY_NTSEQ_PRESENT != 0 {
        take_fixed_serialized_c_string(
            bytes,
            &mut pos,
            end,
            n.saturating_mul(3),
            "worker alignment nucleotide line",
        )?;
    }
    if presence & P7_ALIDISPLAY_PPLINE_PRESENT != 0 {
        take_fixed_serialized_c_string(bytes, &mut pos, end, n, "worker alignment posterior line")?;
    }
    for label in [
        "worker alignment HMM name",
        "worker alignment HMM accession",
        "worker alignment HMM description",
        "worker alignment sequence name",
        "worker alignment sequence accession",
        "worker alignment sequence description",
    ] {
        take_serialized_c_string(bytes, &mut pos, end, label)?;
    }
    if pos != end {
        return Err(std::io::Error::other(
            "invalid worker alignment trailing payload",
        ));
    }
    Ok(end)
}

fn take_fixed_serialized_c_string(
    bytes: &[u8],
    pos: &mut usize,
    end: usize,
    len: usize,
    label: &str,
) -> std::io::Result<()> {
    let next = pos
        .checked_add(len)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| std::io::Error::other(format!("{label} length overflow")))?;
    if next > end || bytes[next - 1] != 0 {
        return Err(std::io::Error::other(format!("{label} is malformed")));
    }
    *pos = next;
    Ok(())
}

fn take_serialized_c_string(
    bytes: &[u8],
    pos: &mut usize,
    end: usize,
    label: &str,
) -> std::io::Result<()> {
    if *pos >= end {
        return Err(std::io::Error::other(format!("{label} is missing")));
    }
    let Some(offset) = bytes[*pos..end].iter().position(|&b| b == 0) else {
        return Err(std::io::Error::other(format!("{label} is unterminated")));
    };
    *pos += offset + 1;
    Ok(())
}

/// C: clientside_loop (hmmer/src/hmmdmstr.c), from the `@` options line
/// on: the options, the database, the query; errors carry C's status.
fn parse_c_client_command(request: &str) -> Result<SearchCommand, ClientError> {
    let Some(body) = request.trim_start().strip_prefix('@') else {
        return Err(ClientError::new(ESL_EFORMAT, "Missing options string"));
    };
    let line_end = body.find(['\n', '\r']).unwrap_or(body.len());
    let (options_line, rest) = body.split_at(line_end);
    let rest = rest.trim_start();
    if rest.starts_with("//") {
        return Err(ClientError::new(ESL_EFORMAT, "Missing search sequence/hmm"));
    }
    let opts_line = format!("hmmpgmd {options_line}\n");
    let (options, opts, ranges) = parse_hmmpgmd_search_options(&opts_line).map_err(|e| {
        ClientError::new(ESL_ESYNTAX, format!("Failed to parse options string: {e}"))
    })?;
    // C sends this with status eslOK (the status variable it passes still
    // holds process_searchopts' result); an error status keeps clients from
    // reading the message as search results.
    if opts.nargs > 0 {
        return Err(ClientError::new(
            ESL_FAIL,
            "Incorrect number of command line arguments.",
        ));
    }
    let (db_mode, cmd, db_index) = if let Some(n) = opts.int("--seqdb") {
        (DbMode::Seq, HMMD_CMD_SEARCH, n)
    } else if let Some(n) = opts.int("--hmmdb") {
        (DbMode::Hmm, HMMD_CMD_SCAN, n)
    } else {
        return Err(ClientError::new(
            ESL_EINVAL,
            "No search database specified, --seqdb or --hmmdb.",
        ));
    };
    let query = parse_client_query(rest, db_mode).map_err(|message| {
        let status = if message.starts_with("A HMM cannot") {
            ESL_FAIL
        } else if message.starts_with(HMM_ALPHABET_MISMATCH) {
            ESL_EINCOMPAT
        } else {
            ESL_EFORMAT
        };
        ClientError::new(status, message)
    })?;
    Ok(SearchCommand {
        cmd,
        // The range check (n>0) has passed.
        dbx: usize::try_from(db_index).unwrap_or(1).saturating_sub(1),
        inx: 0,
        cnt: 0,
        opts_line,
        query,
        options,
        ranges,
    })
}

/// C: process_QueryCmd (hmmer/src/hmmdwrkr.c): a worker's `HMMD_SEARCH_CMD`
/// body: `db_inx`, `db_type`, `inx`, `cnt`, `query_type`, `query_length`,
/// `opts_length` (native order), the options line, then the query.
fn parse_worker_command_body(cmd: u32, body: &[u8]) -> Result<SearchCommand, String> {
    if body.len() < HMMD_SEARCH_CMD_FIXED_SIZE {
        return Err("short HMMD_SEARCH_CMD body".to_string());
    }
    let dbx = read_native_u32(body, 0)? as usize;
    let inx = read_native_u32(body, 8)? as usize;
    let cnt = read_native_u32(body, 12)? as usize;
    let query_type = read_native_u32(body, 16)?;
    let query_length = read_native_u32(body, 20)? as usize;
    let opts_length = read_native_u32(body, 24)? as usize;
    let data = &body[HMMD_SEARCH_CMD_FIXED_SIZE..];
    if opts_length == 0 || data.len() < opts_length {
        return Err("invalid HMMD_SEARCH_CMD options length".to_string());
    }
    let opts_bytes = &data[..opts_length];
    if opts_bytes.last().copied() != Some(0) {
        return Err("HMMD_SEARCH_CMD options string is not NUL-terminated".to_string());
    }
    let opts_line = std::str::from_utf8(&opts_bytes[..opts_bytes.len() - 1])
        .map_err(|e| format!("HMMD_SEARCH_CMD options are not valid UTF-8: {e}"))?;
    let query_bytes = &data[opts_length..];
    let query = match query_type {
        HMMD_SEQUENCE => parse_hmmd_sequence_query(query_bytes, query_length)?,
        HMMD_HMM => parse_hmmd_hmm_query(query_bytes, query_length)?,
        _ => return Err(format!("unknown HMMD_SEARCH_CMD query type {query_type}")),
    };
    // The options line is C's spoofed command line, `hmmpgmd <options>`.
    let (options, _, ranges) = parse_hmmpgmd_search_options(opts_line)?;
    Ok(SearchCommand {
        cmd,
        dbx,
        inx,
        cnt,
        opts_line: opts_line.to_string(),
        query,
        options,
        ranges,
    })
}

fn parse_hmmd_sequence_query(
    query_bytes: &[u8],
    query_length: usize,
) -> Result<ClientQuery, String> {
    let (name, mut pos) = take_hmmd_query_string(query_bytes, 0, "sequence name")?;
    let (desc, next) = take_hmmd_query_string(query_bytes, pos, "sequence description")?;
    pos = next;
    let end = pos
        .checked_add(query_length)
        .ok_or_else(|| "HMMD_SEARCH_CMD query length overflow".to_string())?;
    if query_length < 2 || end > query_bytes.len() {
        return Err("short HMMD_SEARCH_CMD query data".to_string());
    }
    let dsq = &query_bytes[pos..end];
    if dsq.first().copied() != Some(hmmer_pure_rs::alphabet::DSQ_SENTINEL)
        || dsq.last().copied() != Some(hmmer_pure_rs::alphabet::DSQ_SENTINEL)
    {
        return Err("HMMD_SEARCH_CMD sequence query missing digital sentinels".to_string());
    }
    let abc = Alphabet::amino();
    let seq = abc.textize(dsq, query_length - 2);
    Ok(ClientQuery::Sequence { name, desc, seq })
}

fn parse_hmmd_hmm_query(query_bytes: &[u8], query_length: usize) -> Result<ClientQuery, String> {
    if query_bytes.len() < C_P7_HMM_SHELL_SIZE {
        return Err("short HMMD_SEARCH_CMD HMM query shell".to_string());
    }
    let m = query_length;
    if !(1..=MAX_HMMD_HMM_QUERY_LENGTH).contains(&m) {
        return Err("HMMD_SEARCH_CMD HMM query length out of range".to_string());
    }
    let rows = m
        .checked_add(1)
        .ok_or_else(|| "HMMD_SEARCH_CMD HMM query length overflow".to_string())?;
    let values_per_row =
        hmmer_pure_rs::hmm::NTRANSITIONS
            .checked_add(2usize.checked_mul(Alphabet::amino().k).ok_or_else(|| {
                "HMMD_SEARCH_CMD HMM query serialized length overflow".to_string()
            })?)
            .ok_or_else(|| "HMMD_SEARCH_CMD HMM query serialized length overflow".to_string())?;
    let required_floats = rows
        .checked_mul(values_per_row)
        .ok_or_else(|| "HMMD_SEARCH_CMD HMM query serialized length overflow".to_string())?;
    let required_bytes = required_floats
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|n| C_P7_HMM_SHELL_SIZE.checked_add(n))
        .ok_or_else(|| "HMMD_SEARCH_CMD HMM query serialized length overflow".to_string())?;
    if query_bytes.len() < required_bytes {
        return Err("short HMMD_SEARCH_CMD HMM query data".to_string());
    }
    let mut hmm = Hmm::new(m, AlphabetType::Amino, Alphabet::amino().k);
    hmm.flags = read_native_i32(query_bytes, 288)? as u32;
    hmm.nseq = read_native_i32(query_bytes, 104)?;
    hmm.eff_nseq = read_native_f32(query_bytes, 108)?;
    hmm.max_length = read_native_i32(query_bytes, 112)?;
    hmm.checksum = read_native_u32(query_bytes, 136)?;
    for idx in 0..hmm.evparam.len() {
        hmm.evparam[idx] = read_native_f32(query_bytes, 140 + idx * 4)?;
    }
    for idx in 0..hmm.cutoff.len() {
        hmm.cutoff[idx] = read_native_f32(query_bytes, 164 + idx * 4)?;
    }
    for idx in 0..hmm.compo.len() {
        hmm.compo[idx] = read_native_f32(query_bytes, 188 + idx * 4)?;
    }

    let mut pos = C_P7_HMM_SHELL_SIZE;
    for node in 0..=m {
        for trans in 0..hmmer_pure_rs::hmm::NTRANSITIONS {
            hmm.t[node][trans] = take_native_f32(query_bytes, &mut pos, "HMM transitions")?;
        }
    }
    for node in 0..=m {
        for sym in 0..hmm.abc_k {
            hmm.mat[node][sym] = take_native_f32(query_bytes, &mut pos, "HMM match emissions")?;
        }
    }
    for node in 0..=m {
        for sym in 0..hmm.abc_k {
            hmm.ins[node][sym] = take_native_f32(query_bytes, &mut pos, "HMM insert emissions")?;
        }
    }

    if read_native_usize(query_bytes, 32)? != 0 {
        let (name, next) = take_hmmd_query_string(query_bytes, pos, "HMM name")?;
        hmm.name = name;
        pos = next;
    }
    if read_native_usize(query_bytes, 40)? != 0 {
        let (acc, next) = take_hmmd_query_string(query_bytes, pos, "HMM accession")?;
        hmm.acc = Some(acc);
        pos = next;
    }
    if read_native_usize(query_bytes, 48)? != 0 {
        let (desc, next) = take_hmmd_query_string(query_bytes, pos, "HMM description")?;
        hmm.desc = Some(desc);
        pos = next;
    }
    if hmm.flags & P7H_RF != 0 {
        hmm.rf = Some(take_hmm_annotation(
            query_bytes,
            &mut pos,
            m,
            "RF annotation",
        )?);
    }
    if hmm.flags & P7H_MMASK != 0 {
        hmm.mm = Some(take_hmm_annotation(
            query_bytes,
            &mut pos,
            m,
            "MM annotation",
        )?);
    }
    if hmm.flags & P7H_CONS != 0 {
        hmm.consensus = Some(take_hmm_annotation(
            query_bytes,
            &mut pos,
            m,
            "consensus annotation",
        )?);
    }
    if hmm.flags & P7H_CS != 0 {
        hmm.cs = Some(take_hmm_annotation(
            query_bytes,
            &mut pos,
            m,
            "CS annotation",
        )?);
    }
    if hmm.flags & P7H_CA != 0 {
        hmm.ca = Some(take_hmm_annotation(
            query_bytes,
            &mut pos,
            m,
            "CA annotation",
        )?);
    }
    if hmm.flags & P7H_MAP != 0 {
        let mut map = Vec::with_capacity(m + 1);
        for _ in 0..=m {
            map.push(take_native_i32(query_bytes, &mut pos, "HMM map")?);
        }
        hmm.map = Some(map);
    }
    Ok(ClientQuery::Hmm(hmm))
}

fn take_hmm_annotation(
    bytes: &[u8],
    pos: &mut usize,
    m: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    let n = m
        .checked_add(2)
        .ok_or_else(|| format!("HMMD_SEARCH_CMD {label} length overflow"))?;
    let end = pos
        .checked_add(n)
        .ok_or_else(|| format!("HMMD_SEARCH_CMD {label} length overflow"))?;
    if end > bytes.len() {
        return Err(format!("short HMMD_SEARCH_CMD {label}"));
    }
    let value = bytes[*pos..end].to_vec();
    *pos = end;
    Ok(value)
}

fn take_hmmd_query_string(
    bytes: &[u8],
    start: usize,
    label: &str,
) -> Result<(String, usize), String> {
    if start >= bytes.len() {
        return Err(format!("HMMD_SEARCH_CMD {label} is missing"));
    }
    let end = bytes[start..]
        .iter()
        .position(|&b| b == 0)
        .map(|offset| start + offset)
        .ok_or_else(|| format!("HMMD_SEARCH_CMD {label} is unterminated"))?;
    let value = std::str::from_utf8(&bytes[start..end])
        .map_err(|e| format!("HMMD_SEARCH_CMD {label} is not valid UTF-8: {e}"))?;
    Ok((value.to_string(), end + 1))
}

fn read_native_u32(body: &[u8], offset: usize) -> Result<u32, String> {
    if offset + 4 > body.len() {
        return Err("short HMMD_SEARCH_CMD body".to_string());
    }
    Ok(u32::from_ne_bytes(
        body[offset..offset + 4].try_into().unwrap(),
    ))
}

fn read_native_i32(body: &[u8], offset: usize) -> Result<i32, String> {
    if offset + 4 > body.len() {
        return Err("short HMMD_SEARCH_CMD body".to_string());
    }
    Ok(i32::from_ne_bytes(
        body[offset..offset + 4].try_into().unwrap(),
    ))
}

fn read_native_f32(body: &[u8], offset: usize) -> Result<f32, String> {
    if offset + 4 > body.len() {
        return Err("short HMMD_SEARCH_CMD body".to_string());
    }
    Ok(f32::from_ne_bytes(
        body[offset..offset + 4].try_into().unwrap(),
    ))
}

fn read_native_usize(body: &[u8], offset: usize) -> Result<usize, String> {
    let width = std::mem::size_of::<usize>();
    if offset + width > body.len() {
        return Err("short HMMD_SEARCH_CMD body".to_string());
    }
    let mut value = [0u8; std::mem::size_of::<usize>()];
    value.copy_from_slice(&body[offset..offset + width]);
    Ok(usize::from_ne_bytes(value))
}

fn take_native_f32(bytes: &[u8], pos: &mut usize, label: &str) -> Result<f32, String> {
    let value =
        read_native_f32(bytes, *pos).map_err(|_| format!("short HMMD_SEARCH_CMD {label}"))?;
    *pos += 4;
    Ok(value)
}

fn take_native_i32(bytes: &[u8], pos: &mut usize, label: &str) -> Result<i32, String> {
    let value =
        read_native_i32(bytes, *pos).map_err(|_| format!("short HMMD_SEARCH_CMD {label}"))?;
    *pos += 4;
    Ok(value)
}

fn write_i32_ne(out: &mut [u8], offset: usize, value: i32) {
    out[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
}

fn write_u32_ne(out: &mut [u8], offset: usize, value: u32) {
    out[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
}

fn write_f32_ne(out: &mut [u8], offset: usize, value: f32) {
    out[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
}

fn write_ptr_value(out: &mut [u8], offset: usize, value: usize) {
    let width = std::mem::size_of::<usize>();
    out[offset..offset + width].copy_from_slice(&value.to_ne_bytes());
}

/// Size of C's `sid`/`hid` fields of `HMMD_INIT_CMD` (`MAX_INIT_DESC`).
const MAX_INIT_DESC: usize = 32;

/// C: the `HMMD_CMD_INIT` body that workerside_thread
/// (hmmer/src/hmmdmstr.c) sends: `sid[32]`, `hid[32]`, `seqdb_off`,
/// `hmmdb_off`, `db_cnt`, `seq_cnt`, `hmm_cnt`, `model_cnt` (native order),
/// then the database paths.
fn master_init_body(state: &ServerState) -> Vec<u8> {
    let mut body = vec![0u8; HMMD_INIT_BODY_SIZE];
    let mut data = Vec::new();
    if let Some(cache) = &state.seq {
        let sid = cache.id.as_bytes();
        let copy_len = sid.len().min(MAX_INIT_DESC - 1);
        body[..copy_len].copy_from_slice(&sid[..copy_len]);
        write_u32_ne(&mut body, 64, data.len() as u32);
        write_u32_ne(&mut body, 72, cache.dbs.len().min(u32::MAX as usize) as u32);
        write_u32_ne(
            &mut body,
            76,
            cache.seqs.len().min(u32::MAX as usize) as u32,
        );
        data.extend_from_slice(cache.path.to_string_lossy().as_bytes());
        data.push(0);
    }
    if let Some(cache) = &state.hmm {
        write_u32_ne(&mut body, 68, data.len() as u32);
        write_u32_ne(&mut body, 80, 1);
        write_u32_ne(&mut body, 84, cache.n.min(u32::MAX as usize) as u32);
        data.extend_from_slice(cache.path.to_string_lossy().as_bytes());
        data.push(0);
    }
    body.extend_from_slice(&data);
    body
}

/// C: process_InitCmd (hmmer/src/hmmdwrkr.c): load the databases an
/// `HMMD_CMD_INIT` names and check them against the master's.
fn load_worker_init_state(body: &[u8]) -> Result<(Option<SeqCache>, Option<HmmCache>), String> {
    if body.len() < HMMD_INIT_BODY_SIZE {
        return Err("short HMMD_CMD_INIT body".to_string());
    }
    let db_cnt = read_native_u32(body, 72)? as usize;
    let seq_cnt = read_native_u32(body, 76)? as usize;
    let hmm_cnt = read_native_u32(body, 80)?;
    let model_cnt = read_native_u32(body, 84)? as usize;
    let mut seq = None;
    if db_cnt != 0 {
        let path = init_body_path(
            body,
            read_native_u32(body, 64)? as usize,
            "sequence database",
        )?;
        let cache = open_seqdb(Path::new(&path))
            .map_err(|status| format!("p7_seqcache_Open {path} error {status}"))?;
        let sid_len = body[..MAX_INIT_DESC - 1]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(MAX_INIT_DESC - 1);
        let sid = String::from_utf8_lossy(&body[..sid_len]);
        if sid != cache.id || db_cnt != cache.dbs.len() || seq_cnt != cache.seqs.len() {
            return Err(format!(
                "seq db {path}: integrity error {sid} - {}",
                cache.id
            ));
        }
        seq = Some(cache);
    }
    let mut hmm = None;
    if hmm_cnt != 0 {
        let path = init_body_path(body, read_native_u32(body, 68)? as usize, "HMM database")?;
        let cache = open_hmmdb(Path::new(&path))?;
        if hmm_cnt != 1 || model_cnt != cache.n {
            return Err(format!("hmm db {path}: integrity error"));
        }
        hmm = Some(cache);
    }
    Ok((seq, hmm))
}

fn init_body_path(body: &[u8], offset: usize, label: &str) -> Result<String, String> {
    let start = HMMD_INIT_BODY_SIZE
        .checked_add(offset)
        .ok_or_else(|| format!("HMMD_CMD_INIT {label} path offset overflow"))?;
    let (path, _) = take_hmmd_query_string(body, start, label)?;
    if path.is_empty() {
        return Err(format!("HMMD_CMD_INIT {label} path is empty"));
    }
    Ok(path)
}

/// The kind of value a search option takes (C: `eslARG_NONE`, `eslARG_INT`,
/// `eslARG_REAL`, and the unchecked `eslARG_STRING`/`eslARG_INFILE`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SearchOptKind {
    Flag,
    Int,
    Real,
    Text,
}

/// One row of C's `searchOpts` table: name, value kind, range, required
/// options, incompatible options.
struct SearchOptDef {
    name: &'static str,
    kind: SearchOptKind,
    range: Option<&'static str>,
    required: Option<&'static str>,
    incompat: Option<&'static str>,
}

const fn search_opt(
    name: &'static str,
    kind: SearchOptKind,
    range: Option<&'static str>,
    required: Option<&'static str>,
    incompat: Option<&'static str>,
) -> SearchOptDef {
    SearchOptDef {
        name,
        kind,
        range,
        required,
        incompat,
    }
}

const C_REPOPTS: &str = "-E,-T,--cut_ga,--cut_nc,--cut_tc";
const C_DOMREPOPTS: &str = "--domE,--domT,--cut_ga,--cut_nc,--cut_tc";
const C_INCOPTS: &str = "--incE,--incT,--cut_ga,--cut_nc,--cut_tc";
const C_INCDOMOPTS: &str = "--incdomE,--incdomT,--cut_ga,--cut_nc,--cut_tc";
const C_THRESHOPTS: &str =
    "-E,-T,--domE,--domT,--incE,--incT,--incdomE,--incdomT,--cut_ga,--cut_nc,--cut_tc";
const C_STAGEOPTS: &str = "--F1,--F2,--F3";

/// C: `searchOpts` (hmmer/src/hmmdutils.c), in C's order: the order decides
/// which one-letter option a character names and which conflict is
/// reported first. Options C accepts but the daemon never reads (`--acc`,
/// `--noali`, `-c`, `-l`, `-m`, `-M`, `--informat`, `--watson`, `--crick`)
/// are accepted and ignored, as in C.
const C_SEARCH_OPTS: &[SearchOptDef] = {
    use SearchOptKind::{Flag, Int, Real, Text};
    &[
        search_opt("--acc", Flag, None, None, None),
        search_opt("--noali", Flag, None, None, None),
        search_opt("--popen", Real, Some("0<=x<0.5"), None, None),
        search_opt("--pextend", Real, Some("0<=x<1"), None, None),
        search_opt("--mx", Text, None, None, Some("--mxfile")),
        search_opt("--mxfile", Text, None, None, Some("--mx")),
        search_opt("-E", Real, Some("x>0"), None, Some(C_REPOPTS)),
        search_opt("-T", Real, None, None, Some(C_REPOPTS)),
        search_opt("--domE", Real, Some("x>0"), None, Some(C_DOMREPOPTS)),
        search_opt("--domT", Real, None, None, Some(C_DOMREPOPTS)),
        search_opt("--incE", Real, Some("x>0"), None, Some(C_INCOPTS)),
        search_opt("--incT", Real, None, None, Some(C_INCOPTS)),
        search_opt("--incdomE", Real, Some("x>0"), None, Some(C_INCDOMOPTS)),
        search_opt("--incdomT", Real, None, None, Some(C_INCDOMOPTS)),
        search_opt("--cut_ga", Flag, None, None, Some(C_THRESHOPTS)),
        search_opt("--cut_nc", Flag, None, None, Some(C_THRESHOPTS)),
        search_opt("--cut_tc", Flag, None, None, Some(C_THRESHOPTS)),
        search_opt("--max", Flag, None, None, Some(C_STAGEOPTS)),
        search_opt("--F1", Real, None, None, Some("--max")),
        search_opt("--F2", Real, None, None, Some("--max")),
        search_opt("--F3", Real, None, None, Some("--max")),
        search_opt("--nobias", Flag, None, None, Some("--max")),
        search_opt("--EmL", Int, Some("n>0"), None, None),
        search_opt("--EmN", Int, Some("n>0"), None, None),
        search_opt("--EvL", Int, Some("n>0"), None, None),
        search_opt("--EvN", Int, Some("n>0"), None, None),
        search_opt("--EfL", Int, Some("n>0"), None, None),
        search_opt("--EfN", Int, Some("n>0"), None, None),
        search_opt("--Eft", Real, Some("0<x<1"), None, None),
        search_opt("--seed", Int, Some("n>=0"), None, None),
        search_opt("--nonull2", Flag, None, None, None),
        search_opt("-Z", Real, Some("x>0"), None, None),
        search_opt("--domZ", Real, Some("x>0"), None, None),
        search_opt("--hmmdb", Int, Some("n>0"), None, Some("--seqdb")),
        search_opt("--seqdb", Int, Some("n>0"), None, Some("--hmmdb")),
        search_opt("--seqdb_ranges", Text, None, Some("--seqdb"), None),
        search_opt("-c", Int, None, None, None),
        search_opt("-l", Int, None, None, None),
        search_opt("-m", Flag, None, None, Some("-M")),
        search_opt("-M", Flag, None, None, Some("-m")),
        search_opt("--informat", Text, None, None, None),
        search_opt("--watson", Flag, None, None, None),
        search_opt("--crick", Flag, None, None, None),
    ]
};

/// The options of one search request, as C's `esl_getopts` leaves them.
struct ParsedSearchOpts {
    /// The value of each `C_SEARCH_OPTS` row set on the line (`""` for a
    /// flag), or `None`.
    values: Vec<Option<String>>,
    /// `esl_opt_ArgNumber`: the words left after the options.
    nargs: usize,
}

impl ParsedSearchOpts {
    /// C: esl_opt_IsUsed / esl_opt_GetString for option `name`.
    fn get(&self, name: &str) -> Option<&str> {
        let index = C_SEARCH_OPTS.iter().position(|opt| opt.name == name)?;
        self.values.get(index)?.as_deref()
    }

    /// C: esl_opt_GetReal (`atof`) of option `name`, if it is set.
    fn real(&self, name: &str) -> Option<f64> {
        self.get(name).map(|value| c_strtod(value).0)
    }

    /// C: esl_opt_GetInteger (`atoi`) of option `name`, if it is set.
    fn int(&self, name: &str) -> Option<i32> {
        self.get(name).map(c_atoi)
    }
}

/// `%.24s`: at most the first 24 bytes of `text` (cut back to a character
/// boundary).
fn c_prefix24(text: &str) -> &str {
    let mut end = text.len().min(24);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// C: esl_opt_ProcessSpoof (easel/esl_getopts.c): split a spoofed command
/// line into words. A word that starts with `"` runs to the next `"`;
/// any other runs to the next space, tab or newline.
fn esl_spoof_words(cmdline: &str) -> Vec<&str> {
    let bytes = cmdline.as_bytes();
    let mut words = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let delims: &[u8] = if bytes[i] == b'"' { b"\"" } else { b" \t\n" };
        // esl_strtok: skip leading delimiters; the word ends at the next one,
        // which is consumed.
        while i < bytes.len() && delims.contains(&bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() && !delims.contains(&bytes[i]) {
            i += 1;
        }
        words.push(&cmdline[start..i]);
        if i < bytes.len() {
            i += 1;
        }
    }
    words
}

/// C: esl_opt_ProcessSpoof then esl_opt_VerifyConfig with `searchOpts`
/// (hmmer/src/hmmdutils.c `process_searchopts`): parse a spoofed command
/// line, program name first, as Easel does. The error is Easel's
/// `errbuf` message.
fn c_search_getopts(cmdline: &str) -> Result<ParsedSearchOpts, String> {
    let argv = esl_spoof_words(cmdline);
    let mut values: Vec<Option<String>> = vec![None; C_SEARCH_OPTS.len()];
    let mut set = |opti: usize, value: Option<&str>| -> Result<(), String> {
        let opt = &C_SEARCH_OPTS[opti];
        // C: set_option.
        if values[opti].is_some() {
            return Err(format!(
                "Option {} has already been set on cmdline.",
                c_prefix24(opt.name)
            ));
        }
        let value = value.unwrap_or_default();
        verify_search_opt_value(opt, value)?;
        values[opti] = Some(value.to_string());
        Ok(())
    };

    // C: esl_getopts, process_longopt, process_stdopt.
    let mut optind = 1;
    while optind < argv.len() {
        let word = argv[optind];
        if !word.starts_with('-') || word == "-" {
            break;
        }
        if word == "--" {
            optind += 1;
            break;
        }
        optind += 1;
        if word.starts_with("--") {
            let (name, inline) = match word.find('=') {
                Some(at) => (&word[..at], Some(&word[at + 1..])),
                None => (word, None),
            };
            // C: get_optidx_abbrev.
            let mut nabbrev = 0;
            let mut exact = false;
            let mut opti = 0;
            for (i, opt) in C_SEARCH_OPTS.iter().enumerate() {
                if opt.name.starts_with(name) {
                    nabbrev += 1;
                    opti = i;
                    if opt.name.len() == name.len() {
                        exact = true;
                        break;
                    }
                }
            }
            if !exact && nabbrev > 1 {
                return Err(format!(
                    "Abbreviated option \"{}\" is ambiguous.",
                    c_prefix24(word)
                ));
            }
            if nabbrev == 0 {
                return Err(format!("No such option \"{}\".", c_prefix24(word)));
            }
            let opt = &C_SEARCH_OPTS[opti];
            let value = if opt.kind == SearchOptKind::Flag {
                if inline.is_some() {
                    return Err(format!(
                        "Option {} does not take an argument.",
                        c_prefix24(opt.name)
                    ));
                }
                None
            } else if let Some(value) = inline {
                Some(value)
            } else if let Some(&value) = argv.get(optind) {
                optind += 1;
                if opt.kind == SearchOptKind::Text && value.starts_with('-') {
                    return Err(format!(
                        "Arg looks like option? Use {}={} if you really mean it.",
                        c_prefix24(opt.name),
                        c_prefix24(value)
                    ));
                }
                Some(value)
            } else {
                return Err(format!(
                    "Option {} requires an argument.",
                    c_prefix24(opt.name)
                ));
            };
            set(opti, value)?;
            continue;
        }

        // A string of one-letter options, `-abc` or `-Wvalue`.
        let bytes = word.as_bytes();
        let mut pos = 1;
        while pos < bytes.len() {
            let c = bytes[pos];
            let Some(opti) = C_SEARCH_OPTS
                .iter()
                .position(|opt| opt.name.as_bytes().get(1) == Some(&c))
            else {
                return Err(format!("No such option \"-{}\".", char::from(c)));
            };
            let opt = &C_SEARCH_OPTS[opti];
            if opt.kind == SearchOptKind::Flag {
                set(opti, None)?;
                pos += 1;
                continue;
            }
            let value = if pos + 1 < bytes.len() {
                // `c` matched an option name, so it is ASCII.
                &word[pos + 1..]
            } else if let Some(&value) = argv.get(optind) {
                optind += 1;
                if opt.kind == SearchOptKind::Text && value.starts_with('-') {
                    return Err(format!(
                        "Arg looks like option? Use {}{} if you really mean it.",
                        c_prefix24(opt.name),
                        c_prefix24(value)
                    ));
                }
                value
            } else {
                return Err(format!(
                    "Option {} requires an argument",
                    c_prefix24(opt.name)
                ));
            };
            set(opti, Some(value))?;
            break;
        }
    }
    let nargs = argv.len().saturating_sub(optind);

    // C: esl_opt_VerifyConfig: required options first, then conflicts,
    // each in table order.
    let is_set = |name: &str| {
        C_SEARCH_OPTS
            .iter()
            .position(|opt| opt.name == name)
            .is_some_and(|i| values[i].is_some())
    };
    for (i, opt) in C_SEARCH_OPTS.iter().enumerate() {
        let Some(required) = opt.required else {
            continue;
        };
        if values[i].is_some() && required.split(',').any(|name| !is_set(name)) {
            return Err(format!(
                "Option {} requires (or has no effect without) option(s) {}",
                c_prefix24(opt.name),
                c_prefix24(required)
            ));
        }
    }
    for (i, opt) in C_SEARCH_OPTS.iter().enumerate() {
        let Some(incompat) = opt.incompat else {
            continue;
        };
        if values[i].is_some()
            && incompat
                .split(',')
                .any(|name| name != opt.name && is_set(name))
        {
            return Err(format!(
                "Option {} is incompatible with option(s) {}",
                c_prefix24(opt.name),
                c_prefix24(incompat)
            ));
        }
    }
    Ok(ParsedSearchOpts { values, nargs })
}

/// C: verify_type_and_range (easel/esl_getopts.c) for a value given on the
/// command line.
fn verify_search_opt_value(opt: &SearchOptDef, value: &str) -> Result<(), String> {
    let name = c_prefix24(opt.name);
    let shown = c_prefix24(value);
    match opt.kind {
        SearchOptKind::Flag | SearchOptKind::Text => {}
        SearchOptKind::Int => {
            if !c_is_integer(value) {
                return Err(format!(
                    "Option {name} takes integer arg; got {shown} on cmdline"
                ));
            }
            if let Some(range) = opt.range {
                if !c_value_in_range(f64::from(c_atoi(value)), range, c_atoi_f64) {
                    return Err(format!(
                        "option {name} takes integer arg in range {}; got {shown} on cmdline",
                        c_prefix24(range)
                    ));
                }
            }
        }
        SearchOptKind::Real => {
            if !c_is_real(value) {
                return Err(format!(
                    "Option {name} takes real-valued arg; got {shown} on cmdline"
                ));
            }
            if let Some(range) = opt.range {
                if !c_value_in_range(c_strtod(value).0, range, |s| c_strtod(s).0) {
                    return Err(format!(
                        "Option {name} takes real-valued arg in range {}; got {shown} on cmdline",
                        c_prefix24(range)
                    ));
                }
            }
        }
    }
    Ok(())
}

/// C: verify_integer_range / verify_real_range with parse_rangestring
/// (easel/esl_getopts.c): whether `x` lies in a range written `n>a`,
/// `n>=a`, `n<b`, `n<=b`, `a<n<b` or with `<=` (`x` for reals). `bound`
/// converts a bound's text as C does (`atoi` or `atof`). A range C would
/// call malformed admits every value.
fn c_value_in_range(x: f64, range: &str, bound: impl Fn(&str) -> f64) -> bool {
    let bytes = range.as_bytes();
    let Some(at) = range.find(['n', 'x']) else {
        return true;
    };
    let (mut lower, mut geq, mut upper, mut leq) = (None, false, None, false);
    let after = |i: usize| bytes.get(i).copied();
    if at == 0 {
        match after(1) {
            Some(b'>') => {
                geq = after(2) == Some(b'=');
                lower = Some(bound(&range[if geq { 3 } else { 2 }..]));
            }
            Some(b'<') => {
                leq = after(2) == Some(b'=');
                upper = Some(bound(&range[if leq { 3 } else { 2 }..]));
            }
            _ => return true,
        }
    } else {
        if after(at + 1) != Some(b'<') {
            return true;
        }
        leq = after(at + 2) == Some(b'=');
        upper = Some(bound(&range[at + if leq { 3 } else { 2 }..]));
        let mut before = at - 1;
        if bytes[before] == b'=' {
            geq = true;
            if before == 0 {
                return true;
            }
            before -= 1;
        }
        if bytes[before] != b'<' {
            return true;
        }
        lower = Some(bound(range));
    }
    // NaN fails every bound, as in C.
    let above = lower.is_none_or(|lower| if geq { x >= lower } else { x > lower });
    let below = upper.is_none_or(|upper| if leq { x <= upper } else { x < upper });
    above && below
}

/// C `isspace()` on a byte, in the "C" locale.
fn c_isspace_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// C: `strtol(s, &end, 10)`: the value (saturated as glibc saturates a
/// `long`) and the number of bytes converted (0 when nothing converts).
fn c_strtol_len(text: &str) -> (i64, usize) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && c_isspace_byte(bytes[i]) {
        i += 1;
    }
    let negative = bytes.get(i) == Some(&b'-');
    if matches!(bytes.get(i), Some(b'-' | b'+')) {
        i += 1;
    }
    let digits = i;
    let mut value: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        let d = i64::from(bytes[i] - b'0');
        value = if negative {
            value.saturating_mul(10).saturating_sub(d)
        } else {
            value.saturating_mul(10).saturating_add(d)
        };
        i += 1;
    }
    if i == digits {
        return (0, 0);
    }
    (value, i)
}

/// C: `atoi()`, `(int) strtol(s, NULL, 10)`.
fn c_atoi(text: &str) -> i32 {
    c_strtol_len(text).0 as i32
}

fn c_atoi_f64(text: &str) -> f64 {
    f64::from(c_atoi(text))
}

/// C: esl_str_IsInteger (easel/easel.c): `strtol` converts something and
/// only white space follows.
fn c_is_integer(text: &str) -> bool {
    let (_, used) = c_strtol_len(text);
    used > 0 && text.as_bytes()[used..].iter().all(|&b| c_isspace_byte(b))
}

/// C: esl_str_IsReal (easel/easel.c): `strtod` converts something and only
/// white space follows.
fn c_is_real(text: &str) -> bool {
    let (value, used) = c_strtod(text);
    !(value == 0.0 && used == 0) && text.as_bytes()[used..].iter().all(|&b| c_isspace_byte(b))
}

/// C: `strtod()` in the "C" locale: the value and the number of bytes
/// converted (0 when nothing converts). Takes decimal and hexadecimal
/// forms, `inf`/`infinity` and `nan`/`nan(...)`, with an optional sign.
fn c_strtod(text: &str) -> (f64, usize) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && c_isspace_byte(bytes[i]) {
        i += 1;
    }
    let sign_at = i;
    let negative = bytes.get(i) == Some(&b'-');
    if matches!(bytes.get(i), Some(b'-' | b'+')) {
        i += 1;
    }
    let signed = |v: f64| if negative { -v } else { v };
    let rest = &bytes[i..];
    let starts_with_ci =
        |word: &[u8]| rest.len() >= word.len() && rest[..word.len()].eq_ignore_ascii_case(word);
    if starts_with_ci(b"infinity") {
        return (signed(f64::INFINITY), i + 8);
    }
    if starts_with_ci(b"inf") {
        return (signed(f64::INFINITY), i + 3);
    }
    if starts_with_ci(b"nan") {
        let mut end = i + 3;
        if bytes.get(end) == Some(&b'(') {
            let mut j = end + 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if bytes.get(j) == Some(&b')') {
                end = j + 1;
            }
        }
        return (signed(f64::NAN), end);
    }
    let hex_digit = |b: u8| char::from(b).to_digit(16);
    if rest.len() > 2
        && rest[0] == b'0'
        && (rest[1] | 0x20) == b'x'
        && (hex_digit(rest[2]).is_some()
            || (rest[2] == b'.' && rest.get(3).copied().and_then(hex_digit).is_some()))
    {
        let mut j = i + 2;
        let mut mantissa = 0.0f64;
        let mut exponent: i64 = 0;
        while let Some(d) = bytes.get(j).copied().and_then(hex_digit) {
            mantissa = mantissa * 16.0 + f64::from(d);
            j += 1;
        }
        if bytes.get(j) == Some(&b'.') {
            j += 1;
            while let Some(d) = bytes.get(j).copied().and_then(hex_digit) {
                mantissa = mantissa * 16.0 + f64::from(d);
                exponent -= 4;
                j += 1;
            }
        }
        if matches!(bytes.get(j), Some(b'p' | b'P')) {
            let (e, used) = c_strtol_len(&text[j + 1..]);
            // strtol skips white space, which strtod's exponent does not allow.
            if used > 0 && !c_isspace_byte(bytes[j + 1]) {
                exponent = exponent.saturating_add(e);
                j += 1 + used;
            }
        }
        let exponent = exponent.clamp(-4000, 4000) as i32;
        return (signed(mantissa * 2f64.powi(exponent)), j);
    }
    let mut j = i;
    let mut ndigits = 0;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
        ndigits += 1;
    }
    if bytes.get(j) == Some(&b'.') {
        j += 1;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
            ndigits += 1;
        }
    }
    if ndigits == 0 {
        return (0.0, 0);
    }
    if matches!(bytes.get(j), Some(b'e' | b'E')) {
        let mut k = j + 1;
        if matches!(bytes.get(k), Some(b'-' | b'+')) {
            k += 1;
        }
        if bytes.get(k).is_some_and(u8::is_ascii_digit) {
            while k < bytes.len() && bytes[k].is_ascii_digit() {
                k += 1;
            }
            j = k;
        }
    }
    let number = &text[sign_at..j];
    // Rust's parser takes the same decimal forms (`1.`, `.5`, `+1e3`).
    let value = number.parse::<f64>().unwrap_or(0.0);
    (value, j)
}

/// C: the parts of `p7_pipeline_Create`, `p7_builder_Create` and the
/// daemon's worker threads that read the request's options
/// (hmmer/src/hmmdwrkr.c): the search settings of a parsed options line.
fn search_options_from(opts: &ParsedSearchOpts) -> SearchOptions {
    let mut parsed = SearchOptions::default();
    let positive = |v: i32| usize::try_from(v).unwrap_or(0);
    if let Some(v) = opts.real("-E") {
        parsed.e_value_threshold = v;
    }
    parsed.t = opts.real("-T");
    parsed.z = opts.real("-Z");
    if let Some(v) = opts.real("--domE") {
        parsed.dom_e_value_threshold = v;
    }
    parsed.dom_t = opts.real("--domT");
    parsed.domz = opts.real("--domZ");
    if let Some(v) = opts.real("--incE") {
        parsed.inc_e = v;
    }
    parsed.inc_t = opts.real("--incT");
    if let Some(v) = opts.real("--incdomE") {
        parsed.inc_dome = v;
    }
    parsed.inc_dom_t = opts.real("--incdomT");
    if opts.get("--cut_ga").is_some() {
        parsed.bit_cutoff = BitCutoff::GA;
    }
    if opts.get("--cut_nc").is_some() {
        parsed.bit_cutoff = BitCutoff::NC;
    }
    if opts.get("--cut_tc").is_some() {
        parsed.bit_cutoff = BitCutoff::TC;
    }
    parsed.max = opts.get("--max").is_some();
    if let Some(v) = opts.real("--F1") {
        parsed.f1 = v;
    }
    if let Some(v) = opts.real("--F2") {
        parsed.f2 = v;
    }
    if let Some(v) = opts.real("--F3") {
        parsed.f3 = v;
    }
    parsed.nobias = opts.get("--nobias").is_some();
    parsed.nonull2 = opts.get("--nonull2").is_some();
    if let Some(v) = opts.int("--seed") {
        // C hands the int seed to esl_randomness_CreateFast as uint32_t.
        parsed.seed = v as u32;
    }
    if let Some(v) = opts.real("--popen") {
        parsed.popen = v;
    }
    if let Some(v) = opts.real("--pextend") {
        parsed.pextend = v;
    }
    if let Some(v) = opts.get("--mx") {
        parsed.mx = v.to_string();
    }
    parsed.mxfile = opts.get("--mxfile").map(str::to_string);
    if let Some(v) = opts.int("--EmL") {
        parsed.em_l = positive(v);
    }
    if let Some(v) = opts.int("--EmN") {
        parsed.em_n = positive(v);
    }
    if let Some(v) = opts.int("--EvL") {
        parsed.ev_l = positive(v);
    }
    if let Some(v) = opts.int("--EvN") {
        parsed.ev_n = positive(v);
    }
    if let Some(v) = opts.int("--EfL") {
        parsed.ef_l = positive(v);
    }
    if let Some(v) = opts.int("--EfN") {
        parsed.ef_n = positive(v);
    }
    if let Some(v) = opts.real("--Eft") {
        parsed.eft = v;
    }
    parsed
}

/// C: process_searchopts (hmmer/src/hmmdutils.c) on the spoofed command
/// line `hmmpgmd <options>`: the search settings, the parsed options, and
/// the `--seqdb_ranges` ranges. The error is Easel's message.
fn parse_hmmpgmd_search_options(
    cmdline: &str,
) -> Result<(SearchOptions, ParsedSearchOpts, Option<Vec<DbRange>>), String> {
    let opts = c_search_getopts(cmdline)?;
    let ranges = opts
        .get("--seqdb_ranges")
        .map(parse_db_ranges)
        .transpose()?;
    Ok((search_options_from(&opts), opts, ranges))
}

fn parse_db_ranges(value: &str) -> Result<Vec<DbRange>, String> {
    let mut ranges = Vec::new();
    for part in value.split(',') {
        let (start, end) = part.split_once("..").ok_or_else(|| {
            format!("--seqdb_ranges takes coords <from>..<to>; {part} not recognized")
        })?;
        let start = start.parse::<usize>().map_err(|_| {
            format!("--seqdb_ranges takes coords <from>..<to>; {part} not recognized")
        })?;
        let end = end.parse::<usize>().map_err(|_| {
            format!("--seqdb_ranges takes coords <from>..<to>; {part} not recognized")
        })?;
        if start == 0 || end < start {
            return Err(format!(
                "--seqdb_ranges takes coords <from>..<to>; {part} not recognized"
            ));
        }
        ranges.push(DbRange { start, end });
    }
    if ranges.is_empty() {
        return Err("--seqdb_ranges requires coords <from>..<to>".to_string());
    }
    Ok(ranges)
}

fn parse_client_query(query: &str, db_mode: DbMode) -> Result<ClientQuery, String> {
    let query = query.trim_start();
    if query.starts_with('>') {
        return parse_fasta_query(query).map(|(name, desc, seq)| ClientQuery::Sequence {
            name,
            desc,
            seq,
        });
    }
    if query.starts_with("HMM") {
        if db_mode == DbMode::Hmm {
            return Err("A HMM cannot be used to search a hmm database".to_string());
        }
        // C: p7_hmmfile_Read with the amino alphabet clientside_loop made
        // fails at the HMM's ALPH line when it names another alphabet.
        if let Some(alph) = non_amino_hmm_alphabet(query) {
            return Err(format!(
                "{HMM_ALPHABET_MISMATCH}: was amino, but current HMM says {alph}"
            ));
        }
        return parse_hmm_query(query).map(ClientQuery::Hmm);
    }
    Err("Unknown query sequence/hmm format".to_string())
}

/// The start of C's message for an HMM query in another alphabet
/// (p7_hmmfile.c, after hmmdmstr.c's "Error reading query hmm: ").
const HMM_ALPHABET_MISMATCH: &str = "Error reading query hmm: Alphabet type mismatch";

/// The alphabet word of an HMM query's `ALPH` line, as written, when it
/// names an alphabet other than amino (C: esl_abc_EncodeType; `nucleic` in
/// HMMER2 files). Only the header, before the `HMM` line, is looked at.
fn non_amino_hmm_alphabet(query: &str) -> Option<&str> {
    for line in query.lines().skip(1) {
        let mut words = line.split_ascii_whitespace();
        match words.next() {
            Some("HMM") => return None,
            Some("ALPH") => {
                let alph = words.next()?;
                let other = ["dna", "rna", "coins", "dice", "nucleic"]
                    .iter()
                    .any(|name| alph.eq_ignore_ascii_case(name));
                return other.then_some(alph);
            }
            _ => {}
        }
    }
    None
}

fn parse_fasta_query(fasta: &str) -> Result<(String, String, String), String> {
    let mut lines = fasta.lines();
    let header = lines
        .next()
        .ok_or_else(|| "Missing search sequence/hmm".to_string())?;
    if !header.starts_with('>') {
        return Err("Unknown query sequence/hmm format".to_string());
    }
    let mut header_parts = header[1..].splitn(2, char::is_whitespace);
    let name = header_parts
        .next()
        .ok_or_else(|| "Error parsing FASTA sequence".to_string())?;
    if name.is_empty() {
        return Err("Error parsing FASTA sequence".to_string());
    }
    let desc = header_parts.next().unwrap_or("").trim().to_string();
    let seq: String = lines
        .take_while(|line| line.trim_end() != "//")
        .map(str::trim)
        .collect();
    // C: esl_sqio_Parse into a digital amino sequence (hmmdmstr.c
    // `process_QueryCmd`): an illegal residue fails the parse.
    let dsq = Alphabet::amino()
        .digitize_checked(seq.as_bytes())
        .map_err(|_| "Error parsing FASTA sequence".to_string())?;
    if dsq.len() <= 2 {
        return Err("Error zero length FASTA sequence".to_string());
    }
    Ok((name.to_string(), desc, seq))
}

fn parse_hmm_query(query: &str) -> Result<Hmm, String> {
    let mut record = String::new();
    let mut saw_end = false;
    for line in query.lines() {
        record.push_str(line);
        record.push('\n');
        if line.trim_end() == "//" {
            saw_end = true;
            break;
        }
    }
    if !saw_end {
        return Err("Error reading query hmm: missing // terminator".to_string());
    }

    let mut hmms = hmmfile::read_hmms(BufReader::new(Cursor::new(record.into_bytes())))
        .map_err(|e| format!("Error reading query hmm: {e}"))?;
    if hmms.len() != 1 {
        return Err(format!(
            "Error reading query hmm: expected one HMM, found {}",
            hmms.len()
        ));
    }
    Ok(hmms.remove(0))
}

fn write_c_status(stream: &mut TcpStream, status: u32, msg_size: u64) -> std::io::Result<()> {
    stream.write_all(&status.to_be_bytes())?;
    stream.write_all(&msg_size.to_be_bytes())
}

/// C: print_client_msg (hmmer/src/hmmdmstr.c): an `HMMD_SEARCH_STATUS`
/// with `status`, then the message and its terminating NUL.
fn write_c_error(stream: &mut TcpStream, status: u32, message: &str) -> std::io::Result<()> {
    write_c_status(stream, status, message.len() as u64 + 1)?;
    stream.write_all(message.as_bytes())?;
    stream.write_all(&[0])
}

/// C: p7_hit_Serialize (hmmer/src/p7_hit.c) for a hit as a daemon worker
/// sends it: no window, sequence index or subsequence start (protein
/// searches leave them 0), and no reported/included domain counts yet.
fn serialize_p7_hit(out: &mut Vec<u8>, hit: &SearchHit) {
    let mut presence = 0;
    if !hit.acc.is_empty() {
        presence |= P7_HIT_ACC_PRESENT;
    }
    if !hit.desc.is_empty() {
        presence |= P7_HIT_DESC_PRESENT;
    }
    let name = hit.name.as_bytes();
    let acc = hit.acc.as_bytes();
    let desc = hit.desc.as_bytes();
    let serialized_size = P7_HIT_BASE_SIZE
        + name.len()
        + 1
        + if presence & P7_HIT_ACC_PRESENT != 0 {
            acc.len() + 1
        } else {
            0
        }
        + if presence & P7_HIT_DESC_PRESENT != 0 {
            desc.len() + 1
        } else {
            0
        };

    write_u32(out, serialized_size as u32);
    write_i32(out, 0);
    write_f64(out, hit.sortkey);
    write_f32(out, hit.score);
    write_f32(out, hit.pre_score);
    write_f32(out, hit.sum_score);
    write_f64(out, hit.lnp);
    write_f64(out, hit.pre_lnp);
    write_f64(out, hit.sum_lnp);
    write_f32(out, hit.nexpected);
    write_i32(out, hit.nregions);
    write_i32(out, hit.nclustered);
    write_i32(out, hit.noverlaps);
    write_i32(out, hit.nenvelopes);
    write_i32(out, hit.domains.len().min(i32::MAX as usize) as i32);
    write_u32(out, hit.flags);
    write_i32(out, 0);
    write_i32(out, 0);
    write_i32(out, hit.best_domain);
    write_i64(out, 0);
    write_i64(out, 0);
    out.push(presence);
    out.extend_from_slice(name);
    out.push(0);
    if presence & P7_HIT_ACC_PRESENT != 0 {
        out.extend_from_slice(acc);
        out.push(0);
    }
    if presence & P7_HIT_DESC_PRESENT != 0 {
        out.extend_from_slice(desc);
        out.push(0);
    }

    for domain in &hit.domains {
        serialize_p7_domain(out, hit, domain);
    }
}

/// C: p7_domain_Serialize (hmmer/src/p7_domain.c). The ORF coordinates are
/// 0 (C leaves them unset for protein hits) and the bias is in nats, as C's
/// pipeline computes it: `p7_FLogsum(0, log(bg->omega) + domcorrection)`
/// with null2 on, 0 without.
fn serialize_p7_domain(out: &mut Vec<u8>, hit: &SearchHit, domain: &Domain) {
    let dombias = if hit.null2 {
        let omega = 1.0f32 / 256.0;
        logsum::p7_flogsum(
            0.0,
            (f64::from(omega).ln() + f64::from(domain.domcorrection)) as f32,
        )
    } else {
        0.0
    };
    write_u32(out, P7_DOMAIN_BASE_SIZE as u32);
    write_i64(out, domain.ienv);
    write_i64(out, domain.jenv);
    write_i64(out, domain.iali);
    write_i64(out, domain.jali);
    write_i64(out, 0);
    write_i64(out, 0);
    write_f32(out, domain.envsc);
    write_f32(out, domain.domcorrection);
    write_f32(out, dombias);
    write_f32(out, domain.oasc);
    write_f32(out, domain.bitscore);
    write_f64(out, domain.lnp);
    write_i32(out, i32::from(domain.is_reported));
    write_i32(out, i32::from(domain.is_included));
    write_i32(out, 0);
    serialize_p7_alidisplay(out, hit, domain.ad.as_ref());
}

fn serialize_p7_alidisplay(out: &mut Vec<u8>, hit: &SearchHit, ad: Option<&AliDisplay>) {
    let n = ad.map(|ad| ad.model.len()).unwrap_or(0);
    let empty = "";
    let model = ad.map(|ad| ad.model.as_str()).unwrap_or(empty);
    let mline = ad.map(|ad| ad.mline.as_str()).unwrap_or(empty);
    let aseq = ad.map(|ad| ad.aseq.as_str()).unwrap_or(empty);
    let ppline = ad.map(|ad| ad.ppline.as_str()).unwrap_or(empty);
    let rfline = ad
        .and_then(|ad| (!ad.rfline.is_empty()).then_some(ad.rfline.as_str()))
        .unwrap_or(empty);
    let hmmfrom = ad.map(|ad| ad.hmmfrom as i32).unwrap_or(-1);
    let hmmto = ad.map(|ad| ad.hmmto as i32).unwrap_or(-1);
    let sqfrom = ad.map(|ad| ad.sqfrom as i64).unwrap_or(0);
    let sqto = ad.map(|ad| ad.sqto as i64).unwrap_or(0);

    // C: p7_alidisplay_Create: the model's CS annotation under its match
    // and delete columns, '.' under inserts (the model line's '.').
    let csline: String = match (ad, hit.cs.as_deref()) {
        (Some(ad), Some(cs)) => {
            let mut k = ad.hmmfrom;
            ad.model
                .bytes()
                .map(|c| {
                    if c == b'.' {
                        '.'
                    } else {
                        let a = cs.get(k).copied().unwrap_or(b' ') as char;
                        k += 1;
                        a
                    }
                })
                .collect()
        }
        _ => String::new(),
    };

    let mut presence = P7_ALIDISPLAY_ASEQ_PRESENT;
    if !rfline.is_empty() {
        presence |= P7_ALIDISPLAY_RFLINE_PRESENT;
    }
    if hit.cs.is_some() && ad.is_some() {
        presence |= P7_ALIDISPLAY_CSLINE_PRESENT;
    }
    if !ppline.is_empty() {
        presence |= P7_ALIDISPLAY_PPLINE_PRESENT;
    }

    let mut serialized_size = P7_ALIDISPLAY_BASE_SIZE + model.len() + 1 + mline.len() + 1;
    if presence & P7_ALIDISPLAY_RFLINE_PRESENT != 0 {
        serialized_size += rfline.len() + 1;
    }
    if presence & P7_ALIDISPLAY_CSLINE_PRESENT != 0 {
        serialized_size += csline.len() + 1;
    }
    if presence & P7_ALIDISPLAY_ASEQ_PRESENT != 0 {
        serialized_size += aseq.len() + 1;
    }
    if presence & P7_ALIDISPLAY_PPLINE_PRESENT != 0 {
        serialized_size += ppline.len() + 1;
    }
    for value in [
        &hit.hmm_name,
        &hit.hmm_acc,
        &hit.hmm_desc,
        &hit.seq_name,
        &hit.seq_acc,
        &hit.seq_desc,
    ] {
        serialized_size += value.len() + 1;
    }

    write_u32(out, serialized_size as u32);
    write_i32(out, n.min(i32::MAX as usize) as i32);
    write_i32(out, hmmfrom);
    write_i32(out, hmmto);
    write_i32(out, hit.model_length);
    write_i64(out, sqfrom);
    write_i64(out, sqto);
    write_i64(out, hit.sequence_length);
    out.push(presence);
    if presence & P7_ALIDISPLAY_RFLINE_PRESENT != 0 {
        write_c_string(out, rfline);
    }
    if presence & P7_ALIDISPLAY_CSLINE_PRESENT != 0 {
        write_c_string(out, &csline);
    }
    write_c_string(out, model);
    write_c_string(out, mline);
    if presence & P7_ALIDISPLAY_ASEQ_PRESENT != 0 {
        write_c_string(out, aseq);
    }
    if presence & P7_ALIDISPLAY_PPLINE_PRESENT != 0 {
        write_c_string(out, ppline);
    }
    write_c_string(out, &hit.hmm_name);
    write_c_string(out, &hit.hmm_acc);
    write_c_string(out, &hit.hmm_desc);
    write_c_string(out, &hit.seq_name);
    write_c_string(out, &hit.seq_acc);
    write_c_string(out, &hit.seq_desc);
}

fn write_c_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(value.as_bytes());
    out.push(0);
}

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn write_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn write_i64(out: &mut Vec<u8>, value: i64) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn write_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_bits().to_be_bytes());
}

fn write_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&value.to_bits().to_be_bytes());
}

/// The names a hit reports: its own (the target's), and the model's and
/// sequence's in its alignments.
struct HitNames<'a> {
    name: &'a str,
    acc: &'a str,
    desc: &'a str,
    hmm_name: &'a str,
    seq_name: &'a str,
    seq_acc: &'a str,
    seq_desc: &'a str,
}

impl SearchHit {
    /// C: the hit p7_Pipeline (hmmer/src/p7_pipeline.c) adds for a target:
    /// sort key `-lnP` (the score when inclusion is by score), flags only
    /// from model-specific cutoffs, and the first best-scoring domain.
    fn from_pipeline_hit(
        hit: &Hit,
        names: HitNames<'_>,
        hmm: &Hmm,
        sequence_length: usize,
        options: &SearchOptions,
    ) -> Self {
        let inc_by_e = options.inc_t.is_none() && options.bit_cutoff == BitCutoff::None;
        let mut best_domain = 0usize;
        for (d, dom) in hit.dcl.iter().enumerate() {
            if dom.bitscore > hit.dcl[best_domain].bitscore {
                best_domain = d;
            }
        }
        SearchHit {
            name: names.name.to_string(),
            acc: names.acc.to_string(),
            desc: names.desc.to_string(),
            sortkey: if inc_by_e {
                -hit.lnp
            } else {
                f64::from(hit.score)
            },
            score: hit.score,
            pre_score: hit.pre_score,
            sum_score: hit.sum_score,
            lnp: hit.lnp,
            pre_lnp: hit.pre_lnp,
            sum_lnp: hit.sum_lnp,
            nexpected: hit.nexpected,
            nregions: hit.nregions.min(i32::MAX as usize) as i32,
            nclustered: hit.nclustered.min(i32::MAX as usize) as i32,
            noverlaps: hit.noverlaps.min(i32::MAX as usize) as i32,
            nenvelopes: hit.nenvelopes.min(i32::MAX as usize) as i32,
            flags: (if hit.flags & P7_IS_REPORTED != 0 {
                C_IS_REPORTED
            } else {
                0
            }) | (if hit.flags & P7_IS_INCLUDED != 0 {
                C_IS_INCLUDED
            } else {
                0
            }),
            best_domain: best_domain.min(i32::MAX as usize) as i32,
            hmm_name: names.hmm_name.to_string(),
            hmm_acc: hmm.acc.clone().unwrap_or_default(),
            hmm_desc: hmm.desc.clone().unwrap_or_default(),
            seq_name: names.seq_name.to_string(),
            seq_acc: names.seq_acc.to_string(),
            seq_desc: names.seq_desc.to_string(),
            model_length: hmm.m.min(i32::MAX as usize) as i32,
            sequence_length: sequence_length.min(i64::MAX as usize) as i64,
            null2: !options.nonull2,
            cs: hmm.cs.clone().filter(|_| hmm.flags & P7H_CS != 0),
            domains: hit.dcl.clone(),
        }
    }
}

fn accept_workers(listener: TcpListener, worker_pool: WorkerPool, init_body: Arc<Vec<u8>>) {
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                let worker_pool = Arc::clone(&worker_pool);
                let init_body = Arc::clone(&init_body);
                let spawned = thread::Builder::new()
                    .name("hmmpgmd-worker".to_string())
                    .spawn(move || {
                        if let Err(e) = initialize_worker(&mut stream, &init_body) {
                            eprintln!("Worker connection error: {}", e);
                            return;
                        }
                        eprintln!("Worker initialized");
                        lock_worker_pool(&worker_pool).push(WorkerConnection { stream });
                    });
                if let Err(e) = spawned {
                    eprintln!("Error starting a worker thread: {e}");
                }
            }
            Err(e) => eprintln!("Worker accept error: {}", e),
        }
    }
}

fn initialize_worker(stream: &mut TcpStream, init_body: &[u8]) -> std::io::Result<()> {
    write_header(
        stream,
        HmmdHeader {
            length: checked_u32_frame_len(init_body.len(), "worker init body")?,
            command: HMMD_CMD_INIT,
            status: 0,
        },
    )?;
    stream.write_all(init_body)?;
    stream.flush()?;

    let header = read_header(stream)?;
    if header.command != HMMD_CMD_INIT || header.status != 0 {
        return Err(std::io::Error::other("worker rejected INIT"));
    }
    let _ = read_limited_header_body(
        stream,
        header,
        MAX_HMMPGMD_INIT_BODY,
        "worker init response body",
    )?;
    Ok(())
}

/// C: worker_process (hmmer/src/hmmdwrkr.c): connect to the master, load
/// the databases its `HMMD_CMD_INIT` names, and answer its searches until
/// it sends `HMMD_CMD_SHUTDOWN` or closes the connection.
fn run_worker(host: &str, wport: u16, cpu: usize) -> ExitCode {
    logsum::p7_flogsuminit();
    let ncpus = worker_ncpus(cpu);
    eprintln!("Worker search CPU threads: {ncpus}");
    let mut state = ServerState {
        seq: None,
        hmm: None,
        pool: search_pool(ncpus),
        ncpus,
    };
    let addr = format!("{}:{}", host, wport);
    let mut stream = connect_to_master(&addr).unwrap_or_else(|e| {
        eprintln!("Cannot connect to master worker port {}: {}", addr, e);
        std::process::exit(1);
    });

    loop {
        let header = match read_header(&mut stream) {
            Ok(header) => header,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("Worker read failed: {}", e);
                return ExitCode::FAILURE;
            }
        };
        if !matches!(
            header.command,
            HMMD_CMD_INIT | HMMD_CMD_SEARCH | HMMD_CMD_SCAN | HMMD_CMD_SHUTDOWN
        ) {
            // C: worker_process logs an unknown command (read_Command has
            // already read its body) and waits for the next one.
            eprintln!(
                "unknown command {} ({})",
                header.command as i32, header.length as i32
            );
            let discarded = std::io::copy(
                &mut Read::take(&mut stream, u64::from(header.length)),
                &mut std::io::sink(),
            );
            match discarded {
                Ok(n) if n == u64::from(header.length) => continue,
                // C: read_Command ends the worker when the body is cut short.
                Ok(_) => return ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("Worker command body read failed: {}", e);
                    return ExitCode::FAILURE;
                }
            }
        }
        let max_len = worker_command_body_limit(header.command);
        let body =
            match read_limited_header_body(&mut stream, header, max_len, "worker command body") {
                Ok(body) => body,
                Err(e) => {
                    eprintln!("Worker command body read failed: {}", e);
                    return ExitCode::FAILURE;
                }
            };

        match header.command {
            HMMD_CMD_INIT => {
                // C: process_InitCmd; the reply echoes the command.
                let status = match load_worker_init_state(&body) {
                    Ok((seq, hmm)) => {
                        state.seq = seq;
                        state.hmm = hmm;
                        0
                    }
                    Err(message) => {
                        eprintln!("Worker INIT failed: {}", message);
                        1
                    }
                };
                if let Err(e) = write_header(
                    &mut stream,
                    HmmdHeader {
                        length: header.length,
                        command: HMMD_CMD_INIT,
                        status,
                    },
                )
                .and_then(|_| stream.write_all(&body))
                .and_then(|_| stream.flush())
                {
                    eprintln!("Worker INIT response failed: {}", e);
                    return ExitCode::FAILURE;
                }
                if status != 0 {
                    return ExitCode::FAILURE;
                }
                eprintln!("Data loaded into memory. Worker is ready.");
            }
            HMMD_CMD_SEARCH | HMMD_CMD_SCAN => {
                let result = run_worker_search(&state, header.command, &body);
                let write_result = match result {
                    Ok(payload) => write_c_status(&mut stream, 0, payload.len() as u64)
                        .and_then(|_| stream.write_all(&payload))
                        .and_then(|_| stream.flush()),
                    Err(message) => {
                        write_c_error(&mut stream, ESL_FAIL, &message).and_then(|_| stream.flush())
                    }
                };
                if let Err(e) = write_result {
                    eprintln!("Worker search response failed: {}", e);
                    return ExitCode::FAILURE;
                }
            }
            HMMD_CMD_SHUTDOWN => {
                let _ = write_header(
                    &mut stream,
                    HmmdHeader {
                        length: 0,
                        command: HMMD_CMD_SHUTDOWN,
                        status: 0,
                    },
                );
                let _ = stream.flush();
                return ExitCode::SUCCESS;
            }
            // Unknown commands were skipped above.
            _ => {}
        }
    }
}

/// C: setup_masterside_comm (hmmer/src/hmmdwrkr.c): connect to the master's
/// worker port. While the master refuses the connection (it is not
/// listening yet), wait and try again, forever: one second between tries,
/// doubling after every eleven tries up to 64 seconds. Any other error is
/// returned.
fn connect_to_master(addr: &str) -> std::io::Result<TcpStream> {
    let mut cnt = 0;
    let mut sec = 1;
    loop {
        match TcpStream::connect(addr) {
            Ok(stream) => return Ok(stream),
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
                thread::sleep(Duration::from_secs(sec));
                cnt += 1;
                if cnt > 10 {
                    cnt = 0;
                    if sec < 64 {
                        sec *= 2;
                    }
                }
            }
            Err(e) => return Err(e),
        }
    }
}

/// C: process_QueryCmd and process_SearchCmd (hmmer/src/hmmdwrkr.c): one
/// search command, answered with C's `send_results` payload.
fn run_worker_search(state: &ServerState, cmd: u32, body: &[u8]) -> Result<Vec<u8>, String> {
    let command = parse_worker_command_body(cmd, body)?;
    let clock = SearchClock::start();
    let mut reply = worker_search(state, &command, command.inx, command.cnt)?;
    clock.finish(&mut reply.stats);
    let payload = serialize_worker_reply(&reply);
    // C: send_results logs the reply.
    eprintln!("Bytes: {}  hits: {}  sent", payload.len(), reply.hits.len());
    Ok(payload)
}

fn read_header(stream: &mut TcpStream) -> std::io::Result<HmmdHeader> {
    let mut buf = [0; HMMD_HEADER_SIZE];
    stream.read_exact(&mut buf)?;
    Ok(HmmdHeader {
        length: u32::from_ne_bytes(buf[0..4].try_into().unwrap()),
        command: u32::from_ne_bytes(buf[4..8].try_into().unwrap()),
        status: u32::from_ne_bytes(buf[8..12].try_into().unwrap()),
    })
}

fn worker_command_body_limit(command: u32) -> usize {
    match command {
        HMMD_CMD_INIT => MAX_HMMPGMD_INIT_BODY,
        HMMD_CMD_SEARCH | HMMD_CMD_SCAN => MAX_HMMPGMD_SEARCH_BODY,
        HMMD_CMD_SHUTDOWN => MAX_HMMPGMD_SHUTDOWN_BODY,
        _ => 0,
    }
}

fn checked_u32_frame_len(len: usize, label: &str) -> std::io::Result<u32> {
    u32::try_from(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{label} is too large for an HMMD frame: {len} bytes"),
        )
    })
}

fn read_limited_header_body(
    stream: &mut TcpStream,
    header: HmmdHeader,
    max_len: usize,
    label: &str,
) -> std::io::Result<Vec<u8>> {
    read_limited_u64_body(stream, u64::from(header.length), max_len, label)
}

fn read_limited_u64_body(
    stream: &mut TcpStream,
    len: u64,
    max_len: usize,
    label: &str,
) -> std::io::Result<Vec<u8>> {
    let max_len_u64 = u64::try_from(max_len).unwrap_or(u64::MAX);
    if len > max_len_u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{label} is too large: {len} bytes > {max_len}"),
        ));
    }
    let len = usize::try_from(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{label} is too large for this platform: {len} bytes"),
        )
    })?;
    // Grow the buffer as bytes arrive, so a peer that announces a large body
    // and sends less cannot make us allocate the announced size up front.
    let mut body = Vec::with_capacity(len.min(64 * 1024));
    let read = Read::take(&mut *stream, len as u64).read_to_end(&mut body)?;
    if read != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("{label} is truncated: {read} of {len} bytes"),
        ));
    }
    Ok(body)
}

fn write_header(stream: &mut TcpStream, header: HmmdHeader) -> std::io::Result<()> {
    stream.write_all(&header.length.to_ne_bytes())?;
    stream.write_all(&header.command.to_ne_bytes())?;
    stream.write_all(&header.status.to_ne_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn hmmpgmd_frame_length_guards_reject_oversized_bodies_before_allocation() {
        assert!(checked_u32_frame_len((u32::MAX as usize) + 1, "test frame").is_err());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let join = std::thread::spawn(move || TcpStream::connect(addr).unwrap());
        let (mut server, _) = listener.accept().unwrap();
        let mut client = join.join().unwrap();

        let err = read_limited_u64_body(&mut server, u64::MAX, 1, "oversized payload").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("oversized payload is too large"));

        client.write_all(&[1, 2, 3, 4]).unwrap();
        let body = read_limited_u64_body(&mut server, 4, 4, "small payload").unwrap();
        assert_eq!(body, [1, 2, 3, 4]);
    }

    #[test]
    fn master_with_both_databases_parses() {
        // C `hmmpgmd.c` declares `--seqdb`/`--hmmdb` with `incomp = "--worker"`
        // only: the master may cache both.
        let args =
            Args::try_parse_from(["hmmpgmd", "--master", "--seqdb", "x.fa", "--hmmdb", "y.hmm"])
                .expect("master may cache both --seqdb and --hmmdb");
        assert!(args.master);
        assert_eq!(args.seqdb.as_deref(), Some(std::path::Path::new("x.fa")));
        assert_eq!(args.hmmdb.as_deref(), Some(std::path::Path::new("y.hmm")));
        assert!(args.worker.is_none());
    }

    #[test]
    fn master_conflicts_with_worker_and_workers_take_no_database() {
        let res = Args::try_parse_from(["hmmpgmd", "--master", "--worker", "127.0.0.1"]);
        assert!(res.is_err(), "--master and --worker are mutually exclusive");
        for db in ["--seqdb", "--hmmdb"] {
            let res = Args::try_parse_from(["hmmpgmd", "--worker", "127.0.0.1", db, "x"]);
            assert!(res.is_err(), "{db} is incompatible with --worker, as in C");
        }
    }

    #[test]
    fn zero_hit_payload_needs_the_offset_sentinel_and_no_trailing_bytes() {
        let mut payload = Vec::new();
        write_wire_stats(&mut payload, &WireStats::default(), &[]);
        assert_eq!(payload.len(), HMMD_SEARCH_STATS_SIZE);
        assert!(parse_search_payload(&payload).is_ok());

        let mut trailing = payload.clone();
        trailing.extend_from_slice(b"garbage");
        assert!(parse_search_payload(&trailing).is_err());

        payload[114..122].copy_from_slice(&0u64.to_be_bytes());
        assert!(parse_search_payload(&payload).is_err());
    }

    #[test]
    fn payload_with_huge_hit_count_is_rejected_without_allocating() {
        let mut payload = Vec::new();
        write_wire_stats(&mut payload, &WireStats::default(), &[]);
        payload[90..98].copy_from_slice(&u64::MAX.to_be_bytes());
        assert!(parse_search_payload(&payload).is_err());
    }

    #[test]
    fn hmmd_hmm_query_rejects_oversized_length_before_allocation() {
        let query = vec![0u8; C_P7_HMM_SHELL_SIZE];
        let err = parse_hmmd_hmm_query(&query, MAX_HMMD_HMM_QUERY_LENGTH + 1).unwrap_err();
        assert!(err.contains("query length out of range"));
    }

    fn sample_domain(iali: i64, bitscore: f32, lnp: f64) -> Domain {
        let ad = AliDisplay {
            model: "MKLVE".to_string(),
            mline: "MK+VE".to_string(),
            aseq: "MKIVE".to_string(),
            ppline: "*****".to_string(),
            rfline: "xxxxx".to_string(),
            hmmfrom: 1,
            hmmto: 5,
            sqfrom: iali as usize,
            sqto: iali as usize + 4,
        };
        Domain {
            iali,
            jali: iali + 4,
            ienv: iali - 1,
            jenv: iali + 5,
            bitscore,
            lnp,
            dombias: 0.5,
            oasc: 4.5,
            envsc: 50.0,
            domcorrection: 1.0,
            is_reported: false,
            is_included: false,
            ad: Some(ad),
        }
    }

    fn sample_search_hit(name: &str, lnp: f64, domains: Vec<Domain>) -> SearchHit {
        SearchHit {
            name: name.to_string(),
            acc: String::new(),
            desc: "a description".to_string(),
            sortkey: -lnp,
            score: 42.5,
            pre_score: 43.0,
            sum_score: 42.5,
            lnp,
            pre_lnp: lnp,
            sum_lnp: lnp,
            nexpected: 1.0,
            nregions: 1,
            nclustered: 0,
            noverlaps: 1,
            nenvelopes: 1,
            flags: 0,
            best_domain: 0,
            hmm_name: "modelA".to_string(),
            hmm_acc: "PF00001".to_string(),
            hmm_desc: "model description".to_string(),
            seq_name: name.to_string(),
            seq_acc: String::new(),
            seq_desc: "a description".to_string(),
            model_length: 5,
            sequence_length: 100,
            null2: true,
            cs: None,
            domains,
        }
    }

    fn sample_reply(hits: Vec<SearchHit>) -> Vec<u8> {
        serialize_worker_reply(&WorkerReply {
            stats: WireStats {
                nhits: hits.len() as u64,
                ..WireStats::default()
            },
            hits,
        })
    }

    #[test]
    fn serialized_hits_parse_with_their_domains() {
        let hit = sample_search_hit(
            "000000001",
            -30.0,
            vec![
                sample_domain(10, 42.5, -30.0),
                sample_domain(40, 12.0, -3.0),
            ],
        );
        let mut out = Vec::new();
        serialize_p7_hit(&mut out, &hit);
        let end = serialized_hit_payload_end(&out, 0).expect("hit payload should validate");
        assert_eq!(end, out.len(), "full hit payload must be exactly consumed");

        let wire = parse_wire_hit(&out).unwrap();
        assert_eq!(serialized_hit_name(&wire.bytes).unwrap(), "000000001");
        assert_eq!(wire.sortkey, 30.0);
        assert_eq!(wire.lnp, -30.0);
        assert_eq!(wire.domains.len(), 2);
        assert_eq!((wire.domains[1].iali, wire.domains[1].jali), (40, 44));
        assert_eq!(wire.domains[1].bitscore, 12.0);
        assert!(!wire.domains[0].is_reported);
    }

    /// C: p7_tophits_Threshold on merged hits: flags in C's bit values,
    /// domain flags against domZ = the reported count, and the counts.
    #[test]
    fn master_thresholds_follow_p7_tophits_threshold() {
        let reply = sample_reply(vec![
            // E = 100 * e^-30: reported and included; its second domain
            // (E = 1 * e^-3 = 0.05 with domZ = 1) is reported, not included.
            sample_search_hit(
                "000000001",
                -30.0,
                vec![
                    sample_domain(10, 42.5, -30.0),
                    sample_domain(40, 12.0, -3.0),
                ],
            ),
            // E = 100 * e^-1: not reported.
            sample_search_hit("000000002", -1.0, vec![sample_domain(10, 2.0, -1.0)]),
        ]);
        let (_, mut hits) = parse_search_payload(&reply).unwrap();
        let mut domz = 0.0;
        let options = SearchOptions::default();
        let (nrep, ninc) = tophits_threshold(
            &mut hits,
            &CThresholds::new(&options),
            100.0,
            &mut domz,
            true,
        );
        assert_eq!((nrep, ninc), (1, 1));
        assert_eq!(domz, 1.0);
        assert_eq!(hits[0].flags, C_IS_REPORTED | C_IS_INCLUDED);
        assert_eq!(hits[1].flags, 0);
        let first = parse_wire_hit(&hits[0].bytes).unwrap();
        assert_eq!((first.nreported, first.nincluded), (2, 1));
        assert!(first.domains[1].is_reported && !first.domains[1].is_included);
        let second = parse_wire_hit(&hits[1].bytes).unwrap();
        assert_eq!((second.nreported, second.nincluded), (0, 0));
    }

    /// C: workaround_bug_h74: of two domains with the same alignment only
    /// the better one stays reported.
    #[test]
    fn duplicate_domain_alignments_are_reported_once() {
        let reply = sample_reply(vec![sample_search_hit(
            "000000001",
            -30.0,
            vec![
                sample_domain(10, 40.0, -30.0),
                sample_domain(10, 42.0, -31.0),
            ],
        )]);
        let (_, mut hits) = parse_search_payload(&reply).unwrap();
        let mut domz = 0.0;
        tophits_threshold(
            &mut hits,
            &CThresholds::new(&SearchOptions::default()),
            1.0,
            &mut domz,
            true,
        );
        let hit = parse_wire_hit(&hits[0].bytes).unwrap();
        assert_eq!((hit.nreported, hit.nincluded), (1, 1));
        assert!(!hit.domains[0].is_reported && hit.domains[1].is_reported);
    }

    /// C: process_search splits the database evenly, the last worker taking
    /// the remainder; with ranges each share runs to its part of them.
    #[test]
    fn shares_split_as_c_process_search() {
        let plain = ShareSplitter {
            ranges: None,
            list: &[],
        };
        assert_eq!(plain.split(0, 10, 3), vec![(0, 3), (3, 3), (6, 4)]);
        assert_eq!(plain.split(0, 1, 2), vec![(0, 0), (0, 1)]);

        let list: Vec<usize> = (0..10).collect();
        let ranges = [DbRange { start: 2, end: 3 }, DbRange { start: 8, end: 10 }];
        let ranged = ShareSplitter {
            ranges: Some(&ranges),
            list: &list,
        };
        assert_eq!(ranged.count(10), 5);
        // Two of the five in range for the first worker (positions 0..3),
        // three for the second.
        assert_eq!(ranged.split(0, 5, 2), vec![(0, 3), (3, 7)]);
    }

    /// C: the block schedule of hmmdwrkr.c's search threads.
    #[test]
    fn worker_blocks_follow_c_schedule() {
        assert_eq!(c_worker_blocks(10, 2), vec![(0, 6), (6, 4)]);
        assert_eq!(c_worker_blocks(0, 2), Vec::<(usize, usize)>::new());
        let blocks = c_worker_blocks(100_000, 2);
        assert_eq!(blocks[0], (0, 5000));
        assert_eq!(blocks.iter().map(|b| b.1).sum::<usize>(), 100_000);
        assert_eq!(
            c_thread_order(10, 2),
            vec![(0..6).collect::<Vec<_>>(), (6..10).collect()]
        );
    }

    /// `text` (FASTA) as an hmmpgmd database (cachedb.c): the `#` line, and
    /// a database key opening each description. Returns the file's directory
    /// guard and path.
    fn pgmd_db(text: &str) -> (tempfile::TempDir, PathBuf) {
        let mut body = String::new();
        let (mut nseq, mut nres) = (0usize, 0usize);
        for line in text.lines() {
            if let Some(header) = line.strip_prefix('>') {
                nseq += 1;
                match header.split_once(' ') {
                    Some((name, desc)) => body.push_str(&format!(">{name} 1 {desc}\n")),
                    None => body.push_str(&format!(">{header} 1\n")),
                }
            } else {
                nres += line.trim().len();
                body.push_str(line);
                body.push('\n');
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.fa");
        std::fs::write(&path, format!("#{nres} {nseq} 1 {nseq} {nseq} t\n{body}")).unwrap();
        (dir, path)
    }

    fn state(seq: Option<SeqCache>, hmm: Option<HmmCache>) -> ServerState {
        ServerState {
            seq,
            hmm,
            pool: search_pool(1),
            ncpus: 1,
        }
    }

    fn test_seqdb() -> ServerState {
        let text = std::fs::read_to_string("hmmer/testsuite/20aa-alitest.fa").unwrap();
        let (_dir, path) = pgmd_db(&text);
        state(Some(load_seqdb(&path)), None)
    }

    fn test_hmmdb() -> ServerState {
        state(
            None,
            Some(load_hmmdb(Path::new("hmmer/testsuite/20aa.hmm"))),
        )
    }

    #[test]
    fn search_accepts_finite_nonpositive_filter_options() {
        for (database, state) in [("--seqdb", test_seqdb()), ("--hmmdb", test_hmmdb())] {
            let request = format!("@{database} 1 --F1 -1\n>q\nACDEFGHIKLMNPQRSTVWY\n//\n");
            let command = parse_c_client_command(&request).unwrap();
            let pool: WorkerPool = Arc::new(Mutex::new(Vec::new()));
            let reply = run_client_search(&state, &pool, &command).unwrap();
            let payload = &reply[HMMD_SEARCH_STATUS_SIZE..];
            assert_eq!(be_u64(&reply, 4) as usize, payload.len());
            assert_eq!(payload.len(), HMMD_SEARCH_STATS_SIZE);
            assert_eq!(be_u64(payload, HMMD_SEARCH_STATS_SIZE - 8), u64::MAX);
            let (stats, hits) = parse_search_payload(payload).unwrap();
            assert_eq!(stats.n_past_msv, 0);
            assert!(hits.is_empty());
        }
    }

    /// C: cachedb.c names sequences by position, keeps the description
    /// after the key word, and shuffles the search order.
    #[test]
    fn seqdb_is_cached_as_c_does() {
        let (_dir, path) = pgmd_db(
            ">target1 first target\nACDEFGHIKLMNPQRSTVWY\n>target2\nACDEFGHIKLMNPQRSTVWW\n",
        );
        let cache = load_seqdb(&path);
        assert_eq!(cache.seqs[0].name, "000000001");
        assert_eq!(cache.seqs[1].name, "000000002");
        assert_eq!(cache.descs, vec![Some("first target".to_string()), None]);
        assert_eq!(cache.id, "t");
        let mut sorted = cache.list.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1]);
        assert_eq!(cache.dbs.len(), 1);
        assert_eq!(cache.dbs[0].list, cache.list);
        assert_eq!(cache.dbs[0].k, 2);
    }

    /// A sequence query finds the database's sequences, as C's daemon does,
    /// and the master reports both.
    #[test]
    fn seqdb_sequence_query_finds_its_targets() {
        let (_dir, path) = pgmd_db(
            ">target1 first target\nACDEFGHIKLMNPQRSTVWY\n>target2\nACDEFGHIKLMNPQRSTVWW\n",
        );
        let state = state(Some(load_seqdb(&path)), None);
        let command = parse_c_client_command("@--seqdb 1\n>q\nACDEFGHIKLMNPQRSTVWY\n//\n").unwrap();
        let pool: WorkerPool = Arc::new(Mutex::new(Vec::new()));
        let reply = run_client_search(&state, &pool, &command).unwrap();
        let payload = &reply[HMMD_SEARCH_STATUS_SIZE..];
        let (stats, hits) = parse_search_payload(payload).unwrap();
        assert_eq!((stats.nhits, stats.nreported, stats.nincluded), (2, 2, 2));
        assert_eq!(be_u64(&reply, 4) as usize, payload.len());
        assert_eq!(be_u64(payload, HMMD_SEARCH_STATS_SIZE - 8), 0);
        assert_eq!(
            be_u64(payload, HMMD_SEARCH_STATS_SIZE),
            hits[0].bytes.len() as u64
        );
        assert_eq!((stats.n_past_msv, stats.n_past_fwd), (2, 2));
        assert_eq!(stats.z, 2.0);
        let names: Vec<String> = hits
            .iter()
            .map(|h| serialized_hit_name(&h.bytes).unwrap())
            .collect();
        assert_eq!(names, vec!["000000001", "000000002"]);
    }

    #[test]
    fn malformed_client_requests_return_errors() {
        let seqdb = test_seqdb();
        let hmmdb = test_hmmdb();
        let hmm_text = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
        let options = [
            "@--seqdb 1",
            "@--hmmdb 1",
            "@--seqdb",
            "@--seqdb 0",
            "@--seqdb -3",
            "@--seqdb x",
            "@--seqdb=2",
            "@--hmmdb 1 -E",
            "@--seqdb 1 -E nan --domE -1 --F1 inf",
            "@--seqdb 1 -T 1e400 --incT -inf --cut_ga --max",
            "@--hmmdb 1 --cut_tc --nobias --nonull2 --F3 0",
            "@--seqdb 1 -Z 0 --domZ -1 --seed 0 --popen 0.7",
            "@--seqdb 1 --seqdb_ranges 1..18446744073709551615",
            "@--seqdb 1 --seqdb_ranges 3..1",
            "@--seqdb 1 --seqdb_ranges ..",
            "@--seqdb 1 --seqdb_ranges 2..3,1..1,9..9",
            "@",
        ];
        let queries = [
            String::new(),
            "//\n".to_string(),
            ">q\n//\n".to_string(),
            ">\nACDE\n//\n".to_string(),
            ">q desc\nACDEFGHIKLMNPQRSTVWY\n//\n".to_string(),
            ">q\nAC DE\nFG\n//\n".to_string(),
            ">q\nAC1D#E\n//\n".to_string(),
            ">q\nAC--DE\n//\n".to_string(),
            ">q\nAC\u{fffd}DE\n//\n".to_string(),
            ">q\n\u{e9}\u{e9}\n//\n".to_string(),
            "HMM\n//\n".to_string(),
            hmm_text.clone(),
            hmm_text[..hmm_text.len() / 2].to_string(),
            "garbage\n//\n".to_string(),
        ];
        let pool: WorkerPool = Arc::new(Mutex::new(Vec::new()));
        for option in options {
            for query in &queries {
                let request = format!("{option}\n{query}");
                let Ok(command) = parse_c_client_command(&request) else {
                    continue;
                };
                for state in [&seqdb, &hmmdb] {
                    let _ = run_client_search(state, &pool, &command);
                }
            }
        }

        let err = parse_c_client_command("@--seqdb 1\n>q\nAC1DE\n//\n").unwrap_err();
        assert_eq!(
            (err.status, err.message.as_str()),
            (ESL_EFORMAT, "Error parsing FASTA sequence")
        );
        let err = parse_c_client_command("@--seqdb x\n>q\nACDE\n//\n").unwrap_err();
        assert_eq!(
            (err.status, err.message.as_str()),
            (
                ESL_ESYNTAX,
                "Failed to parse options string: Option --seqdb takes integer arg; got x on cmdline"
            )
        );
        for (options, message) in [
            ("--seqdb 1 --cpu 2", "No such option \"--cpu\"."),
            (
                "--seqdb 1 --hmmdb 1",
                "Option --hmmdb is incompatible with option(s) --seqdb",
            ),
            (
                "--hmmdb 1 --seqdb_ranges 1..2",
                "Option --seqdb_ranges requires (or has no effect without) option(s) --seqdb",
            ),
            (
                "--seqdb 1 -Z 0",
                "Option -Z takes real-valued arg in range x>0; got 0 on cmdline",
            ),
            (
                "--seqdb 1 -Z nan",
                "Option -Z takes real-valued arg in range x>0; got nan on cmdline",
            ),
            ("--seqdb 1 --bogus", "No such option \"--bogus\"."),
        ] {
            let err = parse_c_client_command(&format!("@{options}\n>q\nACDE\n//\n")).unwrap_err();
            assert_eq!(
                (err.status, err.message),
                (
                    ESL_ESYNTAX,
                    format!("Failed to parse options string: {message}")
                ),
                "options {options:?}"
            );
        }
        let err = parse_c_client_command("@--seqdb 1 extra\n>q\nACDE\n//\n").unwrap_err();
        assert_eq!(
            (err.status, err.message.as_str()),
            (ESL_FAIL, "Incorrect number of command line arguments.")
        );
        // An abbreviated option is taken as Easel takes it.
        let command = parse_c_client_command("@--hmm 1\n>q\nACDE\n//\n").unwrap();
        assert_eq!(command.cmd, HMMD_CMD_SCAN);
        let dna_hmm = std::fs::read_to_string("hmmer/tutorial/MADE1.hmm").unwrap();
        let err = parse_c_client_command(&format!("@--seqdb 1\n{dna_hmm}")).unwrap_err();
        assert_eq!(
            (err.status, err.message.as_str()),
            (
                ESL_EINCOMPAT,
                "Error reading query hmm: Alphabet type mismatch: was amino, but current HMM says DNA"
            )
        );
        let err = parse_c_client_command("@-E 1\n>q\nACDE\n//\n").unwrap_err();
        assert_eq!(
            (err.status, err.message.as_str()),
            (
                ESL_EINVAL,
                "No search database specified, --seqdb or --hmmdb."
            )
        );
        let command = parse_c_client_command("@--seqdb 2 -E 1\n>q\nACDE\n//\n").unwrap();
        assert_eq!((command.cmd, command.dbx), (HMMD_CMD_SEARCH, 1));
        assert_eq!(command.opts_line, "hmmpgmd --seqdb 2 -E 1\n");
        let err = run_client_search(&seqdb, &pool, &command).unwrap_err();
        assert_eq!(
            err.message,
            "Specified sequence database has not been loaded into the daemon. \n"
        );
    }

    /// Each options line with what Easel's esl_opt_ProcessSpoof and
    /// esl_opt_VerifyConfig give for C's `searchOpts` table (status and
    /// errbuf, or the number of words left), recorded from a C program
    /// linked with libeasel.
    #[test]
    fn search_options_parse_like_esl_getopts() {
        let cases: &[(&str, &str)] = &[
            ("--seqdb 1", "OK nargs=0"),
            ("--hmmdb 1", "OK nargs=0"),
            ("--seqdb 1 --hmmdb 1", "15 Option --hmmdb is incompatible with option(s) --seqdb"),
            ("--hmmdb 1 --seqdb_ranges 1..3", "15 Option --seqdb_ranges requires (or has no effect without) option(s) --seqdb"),
            ("--seqdb 1 --seqdb_ranges 1..3", "OK nargs=0"),
            ("--seqdb 1 --cpu 2", "15 No such option \"--cpu\"."),
            ("--seqdb 1 extra", "OK nargs=1"),
            ("--seqdb 1 -- extra", "OK nargs=1"),
            ("--seqdb 1 -", "OK nargs=1"),
            ("--seqdb 1 -Z 0", "15 Option -Z takes real-valued arg in range x>0; got 0 on cmdline"),
            ("--seqdb 1 -Z -1", "15 Option -Z takes real-valued arg in range x>0; got -1 on cmdline"),
            ("--seqdb 1 -Z nan", "15 Option -Z takes real-valued arg in range x>0; got nan on cmdline"),
            ("--seqdb 1 -Z inf", "OK nargs=0"),
            ("--seqdb 1 -Z 0x10", "OK nargs=0"),
            ("--seqdb 1 -Z 1e-300", "OK nargs=0"),
            ("--seqdb 1 -Z abc", "15 Option -Z takes real-valued arg; got abc on cmdline"),
            ("--seqdb 1 -Z 5x", "15 Option -Z takes real-valued arg; got 5x on cmdline"),
            ("--seqdb 1 -Z", "15 Option -Z requires an argument"),
            ("--seqdb 0", "15 option --seqdb takes integer arg in range n>0; got 0 on cmdline"),
            ("--seqdb -1", "15 option --seqdb takes integer arg in range n>0; got -1 on cmdline"),
            ("--seqdb abc", "15 Option --seqdb takes integer arg; got abc on cmdline"),
            ("--seqdb 1.5", "15 Option --seqdb takes integer arg; got 1.5 on cmdline"),
            ("--seqdb +2", "OK nargs=0"),
            ("--seqdb=3", "OK nargs=0"),
            ("--seq 1", "15 Abbreviated option \"--seq\" is ambiguous."),
            ("--hmm 1", "OK nargs=0"),
            ("--seqdb_r 1..2 --seqdb 1", "OK nargs=0"),
            ("--cut 1", "15 Abbreviated option \"--cut\" is ambiguous."),
            ("--cut_ga --seqdb 1", "OK nargs=0"),
            ("--cut_ga --cut_tc --seqdb 1", "15 Option --cut_ga is incompatible with option(s) -E,-T,--domE,--domT,--in"),
            ("--seqdb 1 -E 1 --cut_ga", "15 Option -E is incompatible with option(s) -E,-T,--cut_ga,--cut_nc,"),
            ("--seqdb 1 -E 1 -E 2", "15 Option -E has already been set on cmdline."),
            ("--seqdb 1 -E1", "OK nargs=0"),
            ("--seqdb 1 -E=1", "15 Option -E takes real-valued arg; got =1 on cmdline"),
            ("--seqdb 1 -T 5 -E 1", "15 Option -E is incompatible with option(s) -E,-T,--cut_ga,--cut_nc,"),
            ("--seqdb 1 --domE 0", "15 Option --domE takes real-valued arg in range x>0; got 0 on cmdline"),
            ("--seqdb 1 --popen 0.5", "15 Option --popen takes real-valued arg in range 0<=x<0.5; got 0.5 on cmdline"),
            ("--seqdb 1 --popen 0.49", "OK nargs=0"),
            ("--seqdb 1 --pextend 1", "15 Option --pextend takes real-valued arg in range 0<=x<1; got 1 on cmdline"),
            ("--seqdb 1 --Eft 0", "15 Option --Eft takes real-valued arg in range 0<x<1; got 0 on cmdline"),
            ("--seqdb 1 --Eft 0.5", "OK nargs=0"),
            ("--seqdb 1 --EmL 0", "15 option --EmL takes integer arg in range n>0; got 0 on cmdline"),
            ("--seqdb 1 --seed -1", "15 option --seed takes integer arg in range n>=0; got -1 on cmdline"),
            ("--seqdb 1 --seed 0", "OK nargs=0"),
            ("--seqdb 1 --seed 4294967296", "OK nargs=0"),
            ("--seqdb 1 --mx --mxfile", "15 Arg looks like option? Use --mx=--mxfile if you really mean it."),
            ("--seqdb 1 --mx PAM30 --mxfile x", "15 Option --mx is incompatible with option(s) --mxfile"),
            ("--seqdb 1 --mx=-x", "OK nargs=0"),
            ("--seqdb 1 --max --F1 0.5", "15 Option --max is incompatible with option(s) --F1,--F2,--F3"),
            ("--seqdb 1 --max --nobias", "15 Option --nobias is incompatible with option(s) --max"),
            ("--seqdb 1 --nobias --max", "15 Option --nobias is incompatible with option(s) --max"),
            ("--seqdb 1 --E 1", "15 Abbreviated option \"--E\" is ambiguous."),
            ("--seqdb 1 --T 1", "15 No such option \"--T\"."),
            ("--seqdb 1 --acc --noali", "OK nargs=0"),
            ("--seqdb 1 -mM", "15 Option -m is incompatible with option(s) -M"),
            ("--seqdb 1 -m -c 3 -l 5", "OK nargs=0"),
            ("--seqdb 1 -x", "15 No such option \"-x\"."),
            ("--seqdb 1 -cfoo", "15 Option -c takes integer arg; got foo on cmdline"),
            ("--seqdb 1 -Ec", "15 Option -E takes real-valued arg; got c on cmdline"),
            ("--seqdb 1 --max=1", "15 Option --max does not take an argument."),
            ("--seqdb 1 --informat -x", "15 Arg looks like option? Use --informat=-x if you really mean it."),
            ("--seqdb 1 --watson --crick", "OK nargs=0"),
            ("--seqdb 1 \"-E 1\"", "OK nargs=0"),
            ("--seqdb 1 \"--cut_ga\"", "OK nargs=0"),
            ("\"--seqdb 1\"", "15 No such option \"--seqdb 1\"."),
            ("--seqdb\t1\t-E\t2", "OK nargs=0"),
            ("--seqdb 1 -E 1e", "15 Option -E takes real-valued arg; got 1e on cmdline"),
            ("--seqdb 1 -E .5", "OK nargs=0"),
            ("--seqdb 1 -E 5.", "OK nargs=0"),
            ("--seqdb 1 -E +.5e-1", "OK nargs=0"),
            ("--seqdb 1 -E 0x1p-3", "OK nargs=0"),
            ("--seqdb 1 -E 0x", "15 Option -E takes real-valued arg; got 0x on cmdline"),
            ("--seqdb 1 -E infinity", "OK nargs=0"),
            ("--seqdb 1 -E nan(abc)", "15 Option -E takes real-valued arg in range x>0; got nan(abc) on cmdline"),
            ("--seqdb 1 -E -inf", "15 Option -E takes real-valued arg in range x>0; got -inf on cmdline"),
            ("--seqdb 1 --domZ 0", "15 Option --domZ takes real-valued arg in range x>0; got 0 on cmdline"),
            ("--seqdb 99999999999999999999", "15 option --seqdb takes integer arg in range n>0; got 99999999999999999999 on cmdline"),
            ("--seqdb 1 --EvN 99999999999", "OK nargs=0"),
            ("--seqdb 1 --nonull2 --nonull2", "15 Option --nonull2 has already been set on cmdline."),
            ("--seqdb 1 --seqdb 2", "15 Option --seqdb has already been set on cmdline."),
            ("--seqdb_ranges 1..2", "15 Option --seqdb_ranges requires (or has no effect without) option(s) --seqdb"),
            ("-Z 1", "OK nargs=0"),
            ("", "OK nargs=0"),
            ("--seqdb 1 --F1 nan", "OK nargs=0"),
            ("--seqdb 1 --incT 3 --incE 1", "15 Option --incE is incompatible with option(s) --incE,--incT,--cut_ga,-"),
            ("--seqdb 1 --incdomT 3 --cut_nc", "15 Option --incdomT is incompatible with option(s) --incdomE,--incdomT,--cu"),
            ("--seqdb 1 --domT 3 --domE 1", "15 Option --domE is incompatible with option(s) --domE,--domT,--cut_ga,-"),
            ("--seqdb 1 -T nan", "OK nargs=0"),
            ("--seqdb 1 --ab", "15 No such option \"--ab\"."),
            ("--seqdb 1 --a", "OK nargs=0"),
            ("--seqdb 1 --E", "15 Abbreviated option \"--E\" is ambiguous."),
            ("--seqdb 1 --", "OK nargs=0"),
            ("--seqdb 1 ---x", "15 No such option \"---x\"."),
            ("--seqdb 1 -m-", "OK nargs=0"),
        ];
        for (line, want) in cases {
            let got = match c_search_getopts(&format!("hmmpgmd {line}\n")) {
                Ok(opts) => format!("OK nargs={}", opts.nargs),
                Err(message) => format!("{ESL_ESYNTAX} {message}"),
            };
            assert_eq!(&got, want, "options line {line:?}");
        }
    }

    #[test]
    fn strtod_and_strtol_convert_like_c() {
        assert_eq!(c_strtod("0x10"), (16.0, 4));
        assert_eq!(c_strtod("0x1p-3"), (0.125, 6));
        assert_eq!(c_strtod("0x"), (0.0, 1));
        assert_eq!(c_strtod(" +.5e-1x"), (0.05, 7));
        assert_eq!(c_strtod("5."), (5.0, 2));
        assert_eq!(c_strtod("1e"), (1.0, 1));
        assert_eq!(c_strtod("-Infinity"), (f64::NEG_INFINITY, 9));
        assert!(c_strtod("nan(x1)").0.is_nan());
        assert_eq!(c_strtod("nan(x1)").1, 7);
        assert_eq!(c_strtod("abc"), (0.0, 0));
        assert_eq!(c_strtol_len(" -42z"), (-42, 4));
        assert_eq!(c_atoi("99999999999"), 1215752191);
        assert_eq!(c_atoi("99999999999999999999"), -1);
    }

    #[test]
    fn client_request_reader_bounds_size_and_replaces_invalid_utf8() {
        let mut reader = Cursor::new(b"@--seqdb 1\n>q\nAC\xffDE\n//\nextra".to_vec());
        let request = read_client_request_from_reader(&mut reader).unwrap();
        assert_eq!(request, "@--seqdb 1\n>q\nAC\u{fffd}DE\n//\n");

        let mut huge = b"@--seqdb 1\n>q\n".to_vec();
        huge.resize(MAX_HMMPGMD_SEARCH_BODY + 10, b'A');
        let err = read_client_request_from_reader(&mut Cursor::new(huge)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    /// A small deterministic generator for the malformed-input tests.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }

    /// Damage `bytes`: overwrite, insert or delete a few bytes, or truncate.
    fn mutate(rng: &mut Lcg, bytes: &[u8]) -> Vec<u8> {
        let mut out = bytes.to_vec();
        for _ in 0..1 + rng.below(4) {
            match rng.below(5) {
                0 if !out.is_empty() => {
                    let i = rng.below(out.len());
                    out[i] = rng.next() as u8;
                }
                1 => {
                    let i = rng.below(out.len() + 1);
                    out.insert(i, rng.next() as u8);
                }
                2 if !out.is_empty() => {
                    let i = rng.below(out.len());
                    out.remove(i);
                }
                3 => out.truncate(rng.below(out.len() + 1)),
                _ if out.len() >= 4 => {
                    // A length or count field set to an extreme value.
                    let i = rng.below(out.len() - 3);
                    let value = [0u32, 1, 0x7fff_ffff, u32::MAX][rng.below(4)];
                    out[i..i + 4].copy_from_slice(&value.to_ne_bytes());
                }
                _ => {}
            }
        }
        out
    }

    /// The body the master sends a worker for `request`, with its share.
    fn worker_body(request: &str, inx: usize, cnt: usize) -> (u32, Vec<u8>) {
        let command = parse_c_client_command(request).unwrap();
        let mut body = worker_request_body(&command);
        write_u32_ne(&mut body, 8, inx as u32);
        write_u32_ne(&mut body, 12, cnt as u32);
        (command.cmd, body)
    }

    #[test]
    fn daemon_replies_include_search_timing() {
        let state = test_hmmdb();
        let request = "@--hmmdb 1\n>q\nACDEFGHIKLMNPQRSTVWY\n//\n";
        let (cmd, body) = worker_body(request, 0, 1);
        let worker = run_worker_search(&state, cmd, &body).unwrap();
        let command = parse_c_client_command(request).unwrap();
        let pool: WorkerPool = Arc::new(Mutex::new(Vec::new()));
        let client = run_client_search(&state, &pool, &command).unwrap();
        assert_eq!(
            be_u64(&client, 4) as usize,
            client.len() - HMMD_SEARCH_STATUS_SIZE
        );
        for payload in [&worker[..], &client[HMMD_SEARCH_STATUS_SIZE..]] {
            let (stats, hits) = parse_search_payload(payload).unwrap();
            assert!(!hits.is_empty());
            assert!(stats.elapsed.is_finite() && stats.elapsed > 0.0);
            assert!(stats.user.is_finite() && stats.user >= 0.0);
            assert!(stats.sys.is_finite() && stats.sys >= 0.0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn cpu_ticks_populate_both_wire_fields() {
        let Some([user, sys]) = process_cpu_ticks() else {
            return;
        };
        // SAFETY: this POSIX clock frequency query takes no pointers.
        let frequency = i128::from(unsafe { libc::sysconf(libc::_SC_CLK_TCK) });
        if frequency <= 0 {
            return;
        }
        let clock = SearchClock {
            started: Instant::now(),
            cpu_start: Some([user - frequency, sys - 2 * frequency]),
        };
        let mut stats = WireStats::default();
        clock.finish(&mut stats);
        let mut payload = Vec::new();
        write_wire_stats(&mut payload, &stats, &[]);
        let (stats, _) = parse_search_payload(&payload).unwrap();
        assert!(stats.user >= 1.0, "{}", stats.user);
        assert!(stats.sys >= 2.0, "{}", stats.sys);
    }

    #[test]
    fn malformed_worker_command_bodies_return_errors() {
        let seqdb = test_seqdb();
        let hmmdb = test_hmmdb();
        let hmm_text = std::fs::read_to_string("hmmer/testsuite/20aa.hmm").unwrap();
        let seeds = [
            (
                worker_body("@--seqdb 1\n>q d\nACDEFGHIKLMNPQRSTVWY\n//\n", 0, 4),
                &seqdb,
            ),
            (
                worker_body(&format!("@--seqdb 1\n{hmm_text}"), 1, 2),
                &seqdb,
            ),
            (
                worker_body("@--hmmdb 1\n>q d\nACDEFGHIKLMNPQRSTVWY\n//\n", 0, 1),
                &hmmdb,
            ),
        ];
        for ((cmd, body), state) in &seeds {
            run_worker_search(state, *cmd, body).unwrap();
        }

        let mut rng = Lcg(7);
        for round in 0..800 {
            let ((cmd, seed), state) = &seeds[round % seeds.len()];
            let body = mutate(&mut rng, seed);
            let _ = run_worker_search(state, *cmd, &body);
        }
        let ((cmd, body), _) = &seeds[0];
        for len in 0..HMMD_SEARCH_CMD_FIXED_SIZE + 8 {
            let _ = parse_worker_command_body(*cmd, &body[..len.min(body.len())]);
        }
    }

    #[test]
    fn malformed_worker_payloads_return_errors() {
        let payload = sample_reply(vec![
            sample_search_hit("000000001", -30.0, vec![sample_domain(10, 42.5, -30.0)]),
            sample_search_hit("000000002", -20.0, vec![sample_domain(10, 22.5, -20.0)]),
        ]);
        parse_search_payload(&payload).unwrap();

        let mut rng = Lcg(11);
        let options = SearchOptions::default();
        for _ in 0..3000 {
            let damaged = mutate(&mut rng, &payload);
            if let Ok((_, mut hits)) = parse_search_payload(&damaged) {
                let mut domz = 0.0;
                tophits_threshold(&mut hits, &CThresholds::new(&options), 2.0, &mut domz, true);
            }
        }
        for len in 0..payload.len() {
            let _ = parse_search_payload(&payload[..len]);
        }
    }
}
