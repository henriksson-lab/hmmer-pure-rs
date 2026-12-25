//! HMM file I/O for HMMER3 and HMMER2 model files.
//! Direct port of p7_hmmfile.c.
#![allow(clippy::large_enum_variant, clippy::while_let_loop)]

use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::alphabet::{Alphabet, AlphabetType};
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::*;
use crate::output::{fmt_fixed1, fmt_fixed2, fmt_fixed4, fmt_fixed5, fmt_fixed6};
use crate::util::cmath::{c_expf_to_f32, c_log_f64, c_logf_to_f32};

mod hmmer2;

pub(crate) const HMMER2_ASCII_MAGIC: &str = "HMMER2.0";
const MAX_HMM_MODEL_LENGTH: usize = 1_000_000;
/// Node rows reserved up front while reading a record; the tables grow past
/// this only as node data actually arrives.
const INITIAL_NODE_CAPACITY: usize = 4096;
pub(crate) const MAX_ASCII_HMM_LINE_LEN: usize = 1 << 20;

pub(crate) fn read_capped_text_line<B: BufRead>(
    reader: &mut B,
    limit: usize,
) -> HmmerResult<Option<String>> {
    let mut bytes = Vec::new();
    loop {
        let available = reader.fill_buf().map_err(HmmerError::Io)?;
        if available.is_empty() {
            if bytes.is_empty() {
                return Ok(None);
            }
            break;
        }

        let take = available
            .iter()
            .position(|&b| b == b'\n')
            .map(|pos| pos + 1)
            .unwrap_or(available.len());
        if bytes.len().saturating_add(take) > limit {
            return Err(HmmerError::Format(format!(
                "Input line exceeds maximum supported length of {limit} bytes"
            )));
        }
        bytes.extend_from_slice(&available[..take]);
        reader.consume(take);
        if bytes.last() == Some(&b'\n') {
            break;
        }
    }

    // C reads lines as bytes: text in a free-text field (NAME, DESC, COM,
    // DATE, ...) need not be UTF-8, e.g. a Latin-1 accented letter. The
    // fields are `String`s, so an invalid sequence becomes U+FFFD; the
    // structural tokens are ASCII and parse unchanged.
    Ok(Some(match String::from_utf8(bytes) {
        Ok(line) => line,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }))
}

struct CappedLineReader<B: BufRead> {
    reader: B,
    /// A line read by [`Self::peek_line`] and not yet consumed.
    peeked: Option<String>,
}

impl<B: BufRead> CappedLineReader<B> {
    fn new(reader: B) -> Self {
        Self {
            reader,
            peeked: None,
        }
    }

    fn next_line(&mut self) -> HmmerResult<Option<String>> {
        if let Some(line) = self.peeked.take() {
            return Ok(Some(line));
        }
        // esl_fileparser_NextLine skips blank and comment-only lines.
        while let Some(line) = read_capped_text_line(&mut self.reader, MAX_ASCII_HMM_LINE_LEN)? {
            let trimmed = line.trim_start();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                return Ok(Some(line));
            }
        }
        Ok(None)
    }

    /// The next significant line, left to be returned by [`Self::next_line`].
    #[cfg(feature = "cli")]
    fn peek_line(&mut self) -> HmmerResult<Option<&str>> {
        if self.peeked.is_none() {
            self.peeked = self.next_line()?;
        }
        Ok(self.peeked.as_deref())
    }
}

// Easel treats a token beginning with '#' as a comment. A '#' inside a
// token is ordinary text, as is '#' in a free-text header such as DESC.
fn hmm_token_fields(line: &str) -> &str {
    let comment = line
        .match_indices('#')
        .find(|(i, _)| *i == 0 || matches!(line.as_bytes()[i - 1], b' ' | b'\t' | b'\r' | b'\n'));
    comment.map_or(line, |(i, _)| &line[..i]).trim()
}

pub(crate) fn is_ascii_record_end(line: &str) -> bool {
    line.split_ascii_whitespace().next() == Some("//")
}

/// Open an HMM save file and read every HMM contained in it.
///
/// Wrapper over [`read_hmms`] that opens `path` first. Returns all HMMs
/// in the file as a `Vec`; errors propagate I/O and format failures.
///
/// Reads HMMER2 and HMMER3 ASCII input; use [`read_hmm_file_auto`] for binary detection.
/// Paths ending in `.gz` are decompressed. Returns an empty vector for empty
/// input. Records must share an alphabet and ASCII format version.
pub fn read_hmm_file(path: &Path) -> HmmerResult<Vec<Hmm>> {
    let reader = BufReader::new(open_hmm_reader(path)?);
    read_hmms(reader)
}

/// Open an HMM save file and read every HMM, auto-dispatching ASCII vs binary
/// from the leading magic bytes instead of relying on the filename.
///
/// Accepts HMMER2 and HMMER3 ASCII and native-endian binary formats 3/a through 3/f.
/// Accepts gzip-compressed input. Returns all records in
/// file order and propagates I/O, malformed-record, and alphabet-mismatch
/// errors; ASCII records must also share a format version.
pub fn read_hmm_file_auto(path: &Path) -> HmmerResult<Vec<Hmm>> {
    HmmReader::new(open_hmm_reader(path)?)?.collect()
}

/// Open an HMM save file and read records without enforcing a single ASCII
/// format tag across the whole file. This is only for legacy utility
/// paths that operate record-by-record rather than validating a database.
///
/// Allows HMMER2 and different HMMER3 ASCII versions in one file, but still
/// rejects mixed alphabets. Detects binary input and gzip compression.
/// Returns records in order; I/O and parse errors propagate.
pub fn read_hmm_file_auto_allow_mixed_formats(path: &Path) -> HmmerResult<Vec<Hmm>> {
    HmmReader::new(open_hmm_reader(path)?)?
        .allow_mixed_formats(true)
        .collect()
}

/// Open an HMM save file and read only the first HMM record.
///
/// Accepts ASCII and binary files, including gzip-compressed input. Empty
/// input returns a format error. ASCII parsing stops after the first record.
/// Binary parsing validates subsequent records without retaining them.
pub fn read_first_hmm_file_auto(path: &Path) -> HmmerResult<Hmm> {
    let mut reader = HmmReader::new(open_hmm_reader(path)?)?;
    let first = reader
        .read()?
        .ok_or_else(|| HmmerError::Format("No HMM records found".to_string()))?;
    if matches!(reader.source, HmmSource::Binary { .. }) {
        while reader.read()?.is_some() {}
    }
    Ok(first)
}

/// Seek to a record offset from an SSI index and read exactly one HMM record.
///
/// `offset` is a zero-based byte position in an uncompressed ASCII or
/// native-endian binary file. ASCII offsets can include leading blank or
/// comment lines. Invalid offsets, incomplete records, and read/seek failures
/// return errors; gzip input is not supported by this seeking operation.
pub fn read_hmm_file_record_at(path: &Path, offset: u64) -> HmmerResult<Hmm> {
    let mut file = BufReader::new(std::fs::File::open(path)?);
    read_hmm_record_at(&mut file, offset)
}

pub(crate) fn read_hmm_record_at(
    file: &mut BufReader<std::fs::File>,
    offset: u64,
) -> HmmerResult<Hmm> {
    file.seek(SeekFrom::Start(offset)).map_err(HmmerError::Io)?;

    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(HmmerError::Io)?;
    file.seek_relative(-(magic.len() as i64))?;
    if crate::hmmfile_binary::is_binary_hmm_magic(u32::from_ne_bytes(magic)) {
        return crate::hmmfile_binary::read_binary_hmm(file)?
            .ok_or_else(|| HmmerError::Format(format!("No binary HMM record at offset {offset}")));
    }

    let mut lines = CappedLineReader::new(file);
    read_one_hmm_with_format(&mut lines)?
        .map(|(hmm, _)| hmm)
        .ok_or_else(|| HmmerError::Format(format!("No ASCII HMM record at offset {offset}")))
}

/// Read all HMMs from an open HMM save file stream (Rust port of `p7_hmmfile_Read`).
///
/// Loops calling `read_one_hmm` until the reader hits EOF, collecting each
/// parsed `Hmm` into a vector. The C entry point reads one HMM at a time via
/// a parser dispatch (`read_asc30hmm` / `read_bin30hmm`); here we expose the
/// "read everything" idiom and a single ASCII parser.
///
/// Accepts ASCII HMMER2 and HMMER3 formats 3/a through 3/f. All records must use the
/// same alphabet and format version. Returns records in order, or an empty
/// vector at clean EOF; malformed/truncated records and I/O errors fail the
/// whole read. Use [`read_hmms_auto`] for binary input.
pub fn read_hmms<R: Read>(reader: BufReader<R>) -> HmmerResult<Vec<Hmm>> {
    let mut hmms = Vec::new();
    let mut lines = CappedLineReader::new(reader);
    let mut expected_abc = None;
    let mut expected_format: Option<String> = None;

    loop {
        match read_one_hmm_with_format(&mut lines)? {
            Some((hmm, format_version)) => {
                if let Some(expected) = expected_format.as_deref() {
                    if format_version != expected {
                        return Err(HmmerError::Format(format!(
                            "ASCII HMM file contains mixed HMMER3 format versions: first record is {expected}, record {} is {format_version}",
                            hmms.len() + 1
                        )));
                    }
                } else {
                    expected_format = Some(format_version.clone());
                }
                if let Some(expected) = expected_abc {
                    if hmm.abc_type != expected {
                        return Err(HmmerError::Format(format!(
                            "ASCII HMM file contains mixed alphabets: first record is {:?}, record {} is {:?}",
                            expected,
                            hmms.len() + 1,
                            hmm.abc_type
                        )));
                    }
                } else {
                    expected_abc = Some(hmm.abc_type);
                }
                hmms.push(hmm);
            }
            None => break,
        }
    }

    Ok(hmms)
}

/// Streaming reader of HMM records from any source: a file, a reader or bytes
/// in memory.
///
/// Detects gzip compression and the ASCII or binary save format from the
/// leading bytes, then yields one HMM at a time, so a large database (Pfam)
/// never has to be held in memory as a whole. As with the file readers, all
/// records must share an alphabet, and ASCII records must share a
/// format version unless [`Self::allow_mixed_formats`] is set.
///
/// ```no_run
/// use hmmer_pure_rs::hmmfile::HmmReader;
/// for hmm in HmmReader::open(std::path::Path::new("Pfam-A.hmm.gz"))? {
///     let hmm = hmm?;
///     println!("{} M={}", hmm.name, hmm.m);
/// }
/// # Ok::<(), hmmer_pure_rs::errors::HmmerError>(())
/// ```
pub struct HmmReader<'a> {
    source: HmmSource<'a>,
    expected_abc: Option<AlphabetType>,
    expected_format: Option<String>,
    allow_mixed_formats: bool,
    require_uniform_binary_format: bool,
    nread: usize,
    failed: bool,
}

enum HmmSource<'a> {
    Ascii(CappedLineReader<BufReader<Box<dyn Read + 'a>>>),
    Binary {
        reader: BufReader<Box<dyn Read + 'a>>,
        magic: u32,
    },
}

/// Read up to `n` bytes (fewer only at end of input).
fn read_prefix(reader: &mut dyn Read, n: usize) -> HmmerResult<Vec<u8>> {
    let mut prefix = vec![0u8; n];
    let mut got = 0;
    while got < n {
        match reader.read(&mut prefix[got..]).map_err(HmmerError::Io)? {
            0 => break,
            k => got += k,
        }
    }
    prefix.truncate(got);
    Ok(prefix)
}

/// Decode optional gzip, detect the binary format, and replay the bytes read.
pub(crate) fn sniff_hmm_stream<'a>(
    mut reader: Box<dyn Read + 'a>,
) -> HmmerResult<(Box<dyn Read + 'a>, Option<u32>)> {
    let mut prefix = read_prefix(&mut reader, 4)?;
    let mut reader: Box<dyn Read + 'a> = Box::new(Cursor::new(prefix.clone()).chain(reader));
    if prefix.starts_with(&[0x1f, 0x8b]) {
        let mut gz: Box<dyn Read + 'a> = Box::new(flate2::read::MultiGzDecoder::new(reader));
        prefix = read_prefix(&mut gz, 4)?;
        reader = Box::new(Cursor::new(prefix.clone()).chain(gz));
    }
    let binary_magic = prefix
        .as_slice()
        .try_into()
        .ok()
        .map(u32::from_ne_bytes)
        .filter(|&magic| crate::hmmfile_binary::is_binary_hmm_magic(magic));
    Ok((reader, binary_magic))
}

impl<'a> HmmReader<'a> {
    /// Read HMMs from `reader`, which may be gzip-compressed.
    pub fn new<R: Read + 'a>(reader: R) -> HmmerResult<Self> {
        let (reader, binary_magic) = sniff_hmm_stream(Box::new(reader))?;
        let reader = BufReader::new(reader);
        let source = if let Some(magic) = binary_magic {
            HmmSource::Binary { reader, magic }
        } else {
            HmmSource::Ascii(CappedLineReader::new(reader))
        };
        Ok(Self {
            source,
            expected_abc: None,
            expected_format: None,
            allow_mixed_formats: false,
            require_uniform_binary_format: false,
            nread: 0,
            failed: false,
        })
    }

    /// Read HMMs from bytes in memory (ASCII, binary, or gzip of either).
    pub fn from_bytes(bytes: &'a [u8]) -> HmmerResult<Self> {
        Self::new(bytes)
    }

    /// Accept HMMER2 and HMMER3 ASCII records of different format versions in
    /// one stream. Alphabets must still match.
    pub fn allow_mixed_formats(mut self, allow: bool) -> Self {
        self.allow_mixed_formats = allow;
        self
    }

    #[cfg(feature = "cli")]
    pub(crate) fn require_uniform_binary_format(mut self) -> Self {
        self.require_uniform_binary_format = true;
        self
    }

    /// C: p7_hmmfile_Open steps 6-7 (hmmer/src/p7_hmmfile.c). Check that
    /// the input is a binary HMM file or starts with a known ASCII format
    /// tag, without consuming a record. The error is C's `errbuf` text.
    #[cfg(feature = "cli")]
    pub(crate) fn check_format_tag(&mut self) -> Result<(), String> {
        let HmmSource::Ascii(lines) = &mut self.source else {
            return Ok(());
        };
        let line = match lines.peek_line() {
            Ok(Some(line)) => line,
            Ok(None) => return Err("File exists, but appears to be empty?".to_string()),
            Err(e) => return Err(e.to_string()),
        };
        let tag = line.split_ascii_whitespace().next().unwrap_or_default();
        const TAGS: [&str; 7] = [
            "HMMER3/f",
            "HMMER3/e",
            "HMMER3/d",
            "HMMER3/c",
            "HMMER3/b",
            "HMMER3/a",
            HMMER2_ASCII_MAGIC,
        ];
        if TAGS.contains(&tag) {
            Ok(())
        } else {
            Err(format!(
                "Format tag is '{tag}': unrecognized.\nCurrent H3 format is 'HMMER3/f'. Previous H2/H3 formats also supported."
            ))
        }
    }

    /// Read the next HMM, or `None` at the end of the input.
    pub fn read(&mut self) -> HmmerResult<Option<Hmm>> {
        let (hmm, format) = match &mut self.source {
            HmmSource::Ascii(lines) => match read_one_hmm_with_format(lines)? {
                Some((hmm, format)) => (hmm, Some(format)),
                None => return Ok(None),
            },
            HmmSource::Binary { reader, magic } => {
                let Some((hmm, record_magic)) =
                    crate::hmmfile_binary::read_binary_hmm_with_magic(reader)?
                else {
                    return Ok(None);
                };
                if self.require_uniform_binary_format && record_magic != *magic {
                    return Err(HmmerError::Format(
                        "Binary HMM file contains mixed format versions".into(),
                    ));
                }
                (hmm, None)
            }
        };
        let kind = if format.is_some() { "ASCII" } else { "Binary" };
        if let Some(format) = format {
            match self.expected_format.as_deref() {
                Some(expected) if !self.allow_mixed_formats && format != expected => {
                    return Err(HmmerError::Format(format!(
                        "ASCII HMM file contains mixed HMMER3 format versions: first record is {expected}, record {} is {format}",
                        self.nread + 1
                    )));
                }
                Some(_) => {}
                None => self.expected_format = Some(format),
            }
        }
        match self.expected_abc {
            Some(expected) if hmm.abc_type != expected => {
                return Err(HmmerError::Format(format!(
                    "{kind} HMM file contains mixed alphabets: first record is {:?}, record {} is {:?}",
                    expected,
                    self.nread + 1,
                    hmm.abc_type
                )));
            }
            Some(_) => {}
            None => self.expected_abc = Some(hmm.abc_type),
        }
        self.nread += 1;
        Ok(Some(hmm))
    }
}

impl HmmReader<'static> {
    /// Open an HMM file (ASCII, binary, or gzip-compressed).
    pub fn open(path: &Path) -> HmmerResult<Self> {
        let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
        Self::new(file)
    }
}

impl Iterator for HmmReader<'_> {
    type Item = HmmerResult<Hmm>;

    /// Yields each HMM; after an error, iteration ends.
    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        match self.read() {
            Ok(Some(hmm)) => Some(Ok(hmm)),
            Ok(None) => None,
            Err(e) => {
                self.failed = true;
                Some(Err(e))
            }
        }
    }
}

/// Read every HMM from bytes in memory (ASCII, binary, or gzip of either).
pub fn read_hmms_from_bytes(bytes: &[u8]) -> HmmerResult<Vec<Hmm>> {
    HmmReader::from_bytes(bytes)?.collect()
}

/// Read every HMM from a reader (ASCII, binary, or gzip of either).
pub fn read_hmms_from_reader<R: Read>(reader: R) -> HmmerResult<Vec<Hmm>> {
    HmmReader::new(reader)?.collect()
}

/// Outcome of a sequential single-key fetch over an HMM file.
pub enum FetchOutcome {
    /// The requested key was found; this is the matching HMM record.
    Found(Hmm),
    /// The requested key was not present in the file.
    NotFound,
}

/// Fetch a single HMM by name or accession from an HMM file, mirroring C's
/// `onefetch` no-SSI scan loop (`hmmfetch.c:309-326`).
///
/// C reads records one at a time via `p7_hmmfile_Read`, threading a single
/// `ESL_ALPHABET` object: the first record fixes the alphabet, and any later
/// record with a different alphabet raises `eslEINCOMPAT` *before* it can be
/// matched. C `break`s on the first name/accession match, so it never reads
/// past the matched record. This means fetching the first (e.g. amino) model
/// from a mixed amino+DNA file succeeds, but fetching a later model (or a
/// missing key) fails with "contains different alphabets" once the scan reaches
/// the differing record. This function reproduces that alphabet-stateful,
/// break-on-match behavior exactly, for both ASCII and binary files.
pub fn fetch_one_sequential(path: &Path, key: &str) -> HmmerResult<FetchOutcome> {
    if path.extension().is_some_and(|ext| ext == "gz") {
        let mut lines = CappedLineReader::new(BufReader::new(open_hmm_reader(path)?));
        let mut expected_abc = None;
        while let Some((hmm, _fmt)) = read_one_hmm_with_format(&mut lines)? {
            check_shared_alphabet(&mut expected_abc, hmm.abc_type)?;
            if hmm.name == key || hmm.acc.as_deref() == Some(key) {
                return Ok(FetchOutcome::Found(hmm));
            }
        }
        return Ok(FetchOutcome::NotFound);
    }
    if crate::hmmfile_binary::looks_like_binary_hmm_file(path)? {
        let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
        let mut reader = BufReader::new(file);
        let mut expected_abc = None;
        while let Some(hmm) = crate::hmmfile_binary::read_binary_hmm(&mut reader)? {
            check_shared_alphabet(&mut expected_abc, hmm.abc_type)?;
            if hmm.name == key || hmm.acc.as_deref() == Some(key) {
                return Ok(FetchOutcome::Found(hmm));
            }
        }
        return Ok(FetchOutcome::NotFound);
    }

    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut lines = CappedLineReader::new(BufReader::new(file));
    let mut expected_abc = None;
    while let Some((hmm, _fmt)) = read_one_hmm_with_format(&mut lines)? {
        check_shared_alphabet(&mut expected_abc, hmm.abc_type)?;
        if hmm.name == key || hmm.acc.as_deref() == Some(key) {
            return Ok(FetchOutcome::Found(hmm));
        }
    }
    Ok(FetchOutcome::NotFound)
}

fn open_hmm_reader(path: &Path) -> HmmerResult<Box<dyn Read>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    if path.extension().is_some_and(|ext| ext == "gz") {
        Ok(Box::new(flate2::read::MultiGzDecoder::new(file)))
    } else {
        Ok(Box::new(file))
    }
}

/// Thread a single alphabet across sequentially read records, matching C's
/// shared `ESL_ALPHABET` semantics: the first record sets it; a later record
/// with a different alphabet is the `eslEINCOMPAT` case.
fn check_shared_alphabet(
    expected_abc: &mut Option<AlphabetType>,
    abc_type: AlphabetType,
) -> HmmerResult<()> {
    match expected_abc {
        Some(expected) if *expected != abc_type => Err(HmmerError::Format(
            "contains different alphabets".to_string(),
        )),
        Some(_) => Ok(()),
        None => {
            *expected_abc = Some(abc_type);
            Ok(())
        }
    }
}

/// Read each ASCII record at its SSI offset. Easel records the position
/// before skipping blank and comment lines at the start of a record.
pub(crate) fn scan_ascii_hmm_offsets(
    path: &Path,
    mut add: impl FnMut(Hmm, u64) -> HmmerResult<()>,
) -> HmmerResult<()> {
    let mut lines = CappedLineReader::new(BufReader::new(std::fs::File::open(path)?));
    if lines.reader.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        return Err(HmmerError::Format(
            "Cannot build a random-access SSI index for a gzip-compressed HMM file".into(),
        ));
    }
    let mut expected = None;
    loop {
        let offset = lines.reader.stream_position()?;
        let Some((hmm, format)) = read_one_hmm_with_format(&mut lines)? else {
            return Ok(());
        };
        if let Some(expected) = &expected {
            if expected != &format {
                return Err(HmmerError::Format(format!(
                    "ASCII HMM file contains mixed format versions {expected} and {format}"
                )));
            }
        } else {
            expected = Some(format);
        }
        add(hmm, offset)?;
    }
}

/// Read every ASCII HMMER2 or HMMER3 record, allowing different format versions.
///
/// All records must still use the same alphabet. Returns records in input
/// order, including an empty vector at clean EOF. I/O, malformed-record,
/// and alphabet-mismatch errors fail the whole read. The reader is consumed.
pub fn read_hmms_allow_mixed_formats<R: Read>(reader: BufReader<R>) -> HmmerResult<Vec<Hmm>> {
    let mut hmms = Vec::new();
    let mut lines = CappedLineReader::new(reader);
    let mut expected_abc = None;

    loop {
        match read_one_hmm_with_format(&mut lines)? {
            Some((hmm, _format_version)) => {
                if let Some(expected) = expected_abc {
                    if hmm.abc_type != expected {
                        return Err(HmmerError::Format(format!(
                            "ASCII HMM file contains mixed alphabets: first record is {:?}, record {} is {:?}",
                            expected,
                            hmms.len() + 1,
                            hmm.abc_type
                        )));
                    }
                } else {
                    expected_abc = Some(hmm.abc_type);
                }
                hmms.push(hmm);
            }
            None => break,
        }
    }

    Ok(hmms)
}

/// Read only the first ASCII HMMER2 or HMMER3 record from a buffered stream.
///
/// Returns a format error if no record is present, and propagates I/O and
/// parse errors. Later records are not validated. The reader is consumed;
/// use a separate reader if you need to retain or process the remainder.
pub fn read_first_hmm<R: Read>(reader: BufReader<R>) -> HmmerResult<Hmm> {
    let mut lines = CappedLineReader::new(reader);
    read_one_hmm_with_format(&mut lines)?
        .map(|(hmm, _format_version)| hmm)
        .ok_or_else(|| HmmerError::Format("No HMM records found".to_string()))
}

/// Read all HMMs from an open stream, detecting gzip compression and the ASCII
/// or binary format from the leading bytes (see [`HmmReader`]).
///
/// Returns records in input order; empty input returns an empty vector.
/// Mixed alphabets are rejected, as are mixed ASCII format versions.
pub fn read_hmms_auto<R: Read>(reader: BufReader<R>) -> HmmerResult<Vec<Hmm>> {
    read_hmms_from_reader(reader)
}

/// Read a legacy HMMER2 record or parse one HMMER3 ASCII HMM record from a line
/// iterator (port of `read_asc30hmm`).
///
/// Handles every header key/value pair (NAME, LENG, ALPH, RF, MM, CONS, CS, MAP,
/// DATE, COM, NSEQ, EFFN, CKSUM, STATS, GA, TC, NC), then reads the alphabet
/// header, an optional COMPO line, node-0 insert/transitions, and the M
/// node blocks of match/insert/transition lines, terminated by `//`.
/// File values are stored as `-ln(p)` and are exponentiated back into
/// probabilities on the fly. Returns `Ok(None)` on clean EOF.
fn read_one_hmm_with_format<B: BufRead>(
    lines: &mut CappedLineReader<B>,
) -> HmmerResult<Option<(Hmm, String)>> {
    let Some(header) = lines.next_line()? else {
        return Ok(None);
    };
    let header = header.trim();
    if header.split_ascii_whitespace().next() == Some(HMMER2_ASCII_MAGIC) {
        return hmmer2::read_record(lines).map(|hmm| Some((hmm, "2.0".to_string())));
    }
    if !header.starts_with("HMMER3/") {
        return Err(HmmerError::Format(format!(
            "Expected HMMER3/ header, got: {header}"
        )));
    }
    let format_version = parse_hmmer3_ascii_magic(header)?;
    // Parse header key-value pairs
    let mut name: Option<String> = None;
    let mut acc: Option<String> = None;
    let mut desc: Option<String> = None;
    let mut m: usize = 0;
    let mut max_length: i32 = -1;
    let mut abc_type = AlphabetType::Unknown;
    let mut rf_flag = false;
    let mut mm_flag = false;
    let mut cons_flag = false;
    let mut cs_flag = false;
    let mut map_flag = false;
    let mut nseq: i32 = -1;
    let mut eff_nseq: f32 = -1.0;
    let mut ctime: Option<String> = None;
    let mut comlog: Option<String> = None;
    let mut checksum: u32 = 0;
    // checksum presence is tracked via P7H_CHKSUM flag
    let mut evparam = [EVPARAM_UNSET; NEVPARAM];
    let mut cutoff = [CUTOFF_UNSET; NCUTOFFS];
    let mut flags: u32 = 0;
    let mut stat_msv = false;
    let mut stat_viterbi = false;
    let mut stat_forward = false;

    // Read header lines until "HMM" line
    loop {
        let line = lines
            .next_line()?
            .ok_or_else(|| HmmerError::Format("Unexpected EOF in HMM header".to_string()))?;
        let trimmed = line.trim();

        if trimmed.split_ascii_whitespace().next() == Some("HMM") {
            validate_alphabet_header(hmm_token_fields(trimmed), abc_type)?;
            break;
        }

        let (key, value) = match trimmed.split_once(char::is_whitespace) {
            Some((k, v)) => (k, v.trim()),
            None => continue,
        };
        let value = match key {
            "DESC" | "DATE" | "COM" => value,
            _ => hmm_token_fields(value),
        };

        match key {
            "NAME" => {
                name = Some(
                    value
                        .split_ascii_whitespace()
                        .next()
                        .ok_or_else(|| HmmerError::Format("No name found on NAME line".into()))?
                        .to_string(),
                );
            }
            "ACC" => {
                acc = Some(
                    value
                        .split_ascii_whitespace()
                        .next()
                        .ok_or_else(|| HmmerError::Format("No accession found on ACC line".into()))?
                        .to_string(),
                );
                flags |= P7H_ACC;
            }
            "DESC" => {
                desc = Some(value.to_string());
                flags |= P7H_DESC;
            }
            "LENG" => {
                m = value
                    .parse()
                    .map_err(|_| HmmerError::Format("Bad LENG".to_string()))?;
                if m == 0 || m > MAX_HMM_MODEL_LENGTH {
                    return Err(HmmerError::Format(format!(
                        "Invalid model length {value} on LENG line"
                    )));
                }
            }
            "MAXL" => {
                max_length = value
                    .parse()
                    .map_err(|_| HmmerError::Format("Bad MAXL".to_string()))?;
                if max_length == 0 {
                    return Err(HmmerError::Format(format!(
                        "Invalid max length {value} on MAXL line"
                    )));
                }
            }
            "ALPH" => {
                abc_type = if value.eq_ignore_ascii_case("amino") {
                    AlphabetType::Amino
                } else if value.eq_ignore_ascii_case("DNA") {
                    AlphabetType::Dna
                } else if value.eq_ignore_ascii_case("RNA") {
                    AlphabetType::Rna
                } else {
                    return Err(HmmerError::Format(format!("Unknown alphabet: {}", value)));
                };
            }
            "RF" => rf_flag = parse_hmm_yes_no("RF", value)?,
            "MM" => mm_flag = parse_hmm_yes_no("MM", value)? && format_version == "3f",
            "CONS" => cons_flag = parse_hmm_yes_no("CONS", value)?,
            "CS" => cs_flag = parse_hmm_yes_no("CS", value)?,
            "MAP" => map_flag = parse_hmm_yes_no("MAP", value)?,
            "DATE" => ctime = Some(value.to_string()),
            "COM" => {
                // COM lines may be numbered: "COM   [1] hmmbuild ..."
                let cmd = if value.starts_with('[') {
                    value
                        .split_once(']')
                        .map(|(_, r)| r.trim())
                        .unwrap_or(value)
                } else {
                    value
                };
                match &mut comlog {
                    Some(existing) => {
                        existing.push('\n');
                        existing.push_str(cmd);
                    }
                    None => comlog = Some(cmd.to_string()),
                }
            }
            "NSEQ" => {
                nseq = value
                    .parse()
                    .map_err(|_| HmmerError::Format("Bad NSEQ".to_string()))?;
                if nseq == 0 {
                    return Err(HmmerError::Format(format!(
                        "Invalid nseq on NSEQ line: should be integer, not {value}"
                    )));
                }
            }
            "EFFN" => {
                eff_nseq = value
                    .parse()
                    .map_err(|_| HmmerError::Format("Bad EFFN".to_string()))?;
                if eff_nseq <= 0.0 {
                    return Err(HmmerError::Format(format!(
                        "Invalid eff_nseq on EFFN line: should be a real number, not {value}"
                    )));
                }
            }
            "CKSUM" => {
                checksum = value
                    .parse()
                    .map_err(|_| HmmerError::Format("Bad CKSUM".to_string()))?;
                flags |= P7H_CHKSUM;
            }
            "STATS" => {
                let parts: Vec<&str> = value.split_whitespace().collect();
                if format_version == "3a" {
                    // HMMER3/a (reverse compatibility): 3-token form
                    //   "LOCAL VLAMBDA <v>", "LOCAL VMU <v>", "LOCAL FTAU <v>"
                    if parts.len() < 3 {
                        return Err(HmmerError::Format(
                            "Too few fields on STATS line".to_string(),
                        ));
                    }
                    if !parts[0].eq_ignore_ascii_case("LOCAL") {
                        return Err(HmmerError::Format(format!(
                            "Failed to parse STATS, {} unrecognized as field 2",
                            parts[0]
                        )));
                    }
                    let v: f32 = parts[2]
                        .parse()
                        .map_err(|_| HmmerError::Format("Bad STATS value".to_string()))?;
                    if parts[1].eq_ignore_ascii_case("VLAMBDA") {
                        evparam[P7_MLAMBDA] = v;
                        evparam[P7_VLAMBDA] = v;
                        evparam[P7_FLAMBDA] = v;
                        stat_msv = true;
                    } else if parts[1].eq_ignore_ascii_case("VMU") {
                        evparam[P7_MMU] = v;
                        evparam[P7_VMU] = v;
                        stat_viterbi = true;
                    } else if parts[1].eq_ignore_ascii_case("FTAU") {
                        evparam[P7_FTAU] = v;
                        stat_forward = true;
                    } else {
                        return Err(HmmerError::Format(format!(
                            "Failed to parse STATS, {} unrecognized as field 3",
                            parts[1]
                        )));
                    }
                } else {
                    // HMMER3/b+ : 4-token form "LOCAL MSV -6.4582 0.72049"
                    if parts.len() < 4 {
                        return Err(HmmerError::Format(
                            "Too few fields on STATS line".to_string(),
                        ));
                    }
                    if !parts[0].eq_ignore_ascii_case("LOCAL") {
                        return Err(HmmerError::Format(format!(
                            "Failed to parse STATS, {} unrecognized as field 2",
                            parts[0]
                        )));
                    }
                    let v1: f32 = parts[2]
                        .parse()
                        .map_err(|_| HmmerError::Format("Bad STATS value".to_string()))?;
                    let v2: f32 = parts[3]
                        .parse()
                        .map_err(|_| HmmerError::Format("Bad STATS value".to_string()))?;
                    if parts[1].eq_ignore_ascii_case("MSV") {
                        evparam[P7_MMU] = v1;
                        evparam[P7_MLAMBDA] = v2;
                        stat_msv = true;
                    } else if parts[1].eq_ignore_ascii_case("VITERBI") {
                        evparam[P7_VMU] = v1;
                        evparam[P7_VLAMBDA] = v2;
                        stat_viterbi = true;
                    } else if parts[1].eq_ignore_ascii_case("FORWARD") {
                        evparam[P7_FTAU] = v1;
                        evparam[P7_FLAMBDA] = v2;
                        stat_forward = true;
                    } else {
                        return Err(HmmerError::Format(format!(
                            "Failed to parse STATS, {} unrecognized as field 3",
                            parts[1]
                        )));
                    }
                }
            }
            "GA" => {
                (cutoff[P7_GA1], cutoff[P7_GA2]) = parse_hmmer3_cutoffs(key, value, abc_type)?;
                flags |= P7H_GA;
            }
            "TC" => {
                (cutoff[P7_TC1], cutoff[P7_TC2]) = parse_hmmer3_cutoffs(key, value, abc_type)?;
                flags |= P7H_TC;
            }
            "NC" => {
                (cutoff[P7_NC1], cutoff[P7_NC2]) = parse_hmmer3_cutoffs(key, value, abc_type)?;
                flags |= P7H_NC;
            }
            _ => {} // Ignore unknown header fields
        }
    }

    let name = name.ok_or_else(|| HmmerError::Format("Missing NAME in HMM".to_string()))?;
    if m == 0 {
        return Err(HmmerError::Format("Missing or zero LENG".to_string()));
    }
    if abc_type == AlphabetType::Unknown {
        return Err(HmmerError::Format("Missing ALPH in HMM".to_string()));
    }
    // Rust also accepts numeric cutoffs before ALPH. Apply the nucleotide
    // rule once the alphabet is known regardless of header order.
    if matches!(abc_type, AlphabetType::Dna | AlphabetType::Rna) {
        cutoff[P7_GA2] = cutoff[P7_GA1];
        cutoff[P7_TC2] = cutoff[P7_TC1];
        cutoff[P7_NC2] = cutoff[P7_NC1];
    }
    if stat_msv || stat_viterbi || stat_forward {
        if !(stat_msv && stat_viterbi && stat_forward) {
            return Err(HmmerError::Format(
                "Incomplete STATS block in HMM header".to_string(),
            ));
        }
        flags |= P7H_STATS;
    }

    let abc = crate::alphabet::Alphabet::new(abc_type)?;
    let k = abc.k;

    // Skip the transition label line ("m->m m->i ...")
    lines
        .next_line()?
        .ok_or_else(|| HmmerError::Format("Missing transition label line".to_string()))?;

    // Create the HMM
    // The node tables grow as node lines are read, so a short file with a
    // huge LENG fails at EOF instead of allocating the whole model first.
    let mut hmm = Hmm::new(0, abc_type, k);
    hmm.m = m;
    let initial_rows = (m + 1).min(INITIAL_NODE_CAPACITY);
    hmm.t.reserve(initial_rows);
    hmm.mat.reserve(initial_rows);
    hmm.ins.reserve(initial_rows);
    hmm.name = name;
    hmm.acc = acc;
    hmm.desc = desc;
    hmm.nseq = nseq;
    hmm.eff_nseq = eff_nseq;
    hmm.max_length = max_length;
    hmm.ctime = ctime;
    hmm.comlog = comlog;
    hmm.checksum = checksum;
    hmm.evparam = evparam;
    hmm.cutoff = cutoff;
    hmm.flags = flags;

    // Initialize optional annotation arrays
    if rf_flag {
        let mut rf = vec![b' '; m + 2];
        rf[0] = b' ';
        hmm.rf = Some(rf);
        hmm.flags |= P7H_RF;
    }
    if mm_flag {
        let mut mm = vec![b' '; m + 2];
        mm[0] = b' ';
        hmm.mm = Some(mm);
        hmm.flags |= P7H_MMASK;
    }
    if cons_flag {
        let mut cons = vec![b' '; m + 2];
        cons[0] = b' ';
        hmm.consensus = Some(cons);
        hmm.flags |= P7H_CONS;
    }
    if cs_flag {
        let mut cs = vec![b' '; m + 2];
        cs[0] = b' ';
        hmm.cs = Some(cs);
        hmm.flags |= P7H_CS;
    }
    if map_flag {
        hmm.map = Some(vec![0i32; m + 1]);
        hmm.flags |= P7H_MAP;
    }

    // Read COMPO line (optional, node 0 match emissions)
    let compo_line = lines
        .next_line()?
        .ok_or_else(|| HmmerError::Format("Missing COMPO/insert line".to_string()))?;

    let compo_trimmed = compo_line.trim();
    if compo_trimmed.starts_with("COMPO") {
        // Parse composition values
        let parts: Vec<&str> = compo_trimmed.split_whitespace().collect();
        if parts.len() < k + 1 {
            return Err(HmmerError::Format(format!(
                "COMPO line has too few fields: expected {k}, got {}",
                parts.len().saturating_sub(1)
            )));
        }
        for i in 0..k.min(MAXABET) {
            hmm.compo[i] = parse_hmm_value(parts[i + 1])?;
        }
        hmm.flags |= P7H_COMPO;

        // Read node 0 insert emissions
        let ins_line = lines
            .next_line()?
            .ok_or_else(|| HmmerError::Format("Missing node 0 insert line".to_string()))?;
        parse_emission_line(&ins_line, k, &mut hmm.ins[0])?;
    } else {
        // No COMPO line — this line IS the node 0 insert emissions
        parse_emission_line(compo_trimmed, k, &mut hmm.ins[0])?;
    }

    // Read node 0 transitions
    let trans_line = lines
        .next_line()?
        .ok_or_else(|| HmmerError::Format("Missing node 0 transition line".to_string()))?;
    parse_transition_line(&trans_line, &mut hmm.t[0])?;

    // Read nodes 1..M
    for node in 1..=m {
        // Match emission line: "  k  <K values> <map> <cons> <rf> <mm/cs>"
        let match_line = lines
            .next_line()?
            .ok_or_else(|| HmmerError::Format(format!("Missing node {} match line", node)))?;
        let parts: Vec<&str> = match_line.split_whitespace().collect();

        // Parse node number (first field)
        let node_num: usize = parts
            .first()
            .ok_or_else(|| HmmerError::Format("Empty match line".to_string()))?
            .parse()
            .map_err(|_| HmmerError::Format("Bad node number".to_string()))?;
        if node_num != node {
            return Err(HmmerError::Format(format!(
                "Expected node {}, got {}",
                node, node_num
            )));
        }

        // Parse K emission values
        if parts.len() < k + 1 {
            return Err(HmmerError::Format(format!(
                "Node {} match emission line has too few fields",
                node
            )));
        }
        let mut match_row = vec![0.0f32; k];
        for i in 0..k {
            match_row[i] = parse_hmm_value(parts[i + 1])?;
        }

        let mut annot_idx = k + 1;
        let map_val = parts.get(annot_idx).ok_or_else(|| {
            HmmerError::Format(format!("Node {node} match line missing MAP column"))
        })?;
        annot_idx += 1;
        if map_flag {
            if let Some(map) = &mut hmm.map {
                map[node] = map_val
                    .parse()
                    .map_err(|_| HmmerError::Format(format!("Bad MAP value: {map_val}")))?;
            }
        }

        let has_cons_column = matches!(format_version.as_str(), "3e" | "3f");
        if has_cons_column {
            let cons_val = parts.get(annot_idx).ok_or_else(|| {
                HmmerError::Format(format!("Node {node} match line missing CONS column"))
            })?;
            annot_idx += 1;
            if cons_flag {
                if let Some(cons) = &mut hmm.consensus {
                    cons[node] = annotation_byte("CONS", cons_val)?;
                }
            }
        }

        let rf_val = parts.get(annot_idx).ok_or_else(|| {
            HmmerError::Format(format!("Node {node} match line missing RF column"))
        })?;
        annot_idx += 1;
        if rf_flag {
            if let Some(rf) = &mut hmm.rf {
                rf[node] = annotation_byte("RF", rf_val)?;
            }
        }

        if format_version == "3f" {
            let mm_val = parts.get(annot_idx).ok_or_else(|| {
                HmmerError::Format(format!("Node {node} match line missing MM column"))
            })?;
            annot_idx += 1;
            if mm_flag {
                if let Some(mm) = &mut hmm.mm {
                    mm[node] = annotation_byte("MM", mm_val)?;
                }
            }
        }

        let cs_val = parts.get(annot_idx).ok_or_else(|| {
            HmmerError::Format(format!("Node {node} match line missing CS column"))
        })?;
        if cs_flag {
            if let Some(cs) = &mut hmm.cs {
                cs[node] = annotation_byte("CS", cs_val)?;
            }
        }

        // Insert emission line
        let ins_line = lines
            .next_line()?
            .ok_or_else(|| HmmerError::Format(format!("Missing node {} insert line", node)))?;
        let mut ins_row = vec![0.0f32; k];
        parse_emission_line(&ins_line, k, &mut ins_row)?;

        // Transition line
        let trans_line = lines
            .next_line()?
            .ok_or_else(|| HmmerError::Format(format!("Missing node {} transition line", node)))?;
        let mut t_row = [0.0f32; NTRANSITIONS];
        parse_transition_line(&trans_line, &mut t_row)?;
        hmm.mat.push(match_row);
        hmm.ins.push(ins_row);
        hmm.t.push(t_row);
    }

    // Read end-of-record marker "//"
    let line = lines.next_line()?.ok_or_else(|| {
        HmmerError::Format("Unexpected EOF before HMM end-of-record marker //".to_string())
    })?;
    if !is_ascii_record_end(&line) {
        return Err(HmmerError::Format(format!(
            "Expected end-of-record marker //, got: {}",
            line.trim()
        )));
    }

    // Convert from -ln(prob) to probability
    // In the file, values are stored as -ln(p). Convert to p.
    for node in 0..=m {
        for i in 0..k {
            hmm.mat[node][i] = c_expf_to_f32(-hmm.mat[node][i]);
            hmm.ins[node][i] = c_expf_to_f32(-hmm.ins[node][i]);
        }
        for i in 0..NTRANSITIONS {
            if hmm.t[node][i] != f32::INFINITY {
                hmm.t[node][i] = c_expf_to_f32(-hmm.t[node][i]);
            } else {
                hmm.t[node][i] = 0.0;
            }
        }
    }

    // Convert compo from -ln(prob) to prob
    for i in 0..k.min(MAXABET) {
        if hmm.compo[i] != COMPO_UNSET {
            hmm.compo[i] = c_expf_to_f32(-hmm.compo[i]);
        }
    }

    // HMMER3/a through 3/d predate the consensus column.
    if matches!(format_version.as_str(), "3a" | "3b" | "3c" | "3d") {
        set_consensus(&mut hmm, &abc, None);
    }

    Ok(Some((hmm, format_version)))
}

/// Check that `hmm`'s tables and annotation arrays are as large as its
/// model length and alphabet say, so the writers can index them freely.
///
/// `Hmm`'s fields are public, so a caller can change `m`, `abc_k` or a table
/// after construction; the writers reject such a model instead of panicking.
pub(crate) fn check_hmm_shape(hmm: &Hmm) -> HmmerResult<()> {
    let abc = Alphabet::new(hmm.abc_type)?;
    if hmm.abc_k != abc.k {
        return Err(HmmerError::InvalidArg(format!(
            "HMM {} has alphabet size {} but its alphabet has {} residues",
            hmm.name, hmm.abc_k, abc.k
        )));
    }
    let m = hmm.m;
    if hmm.t.len() <= m || hmm.mat.len() <= m || hmm.ins.len() <= m {
        return Err(HmmerError::InvalidArg(format!(
            "HMM {} probability tables are shorter than its model length {m}",
            hmm.name
        )));
    }
    if hmm.mat[..=m]
        .iter()
        .chain(&hmm.ins[..=m])
        .any(|row| row.len() < abc.k)
    {
        return Err(HmmerError::InvalidArg(format!(
            "HMM {} has an emission row shorter than its alphabet size {}",
            hmm.name, abc.k
        )));
    }
    let annotations = [
        ("RF", hmm.rf.as_ref()),
        ("MM", hmm.mm.as_ref()),
        ("CONS", hmm.consensus.as_ref()),
        ("CS", hmm.cs.as_ref()),
        ("CA", hmm.ca.as_ref()),
    ];
    for (label, annotation) in annotations {
        if annotation.is_some_and(|a| a.len() <= m) {
            return Err(HmmerError::InvalidArg(format!(
                "HMM {} {label} annotation is shorter than its model length {m}",
                hmm.name
            )));
        }
    }
    if hmm.map.as_ref().is_some_and(|map| map.len() <= m) {
        return Err(HmmerError::InvalidArg(format!(
            "HMM {} MAP annotation is shorter than its model length {m}",
            hmm.name
        )));
    }
    Ok(())
}

fn parse_hmmer3_ascii_magic(header: &str) -> HmmerResult<String> {
    let tag = header.split_whitespace().next().unwrap_or("");
    let version = match tag {
        "HMMER3/a" => "3a",
        "HMMER3/b" => "3b",
        "HMMER3/c" => "3c",
        "HMMER3/d" => "3d",
        "HMMER3/e" => "3e",
        "HMMER3/f" => "3f",
        _ => {
            return Err(HmmerError::Format(format!(
                "Unsupported HMMER3 ASCII magic tag: {tag}"
            )))
        }
    };
    Ok(version.to_string())
}

fn parse_hmm_yes_no(key: &str, value: &str) -> HmmerResult<bool> {
    if value.eq_ignore_ascii_case("yes") {
        Ok(true)
    } else if value.eq_ignore_ascii_case("no") {
        Ok(false)
    } else {
        Err(HmmerError::Format(format!(
            "Bad {key} value in HMM header: expected yes or no, got {value}"
        )))
    }
}

/// Parse one HMM value: a float, or `"*"` meaning zero probability (stored as `+inf` in -ln space).
fn parse_hmm_value(s: &str) -> HmmerResult<f32> {
    if s == "*" {
        Ok(f32::INFINITY)
    } else {
        s.parse()
            .map_err(|_| HmmerError::Format(format!("Bad HMM probability value: {s}")))
    }
}

fn parse_cutoff_value(key: &str, s: &str) -> HmmerResult<f32> {
    s.trim_end_matches(';')
        .parse()
        .map_err(|_| HmmerError::Format(format!("Bad {key} cutoff value: {s}")))
}

fn parse_hmmer3_cutoffs(key: &str, value: &str, alphabet: AlphabetType) -> HmmerResult<(f32, f32)> {
    let mut fields = value.split_whitespace();
    let sequence = fields
        .next()
        .ok_or_else(|| HmmerError::Format(format!("Missing {key} cutoff value")))?;
    let sequence = parse_cutoff_value(key, sequence)?;
    // C p7_hmmfile.c uses the sequence cutoff for both nucleotide values,
    // even if the line has more tokens.
    let domain = if matches!(alphabet, AlphabetType::Dna | AlphabetType::Rna) {
        sequence
    } else {
        fields
            .next()
            .map(|value| parse_cutoff_value(key, value))
            .transpose()?
            .unwrap_or(sequence)
    };
    Ok((sequence, domain))
}

fn validate_alphabet_header(line: &str, abc_type: AlphabetType) -> HmmerResult<()> {
    if abc_type == AlphabetType::Unknown {
        return Err(HmmerError::Format(
            "HMM alphabet header appeared before ALPH".to_string(),
        ));
    }
    let abc = Alphabet::new(abc_type)?;
    let fields: Vec<&str> = line.split_whitespace().skip(1).collect();
    if fields.len() != abc.k {
        return Err(HmmerError::Format(format!(
            "HMM alphabet header has {} symbols, expected {}",
            fields.len(),
            abc.k
        )));
    }
    for (idx, (got, expected)) in fields.iter().zip(abc.sym.iter()).enumerate() {
        if got.len() != 1 || got.as_bytes()[0] != *expected {
            return Err(HmmerError::Format(format!(
                "HMM alphabet header symbol {} is {}, expected {}",
                idx + 1,
                got,
                *expected as char
            )));
        }
    }
    Ok(())
}

fn annotation_byte(label: &str, s: &str) -> HmmerResult<u8> {
    s.as_bytes()
        .first()
        .copied()
        .ok_or_else(|| HmmerError::Format(format!("Empty {label} annotation")))
}

/// Parse an emission row of `K` whitespace-separated `-ln(p)` values into `values`.
fn parse_emission_line(line: &str, k: usize, values: &mut [f32]) -> HmmerResult<()> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < k {
        return Err(HmmerError::Format(format!(
            "Emission line has too few fields: expected {k}, got {}",
            parts.len()
        )));
    }
    for i in 0..k {
        values[i] = parse_hmm_value(parts[i])?;
    }
    Ok(())
}

/// Parse a transition row of `NTRANSITIONS` whitespace-separated `-ln(p)` values.
fn parse_transition_line(line: &str, values: &mut [f32; NTRANSITIONS]) -> HmmerResult<()> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < NTRANSITIONS {
        return Err(HmmerError::Format(format!(
            "Transition line has too few fields: expected {NTRANSITIONS}, got {}",
            parts.len()
        )));
    }
    for i in 0..NTRANSITIONS {
        values[i] = parse_hmm_value(parts[i])?;
    }
    Ok(())
}

/// Write a profile HMM as a HMMER3 ASCII save file (port of `p7_hmmfile_WriteASCII`).
///
/// Emits the HMMER3 header block (NAME/ACC/DESC/LENG/MAXL/ALPH, annotation
/// flag lines, DATE/NSEQ/EFFN/CKSUM, STATS LOCAL MSV/VITERBI/FORWARD), then
/// the alphabet line, transition label legend, optional COMPO line, node-0
/// insert/transition rows, and one match/insert/transition triplet per node
/// 1..M, terminated by `//`. Probabilities are encoded as `-ln(p)` with `*`
/// for zero, matching the C writer's `logf`-based output exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HmmAsciiFormat {
    Hmmer3a,
    Hmmer3b,
    Hmmer3c,
    Hmmer3d,
    Hmmer3e,
    Hmmer3f,
}

impl HmmAsciiFormat {
    /// Parse an exact ASCII format selector (`3/a` through `3/f`).
    ///
    /// Returns `None` for unsupported strings; matching is case-sensitive and
    /// does not accept the `HMMER` prefix or surrounding whitespace.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "3/a" => Some(Self::Hmmer3a),
            "3/b" => Some(Self::Hmmer3b),
            "3/c" => Some(Self::Hmmer3c),
            "3/d" => Some(Self::Hmmer3d),
            "3/e" => Some(Self::Hmmer3e),
            "3/f" => Some(Self::Hmmer3f),
            _ => None,
        }
    }

    fn code(self) -> char {
        match self {
            Self::Hmmer3a => 'a',
            Self::Hmmer3b => 'b',
            Self::Hmmer3c => 'c',
            Self::Hmmer3d => 'd',
            Self::Hmmer3e => 'e',
            Self::Hmmer3f => 'f',
        }
    }

    fn is_at_least(self, other: Self) -> bool {
        self >= other
    }
}

/// Output format for [`write_hmms`] (`hmmconvert` options).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HmmOutputFormat {
    /// HMMER3 text in the given version (`-a`; `--outfmt 3/a` .. `3/f`).
    Ascii(HmmAsciiFormat),
    /// HMMER3 binary (`-b`), tagged with the given version.
    Binary(HmmAsciiFormat),
    /// HMMER2 text (`-2`).
    Hmmer2,
}

impl Default for HmmOutputFormat {
    fn default() -> Self {
        Self::Ascii(HmmAsciiFormat::Hmmer3f)
    }
}

/// Write `hmms` in `format` (what `hmmconvert` does). The writer is not
/// flushed.
///
/// C: hmmconvert.c `main` (`p7_hmmfile_WriteASCII`, `p7_hmmfile_WriteBinary`,
/// `p7_h2io_WriteASCII`).
pub fn write_hmms<W: std::io::Write>(
    out: &mut W,
    hmms: &[Hmm],
    format: HmmOutputFormat,
) -> HmmerResult<()> {
    for hmm in hmms {
        match format {
            HmmOutputFormat::Ascii(f) => write_hmm_with_format(out, hmm, f)?,
            HmmOutputFormat::Binary(f) => {
                crate::hmmfile_binary::write_binary_hmm_with_format(out, hmm, f)?
            }
            HmmOutputFormat::Hmmer2 => write_hmm_h2_ascii(out, hmm)?,
        }
    }
    Ok(())
}

/// Write one core HMM as a HMMER3/f ASCII record to `w`.
///
/// Probabilities are serialized as `-ln(p)`, with `*` for zero; records end
/// with `//` and may be concatenated. The HMM must have probability tables
/// and annotation arrays consistent with its dimensions and flags.
/// I/O failures return errors and can leave a partially written record;
/// this function does not flush the writer.
pub fn write_hmm<W: std::io::Write>(w: &mut W, hmm: &Hmm) -> HmmerResult<()> {
    write_hmm_with_format(w, hmm, HmmAsciiFormat::Hmmer3f)
}

/// Write one core HMM as an ASCII record in the selected 3/a–3/f format.
///
/// `format` controls which version-dependent fields are emitted; older
/// formats cannot preserve every modern annotation. `hmm` must have valid
/// probability tables and annotation arrays consistent with its dimensions
/// and flags. Appends to `w` without flushing it. I/O failures return errors
/// and can leave partial output. Use [`write_hmm`] for the current format.
pub fn write_hmm_with_format<W: std::io::Write>(
    w: &mut W,
    hmm: &Hmm,
    format: HmmAsciiFormat,
) -> HmmerResult<()> {
    check_hmm_shape(hmm)?;
    let k = hmm.abc_k;

    if format == HmmAsciiFormat::Hmmer3f {
        writeln!(w, "HMMER3/f [3.4 | Aug 2023]").map_err(HmmerError::Io)?;
    } else {
        writeln!(
            w,
            "HMMER3/{} [3.4 | Aug 2023; reverse compatibility mode]",
            format.code()
        )
        .map_err(HmmerError::Io)?;
    }
    writeln!(w, "NAME  {}", hmm.name).map_err(HmmerError::Io)?;
    if let Some(ref acc) = hmm.acc {
        writeln!(w, "ACC   {}", acc).map_err(HmmerError::Io)?;
    }
    if let Some(ref desc) = hmm.desc {
        writeln!(w, "DESC  {}", desc).map_err(HmmerError::Io)?;
    }
    writeln!(w, "LENG  {}", hmm.m).map_err(HmmerError::Io)?;
    if format.is_at_least(HmmAsciiFormat::Hmmer3c) && hmm.max_length > 0 {
        writeln!(w, "MAXL  {}", hmm.max_length).map_err(HmmerError::Io)?;
    }
    let alph = match hmm.abc_type {
        AlphabetType::Amino => "amino",
        AlphabetType::Dna => "DNA",
        AlphabetType::Rna => "RNA",
        AlphabetType::Unknown => "unknown",
    };
    writeln!(w, "ALPH  {}", alph).map_err(HmmerError::Io)?;
    writeln!(
        w,
        "RF    {}",
        if hmm.flags & P7H_RF != 0 { "yes" } else { "no" }
    )
    .map_err(HmmerError::Io)?;
    if format.is_at_least(HmmAsciiFormat::Hmmer3f) {
        writeln!(
            w,
            "MM    {}",
            if hmm.flags & P7H_MMASK != 0 {
                "yes"
            } else {
                "no"
            }
        )
        .map_err(HmmerError::Io)?;
    }
    if format.is_at_least(HmmAsciiFormat::Hmmer3e) {
        writeln!(
            w,
            "CONS  {}",
            if hmm.flags & P7H_CONS != 0 {
                "yes"
            } else {
                "no"
            }
        )
        .map_err(HmmerError::Io)?;
    }
    writeln!(
        w,
        "CS    {}",
        if hmm.flags & P7H_CS != 0 { "yes" } else { "no" }
    )
    .map_err(HmmerError::Io)?;
    writeln!(
        w,
        "MAP   {}",
        if hmm.flags & P7H_MAP != 0 {
            "yes"
        } else {
            "no"
        }
    )
    .map_err(HmmerError::Io)?;
    if let Some(ref ctime) = hmm.ctime {
        writeln!(w, "DATE  {}", ctime).map_err(HmmerError::Io)?;
    }
    if let Some(ref comlog) = hmm.comlog {
        for (idx, command) in comlog.lines().enumerate() {
            writeln!(w, "COM   [{}] {}", idx + 1, command).map_err(HmmerError::Io)?;
        }
    }
    if hmm.nseq >= 0 {
        writeln!(w, "NSEQ  {}", hmm.nseq).map_err(HmmerError::Io)?;
    }
    if hmm.eff_nseq >= 0.0 {
        writeln!(w, "EFFN  {}", fmt_fixed6(hmm.eff_nseq as f64)).map_err(HmmerError::Io)?;
    }
    if hmm.flags & P7H_CHKSUM != 0 {
        writeln!(w, "CKSUM {}", hmm.checksum).map_err(HmmerError::Io)?;
    }
    // C (p7_hmmfile.c:546-554): nucleic-acid models emit a single cutoff value;
    // only amino emits both the per-sequence and per-domain cutoffs.
    let nucleic = matches!(hmm.abc_type, AlphabetType::Dna | AlphabetType::Rna);
    if hmm.flags & P7H_GA != 0 {
        if nucleic {
            writeln!(w, "GA    {}", fmt_fixed2(hmm.cutoff[P7_GA1] as f64))
                .map_err(HmmerError::Io)?;
        } else {
            writeln!(
                w,
                "GA    {} {}",
                fmt_fixed2(hmm.cutoff[P7_GA1] as f64),
                fmt_fixed2(hmm.cutoff[P7_GA2] as f64)
            )
            .map_err(HmmerError::Io)?;
        }
    }
    if hmm.flags & P7H_TC != 0 {
        if nucleic {
            writeln!(w, "TC    {}", fmt_fixed2(hmm.cutoff[P7_TC1] as f64))
                .map_err(HmmerError::Io)?;
        } else {
            writeln!(
                w,
                "TC    {} {}",
                fmt_fixed2(hmm.cutoff[P7_TC1] as f64),
                fmt_fixed2(hmm.cutoff[P7_TC2] as f64)
            )
            .map_err(HmmerError::Io)?;
        }
    }
    if hmm.flags & P7H_NC != 0 {
        if nucleic {
            writeln!(w, "NC    {}", fmt_fixed2(hmm.cutoff[P7_NC1] as f64))
                .map_err(HmmerError::Io)?;
        } else {
            writeln!(
                w,
                "NC    {} {}",
                fmt_fixed2(hmm.cutoff[P7_NC1] as f64),
                fmt_fixed2(hmm.cutoff[P7_NC2] as f64)
            )
            .map_err(HmmerError::Io)?;
        }
    }
    if hmm.flags & P7H_STATS != 0 {
        if format == HmmAsciiFormat::Hmmer3a {
            writeln!(
                w,
                "STATS LOCAL     VLAMBDA {}",
                fmt_fixed6(hmm.evparam[P7_MLAMBDA] as f64)
            )
            .map_err(HmmerError::Io)?;
            writeln!(
                w,
                "STATS LOCAL         VMU {}",
                fmt_fixed6(hmm.evparam[P7_MMU] as f64)
            )
            .map_err(HmmerError::Io)?;
            writeln!(
                w,
                "STATS LOCAL        FTAU {}",
                fmt_fixed6(hmm.evparam[P7_FTAU] as f64)
            )
            .map_err(HmmerError::Io)?;
        } else {
            // C: fprintf(fp, "STATS LOCAL MSV      %8.4f %8.5f\n", ...)
            // (label + spaces, then a width-8 mu, one space, width-8 lambda).
            // `fmt_fixed4`/`fmt_fixed5` reproduce C's `%.4f`/`%.5f`; right-
            // justifying in width 8 reproduces the `%8.4f`/`%8.5f` field width.
            writeln!(
                w,
                "STATS LOCAL MSV      {:>8} {:>8}",
                fmt_fixed4(hmm.evparam[P7_MMU] as f64),
                fmt_fixed5(hmm.evparam[P7_MLAMBDA] as f64)
            )
            .map_err(HmmerError::Io)?;
            writeln!(
                w,
                "STATS LOCAL VITERBI  {:>8} {:>8}",
                fmt_fixed4(hmm.evparam[P7_VMU] as f64),
                fmt_fixed5(hmm.evparam[P7_VLAMBDA] as f64)
            )
            .map_err(HmmerError::Io)?;
            writeln!(
                w,
                "STATS LOCAL FORWARD  {:>8} {:>8}",
                fmt_fixed4(hmm.evparam[P7_FTAU] as f64),
                fmt_fixed5(hmm.evparam[P7_FLAMBDA] as f64)
            )
            .map_err(HmmerError::Io)?;
        }
    }

    // Alphabet header
    let abc = crate::alphabet::Alphabet::new(hmm.abc_type)?;
    write!(w, "HMM     ").map_err(HmmerError::Io)?;
    for i in 0..k {
        write!(w, "     {}   ", abc.sym[i] as char).map_err(HmmerError::Io)?;
    }
    writeln!(w).map_err(HmmerError::Io)?;

    // Transition label line
    writeln!(
        w,
        "            m->m     m->i     m->d     i->m     i->i     d->m     d->d"
    )
    .map_err(HmmerError::Io)?;

    // COMPO line
    if hmm.flags & P7H_COMPO != 0 {
        write!(w, "  COMPO ").map_err(HmmerError::Io)?;
        for i in 0..k {
            write_prob(w, hmm.compo[i])?;
        }
        writeln!(w).map_err(HmmerError::Io)?;
    }

    // Node 0 insert emissions
    write!(w, "        ").map_err(HmmerError::Io)?;
    for i in 0..k {
        write_prob(w, hmm.ins[0][i])?;
    }
    writeln!(w).map_err(HmmerError::Io)?;

    // Node 0 transitions
    write!(w, "        ").map_err(HmmerError::Io)?;
    for i in 0..NTRANSITIONS {
        write_prob(w, hmm.t[0][i])?;
    }
    writeln!(w).map_err(HmmerError::Io)?;

    // Nodes 1..M
    let mask_consensus = match hmm.abc_type {
        AlphabetType::Dna | AlphabetType::Rna => 'n',
        _ => 'x',
    };
    for node in 1..=hmm.m {
        // Match emission line: C writes " %6d " (leading + trailing space).
        write!(w, " {:>6} ", node).map_err(HmmerError::Io)?;
        for i in 0..k {
            write_prob(w, hmm.mat[node][i])?;
        }
        if let Some(ref map) = hmm.map {
            write!(w, " {:>6}", map[node]).map_err(HmmerError::Io)?;
        } else {
            write!(w, " {:>6}", "-").map_err(HmmerError::Io)?;
        }
        let rf_ch = hmm.rf.as_ref().map(|rf| rf[node] as char).unwrap_or('-');
        let mm_ch = hmm.mm.as_ref().map(|mm| mm[node] as char).unwrap_or('-');
        let cs_ch = hmm.cs.as_ref().map(|cs| cs[node] as char).unwrap_or('-');
        if format.is_at_least(HmmAsciiFormat::Hmmer3e) {
            let cons_ch = if format.is_at_least(HmmAsciiFormat::Hmmer3f) && mm_ch == 'm' {
                mask_consensus
            } else {
                hmm.consensus
                    .as_ref()
                    .map_or('-', |cons| cons[node] as char)
            };
            write!(w, " {}", cons_ch).map_err(HmmerError::Io)?;
        }
        write!(w, " {}", rf_ch).map_err(HmmerError::Io)?;
        if format.is_at_least(HmmAsciiFormat::Hmmer3f) {
            write!(w, " {}", mm_ch).map_err(HmmerError::Io)?;
        }
        write!(w, " {}", cs_ch).map_err(HmmerError::Io)?;
        writeln!(w).map_err(HmmerError::Io)?;

        // Insert emission line
        write!(w, "        ").map_err(HmmerError::Io)?;
        for i in 0..k {
            write_prob(w, hmm.ins[node][i])?;
        }
        writeln!(w).map_err(HmmerError::Io)?;

        // Transition line
        write!(w, "        ").map_err(HmmerError::Io)?;
        for i in 0..NTRANSITIONS {
            write_prob(w, hmm.t[node][i])?;
        }
        writeln!(w).map_err(HmmerError::Io)?;
    }

    writeln!(w, "//").map_err(HmmerError::Io)?;
    Ok(())
}

/// Write an H3 HMM in HMMER2 ASCII save-file format (`hmmconvert -2`).
///
/// Mirrors `p7_h2io_WriteASCII` in `hmmer/src/h2_io.c`. HMMER2 stored the null
/// model and the search configuration (local vs glocal) in the HMM file; H3
/// only stores the core HMM, so the output is emitted for HMMER2's default
/// "ls mode" (glocal) with default null-model and special-state (NECJ)
/// transitions. Statistical calibration and the alignment checksum are omitted
/// (H2 and H3 differ too much for those).
///
/// `hmm` must contain valid probability tables and matching annotations.
/// Writes one complete record to `w` without flushing. I/O errors propagate
/// and may leave partial output; conversion cannot preserve HMMER3-specific
/// statistics and annotations.
pub fn write_hmm_h2_ascii<W: std::io::Write>(w: &mut W, hmm: &Hmm) -> HmmerResult<()> {
    if hmm.abc_type == AlphabetType::Unknown {
        return Err(HmmerError::InvalidArg(
            "Only protein, DNA, RNA HMMs can be saved in H2 format".to_string(),
        ));
    }
    check_hmm_shape(hmm)?;
    let abc = Alphabet::new(hmm.abc_type)?;
    let bg = crate::bg::Bg::new(&abc);
    let k = hmm.abc_k;

    // Default H2 null-model / special-state transitions: amino vs nucleic only.
    // (h2_io.c:96-97 — computed as double then narrowed to float.)
    let (pmove, ploop): (f32, f32) = if hmm.abc_type == AlphabetType::Amino {
        ((1.0_f64 / 351.0) as f32, (350.0_f64 / 351.0) as f32)
    } else {
        ((1.0_f64 / 1001.0) as f32, (1000.0_f64 / 1001.0) as f32)
    };

    // magic header (HMMER_VERSION == "3.4")
    writeln!(w, "HMMER2.0  [converted from 3.4]").map_err(HmmerError::Io)?;
    writeln!(w, "NAME  {}", hmm.name).map_err(HmmerError::Io)?;
    if let Some(ref acc) = hmm.acc {
        writeln!(w, "ACC   {}", acc).map_err(HmmerError::Io)?;
    }
    if let Some(ref desc) = hmm.desc {
        writeln!(w, "DESC  {}", desc).map_err(HmmerError::Io)?;
    }
    writeln!(w, "LENG  {}", hmm.m).map_err(HmmerError::Io)?;
    match hmm.abc_type {
        AlphabetType::Amino => writeln!(w, "ALPH  Amino").map_err(HmmerError::Io)?,
        AlphabetType::Dna | AlphabetType::Rna => {
            writeln!(w, "ALPH  Nucleic").map_err(HmmerError::Io)?
        }
        AlphabetType::Unknown => {
            return Err(HmmerError::InvalidArg(
                "Only protein, DNA, RNA HMMs can be saved in H2 format".to_string(),
            ));
        }
    }
    writeln!(
        w,
        "RF    {}",
        if hmm.flags & P7H_RF != 0 { "yes" } else { "no" }
    )
    .map_err(HmmerError::Io)?;
    writeln!(
        w,
        "CS    {}",
        if hmm.flags & P7H_CS != 0 { "yes" } else { "no" }
    )
    .map_err(HmmerError::Io)?;
    writeln!(
        w,
        "MAP   {}",
        if hmm.flags & P7H_MAP != 0 {
            "yes"
        } else {
            "no"
        }
    )
    .map_err(HmmerError::Io)?;

    if let Some(ref comlog) = hmm.comlog {
        h2_multiline(w, "COM   ", comlog)?;
    }
    if hmm.nseq != -1 {
        writeln!(w, "NSEQ  {}", hmm.nseq).map_err(HmmerError::Io)?;
    }
    if let Some(ref ctime) = hmm.ctime {
        writeln!(w, "DATE  {}", ctime).map_err(HmmerError::Io)?;
    }
    // Checksum is intentionally not written (H2 and H3 use different algorithms).

    if hmm.flags & P7H_GA != 0 {
        writeln!(
            w,
            "GA    {} {}",
            fmt_fixed1(hmm.cutoff[P7_GA1] as f64),
            fmt_fixed1(hmm.cutoff[P7_GA2] as f64)
        )
        .map_err(HmmerError::Io)?;
    }
    if hmm.flags & P7H_TC != 0 {
        writeln!(
            w,
            "TC    {} {}",
            fmt_fixed1(hmm.cutoff[P7_TC1] as f64),
            fmt_fixed1(hmm.cutoff[P7_TC2] as f64)
        )
        .map_err(HmmerError::Io)?;
    }
    if hmm.flags & P7H_NC != 0 {
        writeln!(
            w,
            "NC    {} {}",
            fmt_fixed1(hmm.cutoff[P7_NC1] as f64),
            fmt_fixed1(hmm.cutoff[P7_NC2] as f64)
        )
        .map_err(HmmerError::Io)?;
    }

    // XT: special-state transitions (NB NN EC EJ CT CC JB JJ), default ls config.
    write!(w, "XT     ").map_err(HmmerError::Io)?;
    h2_printprob(w, 6, pmove, 1.0)?; // NB
    h2_printprob(w, 6, ploop, 1.0)?; // NN
    h2_printprob(w, 6, 0.5, 1.0)?; // EC
    h2_printprob(w, 6, 0.5, 1.0)?; // EJ
    h2_printprob(w, 6, pmove, 1.0)?; // CT
    h2_printprob(w, 6, ploop, 1.0)?; // CC
    h2_printprob(w, 6, pmove, 1.0)?; // JB
    h2_printprob(w, 6, ploop, 1.0)?; // JJ
    writeln!(w).map_err(HmmerError::Io)?;

    // NULT: default H2 null-model transitions (NOT H3's).
    write!(w, "NULT   ").map_err(HmmerError::Io)?;
    h2_printprob(w, 6, ploop, 1.0)?; // 1-p1
    h2_printprob(w, 6, pmove, 1.0)?; // p1
    writeln!(w).map_err(HmmerError::Io)?;

    // NULE: H3 null-model emissions (these really are H3's).
    write!(w, "NULE   ").map_err(HmmerError::Io)?;
    let nule_null = (1.0_f64 / k as f64) as f32;
    for x in 0..k {
        h2_printprob(w, 6, bg.f[x], nule_null)?;
    }
    writeln!(w).map_err(HmmerError::Io)?;

    // Main model section.
    write!(w, "HMM      ").map_err(HmmerError::Io)?;
    for x in 0..k {
        write!(w, "  {}    ", abc.sym[x] as char).map_err(HmmerError::Io)?;
    }
    writeln!(w).map_err(HmmerError::Io)?;
    writeln!(
        w,
        "       {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}",
        "m->m", "m->i", "m->d", "i->m", "i->i", "d->m", "d->d", "b->m", "m->e"
    )
    .map_err(HmmerError::Io)?;

    // BEGIN node (k=0) transition line: m->m = 1 - t[0][MD], m->i = '*', m->d = t[0][MD].
    write!(w, "      ").map_err(HmmerError::Io)?;
    h2_printprob(w, 6, 1.0 - hmm.t[0][MD], 1.0)?;
    write!(w, " {:>6}", "*").map_err(HmmerError::Io)?;
    h2_printprob(w, 6, hmm.t[0][MD], 1.0)?;
    writeln!(w).map_err(HmmerError::Io)?;

    for node in 1..=hmm.m {
        // Line 1: node index, match emissions, optional map.
        write!(w, " {:>5} ", node).map_err(HmmerError::Io)?;
        for x in 0..k {
            h2_printprob(w, 6, hmm.mat[node][x], bg.f[x])?;
        }
        if hmm.flags & P7H_MAP != 0 {
            let mapval = hmm.map.as_ref().map(|m| m[node]).unwrap_or(0);
            write!(w, " {:>5}", mapval).map_err(HmmerError::Io)?;
        }
        writeln!(w).map_err(HmmerError::Io)?;

        // Line 2: RF char + insert emissions (0.0 at the final node).
        let rf_char = if hmm.flags & P7H_RF != 0 {
            hmm.rf.as_ref().map(|r| r[node]).unwrap_or(b'-') as char
        } else {
            '-'
        };
        write!(w, " {:>5} ", rf_char).map_err(HmmerError::Io)?;
        for x in 0..k {
            let p = if node < hmm.m { hmm.ins[node][x] } else { 0.0 };
            h2_printprob(w, 6, p, bg.f[x])?;
        }
        writeln!(w).map_err(HmmerError::Io)?;

        // Line 3: CS char + transitions (b->m only at node 1; m->e only at the last node).
        let cs_char = if hmm.flags & P7H_CS != 0 {
            hmm.cs.as_ref().map(|c| c[node]).unwrap_or(b'-') as char
        } else {
            '-'
        };
        write!(w, " {:>5} ", cs_char).map_err(HmmerError::Io)?;
        for ts in 0..7 {
            let p = if node < hmm.m { hmm.t[node][ts] } else { 0.0 };
            h2_printprob(w, 6, p, 1.0)?;
        }
        let bm = if node == 1 { hmm.t[0][MM] } else { 0.0 };
        h2_printprob(w, 6, bm, 1.0)?;
        let me = if node < hmm.m { 0.0 } else { 1.0 };
        h2_printprob(w, 6, me, 1.0)?;
        writeln!(w).map_err(HmmerError::Io)?;
    }
    writeln!(w, "//").map_err(HmmerError::Io)?;
    Ok(())
}

/// Print one probability as an H2-format integer log-odds score, with a leading
/// space, right-justified in `fieldwidth`. Mirrors `printprob()` in
/// `hmmer/src/h2_io.c`:
///   - `p == 0.0`                  → `" %*s"` with `"*"`
///   - `null == 1.0 && p == 1.0`   → `" %*d"` with `0`
///   - else                        → `" %*d"` with `floor(0.5 + 1442.695 * log(p/null))`
fn h2_printprob<W: std::io::Write>(
    w: &mut W,
    fieldwidth: usize,
    p: f32,
    null: f32,
) -> HmmerResult<()> {
    if p == 0.0 {
        write!(w, " {:>width$}", "*", width = fieldwidth).map_err(HmmerError::Io)
    } else if null == 1.0 && p == 1.0 {
        write!(w, " {:>width$}", 0, width = fieldwidth).map_err(HmmerError::Io)
    } else {
        // C: (int) floor(0.5 + 1442.695 * log(p/null)). p/null is computed in
        // f32 (both are float), promoted to f64 for log() (libc, via c_log_f64).
        let score = (0.5 + 1442.695 * c_log_f64((p / null) as f64)).floor() as i32;
        write!(w, " {:>width$}", score, width = fieldwidth).map_err(HmmerError::Io)
    }
}

/// Print a multi-line record (e.g. the command log) with a fixed prefix, one
/// line per `\n`-separated segment. Mirrors `h2_multiline()` in `h2_io.c`
/// (note: H2 records bare commands, with no `[n]` numbering — the Rust comlog is
/// already stored without the numbering).
fn h2_multiline<W: std::io::Write>(w: &mut W, pfx: &str, s: &str) -> HmmerResult<()> {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    loop {
        match bytes[start..].iter().position(|&c| c == b'\n') {
            Some(rel) => {
                let end = start + rel;
                write!(w, "{} ", pfx).map_err(HmmerError::Io)?;
                w.write_all(&bytes[start..end]).map_err(HmmerError::Io)?;
                writeln!(w).map_err(HmmerError::Io)?;
                start = end + 1;
                if start >= bytes.len() {
                    break; // C loop ends when *sptr == '\0' after the final '\n'.
                }
            }
            None => {
                writeln!(w, "{} {}", pfx, &s[start..]).map_err(HmmerError::Io)?;
                break;
            }
        }
    }
    Ok(())
}

/// Write C HMMER's leading space and width-8 ASCII probability field.
fn write_prob<W: Write>(w: &mut W, p: f32) -> HmmerResult<()> {
    let result = if p <= 0.0 {
        w.write_all(b"        *")
    } else if p == 1.0 {
        w.write_all(b"  0.00000")
    } else if p.is_nan() {
        w.write_all(b"      nan")
    } else {
        // C uses logf, then promotes its result to double for printf.
        write!(w, " {:8.5}", -c_logf_to_f32(p) as f64)
    };
    result.map_err(HmmerError::Io)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmm_reader_reads_plain_gzip_and_binary_bytes_alike() {
        use std::io::Write as _;
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/globins4.hmm"
        ));
        let ascii = std::fs::read(path).unwrap();
        let from_file = read_hmm_file_auto(path).unwrap();
        let serialize = |hmms: &[Hmm]| {
            let mut out = Vec::new();
            for hmm in hmms {
                write_hmm(&mut out, hmm).unwrap();
            }
            out
        };
        let expected = serialize(&from_file);

        assert_eq!(serialize(&read_hmms_from_bytes(&ascii).unwrap()), expected);

        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all(&ascii).unwrap();
        let gz = gz.finish().unwrap();
        assert_eq!(serialize(&read_hmms_from_bytes(&gz).unwrap()), expected);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two-members.hmm.gz");
        std::fs::write(&path, [gz.as_slice(), &gz].concat()).unwrap();
        assert_eq!(
            serialize(&read_hmm_file_auto(&path).unwrap()),
            [expected.as_slice(), &expected].concat()
        );

        let mut binary = Vec::new();
        for hmm in &from_file {
            crate::hmmfile_binary::write_binary_hmm(&mut binary, hmm).unwrap();
        }
        assert_eq!(serialize(&read_hmms_from_bytes(&binary).unwrap()), expected);
        let packed = dir.path().join("two-members.binary.gz");
        let mut file = std::fs::File::create(&packed).unwrap();
        for part in [&binary[..2], &binary[2..]] {
            let mut member = flate2::write::GzEncoder::new(&mut file, flate2::Compression::fast());
            member.write_all(part).unwrap();
            member.finish().unwrap();
        }
        assert_eq!(serialize(&read_hmm_file_auto(&packed).unwrap()), expected);
        assert_eq!(
            serialize(&read_hmm_file_auto_allow_mixed_formats(&packed).unwrap()),
            expected
        );
        assert_eq!(
            serialize(&[read_first_hmm_file_auto(&packed).unwrap()]),
            serialize(&from_file[..1])
        );

        let streamed: Vec<Hmm> = HmmReader::from_bytes(&ascii)
            .unwrap()
            .collect::<HmmerResult<_>>()
            .unwrap();
        assert_eq!(serialize(&streamed), expected);
        assert!(read_hmms_from_bytes(b"").unwrap().is_empty());
    }

    #[test]
    fn hmm_reader_stops_after_an_error() {
        let mut reader =
            HmmReader::from_bytes(b"HMMER3/f [3.4 | Aug 2023]\nNAME x\nLENG oops\n").unwrap();
        assert!(reader.next().unwrap().is_err());
        assert!(reader.next().is_none());
    }
    use std::io::{BufReader, Cursor};
    use std::path::Path;

    struct OneByteReader {
        data: Cursor<Vec<u8>>,
    }

    impl std::io::Read for OneByteReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let mut byte = [0u8; 1];
            let n = self.data.read(&mut byte)?;
            if n == 1 {
                buf[0] = byte[0];
            }
            Ok(n)
        }
    }

    fn read_hmms_from_str(s: &str) -> HmmerResult<Vec<Hmm>> {
        read_hmms(BufReader::new(Cursor::new(s.as_bytes())))
    }

    #[test]
    fn ascii_hmm_comments_follow_token_and_free_text_rules() {
        let abc = Alphabet::dna();
        let mut hmm = Hmm::new(1, AlphabetType::Dna, abc.k);
        hmm.name = "example".into();
        hmm.desc = Some("description # part of the text".into());
        hmm.flags |= P7H_DESC;
        let mut output = Vec::new();
        write_hmm(&mut output, &hmm).unwrap();
        let original = String::from_utf8(output).unwrap();
        let annotated = original
            .replace("NAME  example\n", "NAME  example # identifier\n")
            .replace("LENG  1\n", "LENG  1 # number of nodes\n")
            .replace(
                "            m->m",
                "# transition columns\n\n            m->m",
            )
            .replace("//\n", "// # end of record\n");
        let parsed = read_hmms_from_str(&annotated).unwrap();
        let mut round_trip = Vec::new();
        write_hmm(&mut round_trip, &parsed[0]).unwrap();
        assert_eq!(round_trip, original.as_bytes());
    }

    fn minimal_hmm(name: &str, abc_type: AlphabetType) -> Hmm {
        let abc = Alphabet::new(abc_type).unwrap();
        let mut hmm = Hmm::new(1, abc_type, abc.k);
        hmm.name = name.to_string();
        hmm
    }

    #[test]
    fn writers_reject_hmm_whose_tables_disagree_with_its_shape() {
        let mutations: [fn(&mut Hmm); 7] = [
            |h| h.m = 5,
            |h| h.abc_k = 25,
            |h| h.mat[1].truncate(3),
            |h| h.ins.truncate(1),
            |h| h.rf = Some(vec![b'x'; 1]),
            |h| h.map = Some(vec![0; 1]),
            |h| h.abc_type = AlphabetType::Unknown,
        ];
        for mutate in mutations {
            let mut hmm = minimal_hmm("bad", AlphabetType::Amino);
            mutate(&mut hmm);
            assert!(write_hmm(&mut Vec::new(), &hmm).is_err());
            assert!(write_hmm_h2_ascii(&mut Vec::new(), &hmm).is_err());
            assert!(crate::hmmfile_binary::write_binary_hmm(&mut Vec::new(), &hmm).is_err());
        }
        let hmm = minimal_hmm("good", AlphabetType::Dna);
        write_hmm(&mut Vec::new(), &hmm).unwrap();
        write_hmm_h2_ascii(&mut Vec::new(), &hmm).unwrap();
        crate::hmmfile_binary::write_binary_hmm(&mut Vec::new(), &hmm).unwrap();
    }

    #[test]
    fn rejects_excessive_ascii_model_length_before_allocating() {
        let input = format!(
            "HMMER3/f\nNAME  huge\nLENG  {}\nALPH  amino\nHMM          A C D E F G H I K L M N P Q R S T V W Y\n",
            MAX_HMM_MODEL_LENGTH + 1
        );

        let err = read_hmms_from_str(&input).unwrap_err();
        assert!(err.to_string().contains("Invalid model length"));
    }

    #[test]
    fn truncated_ascii_record_with_maximal_model_length_fails_at_eof() {
        let input = format!(
            "HMMER3/f\nNAME  huge\nLENG  {MAX_HMM_MODEL_LENGTH}\nALPH  amino\nHMM          A C D E F G H I K L M N P Q R S T V W Y\n            m->m     m->i     m->d     i->m     i->i     d->m     d->d\n  {ins}\n  {trans}\n",
            ins = ["3.0"; 20].join(" "),
            trans = ["0.5"; 7].join(" "),
        );
        let err = read_hmms_from_str(&input).unwrap_err();
        assert!(
            err.to_string().contains("Missing node 1 match line"),
            "{err}"
        );
    }

    #[test]
    fn rejects_ascii_hmm_line_that_exceeds_cap() {
        let mut input = b"HMMER3/f ".to_vec();
        input.extend(std::iter::repeat_n(b'x', MAX_ASCII_HMM_LINE_LEN));

        let err = read_hmms(BufReader::new(Cursor::new(input))).unwrap_err();
        assert!(err.to_string().contains("maximum supported length"));
    }

    #[test]
    fn fetch_one_sequential_mirrors_c_onefetch_on_mixed_alphabet() {
        // fn3 (amino) followed by MADE1 (DNA): C's onefetch break-on-match
        // succeeds on the first record but fails on the second / on a miss.
        let dir = tempfile::tempdir().unwrap();
        let mixed = dir.path().join("mixed.hmm");
        let mut bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        ))
        .unwrap();
        bytes.extend_from_slice(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/hmmer/tutorial/MADE1.hmm"
            ))
            .unwrap(),
        );
        std::fs::write(&mixed, bytes).unwrap();

        // First (amino) record: found, never reads the DNA record.
        match fetch_one_sequential(&mixed, "fn3").unwrap() {
            FetchOutcome::Found(hmm) => {
                assert_eq!(hmm.name, "fn3");
                assert_eq!(hmm.abc_type, AlphabetType::Amino);
            }
            FetchOutcome::NotFound => panic!("fn3 should be found"),
        }

        // Second (DNA) record: scan threads the alphabet change → error.
        let made1 = fetch_one_sequential(&mixed, "MADE1");
        assert!(made1.is_err(), "MADE1 should hit the alphabet mismatch");

        // Missing key forces reading the whole file → same alphabet error.
        let miss = fetch_one_sequential(&mixed, "NOSUCH");
        assert!(miss.is_err(), "missing key must hit the alphabet mismatch");

        // Uniform-alphabet file: missing key is a clean NotFound, not an error.
        let uniform = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        ));
        assert!(matches!(
            fetch_one_sequential(uniform, "NOSUCH").unwrap(),
            FetchOutcome::NotFound
        ));
        assert!(matches!(
            fetch_one_sequential(uniform, "fn3").unwrap(),
            FetchOutcome::Found(_)
        ));
    }

    #[test]
    fn test_read_20aa_hmm() {
        let hmms = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap();
        assert_eq!(hmms.len(), 1);
        let hmm = &hmms[0];
        assert_eq!(hmm.name, "test");
        assert_eq!(hmm.m, 20);
        assert_eq!(hmm.abc_type, AlphabetType::Amino);
        assert_eq!(hmm.abc_k, 20);
        assert_eq!(hmm.nseq, 10);
        assert!((hmm.eff_nseq - 1.958008).abs() < 1e-5);
        assert!(hmm.flags & P7H_STATS != 0);
        assert!(hmm.flags & P7H_RF != 0);
        assert!(hmm.flags & P7H_CONS != 0);
        assert!(hmm.flags & P7H_MAP != 0);

        // Check that match emissions were converted from -ln(p) to probability
        // Node 1 first value (A emission) was 0.33153 in file -> exp(-0.33153) ≈ 0.7182
        assert!(hmm.mat[1][0] > 0.0 && hmm.mat[1][0] < 1.0);

        // Check E-value params
        assert!((hmm.evparam[P7_MMU] - (-6.4582)).abs() < 1e-3);
        assert!((hmm.evparam[P7_MLAMBDA] - 0.72049).abs() < 1e-4);
    }

    #[test]
    fn test_read_fn3_hmm() {
        let hmms = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        )))
        .unwrap();
        assert_eq!(hmms.len(), 1);
        let hmm = &hmms[0];
        assert_eq!(hmm.name, "fn3");
        assert!(hmm.m > 50); // fn3 is a medium-sized domain
    }

    #[test]
    fn auto_reader_detects_binary_hmm_from_short_stream_reads() {
        let hmm = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        )))
        .unwrap()
        .remove(0);
        let mut bytes = Vec::new();
        crate::hmmfile_binary::write_binary_hmm(&mut bytes, &hmm).unwrap();

        let reader = OneByteReader {
            data: Cursor::new(bytes),
        };
        let hmms = read_hmms_auto(BufReader::new(reader)).unwrap();
        assert_eq!(hmms.len(), 1);
        assert_eq!(hmms[0].name, "fn3");
        assert_eq!(hmms[0].m, 86);
    }

    #[test]
    fn binary_annotation_arrays_use_space_sentinel_at_index_0_like_c() {
        // C HMMER's binary writer (`p7_hmmfile_WriteBinary`, p7_hmmfile.c:1037-
        // 1041) emits the raw `M+2`-byte annotation arrays verbatim. Its ASCII
        // reader (`read_asc30hmm`) sets index 0 of rf/mm/consensus/cs to ' '
        // (0x20). Verified empirically against the C `hmmconvert -b` output for
        // fn3: the CONS and CS arrays are byte-identical to Rust's, with a 0x20
        // sentinel at index 0 (NOT a NUL). The audit's F4 claim that C writes a
        // NUL here does not reproduce against the HMMER 3.4 build; C writes a
        // space. This test locks the confirmed C-parity sentinel in.
        let hmm = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        )))
        .unwrap()
        .remove(0);

        // ASCII reader matches C: index 0 == ' ' (0x20).
        let cons = hmm.consensus.as_ref().expect("fn3 has CONS yes");
        assert_eq!(cons[0], b' ', "CONS index 0 must be space (matches C .h3m)");
        let cs = hmm.cs.as_ref().expect("fn3 has CS yes");
        assert_eq!(cs[0], b' ', "CS index 0 must be space (matches C .h3m)");

        // The binary writer must emit those sentinels verbatim. Round-trip
        // through the binary reader (which preserves the bytes verbatim).
        let mut bytes = Vec::new();
        crate::hmmfile_binary::write_binary_hmm(&mut bytes, &hmm).unwrap();
        let rt = crate::hmmfile_binary::read_binary_hmm(&mut Cursor::new(bytes))
            .unwrap()
            .unwrap();
        assert_eq!(rt.consensus.as_ref().unwrap()[0], b' ');
        assert_eq!(rt.cs.as_ref().unwrap()[0], b' ');
    }

    #[test]
    fn rejects_hmm_alphabet_header_that_disagrees_with_alph() {
        let mut text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        ))
        .unwrap();
        text = text.replacen("HMM          A        C", "HMM          C        A", 1);

        let err = read_hmms_from_str(&text).unwrap_err();
        assert!(err.to_string().contains("HMM alphabet header symbol 1"));
    }

    #[test]
    fn rejects_non_exact_hmmer3_magic_tags() {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        ))
        .unwrap()
        .replacen("HMMER3/e", "HMMER3/foo", 1);

        let err = read_hmms_from_str(&text).unwrap_err();
        assert!(
            matches!(err, HmmerError::Format(msg) if msg.contains("Unsupported HMMER3 ASCII magic tag"))
        );
    }

    #[test]
    fn parses_alphabet_and_stats_tokens_case_insensitively() {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        ))
        .unwrap()
        .replacen("ALPH  amino", "ALPH  AMINO", 1)
        .replacen("STATS LOCAL MSV", "STATS local mSv", 1)
        .replacen("STATS LOCAL VITERBI", "STATS LoCaL vItErBi", 1)
        .replacen("STATS LOCAL FORWARD", "STATS LOCAL forward", 1);

        let hmm = read_hmms_from_str(&text).unwrap().remove(0);
        assert_eq!(hmm.abc_type, AlphabetType::Amino);
        assert!(hmm.flags & P7H_STATS != 0);
        assert!((hmm.evparam[P7_MMU] - (-6.4582)).abs() < 1e-3);
        assert!((hmm.evparam[P7_FTAU] - (-4.5231)).abs() < 1e-3);
    }

    #[test]
    fn writer_emits_pfam_cutoff_headers() {
        let mut hmm = minimal_hmm("with_cutoffs", AlphabetType::Amino);
        hmm.cutoff[P7_GA1] = 25.0;
        hmm.cutoff[P7_GA2] = 24.5;
        hmm.cutoff[P7_TC1] = 30.0;
        hmm.cutoff[P7_TC2] = 29.5;
        hmm.cutoff[P7_NC1] = -1.0;
        hmm.cutoff[P7_NC2] = -2.0;
        hmm.flags |= P7H_GA | P7H_TC | P7H_NC;

        let mut buf = Vec::new();
        write_hmm(&mut buf, &hmm).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("GA    25.00 24.50\n"), "{text}");
        assert!(text.contains("TC    30.00 29.50\n"), "{text}");
        assert!(text.contains("NC    -1.00 -2.00\n"), "{text}");
        assert_eq!(read_hmms_from_str(&text).unwrap()[0].cutoff, hmm.cutoff);
    }

    #[test]
    fn normalizes_nucleotide_cutoffs_with_early_header_tags() {
        let hmm = minimal_hmm("nucleotide_cutoffs", AlphabetType::Dna);
        let mut buf = Vec::new();
        write_hmm(&mut buf, &hmm).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let early = text.replacen(
            "\nALPH  DNA",
            "\nGA    25.0 200.0\nTC    30.0 200.0\nNC    10.0 200.0\nALPH  DNA",
            1,
        );
        let standard = text.replacen(
            "\nALPH  DNA",
            "\nALPH  DNA\nGA    25.0 ignored\nTC    30.0 ignored\nNC    10.0 ignored",
            1,
        );
        for variant in [early, standard] {
            let parsed = read_hmms_from_str(&variant).unwrap();
            assert_eq!(parsed[0].cutoff, [25., 25., 30., 30., 10., 10.]);
        }
    }

    #[test]
    fn writer_pads_stats_local_lines_to_c_field_widths() {
        // C p7_hmmfile.c writes STATS LOCAL lines as
        //   "STATS LOCAL MSV      %8.4f %8.5f\n" (and VITERBI/FORWARD).
        // A mu with magnitude >= 10 produces an 8-char value; C's %8.4f emits
        // no leading pad, so the field stays width 8. Rust must match exactly.
        let mut hmm = minimal_hmm("bigmu", AlphabetType::Amino);
        hmm.flags |= P7H_STATS;
        hmm.evparam[P7_MMU] = -10.8752;
        hmm.evparam[P7_MLAMBDA] = 0.70247;
        hmm.evparam[P7_VMU] = -11.6882;
        hmm.evparam[P7_VLAMBDA] = 0.70247;
        hmm.evparam[P7_FTAU] = -5.2290;
        hmm.evparam[P7_FLAMBDA] = 0.70247;

        let mut buf = Vec::new();
        write_hmm(&mut buf, &hmm).unwrap();
        let text = String::from_utf8(buf).unwrap();

        // Byte-for-byte against C `hmmconvert -a` on a model with mu <= -10.
        assert!(
            text.contains("STATS LOCAL MSV      -10.8752  0.70247\n"),
            "{text}"
        );
        assert!(
            text.contains("STATS LOCAL VITERBI  -11.6882  0.70247\n"),
            "{text}"
        );
        // 7-char mu still right-justifies in width 8 (one leading pad space).
        assert!(
            text.contains("STATS LOCAL FORWARD   -5.2290  0.70247\n"),
            "{text}"
        );
    }

    #[test]
    fn writer_uses_hmmer3f_for_match_mask_annotation() {
        let mut hmm = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap()
        .remove(0);
        hmm.flags |= P7H_MMASK;

        let mut buf = Vec::new();
        write_hmm(&mut buf, &hmm).unwrap();
        assert!(String::from_utf8(buf).unwrap().starts_with("HMMER3/f "));
    }

    #[test]
    fn parses_hmmer3e_map_annotations_without_mm_column() {
        let hmms = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/RRM_1.hmm"
        )))
        .unwrap();
        let hmm = &hmms[0];
        assert_eq!(hmm.name, "RRM_1");
        assert_eq!(hmm.map.as_ref().unwrap()[1], 1);
        assert_eq!(hmm.consensus.as_ref().unwrap()[1], b'l');
        assert!(hmm.rf.is_none());
        assert_eq!(hmm.cs.as_ref().unwrap()[1], b'E');
    }

    #[test]
    fn parses_hmmer3a_records_written_by_rust() {
        let hmm = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.hmm"
        )))
        .unwrap()
        .remove(0);
        let mut buf = Vec::new();
        write_hmm_with_format(&mut buf, &hmm, HmmAsciiFormat::Hmmer3a).unwrap();
        assert!(String::from_utf8_lossy(&buf).starts_with("HMMER3/a "));

        let hmms = read_hmms(BufReader::new(Cursor::new(buf))).unwrap();
        assert_eq!(hmms.len(), 1);
        assert_eq!(hmms[0].name, "test");
        assert_eq!(hmms[0].m, 20);
        assert_eq!(hmms[0].abc_type, AlphabetType::Amino);
    }

    #[test]
    fn parses_hmmer3f_map_annotations_with_mm_placeholder() {
        let hmms = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/test_data/gecco_cluster1_hmms.hmm"
        )))
        .unwrap();
        let hmm = &hmms[0];
        assert_eq!(hmm.name, "Alpha-amylase");
        assert_eq!(hmm.map.as_ref().unwrap()[1], 1);
        assert_eq!(hmm.consensus.as_ref().unwrap()[1], b'G');
        assert!(hmm.rf.is_none());
        assert!(hmm.mm.is_none());
        assert_eq!(hmm.cs.as_ref().unwrap()[1], b'-');
    }

    #[test]
    fn test_read_multiple_hmms() {
        // minipfam has multiple HMMs
        let hmms = read_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/minipfam.hmm"
        )))
        .unwrap();
        assert!(hmms.len() > 1, "Expected multiple HMMs in minipfam");
    }

    #[test]
    fn rejects_ascii_hmm_database_with_mixed_alphabets() {
        let mut text = Vec::new();
        write_hmm(&mut text, &minimal_hmm("protein", AlphabetType::Amino)).unwrap();
        write_hmm(&mut text, &minimal_hmm("dna", AlphabetType::Dna)).unwrap();

        let err = read_hmms(BufReader::new(Cursor::new(text))).unwrap_err();
        assert!(
            matches!(err, HmmerError::Format(msg) if msg.contains("ASCII HMM file contains mixed alphabets"))
        );
    }

    #[test]
    fn rejects_bad_ga_cutoff_instead_of_defaulting() {
        let err = read_hmms_from_str(
            "HMMER3/f [3.4 | Aug 2023]\nNAME  x\nLENG  1\nALPH  amino\nGA    nope\n",
        )
        .unwrap_err();
        assert!(matches!(err, HmmerError::Format(msg) if msg.contains("Bad GA cutoff")));
    }

    #[test]
    fn rejects_invalid_yes_no_header_values() {
        let original = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/test_data/gecco_cluster1_hmms.hmm"
        ))
        .unwrap();
        for key in ["RF", "MM", "CONS", "CS", "MAP"] {
            let yes_needle = format!("{key:<5} yes");
            let no_needle = format!("{key:<5} no");
            let needle = if original.contains(&yes_needle) {
                yes_needle
            } else {
                no_needle
            };
            let mutated = original.replacen(&needle, &format!("{key:<5} maybe"), 1);
            assert_ne!(mutated, original, "test fixture did not contain {needle}");
            let err = read_hmms_from_str(&mutated).unwrap_err();
            assert!(
                matches!(&err, HmmerError::Format(msg) if msg.contains(&format!("Bad {key} value"))),
                "{err}"
            );
        }
    }

    #[test]
    fn writer_preserves_comlog_lines() {
        let mut hmm = minimal_hmm("with_com", AlphabetType::Amino);
        hmm.comlog = Some("first command\nsecond command".to_string());
        let mut buf = Vec::new();
        write_hmm(&mut buf, &hmm).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("COM   [1] first command\n"), "{text}");
        assert!(text.contains("COM   [2] second command\n"), "{text}");
    }

    #[test]
    fn rejects_mixed_ascii_hmmer3_versions() {
        let mut text = Vec::new();
        write_hmm(&mut text, &minimal_hmm("first", AlphabetType::Amino)).unwrap();
        let second = {
            let mut buf = Vec::new();
            write_hmm(&mut buf, &minimal_hmm("second", AlphabetType::Amino)).unwrap();
            String::from_utf8(buf)
                .unwrap()
                .replacen("HMMER3/f", "HMMER3/e", 1)
        };
        text.extend_from_slice(second.as_bytes());

        let err = read_hmms(BufReader::new(Cursor::new(text))).unwrap_err();
        assert!(
            matches!(&err, HmmerError::Format(msg) if msg.contains("mixed HMMER3 format versions")),
            "{err}"
        );
    }

    #[test]
    fn non_utf8_free_text_is_read_lossily() {
        // C reads bytes: a Latin-1 letter in DESC does not reject the file.
        let mut bytes = include_str!("../test_data/Globin_pfam.hmm")
            .replace("DESC  Globin", "DESC  Globn")
            .into_bytes();
        let at = bytes.windows(10).position(|w| w == b"DESC  Glob").unwrap() + 10;
        bytes.insert(at, 0xe9);
        let hmms = read_hmms(BufReader::new(bytes.as_slice())).unwrap();
        assert_eq!(hmms[0].desc.as_deref(), Some("Glob\u{fffd}n"));
        let hmms: Vec<Hmm> = HmmReader::from_bytes(&bytes)
            .unwrap()
            .collect::<HmmerResult<_>>()
            .unwrap();
        assert_eq!(hmms[0].desc.as_deref(), Some("Glob\u{fffd}n"));
    }

    #[test]
    fn parses_pfam_semicolon_terminated_cutoffs() {
        assert_eq!(parse_cutoff_value("GA", "22;").unwrap(), 22.0);
        assert_eq!(parse_cutoff_value("TC", "20.7;").unwrap(), 20.7);
        assert_eq!(parse_cutoff_value("NC", "29.6").unwrap(), 29.6);

        let text = include_str!("../test_data/Globin_pfam.hmm")
            .replace("GA    22 22;", "GA    22;")
            .replace("TC    22 22;", "TC    23.5;")
            .replace("NC    21.9 21.9;", "NC    -1.25;");

        let hmms = read_hmms_from_str(&text).unwrap();
        let hmm = &hmms[0];
        assert_eq!(hmm.cutoff[P7_GA1], 22.0);
        assert_eq!(hmm.cutoff[P7_GA2], 22.0);
        assert_eq!(hmm.cutoff[P7_TC1], 23.5);
        assert_eq!(hmm.cutoff[P7_TC2], 23.5);
        assert_eq!(hmm.cutoff[P7_NC1], -1.25);
        assert_eq!(hmm.cutoff[P7_NC2], -1.25);
        assert!(hmm.flags & P7H_GA != 0);
        assert!(hmm.flags & P7H_TC != 0);
        assert!(hmm.flags & P7H_NC != 0);
    }

    #[test]
    fn rejects_truncated_compo_line() {
        let text = "\
HMMER3/f [3.4 | Aug 2023]
NAME  x
LENG  1
ALPH  DNA
HMM          A        C        G        T
            m->m     m->i     m->d     i->m     i->i     d->m     d->d
COMPO   1.38629  1.38629
        1.38629  1.38629  1.38629  1.38629
        0.00000        *        *  0.00000        *        *        *
     1  1.38629  1.38629  1.38629  1.38629
        1.38629  1.38629  1.38629  1.38629
              *        *        *  0.00000        *        *        *
//
";
        let err = read_hmms_from_str(text).unwrap_err();
        assert!(
            matches!(err, HmmerError::Format(msg) if msg.contains("COMPO line has too few fields"))
        );
    }
}
