//! Opening and reading alignment files the way Easel's `esl_msafile` module
//! does: guess the format and the alphabet when they are not given, read one
//! alignment at a time, and report each failure with C's message, the line it
//! was found on and C's exit status.
//!
//! Every reader here follows its Easel counterpart line by line, so that the
//! same input is accepted or rejected for the same reason at the same line.
//! The Stockholm and PHYLIP readers build the [`Msa`] themselves; for the
//! other formats the C-faithful pass validates the input and the crate's
//! text parsers then build the alignment.

use super::{Msa, MsaFormat, StockholmCutoffs};
use crate::alphabet::{Alphabet, AlphabetType, Dsq, DSQ_IGNORED, DSQ_ILLEGAL};
use crate::errors::{HmmerError, HmmerResult};
use flate2::read::MultiGzDecoder;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Cursor, Read, Seek, Stdin};
use std::path::Path;

/// What kind of failure an [`MsaFileError`] reports. Each kind has its own
/// Easel status code (see [`MsaFileError::exit_status`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MsaFileErrorKind {
    /// The file could not be opened (`eslENOTFOUND`).
    NotFound,
    /// No format was given and none could be guessed (`eslENOFORMAT`).
    NoFormat,
    /// No alphabet was given and none could be guessed (`eslENOALPHABET`).
    NoAlphabet,
    /// The input is malformed (`eslEFORMAT`).
    Format,
    /// A read found no alignment at all where one was required (`eslEOF`).
    Empty,
}

/// A failure to open or read an alignment file, carrying what Easel's
/// `esl_msafile_OpenFailure` and `esl_msafile_ReadFailure` report: C's
/// message, the file (or a stream), the format and the line.
///
/// [`Display`](std::fmt::Display) gives a one-line summary;
/// [`MsaFileError::report`] gives C's multi-line diagnostic.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MsaFileError {
    /// The kind of failure.
    pub kind: MsaFileErrorKind,
    /// Easel's message, e.g. `"duplicate seq name a"`.
    pub message: String,
    /// The file name as given, or `None` when reading a stream (stdin).
    pub file: Option<String>,
    /// The format being read, once it is known.
    pub format: Option<MsaFormat>,
    /// The 1-based line at or near which a read failed; 0 when no line was
    /// read.
    pub line: u64,
    /// The byte offset in the input, reported when `line` is 0.
    pub offset: u64,
}

impl MsaFileError {
    /// Easel's status code for this failure, which C's programs exit with:
    /// 6 (`eslENOTFOUND`), 25 (`eslENOFORMAT`), 26 (`eslENOALPHABET`),
    /// 7 (`eslEFORMAT`) or 3 (`eslEOF`).
    pub fn exit_status(&self) -> i32 {
        match self.kind {
            MsaFileErrorKind::NotFound => 6,
            MsaFileErrorKind::NoFormat => 25,
            MsaFileErrorKind::NoAlphabet => 26,
            MsaFileErrorKind::Format => 7,
            MsaFileErrorKind::Empty => 3,
        }
    }

    /// C: esl_msafile_OpenFailure, esl_msafile_ReadFailure
    /// (hmmer/easel/esl_msafile.c)
    ///
    /// The diagnostic C prints to stderr, one or more lines each ending in a
    /// newline.
    pub fn report(&self) -> String {
        let fmt_name = self.format.map(MsaFormat::description).unwrap_or("unknown");
        let mut s = String::new();
        match self.kind {
            MsaFileErrorKind::NotFound
            | MsaFileErrorKind::NoFormat
            | MsaFileErrorKind::NoAlphabet => {
                s.push_str("Alignment input open failed.\n");
                s.push_str(&format!("   {}\n", self.message));
                if self.kind != MsaFileErrorKind::NotFound {
                    match &self.file {
                        Some(f) => s.push_str(&format!("   while reading file {f}\n")),
                        None => s.push_str("   while reading from an input stream (not a file)\n"),
                    }
                }
                if self.kind == MsaFileErrorKind::NoAlphabet {
                    s.push_str(&format!("   while parsing for {fmt_name} format\n"));
                }
            }
            MsaFileErrorKind::Format | MsaFileErrorKind::Empty => {
                if self.kind == MsaFileErrorKind::Format {
                    s.push_str(&format!(
                        "Alignment input parse error:\n   {}\n",
                        self.message
                    ));
                } else {
                    s.push_str("Alignment input appears empty?\n");
                }
                match &self.file {
                    Some(f) => s.push_str(&format!("   while reading {fmt_name} file {f}\n")),
                    None => s.push_str(&format!(
                        "   while reading {fmt_name} from an input stream (not a file)\n"
                    )),
                }
                if self.line > 0 {
                    s.push_str(&format!("   at or near line {}\n", self.line));
                } else {
                    s.push_str(&format!("   at or near byte {}\n", self.offset));
                }
            }
        }
        s
    }
}

impl std::fmt::Display for MsaFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let source = match &self.file {
            Some(name) => format!("file {name}"),
            None => "input stream".to_string(),
        };
        let fmt_name = self.format.map(MsaFormat::description);
        match self.kind {
            MsaFileErrorKind::NotFound => write!(f, "{}", self.message),
            MsaFileErrorKind::NoFormat => write!(f, "{} ({source})", self.message),
            MsaFileErrorKind::NoAlphabet => match fmt_name {
                Some(n) => write!(f, "{} ({n} {source})", self.message),
                None => write!(f, "{} ({source})", self.message),
            },
            MsaFileErrorKind::Format | MsaFileErrorKind::Empty => {
                let what = if self.kind == MsaFileErrorKind::Empty {
                    "alignment input appears empty"
                } else {
                    self.message.as_str()
                };
                let n = fmt_name.unwrap_or("alignment");
                if self.line > 0 {
                    write!(f, "{what} ({n} {source}, line {})", self.line)
                } else {
                    write!(f, "{what} ({n} {source}, byte {})", self.offset)
                }
            }
        }
    }
}

impl std::error::Error for MsaFileError {}

impl From<MsaFileError> for HmmerError {
    fn from(e: MsaFileError) -> Self {
        HmmerError::MsaFile(Box::new(e))
    }
}

/// A parse failure inside a reader: Easel's message and the line number
/// `afp->linenumber` holds when the reader gives up.
struct Fail {
    msg: String,
    line: u64,
}

type ReadResult<T> = Result<T, Fail>;

// ---------------------------------------------------------------------------
// Byte-level helpers with C's semantics.
// ---------------------------------------------------------------------------

/// C: `strchr(set, c) != NULL`, which also matches the string's NUL.
fn in_set(c: u8, set: &[u8]) -> bool {
    c == 0 || set.contains(&c)
}

/// C: isspace() in the C locale.
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// C: isgraph() in the C locale.
fn c_isgraph(c: u8) -> bool {
    (0x21..=0x7e).contains(&c)
}

/// C: esl_memtok (hmmer/easel/esl_mem.c)
///
/// The next token of `p` delimited by `delim`, advancing `p` past it and the
/// delimiters that follow it; `None` (`eslEOL`) when only delimiters remain.
fn memtok<'a>(p: &mut &'a [u8], delim: &[u8]) -> Option<&'a [u8]> {
    let s: &'a [u8] = p;
    let so = s.iter().position(|&c| !in_set(c, delim))?;
    let xo = s
        .iter()
        .skip(so)
        .position(|&c| in_set(c, delim))
        .map_or(s.len(), |i| so + i);
    let eo = s
        .iter()
        .skip(xo)
        .position(|&c| !in_set(c, delim))
        .map_or(s.len(), |i| xo + i);
    *p = s.get(eo..).unwrap_or(&[]);
    s.get(so..xo)
}

/// C: esl_memspn (hmmer/easel/esl_mem.c)
fn memspn(p: &[u8], allow: &[u8]) -> usize {
    p.iter().position(|&c| !in_set(c, allow)).unwrap_or(p.len())
}

/// The idiom `esl_memspn(p, n, " \t") == n`: a blank line.
fn is_blank(p: &[u8]) -> bool {
    memspn(p, b" \t") == p.len()
}

/// `while (n && strchr(" \t", p[n-1])) n--;`
fn trim_trailing(mut p: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = p.split_last() {
        if !in_set(last, b" \t") {
            break;
        }
        p = rest;
    }
    p
}

/// C: esl_mem_IsReal (hmmer/easel/esl_mem.c)
fn mem_is_real(p: &[u8]) -> bool {
    let mut i = 0;
    let n = p.len();
    let (mut gotdecimal, mut gotexp, mut gotreal) = (false, false, false);
    while i < n && c_isspace(p[i]) {
        i += 1;
    }
    if i < n && (p[i] == b'-' || p[i] == b'+') {
        i += 1;
    }
    while i < n {
        let c = p[i];
        if c.is_ascii_digit() {
            gotreal = true;
        } else if c == b'.' {
            if gotdecimal || gotexp {
                return false;
            }
            gotdecimal = true;
        } else if c == b'e' || c == b'E' {
            if gotexp {
                return false;
            }
            gotexp = true;
        } else if c_isspace(c) {
            break;
        }
        i += 1;
    }
    while i < n && c_isspace(p[i]) {
        i += 1;
    }
    i == n && gotreal
}

/// C: esl_memtod / esl_memtof (hmmer/easel/esl_mem.c): strtod() on the
/// token, which converts its longest numeric prefix (0 if none).
fn mem_tod(p: &[u8]) -> f64 {
    let s = String::from_utf8_lossy(p);
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut end = 0;
    if end < b.len() && (b[end] == b'+' || b[end] == b'-') {
        end += 1;
    }
    let digits_start = end;
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
    }
    if end < b.len() && b[end] == b'.' {
        end += 1;
        while end < b.len() && b[end].is_ascii_digit() {
            end += 1;
        }
    }
    if end == digits_start || (end == digits_start + 1 && b.get(digits_start) == Some(&b'.')) {
        return 0.0;
    }
    if end < b.len() && (b[end] == b'e' || b[end] == b'E') {
        let mut e = end + 1;
        if e < b.len() && (b[e] == b'+' || b[e] == b'-') {
            e += 1;
        }
        if e < b.len() && b[e].is_ascii_digit() {
            while e < b.len() && b[e].is_ascii_digit() {
                e += 1;
            }
            end = e;
        }
    }
    s.get(..end).and_then(|t| t.parse().ok()).unwrap_or(0.0)
}

/// C: esl_mem_strtoi32 (hmmer/easel/esl_mem.c) with base 0: decimal, octal
/// with a leading `0`, hex with `0x`. `None` when no digit converts or the
/// value overflows.
fn mem_strtoi32(p: &[u8]) -> Option<i32> {
    let n = p.len();
    let mut i = 0;
    while i < n && c_isspace(p[i]) {
        i += 1;
    }
    let mut sign: i64 = 1;
    if i < n && p[i] == b'-' {
        sign = -1;
        i += 1;
    }
    let mut base: i64 = 10;
    let mut ndigits = 0;
    if i + 1 < n && p[i] == b'0' && p[i + 1] == b'x' {
        i += 2;
        base = 16;
    } else if i < n && p[i] == b'0' {
        i += 1;
        base = 8;
        ndigits += 1;
    }
    let mut val: i64 = 0;
    while i < n {
        let c = p[i];
        let digit = if c.is_ascii_digit() {
            i64::from(c - b'0')
        } else if c.is_ascii_uppercase() {
            10 + i64::from(c - b'A')
        } else if c.is_ascii_lowercase() {
            10 + i64::from(c - b'a')
        } else {
            break;
        };
        if digit >= base {
            break;
        }
        val = val * base + sign * digit;
        if val > i64::from(i32::MAX) || val < i64::from(i32::MIN) {
            return None;
        }
        i += 1;
        ndigits += 1;
    }
    if ndigits == 0 {
        return None;
    }
    i32::try_from(val).ok()
}

/// The text of a line for an error message (C's `%.*s`).
fn txt(p: &[u8]) -> String {
    String::from_utf8_lossy(p).into_owned()
}

// ---------------------------------------------------------------------------
// Line input.
// ---------------------------------------------------------------------------

/// C: esl_msafile_GetLine / esl_msafile_PutLine (hmmer/easel/esl_msafile.c)
/// over an in-memory buffer: lines end at `\n` or `\r\n`, the last line
/// needs no newline, and `linenumber` counts the lines read so far.
struct Lines<'a> {
    text: &'a [u8],
    pos: usize,
    linenumber: u64,
    lineoffset: usize,
}

impl<'a> Lines<'a> {
    fn new(text: &'a [u8], pos: usize, linenumber: u64) -> Self {
        Lines {
            text,
            pos,
            linenumber,
            lineoffset: pos,
        }
    }

    fn get_line(&mut self) -> Option<&'a [u8]> {
        let rest = self.text.get(self.pos..).filter(|r| !r.is_empty())?;
        self.lineoffset = self.pos;
        let line = match rest.iter().position(|&c| c == b'\n') {
            Some(i) => {
                self.pos += i + 1;
                let l = rest.get(..i).unwrap_or(&[]);
                l.strip_suffix(b"\r").unwrap_or(l)
            }
            None => {
                self.pos = self.text.len();
                rest
            }
        };
        self.linenumber += 1;
        Some(line)
    }

    fn put_line(&mut self) {
        self.pos = self.lineoffset;
        self.linenumber = self.linenumber.saturating_sub(1);
    }

    fn fail<T>(&self, msg: impl Into<String>) -> ReadResult<T> {
        Err(Fail {
            msg: msg.into(),
            line: self.linenumber,
        })
    }
}

// ---------------------------------------------------------------------------
// Input maps.
// ---------------------------------------------------------------------------

/// A format's input map (C: `afp->inmap`): ASCII character to digital code
/// (or, in text mode, to itself), [`DSQ_ILLEGAL`] or [`DSQ_IGNORED`].
struct Inmap([Dsq; 128]);

impl Inmap {
    /// C: the per-format `esl_msafile_*_SetInmap` functions.
    fn for_format(abc: Option<&Alphabet>, format: MsaFormat) -> Self {
        let mut m = [DSQ_ILLEGAL; 128];
        match abc {
            Some(a) => {
                m = a.inmap;
                // Easel's alphabets ignore no characters; this crate's
                // alphabets ignore whitespace for sequence-file input.
                for &c in b" \t\r\n" {
                    m[c as usize] = DSQ_ILLEGAL;
                }
                m[0] = a.unknown_code();
            }
            None => {
                for (c, slot) in m.iter_mut().enumerate().skip(1) {
                    *slot = if c_isgraph(c as u8) {
                        c as u8
                    } else {
                        DSQ_ILLEGAL
                    };
                }
                m[0] = b'?';
            }
        }
        let set = |m: &mut [Dsq; 128], c: u8, v: Dsq| m[c as usize] = v;
        match format {
            MsaFormat::Stockholm
            | MsaFormat::Pfam
            | MsaFormat::Clustal
            | MsaFormat::ClustalLike => {}
            MsaFormat::Afa => set(&mut m, b' ', DSQ_IGNORED),
            MsaFormat::A2m => {
                if abc.is_some() {
                    for &c in b"_*~" {
                        set(&mut m, c, DSQ_ILLEGAL);
                    }
                } else {
                    for (c, slot) in m.iter_mut().enumerate().skip(1) {
                        *slot = if (c as u8).is_ascii_alphabetic() {
                            c as u8
                        } else {
                            DSQ_ILLEGAL
                        };
                    }
                    set(&mut m, b'-', b'-');
                }
                for &c in b" \t.Oo" {
                    set(&mut m, c, DSQ_IGNORED);
                }
            }
            MsaFormat::Psiblast => {
                if abc.is_some() {
                    for &c in b"._*~" {
                        set(&mut m, c, DSQ_ILLEGAL);
                    }
                } else {
                    for (c, slot) in m.iter_mut().enumerate().skip(1) {
                        *slot = if (c as u8).is_ascii_alphabetic() {
                            c as u8
                        } else {
                            DSQ_ILLEGAL
                        };
                    }
                    set(&mut m, b'-', b'-');
                }
                set(&mut m, b'O', DSQ_ILLEGAL);
                set(&mut m, b'o', DSQ_ILLEGAL);
            }
            MsaFormat::Selex => match abc {
                Some(a) => set(&mut m, b' ', a.gap_code()),
                None => set(&mut m, b' ', b'.'),
            },
            MsaFormat::Phylip | MsaFormat::Phylips => match abc {
                Some(a) => {
                    // C's loop stops before '9': only '0'..'8' are ignored.
                    #[allow(clippy::almost_complete_range)]
                    for c in b'0'..b'9' {
                        set(&mut m, c, DSQ_IGNORED);
                    }
                    set(&mut m, b'?', a.missing_code());
                    set(&mut m, b'~', DSQ_ILLEGAL);
                    set(&mut m, b'_', DSQ_ILLEGAL);
                    set(&mut m, b' ', DSQ_IGNORED);
                    set(&mut m, b'\t', DSQ_IGNORED);
                    m[0] = a.unknown_code();
                    if matches!(a.abc_type, AlphabetType::Dna | AlphabetType::Rna) {
                        set(&mut m, b'O', a.gap_code());
                    }
                }
                None => {
                    m = [DSQ_ILLEGAL; 128];
                    for c in b'a'..=b'z' {
                        set(&mut m, c, c);
                    }
                    for c in b'A'..=b'Z' {
                        set(&mut m, c, c);
                    }
                    for c in b'0'..=b'9' {
                        set(&mut m, c, DSQ_IGNORED);
                    }
                    for &c in b"-*?." {
                        set(&mut m, c, c);
                    }
                    set(&mut m, b' ', DSQ_IGNORED);
                    set(&mut m, b'\t', DSQ_IGNORED);
                    m[0] = b'?';
                }
            },
        }
        Inmap(m)
    }

    /// C: esl_abc_dsqcat / esl_strmapcat: map `s` through the input map.
    /// Returns the number of symbols added (ignored characters add none) and
    /// whether any character was illegal (C: `eslEINVAL`).
    fn cat(&self, s: &[u8]) -> (usize, bool) {
        let mut added = 0;
        let mut invalid = false;
        for &c in s {
            let x = self.0.get(c as usize).copied().unwrap_or(DSQ_ILLEGAL);
            if x == DSQ_IGNORED {
                continue;
            }
            if x == DSQ_ILLEGAL {
                invalid = true;
            }
            added += 1;
        }
        (added, invalid)
    }

    /// Like [`Inmap::cat`], appending the kept characters of `s` to `out`.
    fn cat_text(&self, s: &[u8], out: &mut Vec<u8>) -> bool {
        let mut invalid = false;
        for &c in s {
            let x = self.0.get(c as usize).copied().unwrap_or(DSQ_ILLEGAL);
            if x == DSQ_IGNORED {
                continue;
            }
            if x == DSQ_ILLEGAL {
                invalid = true;
            }
            out.push(c);
        }
        invalid
    }
}

// ---------------------------------------------------------------------------
// Format guessing.
// ---------------------------------------------------------------------------

/// C: esl_file_Extension (hmmer/easel/easel.c): the suffix of `name` from
/// its last `.` (after the last `/`), ignoring the last `n_ignore` bytes.
fn file_extension(name: &[u8], n_ignore: usize) -> Option<&[u8]> {
    let n1 = name.len().checked_sub(n_ignore)?;
    let head = name.get(..n1)?;
    let dot = head.iter().rposition(|&c| c == b'/' || c == b'.')?;
    if head.get(dot) == Some(&b'/') {
        return None;
    }
    head.get(dot..)
}

/// C: esl_msafile_GuessFileFormat (hmmer/easel/esl_msafile.c)
///
/// Guess the alignment format of `text`, using the suffix of `filename`
/// (when reading a file) as a tie-breaker. Returns the format and, for
/// PHYLIP, the sequence name width found (0 for the default of 10), or
/// C's explanation when no format fits.
pub(crate) fn guess_file_format(
    filename: Option<&str>,
    text: &[u8],
) -> Result<(MsaFormat, usize), String> {
    let mut fmt_bysuffix = None;
    if let Some(name) = filename {
        let mut sfx = file_extension(name.as_bytes(), 0);
        if sfx == Some(b".gz") {
            sfx = file_extension(name.as_bytes(), 3);
        }
        fmt_bysuffix = match sfx {
            Some(b".sto") | Some(b".sth") | Some(b".stk") => Some(MsaFormat::Stockholm),
            Some(b".afa") | Some(b".afasta") => Some(MsaFormat::Afa),
            Some(b".pfam") => Some(MsaFormat::Pfam),
            Some(b".a2m") => Some(MsaFormat::A2m),
            Some(b".slx") | Some(b".selex") => Some(MsaFormat::Selex),
            Some(b".pb") => Some(MsaFormat::Psiblast),
            Some(b".ph") | Some(b".phy") | Some(b".phyi") => Some(MsaFormat::Phylip),
            Some(b".phys") => Some(MsaFormat::Phylips),
            _ => None,
        };
    }

    let mut lines = Lines::new(text, 0, 0);
    let first = loop {
        match lines.get_line() {
            None => return Err("can't guess alignment input format: empty file/no data".into()),
            Some(l) if is_blank(l) => continue,
            Some(l) => break l,
        }
    };

    #[derive(PartialEq)]
    enum ByLine {
        Stockholm,
        Afa,
        Clustal,
        ClustalLike,
        Phylip,
        Unknown,
    }
    let byline = if first.starts_with(b"# STOCKHOLM") {
        ByLine::Stockholm
    } else if first.starts_with(b">") {
        ByLine::Afa
    } else if first.starts_with(b"CLUSTAL") {
        ByLine::Clustal
    } else if first
        .windows(b"multiple sequence alignment".len())
        .any(|w| w == b"multiple sequence alignment")
    {
        ByLine::ClustalLike
    } else {
        let mut p = first;
        let digits = |t: &[u8]| memspn(t, b"0123456789") == t.len();
        match (memtok(&mut p, b" \t"), memtok(&mut p, b" \t")) {
            (Some(a), Some(b)) if digits(a) && digits(b) => ByLine::Phylip,
            _ => ByLine::Unknown,
        }
    };

    Ok(match byline {
        ByLine::Stockholm => match fmt_bysuffix {
            Some(MsaFormat::Pfam) => (MsaFormat::Pfam, 0),
            _ => (MsaFormat::Stockholm, 0),
        },
        ByLine::Clustal => (MsaFormat::Clustal, 0),
        ByLine::ClustalLike => (MsaFormat::ClustalLike, 0),
        ByLine::Afa => match fmt_bysuffix {
            Some(MsaFormat::A2m) => (MsaFormat::A2m, 0),
            _ => (MsaFormat::Afa, 0),
        },
        ByLine::Phylip => match fmt_bysuffix {
            Some(MsaFormat::Phylip) => (MsaFormat::Phylip, 0),
            Some(MsaFormat::Phylips) => (MsaFormat::Phylips, 0),
            _ => match phylip_check_file_format(text) {
                PhylipCheck::Ok(format, namewidth) => (format, namewidth),
                PhylipCheck::Ambiguous => {
                    return Err(
                        "can't guess format: it's consistent w/ both phylip, phylips.".into(),
                    )
                }
                PhylipCheck::Fail => {
                    return Err("format unrecognized, though it looks phylip-like".into())
                }
            },
        },
        ByLine::Unknown => {
            if fmt_bysuffix == Some(MsaFormat::Selex) {
                (MsaFormat::Selex, 0)
            } else if check_selex(text) {
                if fmt_bysuffix == Some(MsaFormat::Psiblast) {
                    (MsaFormat::Psiblast, 0)
                } else {
                    (MsaFormat::Selex, 0)
                }
            } else {
                return Err(
                    "couldn't guess alignment input format - doesn't even look like selex".into(),
                );
            }
        }
    })
}

/// C: msafile_check_selex (hmmer/easel/esl_msafile.c)
///
/// Whether the input looks like SELEX: blocks of two-field lines, each block
/// with the same number of lines and the same first name, each line's
/// second field as long as the others in its block.
fn check_selex(text: &[u8]) -> bool {
    let mut lines = Lines::new(text, 0, 0);
    let mut block_nseq = 0;
    let mut nseq = 0;
    let mut block_nres = 0;
    let mut firstname: &[u8] = &[];
    let mut blockidx = 0;
    let mut in_block = false;
    while let Some(line) = lines.get_line() {
        for giveaway in [&b"#=RF"[..], b"#=CS", b"#=SS", b"#=SA"] {
            if line.starts_with(giveaway) {
                return true;
            }
        }
        if line.starts_with(b"#") {
            continue;
        }
        if is_blank(line) {
            if block_nseq != 0 && block_nseq != nseq {
                return false;
            }
            if in_block {
                blockidx += 1;
            }
            if blockidx >= 3 {
                return true;
            }
            in_block = false;
            block_nres = 0;
            block_nseq = nseq;
            nseq = 0;
            continue;
        }
        in_block = true;
        let mut p = line;
        let Some(tok) = memtok(&mut p, b" \t") else {
            return false;
        };
        if nseq == 0 {
            if blockidx == 0 {
                firstname = tok;
            } else if tok != firstname {
                return false;
            }
        }
        let Some(tok) = memtok(&mut p, b" \t") else {
            return false;
        };
        if block_nres != 0 && tok.len() != block_nres {
            return false;
        }
        block_nres = tok.len();
        if memtok(&mut p, b" \t").is_some() {
            return false;
        }
        nseq += 1;
    }
    if in_block {
        blockidx += 1;
    }
    blockidx > 0
}

// ---------------------------------------------------------------------------
// PHYLIP format detection.
// ---------------------------------------------------------------------------

/// The residue symbols PHYLIP format detection counts
/// (C: `eslMSAFILE_PHYLIP_LEGALSYMS`; `strchr` also matches NUL).
fn phylip_legal(c: u8) -> bool {
    in_set(c, b"-ABCDEFGHIJKLMNOPQRSTUVWZYX*?.")
}

enum PhylipCheck {
    Ok(MsaFormat, usize),
    Ambiguous,
    Fail,
}

/// C: esl_msafile_phylip_CheckFileFormat (hmmer/easel/esl_msafile_phylip.c)
fn phylip_check_file_format(text: &[u8]) -> PhylipCheck {
    let interleaved = phylip_check_interleaved(text);
    if let Some((1, w1)) = interleaved {
        return PhylipCheck::Ok(MsaFormat::Phylip, w1);
    }
    let sequential = if phylip_check_sequential_known(text, 10) {
        Some(10)
    } else {
        phylip_check_sequential_unknown(text)
    };
    match (interleaved, sequential) {
        (Some(_), Some(_)) => PhylipCheck::Ambiguous,
        (Some((_, w1)), None) => PhylipCheck::Ok(MsaFormat::Phylip, w1),
        (None, Some(w2)) => PhylipCheck::Ok(MsaFormat::Phylips, w2),
        (None, None) => PhylipCheck::Fail,
    }
}

/// C: phylip_parse_header (hmmer/easel/esl_msafile_phylip.c): the
/// `<nseq> <alen>` line, then the first nonblank line after it.
fn phylip_parse_header<'a>(lines: &mut Lines<'a>) -> Option<(i32, i32, &'a [u8])> {
    let mut p = loop {
        let l = lines.get_line()?;
        if !is_blank(l) {
            break l;
        }
    };
    let tok = memtok(&mut p, b" \t").unwrap_or(&[]);
    let nseq = mem_strtoi32(tok)?;
    let tok = memtok(&mut p, b" \t")?;
    let alen = mem_strtoi32(tok)?;
    let first = loop {
        let l = lines.get_line()?;
        if !is_blank(l) {
            break l;
        }
    };
    Some((nseq, alen, first))
}

/// C: phylip_collate_colcodes (hmmer/easel/esl_msafile_phylip.c)
fn phylip_collate_colcodes(p: &[u8], colcodes: &mut [u8]) -> bool {
    let mut c = 0;
    while c < colcodes.len() && c < p.len() {
        let ch = p[c];
        let code = &mut colcodes[c];
        if phylip_legal(ch) {
            match *code {
                b'?' => *code = b'x',
                b'.' => *code = b'n',
                _ => {}
            }
        } else if ch == b' ' {
            match *code {
                b'?' => *code = b'.',
                b'x' => *code = b'n',
                _ => {}
            }
        } else if c_isgraph(ch) {
            match *code {
                b'?' | b'.' => *code = b'o',
                b'x' => *code = b'n',
                _ => {}
            }
        } else {
            return false;
        }
        c += 1;
    }
    !p.iter().skip(c).any(|&ch| phylip_legal(ch))
}

/// C: phylip_deduce_namewidth (hmmer/easel/esl_msafile_phylip.c)
fn phylip_deduce_namewidth(colcodes0: &[u8], alen: i64, nres2: i64) -> Option<usize> {
    let mut nres1 = alen - nres2;
    if nres1 <= 0 {
        return None;
    }
    let mut c = colcodes0.len() as i64 - 1;
    while nres1 > 0 && c >= 0 {
        if colcodes0.get(c as usize) == Some(&b'x') {
            nres1 -= 1;
        }
        c -= 1;
    }
    if nres1 > 0 {
        return None;
    }
    let nw_b = c + 1;
    while c >= 0 {
        if colcodes0.get(c as usize) != Some(&b'.') {
            break;
        }
        c -= 1;
    }
    let nw_a = c + 1;
    let w = if nw_a <= 10 && nw_b >= 10 { 10 } else { nw_a };
    usize::try_from(w).ok()
}

/// C: phylip_check_interleaved (hmmer/easel/esl_msafile_phylip.c):
/// `Some((nblocks, namewidth))` if the input reads as interleaved PHYLIP.
fn phylip_check_interleaved(text: &[u8]) -> Option<(usize, usize)> {
    let mut lines = Lines::new(text, 0, 0);
    let (nseq, alen, mut p) = phylip_parse_header(&mut lines)?;
    let mut have = true; // status == eslOK
    let mut nblocks = 0;
    let mut nres1: i64 = 0;
    let mut nres2: i64 = 0;
    let mut colcodes0: Vec<u8> = Vec::new();
    loop {
        let mut colcodes = vec![b'?'; p.len()];
        for _ in 0..nseq.max(0) {
            if !have {
                return None;
            }
            if !phylip_collate_colcodes(p, &mut colcodes) {
                return None;
            }
            match lines.get_line() {
                Some(l) => p = l,
                None => {
                    have = false;
                    p = &[];
                }
            }
        }
        if nblocks == 0 {
            nres1 = colcodes.iter().skip(10).filter(|&&c| c != b'.').count() as i64;
            colcodes0 = colcodes;
        } else {
            for &c in &colcodes {
                if c == b'x' {
                    nres2 += 1;
                }
                if c == b'n' {
                    return None;
                }
            }
        }
        nblocks += 1;
        if nres1 + nres2 == i64::from(alen) {
            break;
        }
        // C skips lines of tabs only here (its set is "\t").
        while have && memspn(p, b"\t") == p.len() {
            match lines.get_line() {
                Some(l) => p = l,
                None => {
                    have = false;
                    p = &[];
                }
            }
        }
        if !have {
            break;
        }
    }
    let namewidth = if nres1 + nres2 == i64::from(alen) {
        10
    } else {
        phylip_deduce_namewidth(&colcodes0, i64::from(alen), nres2)?
    };
    Some((nblocks, namewidth))
}

/// C: phylip_check_sequential_known (hmmer/easel/esl_msafile_phylip.c)
fn phylip_check_sequential_known(text: &[u8], namewidth: usize) -> bool {
    let mut lines = Lines::new(text, 0, 0);
    let Some((nseq, alen, mut p)) = phylip_parse_header(&mut lines) else {
        return false;
    };
    let mut have = true;
    for _ in 0..nseq.max(0) {
        let mut nres: i64 = 0;
        let mut line = 0;
        while nres < i64::from(alen) {
            if !have {
                return false;
            }
            let start = if line == 0 { namewidth } else { 0 };
            nres += p.iter().skip(start).filter(|&&c| phylip_legal(c)).count() as i64;
            line += 1;
            match lines.get_line() {
                Some(l) => p = l,
                None => {
                    have = false;
                    p = &[];
                }
            }
        }
        if nres != i64::from(alen) {
            return false;
        }
        while have && memspn(p, b"\t") == p.len() {
            match lines.get_line() {
                Some(l) => p = l,
                None => {
                    have = false;
                    p = &[];
                }
            }
        }
    }
    true
}

/// C: phylip_check_sequential_unknown (hmmer/easel/esl_msafile_phylip.c):
/// the name width of a sequential PHYLIP input whose width is not 10.
fn phylip_check_sequential_unknown(text: &[u8]) -> Option<usize> {
    // Pass 1: data lines per sequence.
    let mut lines = Lines::new(text, 0, 0);
    let mut nlines: i64 = 0;
    while let Some(l) = lines.get_line() {
        if !is_blank(l) {
            nlines += 1;
        }
    }
    nlines -= 1;
    let mut lines = Lines::new(text, 0, 0);
    let (nseq, alen, p) = phylip_parse_header(&mut lines)?;
    let nseq = i64::from(nseq);
    if nseq == 0 || nlines % nseq != 0 {
        return None;
    }
    let nblocks = nlines / nseq;
    let line1 = p;
    let mut rth = vec![0i64; line1.len()];
    let mut r = 0;
    for i in (0..line1.len()).rev() {
        rth[i] = if phylip_legal(line1[i]) {
            r += 1;
            r
        } else {
            0
        };
    }
    let next_nonblank = |lines: &mut Lines<'_>| -> Option<Vec<u8>> {
        loop {
            let l = lines.get_line()?;
            if !is_blank(l) {
                return Some(l.to_vec());
            }
        }
    };
    let mut b: i64 = 0;
    // C tests the name field of the line it read last, which is line 1
    // only when each sequence takes a single line.
    let mut last = line1.to_vec();
    for _ in 1..nblocks {
        let l = next_nonblank(&mut lines)?;
        b += l.iter().filter(|&&c| phylip_legal(c)).count() as i64;
        last = l;
    }
    let a = i64::from(alen) - b;
    if a > r {
        return None;
    }
    let w = rth.iter().position(|&x| x == a)?;
    if last.iter().take(w).all(|&c| c_isspace(c)) {
        return None;
    }
    for _ in 1..nseq.min(100) {
        let l = next_nonblank(&mut lines)?;
        if !l.get(w).is_some_and(|&c| phylip_legal(c)) {
            return None;
        }
        if l.iter().take(w).all(|&c| c_isspace(c)) {
            return None;
        }
        let mut len2 = l.iter().skip(w).filter(|&&c| phylip_legal(c)).count() as i64;
        for _ in 1..nblocks {
            let l = next_nonblank(&mut lines)?;
            len2 += l.iter().filter(|&&c| phylip_legal(c)).count() as i64;
        }
        if len2 != i64::from(alen) {
            return None;
        }
    }
    Some(w)
}

// ---------------------------------------------------------------------------
// Stockholm.
// ---------------------------------------------------------------------------

/// Line types of a Stockholm block (C: `eslSTOCKHOLM_LINE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StoLine {
    Sq,
    GcSscons,
    GcSacons,
    GcPpcons,
    GcRf,
    GcMm,
    GcOther,
    GrSs,
    GrSa,
    GrPp,
    GrOther,
}

/// C: ESL_STOCKHOLM_PARSEDATA plus the growing ESL_MSA
/// (hmmer/easel/esl_msafile_stockholm.c).
#[derive(Default)]
struct StoParse {
    nseq: usize,
    sqname: Vec<Vec<u8>>,
    index: HashMap<Vec<u8>, usize>,
    aseq: Vec<Vec<u8>>,
    wgt: Vec<f64>,
    haswgts: bool,
    sqacc: Vec<Option<Vec<u8>>>,
    sqdesc: Vec<Option<Vec<u8>>>,
    sslen: Vec<usize>,
    salen: Vec<usize>,
    pp: Vec<Option<Vec<u8>>>,
    gr_index: HashMap<Vec<u8>, usize>,
    ogr_len: Vec<Vec<usize>>,
    gc_index: HashMap<Vec<u8>, usize>,
    ogc_len: Vec<usize>,
    ss_cons: Option<Vec<u8>>,
    sa_cons: Option<Vec<u8>>,
    pp_cons: Option<Vec<u8>>,
    rf: Option<Vec<u8>>,
    mm: Option<Vec<u8>>,
    name: Option<Vec<u8>>,
    acc: Option<Vec<u8>>,
    desc: Option<Vec<u8>>,
    author: Option<Vec<u8>>,
    /// GA1, GA2, TC1, TC2, NC1, NC2.
    cutoff: [Option<f32>; 6],

    in_block: bool,
    nblock: usize,
    nseq_b: usize,
    alen: usize,
    alen_b: usize,
    bi: usize,
    npb: usize,
    si: usize,
    blinetype: Vec<StoLine>,
    bidx: Vec<Option<usize>>,
}

/// The length of per-sequence annotation `seqidx` in `v`, 0 if unset.
fn len_at(v: &[usize], i: usize) -> usize {
    v.get(i).copied().unwrap_or(0)
}

fn set_len(v: &mut Vec<usize>, i: usize, n: usize) {
    if v.len() <= i {
        v.resize(i + 1, 0);
    }
    if let Some(x) = v.get_mut(i) {
        *x = n;
    }
}

fn opt_len(v: &Option<Vec<u8>>) -> usize {
    v.as_ref().map_or(0, Vec::len)
}

impl StoParse {
    /// C: stockholm_get_seqidx
    fn get_seqidx(&mut self, name: &[u8]) -> usize {
        if let Some(&i) = self.index.get(name) {
            return i;
        }
        let i = self.sqname.len();
        self.index.insert(name.to_vec(), i);
        self.sqname.push(name.to_vec());
        self.aseq.push(Vec::new());
        self.wgt.push(-1.0);
        self.sqacc.push(None);
        self.sqdesc.push(None);
        self.pp.push(None);
        self.nseq += 1;
        i
    }

    fn name_is(&self, idx: usize, name: &[u8]) -> bool {
        self.sqname.get(idx).is_some_and(|n| n == name)
    }

    fn sqname_str(&self, idx: usize) -> String {
        self.sqname.get(idx).map(|n| txt(n)).unwrap_or_default()
    }

    /// Record the type (and sequence) of line `bi` of the first block.
    fn set_blinetype(&mut self, t: StoLine, idx: Option<usize>) {
        if self.blinetype.len() <= self.bi {
            self.blinetype.resize(self.bi + 1, StoLine::GcOther);
            self.bidx.resize(self.bi + 1, None);
        }
        if let Some(x) = self.blinetype.get_mut(self.bi) {
            *x = t;
        }
        if let Some(x) = self.bidx.get_mut(self.bi) {
            *x = idx;
        }
    }

    /// The type of line `bi` in earlier blocks; `None` past their end.
    fn blinetype_at_bi(&self) -> Option<StoLine> {
        if self.bi < self.npb {
            self.blinetype.get(self.bi).copied()
        } else {
            None
        }
    }
}

/// C: stockholm_parse_gf
fn sto_parse_gf(lines: &Lines<'_>, pd: &mut StoParse, line: &[u8]) -> ReadResult<()> {
    let mut p = line;
    let gf = memtok(&mut p, b" \t").unwrap_or(&[]);
    let Some(tag) = memtok(&mut p, b" \t") else {
        return lines.fail("#=GF line is missing <tag>, annotation");
    };
    if gf != b"#=GF" {
        return lines.fail("faux #=GF line?");
    }
    let cut = |pd: &mut StoParse, p: &mut &[u8], which: &str, k: usize| -> ReadResult<()> {
        match memtok(p, b" \t") {
            Some(tok) => {
                let undefined = which == "NC" && tok == b"undefined";
                if !undefined {
                    if !mem_is_real(tok) {
                        return lines.fail(format!(
                            "Expected a real number for {which}1 value on #=GF {which} line"
                        ));
                    }
                    pd.cutoff[k] = Some(mem_tod(tok) as f32);
                }
            }
            None => {
                return lines.fail(format!(
                    "No {which} threshold value found on #=GF {which} line"
                ))
            }
        }
        if let Some(tok) = memtok(p, b" \t") {
            if !mem_is_real(tok) {
                return lines.fail(format!(
                    "Expected a real number for {which}2 value on #=GF {which} line"
                ));
            }
            pd.cutoff[k + 1] = Some(mem_tod(tok) as f32);
        }
        Ok(())
    };
    match tag {
        b"ID" => {
            let Some(tok) = memtok(&mut p, b" \t") else {
                return lines.fail("No name found on #=GF ID line");
            };
            if !p.is_empty() {
                return lines
                    .fail("#=GF ID line should have only one name (no whitespace allowed)");
            }
            pd.name = Some(tok.to_vec());
        }
        b"AC" => {
            let Some(tok) = memtok(&mut p, b" \t") else {
                return lines.fail("No accession found on #=GF AC line");
            };
            if !p.is_empty() {
                return lines
                    .fail("#=GF AC line should have only one accession (no whitespace allowed)");
            }
            pd.acc = Some(tok.to_vec());
        }
        b"DE" => pd.desc = Some(p.to_vec()),
        b"AU" => pd.author = Some(p.to_vec()),
        b"GA" => cut(pd, &mut p, "GA", 0)?,
        b"TC" => cut(pd, &mut p, "TC", 2)?,
        b"NC" => cut(pd, &mut p, "NC", 4)?,
        _ => {}
    }
    Ok(())
}

/// C: stockholm_parse_gs
fn sto_parse_gs(lines: &Lines<'_>, pd: &mut StoParse, line: &[u8]) -> ReadResult<()> {
    let mut p = line;
    let gs = memtok(&mut p, b" \t").unwrap_or(&[]);
    let Some(seqname) = memtok(&mut p, b" \t") else {
        return lines.fail("#=GS line missing <seqname>, <tag>, annotation");
    };
    let Some(tag) = memtok(&mut p, b" \t") else {
        return lines.fail("#=GS line missing <tag>, annotation");
    };
    if gs != b"#=GS" {
        return lines.fail("faux #=GS line?");
    }
    let mut seqidx = pd.si;
    if seqidx == pd.nseq || !pd.name_is(seqidx, seqname) {
        seqidx = pd.get_seqidx(seqname);
    }
    match tag {
        b"WT" => {
            let Some(tok) = memtok(&mut p, b" \t") else {
                return lines.fail("no weight value found on #=GS <seqname> WT line");
            };
            if pd.wgt.get(seqidx).is_some_and(|&w| w != -1.0) {
                return lines.fail("sequence has more than one #=GS <seqname> WT line");
            }
            if !p.is_empty() {
                return lines.fail("#=GS <seqname> WT line should have only one field, the weight");
            }
            if !mem_is_real(tok) {
                return lines.fail("value on #=GS <seqname> WT line isn't a real number");
            }
            if let Some(w) = pd.wgt.get_mut(seqidx) {
                *w = mem_tod(tok);
            }
            pd.haswgts = true;
        }
        b"AC" => {
            let Some(tok) = memtok(&mut p, b" \t") else {
                return lines.fail("no accession found on #=GS <seqname> AC line");
            };
            if pd.sqacc.get(seqidx).is_some_and(Option::is_some) {
                return lines.fail("sequence has more than one #=GS <seqname> AC accession line");
            }
            if !p.is_empty() {
                return lines
                    .fail("#=GS <seqname> AC line should have only one field, the accession");
            }
            if let Some(a) = pd.sqacc.get_mut(seqidx) {
                *a = Some(tok.to_vec());
            }
        }
        b"DE" => {
            if pd.sqdesc.get(seqidx).is_some_and(Option::is_some) {
                return lines.fail("sequence has more than one #=GS <seqname> DE accession line");
            }
            if let Some(d) = pd.sqdesc.get_mut(seqidx) {
                *d = Some(p.to_vec());
            }
        }
        _ => {}
    }
    pd.si = seqidx + 1;
    Ok(())
}

/// C: stockholm_parse_gc
fn sto_parse_gc(lines: &Lines<'_>, pd: &mut StoParse, line: &[u8]) -> ReadResult<()> {
    let mut p = line;
    let gc = memtok(&mut p, b" \t").unwrap_or(&[]);
    let Some(tag) = memtok(&mut p, b" \t") else {
        return lines.fail("#=GC line missing <tag>, annotation");
    };
    let p = trim_trailing(p);
    if gc != b"#=GC" {
        return lines.fail("faux #=GC line?");
    }
    if p.is_empty() {
        return lines.fail("#=GC line missing annotation?");
    }
    let tagtype = match tag {
        b"SS_cons" => StoLine::GcSscons,
        b"SA_cons" => StoLine::GcSacons,
        b"PP_cons" => StoLine::GcPpcons,
        b"RF" => StoLine::GcRf,
        b"MM" => StoLine::GcMm,
        _ => StoLine::GcOther,
    };
    if pd.nblock > 0 {
        if pd.blinetype_at_bi() != Some(tagtype) {
            let what = match tagtype {
                StoLine::GcSscons => "#=GC SS_cons",
                StoLine::GcSacons => "#=GC SA_cons",
                StoLine::GcPpcons => "#=GC PP_cons",
                StoLine::GcRf => "#=GC RF",
                StoLine::GcMm => "#=GC MM",
                _ => "#=GC line",
            };
            return lines.fail(format!(
                "unexpected {what}; earlier block(s) in different order?"
            ));
        }
    } else {
        pd.set_blinetype(tagtype, None);
    }

    let alen = pd.alen;
    let append = |field: &mut Option<Vec<u8>>, name: &str| -> ReadResult<()> {
        if opt_len(field) != alen {
            return lines.fail(format!("more than one #=GC {name} line in block"));
        }
        field.get_or_insert_with(Vec::new).extend_from_slice(p);
        Ok(())
    };
    match tagtype {
        StoLine::GcSscons => append(&mut pd.ss_cons, "SS_cons")?,
        StoLine::GcSacons => append(&mut pd.sa_cons, "SA_cons")?,
        StoLine::GcPpcons => append(&mut pd.pp_cons, "PP_cons")?,
        StoLine::GcRf => append(&mut pd.rf, "RF")?,
        StoLine::GcMm => append(&mut pd.mm, "MM")?,
        _ => {
            let next = pd.ogc_len.len();
            let tagidx = *pd.gc_index.entry(tag.to_vec()).or_insert(next);
            if tagidx == next {
                pd.ogc_len.push(0);
            }
            if len_at(&pd.ogc_len, tagidx) != alen {
                return lines.fail(format!("more than one #=GC {} line in block", txt(tag)));
            }
            set_len(&mut pd.ogc_len, tagidx, alen + p.len());
        }
    }
    if pd.bi > 0 && p.len() != pd.alen_b {
        return lines.fail(format!(
            "unexpected # of aligned annotation in #=GC {} line",
            txt(tag)
        ));
    }
    pd.alen_b = p.len();
    pd.in_block = true;
    pd.bi += 1;
    Ok(())
}

/// C: stockholm_parse_gr
fn sto_parse_gr(lines: &Lines<'_>, pd: &mut StoParse, line: &[u8]) -> ReadResult<()> {
    let mut p = line;
    let gr = memtok(&mut p, b" \t").unwrap_or(&[]);
    let Some(name) = memtok(&mut p, b" \t") else {
        return lines.fail("#=GR line missing <seqname>, <tag>, annotation");
    };
    let Some(tag) = memtok(&mut p, b" \t") else {
        return lines.fail("#=GR line missing <tag>, annotation");
    };
    let p = trim_trailing(p);
    if gr != b"#=GR" {
        return lines.fail("faux #=GR line?");
    }
    if p.is_empty() {
        return lines.fail("#=GR line missing annotation?");
    }
    let tagtype = match tag {
        b"SS" => StoLine::GrSs,
        b"SA" => StoLine::GrSa,
        b"PP" => StoLine::GrPp,
        _ => StoLine::GrOther,
    };
    let seqidx;
    if pd.nblock == 0 {
        seqidx = if pd.si >= 1 && pd.name_is(pd.si - 1, name) {
            pd.si - 1
        } else if pd.si < pd.nseq && pd.name_is(pd.si, name) {
            pd.si
        } else {
            pd.get_seqidx(name)
        };
        pd.set_blinetype(tagtype, Some(seqidx));
    } else {
        if pd.bi >= pd.npb {
            return lines.fail(
                "more lines than expected in this alignment block; earlier blocks had fewer",
            );
        }
        if pd.blinetype_at_bi() != Some(tagtype) {
            let what = match tagtype {
                StoLine::GrSs => "#=GR <seqname> SS",
                StoLine::GrSa => "#=GR <seqname> SA",
                StoLine::GrPp => "#=GR <seqname> PP",
                _ => "#=GR line",
            };
            return lines.fail(format!(
                "unexpected {what}; earlier block(s) in different order?"
            ));
        }
        let Some(idx) = pd.bidx.get(pd.bi).copied().flatten() else {
            return lines.fail("unexpected #=GR line; earlier block(s) in different order?");
        };
        if !pd.name_is(idx, name) {
            return lines.fail(format!(
                "unexpected seqname {}; expected {} from prev blocks",
                txt(name),
                pd.sqname_str(idx)
            ));
        }
        seqidx = idx;
    }

    let alen = pd.alen;
    match tagtype {
        StoLine::GrSs | StoLine::GrSa => {
            let (v, t) = if tagtype == StoLine::GrSs {
                (&mut pd.sslen, "SS")
            } else {
                (&mut pd.salen, "SA")
            };
            if len_at(v, seqidx) != alen {
                return lines.fail(format!(
                    "more than one #=GR {} {t} line in block",
                    txt(name)
                ));
            }
            set_len(v, seqidx, alen + p.len());
        }
        StoLine::GrPp => {
            let cur = pd.pp.get(seqidx).map_or(0, opt_len);
            if cur != alen {
                return lines.fail(format!("more than one #=GR {} PP line in block", txt(name)));
            }
            if let Some(slot) = pd.pp.get_mut(seqidx) {
                slot.get_or_insert_with(Vec::new).extend_from_slice(p);
            }
        }
        _ => {
            let next = pd.ogr_len.len();
            let tagidx = *pd.gr_index.entry(tag.to_vec()).or_insert(next);
            if tagidx == next {
                pd.ogr_len.push(Vec::new());
            }
            let cur = pd.ogr_len.get(tagidx).map_or(0, |v| len_at(v, seqidx));
            if cur != alen {
                return lines.fail(format!(
                    "more than one #=GR {} {} line in block",
                    txt(name),
                    txt(tag)
                ));
            }
            if let Some(v) = pd.ogr_len.get_mut(tagidx) {
                set_len(v, seqidx, alen + p.len());
            }
        }
    }
    if pd.bi > 0 && p.len() != pd.alen_b {
        return lines.fail(format!(
            "unexpected # of aligned annotation in #=GR {} {} line",
            txt(name),
            txt(tag)
        ));
    }
    pd.alen_b = p.len();
    pd.in_block = true;
    pd.bi += 1;
    Ok(())
}

/// C: stockholm_parse_sq
fn sto_parse_sq(
    lines: &Lines<'_>,
    pd: &mut StoParse,
    inmap: &Inmap,
    line: &[u8],
) -> ReadResult<()> {
    let mut p = line;
    let Some(seqname) = memtok(&mut p, b" \t") else {
        return lines.fail("sequence line with no sequence?");
    };
    let p = trim_trailing(p);
    if p.is_empty() {
        return lines.fail("sequence line with no sequence?");
    }
    let seqidx;
    if pd.nblock == 0 {
        seqidx = if pd.si < pd.nseq && pd.name_is(pd.si, seqname) {
            pd.si
        } else {
            pd.get_seqidx(seqname)
        };
        pd.set_blinetype(StoLine::Sq, Some(seqidx));
    } else {
        if pd.bi >= pd.npb {
            return lines.fail("more lines than expected; earlier blocks had fewer");
        }
        if pd.blinetype_at_bi() != Some(StoLine::Sq) {
            return lines.fail("unexpected seq line; earlier block(s) in different order?");
        }
        let Some(idx) = pd.bidx.get(pd.bi).copied().flatten() else {
            return lines.fail("unexpected seq line; earlier block(s) in different order?");
        };
        if !pd.name_is(idx, seqname) {
            return lines.fail(format!(
                "unexpected seq name {}; expected {} from prev block order",
                txt(seqname),
                pd.sqname_str(idx)
            ));
        }
        seqidx = idx;
    }
    let sqlen = pd.aseq.get(seqidx).map_or(0, Vec::len);
    if pd.bi > 0 && sqlen == pd.alen + pd.alen_b {
        return lines.fail(format!("duplicate seq name {}", txt(seqname)));
    }
    let invalid = match pd.aseq.get_mut(seqidx) {
        Some(row) => inmap.cat_text(p, row),
        None => false,
    };
    if invalid {
        return lines.fail("invalid sequence character(s) on line");
    }
    if pd.bi > 0 && p.len() != pd.alen_b {
        return lines.fail("unexpected number of aligned residues parsed on line");
    }
    pd.alen_b = p.len();
    pd.in_block = true;
    pd.nseq_b += 1;
    pd.bi += 1;
    pd.si = seqidx + 1;
    Ok(())
}

/// C: esl_msafile_stockholm_Read (hmmer/easel/esl_msafile_stockholm.c)
///
/// Read the next Stockholm record; `Ok(None)` at a normal end of input.
fn stockholm_read(lines: &mut Lines<'_>, inmap: &Inmap) -> ReadResult<Option<Msa>> {
    let mut pd = StoParse::default();
    // Skip leading blank lines and comments; stop on the header.
    let first = loop {
        let Some(l) = lines.get_line() else {
            return Ok(None);
        };
        if is_blank(l) || (l.starts_with(b"#") && !l.starts_with(b"# STOCKHOLM")) {
            continue;
        }
        break l;
    };
    if !first.starts_with(b"# STOCKHOLM 1.") {
        return lines.fail("missing Stockholm header");
    }

    loop {
        let Some(line) = lines.get_line() else {
            return lines.fail("missing // terminator after MSA");
        };
        let skip = line
            .iter()
            .position(|&c| c != b' ' && c != b'\t')
            .unwrap_or(line.len());
        let p = line.get(skip..).unwrap_or(&[]);

        if p.is_empty() || p.starts_with(b"//") {
            if pd.in_block {
                if pd.nblock > 0 {
                    if pd.nseq_b != pd.nseq {
                        return lines.fail(
                            "number of seqs in block did not match number in earlier block(s)",
                        );
                    }
                } else if pd.nseq_b < pd.nseq {
                    return lines.fail(
                        "number of seqs in block did not match number annotated by #=GS lines",
                    );
                }
                if pd.nblock > 0 && pd.bi != pd.npb {
                    return lines.fail("unexpected number of lines in alignment block");
                }
                pd.nseq = pd.nseq_b;
                pd.alen += pd.alen_b;
                pd.in_block = false;
                pd.npb = pd.bi;
                pd.bi = 0;
                pd.si = 0;
                pd.nblock += 1;
                pd.nseq_b = 0;
                pd.alen_b = 0;
            }
            if p.starts_with(b"//") {
                break;
            }
            continue;
        }

        if p.first() == Some(&b'#') {
            if p.starts_with(b"#=GF") {
                sto_parse_gf(lines, &mut pd, p)?;
            } else if p.starts_with(b"#=GS") {
                sto_parse_gs(lines, &mut pd, p)?;
            } else if p.starts_with(b"#=GC") {
                sto_parse_gc(lines, &mut pd, p)?;
            } else if p.starts_with(b"#=GR") {
                sto_parse_gr(lines, &mut pd, p)?;
            } else if p == b"# STOCKHOLM 1.0" {
                return lines.fail("two # STOCKHOLM 1.0 headers in a row?");
            }
            // Otherwise a comment.
        } else {
            sto_parse_sq(lines, &mut pd, inmap, p)?;
        }
    }
    if pd.nblock == 0 {
        return lines.fail("no alignment data followed Stockholm header");
    }
    let nseq = pd.sqname.len();
    if pd.haswgts {
        for idx in 0..nseq {
            if pd.wgt.get(idx).is_some_and(|&w| w == -1.0) {
                return lines.fail(format!(
                    "stockholm record ended without a weight for {}",
                    pd.sqname_str(idx)
                ));
            }
        }
    }
    let alen = pd.alen;
    // Sequences named only by #=GS lines after the last block have no
    // aligned data; C leaves them unallocated.
    for idx in 0..nseq {
        if pd.aseq.get(idx).map_or(0, Vec::len) != alen {
            return lines.fail(format!(
                "sequence {} has no aligned data",
                pd.sqname_str(idx)
            ));
        }
    }

    let lossy = |v: Option<Vec<u8>>| v.map(|b| txt(&b));
    // The alignment description keeps its trailing whitespace, as in C
    // (hmmbuild prints it so; p7_hmm_SetDescription chops the model's copy).
    // Sequence descriptions only reach models, so they are chopped here.
    let chopped = |v: Option<Vec<u8>>| v.map(|b| txt(&b).trim_end().to_string());
    // A cutoff given with one value leaves its second unset
    // (p7_builder.c copies only cutset values; p7_CUTOFF_UNSET otherwise).
    let pair =
        |a: Option<f32>, b: Option<f32>| a.map(|x| [x, b.unwrap_or(crate::hmm::CUTOFF_UNSET)]);
    let [ga1, ga2, tc1, tc2, nc1, nc2] = pd.cutoff;
    Ok(Some(Msa {
        name: pd.name.map(|b| txt(&b)).unwrap_or_default(),
        acc: lossy(pd.acc),
        desc: lossy(pd.desc),
        author: lossy(pd.author),
        sqname: pd.sqname.iter().map(|n| txt(n)).collect(),
        sqacc: pd
            .sqacc
            .into_iter()
            .map(|a| a.map(|b| txt(&b)).unwrap_or_default())
            .collect(),
        sqdesc: pd
            .sqdesc
            .into_iter()
            .map(|d| chopped(d).unwrap_or_default())
            .collect(),
        weights: pd.haswgts.then_some(pd.wgt),
        aseq: pd.aseq,
        pp: pd.pp,
        nseq,
        alen,
        rf: pd.rf,
        mm: pd.mm,
        ss_cons: pd.ss_cons,
        sa_cons: pd.sa_cons,
        pp_cons: pd.pp_cons,
        cutoffs: StockholmCutoffs {
            ga: pair(ga1, ga2),
            tc: pair(tc1, tc2),
            nc: pair(nc1, nc2),
        },
    }))
}

// ---------------------------------------------------------------------------
// Aligned FASTA, A2M, Clustal, PSI-BLAST, SELEX: validation passes.
// ---------------------------------------------------------------------------

/// C: esl_msafile_afa_Read (hmmer/easel/esl_msafile_afa.c), checking only.
/// `Ok(false)` at a normal end of input.
fn afa_check(lines: &mut Lines<'_>, inmap: &Inmap) -> ReadResult<bool> {
    let mut p = loop {
        let Some(l) = lines.get_line() else {
            return Ok(false);
        };
        if !is_blank(l) {
            break l;
        }
    };
    let skip_space =
        |l: &[u8]| -> usize { l.iter().position(|&c| !c_isspace(c)).unwrap_or(l.len()) };
    p = p.get(skip_space(p)..).unwrap_or(&[]);
    if p.first() != Some(&b'>') {
        return lines.fail("expected aligned FASTA name/desc line starting with >");
    }
    let mut alen = 0;
    loop {
        if p.len() <= 1 || p.first() != Some(&b'>') {
            return lines.fail("expected aligned FASTA name/desc line starting with >");
        }
        let mut q = p.get(1..).unwrap_or(&[]);
        let Some(name) = memtok(&mut q, b" \t") else {
            return lines.fail("no name found for aligned FASTA record");
        };
        let mut this_alen = 0;
        let mut more = false;
        while let Some(l) = lines.get_line() {
            let l = l.get(skip_space(l)..).unwrap_or(&[]);
            if l.is_empty() {
                continue;
            }
            if l.first() == Some(&b'>') {
                p = l;
                more = true;
                break;
            }
            let (n, invalid) = inmap.cat(l);
            if invalid {
                return lines.fail("one or more invalid sequence characters");
            }
            this_alen += n;
        }
        if this_alen == 0 {
            return lines.fail(format!("sequence {} has alen {this_alen}", txt(name)));
        }
        if alen != 0 && alen != this_alen {
            return lines.fail(format!(
                "sequence {} has alen {this_alen}; expected {alen}",
                txt(name)
            ));
        }
        alen = this_alen;
        if !more {
            return Ok(true);
        }
    }
}

/// C: esl_msafile_a2m_Read (hmmer/easel/esl_msafile_a2m.c), checking only.
fn a2m_check(lines: &mut Lines<'_>, inmap: &Inmap) -> ReadResult<bool> {
    let mut p = loop {
        let Some(l) = lines.get_line() else {
            return Ok(false);
        };
        if !is_blank(l) {
            break l;
        }
    };
    let skip_space =
        |l: &[u8]| -> usize { l.iter().position(|&c| !c_isspace(c)).unwrap_or(l.len()) };
    p = p.get(skip_space(p)..).unwrap_or(&[]);
    if p.first() != Some(&b'>') {
        return lines.fail("expected A2M name/desc line starting with >");
    }
    let mut nseq = 0;
    let mut ncons = 0usize;
    loop {
        let mut q = p.get(1..).unwrap_or(&[]);
        if memtok(&mut q, b" \t").is_none() {
            return lines.fail("no name found for A2M record");
        }
        let mut this_ncons = 0usize;
        let mut more = false;
        while let Some(l) = lines.get_line() {
            let l = l.get(skip_space(l)..).unwrap_or(&[]);
            if l.is_empty() {
                continue;
            }
            if l.first() == Some(&b'>') {
                p = l;
                more = true;
                break;
            }
            for &c in l {
                if c == b'O' {
                    continue;
                } else if c.is_ascii_uppercase() || c == b'-' {
                    this_ncons += 1;
                }
                if ncons != 0 && this_ncons > ncons {
                    return lines
                        .fail("unexpected # of consensus residues, didn't match previous seq(s)");
                }
            }
            let (_, invalid) = inmap.cat(l);
            if invalid {
                return lines.fail("one or more invalid sequence characters");
            }
        }
        if nseq == 0 {
            ncons = this_ncons;
        } else if this_ncons != ncons {
            return lines.fail("unexpected # of consensus residues, didn't match previous seq(s). (Do you have an O residue?)");
        }
        nseq += 1;
        if !more {
            return Ok(true);
        }
    }
}

/// The name and sequence fields of a Clustal or PSI-BLAST alignment line
/// (C: the `name_start`/`seq_start` scans). `psiblast` takes the sequence to
/// the line's last non-space character; Clustal stops at the first space.
fn block_line_fields(p: &[u8], psiblast: bool) -> Option<(usize, usize, usize, usize)> {
    let n = p.len();
    let mut pos = 0;
    while pos < n && c_isspace(p[pos]) {
        pos += 1;
    }
    let name_start = pos;
    pos += 1;
    while pos < n && !c_isspace(p[pos]) {
        pos += 1;
    }
    let name_len = pos.min(n).saturating_sub(name_start);
    pos += 1;
    while pos < n && c_isspace(p[pos]) {
        pos += 1;
    }
    let seq_start = pos;
    if pos >= n {
        return None;
    }
    let seq_len = if psiblast {
        let mut end = n - 1;
        while end > 0 && c_isspace(p[end]) {
            end -= 1;
        }
        (end + 1).saturating_sub(seq_start)
    } else {
        pos += 1;
        while pos < n && !c_isspace(p[pos]) {
            pos += 1;
        }
        pos - seq_start
    };
    Some((name_start, name_len, seq_start, seq_len))
}

/// C: esl_msafile_clustal_Read (hmmer/easel/esl_msafile_clustal.c),
/// checking only.
fn clustal_check(lines: &mut Lines<'_>, inmap: &Inmap, like: bool) -> ReadResult<bool> {
    let first = loop {
        let Some(l) = lines.get_line() else {
            return Ok(false);
        };
        if !is_blank(l) {
            break l;
        }
    };
    let mut p = first;
    let Some(tok) = memtok(&mut p, b" \t") else {
        return lines.fail("missing CLUSTAL header");
    };
    if !like && !tok.starts_with(b"CLUSTAL") {
        return lines.fail("missing CLUSTAL header");
    }
    if !p.windows(b"alignment".len()).any(|w| w == b"alignment") {
        return lines.fail("missing CLUSTAL header");
    }
    let mut line = loop {
        let Some(l) = lines.get_line() else {
            return lines.fail("no alignment data following header");
        };
        if !is_blank(l) {
            break l;
        }
    };
    let mut names: Vec<Vec<u8>> = Vec::new();
    let mut nblocks = 0;
    let mut nseq = 0;
    loop {
        let mut idx = 0;
        let mut block_start = 0;
        let mut block_len = 0;
        loop {
            let Some((ns, nl, ss, sl)) = block_line_fields(line, false) else {
                return lines.fail("invalid alignment line");
            };
            if idx == 0 {
                block_start = ss;
                block_len = sl;
            } else {
                if ss != block_start {
                    return lines.fail("sequence start is misaligned");
                }
                if sl != block_len {
                    return lines.fail("sequence end is misaligned");
                }
            }
            let name = line.get(ns..ns + nl).unwrap_or(&[]);
            if nblocks == 0 {
                names.push(name.to_vec());
                nseq += 1;
            } else {
                let expected = names.get(idx).map(|n| txt(n)).unwrap_or_default();
                if names.get(idx).map(Vec::as_slice) != Some(name) {
                    return lines.fail(format!(
                        "expected sequence {expected} on this line, but saw {}",
                        txt(name)
                    ));
                }
            }
            let (added, invalid) = inmap.cat(line.get(ss..ss + sl).unwrap_or(&[]));
            if invalid {
                return lines.fail("one or more invalid sequence characters");
            }
            if added != sl {
                return lines.fail("unexpected number of seq characters");
            }
            let Some(l) = lines.get_line() else {
                return lines.fail("alignment block did not end with consensus line");
            };
            line = l;
            idx += 1;
            if memspn(line, b" .:*") >= line.len() {
                break;
            }
        }
        if idx != nseq {
            return lines.fail("last block didn't contain same # of seqs as earlier blocks");
        }
        let mut more = false;
        while let Some(l) = lines.get_line() {
            if !is_blank(l) {
                line = l;
                more = true;
                break;
            }
        }
        nblocks += 1;
        if !more {
            return Ok(true);
        }
    }
}

/// C: esl_msafile_psiblast_Read (hmmer/easel/esl_msafile_psiblast.c),
/// checking only.
fn psiblast_check(lines: &mut Lines<'_>, inmap: &Inmap) -> ReadResult<bool> {
    let mut line = loop {
        let Some(l) = lines.get_line() else {
            return Ok(false);
        };
        if !is_blank(l) {
            break l;
        }
    };
    let mut names: Vec<Vec<u8>> = Vec::new();
    let mut rf: Vec<u8> = Vec::new();
    let mut alen = 0;
    let mut nblocks = 0;
    let mut nseq = 0;
    loop {
        let mut idx = 0;
        let mut block_start = 0;
        let mut block_len = 0;
        let mut more;
        loop {
            let Some((ns, nl, ss, sl)) = block_line_fields(line, true) else {
                return lines.fail("invalid alignment line");
            };
            if idx == 0 {
                block_start = ss;
                block_len = sl;
            } else {
                if ss != block_start {
                    return lines.fail("sequence start is misaligned");
                }
                if sl != block_len {
                    return lines.fail("sequence end is misaligned");
                }
            }
            if idx == 0 {
                rf.truncate(alen);
                rf.resize(alen + sl, b'-');
            }
            for pos in 0..sl {
                let c = line.get(ss + pos).copied().unwrap_or(0);
                if c == b'-' {
                    continue;
                }
                let slot = rf.get_mut(alen + pos);
                if c.is_ascii_uppercase() {
                    if slot.as_deref() == Some(&b'.') {
                        return lines.fail(format!(
                            "unexpected upper case residue (#{} on line)",
                            pos + 1
                        ));
                    }
                    if let Some(s) = slot {
                        *s = b'x';
                    }
                } else if c.is_ascii_lowercase() {
                    if slot.as_deref() == Some(&b'x') {
                        return lines.fail(format!(
                            "unexpected lower case residue (#{} on line)",
                            pos + 1
                        ));
                    }
                    if let Some(s) = slot {
                        *s = b'.';
                    }
                }
            }
            let name = line.get(ns..ns + nl).unwrap_or(&[]);
            if nblocks == 0 {
                names.push(name.to_vec());
            } else if names.get(idx).map(Vec::as_slice) != Some(name) {
                let expected = names.get(idx).map(|n| txt(n)).unwrap_or_default();
                return lines.fail(format!(
                    "expected sequence {expected} on this line, but saw {}",
                    txt(name)
                ));
            }
            let (added, invalid) = inmap.cat(line.get(ss..ss + sl).unwrap_or(&[]));
            if invalid {
                return lines.fail("one or more invalid sequence characters");
            }
            if added != sl {
                return lines.fail("unexpected number of seq characters");
            }
            idx += 1;
            match lines.get_line() {
                Some(l) => {
                    line = l;
                    more = true;
                }
                None => {
                    more = false;
                }
            }
            if !more || is_blank(line) {
                break;
            }
        }
        if nblocks == 0 {
            nseq = idx;
        } else if idx != nseq {
            return lines.fail("last block didn't contain same # of seqs as earlier blocks");
        }
        alen += block_len;
        nblocks += 1;
        more = false;
        while let Some(l) = lines.get_line() {
            if !is_blank(l) {
                line = l;
                more = true;
                break;
            }
        }
        if !more {
            return Ok(true);
        }
    }
}

/// One line of a SELEX block (C: a row of `ESL_SELEX_BLOCK`).
struct SelexRow<'a> {
    line: &'a [u8],
    linenum: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SelexType {
    Sq,
    Rf,
    Mm,
    Cs,
    Ss,
    Sa,
}

fn selex_type(line: &[u8]) -> SelexType {
    if line.starts_with(b"#=RF") {
        SelexType::Rf
    } else if line.starts_with(b"#=MM") {
        SelexType::Mm
    } else if line.starts_with(b"#=CS") {
        SelexType::Cs
    } else if line.starts_with(b"#=SS") {
        SelexType::Ss
    } else if line.starts_with(b"#=SA") {
        SelexType::Sa
    } else {
        SelexType::Sq
    }
}

/// C: esl_msafile_selex_Read (hmmer/easel/esl_msafile_selex.c), checking
/// only. Errors in a block are reported at the offending block line
/// (C: selex_ErrorInBlock).
fn selex_check(lines: &mut Lines<'_>, inmap: &Inmap, digital: bool) -> ReadResult<bool> {
    let is_comment = |l: &[u8]| l.starts_with(b"#") && !l.starts_with(b"#=");
    let at = |row: &SelexRow<'_>, msg: String| -> ReadResult<bool> {
        Err(Fail {
            msg,
            line: row.linenum,
        })
    };
    let mut ltypes: Vec<SelexType> = Vec::new();
    let mut names: Vec<Vec<u8>> = Vec::new();
    let mut nblocks = 0;
    loop {
        // C: selex_read_block
        let first = loop {
            let Some(l) = lines.get_line() else {
                return Ok(nblocks > 0);
            };
            if !is_blank(l) && !is_comment(l) {
                break l;
            }
        };
        let mut block = vec![SelexRow {
            line: first,
            linenum: lines.linenumber,
        }];
        loop {
            let next = loop {
                match lines.get_line() {
                    Some(l) if is_comment(l) => continue,
                    other => break other,
                }
            };
            match next {
                Some(l) if !is_blank(l) => block.push(SelexRow {
                    line: l,
                    linenum: lines.linenumber,
                }),
                _ => break,
            }
        }
        if nblocks > 0 && block.len() != ltypes.len() {
            return lines.fail(format!(
                "expected {} lines in block, saw {}",
                ltypes.len(),
                block.len()
            ));
        }

        if nblocks == 0 {
            // C: selex_first_block
            let (mut nrf, mut ncs, mut nss, mut nsa, mut nseq) = (0, 0, 0, 0, 0);
            for row in &block {
                let t = selex_type(row.line);
                match t {
                    SelexType::Rf => nrf += 1,
                    SelexType::Mm => {}
                    SelexType::Cs => ncs += 1,
                    SelexType::Ss => nss += 1,
                    SelexType::Sa => nsa += 1,
                    SelexType::Sq => {
                        nseq += 1;
                        nss = 0;
                        nsa = 0;
                    }
                }
                ltypes.push(t);
                let msg = if nss > 0 && nseq == 0 {
                    "#=SS must follow a sequence"
                } else if nsa > 0 && nseq == 0 {
                    "#=SA must follow a sequence"
                } else if nrf > 1 {
                    "Too many #=RF lines for block"
                } else if ncs > 1 {
                    "Too many #=CS lines for block"
                } else if nss > 1 {
                    "Too many #=SS lines for seq"
                } else if nsa > 1 {
                    "Too many #=SA lines for seq"
                } else {
                    continue;
                };
                return at(row, msg.to_string());
            }
            for (row, t) in block.iter().zip(&ltypes) {
                let mut p = row.line;
                let tok = memtok(&mut p, b" \t").unwrap_or(&[]);
                if *t == SelexType::Sq {
                    names.push(tok.to_vec());
                }
            }
        } else {
            // C: selex_other_block
            for (row, t) in block.iter().zip(&ltypes) {
                let actual = selex_type(row.line);
                if actual != *t {
                    let msg = match actual {
                        SelexType::Rf => "#=RF line isn't in expected order in block",
                        SelexType::Mm => "#=MM line isn't in expected order in block",
                        SelexType::Cs => "#=CS line isn't in expected order in block",
                        SelexType::Ss => "#=SS line isn't in expected order in block",
                        SelexType::Sa => "#=SA line isn't in expected order in block",
                        SelexType::Sq => "sequence line isn't in expected order in block",
                    };
                    return at(row, msg.to_string());
                }
            }
            let mut seqi = 0;
            for (row, t) in block.iter().zip(&ltypes) {
                let mut p = row.line;
                let tok = memtok(&mut p, b" \t").unwrap_or(&[]);
                if *t == SelexType::Sq {
                    if names.get(seqi).map(Vec::as_slice) != Some(tok) {
                        let expected = names.get(seqi).map(|n| txt(n)).unwrap_or_default();
                        return at(
                            row,
                            format!("expected sequence {expected} at this line of block"),
                        );
                    }
                    seqi += 1;
                }
            }
        }

        // C: selex_append_block, residue checks only.
        for (row, t) in block.iter().zip(&ltypes) {
            if *t != SelexType::Sq {
                continue;
            }
            let mut p = row.line;
            memtok(&mut p, b" \t");
            if p.is_empty() {
                continue;
            }
            let lpos = row.line.len() - p.len();
            let Some(rpos) = row.line.iter().rposition(|&c| !c_isspace(c)) else {
                continue;
            };
            if rpos < lpos {
                continue;
            }
            let (_, invalid) = inmap.cat(row.line.get(lpos..=rpos).unwrap_or(&[]));
            if invalid {
                let msg = if digital {
                    "illegal residue(s) in sequence line"
                } else {
                    "illegal residue(s) in input line"
                };
                return at(row, msg.to_string());
            }
        }
        nblocks += 1;
    }
}

// ---------------------------------------------------------------------------
// PHYLIP.
// ---------------------------------------------------------------------------

/// C: phylip_rectify_input_name (hmmer/easel/esl_msafile_phylip.c): the
/// name field without flanking spaces, inner spaces made `_`.
fn phylip_rectify_input_name(p: &[u8]) -> Option<Vec<u8>> {
    let n = p.len();
    let mut endpos = n.saturating_sub(1);
    while endpos > 0 && p.get(endpos) == Some(&b' ') {
        endpos -= 1;
    }
    let mut pos = 0;
    while pos <= endpos && p.get(pos) == Some(&b' ') {
        pos += 1;
    }
    let mut name = Vec::new();
    while pos <= endpos {
        let Some(&c) = p.get(pos) else { break };
        if !c_isgraph(c) && c != b' ' {
            return None;
        }
        name.push(if c == b' ' { b'_' } else { c });
        pos += 1;
    }
    Some(name)
}

/// Append a PHYLIP sequence field through the input map, writing the
/// symbols C's digital map gives them a different meaning: `?` (missing
/// data) as `~`, and for nucleic acids `O` as a gap.
fn phylip_cat(inmap: &Inmap, abc: Option<&Alphabet>, s: &[u8], out: &mut Vec<u8>) -> bool {
    let start = out.len();
    let invalid = inmap.cat_text(s, out);
    if let Some(a) = abc {
        let nucleic = matches!(a.abc_type, AlphabetType::Dna | AlphabetType::Rna);
        for c in out.iter_mut().skip(start) {
            if *c == b'?' {
                *c = b'~';
            } else if *c == b'O' && nucleic {
                *c = b'-';
            }
        }
    }
    invalid
}

/// C: esl_msafile_phylip_Read and phylip_{interleaved,sequential}_Read
/// (hmmer/easel/esl_msafile_phylip.c)
fn phylip_read(
    lines: &mut Lines<'_>,
    inmap: &Inmap,
    abc: Option<&Alphabet>,
    sequential: bool,
    namewidth: usize,
) -> ReadResult<Option<Msa>> {
    let namewidth = if namewidth == 0 { 10 } else { namewidth };
    let mut p = loop {
        let Some(l) = lines.get_line() else {
            return Ok(None);
        };
        if !is_blank(l) {
            break l;
        }
    };
    let tok = memtok(&mut p, b" \t").unwrap_or(&[]);
    let Some(nseq) = mem_strtoi32(tok) else {
        return lines
            .fail("first PHYLIP line should be <nseq> <alen>: first field isn't an integer");
    };
    let Some(tok) = memtok(&mut p, b" \t") else {
        return lines.fail("first PHYLIP line should be <nseq> <alen>: only one field found");
    };
    let Some(alen_stated) = mem_strtoi32(tok) else {
        return lines
            .fail("first PHYLIP line should be <nseq> <alen>: second field isn't an integer");
    };
    let alen_stated = i64::from(alen_stated);
    if nseq <= 0 {
        // C allocates an MSA of <nseq> rows; it cannot hold none.
        return lines
            .fail("first PHYLIP line should be <nseq> <alen>: first field isn't an integer");
    }
    let nseq = usize::try_from(nseq).unwrap_or(0);
    let mut p = loop {
        let Some(l) = lines.get_line() else {
            return lines.fail("no alignment data following PHYLIP header");
        };
        if !is_blank(l) {
            break l;
        }
    };
    // Bounded by the input: no more rows than lines can be filled.
    let mut sqname: Vec<Vec<u8>> = Vec::new();
    let mut aseq: Vec<Vec<u8>> = Vec::new();
    let mut alen: i64 = 0;

    let take_name = |p: &mut &[u8], sqname: &mut Vec<Vec<u8>>| -> Result<(), &'static str> {
        if p.len() < namewidth {
            return Err("PHYLIP line too short to find sequence name");
        }
        let name = phylip_rectify_input_name(p.get(..namewidth).unwrap_or(&[]))
            .ok_or("invalid character(s) in sequence name")?;
        sqname.push(name);
        *p = p.get(namewidth..).unwrap_or(&[]);
        Ok(())
    };

    let mut have; // status == eslOK after the last get_line
    if !sequential {
        let mut nblocks = 0;
        loop {
            let mut idx = 0;
            let mut block_alen: i64 = 0;
            loop {
                if nblocks == 0 {
                    if let Err(m) = take_name(&mut p, &mut sqname) {
                        return lines.fail(m);
                    }
                    aseq.push(Vec::new());
                }
                let Some(row) = aseq.get_mut(idx) else {
                    return lines.fail(format!(
                        "unexpected number of sequences in block (saw {}, expected {nseq})",
                        idx + 1
                    ));
                };
                let before = row.len();
                if phylip_cat(inmap, abc, p, row) {
                    return lines.fail("one or more invalid sequence characters");
                }
                let added = (row.len() - before) as i64;
                if idx == 0 {
                    block_alen = added;
                } else if added != block_alen {
                    return lines.fail(
                        "number of residues on line differs from previous seqs in alignment block",
                    );
                }
                idx += 1;
                match lines.get_line() {
                    Some(l) => {
                        p = l;
                        have = true;
                    }
                    None => {
                        p = &[];
                        have = false;
                    }
                }
                if !(have && idx < nseq && !is_blank(p)) {
                    break;
                }
            }
            if idx != nseq {
                return lines.fail(format!(
                    "unexpected number of sequences in block (saw {idx}, expected {nseq})"
                ));
            }
            nblocks += 1;
            alen += block_alen;
            while have && is_blank(p) {
                match lines.get_line() {
                    Some(l) => p = l,
                    None => {
                        p = &[];
                        have = false;
                    }
                }
            }
            if !(have && alen < alen_stated) {
                break;
            }
        }
        if have {
            lines.put_line();
        } else if alen != alen_stated {
            return lines.fail(format!(
                "alignment length disagrees with header: header said {alen_stated}, parsed {alen}"
            ));
        }
    } else {
        have = true;
        for idx in 0..nseq {
            alen = 0;
            have = true;
            aseq.push(Vec::new());
            while have && alen < alen_stated {
                if alen == 0 {
                    if let Err(m) = take_name(&mut p, &mut sqname) {
                        return lines.fail(m);
                    }
                }
                let Some(row) = aseq.get_mut(idx) else {
                    return lines.fail("one or more invalid sequence characters");
                };
                if phylip_cat(inmap, abc, p, row) {
                    return lines.fail("one or more invalid sequence characters");
                }
                alen = row.len() as i64;
                match lines.get_line() {
                    Some(l) => p = l,
                    None => {
                        p = &[];
                        have = false;
                    }
                }
            }
            while have && is_blank(p) {
                match lines.get_line() {
                    Some(l) => p = l,
                    None => {
                        p = &[];
                        have = false;
                    }
                }
            }
            if !have {
                if idx + 1 < nseq {
                    return lines.fail(format!(
                        "premature end of file: header said to expect {nseq} sequences"
                    ));
                }
            } else if alen != alen_stated {
                return lines.fail(format!(
                    "aligned length of sequence disagrees with header: header says {alen_stated}, parsed {alen}"
                ));
            }
        }
        if have {
            lines.put_line();
        }
    }

    // C keeps each row as parsed; rows of unequal length (a sequential file
    // ending early) cannot be aligned.
    let width = aseq.first().map_or(0, Vec::len);
    if sqname.len() != nseq || aseq.iter().any(|r| r.len() != width) {
        return lines.fail(format!(
            "alignment length disagrees with header: header said {alen_stated}, parsed {alen}"
        ));
    }
    let n = sqname.len();
    Ok(Some(Msa {
        name: String::new(),
        acc: None,
        desc: None,
        author: None,
        sqname: sqname.iter().map(|s| txt(s)).collect(),
        sqacc: vec![String::new(); n],
        sqdesc: vec![String::new(); n],
        weights: None,
        aseq,
        pp: vec![None; n],
        nseq: n,
        alen: width,
        rf: None,
        mm: None,
        ss_cons: None,
        sa_cons: None,
        pp_cons: None,
        cutoffs: StockholmCutoffs::default(),
    }))
}

// ---------------------------------------------------------------------------
// The open alignment file.
// ---------------------------------------------------------------------------

/// An open alignment file (C: `ESL_MSAFILE`), read one alignment at a time.
///
/// ```no_run
/// use hmmer_pure_rs::msa::MsaFile;
/// // Guess the format and the alphabet, as hmmbuild does.
/// let mut afp = MsaFile::open("globins4.sto".as_ref(), None, None)?;
/// while let Some(msa) = afp.read()? {
///     println!("{} sequences, {} columns", msa.nseq, msa.alen);
/// }
/// # Ok::<(), hmmer_pure_rs::errors::HmmerError>(())
/// ```
pub struct MsaFile {
    text: Vec<u8>,
    stockholm: Option<StockholmReader>,
    text_offset: usize,
    file: Option<String>,
    format: MsaFormat,
    namewidth: usize,
    abc: Alphabet,
    inmap: Inmap,
    pos: usize,
    linenumber: u64,
    last_start: usize,
}

enum AlignmentInput {
    Plain(BufReader<File>),
    Gzip(BufReader<MultiGzDecoder<File>>),
    Stdin(BufReader<Stdin>),
}

impl AlignmentInput {
    fn reader(&mut self) -> &mut dyn BufRead {
        match self {
            Self::Plain(reader) => reader,
            Self::Gzip(reader) => reader,
            Self::Stdin(reader) => reader,
        }
    }

    fn rewind(self) -> io::Result<Self> {
        match self {
            Self::Plain(mut reader) => {
                reader.rewind()?;
                Ok(Self::Plain(reader))
            }
            Self::Gzip(reader) => {
                let mut file = reader.into_inner().into_inner();
                file.rewind()?;
                Ok(Self::Gzip(BufReader::new(MultiGzDecoder::new(file))))
            }
            Self::Stdin(_) => Err(io::Error::other("cannot rewind standard input")),
        }
    }
}

struct StockholmReader {
    input: AlignmentInput,
    prefix: Cursor<Vec<u8>>,
}

impl StockholmReader {
    fn read_record(&mut self, text: &mut Vec<u8>) -> io::Result<()> {
        let mut reader = self.prefix.by_ref().chain(self.input.reader());
        read_stockholm_record(&mut reader, text)?;
        if self.prefix.position() == self.prefix.get_ref().len() as u64 {
            self.prefix = Cursor::default();
        }
        Ok(())
    }
}

impl std::fmt::Debug for MsaFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MsaFile")
            .field("file", &self.file)
            .field("format", &self.format)
            .field("alphabet", &self.abc.abc_type)
            .field("line", &self.linenumber)
            .finish()
    }
}

impl MsaFile {
    /// C: esl_msafile_Open (hmmer/easel/esl_msafile.c)
    ///
    /// Open the alignment file `path` (`-` reads stdin). With `format`
    /// `None` the format is guessed (C: `eslMSAFILE_UNKNOWN`); with
    /// `alphabet` `None` the alphabet is guessed from the residues. Failures
    /// are [`HmmerError::MsaFile`] errors of kind
    /// [`MsaFileErrorKind::NotFound`], [`MsaFileErrorKind::NoFormat`] or
    /// [`MsaFileErrorKind::NoAlphabet`]. Stockholm and Pfam inputs are buffered
    /// one alignment at a time after format and alphabet detection, including
    /// pipes and files ending in `.gz`.
    pub fn open(
        path: &Path,
        format: Option<MsaFormat>,
        alphabet: Option<AlphabetType>,
    ) -> HmmerResult<MsaFile> {
        if path == Path::new("-") {
            let input = AlignmentInput::Stdin(BufReader::new(io::stdin()));
            return Self::from_input(input, false, None, format, alphabet);
        }
        let name = path.display().to_string();
        let file = File::open(path).map_err(|_| file_open_error(&name, format))?;
        let seekable = file.metadata().is_ok_and(|metadata| metadata.is_file());
        let input = if name.ends_with(".gz") {
            AlignmentInput::Gzip(BufReader::new(MultiGzDecoder::new(file)))
        } else {
            AlignmentInput::Plain(BufReader::new(file))
        };
        Self::from_input(input, seekable, Some(&name), format, alphabet)
    }

    fn from_input(
        mut input: AlignmentInput,
        seekable: bool,
        name: Option<&str>,
        format: Option<MsaFormat>,
        alphabet: Option<AlphabetType>,
    ) -> HmmerResult<Self> {
        let mut prefix = Vec::new();
        let probed = match format {
            Some(MsaFormat::Stockholm | MsaFormat::Pfam) => format,
            Some(_) => None,
            None => probe_stockholm_format(input.reader(), name, &mut prefix)?,
        };
        if let Some(format) = probed {
            let alphabet = match alphabet {
                Some(alphabet) => alphabet,
                // Alphabet detection may reach EOF for ambiguous inputs.
                // Replay regular files by seeking to avoid keeping all that
                // text resident.
                None if seekable => {
                    let alphabet = probe_stockholm_alphabet(input.reader(), |_| {})?
                        .ok_or_else(|| alphabet_open_error(name, format))?;
                    input = input.rewind()?;
                    prefix = Vec::new();
                    alphabet
                }
                None => probe_stockholm_alphabet(input.reader(), |line| {
                    prefix.extend_from_slice(line);
                })?
                .ok_or_else(|| alphabet_open_error(name, format))?,
            };
            let mut afp = Self::from_bytes(Vec::new(), name, Some(format), Some(alphabet))?;
            afp.stockholm = Some(StockholmReader {
                input,
                prefix: Cursor::new(prefix),
            });
            return Ok(afp);
        }
        input.reader().read_to_end(&mut prefix).map_err(|error| {
            name.map_or(HmmerError::Io(error), |name| {
                file_open_error(name, format).into()
            })
        })?;
        Self::from_bytes(prefix, name, format, alphabet)
    }

    pub(crate) fn from_stockholm_reader(
        mut reader: BufReader<File>,
        name: &str,
        format: MsaFormat,
        alphabet: Option<AlphabetType>,
    ) -> HmmerResult<Self> {
        let alphabet = match alphabet {
            Some(alphabet) => alphabet,
            None => guess_stockholm_alphabet(&mut reader)?
                .ok_or_else(|| alphabet_open_error(Some(name), format))?,
        };
        let mut afp = Self::from_bytes(Vec::new(), Some(name), Some(format), Some(alphabet))?;
        afp.stockholm = Some(StockholmReader {
            input: AlignmentInput::Plain(reader),
            prefix: Cursor::default(),
        });
        Ok(afp)
    }

    /// C: esl_msafile_OpenMem / esl_msafile_OpenBuffer
    /// (hmmer/easel/esl_msafile.c)
    ///
    /// Open alignment text held in memory. `file` names the file it came
    /// from (its suffix helps guess the format, and errors name it); `None`
    /// reports it as an input stream. As [`MsaFile::open`] otherwise.
    pub fn from_bytes(
        text: Vec<u8>,
        file: Option<&str>,
        format: Option<MsaFormat>,
        alphabet: Option<AlphabetType>,
    ) -> HmmerResult<MsaFile> {
        let open_error = |kind, message: String, format| MsaFileError {
            kind,
            message,
            file: file.map(str::to_string),
            format,
            line: 0,
            offset: 0,
        };
        let (format, namewidth) = match format {
            Some(f) => (f, 0),
            None => guess_file_format(file, &text)
                .map_err(|m| open_error(MsaFileErrorKind::NoFormat, m, None))?,
        };
        let abc_type = match alphabet {
            Some(t) => t,
            None => {
                let nw = if namewidth == 0 { 10 } else { namewidth };
                super::guess_alignment_file_alphabet_namewidth(&text, format, nw)
                    .ok_or_else(|| alphabet_open_error(file, format))?
            }
        };
        let abc = Alphabet::new(abc_type)?;
        let inmap = Inmap::for_format(Some(&abc), format);
        Ok(MsaFile {
            text,
            stockholm: None,
            text_offset: 0,
            file: file.map(str::to_string),
            format,
            namewidth,
            abc,
            inmap,
            pos: 0,
            linenumber: 0,
            last_start: 0,
        })
    }

    /// The alignment format, as given or guessed.
    pub fn format(&self) -> MsaFormat {
        self.format
    }

    /// The alphabet, as given or guessed.
    pub fn alphabet(&self) -> &Alphabet {
        &self.abc
    }

    /// The file name as given, or `None` for a stream.
    pub fn file_name(&self) -> Option<&str> {
        self.file.as_deref()
    }

    /// The input text of the alignment the last [`MsaFile::read`] returned,
    /// including any blank and comment lines before it.
    pub fn last_record_text(&self) -> &[u8] {
        let start = self.last_start.saturating_sub(self.text_offset);
        let end = self.pos - self.text_offset;
        self.text.get(start..end).unwrap_or(&[])
    }

    /// An error of `kind` at the current input position.
    fn error(&self, kind: MsaFileErrorKind, message: String, line: u64) -> HmmerError {
        MsaFileError {
            kind,
            message,
            file: self.file.clone(),
            format: Some(self.format),
            line,
            offset: self.pos as u64,
        }
        .into()
    }

    /// An `eslEOF` failure for a caller that requires an alignment where
    /// [`MsaFile::read`] found none (C: esl_msafile_ReadFailure with
    /// `eslEOF`, "Alignment input appears empty?").
    pub fn empty_error(&self) -> HmmerError {
        self.error(MsaFileErrorKind::Empty, String::new(), self.linenumber)
    }

    /// C: esl_msafile_Read (hmmer/easel/esl_msafile.c)
    ///
    /// Read the next alignment; `Ok(None)` at the end of the input. A
    /// malformed alignment is an [`HmmerError::MsaFile`] error of kind
    /// [`MsaFileErrorKind::Format`] with C's message and line. Formats that
    /// hold one alignment per file return `None` on the second read.
    /// Alignments read from formats without names have an empty name.
    pub fn read(&mut self) -> HmmerResult<Option<Msa>> {
        // After a parse error, the unread lines are still buffered.
        if self.pos == self.text_offset + self.text.len() {
            if let Some(reader) = self.stockholm.as_mut() {
                self.text.clear();
                self.text_offset = self.pos;
                reader.read_record(&mut self.text)?;
            }
        }
        let start = self.pos;
        let mut lines = Lines::new(&self.text, self.pos - self.text_offset, self.linenumber);
        let outcome: ReadResult<Option<Msa>> = match self.format {
            MsaFormat::Stockholm | MsaFormat::Pfam => stockholm_read(&mut lines, &self.inmap),
            MsaFormat::Phylip | MsaFormat::Phylips => phylip_read(
                &mut lines,
                &self.inmap,
                Some(&self.abc),
                self.format == MsaFormat::Phylips,
                self.namewidth,
            ),
            single => {
                let found = match single {
                    MsaFormat::Afa => afa_check(&mut lines, &self.inmap),
                    MsaFormat::A2m => a2m_check(&mut lines, &self.inmap),
                    MsaFormat::Clustal => clustal_check(&mut lines, &self.inmap, false),
                    MsaFormat::ClustalLike => clustal_check(&mut lines, &self.inmap, true),
                    MsaFormat::Psiblast => psiblast_check(&mut lines, &self.inmap),
                    _ => selex_check(&mut lines, &self.inmap, true),
                };
                match found {
                    Ok(false) => Ok(None),
                    Ok(true) => {
                        let record = self
                            .text
                            .get(start - self.text_offset..lines.pos)
                            .unwrap_or(&[]);
                        let record = String::from_utf8_lossy(record);
                        let parsed = match single {
                            MsaFormat::Afa => super::parse_afa_alignment(&record, String::new()),
                            MsaFormat::A2m => super::parse_a2m_alignment(&record, String::new()),
                            MsaFormat::Clustal => {
                                super::parse_clustal_alignment(&record, String::new(), false)
                            }
                            MsaFormat::ClustalLike => {
                                super::parse_clustal_alignment(&record, String::new(), true)
                            }
                            MsaFormat::Psiblast => {
                                super::parse_psiblast_alignment(&record, String::new())
                            }
                            _ => {
                                super::parse_selex_alignment(&record, String::new()).and_then(|m| {
                                    m.ok_or_else(|| {
                                        HmmerError::Format("no SELEX alignment block".into())
                                    })
                                })
                            }
                        };
                        match parsed {
                            Ok(msa) => Ok(Some(msa)),
                            Err(e) => Err(Fail {
                                msg: match e {
                                    HmmerError::Format(m) => m,
                                    other => other.to_string(),
                                },
                                line: lines.linenumber,
                            }),
                        }
                    }
                    Err(f) => Err(f),
                }
            }
        };
        match outcome {
            Ok(Some(msa)) => {
                self.last_start = start;
                self.pos = self.text_offset + lines.pos;
                self.linenumber = lines.linenumber;
                Ok(Some(msa))
            }
            Ok(None) => {
                self.pos = self.text_offset + lines.pos;
                self.last_start = self.pos;
                self.linenumber = lines.linenumber;
                Ok(None)
            }
            Err(f) => {
                self.pos = self.text_offset + lines.pos;
                self.linenumber = lines.linenumber;
                Err(self.error(MsaFileErrorKind::Format, f.msg, f.line))
            }
        }
    }
}

fn probe_stockholm_format(
    reader: &mut dyn BufRead,
    name: Option<&str>,
    prefix: &mut Vec<u8>,
) -> io::Result<Option<MsaFormat>> {
    loop {
        let start = prefix.len();
        if reader.read_until(b'\n', prefix)? == 0 {
            return Ok(None);
        }
        let line = &prefix[start..];
        let line = line.strip_suffix(b"\n").unwrap_or(line);
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if is_blank(line) {
            continue;
        }
        return Ok(if line.starts_with(b"# STOCKHOLM") {
            guess_file_format(name, line).ok().map(|(format, _)| format)
        } else {
            None
        });
    }
}

pub(crate) fn guess_stockholm_alphabet(
    reader: &mut BufReader<File>,
) -> std::io::Result<Option<AlphabetType>> {
    let alphabet = probe_stockholm_alphabet(reader, |_| {})?;
    reader.rewind()?;
    Ok(alphabet)
}

fn probe_stockholm_alphabet(
    reader: &mut dyn BufRead,
    mut remember: impl FnMut(&[u8]),
) -> io::Result<Option<AlphabetType>> {
    let mut line = Vec::new();
    let mut guess = super::AlignmentAlphabetGuess::default();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            return Ok(guess.alphabet());
        }
        remember(&line);
        if let Some(alphabet) = guess.add(super::stockholm_alphabet_residues(&line)) {
            return Ok(Some(alphabet));
        }
    }
}

fn file_open_error(name: &str, format: Option<MsaFormat>) -> MsaFileError {
    MsaFileError {
        kind: MsaFileErrorKind::NotFound,
        message: format!("couldn't open {name} for reading"),
        file: Some(name.to_string()),
        format,
        line: 0,
        offset: 0,
    }
}

fn read_stockholm_record(reader: &mut impl BufRead, text: &mut Vec<u8>) -> std::io::Result<()> {
    loop {
        let start = text.len();
        if reader.read_until(b'\n', text)? == 0 {
            return Ok(());
        }
        let line = &text[start..];
        let prefix = line.iter().position(|&b| !matches!(b, b' ' | b'\t'));
        if prefix.is_some_and(|i| line[i..].starts_with(b"//")) {
            return Ok(());
        }
    }
}

fn alphabet_open_error(file: Option<&str>, format: MsaFormat) -> MsaFileError {
    MsaFileError {
        kind: MsaFileErrorKind::NoAlphabet,
        message: "couldn't guess alphabet (maybe try --dna/--rna/--amino if available)".to_string(),
        file: file.map(str::to_string),
        format: Some(format),
        line: 0,
        offset: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stockholm_file_reads_one_record_and_preserves_input_positions() {
        use std::io::Write;
        let first = b"# STOCKHOLM 1.0\n#=GF ID first\ns ACGTACGTACGTACGT\n//\n";
        let second = b"\n# comment\n# STOCKHOLM 1.0\n#=GF ID second\ns CAGTCAGTCAGTCAGT\n //\n";
        let incomplete = b"\n# STOCKHOLM 1.0\ns ACGTACGTACGTACGT\n";
        let text = [first.as_slice(), second, incomplete].concat();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&text).unwrap();
        let name = file.path().display().to_string();
        let mut buffered = MsaFile::from_bytes(text, Some(&name), None, None).unwrap();
        let mut streamed = MsaFile::open(file.path(), None, None).unwrap();
        assert_eq!(buffered.alphabet().abc_type, streamed.alphabet().abc_type);
        for expected in [first.as_slice(), second] {
            assert_eq!(
                buffered.read().unwrap().unwrap().name,
                streamed.read().unwrap().unwrap().name
            );
            assert_eq!(streamed.last_record_text(), expected);
            assert_eq!(streamed.text.len(), expected.len());
        }
        let buffered_error = buffered.read().unwrap_err().to_string();
        let streamed_error = streamed.read().unwrap_err().to_string();
        assert_eq!(streamed_error, buffered_error);
        assert_eq!(streamed.pos, buffered.pos);
    }

    #[test]
    fn gzipped_stockholm_streams_across_members_and_recovers_after_a_parse_error() {
        use flate2::{write::GzEncoder, Compression};
        use std::io::Write;

        let valid = b"# STOCKHOLM 1.0\n#=GF ID second\ns CAGTCAGTCAGTCAGT\n//\n";
        let first = b"# STOCKHOLM 1.0\ns ACGTACGTACGTACGT\nx A.C\n//\n";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.sto.gz");
        let mut file = File::create(&path).unwrap();
        for member in [first.as_slice(), valid] {
            let mut encoder = GzEncoder::new(&mut file, Compression::fast());
            encoder.write_all(member).unwrap();
            encoder.finish().unwrap();
        }
        let name = path.to_str().unwrap();
        let mut buffered =
            MsaFile::from_bytes([first.as_slice(), valid].concat(), Some(name), None, None)
                .unwrap();
        let mut streamed = MsaFile::open(&path, None, None).unwrap();
        assert_eq!(streamed.format(), MsaFormat::Stockholm);
        assert_eq!(streamed.alphabet().abc_type, buffered.alphabet().abc_type);
        loop {
            match buffered.read() {
                Err(error) => {
                    assert_eq!(streamed.read().unwrap_err().to_string(), error.to_string());
                    assert_eq!(streamed.pos, buffered.pos);
                }
                Ok(Some(msa)) => {
                    assert_eq!(msa.name, "second");
                    assert_eq!(streamed.read().unwrap().unwrap().name, msa.name);
                    assert_eq!(streamed.last_record_text(), valid);
                    assert_eq!(streamed.text.len(), valid.len());
                }
                Ok(None) => break,
            }
        }
        assert!(streamed.read().unwrap().is_none());
    }

    fn read_err(text: &str, format: Option<MsaFormat>) -> MsaFileError {
        let mut afp = match MsaFile::from_bytes(
            text.as_bytes().to_vec(),
            Some("t"),
            format,
            Some(AlphabetType::Amino),
        ) {
            Ok(a) => a,
            Err(HmmerError::MsaFile(e)) => return *e,
            Err(e) => panic!("{e}"),
        };
        loop {
            match afp.read() {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("no error"),
                Err(HmmerError::MsaFile(e)) => return *e,
                Err(e) => panic!("{e}"),
            }
        }
    }

    #[test]
    fn stockholm_errors_carry_c_messages_and_lines() {
        let e = read_err("# STOCKHOLM 1.0\na ACDE\nb ACD\n//\n", None);
        assert_eq!(
            e.message,
            "unexpected number of aligned residues parsed on line"
        );
        assert_eq!(e.line, 3);
        assert_eq!(e.exit_status(), 7);
        let e = read_err("# STOCKHOLM 1.0\na ACDE\na ACDE\n//\n", None);
        assert_eq!(e.message, "duplicate seq name a");
        let e = read_err("# STOCKHOLM 1.0\na AC1E\n//\n", None);
        assert_eq!(e.message, "invalid sequence character(s) on line");
        assert_eq!(e.line, 2);
        let e = read_err("# STOCKHOLM 1.0\na ACDE\n", None);
        assert_eq!(e.message, "missing // terminator after MSA");
        assert_eq!(
            e.report(),
            "Alignment input parse error:\n   missing // terminator after MSA\n   while reading Stockholm file t\n   at or near line 2\n"
        );
    }

    #[test]
    fn format_guessing_follows_easel() {
        assert_eq!(
            guess_file_format(None, b"\n# STOCKHOLM 1.0\n").map(|f| f.0),
            Ok(MsaFormat::Stockholm)
        );
        assert_eq!(
            guess_file_format(Some("x.pfam"), b"# STOCKHOLM 1.0\n").map(|f| f.0),
            Ok(MsaFormat::Pfam)
        );
        assert_eq!(
            guess_file_format(None, b">a\nAC\n").map(|f| f.0),
            Ok(MsaFormat::Afa)
        );
        assert_eq!(
            guess_file_format(Some("x.a2m"), b">a\nAC\n").map(|f| f.0),
            Ok(MsaFormat::A2m)
        );
        assert_eq!(
            guess_file_format(None, b"CLUSTAL W\n").map(|f| f.0),
            Ok(MsaFormat::Clustal)
        );
        assert_eq!(
            guess_file_format(None, b"seq1 ACDE\nseq2 ACDE\n").map(|f| f.0),
            Ok(MsaFormat::Selex)
        );
        assert_eq!(
            guess_file_format(None, b""),
            Err("can't guess alignment input format: empty file/no data".to_string())
        );
        assert_eq!(
            guess_file_format(None, b"a ACDE\nb AC\n"),
            Err("couldn't guess alignment input format - doesn't even look like selex".to_string())
        );
    }

    #[test]
    fn helpers_match_c() {
        assert!(mem_is_real(b"25.0;"));
        assert!(!mem_is_real(b"abc"));
        assert_eq!(mem_tod(b"25.5;"), 25.5);
        assert_eq!(mem_strtoi32(b"010"), Some(8));
        assert_eq!(mem_strtoi32(b"x"), None);
        let mut p: &[u8] = b"  ab  cd ";
        assert_eq!(memtok(&mut p, b" \t"), Some(&b"ab"[..]));
        assert_eq!(p, b"cd ");
    }
}
