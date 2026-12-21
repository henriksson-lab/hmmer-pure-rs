//! Reading sequence files the way Easel's `esl_sqio` and `esl_sqio_ascii`
//! modules do: open a file (guessing its format when it is not given), read
//! one sequence at a time, and report each failure with C's message and the
//! line Easel reports it on.
//!
//! The parsers follow `esl_sqio_ascii.c` routine by routine (`loadbuf`,
//! `seebuf`, `addbuf`, `header_fasta`, `header_embl`, `header_genbank`,
//! `end_*`), so the same input is accepted or rejected for the same reason
//! at the same line. Alignment formats are read through
//! [`crate::msa::MsaFile`], one aligned sequence at a time, as Easel hands
//! them to its `esl_msafile` module.

use super::Sequence;
use crate::alphabet::{Alphabet, AlphabetType, Dsq, DSQ_IGNORED, DSQ_ILLEGAL, DSQ_SENTINEL};
use crate::errors::{HmmerError, HmmerResult};
use crate::msa::{Msa, MsaFile, MsaFormat};
use std::io::{BufReader, Read};
use std::path::Path;

/// C: eslDSQ_EOL, a newline in a format whose records track lines.
const DSQ_EOL: Dsq = 252;
/// C: eslDSQ_EOD, the character that ends a record's sequence data.
const DSQ_EOD: Dsq = 251;
/// The size of one read from the input (C: eslREADBUFSIZE, 4096).
const READBUFSIZE: usize = 65536;

/// A sequence file format: Easel's unaligned formats plus the alignment
/// formats, which are read one aligned sequence at a time (C: the
/// `eslSQFILE_*` and `eslMSAFILE_*` codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SequenceFormat {
    /// FASTA.
    Fasta,
    /// EMBL DNA sequence records (read by the UniProt parser).
    Embl,
    /// GenBank DNA sequence records.
    GenBank,
    /// DDBJ (read by the GenBank parser).
    Ddbj,
    /// UniProt/Swiss-Prot (read by the EMBL parser).
    UniProt,
    /// An NCBI BLAST database. The crate cannot read these: opening one
    /// fails as a missing file, as Easel's does when the database is absent.
    Ncbi,
    /// FASTA with each record ended by `//` (the hmmpgmd query stream).
    Daemon,
    /// The hmmpgmd database format: a `#` header line, then FASTA.
    Hmmpgmd,
    /// HMMER's pressed FM-index. Not a sequence file: opening one as a
    /// sequence file fails as misformatted, as in Easel.
    FmIndex,
    /// An alignment format, read one aligned sequence at a time.
    Alignment(MsaFormat),
}

impl SequenceFormat {
    /// C: esl_sqio_EncodeFormat (hmmer/easel/esl_sqio.c)
    ///
    /// Parse a format name case-insensitively: `fasta`, `embl`, `genbank`,
    /// `ddbj`, `uniprot`, `ncbi`, `daemon`, `hmmpgmd`, `fmindex`, or an
    /// alignment format name (`stockholm`, `pfam`, `a2m`, `psiblast`,
    /// `selex`, `afa`, `clustal`, `clustallike`, `phylip`, `phylips`).
    /// Returns `None` for other names.
    pub fn from_name(name: &str) -> Option<Self> {
        let n = name.to_ascii_lowercase();
        Some(match n.as_str() {
            "fasta" => Self::Fasta,
            "embl" => Self::Embl,
            "genbank" => Self::GenBank,
            "ddbj" => Self::Ddbj,
            "uniprot" => Self::UniProt,
            "ncbi" => Self::Ncbi,
            "daemon" => Self::Daemon,
            "hmmpgmd" => Self::Hmmpgmd,
            "fmindex" => Self::FmIndex,
            _ => return MsaFormat::from_name(name).map(Self::Alignment),
        })
    }

    /// C: esl_sqio_DecodeFormat (hmmer/easel/esl_sqio.c)
    ///
    /// The format's name in messages, e.g. `"FASTA"` or `"aligned FASTA"`.
    pub fn description(self) -> &'static str {
        match self {
            Self::Fasta => "FASTA",
            Self::Embl => "EMBL",
            Self::GenBank => "GenBank",
            Self::Ddbj => "DDBJ",
            Self::UniProt => "UniProt",
            Self::Ncbi => "NCBI",
            Self::Daemon => "daemon",
            Self::Hmmpgmd => "hmmpgmd",
            Self::FmIndex => "fmindex",
            Self::Alignment(f) => f.description(),
        }
    }

    /// C: esl_sqio_IsAlignment (hmmer/easel/esl_sqio.c). Whether this is an
    /// alignment format.
    pub fn is_alignment(self) -> bool {
        matches!(self, Self::Alignment(_))
    }

    /// The alignment format, for an alignment format.
    pub fn msa_format(self) -> Option<MsaFormat> {
        match self {
            Self::Alignment(f) => Some(f),
            _ => None,
        }
    }
}

/// What kind of failure a [`SeqFileError`] reports. Each kind has its own
/// Easel status code (see [`SeqFileError::exit_status`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeqFileErrorKind {
    /// The file could not be opened (`eslENOTFOUND` from `esl_sqfile_Open`).
    NotFound,
    /// The file is empty or its format could not be determined
    /// (`eslEFORMAT` from `esl_sqfile_Open`).
    BadFormat,
    /// The file ended where opening it needed more (`eslEOF` from
    /// `esl_sqfile_Open`, an hmmpgmd file with no header line).
    Truncated,
    /// A record is malformed (`eslEFORMAT` from a read).
    Parse,
    /// No alphabet was given and none could be guessed (`eslENOALPHABET`).
    NoAlphabet,
    /// Guessing the alphabet found no sequence (`eslENODATA`).
    NoData,
}

/// A failure to open or read a sequence file, carrying what Easel reports:
/// the message `esl_sqfile_GetErrorBuf` returns (which begins with
/// `"Line N: "` for most parse errors), the file name as given (`-` for
/// stdin) and the line.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SeqFileError {
    /// The kind of failure.
    pub kind: SeqFileErrorKind,
    /// Easel's message, e.g. `"Line 2: illegal character 1"`.
    pub message: String,
    /// The file name as given; `-` for standard input or an unnamed stream.
    pub file: String,
    /// The format being read, once it is known.
    pub format: Option<SequenceFormat>,
    /// The line Easel's reader was on (C: `linenumber`); `-1` when unknown.
    pub line: i64,
    /// The message as bytes, when it holds a byte that is not UTF-8 (C
    /// prints the offending byte as is).
    raw_message: Option<Vec<u8>>,
}

impl SeqFileError {
    /// C: none (Rust-only). An error of `kind` for `file`.
    fn new(kind: SeqFileErrorKind, message: String, file: &str) -> Self {
        SeqFileError {
            kind,
            message,
            file: file.to_string(),
            format: None,
            line: 0,
            raw_message: None,
        }
    }

    /// Easel's status code for this failure: 6 (`eslENOTFOUND`), 7
    /// (`eslEFORMAT`), 3 (`eslEOF`), 26 (`eslENOALPHABET`) or 20
    /// (`eslENODATA`). The programs print it in some messages.
    pub fn exit_status(&self) -> i32 {
        match self.kind {
            SeqFileErrorKind::NotFound => 6,
            SeqFileErrorKind::BadFormat | SeqFileErrorKind::Parse => 7,
            SeqFileErrorKind::Truncated => 3,
            SeqFileErrorKind::NoAlphabet => 26,
            SeqFileErrorKind::NoData => 20,
        }
    }

    /// The message exactly as C prints it, byte for byte (C:
    /// `esl_sqfile_GetErrorBuf`).
    pub fn message_bytes(&self) -> &[u8] {
        self.raw_message
            .as_deref()
            .unwrap_or(self.message.as_bytes())
    }

    /// The read failure as the HMMER programs report it, without the
    /// trailing newline they add: `"Parse failed (sequence file F):\nMSG\n"`.
    pub fn report(&self) -> String {
        format!(
            "Parse failed (sequence file {}):\n{}\n",
            self.file, self.message
        )
    }
}

impl std::fmt::Display for SeqFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            SeqFileErrorKind::NotFound => {
                write!(f, "Failed to open sequence file {} for reading", self.file)
            }
            SeqFileErrorKind::BadFormat | SeqFileErrorKind::Truncated => write!(
                f,
                "Sequence file {} is empty or misformatted: {}",
                self.file, self.message
            ),
            _ => write!(f, "{} (sequence file {})", self.message, self.file),
        }
    }
}

impl std::error::Error for SeqFileError {}

impl From<SeqFileError> for HmmerError {
    fn from(e: SeqFileError) -> Self {
        HmmerError::SeqFile(Box::new(e))
    }
}

/// C: none (Rust-only).
///
/// A parse failure inside a reader: the errbuf text (as bytes, since C may
/// print a raw byte) and the status.
struct Fail {
    kind: SeqFileErrorKind,
    msg: Vec<u8>,
}

/// C: ESL_FAIL(eslEFORMAT, errbuf, ...) (hmmer/easel/easel.h)
fn fail<T>(msg: impl Into<Vec<u8>>) -> Result<T, Fail> {
    Err(Fail {
        kind: SeqFileErrorKind::Parse,
        msg: msg.into(),
    })
}

/// C: none (Rust-only).
///
/// Outcome of the low-level reads that C reports with a status code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum St {
    Ok,
    Eof,
    Eod,
}

/// C: isspace() in the C locale.
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// C: none (Rust-only).
///
/// The C string in `buf`: everything before the first NUL.
fn cstr(buf: &[u8]) -> &[u8] {
    match buf.iter().position(|&c| c == 0) {
        Some(i) => buf.get(..i).unwrap_or(&[]),
        None => buf,
    }
}

/// C: none (Rust-only).
///
/// `buf + off` as a C string (empty past the end).
fn cstr_at(buf: &[u8], off: usize) -> &[u8] {
    cstr(buf.get(off..).unwrap_or(&[]))
}

/// C: esl_str_IsBlank (hmmer/easel/easel.c)
fn is_blank(buf: &[u8]) -> bool {
    cstr(buf).iter().all(|&c| c_isspace(c))
}

/// C: esl_strtok (hmmer/easel/easel.c): skip leading delimiters, then the
/// token runs to the next delimiter (a newline is part of the token unless
/// it is a delimiter). `None` when no token is left.
fn strtok<'a>(s: &'a [u8], delim: &[u8]) -> Option<&'a [u8]> {
    let start = s.iter().position(|c| !delim.contains(c))?;
    let rest = s.get(start..)?;
    let end = rest
        .iter()
        .position(|c| delim.contains(c))
        .unwrap_or(rest.len());
    rest.get(..end)
}

/// C: esl_strchop (hmmer/easel/easel.c): drop trailing whitespace.
fn strchop(s: &[u8]) -> &[u8] {
    let mut n = s.len();
    while n > 0 && s.get(n - 1).is_some_and(|&c| c_isspace(c)) {
        n -= 1;
    }
    s.get(..n).unwrap_or(&[])
}

/// C: esl_sq_AppendDesc (hmmer/easel/esl_sq.c): join with one space.
fn append_desc(desc: &mut Vec<u8>, s: &[u8]) {
    if !desc.is_empty() {
        desc.push(b' ');
    }
    desc.extend_from_slice(s);
}

/// C: none (Rust-only). Bytes as text, for the `Sequence` fields.
fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// C: the "Line %" PRId64 ": " prefix of the esl_sqio_ascii.c messages
///
/// `"Line N: "`, as Easel's messages start.
fn line_prefix(linenumber: i64) -> Vec<u8> {
    format!("Line {linenumber}: ").into_bytes()
}

/// C: none (Rust-only).
///
/// C's `%c` in an error message: the byte as is, and a NUL ends the
/// message (vsnprintf writes it as the string terminator).
fn push_c(msg: &mut Vec<u8>, c: u8) -> bool {
    if c == 0 {
        return false;
    }
    msg.push(c);
    true
}

/// C: none (Rust-only).
///
/// Which parser a format uses (C: config_embl, config_genbank,
/// config_fasta, config_daemon).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Parser {
    Embl,
    GenBank,
    Fasta,
    Daemon,
}

/// C: the `afp`, `msa` and `idx` fields of ESL_SQASCII_DATA (hmmer/easel/esl_sqio_ascii.h)
///
/// The alignment a sequence file in an alignment format is read through.
struct MsaSource {
    /// The file's text, until an alphabet is set and the [`MsaFile`] exists.
    text: Option<Vec<u8>>,
    stockholm: Option<BufReader<std::fs::File>>,
    /// The format, when it was given rather than guessed.
    given: Option<MsaFormat>,
    format: MsaFormat,
    namewidth: usize,
    afp: Option<MsaFile>,
    msa: Option<Msa>,
    idx: usize,
}

/// Sequence file reader: a port of Easel's `ESL_SQFILE` for the ASCII
/// formats (`esl_sqio_ascii.c`).
///
/// Open a file with [`SeqFile::open`] (text mode, as `esl_sqfile_Open`) or
/// [`SeqFile::open_digital`] (`esl_sqfile_OpenDigital`), or wrap any reader
/// with [`SeqFile::new`]. Failures are [`HmmerError::SeqFile`] errors
/// carrying Easel's message and line.
pub struct SeqFile<R: Read> {
    src: R,
    /// File name as given; `-` for stdin and unnamed streams.
    filename: String,
    /// Whether the name is a real file name (its suffix can tell the format).
    named: bool,
    /// stdin or gzip: C cannot reread these, so cannot try alignment formats.
    stream: bool,
    /// The format asserted before opening, or determined by opening.
    format: Option<SequenceFormat>,
    opened: bool,
    reading_started: bool,
    abc: Option<Alphabet>,
    parser: Parser,
    inmap: [Dsq; 128],
    // C: mem, mpos, mn, is_recording
    mem: Vec<u8>,
    mpos: usize,
    recording: i8,
    // C: buf, nc, bpos, is_linebased (the line-based buf is `line`; the
    // chunk-based buf is `mem[bstart..bstart+nc]`)
    linebased: bool,
    line: Vec<u8>,
    bstart: usize,
    nc: usize,
    bpos: usize,
    linenumber: i64,
    eof_is_ok: bool,
    window_reads: bool,
    msa: Option<MsaSource>,
    /// Scratch for name, accession and description bytes.
    name: Vec<u8>,
    acc: Vec<u8>,
    desc: Vec<u8>,
}

impl<R: Read> std::fmt::Debug for SeqFile<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SeqFile")
            .field("file", &self.filename)
            .field("format", &self.format)
            .field("line", &self.linenumber)
            .finish()
    }
}

impl<'a> SeqFile<&'a [u8]> {
    /// Read sequences from text in memory, digitized with `abc`. The format
    /// is guessed on the first read as for a file without a name: FASTA,
    /// EMBL/UniProt or GenBank from the first nonblank line, otherwise an
    /// alignment format.
    ///
    /// ```
    /// use hmmer_pure_rs::{sequence::SeqFile, Alphabet, Sequence};
    /// let abc = Alphabet::amino();
    /// let mut file = SeqFile::from_bytes(b">s1\nACDEF\n>s2\nGHIK\n", abc);
    /// let mut seq = Sequence::new();
    /// let mut names = Vec::new();
    /// while file.read(&mut seq)? {
    ///     names.push(seq.name.clone());
    /// }
    /// assert_eq!(names, ["s1", "s2"]);
    /// # Ok::<(), hmmer_pure_rs::errors::HmmerError>(())
    /// ```
    pub fn from_bytes(bytes: &'a [u8], abc: Alphabet) -> Self {
        Self::new(bytes, abc)
    }
}

impl SeqFile<Box<dyn Read>> {
    /// C: esl_sqfile_Open (hmmer/easel/esl_sqio.c), esl_sqascii_Open
    /// (hmmer/easel/esl_sqio_ascii.c)
    ///
    /// Open the sequence file `path` in text mode; `-` reads standard input
    /// and a name ending in `.gz` is decompressed. With `format` `None` the
    /// format is guessed: `.fa` means FASTA and `.gb` GenBank; otherwise
    /// the first nonblank line tells FASTA (`>`), EMBL (`ID   `) or GenBank
    /// (`LOCUS   `); otherwise the file is opened as an alignment, guessing
    /// its format (not for stdin or `.gz`, which cannot be reread).
    ///
    /// Before reading, set the alphabet with [`SeqFile::set_digital`],
    /// optionally after [`SeqFile::guess_alphabet`].
    ///
    /// Failures are [`HmmerError::SeqFile`] errors of kind
    /// [`SeqFileErrorKind::NotFound`] (the file cannot be opened),
    /// [`SeqFileErrorKind::BadFormat`] (empty, or the format cannot be
    /// determined, or the first record cannot start) or
    /// [`SeqFileErrorKind::Truncated`].
    pub fn open(path: &Path, format: Option<SequenceFormat>) -> HmmerResult<Self> {
        let name = path.display().to_string();
        let mut stream = false;
        let src: Box<dyn Read> = if path == Path::new("-") {
            stream = true;
            Box::new(std::io::stdin())
        } else if format == Some(SequenceFormat::Ncbi) {
            return Err(SeqFileError::new(
                SeqFileErrorKind::NotFound,
                format!("no NCBI BLAST database {name}"),
                &name,
            )
            .into());
        } else if format.is_some_and(SequenceFormat::is_alignment) && !path.is_file() {
            // C hands an alignment format straight to esl_msafile_Open,
            // whose failure is reported as an unrecognized format.
            return Err(SeqFileError::new(
                SeqFileErrorKind::BadFormat,
                format!("couldn't open {name} as an alignment"),
                &name,
            )
            .into());
        } else {
            let file = std::fs::File::open(path).map_err(|_| {
                SeqFileError::new(
                    SeqFileErrorKind::NotFound,
                    format!("couldn't open {name} for reading"),
                    &name,
                )
            })?;
            if name.len() > 3 && name.ends_with(".gz") {
                stream = true;
                Box::new(flate2::read::MultiGzDecoder::new(file))
            } else {
                Box::new(file)
            }
        };
        let named = path != Path::new("-");
        let mut sqf = SeqFile::with_source(src, None, name, named, stream);
        sqf.format = format;
        sqf.do_open((named && !stream).then_some(path))?;
        Ok(sqf)
    }

    /// C: esl_sqfile_OpenDigital (hmmer/easel/esl_sqio.c)
    ///
    /// [`SeqFile::open`], then [`SeqFile::set_digital`] with `abc`.
    pub fn open_digital(
        path: &Path,
        format: Option<SequenceFormat>,
        abc: &Alphabet,
    ) -> HmmerResult<Self> {
        let mut sqf = Self::open(path, format)?;
        sqf.set_digital(abc)?;
        Ok(sqf)
    }
}

impl<R: Read> SeqFile<R> {
    /// Wrap a `Read` source as a sequence file digitized with `abc`. The
    /// file is opened on the first [`Self::read`]: the format is guessed as
    /// for a file without a name (FASTA, EMBL/UniProt or GenBank from the
    /// first nonblank line, otherwise an alignment format) unless asserted
    /// with [`Self::with_format`]. Errors name the file `-`.
    pub fn new(reader: R, abc: Alphabet) -> Self {
        SeqFile::with_source(reader, Some(abc), "-".to_string(), false, false)
    }

    /// C: the default initializations of esl_sqascii_Open (hmmer/easel/esl_sqio_ascii.c)
    fn with_source(
        src: R,
        abc: Option<Alphabet>,
        filename: String,
        named: bool,
        stream: bool,
    ) -> Self {
        SeqFile {
            src,
            filename,
            named,
            stream,
            format: None,
            opened: false,
            reading_started: false,
            abc,
            parser: Parser::Fasta,
            inmap: [DSQ_ILLEGAL; 128],
            mem: Vec::new(),
            mpos: 0,
            recording: 0,
            linebased: false,
            line: Vec::new(),
            bstart: 0,
            nc: 0,
            bpos: 0,
            linenumber: 1,
            eof_is_ok: false,
            window_reads: false,
            msa: None,
            name: Vec::new(),
            acc: Vec::new(),
            desc: Vec::new(),
        }
    }

    /// Require FASTA input instead of guessing the format.
    ///
    /// Equivalent to [`Self::with_format`] with [`SequenceFormat::Fasta`].
    pub fn with_fasta_only(self) -> Self {
        self.with_format(SequenceFormat::Fasta)
    }

    /// Require a format instead of guessing it. Takes effect when the file
    /// is opened, so it has no effect on a file from [`SeqFile::open`].
    pub fn with_format(mut self, format: SequenceFormat) -> Self {
        if !self.opened {
            self.format = Some(format);
        }
        self
    }

    /// Report a record that ends without its terminator as Easel's window
    /// reader does (`esl_sqio_ReadWindow`, which nhmmer and makehmmerdb use
    /// for DNA): "Premature EOF before end of seq record" rather than
    /// "Unexpected EOF; file truncated?".
    pub fn with_window_reads(mut self) -> Self {
        self.window_reads = true;
        self
    }

    /// The file name as given (`-` for stdin and unnamed streams).
    pub fn file_name(&self) -> &str {
        &self.filename
    }

    /// The format, as given or as guessed when the file was opened.
    pub fn format(&self) -> Option<SequenceFormat> {
        self.format
    }

    /// The alphabet residues are digitized with, once set.
    pub fn alphabet(&self) -> Option<&Alphabet> {
        self.abc.as_ref()
    }

    /// C: esl_sqfile_IsRewindable (hmmer/easel/esl_sqio.c). Whether the
    /// input can be read again: not for stdin or a `.gz` file.
    pub fn is_rewindable(&self) -> bool {
        !self.stream
    }

    /// C: none (Rust-only).
    ///
    /// An error of `kind` with this file's name, format and line.
    fn error(&self, kind: SeqFileErrorKind, msg: Vec<u8>) -> HmmerError {
        let (message, raw_message) = match String::from_utf8(msg) {
            Ok(s) => (s, None),
            Err(e) => (lossy(e.as_bytes()), Some(e.into_bytes())),
        };
        SeqFileError {
            kind,
            message,
            file: self.filename.clone(),
            format: self.format,
            line: self.linenumber,
            raw_message,
        }
        .into()
    }

    /// C: none (Rust-only).
    fn io_error(e: std::io::Error) -> HmmerError {
        HmmerError::Io(e)
    }

    // -----------------------------------------------------------------
    // Opening.
    // -----------------------------------------------------------------

    /// C: esl_sqascii_Open (hmmer/easel/esl_sqio_ascii.c), after the file
    /// is open: guess the format, fall back to the alignment formats,
    /// configure the parser and preload the first buffer.
    fn do_open(&mut self, regular_path: Option<&Path>) -> HmmerResult<()> {
        self.opened = true;
        let open_fail = |s: &Self, msg: &str| s.error(SeqFileErrorKind::BadFormat, msg.into());
        let mut format = self.format;
        if format == Some(SequenceFormat::Ncbi) {
            return Err(self.error(
                SeqFileErrorKind::NotFound,
                b"NCBI BLAST databases are not supported".to_vec(),
            ));
        }
        if format.is_none() {
            match self.guess_file_format()? {
                Some(f) => format = Some(f),
                None => {
                    if self.stream {
                        return Err(open_fail(self, "couldn't guess sequence file format"));
                    }
                }
            }
        }
        match format {
            None | Some(SequenceFormat::Alignment(_)) => {
                // C: esl_msafile_Open on the file; failing to open it as an
                // alignment is failing to recognize the format.
                let given = format.and_then(SequenceFormat::msa_format);
                let file = self.named.then_some(self.filename.as_str());
                let mut text = std::mem::take(&mut self.mem);
                let stockholm = regular_path.filter(|path| path.is_file()).and_then(|path| {
                    given
                        .or_else(|| {
                            crate::msa::msafile::guess_file_format(file, &text)
                                .ok()
                                .map(|(format, _)| format)
                        })
                        .filter(|f| matches!(f, MsaFormat::Stockholm | MsaFormat::Pfam))
                        .map(|fmt| (path, fmt))
                });
                let (fmt, namewidth, text, stockholm) = if let Some((path, fmt)) = stockholm {
                    let reader = BufReader::new(std::fs::File::open(path).map_err(Self::io_error)?);
                    (fmt, 0, None, Some(reader))
                } else {
                    self.src.read_to_end(&mut text).map_err(Self::io_error)?;
                    let (fmt, namewidth) = match given {
                        Some(f) => (f, 0),
                        None => crate::msa::msafile::guess_file_format(file, &text)
                            .map_err(|m| open_fail(self, &m))?,
                    };
                    (fmt, namewidth, Some(text), None)
                };
                self.format = Some(SequenceFormat::Alignment(fmt));
                self.linebased = true;
                self.msa = Some(MsaSource {
                    text,
                    stockholm,
                    given,
                    format: fmt,
                    namewidth,
                    afp: None,
                    msa: None,
                    idx: 0,
                });
                if let Some(abc) = self.abc.clone() {
                    self.set_digital(&abc)?;
                }
                return Ok(());
            }
            Some(f) => self.format = Some(f),
        }
        let format = self.format.unwrap_or(SequenceFormat::Fasta);
        match format {
            SequenceFormat::Embl | SequenceFormat::UniProt => self.config(Parser::Embl),
            SequenceFormat::GenBank | SequenceFormat::Ddbj => self.config(Parser::GenBank),
            SequenceFormat::Fasta | SequenceFormat::Hmmpgmd => self.config(Parser::Fasta),
            SequenceFormat::Daemon => self.config(Parser::Daemon),
            _ => return Err(open_fail(self, "not a sequence file format")),
        }
        self.set_inmap(None);
        if let Some(abc) = self.abc.clone() {
            self.set_inmap(Some(&abc));
        }
        if self.loadbuf()? == St::Eof {
            return Err(open_fail(self, "No data found in file"));
        }
        if format == SequenceFormat::Hmmpgmd {
            self.fileheader_hmmpgmd()?;
        }
        Ok(())
    }

    /// C: none (Rust-only).
    ///
    /// Open a file made with [`SeqFile::new`] on first use.
    fn ensure_open(&mut self) -> HmmerResult<()> {
        if !self.opened {
            self.do_open(None)?;
        }
        Ok(())
    }

    /// C: sqascii_GuessFileFormat (hmmer/easel/esl_sqio_ascii.c)
    ///
    /// `.fa` or `.gb` suffix, else the first nonblank line. `None` when the
    /// format cannot be told (the file may still be an alignment). Leaves
    /// what it read recorded, to be read again.
    fn guess_file_format(&mut self) -> HmmerResult<Option<SequenceFormat>> {
        if self.named {
            let name = self.filename.as_bytes();
            let n = name.len();
            let is_gzip = n > 3 && name.ends_with(b".gz");
            let last = n.saturating_sub(1 + if is_gzip { 3 } else { 0 });
            let mut i = last;
            while i > 0 && name.get(i) != Some(&b'.') {
                i -= 1;
            }
            match name.get(i..) {
                Some(b".fa") => return Ok(Some(SequenceFormat::Fasta)),
                Some(b".gb") => return Ok(Some(SequenceFormat::GenBank)),
                _ => {}
            }
        }
        self.recording = 1;
        self.linebased = true;
        let mut st = self.loadbuf()?;
        let mut result = None;
        while st != St::Eof && is_blank(&self.line) {
            st = self.loadbuf()?;
        }
        if st != St::Eof {
            let l = cstr(&self.line);
            result = if l.first() == Some(&b'>') {
                Some(SequenceFormat::Fasta)
            } else if l.starts_with(b"ID   ") {
                Some(SequenceFormat::Embl)
            } else if l.starts_with(b"LOCUS   ")
                || l.windows(26).any(|w| w == b"Genetic Sequence Data Bank")
            {
                Some(SequenceFormat::GenBank)
            } else {
                None
            };
        }
        self.mpos = 0;
        self.recording = 0;
        self.linebased = false;
        self.line.clear();
        self.nc = 0;
        self.bpos = 0;
        Ok(result)
    }

    /// C: config_embl, config_genbank, config_fasta, config_daemon
    fn config(&mut self, parser: Parser) {
        self.parser = parser;
        self.linebased = matches!(parser, Parser::Embl | Parser::GenBank);
        self.eof_is_ok = parser == Parser::Fasta;
    }

    /// C: inmap_embl, inmap_genbank, inmap_fasta, inmap_daemon
    /// (hmmer/easel/esl_sqio_ascii.c). With `abc` the alphabet's input map
    /// (digital mode), else letters map to themselves (text mode).
    fn set_inmap(&mut self, abc: Option<&Alphabet>) {
        let m = &mut self.inmap;
        match abc {
            Some(abc) => {
                *m = abc.inmap;
                m[b'-' as usize] = DSQ_ILLEGAL;
            }
            None => {
                *m = [DSQ_ILLEGAL; 128];
                for x in b'A'..=b'Z' {
                    m[x as usize] = x;
                }
                for x in b'a'..=b'z' {
                    m[x as usize] = x;
                }
            }
        }
        if matches!(self.parser, Parser::Embl | Parser::GenBank) {
            for x in b'0'..=b'9' {
                m[x as usize] = DSQ_IGNORED;
            }
        }
        m[b'*' as usize] = b'*';
        m[b' ' as usize] = DSQ_IGNORED;
        m[b'\t' as usize] = DSQ_IGNORED;
        m[b'\r' as usize] = DSQ_IGNORED;
        match self.parser {
            Parser::Embl | Parser::GenBank => {
                m[b'\n' as usize] = DSQ_IGNORED;
                m[b'/' as usize] = DSQ_EOD;
            }
            Parser::Fasta => {
                m[b'\n' as usize] = DSQ_EOL;
                m[b'>' as usize] = DSQ_EOD;
            }
            Parser::Daemon => {
                m[b'\n' as usize] = DSQ_EOL;
                m[b'/' as usize] = DSQ_EOD;
            }
        }
    }

    /// C: esl_sqfile_SetDigital, sqascii_SetDigital
    /// (hmmer/easel/esl_sqio.c, esl_sqio_ascii.c)
    ///
    /// Digitize residues with `abc` from now on, validating them against it.
    pub fn set_digital(&mut self, abc: &Alphabet) -> HmmerResult<()> {
        self.abc = Some(abc.clone());
        if !self.opened {
            return Ok(());
        }
        if let Some(src) = self.msa.as_mut() {
            if src.afp.is_none() {
                let text = src.text.take().unwrap_or_default();
                let file = self.named.then_some(self.filename.as_str());
                src.afp = Some(if let Some(reader) = src.stockholm.take() {
                    MsaFile::from_stockholm_reader(
                        reader,
                        &self.filename,
                        src.format,
                        Some(abc.abc_type),
                    )?
                } else {
                    MsaFile::from_bytes(text, file, src.given, Some(abc.abc_type))?
                });
            }
            return Ok(());
        }
        // C's sqascii_SetDigital has no case for the hmmpgmd format: its
        // text-mode input map stays (the residues are still digitized with
        // the alphabet).
        if self.format != Some(SequenceFormat::Hmmpgmd) {
            self.set_inmap(Some(abc));
        }
        Ok(())
    }

    /// Digitize residues with `abc` but keep validating them as in text mode
    /// (letters and `*` only), as nhmmer reads its target database: C sets
    /// `dbfp->abc` without calling `esl_sqfile_SetDigital` (nhmmer.c:825).
    /// Letters the alphabet does not know are dropped.
    pub fn set_alphabet_text_validated(&mut self, abc: &Alphabet) -> HmmerResult<()> {
        if self.msa.is_some() {
            return self.set_digital(abc);
        }
        self.abc = Some(abc.clone());
        Ok(())
    }

    /// C: fileheader_hmmpgmd (hmmer/easel/esl_sqio_ascii.c)
    fn fileheader_hmmpgmd(&mut self) -> HmmerResult<()> {
        let mut c = self.cur();
        let mut st = St::Ok;
        while st == St::Ok && c_isspace(c) {
            st = self.nextchar(&mut c)?;
        }
        if st == St::Eof {
            return Err(self.error(
                SeqFileErrorKind::Truncated,
                b"unexpected end of file".to_vec(),
            ));
        }
        if c != b'#' {
            return Err(self.error(
                SeqFileErrorKind::BadFormat,
                b"hmmpgmd file expected to start with #".to_vec(),
            ));
        }
        while st == St::Ok && c != b'\n' && c != b'\r' {
            st = self.nextchar(&mut c)?;
        }
        if st == St::Eof {
            return Err(self.error(
                SeqFileErrorKind::Truncated,
                b"unexpected end of file".to_vec(),
            ));
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Buffer handling: C's loadmem, loadbuf, nextchar, seebuf, addbuf.
    // -----------------------------------------------------------------

    /// C: loadmem (hmmer/easel/esl_sqio_ascii.c): the next chunk of input,
    /// appended while recording, else replacing the last one.
    fn loadmem(&mut self) -> HmmerResult<St> {
        if self.recording != 1 {
            self.recording = -1;
            self.mpos = 0;
            self.mem.clear();
        }
        let start = self.mem.len();
        self.mem.resize(start + READBUFSIZE, 0);
        let mut got = 0;
        // fread(): fill the chunk unless the input ends.
        while got < READBUFSIZE {
            let dst = self.mem.get_mut(start + got..).unwrap_or(&mut []);
            match self.src.read(dst) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    self.mem.truncate(start);
                    return Err(Self::io_error(e));
                }
            }
        }
        self.mem.truncate(start + got);
        Ok(if got == 0 { St::Eof } else { St::Ok })
    }

    /// C: loadbuf (hmmer/easel/esl_sqio_ascii.c): the next line (line-based
    /// formats) or the next chunk of input into the buffer.
    fn loadbuf(&mut self) -> HmmerResult<St> {
        if !self.linebased {
            if self.mpos >= self.mem.len() {
                self.loadmem()?;
            }
            self.bstart = self.mpos;
            self.nc = self.mem.len() - self.mpos;
            self.mpos += self.nc;
            self.bpos = 0;
        } else {
            if self.mpos >= self.mem.len() {
                self.loadmem()?;
            }
            self.line.clear();
            loop {
                let rest = self.mem.get(self.mpos..).unwrap_or(&[]);
                if let Some(i) = rest.iter().position(|&c| c == b'\n') {
                    self.line.extend_from_slice(rest.get(..=i).unwrap_or(&[]));
                    self.mpos += i + 1;
                    break;
                }
                self.line.extend_from_slice(rest);
                self.mpos = self.mem.len();
                if self.loadmem()? == St::Eof {
                    break;
                }
            }
            self.nc = self.line.len();
            self.bpos = 0;
        }
        Ok(if self.nc == 0 { St::Eof } else { St::Ok })
    }

    /// C: none (Rust-only).
    ///
    /// The current buffer (C: `ascii->buf`, `nc` bytes).
    fn buf(&self) -> &[u8] {
        if self.linebased {
            self.line.get(..self.nc).unwrap_or(&[])
        } else {
            self.mem
                .get(self.bstart..self.bstart + self.nc)
                .unwrap_or(&[])
        }
    }

    /// C: none (Rust-only).
    ///
    /// `buf[bpos]` (C's NUL terminator past the end).
    fn cur(&self) -> u8 {
        self.buf().get(self.bpos).copied().unwrap_or(0)
    }

    /// C: nextchar (hmmer/easel/esl_sqio_ascii.c)
    fn nextchar(&mut self, c: &mut u8) -> HmmerResult<St> {
        self.bpos += 1;
        if self.nc == self.bpos && self.loadbuf()? != St::Ok {
            return Ok(St::Eof);
        }
        *c = self.cur();
        Ok(St::Ok)
    }

    /// C: seebuf (hmmer/easel/esl_sqio_ascii.c), without the SSI
    /// bookkeeping: validate the buffer from `bpos` up to `maxn` residues
    /// (`None`: no limit). Returns the status, the residue count and the end
    /// position.
    fn seebuf(&mut self, maxn: Option<usize>) -> Result<(St, usize, usize), Fail> {
        let mut nres = 0usize;
        let maxn = maxn.unwrap_or(usize::MAX);
        let mut status = St::Ok;
        let mut lines = 0i64;
        let start = self.bpos;
        let buf: &[u8] = if self.linebased {
            self.line.get(..self.nc).unwrap_or(&[])
        } else {
            self.mem
                .get(self.bstart..self.bstart + self.nc)
                .unwrap_or(&[])
        };
        let mut bpos = start;
        let inmap = &self.inmap;
        let mut bad: Option<(u8, bool)> = None;
        for &sym in buf.get(start..).unwrap_or(&[]) {
            if nres >= maxn {
                break;
            }
            if sym >= 128 {
                bad = Some((sym, true));
                break;
            }
            let x = inmap[sym as usize];
            if x <= 127 {
                nres += 1;
            } else if x == DSQ_EOL {
                lines += 1;
            } else if x == DSQ_EOD {
                status = St::Eod;
                break;
            } else if x != DSQ_IGNORED {
                bad = Some((sym, false));
                break;
            }
            bpos += 1;
        }
        if self.linenumber != -1 {
            self.linenumber += lines;
        }
        if let Some((sym, nonascii)) = bad {
            let mut msg = line_prefix(self.linenumber);
            if nonascii {
                msg.extend_from_slice(b"non-ASCII character ");
                msg.push(sym);
                msg.extend_from_slice(b" in sequence");
            } else if sym == 0 || self.inmap[sym as usize] == DSQ_ILLEGAL {
                msg.extend_from_slice(b"illegal character ");
                push_c(&mut msg, sym);
            } else {
                msg = b"inmap corruption?".to_vec();
            }
            return fail(msg);
        }
        Ok((status, nres, bpos))
    }

    /// C: addbuf (hmmer/easel/esl_sqio_ascii.c): append `nres` residues
    /// from `bpos`, digitized with the alphabet (digital mode) or as text.
    fn addbuf(&mut self, out: &mut Vec<Dsq>, mut nres: usize) {
        let buf: &[u8] = if self.linebased {
            self.line.get(..self.nc).unwrap_or(&[])
        } else {
            self.mem
                .get(self.bstart..self.bstart + self.nc)
                .unwrap_or(&[])
        };
        let map: &[Dsq; 128] = match &self.abc {
            Some(abc) => &abc.inmap,
            None => &self.inmap,
        };
        let mut bpos = self.bpos;
        while nres > 0 {
            let Some(&c) = buf.get(bpos) else { break };
            bpos += 1;
            let x = map.get(c as usize).copied().unwrap_or(DSQ_ILLEGAL);
            if x <= 127 {
                nres -= 1;
                out.push(x);
            }
        }
        self.bpos = bpos;
    }

    // -----------------------------------------------------------------
    // Record parsers.
    // -----------------------------------------------------------------

    /// C: the `parse_header` dispatch of ESL_SQASCII_DATA (hmmer/easel/esl_sqio_ascii.c)
    fn parse_header(&mut self) -> HmmerResult<Result<St, Fail>> {
        self.name.clear();
        self.acc.clear();
        self.desc.clear();
        match self.parser {
            Parser::Embl => self.header_embl(),
            Parser::GenBank => self.header_genbank(),
            Parser::Fasta | Parser::Daemon => self.header_fasta(),
        }
    }

    /// C: header_fasta (hmmer/easel/esl_sqio_ascii.c)
    fn header_fasta(&mut self) -> HmmerResult<Result<St, Fail>> {
        let mut st = St::Ok;
        if self.nc == self.bpos {
            st = self.loadbuf()?;
            if st != St::Ok {
                return Ok(Ok(st));
            }
        }
        let mut c = self.cur();
        while st == St::Ok && c_isspace(c) {
            st = self.nextchar(&mut c)?;
        }
        if st == St::Eof {
            return Ok(Ok(St::Eof));
        }
        if c == b'>' {
            st = self.nextchar(&mut c)?;
        } else {
            let mut msg = line_prefix(self.linenumber);
            msg.extend_from_slice(b"unexpected char ");
            if push_c(&mut msg, c) {
                msg.extend_from_slice(b"; expected FASTA to start with >");
            }
            return Ok(fail(msg));
        }
        while st == St::Ok && (c == b'\t' || c == b' ') {
            st = self.nextchar(&mut c)?;
        }
        while st == St::Ok && !c_isspace(c) {
            self.name.push(c);
            st = self.nextchar(&mut c)?;
        }
        if self.name.is_empty() {
            let mut msg = line_prefix(self.linenumber);
            msg.extend_from_slice(b"no FASTA name found");
            return Ok(fail(msg));
        }
        while st == St::Ok && (c == b'\t' || c == b' ') {
            st = self.nextchar(&mut c)?;
        }
        while st == St::Ok && c != b'\n' && c != b'\r' && c != 1 {
            self.desc.push(c);
            st = self.nextchar(&mut c)?;
        }
        while st == St::Ok && c != b'\n' && c != b'\r' {
            st = self.nextchar(&mut c)?;
        }
        while st == St::Ok && (c == b'\n' || c == b'\r') {
            st = self.nextchar(&mut c)?;
        }
        self.linenumber += 1;
        Ok(Ok(St::Ok))
    }

    /// C: header_embl (hmmer/easel/esl_sqio_ascii.c)
    fn header_embl(&mut self) -> HmmerResult<Result<St, Fail>> {
        if self.nc == 0 {
            return Ok(Ok(St::Eof));
        }
        while is_blank(self.buf()) {
            if self.loadbuf()? == St::Eof {
                return Ok(Ok(St::Eof));
            }
        }
        let ln = self.linenumber;
        let buf = cstr(self.buf());
        if !buf.starts_with(b"ID   ") {
            return Ok(fail(format!("Line {ln}: failed to find ID line")));
        }
        match strtok(cstr_at(buf, 5), b" ;") {
            Some(tok) => self.name = tok.to_vec(),
            None => return Ok(fail(format!("Line {ln}: failed to parse name on ID line"))),
        }
        loop {
            if self.loadbuf()? != St::Ok {
                return Ok(fail(format!("Line {ln}: failed to find SQ line")));
            }
            let buf = cstr(self.buf());
            if buf.starts_with(b"AC   ") && self.acc.is_empty() {
                match strtok(cstr_at(buf, 5), b";") {
                    Some(tok) => self.acc = tok.to_vec(),
                    None => {
                        return Ok(fail(format!(
                            "Line {ln}: failed to parse accession on AC line"
                        )))
                    }
                }
            }
            let buf = cstr(self.buf());
            if buf.starts_with(b"DE   ") {
                let s = strchop(cstr_at(buf, 5)).to_vec();
                append_desc(&mut self.desc, &s);
            }
            if cstr(self.buf()).starts_with(b"SQ   ") {
                break;
            }
        }
        if self.loadbuf()? != St::Ok {
            return Ok(fail("Failed to find any sequence"));
        }
        Ok(Ok(St::Ok))
    }

    /// C: header_genbank (hmmer/easel/esl_sqio_ascii.c)
    fn header_genbank(&mut self) -> HmmerResult<Result<St, Fail>> {
        if self.nc == 0 {
            return Ok(Ok(St::Eof));
        }
        while !cstr(self.buf()).starts_with(b"LOCUS   ") {
            if self.loadbuf()? == St::Eof {
                return Ok(Ok(St::Eof));
            }
        }
        let ln = self.linenumber;
        match strtok(cstr_at(self.buf(), 12), b" ") {
            Some(tok) => self.name = tok.to_vec(),
            None => {
                return Ok(fail(format!(
                    "Line {ln}: failed to parse name on LOCUS line"
                )))
            }
        }
        loop {
            if self.loadbuf()? != St::Ok {
                return Ok(fail("Failed to find ORIGIN line"));
            }
            let buf = cstr(self.buf());
            if buf.starts_with(b"VERSION   ") {
                match strtok(cstr_at(buf, 12), b" \t\n") {
                    Some(tok) => self.acc = tok.to_vec(),
                    None => return Ok(fail(format!("Line {ln}: failed to parse VERSION line"))),
                }
            }
            let buf = cstr(self.buf());
            if buf.starts_with(b"DEFINITION ") {
                let s = strchop(cstr_at(buf, 12)).to_vec();
                append_desc(&mut self.desc, &s);
            }
            if cstr(self.buf()).starts_with(b"ORIGIN") {
                break;
            }
        }
        if self.loadbuf()? != St::Ok {
            return Ok(fail("Failed to find any sequence"));
        }
        Ok(Ok(St::Ok))
    }

    /// C: end_embl, end_genbank, end_fasta, end_daemon
    /// (hmmer/easel/esl_sqio_ascii.c)
    fn parse_end(&mut self) -> HmmerResult<Result<(), Fail>> {
        let ln = self.linenumber;
        match self.parser {
            Parser::Embl | Parser::GenBank => {
                if !cstr(self.buf()).starts_with(b"//") {
                    return Ok(fail(format!(
                        "Line {ln}: did not find // terminator at end of seq record"
                    )));
                }
                self.loadbuf()?;
            }
            Parser::Fasta => {
                if self.bpos < self.nc && self.cur() != b'>' {
                    return Ok(fail("Whoops, FASTA reader is corrupted"));
                }
            }
            Parser::Daemon => {
                if self.nc < 3 {
                    return Ok(fail("Whoops, daemon input stream is corrupted"));
                }
                let buf_len = self.nc;
                let mut c = self.cur();
                self.bpos += 1;
                if c != b'/' {
                    return Ok(fail(format!(
                        "Line {ln}: did not find // terminator at end of seq record"
                    )));
                }
                c = self.cur();
                self.bpos += 1;
                if c != b'/' {
                    return Ok(fail(format!(
                        "Line {ln}: did not find // terminator at end of seq record"
                    )));
                }
                while c != b'\n' && c != b'\r' && self.bpos < buf_len {
                    c = self.cur();
                    self.bpos += 1;
                }
                while (c == b'\n' || c == b'\r') && self.bpos < buf_len {
                    c = self.cur();
                    self.bpos += 1;
                }
            }
        }
        Ok(Ok(()))
    }

    /// C: none (Rust-only).
    ///
    /// Fill `sq`'s name, accession and description from the header.
    fn store_header(&self, sq: &mut Sequence) {
        // Both readers clear these fields in Sequence::reuse before parsing
        // a header. Keep the existing capacity when writing the new values.
        sq.name.push_str(&String::from_utf8_lossy(&self.name));
        sq.acc.push_str(&String::from_utf8_lossy(&self.acc));
        sq.desc.push_str(&String::from_utf8_lossy(&self.desc));
    }

    // -----------------------------------------------------------------
    // Reading.
    // -----------------------------------------------------------------

    /// C: esl_sqio_Read, sqascii_Read (hmmer/easel/esl_sqio.c,
    /// esl_sqio_ascii.c)
    ///
    /// Read the next sequence into `sq`, replacing its contents. Returns
    /// `Ok(false)` at the end of the file. A malformed record is an
    /// [`HmmerError::SeqFile`] error of kind [`SeqFileErrorKind::Parse`]
    /// with C's message (see [`SeqFileError::message`]); a file made with
    /// [`SeqFile::new`] may also fail to open here. On error `sq` may be
    /// partly filled.
    ///
    /// On `Ok(true)`, `sq.n` and `sq.l` are the residue count and `sq.dsq`
    /// has its boundary sentinels. Residues follow Easel's digital input
    /// map: whitespace (and, in EMBL and GenBank, digits) is skipped, `.`,
    /// `_` and `~` are kept as gap or missing-data symbols, `*` is the
    /// nonresidue, and `-` and anything else outside the alphabet is an
    /// illegal character.
    pub fn read(&mut self, sq: &mut Sequence) -> HmmerResult<bool> {
        self.ensure_open()?;
        if self.abc.is_none() {
            return Err(HmmerError::InvalidArg(
                "sequence file has no alphabet: call set_digital first".into(),
            ));
        }
        self.reading_started = true;
        sq.reuse();
        if self.msa.is_some() {
            return self.read_msa_seq(sq);
        }
        if self.nc == 0 {
            return Ok(false);
        }
        match self.parse_header()? {
            Ok(St::Eof) => return Ok(false),
            Ok(_) => {}
            Err(f) => return Err(self.error(f.kind, f.msg)),
        }
        self.store_header(sq);
        let mut dsq = std::mem::take(&mut sq.dsq);
        let result = self.read_residues(&mut dsq);
        sq.dsq = dsq;
        result?;
        sq.dsq.push(DSQ_SENTINEL);
        sq.n = sq.dsq.len() - 2;
        sq.l = sq.n;
        Ok(true)
    }

    /// Read up to `requested` new residues from an unaligned sequence file.
    /// A continuation retains up to `context` residues from the previous window.
    /// The result is (new residues, record complete), or None at input EOF.
    #[cfg(feature = "cli")]
    pub(crate) fn read_search_window(
        &mut self,
        sq: &mut Sequence,
        continuation: bool,
        context: usize,
        requested: usize,
    ) -> HmmerResult<Option<(usize, bool)>> {
        self.ensure_open()?;
        debug_assert!(self.format().is_some_and(|format| !format.is_alignment()));
        debug_assert!(self.abc.is_some());
        debug_assert!(requested > 0);
        self.reading_started = true;
        let kept = if continuation {
            let kept = context.min(sq.n);
            sq.dsq.copy_within(sq.n + 1 - kept..sq.n + 1, 1);
            sq.dsq.truncate(kept + 1);
            kept
        } else {
            if self.nc == 0 {
                return Ok(None);
            }
            sq.reuse();
            match self.parse_header()? {
                Ok(St::Eof) => return Ok(None),
                Ok(_) => self.store_header(sq),
                Err(f) => return Err(self.error(f.kind, f.msg)),
            }
            0
        };

        let mut new_residues = 0;
        let mut complete = false;
        let mut at_eof = false;
        while new_residues < requested {
            let (state, count, end) = self
                .seebuf(Some(requested - new_residues))
                .map_err(|f| self.error(f.kind, f.msg))?;
            self.addbuf(&mut sq.dsq, count);
            self.bpos = end;
            new_residues += count;
            if state == St::Eod {
                complete = true;
                break;
            }
            if self.bpos == self.nc && self.loadbuf()? == St::Eof {
                complete = true;
                at_eof = true;
                break;
            }
        }
        // Peek across whitespace so a record of exactly one full window
        // does not generate an empty continuation in the next block.
        if !complete {
            loop {
                if self.bpos == self.nc && self.loadbuf()? == St::Eof {
                    complete = true;
                    at_eof = true;
                    break;
                }
                let sym = self.cur();
                match self.inmap.get(sym as usize).copied() {
                    Some(DSQ_EOD) => {
                        complete = true;
                        break;
                    }
                    Some(DSQ_IGNORED) => self.bpos += 1,
                    Some(DSQ_EOL) => {
                        if self.linenumber != -1 {
                            self.linenumber += 1;
                        }
                        self.bpos += 1;
                    }
                    _ => break,
                }
            }
        }
        if complete {
            if at_eof && !self.eof_is_ok {
                return Err(self.error(
                    SeqFileErrorKind::Parse,
                    b"Premature EOF before end of seq record".to_vec(),
                ));
            }
            self.parse_end()?.map_err(|f| self.error(f.kind, f.msg))?;
        }
        sq.n = kept + new_residues;
        sq.l = sq.n;
        sq.dsq.push(DSQ_SENTINEL);
        Ok(Some((new_residues, complete)))
    }

    /// C: sqascii_Read (hmmer/easel/esl_sqio_ascii.c), after the header
    ///
    /// The residue loop and record end of sqascii_Read.
    fn read_residues(&mut self, dsq: &mut Vec<Dsq>) -> HmmerResult<()> {
        let mut st;
        let mut epos;
        loop {
            let (s, n, e) = match self.seebuf(None) {
                Ok(r) => r,
                Err(f) => return Err(self.error(f.kind, f.msg)),
            };
            dsq.reserve(n);
            self.addbuf(dsq, n);
            st = s;
            epos = e;
            if st == St::Eod {
                break;
            }
            st = self.loadbuf()?;
            if st != St::Ok {
                break;
            }
        }
        if st == St::Eof {
            if !self.eof_is_ok {
                let msg: &[u8] = if self.window_reads {
                    b"Premature EOF before end of seq record"
                } else {
                    b"Unexpected EOF; file truncated?"
                };
                return Err(self.error(SeqFileErrorKind::Parse, msg.to_vec()));
            }
        } else {
            self.bpos = epos;
        }
        if let Err(f) = self.parse_end()? {
            return Err(self.error(f.kind, f.msg));
        }
        Ok(())
    }

    /// C: sqascii_Read (hmmer/easel/esl_sqio_ascii.c), the alignment branch
    ///
    /// The alignment branch of sqascii_Read: the next aligned sequence,
    /// reading the next alignment when this one is used up (C:
    /// esl_sq_FetchFromMSA, dealigned).
    fn read_msa_seq(&mut self, sq: &mut Sequence) -> HmmerResult<bool> {
        let Some(abc) = self.abc.as_ref() else {
            return Ok(false);
        };
        loop {
            let Some(src) = self.msa.as_mut() else {
                return Ok(false);
            };
            if let Some(msa) = src.msa.as_ref() {
                if src.idx < msa.nseq {
                    let i = src.idx;
                    src.idx += 1;
                    sq.name = msa.sqname.get(i).cloned().unwrap_or_default();
                    sq.acc = msa.sqacc.get(i).cloned().unwrap_or_default();
                    sq.desc = msa.sqdesc.get(i).cloned().unwrap_or_default();
                    for &c in msa.aseq.get(i).map(Vec::as_slice).unwrap_or(&[]) {
                        let x = abc.digitize_symbol(c);
                        if x <= 127 && !abc.is_gap(x) && x != abc.missing_code() {
                            sq.dsq.push(x);
                        }
                    }
                    sq.dsq.push(DSQ_SENTINEL);
                    sq.n = sq.dsq.len() - 2;
                    sq.l = sq.n;
                    return Ok(true);
                }
            }
            let Some(afp) = src.afp.as_mut() else {
                return Ok(false);
            };
            match afp.read() {
                Ok(Some(msa)) => {
                    src.msa = Some(msa);
                    src.idx = 0;
                }
                Ok(None) => {
                    src.msa = None;
                    return Ok(false);
                }
                Err(HmmerError::MsaFile(e)) => {
                    self.linenumber = i64::try_from(e.line).unwrap_or(-1);
                    return Err(self.error(SeqFileErrorKind::Parse, e.message.into_bytes()));
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// C: esl_sqfile_GuessAlphabet, sqascii_GuessAlphabet
    /// (hmmer/easel/esl_sqio.c, esl_sqio_ascii.c), then
    /// esl_sq_GuessAlphabet (hmmer/easel/esl_sq.c)
    ///
    /// Guess the alphabet from the first sequence (its first 4,000
    /// residues, read in text mode), or for an alignment format from the
    /// alignment's residues. The input is then read again from the start.
    /// Must be called before the first [`SeqFile::read`].
    ///
    /// Failures are [`HmmerError::SeqFile`] errors of kind
    /// [`SeqFileErrorKind::NoAlphabet`] (ten residues or fewer, or
    /// ambiguous), [`SeqFileErrorKind::NoData`] (no sequence) or
    /// [`SeqFileErrorKind::Parse`] (the first record is malformed, with C's
    /// message).
    pub fn guess_alphabet(&mut self) -> HmmerResult<AlphabetType> {
        self.ensure_open()?;
        if self.reading_started {
            return Err(HmmerError::InvalidArg(
                "can't guess the alphabet after reading has started".into(),
            ));
        }
        let no_alphabet = |s: &Self| {
            s.error(
                SeqFileErrorKind::NoAlphabet,
                b"couldn't guess alphabet".to_vec(),
            )
        };
        if let Some(src) = self.msa.as_mut() {
            let guess = match (&mut src.stockholm, &src.text, &src.afp) {
                (Some(reader), _, _) => crate::msa::msafile::guess_stockholm_alphabet(reader)?,
                (None, Some(text), _) => {
                    let nw = if src.namewidth == 0 {
                        10
                    } else {
                        src.namewidth
                    };
                    crate::msa::guess_alignment_file_alphabet_namewidth(text, src.format, nw)
                }
                (None, None, Some(afp)) => Some(afp.alphabet().abc_type),
                (None, None, None) => None,
            };
            return guess.ok_or_else(|| no_alphabet(self));
        }
        // Read the first window in text mode, recording the input.
        let saved_abc = self.abc.take();
        let saved_inmap = self.inmap;
        self.set_inmap(None);
        self.recording = 1;
        let window = self.read_first_window(4000);
        self.abc = saved_abc;
        self.inmap = saved_inmap;
        let text = window?;
        // Rewind to replay the recording.
        self.mpos = 0;
        self.linenumber = 1;
        self.recording = 0;
        self.loadbuf()?;
        let Some(text) = text else {
            return Err(self.error(SeqFileErrorKind::NoData, b"no data".to_vec()));
        };
        let mut ct = [0i64; 26];
        let mut n = 0;
        for &c in &text {
            let u = c.to_ascii_uppercase();
            if !u.is_ascii_uppercase() {
                continue;
            }
            ct[(u - b'A') as usize] += 1;
            n += 1;
            if n > 10000 {
                break;
            }
        }
        crate::alphabet::guess_alphabet_from_counts(&ct).ok_or_else(|| no_alphabet(self))
    }

    /// C: the first window of sqascii_ReadWindow (`C` = 0), then read_nres:
    /// the header and up to `w` residues as text. `None` at end of file.
    fn read_first_window(&mut self, w: usize) -> HmmerResult<Option<Vec<u8>>> {
        if self.nc == 0 {
            return Ok(None);
        }
        match self.parse_header()? {
            Ok(St::Eof) => return Ok(None),
            Ok(_) => {}
            Err(f) => return Err(self.error(f.kind, f.msg)),
        }
        let mut out = Vec::new();
        let mut nres = w;
        let (mut st, mut n, _) = match self.seebuf(Some(nres)) {
            Ok(r) => r,
            Err(f) => return Err(self.error(f.kind, f.msg)),
        };
        while st == St::Ok && nres > n {
            self.addbuf(&mut out, n);
            nres -= n;
            if self.loadbuf()? == St::Eof {
                st = St::Eof;
                break;
            }
            let r = match self.seebuf(Some(nres)) {
                Ok(r) => r,
                Err(f) => return Err(self.error(f.kind, f.msg)),
            };
            st = r.0;
            n = r.1;
        }
        if st == St::Eof {
            if !self.eof_is_ok {
                return Err(self.error(
                    SeqFileErrorKind::Parse,
                    b"Premature EOF before end of seq record".to_vec(),
                ));
            }
            n = 0;
        }
        let n = n.min(nres);
        self.addbuf(&mut out, n);
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stockholm_sequence_reader_streams_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sequences.pfam");
        std::fs::write(
            &path,
            b"\n# STOCKHOLM 1.0\nfirst ACDEFGHIKLMNPQRSTVWY\nsecond ACDEFGHIKLM-PQRSTVWY\n//\n\n# STOCKHOLM 1.0\nthird ACDEFGHIKLMNPQRSTVWY\n//\n",
        )
        .unwrap();
        for format in [None, Some(SequenceFormat::Alignment(MsaFormat::Pfam))] {
            let mut reader = SeqFile::open(&path, format).unwrap();
            let source = reader.msa.as_ref().unwrap();
            assert!(source.text.is_none());
            assert!(source.stockholm.is_some());
            assert_eq!(source.format, MsaFormat::Pfam);
            assert_eq!(reader.guess_alphabet().unwrap(), AlphabetType::Amino);
            reader.set_digital(&Alphabet::amino()).unwrap();

            let mut seq = Sequence::new();
            for (name, length) in [("first", 20), ("second", 19), ("third", 20)] {
                assert!(reader.read(&mut seq).unwrap());
                assert_eq!(seq.name, name);
                assert_eq!(seq.n, length);
            }
            assert!(!reader.read(&mut seq).unwrap());
        }
    }
}
