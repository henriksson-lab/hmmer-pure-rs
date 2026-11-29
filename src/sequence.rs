//! Biological sequence type and sequence file input: a port of Easel's
//! `esl_sq` and of `esl_sqio`/`esl_sqio_ascii` (see [`SeqFile`]).

use crate::alphabet::{Alphabet, AlphabetType, Dsq, DSQ_SENTINEL};
use crate::errors::{HmmerError, HmmerResult};
use std::io::Read;

/// A biological sequence (digital or text mode).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Sequence {
    pub name: String,
    pub acc: String,
    pub desc: String,
    /// Digital sequence, 1-based: `dsq[0]` = SENTINEL, `dsq[1..=n]` = seq, `dsq[n+1]` = SENTINEL
    pub dsq: Vec<Dsq>,
    /// Length of the sequence
    pub n: usize,
    /// Full source length (same as n for complete sequences)
    pub l: usize,
    /// NCBI taxonomy id (dsqdata metadata); `-1` = unset, matching C's
    /// `esl_dsqdata` sentinel.
    pub taxid: i32,
}

impl Sequence {
    /// Create a complete digital sequence from unaligned ASCII residue text.
    ///
    /// Validates with [`Alphabet::digitize_checked`], adds boundary sentinels,
    /// and sets both length fields to the number of digitized residues.
    /// Ignored characters such as whitespace do not count toward the length.
    /// Accessions and descriptions are empty, and taxonomy is unset.
    /// Invalid symbols, gaps, and missing-data markers return a format error.
    pub fn from_text(
        name: impl Into<String>,
        residues: &[u8],
        alphabet: &Alphabet,
    ) -> HmmerResult<Self> {
        let dsq = alphabet.digitize_checked(residues)?;
        let n = dsq.len() - 2;
        Ok(Self {
            name: name.into(),
            acc: String::new(),
            desc: String::new(),
            dsq,
            n,
            l: n,
            taxid: -1,
        })
    }

    /// C: esl_sq_CreateDigitalFrom (hmmer/easel/esl_sq.c)
    ///
    /// Create a complete sequence from digital residues `dsq`, which must
    /// start and end with the [`DSQ_SENTINEL`] boundary (as
    /// [`Alphabet::digitize`] returns them). Accession and description are
    /// empty. A missing sentinel returns [`HmmerError::InvalidArg`].
    pub fn from_digital(name: impl Into<String>, dsq: Vec<Dsq>) -> HmmerResult<Self> {
        if dsq.len() < 2 || dsq.first() != Some(&DSQ_SENTINEL) || dsq.last() != Some(&DSQ_SENTINEL)
        {
            return Err(HmmerError::InvalidArg(
                "digital sequence must start and end with a sentinel".into(),
            ));
        }
        let n = dsq.len() - 2;
        Ok(Self {
            name: name.into(),
            acc: String::new(),
            desc: String::new(),
            dsq,
            n,
            l: n,
            taxid: -1,
        })
    }

    /// Create a new empty digital `Sequence` (port of `esl_sq_Create`).
    ///
    /// The dsq starts with a single `DSQ_SENTINEL`; subsequent reads append
    /// residues at positions `1..=n` and add a trailing sentinel.
    ///
    /// The empty buffer contains only the leading sentinel and is not yet a
    /// complete sentinel-flanked sequence. Read into it with [`SeqFile::read`]
    /// or populate both the residue buffer and length fields before scoring.
    pub fn new() -> Self {
        Sequence {
            name: String::new(),
            acc: String::new(),
            desc: String::new(),
            dsq: vec![DSQ_SENTINEL],
            n: 0,
            l: 0,
            taxid: -1,
        }
    }

    /// Reset the object so a new sequence may be read into it
    /// (port of `esl_sq_Reuse`).
    ///
    /// Clears metadata and the digital sequence buffer (re-seeding it with
    /// the leading sentinel) without freeing capacity, so a hot read loop
    /// avoids reallocation between records.
    ///
    /// [`SeqFile::read`] already does this before each record, so read loops
    /// should not call it; it is only needed when filling a `Sequence` by hand.
    pub fn reuse(&mut self) {
        self.name.clear();
        self.acc.clear();
        self.desc.clear();
        self.dsq.clear();
        self.dsq.push(DSQ_SENTINEL);
        self.n = 0;
        self.l = 0;
        self.taxid = -1;
    }

    /// C: esl_sq_Textize (the residues only; the sequence is not changed)
    ///
    /// The residues `1..=n` as text in `alphabet`, the inverse of
    /// [`Sequence::from_text`].
    pub fn residue_text(&self, alphabet: &Alphabet) -> Vec<u8> {
        self.dsq
            .get(1..=self.n)
            .unwrap_or(&[])
            .iter()
            .map(|&x| alphabet.sym.get(x as usize).copied().unwrap_or(b'?'))
            .collect()
    }
}

impl Default for Sequence {
    fn default() -> Self {
        Self::new()
    }
}

mod sqfile;
pub use sqfile::{SeqFile, SeqFileError, SeqFileErrorKind, SequenceFormat};

/// Open a sequence file for reading with `abc` (C: esl_sqfile_OpenDigital,
/// guessing the format).
///
/// A path of `-` reads standard input; a name ending in `.gz` is
/// decompressed. The format is guessed as [`SeqFile::open`] describes.
/// Failures to open are [`HmmerError::SeqFile`] errors; parse errors come
/// from [`SeqFile::read`].
pub fn open_seq_file(
    path: &std::path::Path,
    abc: &Alphabet,
) -> HmmerResult<SeqFile<Box<dyn Read>>> {
    SeqFile::open_digital(path, None, abc)
}

/// Open a sequence file and require FASTA records.
///
/// Like [`open_seq_file`] with the format given as FASTA.
pub fn open_fasta_seq_file(
    path: &std::path::Path,
    abc: &Alphabet,
) -> HmmerResult<SeqFile<Box<dyn Read>>> {
    SeqFile::open_digital(path, Some(SequenceFormat::Fasta), abc)
}

/// Open a sequence file in a given format.
///
/// Like [`open_seq_file`] with the format given rather than guessed.
pub fn open_seq_file_with_format(
    path: &std::path::Path,
    abc: &Alphabet,
    format: SequenceFormat,
) -> HmmerResult<SeqFile<Box<dyn Read>>> {
    SeqFile::open_digital(path, Some(format), abc)
}

/// C: esl_sqfile_GuessAlphabet (hmmer/easel/esl_sqio.c), for the ASCII
/// formats sqascii_GuessAlphabet, then esl_sq_GuessAlphabet and
/// esl_abc_GuessAlphabet
///
/// Guess the alphabet of sequence file text in `format`, as the HMMER
/// programs do when no `--amino`/`--dna`/`--rna` is given: count the letters
/// of the first sequence's leading 4,000 residues. `None` means the alphabet
/// cannot be guessed (too few residues, ambiguous, or the first record is
/// malformed).
pub fn guess_sequence_file_alphabet(text: &[u8], format: SequenceFormat) -> Option<AlphabetType> {
    let mut file = SeqFile::from_bytes(text, Alphabet::amino()).with_format(format);
    file.guess_alphabet().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::Alphabet;
    use std::path::Path;

    #[test]
    fn test_read_fasta() {
        let abc = Alphabet::amino();
        let mut sqf = open_seq_file(
            Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/hmmer/testsuite/20aa-alitest.fa"
            )),
            &abc,
        )
        .unwrap();

        let mut sq = Sequence::new();
        let mut count = 0;
        while sqf.read(&mut sq).unwrap() {
            count += 1;
            assert!(sq.n > 0);
            assert!(!sq.name.is_empty());
            sq.reuse();
        }
        assert!(count > 0, "Should read at least one sequence");
    }

    #[test]
    fn test_read_uniprot() {
        let abc = Alphabet::amino();
        let mut sqf = open_seq_file(
            Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/hmmer/tutorial/7LESS_DROME"
            )),
            &abc,
        )
        .unwrap();

        let mut sq = Sequence::new();
        assert!(sqf.read(&mut sq).unwrap());
        assert_eq!(sq.name, "7LESS_DROME");
        assert_eq!(sq.acc, "P13368");
        // Multi-line UniProt DE: Easel (esl_sqio_ascii.c) strips only the 5-char
        // "DE   " prefix and trailing whitespace, preserving the continuation
        // line's leading whitespace, then esl_sq_AppendDesc joins with a single
        // space. The 7LESS_DROME record is:
        //   DE   RecName: Full=Protein sevenless;
        //   DE            EC=2.7.10.1;
        // The continuation keeps 9 leading spaces (12 spaces after "DE" minus
        // the 3 prefix spaces) and AppendDesc adds 1 separator space => 10
        // spaces before "EC". Verified byte-for-byte against C phmmer.
        assert_eq!(
            sq.desc,
            "RecName: Full=Protein sevenless;          EC=2.7.10.1;"
        );
        assert!(
            sq.n > 2500,
            "7LESS_DROME should be >2500 residues, got {}",
            sq.n
        );
    }

    #[test]
    fn test_read_globins() {
        let abc = Alphabet::amino();
        let mut sqf = open_seq_file(
            Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/hmmer/tutorial/globins45.fa"
            )),
            &abc,
        )
        .unwrap();

        let mut sq = Sequence::new();
        let mut count = 0;
        while sqf.read(&mut sq).unwrap() {
            count += 1;
            assert!(
                sq.n > 100,
                "Globin seq should be >100 residues, got {}",
                sq.n
            );
            sq.reuse();
        }
        assert!(
            count >= 40,
            "Should read ~45 globin sequences, got {}",
            count
        );
    }

    fn read_fasta_text(text: &str) -> HmmerResult<Sequence> {
        let abc = Alphabet::amino();
        let mut sqf = SeqFile::new(text.as_bytes(), abc);
        let mut sq = Sequence::new();
        sqf.read(&mut sq)?;
        Ok(sq)
    }

    fn read_err(text: &[u8], format: Option<SequenceFormat>) -> SeqFileError {
        let mut sqf = SeqFile::new(text, Alphabet::amino());
        if let Some(f) = format {
            sqf = sqf.with_format(f);
        }
        let mut sq = Sequence::new();
        loop {
            match sqf.read(&mut sq) {
                Ok(true) => continue,
                Ok(false) => panic!("no error"),
                Err(HmmerError::SeqFile(e)) => return *e,
                Err(e) => panic!("{e}"),
            }
        }
    }

    #[test]
    fn test_read_fasta_rejects_hash_digit_and_dash() {
        assert_eq!(
            read_err(b">seq\nAC#D\n", None).message,
            "Line 2: illegal character #"
        );
        assert_eq!(
            read_err(b">seq\nACDE\nACD1EF\n", None).message,
            "Line 3: illegal character 1"
        );
        let e = read_err(b">seq\nAC-D\n", None);
        assert_eq!(e.message, "Line 2: illegal character -");
        assert_eq!(e.kind, SeqFileErrorKind::Parse);
        assert_eq!(e.exit_status(), 7);
    }

    #[test]
    fn test_read_fasta_accepts_dot_underscore_and_tilde() {
        // C's digital FASTA input map inherits the alphabet's: '.' and '_'
        // are gaps and '~' is missing data, all stored; only '-' is illegal.
        assert_eq!(read_fasta_text(">seq\nAC.DEF\n").unwrap().n, 6);
        assert_eq!(read_fasta_text(">seq\nAC_DEF\n").unwrap().n, 6);
        assert_eq!(read_fasta_text(">seq\nAC~DEF\n").unwrap().n, 6);
    }

    #[test]
    fn test_read_fasta_accepts_nonresidue_star() {
        let sq = read_fasta_text(">seq\nAC*D\n").unwrap();
        assert_eq!(sq.n, 4);
    }

    #[test]
    fn test_read_fasta_ignores_whitespace() {
        let sq = read_fasta_text(">seq\nAC D\tEF\n").unwrap();
        assert_eq!(sq.n, 5);
    }

    #[test]
    fn test_read_fasta_truncates_description_at_ctrl_a() {
        let sq = read_fasta_text(">seq first description\x01second record title\nACDE\n").unwrap();
        assert_eq!(sq.name, "seq");
        assert_eq!(sq.desc, "first description");
    }

    #[test]
    fn test_read_fasta_errors_carry_c_lines() {
        let e = read_err(b">a\nACDE\n>\nACDE\n", None);
        assert_eq!(e.message, "Line 3: no FASTA name found");
        let e = read_err(b"garbage\n>a\nACDE\n", Some(SequenceFormat::Fasta));
        assert_eq!(
            e.message,
            "Line 1: unexpected char g; expected FASTA to start with >"
        );
    }

    #[test]
    fn test_read_fasta_accepts_empty_record() {
        let sq = read_fasta_text(">empty\n").unwrap();
        assert_eq!(sq.name, "empty");
        assert_eq!(sq.n, 0);
        assert_eq!(sq.dsq, vec![DSQ_SENTINEL, DSQ_SENTINEL]);
    }

    #[test]
    fn test_read_fasta_accepts_empty_record_before_next_header() {
        let abc = Alphabet::amino();
        let mut reader = SeqFile::new(&b">empty\n>seq\nACD\n"[..], abc);
        let mut sq = Sequence::new();

        assert!(reader.read(&mut sq).unwrap());
        assert_eq!(sq.name, "empty");
        assert_eq!(sq.n, 0);

        assert!(reader.read(&mut sq).unwrap());
        assert_eq!(sq.name, "seq");
        assert_eq!(sq.n, 3);
    }

    #[test]
    fn test_read_genbank_definition_and_version() {
        // As Easel: only the DEFINITION line itself is the description, and
        // the VERSION line gives the accession.
        let genbank = b"LOCUS       seq1 4 bp DNA\nDEFINITION  first line\n            second line\nACCESSION   ABC123\nVERSION     ABC123.1\nORIGIN\n        1 acgt\n//\n";
        let abc = Alphabet::dna();
        let mut reader = SeqFile::new(&genbank[..], abc);
        let mut sq = Sequence::new();
        assert!(reader.read(&mut sq).unwrap());
        assert_eq!(sq.name, "seq1");
        assert_eq!(sq.desc, "first line");
        assert_eq!(sq.acc, "ABC123.1");
        assert_eq!(sq.n, 4);
    }

    #[test]
    fn test_read_genbank_with_asserted_format() {
        let genbank = b"LOCUS       seq1 4 bp DNA\nORIGIN\n        1 acgt\n//\n";
        let abc = Alphabet::dna();
        let mut reader = SeqFile::new(&genbank[..], abc).with_format(SequenceFormat::GenBank);
        let mut sq = Sequence::new();
        assert!(reader.read(&mut sq).unwrap());
        assert_eq!(sq.name, "seq1");
        assert_eq!(sq.n, 4);
    }

    #[test]
    fn test_truncated_embl_record_fails_as_in_c() {
        let embl = b"ID   seq1 standard;\nSQ   \n     acgt\n";
        let e = read_err(embl, None);
        assert_eq!(e.message, "Unexpected EOF; file truncated?");
        let mut sqf = SeqFile::new(&embl[..], Alphabet::dna()).with_window_reads();
        let mut sq = Sequence::new();
        match sqf.read(&mut sq) {
            Err(HmmerError::SeqFile(e)) => {
                assert_eq!(e.message, "Premature EOF before end of seq record")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn test_read_stockholm_autodetects_without_asserted_format() {
        let stockholm = b"# STOCKHOLM 1.0\nseq1 ACDE\nseq2 A-D-\n//\n";
        let abc = Alphabet::amino();
        let mut reader = SeqFile::new(&stockholm[..], abc);
        let mut sq = Sequence::new();
        assert!(reader.read(&mut sq).unwrap());
        assert_eq!(sq.name, "seq1");
        assert_eq!(sq.n, 4);
        assert!(reader.read(&mut sq).unwrap());
        assert_eq!(sq.name, "seq2");
        assert_eq!(sq.n, 2);
        assert!(!reader.read(&mut sq).unwrap());
    }

    #[test]
    fn test_asserted_format_rejects_other_record_start() {
        let uniprot = b"ID   seq1\nSQ   SEQUENCE 4 AA;\nACDE\n//\n";
        let e = read_err(uniprot, Some(SequenceFormat::Fasta));
        assert_eq!(
            e.message,
            "Line 1: unexpected char I; expected FASTA to start with >"
        );
    }

    #[test]
    fn test_guess_alphabet_reads_first_window_then_rewinds() {
        let mut sqf = SeqFile::new(&b">a\nACGTACGTACGTACGT\n>b\nACGT\n"[..], Alphabet::dna());
        assert_eq!(sqf.guess_alphabet().unwrap(), AlphabetType::Dna);
        let mut sq = Sequence::new();
        assert!(sqf.read(&mut sq).unwrap());
        assert_eq!((sq.name.as_str(), sq.n), ("a", 16));
        assert!(sqf.read(&mut sq).unwrap());
        assert!(!sqf.read(&mut sq).unwrap());
    }
}
