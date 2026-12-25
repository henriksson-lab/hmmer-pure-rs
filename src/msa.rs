//! Multiple Sequence Alignment (MSA) I/O.

use crate::alphabet::AlphabetType;
use crate::alphabet::{Alphabet, Dsq, DSQ_IGNORED, DSQ_ILLEGAL};
use crate::errors::{HmmerError, HmmerResult};
use crate::output::pad_right;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

pub(crate) mod msafile;
pub use msafile::{MsaFile, MsaFileError, MsaFileErrorKind};

const MAX_TEXT_MSA_BYTES: usize = 512 * 1024 * 1024;

fn read_text_msa_to_string<R: Read>(reader: &mut R) -> HmmerResult<String> {
    read_text_msa_to_string_with_limit(reader, MAX_TEXT_MSA_BYTES)
}

fn read_text_msa_to_string_with_limit<R: Read>(
    reader: &mut R,
    limit: usize,
) -> HmmerResult<String> {
    let mut bytes = Vec::new();
    let max_read = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    reader
        .take(max_read)
        .read_to_end(&mut bytes)
        .map_err(HmmerError::Io)?;
    if bytes.len() > limit {
        return Err(HmmerError::Format(format!(
            "MSA input exceeds {} bytes",
            limit
        )));
    }
    String::from_utf8(bytes)
        .map_err(|e| HmmerError::Format(format!("invalid UTF-8 in MSA input: {e}")))
}

/// Stockholm model-specific bit score cutoffs from `#=GF GA/TC/NC`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[non_exhaustive]
pub struct StockholmCutoffs {
    pub ga: Option<[f32; 2]>,
    pub tc: Option<[f32; 2]>,
    pub nc: Option<[f32; 2]>,
}

/// A multiple sequence alignment.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Msa {
    /// Alignment name (from #=GF ID)
    pub name: String,
    /// Alignment accession (from #=GF AC)
    pub acc: Option<String>,
    /// Alignment description (from #=GF DE)
    pub desc: Option<String>,
    /// Alignment author/provenance (from #=GF AU)
    pub author: Option<String>,
    /// Sequence names
    pub sqname: Vec<String>,
    /// Per-sequence accessions (`#=GS <seq> AC`)
    pub sqacc: Vec<String>,
    /// Per-sequence descriptions (`#=GS <seq> DE`)
    pub sqdesc: Vec<String>,
    /// Per-sequence relative weights (`#=GS <seq> WT`) if supplied.
    pub weights: Option<Vec<f64>>,
    /// Aligned sequences (text, with gap characters)
    pub aseq: Vec<Vec<u8>>,
    /// Per-sequence posterior probability annotation (`#=GR <seq> PP`)
    pub pp: Vec<Option<Vec<u8>>>,
    /// Number of sequences
    pub nseq: usize,
    /// Alignment length (columns)
    pub alen: usize,
    /// Reference annotation (#=GC RF)
    pub rf: Option<Vec<u8>>,
    /// Model mask annotation (#=GC MM)
    pub mm: Option<Vec<u8>>,
    /// Consensus secondary structure annotation (#=GC SS_cons)
    pub ss_cons: Option<Vec<u8>>,
    /// Consensus surface accessibility annotation (#=GC SA_cons)
    pub sa_cons: Option<Vec<u8>>,
    /// Consensus posterior probability annotation (#=GC PP_cons)
    pub pp_cons: Option<Vec<u8>>,
    /// Model-specific bit-score cutoffs (`#=GF GA/TC/NC`); `hmmbuild`
    /// copies them into the model.
    pub cutoffs: StockholmCutoffs,
}

/// A parsed Stockholm alignment plus the original body lines needed for
/// metadata-preserving round trips.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StockholmMsa {
    pub msa: Msa,
    pub body_lines: Vec<String>,
}

impl Msa {
    /// Build an alignment from named, aligned rows held in memory: the
    /// counterpart of reading an aligned FASTA file. Rows hold aligned text
    /// with gap characters (`-` or `.`); all must have the same length.
    ///
    /// ```
    /// use hmmer_pure_rs::msa::Msa;
    /// let msa = Msa::from_rows("example", [("s1", "ACDE-F"), ("s2", "AC-EGF")])?;
    /// assert_eq!((msa.nseq, msa.alen), (2, 6));
    /// # Ok::<(), hmmer_pure_rs::errors::HmmerError>(())
    /// ```
    ///
    /// Returns [`HmmerError::InvalidArg`] for no rows, rows of different
    /// lengths, or empty rows.
    pub fn from_rows<N, S>(
        name: impl Into<String>,
        rows: impl IntoIterator<Item = (N, S)>,
    ) -> HmmerResult<Msa>
    where
        N: Into<String>,
        S: AsRef<[u8]>,
    {
        let (sqname, aseq): (Vec<String>, Vec<Vec<u8>>) = rows
            .into_iter()
            .map(|(n, s)| (n.into(), s.as_ref().to_vec()))
            .unzip();
        if sqname.is_empty() {
            return Err(HmmerError::InvalidArg("alignment has no rows".into()));
        }
        if aseq[0].is_empty() {
            return Err(HmmerError::InvalidArg("alignment rows are empty".into()));
        }
        if let Some((name, row)) = sqname
            .iter()
            .zip(&aseq)
            .find(|(_, r)| r.len() != aseq[0].len())
        {
            return Err(HmmerError::InvalidArg(format!(
                "row {name} has aligned length {}, expected {}",
                row.len(),
                aseq[0].len()
            )));
        }
        let sqdesc = vec![String::new(); sqname.len()];
        msa_from_rows("in-memory", name.into(), sqname, sqdesc, aseq)
    }

    /// C: esl_msa_GuessAlphabet (hmmer/easel/esl_msa.c)
    ///
    /// Guess the alphabet from the residues: classify each sequence (its
    /// first 10,000 letters); if they agree (DNA and RNA votes together count
    /// as DNA), that is the answer; otherwise judge the composition of the
    /// whole alignment (first 10,000 letters). `None` when undecided.
    pub fn guess_alphabet(&self) -> Option<AlphabetType> {
        let count = |row: &[u8], ct: &mut [i64; 26], n: &mut usize| {
            for &c in row {
                if c.is_ascii_alphabetic() {
                    ct[(c.to_ascii_uppercase() - b'A') as usize] += 1;
                    *n += 1;
                    if *n > 10_000 {
                        break;
                    }
                }
            }
        };
        let (mut namino, mut ndna, mut nrna) = (0usize, 0usize, 0usize);
        for row in &self.aseq {
            let (mut ct, mut n) = ([0i64; 26], 0usize);
            count(row, &mut ct, &mut n);
            match crate::alphabet::guess_alphabet_from_counts(&ct) {
                Some(AlphabetType::Amino) => namino += 1,
                Some(AlphabetType::Dna) => ndna += 1,
                Some(AlphabetType::Rna) => nrna += 1,
                _ => {}
            }
        }
        let voted = if namino > 0 && ndna + nrna == 0 {
            Some(AlphabetType::Amino)
        } else if ndna > 0 && nrna + namino == 0 {
            Some(AlphabetType::Dna)
        } else if nrna > 0 && ndna + namino == 0 {
            Some(AlphabetType::Rna)
        } else if ndna + nrna > 0 && namino == 0 {
            Some(AlphabetType::Dna)
        } else {
            None
        };
        if voted.is_some() {
            return voted;
        }
        let (mut ct, mut n) = ([0i64; 26], 0usize);
        for row in &self.aseq {
            count(row, &mut ct, &mut n);
            if n > 10_000 {
                break;
            }
        }
        crate::alphabet::guess_alphabet_from_counts(&ct)
    }

    /// Validate that every stored alignment character can be digitized by
    /// `abc`. Gap characters are accepted explicitly because aligned MSA text
    /// maps them to the alphabet gap code before normal symbol digitization.
    ///
    /// Returns a format error identifying the first unsupported symbol and its
    /// sequence name. Does not mutate or digitize the alignment. Because the
    /// fields are public, it also checks the shape the model builder relies
    /// on: `nseq` names and rows, every row and every present column
    /// annotation (`rf`, `mm`, `ss_cons`, `sa_cons`, `pp_cons`, `pp`) `alen`
    /// long, and one weight per sequence when weights are given.
    pub fn validate_digitizable(&self, abc: &Alphabet) -> HmmerResult<()> {
        self.validate_shape()?;
        for (idx, seq) in self.aseq.iter().enumerate() {
            for &ch in seq {
                if ch == b'-' || ch == b'.' {
                    continue;
                }
                let code = abc.digitize_symbol(ch);
                // Ignored symbols (whitespace) are invalid inside an aligned
                // row, as in Easel's esl_abc_ValidateSeq: `digitize` would
                // drop them and leave the row shorter than `alen`.
                if code == DSQ_ILLEGAL || code == DSQ_IGNORED {
                    let display = if ch.is_ascii_graphic() || ch == b' ' {
                        (ch as char).to_string()
                    } else {
                        format!("\\x{ch:02x}")
                    };
                    let name = self.sqname.get(idx).map(String::as_str).unwrap_or("?");
                    return Err(HmmerError::Format(format!(
                        "Stockholm sequence {name} contains illegal symbol '{display}'"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Check that the alignment's parallel vectors and column annotations
    /// agree with `nseq` and `alen` (see [`Self::validate_digitizable`]).
    fn validate_shape(&self) -> HmmerResult<()> {
        let nseq = self.nseq;
        if self.sqname.len() != nseq || self.aseq.len() != nseq {
            return Err(HmmerError::Format(format!(
                "alignment has {} names and {} rows for {nseq} sequences",
                self.sqname.len(),
                self.aseq.len()
            )));
        }
        let alen = self.alen;
        for (name, row) in self.sqname.iter().zip(&self.aseq) {
            if row.len() != alen {
                return Err(HmmerError::Format(format!(
                    "sequence {name} has aligned length {}, expected {alen}",
                    row.len()
                )));
            }
        }
        if let Some(w) = &self.weights {
            if w.len() != nseq {
                return Err(HmmerError::Format(format!(
                    "alignment has {} weights for {nseq} sequences",
                    w.len()
                )));
            }
        }
        let columns = [
            ("RF", &self.rf),
            ("MM", &self.mm),
            ("SS_cons", &self.ss_cons),
            ("SA_cons", &self.sa_cons),
            ("PP_cons", &self.pp_cons),
        ];
        for (tag, line) in columns {
            if let Some(line) = line {
                if line.len() != alen {
                    return Err(HmmerError::Format(format!(
                        "#=GC {tag} annotation has length {}, expected {alen}",
                        line.len()
                    )));
                }
            }
        }
        for (name, pp) in self.sqname.iter().zip(&self.pp) {
            if let Some(pp) = pp {
                if pp.len() != alen {
                    return Err(HmmerError::Format(format!(
                        "#=GR {name} PP annotation has length {}, expected {alen}",
                        pp.len()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Digitize a text-mode alignment into Easel-style digital rows
    /// (port of `esl_msa_Digitize`, returning the rows instead of
    /// mutating in place).
    ///
    /// Each row is 1-based with `DSQ_SENTINEL` bytes flanking the
    /// alignment columns. Aligned gap characters (`-` or `.`) are mapped
    /// to the alphabet's gap code; symbols that the alphabet ignores
    /// (e.g. whitespace) are skipped silently.
    ///
    /// Call [`Self::validate_digitizable`] first for untrusted input: this
    /// method preserves illegal-symbol codes rather than returning an error.
    /// Rows remain aligned and contain gap codes; they are not ungapped
    /// sequences suitable for direct target scoring.
    pub fn digitize(&self, abc: &Alphabet) -> Vec<Vec<Dsq>> {
        let gap = abc.gap_code();
        self.aseq
            .iter()
            .map(|seq| {
                let mut dsq = Vec::with_capacity(self.alen + 2);
                dsq.push(crate::alphabet::DSQ_SENTINEL);
                for &ch in seq {
                    if ch == b'-' || ch == b'.' {
                        dsq.push(gap);
                    } else {
                        let code = abc.digitize_symbol(ch);
                        if code != crate::alphabet::DSQ_IGNORED {
                            dsq.push(code);
                        }
                    }
                }
                dsq.push(crate::alphabet::DSQ_SENTINEL);
                dsq
            })
            .collect()
    }
}

/// Compute the Easel 32-bit alignment checksum (`esl_msa_Checksum`).
///
/// Considers only alignment data (digital symbols, columns 1..alen of every
/// sequence), so two MSAs with identical columns but different annotation
/// hash the same. Used to verify that an alignment matches a known
/// reference, e.g. when `hmmalign --mapali` is mapping new sequences onto
/// the seed alignment an HMM was built from. Implements the variant of
/// Jenkins' hash from `esl_keyhash`.
///
/// `abc` must be the alphabet used to interpret the alignment. Annotation
/// and sequence names do not affect the checksum; alphabet choice and
/// sequence order do. This is a compatibility checksum, not a cryptographic hash.
pub fn checksum(msa: &Msa, abc: &Alphabet) -> u32 {
    let mut val = 0u32;
    for row in msa.digitize(abc) {
        for &sym in row.iter().skip(1).take(msa.alen) {
            val = val.wrapping_add(sym as u32);
            val = val.wrapping_add(val << 10);
            val ^= val >> 6;
        }
    }
    val = val.wrapping_add(val << 3);
    val ^= val >> 11;
    val = val.wrapping_add(val << 15);
    val
}

/// Read every Stockholm alignment in `path` (convenience wrapper that opens
/// the file and dispatches to [`read_stockholm_from_reader`]).
///
/// Returns alignments in file order, with an empty vector when no alignment
/// blocks are found. Paths are opened directly without gzip decompression.
/// I/O failures and malformed alignment records return errors. Rows remain
/// text; no biological alphabet is inferred or validated here.
pub fn read_stockholm(path: &Path) -> HmmerResult<Vec<Msa>> {
    Ok(read_stockholm_preserved(path)?
        .into_iter()
        .map(|stockholm| stockholm.msa)
        .collect())
}

/// Read every Stockholm alignment in `path`, preserving original body lines
/// alongside parsed MSA fields.
///
/// Returns alignments in file order, with an empty vector when no alignment
/// blocks are found. Paths are opened directly without gzip decompression.
/// I/O failures and malformed alignment records return errors. Rows remain
/// text; no biological alphabet is inferred or validated here.
pub fn read_stockholm_preserved(path: &Path) -> HmmerResult<Vec<StockholmMsa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let reader = BufReader::new(file);
    read_stockholm_preserved_from_reader(reader)
}

/// Read one aligned FASTA/AFA alignment from `path`.
///
/// Returns a one-element vector whose alignment name is derived from the
/// file stem. Does not decompress gzip input. I/O failures, invalid UTF-8,
/// input larger than 512 MiB, and malformed alignment data return errors.
/// Rows are stored as aligned text; choose an alphabet and validate or
/// digitize them separately with [`Msa::validate_digitizable`].
pub fn read_afa(path: &Path) -> HmmerResult<Vec<Msa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    read_afa_from_reader(&mut reader, alignment_name_from_path(path))
}

/// Read one aligned FASTA/AFA alignment from an open reader.
///
/// Reads the remaining stream to EOF and returns a one-element vector.
/// `alignment_name` supplies the resulting MSA name. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Output rows are text, not digital sequences; validate against
/// an alphabet separately with [`Msa::validate_digitizable`].
pub fn read_afa_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(vec![parse_afa_alignment(&text, alignment_name)?])
}

/// Read one A2M alignment from `path`.
///
/// Returns a one-element vector whose alignment name is derived from the
/// file stem. Does not decompress gzip input. I/O failures, invalid UTF-8,
/// input larger than 512 MiB, and malformed alignment data return errors.
/// Rows are stored as aligned text; choose an alphabet and validate or
/// digitize them separately with [`Msa::validate_digitizable`].
pub fn read_a2m(path: &Path) -> HmmerResult<Vec<Msa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    read_a2m_from_reader(&mut reader, alignment_name_from_path(path))
}

/// Read one A2M alignment from an open reader.
///
/// A2M marks consensus columns with uppercase residues or `-`; lowercase
/// residues are inserts, and `.` insert-column placeholders are ignored.
/// Rows may therefore have unequal raw lengths as long as they contain the
/// same number of consensus columns.
///
/// Reads the remaining stream to EOF and returns a one-element vector.
/// `alignment_name` supplies the resulting MSA name. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Output rows are text, not digital sequences; validate against
/// an alphabet separately with [`Msa::validate_digitizable`].
pub fn read_a2m_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(vec![parse_a2m_alignment(&text, alignment_name)?])
}

/// Read one PSIBLAST alignment from `path`.
///
/// Returns a one-element vector whose alignment name is derived from the
/// file stem. Does not decompress gzip input. I/O failures, invalid UTF-8,
/// input larger than 512 MiB, and malformed alignment data return errors.
/// Rows are stored as aligned text; choose an alphabet and validate or
/// digitize them separately with [`Msa::validate_digitizable`].
pub fn read_psiblast(path: &Path) -> HmmerResult<Vec<Msa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    read_psiblast_from_reader(&mut reader, alignment_name_from_path(path))
}

/// Read one PSIBLAST alignment from an open reader.
///
/// Reads the remaining stream to EOF and returns a one-element vector.
/// `alignment_name` supplies the resulting MSA name. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Output rows are text, not digital sequences; validate against
/// an alphabet separately with [`Msa::validate_digitizable`].
pub fn read_psiblast_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(vec![parse_psiblast_alignment(&text, alignment_name)?])
}

/// Read one CLUSTAL/CLUSTAL-like alignment from `path`.
///
/// Returns a one-element vector whose alignment name is derived from the
/// file stem. Does not decompress gzip input. I/O failures, invalid UTF-8,
/// input larger than 512 MiB, and malformed alignment data return errors.
/// Rows are stored as aligned text; choose an alphabet and validate or
/// digitize them separately with [`Msa::validate_digitizable`].
pub fn read_clustal(path: &Path) -> HmmerResult<Vec<Msa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    read_clustal_from_reader(&mut reader, alignment_name_from_path(path))
}

/// Read one CLUSTAL/CLUSTAL-like alignment from an open reader.
///
/// Reads the remaining stream to EOF and returns a one-element vector.
/// `alignment_name` supplies the resulting MSA name. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Output rows are text, not digital sequences; validate against
/// an alphabet separately with [`Msa::validate_digitizable`].
pub fn read_clustal_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(vec![parse_clustal_alignment(&text, alignment_name, false)?])
}

/// Read one CLUSTAL-like alignment (MUSCLE, MAFFT and other programs' CLUSTAL
/// output, whose header need not start with `CLUSTAL`) from an open reader.
///
/// As [`read_clustal_from_reader`] otherwise.
pub fn read_clustal_like_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(vec![parse_clustal_alignment(&text, alignment_name, true)?])
}

/// Read one SELEX alignment from `path`.
///
/// Returns a one-element vector whose alignment name is derived from the
/// file stem, or an empty vector when the file holds no alignment block
/// (only blank and comment lines). `#=RF`, `#=CS` and `#=MM` lines fill
/// [`Msa::rf`], [`Msa::ss_cons`] and [`Msa::mm`]; spaces in sequence lines
/// are gaps (`.`). Does not decompress gzip input. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Rows are stored as aligned text; choose an alphabet and validate
/// or digitize them separately with [`Msa::validate_digitizable`].
pub fn read_selex(path: &Path) -> HmmerResult<Vec<Msa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    read_selex_from_reader(&mut reader, alignment_name_from_path(path))
}

/// Read one SELEX alignment from an open reader.
///
/// Reads the remaining stream to EOF and returns a one-element vector, or
/// an empty one when the input holds no alignment block; as [`read_selex`]
/// otherwise. `alignment_name` supplies the resulting MSA name. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Output rows are text, not digital sequences; validate against
/// an alphabet separately with [`Msa::validate_digitizable`].
pub fn read_selex_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(parse_selex_alignment(&text, alignment_name)?
        .into_iter()
        .collect())
}

/// Read one interleaved PHYLIP alignment from `path`.
///
/// Returns a one-element vector whose alignment name is derived from the
/// file stem. Does not decompress gzip input. I/O failures, invalid UTF-8,
/// input larger than 512 MiB, and malformed alignment data return errors.
/// Rows are stored as aligned text; choose an alphabet and validate or
/// digitize them separately with [`Msa::validate_digitizable`].
pub fn read_phylip(path: &Path) -> HmmerResult<Vec<Msa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    read_phylip_from_reader(&mut reader, alignment_name_from_path(path))
}

/// Read one interleaved PHYLIP alignment from an open reader.
///
/// Reads the remaining stream to EOF and returns a one-element vector.
/// `alignment_name` supplies the resulting MSA name. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Output rows are text, not digital sequences; validate against
/// an alphabet separately with [`Msa::validate_digitizable`].
pub fn read_phylip_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(vec![parse_interleaved_phylip_alignment(
        &text,
        alignment_name,
    )?])
}

/// Read one sequential PHYLIP alignment from `path`.
///
/// Returns a one-element vector whose alignment name is derived from the
/// file stem. Does not decompress gzip input. I/O failures, invalid UTF-8,
/// input larger than 512 MiB, and malformed alignment data return errors.
/// Rows are stored as aligned text; choose an alphabet and validate or
/// digitize them separately with [`Msa::validate_digitizable`].
pub fn read_phylips(path: &Path) -> HmmerResult<Vec<Msa>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    read_phylips_from_reader(&mut reader, alignment_name_from_path(path))
}

/// Read one sequential PHYLIP alignment from an open reader.
///
/// Reads the remaining stream to EOF and returns a one-element vector.
/// `alignment_name` supplies the resulting MSA name. I/O failures, invalid
/// UTF-8, input larger than 512 MiB, and malformed alignment data return
/// errors. Output rows are text, not digital sequences; validate against
/// an alphabet separately with [`Msa::validate_digitizable`].
pub fn read_phylips_from_reader<R: Read>(
    reader: &mut R,
    alignment_name: String,
) -> HmmerResult<Vec<Msa>> {
    let text = read_text_msa_to_string(reader)?;
    Ok(vec![parse_sequential_phylip_alignment(
        &text,
        alignment_name,
    )?])
}

fn parse_afa_alignment(text: &str, alignment_name: String) -> HmmerResult<Msa> {
    let mut sqname = Vec::new();
    let mut sqdesc = Vec::new();
    let mut aseq: Vec<Vec<u8>> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut current_desc = String::new();
    let mut current_seq = Vec::new();

    for (line_idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(';') {
            continue;
        }
        if let Some(header) = trimmed.strip_prefix('>') {
            if header.trim().is_empty() {
                return Err(HmmerError::Format(format!(
                    "aligned FASTA record at line {} has an empty name",
                    line_idx + 1
                )));
            }
            flush_afa_record(
                &mut current_name,
                &mut current_desc,
                &mut current_seq,
                &mut sqname,
                &mut sqdesc,
                &mut aseq,
            )?;
            let mut fields = header.trim().splitn(2, char::is_whitespace);
            current_name = fields.next().map(str::to_string);
            current_desc = fields.next().unwrap_or("").trim().to_string();
            continue;
        }
        if current_name.is_none() {
            return Err(HmmerError::Format(format!(
                "aligned FASTA sequence data before first header at line {}",
                line_idx + 1
            )));
        }
        for raw in trimmed.bytes() {
            if !raw.is_ascii_whitespace() {
                current_seq.push(raw);
            }
        }
    }

    flush_afa_record(
        &mut current_name,
        &mut current_desc,
        &mut current_seq,
        &mut sqname,
        &mut sqdesc,
        &mut aseq,
    )?;
    if sqname.is_empty() {
        return Err(HmmerError::Format(
            "aligned FASTA alignment contains no records".to_string(),
        ));
    }
    let alen = aseq[0].len();
    for (name, seq) in sqname.iter().zip(&aseq) {
        if seq.len() != alen {
            return Err(HmmerError::Format(format!(
                "aligned FASTA sequence {name} has aligned length {}, expected {alen}",
                seq.len()
            )));
        }
    }
    let nseq = sqname.len();
    Ok(Msa {
        name: alignment_name,
        acc: None,
        desc: None,
        author: None,
        sqname,
        sqacc: vec![String::new(); nseq],
        sqdesc,
        weights: None,
        aseq,
        pp: vec![None; nseq],
        nseq,
        alen,
        rf: None,
        mm: None,
        ss_cons: None,
        sa_cons: None,
        pp_cons: None,
        cutoffs: StockholmCutoffs::default(),
    })
}

struct A2mRecord {
    name: String,
    desc: String,
    inserts: Vec<Vec<u8>>,
    consensus: Vec<u8>,
}

fn parse_a2m_alignment(text: &str, alignment_name: String) -> HmmerResult<Msa> {
    let mut records = Vec::<A2mRecord>::new();
    let mut current_name: Option<String> = None;
    let mut current_desc = String::new();
    let mut current_raw = Vec::new();

    for (line_idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(';') {
            continue;
        }
        if let Some(header) = trimmed.strip_prefix('>') {
            if header.trim().is_empty() {
                return Err(HmmerError::Format(format!(
                    "A2M record at line {} has an empty name",
                    line_idx + 1
                )));
            }
            flush_a2m_record(
                &mut current_name,
                &mut current_desc,
                &mut current_raw,
                &mut records,
            )?;
            let mut fields = header.trim().splitn(2, char::is_whitespace);
            current_name = fields.next().map(str::to_string);
            current_desc = fields.next().unwrap_or("").trim().to_string();
            continue;
        }
        if current_name.is_none() {
            return Err(HmmerError::Format(format!(
                "A2M sequence data before first header at line {}",
                line_idx + 1
            )));
        }
        for raw in trimmed.bytes() {
            if !raw.is_ascii_whitespace() {
                current_raw.push(raw);
            }
        }
    }

    flush_a2m_record(
        &mut current_name,
        &mut current_desc,
        &mut current_raw,
        &mut records,
    )?;
    if records.is_empty() {
        return Err(HmmerError::Format(
            "A2M alignment contains no records".to_string(),
        ));
    }

    // Easel accepts an A2M alignment with no consensus (upper-case or '-')
    // columns: every column is then an insert column.
    let ncons = records[0].consensus.len();
    for record in &records {
        if record.consensus.len() != ncons {
            return Err(HmmerError::Format(format!(
                "A2M sequence {} has {} consensus columns, expected {ncons}",
                record.name,
                record.consensus.len()
            )));
        }
    }

    let mut insert_widths = vec![0usize; ncons + 1];
    for record in &records {
        for (idx, insert) in record.inserts.iter().enumerate() {
            insert_widths[idx] = insert_widths[idx].max(insert.len());
        }
    }

    let alen = ncons + insert_widths.iter().sum::<usize>();
    let mut rf = Vec::with_capacity(alen);
    for (idx, &width) in insert_widths.iter().enumerate().take(ncons + 1) {
        rf.extend(std::iter::repeat_n(b'.', width));
        if idx < ncons {
            rf.push(b'x');
        }
    }

    let mut sqname = Vec::with_capacity(records.len());
    let mut sqdesc = Vec::with_capacity(records.len());
    let mut aseq = Vec::with_capacity(records.len());
    for record in records {
        let mut row = Vec::with_capacity(alen);
        for (idx, &width) in insert_widths.iter().enumerate().take(ncons + 1) {
            let insert = &record.inserts[idx];
            row.extend_from_slice(insert);
            // Insert (non-consensus) gap columns use '.' in A2M; C
            // `esl_msafile_a2m.c` emits '.' here (consensus gaps use '-').
            row.extend(std::iter::repeat_n(b'.', width - insert.len()));
            if idx < ncons {
                row.push(record.consensus[idx]);
            }
        }
        sqname.push(record.name);
        sqdesc.push(record.desc);
        aseq.push(row);
    }
    let nseq = sqname.len();
    Ok(Msa {
        name: alignment_name,
        acc: None,
        desc: None,
        author: None,
        sqname,
        sqacc: vec![String::new(); nseq],
        sqdesc,
        weights: None,
        aseq,
        pp: vec![None; nseq],
        nseq,
        alen,
        rf: Some(rf),
        mm: None,
        ss_cons: None,
        sa_cons: None,
        pp_cons: None,
        cutoffs: StockholmCutoffs::default(),
    })
}

/// C: esl_msafile_psiblast_Read (hmmer/easel/esl_msafile_psiblast.c), text
/// mode
///
/// Blocks separated by blank lines; each block holds every sequence, in the
/// first block's order, with the residues starting and ending in the same
/// columns. Uppercase residues mark consensus columns and lowercase ones
/// inserts, which sets the `#=RF` line (`x`/`.`; `-` where only gaps).
fn parse_psiblast_alignment(text: &str, alignment_name: String) -> HmmerResult<Msa> {
    let fail = |line: usize, msg: String| HmmerError::Format(format!("line {line}: {msg}"));
    let is_blank = |l: &[u8]| l.iter().all(|&c| c == b' ' || c == b'\t');
    let lines: Vec<&[u8]> = text.lines().map(str::as_bytes).collect();
    let mut i = 0;
    while i < lines.len() && is_blank(lines[i]) {
        i += 1;
    }
    if i == lines.len() {
        return Err(HmmerError::Format(
            "PSIBLAST alignment contains no records".to_string(),
        ));
    }
    let mut sqname: Vec<String> = Vec::new();
    let mut aseq: Vec<Vec<u8>> = Vec::new();
    let mut rf: Vec<u8> = Vec::new();
    let mut nblocks = 0usize;
    let mut nseq = 0usize;
    while i < lines.len() {
        let mut idx = 0usize;
        let (mut block_start, mut block_len) = (0usize, 0usize);
        let alen = rf.len();
        while i < lines.len() && !is_blank(lines[i]) {
            let line = lines[i];
            let lineno = i + 1;
            let n = line.len();
            let mut pos = line
                .iter()
                .position(|c| !c.is_ascii_whitespace())
                .unwrap_or(n);
            let name_start = pos;
            pos += 1;
            while pos < n && !line[pos].is_ascii_whitespace() {
                pos += 1;
            }
            let name = &line[name_start..pos.min(n)];
            pos += 1;
            while pos < n && line[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= n {
                return Err(fail(lineno, "invalid alignment line".into()));
            }
            let seq_start = pos;
            let mut end = n - 1;
            while end > 0 && line[end].is_ascii_whitespace() {
                end -= 1;
            }
            let seq = &line[seq_start..=end];
            if idx == 0 {
                block_start = seq_start;
                block_len = seq.len();
                rf.resize(alen + seq.len(), b'-');
            } else if seq_start != block_start {
                return Err(fail(lineno, "sequence start is misaligned".into()));
            } else if seq.len() != block_len {
                return Err(fail(lineno, "sequence end is misaligned".into()));
            }
            for (k, &c) in seq.iter().enumerate() {
                if c.is_ascii_uppercase() {
                    if rf[alen + k] == b'.' {
                        return Err(fail(
                            lineno,
                            format!("unexpected upper case residue (#{} on line)", k + 1),
                        ));
                    }
                    rf[alen + k] = b'x';
                } else if c.is_ascii_lowercase() {
                    if rf[alen + k] == b'x' {
                        return Err(fail(
                            lineno,
                            format!("unexpected lower case residue (#{} on line)", k + 1),
                        ));
                    }
                    rf[alen + k] = b'.';
                }
            }
            let name = String::from_utf8_lossy(name).into_owned();
            if nblocks == 0 {
                sqname.push(name);
                aseq.push(Vec::new());
            } else if sqname.get(idx) != Some(&name) {
                let expected = sqname.get(idx).map_or("", String::as_str);
                return Err(fail(
                    lineno,
                    format!("expected sequence {expected} on this line, but saw {name}"),
                ));
            }
            // The text-mode input map: letters and '-' only, never O/o.
            if seq
                .iter()
                .any(|&c| !(c.is_ascii_alphabetic() || c == b'-') || c == b'O' || c == b'o')
            {
                return Err(fail(
                    lineno,
                    "one or more invalid sequence characters".into(),
                ));
            }
            aseq[idx].extend_from_slice(seq);
            idx += 1;
            i += 1;
        }
        if nblocks == 0 {
            nseq = idx;
        } else if idx != nseq {
            return Err(fail(
                i,
                "last block didn't contain same # of seqs as earlier blocks".into(),
            ));
        }
        nblocks += 1;
        while i < lines.len() && is_blank(lines[i]) {
            i += 1;
        }
    }
    let sqdesc = vec![String::new(); sqname.len()];
    let mut msa = msa_from_rows("PSIBLAST", alignment_name, sqname, sqdesc, aseq)?;
    msa.rf = Some(rf);
    Ok(msa)
}

/// C: esl_msafile_clustal_Read (hmmer/easel/esl_msafile_clustal.c), the
/// header check: the first nonblank line's first word must start with
/// `CLUSTAL` (not for CLUSTAL-like files), and the rest of the line must
/// contain `alignment`.
fn parse_clustal_alignment(
    text: &str,
    alignment_name: String,
    clustal_like: bool,
) -> HmmerResult<Msa> {
    let mut lines = text.lines();
    let Some(header) = lines.find(|line| !line.trim().is_empty()) else {
        return Err(HmmerError::Format(
            "CLUSTAL alignment contains no records".to_string(),
        ));
    };
    let header = header.trim_start_matches([' ', '\t']);
    let (first_word, rest) = header.split_once([' ', '\t']).unwrap_or((header, ""));
    if (!clustal_like && !first_word.starts_with("CLUSTAL")) || !rest.contains("alignment") {
        return Err(HmmerError::Format("missing CLUSTAL header".to_string()));
    }

    let mut order = Vec::<String>::new();
    let mut rows = HashMap::<String, Vec<u8>>::new();
    for (line_idx, line) in lines.enumerate() {
        if line.trim().is_empty() || line.starts_with(char::is_whitespace) {
            continue;
        }
        let mut fields = line.split_whitespace();
        let Some(name) = fields.next() else {
            continue;
        };
        let Some(seq) = fields.next() else {
            return Err(HmmerError::Format(format!(
                "CLUSTAL alignment row at line {} is missing sequence data",
                line_idx + 2
            )));
        };
        if !rows.contains_key(name) {
            order.push(name.to_string());
        }
        rows.entry(name.to_string())
            .or_default()
            .extend_from_slice(seq.as_bytes());
    }

    let mut sqname = Vec::with_capacity(order.len());
    let mut sqdesc = Vec::with_capacity(order.len());
    let mut aseq = Vec::with_capacity(order.len());
    for name in order {
        let seq = rows
            .remove(&name)
            .ok_or_else(|| HmmerError::Format(format!("missing CLUSTAL row for {name}")))?;
        sqname.push(name);
        sqdesc.push(String::new());
        aseq.push(seq);
    }
    msa_from_rows("CLUSTAL", alignment_name, sqname, sqdesc, aseq)
}

/// SELEX line types (C: the `eslSELEX_LINE_*` codes in esl_msafile_selex.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelexLineType {
    Sq,
    Rf,
    Cs,
    Ss,
    Sa,
    Mm,
}

/// The line type a SELEX line's prefix announces (C: the `esl_memstrpfx`
/// tests in selex_first_block and selex_other_block).
fn selex_line_type(line: &[u8]) -> SelexLineType {
    if line.starts_with(b"#=RF") {
        SelexLineType::Rf
    } else if line.starts_with(b"#=MM") {
        SelexLineType::Mm
    } else if line.starts_with(b"#=CS") {
        SelexLineType::Cs
    } else if line.starts_with(b"#=SS") {
        SelexLineType::Ss
    } else if line.starts_with(b"#=SA") {
        SelexLineType::Sa
    } else {
        SelexLineType::Sq
    }
}

/// One line of a SELEX block (C: one row of `ESL_SELEX_BLOCK`): the line
/// without its newline, its 1-based line number, and the leftmost and
/// rightmost positions of its sequence or annotation data (`-1` for none).
struct SelexLine<'a> {
    text: &'a [u8],
    linenum: usize,
    lpos: i64,
    rpos: i64,
}

/// The input lines of a SELEX file, read one at a time as `esl_buffer_GetLine`
/// does: lines end at `\n` or `\r\n`, and a last line needs no newline.
struct SelexInput<'a> {
    lines: Vec<&'a [u8]>,
    next: usize,
}

impl<'a> SelexInput<'a> {
    fn new(text: &'a [u8]) -> Self {
        let mut lines: Vec<&[u8]> = text.split(|&c| c == b'\n').collect();
        if text.is_empty() || text.ends_with(b"\n") {
            lines.pop();
        }
        let lines = lines
            .into_iter()
            .map(|line| line.strip_suffix(b"\r").unwrap_or(line))
            .collect();
        SelexInput { lines, next: 0 }
    }

    /// The next line and its 1-based line number, or `None` at EOF.
    fn get_line(&mut self) -> Option<(usize, &'a [u8])> {
        let line = self.lines.get(self.next).copied()?;
        self.next += 1;
        Some((self.next, line))
    }
}

/// A blank SELEX line: nothing but spaces and tabs.
fn selex_is_blank(line: &[u8]) -> bool {
    line.iter().all(|&c| c == b' ' || c == b'\t')
}

/// A SELEX comment line: `#` but not `#=` at the very start of the line.
fn selex_is_comment(line: &[u8]) -> bool {
    line.starts_with(b"#") && !line.starts_with(b"#=")
}

/// C: selex_ErrorInBlock (hmmer/easel/esl_msafile_selex.c)
///
/// C resets the input to the offending line of the block before failing,
/// so the error is reported at that line; here the error names it after
/// C's message text.
fn selex_error_in_block(line: &SelexLine<'_>, msg: impl std::fmt::Display) -> HmmerError {
    HmmerError::Format(format!("{msg} (at or near line {})", line.linenum))
}

/// C: selex_read_block (hmmer/easel/esl_msafile_selex.c)
///
/// Read the next block: skip blank and comment lines, then take every
/// non-comment line up to a blank line or EOF. Returns `None` at a normal
/// EOF. A block after the first must have `expected_nlines` lines.
fn selex_read_block<'a>(
    input: &mut SelexInput<'a>,
    expected_nlines: Option<usize>,
) -> HmmerResult<Option<Vec<SelexLine<'a>>>> {
    let first = loop {
        let Some((linenum, line)) = input.get_line() else {
            return Ok(None);
        };
        if !selex_is_blank(line) && !selex_is_comment(line) {
            break (linenum, line);
        }
    };

    let mut block = Vec::new();
    let mut linenumber = first.0;
    let mut current = Some(first);
    while let Some((linenum, text)) = current {
        block.push(SelexLine {
            text,
            linenum,
            lpos: -1,
            rpos: -1,
        });
        // Next non-comment line: next line of block, blank (end of block), or EOF.
        current = loop {
            let Some((n, l)) = input.get_line() else {
                break None;
            };
            linenumber = n;
            if !selex_is_comment(l) {
                break Some((n, l));
            }
        };
        if current.is_some_and(|(_, l)| selex_is_blank(l)) {
            break;
        }
    }

    if let Some(nlines) = expected_nlines {
        if nlines != block.len() {
            return Err(HmmerError::Format(format!(
                "expected {nlines} lines in block, saw {} (at or near line {linenumber})",
                block.len()
            )));
        }
    }
    Ok(Some(block))
}

/// `esl_memtok(&p, &n, " \t", ...)` on a whole line: the first token, and
/// the position just past it and the delimiters that follow it.
fn selex_first_token(line: &[u8]) -> Option<(&[u8], usize)> {
    let is_delim = |c: &u8| *c == b' ' || *c == b'\t';
    let so = line.iter().position(|c| !is_delim(c))?;
    let rest = line.get(so..)?;
    let xo = so + rest.iter().position(is_delim).unwrap_or(rest.len());
    let after = line.get(xo..)?;
    let eo = xo
        + after
            .iter()
            .position(|c| !is_delim(c))
            .unwrap_or(after.len());
    Some((line.get(so..xo)?, eo))
}

/// Set a block line's `lpos` (C: `b->lpos[idx]`): the position of its first
/// data character after the name or `#=XX` tag, or `-1` when nothing
/// follows. Returns the name or tag.
fn selex_set_lpos<'a>(line: &mut SelexLine<'a>) -> HmmerResult<&'a [u8]> {
    let text = line.text;
    // A block by definition consists of non-blank lines.
    let (tok, eo) =
        selex_first_token(text).ok_or_else(|| HmmerError::Format("can't happen".to_string()))?;
    line.lpos = if eo < text.len() {
        i64::try_from(eo).map_err(|_| HmmerError::Format("SELEX line too long".to_string()))?
    } else {
        -1
    };
    Ok(tok)
}

/// The alignment being built from SELEX blocks (C: the growing `ESL_MSA`),
/// with the line types of the first block (C: `b->ltype`).
struct SelexMsa {
    ltype: Vec<SelexLineType>,
    sqname: Vec<String>,
    aseq: Vec<Vec<u8>>,
    rf: Option<Vec<u8>>,
    mm: Option<Vec<u8>>,
    ss_cons: Option<Vec<u8>>,
    ss: Vec<Option<Vec<u8>>>,
    sa: Vec<Option<Vec<u8>>>,
    alen: usize,
}

/// C: selex_first_block (hmmer/easel/esl_msafile_selex.c)
///
/// Classify the first block's lines, which fixes the line-type order and
/// the sequence count for every block; store the sequence names; set `lpos`.
fn selex_first_block(block: &mut [SelexLine<'_>]) -> HmmerResult<SelexMsa> {
    let (mut nrf, mut ncs, mut nss, mut nsa, mut nseq) = (0, 0, 0, 0, 0);
    let mut ltype = Vec::with_capacity(block.len());
    for line in block.iter() {
        let t = selex_line_type(line.text);
        match t {
            SelexLineType::Rf => nrf += 1,
            SelexLineType::Mm => {}
            SelexLineType::Cs => ncs += 1,
            SelexLineType::Ss => nss += 1,
            SelexLineType::Sa => nsa += 1,
            SelexLineType::Sq => {
                nseq += 1;
                nss = 0;
                nsa = 0;
            }
        }
        ltype.push(t);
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
        return Err(selex_error_in_block(line, msg));
    }

    let mut sqname = Vec::with_capacity(nseq);
    for (line, t) in block.iter_mut().zip(&ltype) {
        let tok = selex_set_lpos(line)?;
        // Otherwise the first token is a #=XX annotation tag.
        if *t == SelexLineType::Sq {
            sqname.push(String::from_utf8_lossy(tok).into_owned());
        }
    }
    Ok(SelexMsa {
        ltype,
        aseq: vec![Vec::new(); sqname.len()],
        sqname,
        rf: None,
        mm: None,
        ss_cons: None,
        ss: Vec::new(),
        sa: Vec::new(),
        alen: 0,
    })
}

/// C: selex_other_block (hmmer/easel/esl_msafile_selex.c)
///
/// Check that a block after the first has the first block's line types and
/// sequence names in the same order; set `lpos`.
fn selex_other_block(block: &mut [SelexLine<'_>], msa: &SelexMsa) -> HmmerResult<()> {
    for (line, expected) in block.iter().zip(&msa.ltype) {
        let t = selex_line_type(line.text);
        if t != *expected {
            let msg = match t {
                SelexLineType::Rf => "#=RF line isn't in expected order in block",
                SelexLineType::Mm => "#=MM line isn't in expected order in block",
                SelexLineType::Cs => "#=CS line isn't in expected order in block",
                SelexLineType::Ss => "#=SS line isn't in expected order in block",
                SelexLineType::Sa => "#=SA line isn't in expected order in block",
                SelexLineType::Sq => "sequence line isn't in expected order in block",
            };
            return Err(selex_error_in_block(line, msg));
        }
    }

    let mut seqi = 0;
    for (line, t) in block.iter_mut().zip(&msa.ltype) {
        let tok = selex_set_lpos(line)?;
        if *t == SelexLineType::Sq {
            let name = msa.sqname.get(seqi).map(String::as_str).unwrap_or("");
            if tok != name.as_bytes() {
                return Err(selex_error_in_block(
                    line,
                    format!("expected sequence {name} at this line of block"),
                ));
            }
            seqi += 1;
        }
    }
    Ok(())
}

/// C: esl_msafile_selex_SetInmap (hmmer/easel/esl_msafile_selex.c), text mode
///
/// Map one byte of a SELEX sequence field: any `isgraph()` character to
/// itself, space to `.` (Easel allows no spaces as gaps internally), NUL to
/// `?`. `None` marks an illegal character.
fn selex_inmap(c: u8) -> Option<u8> {
    match c {
        0 => Some(b'?'),
        b' ' => Some(b'.'),
        c if c.is_ascii_graphic() => Some(c),
        _ => None,
    }
}

/// C: selex_append_block (hmmer/easel/esl_msafile_selex.c)
///
/// Append a block's columns to the alignment. The block spans from its
/// leftmost to its rightmost data position over all lines; each line is
/// padded with `.` on both sides to that width. Sequence characters are
/// mapped by [`selex_inmap`]; annotation characters are copied exactly.
fn selex_append_block(block: &mut [SelexLine<'_>], msa: &mut SelexMsa) -> HmmerResult<()> {
    // Determine rpos for each line: the last non-isspace() character.
    for line in block.iter_mut() {
        let rpos = line
            .text
            .iter()
            .rposition(|&c| !c.is_ascii_whitespace() && c != 0x0b)
            .and_then(|p| i64::try_from(p).ok())
            .unwrap_or(-1);
        // -1: a completely blank seq line is valid.
        line.rpos = if rpos < line.lpos { -1 } else { rpos };
    }

    // Leftmost and rightmost positions for the entire block. As in C, a
    // first line with no data leaves leftmost at -1, and a line with no
    // data has its name's end as rpos.
    let Some((first, rest)) = block.split_first() else {
        return Ok(());
    };
    let (mut leftmost, mut rightmost) = (first.lpos, first.rpos);
    for line in rest {
        if line.lpos != -1 {
            leftmost = leftmost.min(line.lpos);
        }
        if line.rpos != -1 {
            rightmost = rightmost.max(line.rpos);
        }
    }
    if rightmost == -1 {
        // Super special case: no sequence or annotation data in this block at all.
        return Ok(());
    }
    let alen = msa.alen;
    let out_of_range = || HmmerError::Format("SELEX block position out of range".to_string());
    let nadd = usize::try_from(rightmost - leftmost + 1).map_err(|_| out_of_range())?;

    let mut seqi = 0;
    for (line, t) in block.iter().zip(&msa.ltype) {
        let (nleft, ntext) = if line.lpos != -1 {
            (
                usize::try_from(line.lpos - leftmost),
                usize::try_from(line.rpos - line.lpos + 1),
            )
        } else {
            (Ok(nadd), Ok(0))
        };
        // A data field of nothing but \v, \f or \r leaves rpos < lpos; C
        // fails (sequence) or misbehaves (annotation) on it.
        let (Ok(nleft), Ok(ntext)) = (nleft, ntext) else {
            return Err(selex_error_in_block(
                line,
                "unexpected inconsistency appending a sequence",
            ));
        };
        let data = match usize::try_from(line.lpos) {
            Ok(start) if ntext > 0 => line
                .text
                .get(start..start + ntext)
                .ok_or_else(out_of_range)?,
            _ => &[][..],
        };

        let dest = match t {
            SelexLineType::Sq => {
                let dest = msa.aseq.get_mut(seqi).ok_or_else(out_of_range)?;
                seqi += 1;
                dest.resize(alen + nleft, b'.');
                let mut illegal = false;
                for &c in data {
                    dest.push(selex_inmap(c).unwrap_or_else(|| {
                        illegal = true;
                        b'?'
                    }));
                }
                if illegal {
                    return Err(selex_error_in_block(
                        line,
                        "illegal residue(s) in input line",
                    ));
                }
                dest.resize(alen + nadd, b'.');
                continue;
            }
            SelexLineType::Rf => msa.rf.get_or_insert_with(Vec::new),
            SelexLineType::Mm => msa.mm.get_or_insert_with(Vec::new),
            SelexLineType::Cs => msa.ss_cons.get_or_insert_with(Vec::new),
            SelexLineType::Ss | SelexLineType::Sa => {
                let per_seq = if *t == SelexLineType::Ss {
                    &mut msa.ss
                } else {
                    &mut msa.sa
                };
                let Some(row) = per_seq.get_mut(seqi - 1) else {
                    continue;
                };
                row.get_or_insert_with(Vec::new)
            }
        };
        // Annotation append: not mapped, characters are copied exactly.
        // Truncating first makes a repeated #=MM line overwrite, as in C.
        dest.truncate(alen);
        dest.resize(alen + nleft, b'.');
        dest.extend_from_slice(data);
        dest.resize(alen + nadd, b'.');
    }
    msa.alen += nadd;
    Ok(())
}

/// C: esl_msafile_selex_Read (hmmer/easel/esl_msafile_selex.c), text mode
///
/// Read a SELEX alignment block by block. Returns `None` when the input
/// holds no block at all (C: `eslEOF`, no alignment).
fn parse_selex_blocks(text: &[u8], retain_row_annotations: bool) -> HmmerResult<Option<SelexMsa>> {
    let mut input = SelexInput::new(text);
    let mut msa: Option<SelexMsa> = None;
    while let Some(mut block) = selex_read_block(&mut input, msa.as_ref().map(|m| m.ltype.len()))? {
        let current = match msa.as_mut() {
            None => {
                let mut first = selex_first_block(&mut block)?;
                if retain_row_annotations {
                    first.ss.resize(first.sqname.len(), None);
                    first.sa.resize(first.sqname.len(), None);
                }
                msa.insert(first)
            }
            Some(m) => {
                selex_other_block(&mut block, m)?;
                m
            }
        };
        selex_append_block(&mut block, current)?;
    }
    Ok(msa)
}

#[cfg(feature = "cli")]
pub(crate) fn retain_selex_row_annotations(
    msa: &mut FullStockholm,
    text: &[u8],
) -> HmmerResult<()> {
    if let Some(parsed) = parse_selex_blocks(text, true)? {
        msa.ss = parsed.ss;
        msa.sa = parsed.sa;
    }
    Ok(())
}

fn parse_selex_alignment(text: &str, alignment_name: String) -> HmmerResult<Option<Msa>> {
    let Some(m) = parse_selex_blocks(text.as_bytes(), false)? else {
        return Ok(None);
    };
    let nseq = m.sqname.len();
    if nseq == 0 {
        // C aborts here: esl_msa_Create(0, -1) is a zero-size allocation.
        return Err(HmmerError::Format(
            "SELEX alignment contains no sequences".to_string(),
        ));
    }
    Ok(Some(Msa {
        name: alignment_name,
        acc: None,
        desc: None,
        author: None,
        sqacc: vec![String::new(); nseq],
        sqdesc: vec![String::new(); nseq],
        sqname: m.sqname,
        weights: None,
        aseq: m.aseq,
        pp: vec![None; nseq],
        nseq,
        alen: m.alen,
        rf: m.rf,
        mm: m.mm,
        ss_cons: m.ss_cons,
        sa_cons: None,
        pp_cons: None,
        cutoffs: StockholmCutoffs::default(),
    }))
}

fn parse_interleaved_phylip_alignment(text: &str, alignment_name: String) -> HmmerResult<Msa> {
    let (nseq, alen, records) = parse_phylip_lines(text)?;
    // `nseq` comes from the header: allocate no more rows than there are
    // lines, so a huge declared count is reported below, not allocated.
    let nalloc = nseq.min(records.len());
    let mut sqname = Vec::with_capacity(nalloc);
    let mut sqdesc = Vec::with_capacity(nalloc);
    let mut aseq = vec![Vec::<u8>::new(); nalloc];

    for (row, (line_idx, line)) in records.into_iter().enumerate() {
        if row < nseq {
            let (name, chunk) = parse_named_phylip_row(line, line_idx)?;
            sqname.push(name.to_string());
            sqdesc.push(String::new());
            aseq[row].extend_from_slice(chunk.as_bytes());
        } else {
            let seq_idx = row % nseq;
            let chunk = parse_interleaved_phylip_continuation(line, &sqname[seq_idx]);
            if !chunk.is_empty() {
                aseq[seq_idx].extend_from_slice(chunk.as_bytes());
            }
        }
    }

    if sqname.len() != nseq {
        return Err(HmmerError::Format(format!(
            "PHYLIP alignment declares {nseq} sequences but contains {}",
            sqname.len()
        )));
    }
    msa_from_rows_with_alen("PHYLIP", alignment_name, sqname, sqdesc, aseq, alen)
}

fn parse_sequential_phylip_alignment(text: &str, alignment_name: String) -> HmmerResult<Msa> {
    let (nseq, alen, records) = parse_phylip_lines(text)?;
    // Bound the header's `nseq` by the line count before allocating.
    let nalloc = nseq.min(records.len());
    let mut iter = records.into_iter();
    let mut sqname = Vec::with_capacity(nalloc);
    let mut sqdesc = Vec::with_capacity(nalloc);
    let mut aseq = Vec::with_capacity(nalloc);

    for seq_idx in 0..nseq {
        let Some((line_idx, line)) = iter.next() else {
            return Err(HmmerError::Format(format!(
                "PHYLIPS alignment declares {nseq} sequences but contains {seq_idx}"
            )));
        };
        let (name, first_chunk) = parse_named_phylip_row(line, line_idx)?;
        let mut seq = first_chunk.as_bytes().to_vec();
        while seq.len() < alen {
            let Some((_cont_idx, continuation)) = iter.next() else {
                return Err(HmmerError::Format(format!(
                    "PHYLIPS sequence {name} has aligned length {}, expected {alen}",
                    seq.len()
                )));
            };
            seq.extend_from_slice(strip_phylip_sequence_spaces(continuation).as_bytes());
        }
        sqname.push(name.to_string());
        sqdesc.push(String::new());
        aseq.push(seq);
    }

    if let Some((line_idx, _)) = iter.next() {
        return Err(HmmerError::Format(format!(
            "PHYLIPS alignment has extra data after {nseq} sequences at line {}",
            line_idx + 1
        )));
    }
    msa_from_rows_with_alen("PHYLIPS", alignment_name, sqname, sqdesc, aseq, alen)
}

type PhylipRows<'a> = Vec<(usize, &'a str)>;

fn parse_phylip_lines(text: &str) -> HmmerResult<(usize, usize, PhylipRows<'_>)> {
    let mut lines = text.lines().enumerate().filter_map(|(idx, line)| {
        let trimmed = line.trim();
        (!trimmed.is_empty()).then_some((idx, trimmed))
    });
    let Some((header_idx, header)) = lines.next() else {
        return Err(HmmerError::Format(
            "PHYLIP alignment contains no records".to_string(),
        ));
    };
    let mut fields = header.split_whitespace();
    let nseq = fields
        .next()
        .ok_or_else(|| {
            HmmerError::Format(format!(
                "PHYLIP header at line {} is missing nseq",
                header_idx + 1
            ))
        })?
        .parse::<usize>()
        .map_err(|_| {
            HmmerError::Format(format!(
                "PHYLIP header at line {} has invalid nseq",
                header_idx + 1
            ))
        })?;
    let alen = fields
        .next()
        .ok_or_else(|| {
            HmmerError::Format(format!(
                "PHYLIP header at line {} is missing alen",
                header_idx + 1
            ))
        })?
        .parse::<usize>()
        .map_err(|_| {
            HmmerError::Format(format!(
                "PHYLIP header at line {} has invalid alen",
                header_idx + 1
            ))
        })?;
    if nseq == 0 || alen == 0 {
        return Err(HmmerError::Format(
            "PHYLIP header declares zero sequences or columns".to_string(),
        ));
    }
    Ok((nseq, alen, lines.collect()))
}

fn parse_named_phylip_row(line: &str, line_idx: usize) -> HmmerResult<(&str, String)> {
    let mut fields = line.split_whitespace();
    let name = fields.next().ok_or_else(|| {
        HmmerError::Format(format!("PHYLIP row at line {} has no name", line_idx + 1))
    })?;
    let chunk: String = fields.collect();
    if chunk.is_empty() {
        return Err(HmmerError::Format(format!(
            "PHYLIP row at line {} is missing sequence data",
            line_idx + 1
        )));
    }
    Ok((name, chunk))
}

fn parse_interleaved_phylip_continuation(line: &str, expected_name: &str) -> String {
    let mut fields = line.split_whitespace();
    if fields.next() == Some(expected_name) {
        fields.collect()
    } else {
        strip_phylip_sequence_spaces(line)
    }
}

fn strip_phylip_sequence_spaces(line: &str) -> String {
    line.split_whitespace().collect()
}

fn msa_from_rows_with_alen(
    format_name: &str,
    alignment_name: String,
    sqname: Vec<String>,
    sqdesc: Vec<String>,
    aseq: Vec<Vec<u8>>,
    declared_alen: usize,
) -> HmmerResult<Msa> {
    let msa = msa_from_rows(format_name, alignment_name, sqname, sqdesc, aseq)?;
    if msa.alen != declared_alen {
        return Err(HmmerError::Format(format!(
            "{format_name} alignment declares aligned length {declared_alen} but parsed {}",
            msa.alen
        )));
    }
    Ok(msa)
}

fn msa_from_rows(
    format_name: &str,
    alignment_name: String,
    sqname: Vec<String>,
    sqdesc: Vec<String>,
    aseq: Vec<Vec<u8>>,
) -> HmmerResult<Msa> {
    if sqname.is_empty() {
        return Err(HmmerError::Format(format!(
            "{format_name} alignment contains no records"
        )));
    }
    let alen = aseq[0].len();
    for (name, seq) in sqname.iter().zip(&aseq) {
        if seq.len() != alen {
            return Err(HmmerError::Format(format!(
                "{format_name} sequence {name} has aligned length {}, expected {alen}",
                seq.len()
            )));
        }
    }

    let nseq = sqname.len();
    Ok(Msa {
        name: alignment_name,
        acc: None,
        desc: None,
        author: None,
        sqname,
        sqacc: vec![String::new(); nseq],
        sqdesc,
        weights: None,
        aseq,
        pp: vec![None; nseq],
        nseq,
        alen,
        rf: None,
        mm: None,
        ss_cons: None,
        sa_cons: None,
        pp_cons: None,
        cutoffs: StockholmCutoffs::default(),
    })
}

fn flush_a2m_record(
    current_name: &mut Option<String>,
    current_desc: &mut String,
    current_raw: &mut Vec<u8>,
    records: &mut Vec<A2mRecord>,
) -> HmmerResult<()> {
    let Some(name) = current_name.take() else {
        return Ok(());
    };
    if current_raw.is_empty() {
        return Err(HmmerError::Format(format!(
            "A2M record {name} has no sequence data"
        )));
    }

    let mut inserts = vec![Vec::<u8>::new()];
    let mut consensus = Vec::<u8>::new();
    let mut current_insert = 0usize;
    for &raw in current_raw.iter() {
        if raw == b'.' {
            continue;
        }
        if raw.is_ascii_lowercase() {
            inserts[current_insert].push(raw);
        } else {
            consensus.push(raw);
            inserts.push(Vec::new());
            current_insert += 1;
        }
    }
    records.push(A2mRecord {
        name,
        desc: std::mem::take(current_desc),
        inserts,
        consensus,
    });
    current_raw.clear();
    Ok(())
}

fn flush_afa_record(
    current_name: &mut Option<String>,
    current_desc: &mut String,
    current_seq: &mut Vec<u8>,
    sqname: &mut Vec<String>,
    sqdesc: &mut Vec<String>,
    aseq: &mut Vec<Vec<u8>>,
) -> HmmerResult<()> {
    let Some(name) = current_name.take() else {
        return Ok(());
    };
    if current_seq.is_empty() {
        return Err(HmmerError::Format(format!(
            "aligned FASTA record {name} has no sequence data"
        )));
    }
    sqname.push(name);
    sqdesc.push(std::mem::take(current_desc));
    aseq.push(std::mem::take(current_seq));
    Ok(())
}

pub(crate) fn alignment_name_from_path(path: &Path) -> String {
    path.file_stem()
        .or_else(|| path.file_name())
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty() && *name != "-")
        .unwrap_or("alignment")
        .to_string()
}

/// Read all Stockholm-format alignments from an open reader.
///
/// Scans for `# STOCKHOLM` block headers and dispatches each block (terminated
/// by `//`) to `parse_stockholm_block`. Concatenated multi-MSA files are
/// supported. Lightweight Rust port of the Stockholm subset of
/// `esl_msafile_stockholm.c`.
///
/// Consumes the reader and returns alignments in block order. Empty input
/// returns an empty vector. I/O and parse errors propagate. Residues remain
/// text; alphabet validation and digital conversion are separate operations.
pub fn read_stockholm_from_reader<R: Read>(reader: BufReader<R>) -> HmmerResult<Vec<Msa>> {
    Ok(read_stockholm_preserved_from_reader(reader)?
        .into_iter()
        .map(|stockholm| stockholm.msa)
        .collect())
}

/// Read all Stockholm-format alignments from an open reader, preserving body
/// lines for writers that need to round-trip annotations.
///
/// Consumes the reader and returns alignments in block order. Empty input
/// returns an empty vector. I/O and parse errors propagate. Residues remain
/// text; alphabet validation and digital conversion are separate operations.
pub fn read_stockholm_preserved_from_reader<R: Read>(
    mut reader: BufReader<R>,
) -> HmmerResult<Vec<StockholmMsa>> {
    let mut msas = Vec::new();
    let text = read_text_msa_to_string(&mut reader)?;
    let lines: Vec<String> = text.lines().map(str::to_owned).collect();

    let mut i = 0;
    while i < lines.len() {
        if lines[i].starts_with("# STOCKHOLM") {
            let start = i;
            // Find end
            while i < lines.len() && lines[i].trim() != "//" {
                i += 1;
            }
            if i == lines.len() {
                return Err(HmmerError::Format(
                    "missing // terminator after MSA".to_string(),
                ));
            }
            let end = i;
            if let Some(stockholm) = parse_stockholm_block(&lines[start..=end])? {
                msas.push(stockholm);
            }
        } else {
            let trimmed = lines[i].trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                return Err(HmmerError::Format(format!(
                    "Expected Stockholm header, got: {}",
                    trimmed
                )));
            }
        }
        i += 1;
    }

    Ok(msas)
}

/// Parse one Stockholm block (between `# STOCKHOLM` and `//`) into an [`Msa`].
///
/// Recognises common GF/GS/GR/GC metadata plus bare `name sequence` rows.
/// Returns `Ok(None)` if the block contained no sequences.
fn parse_stockholm_block(lines: &[String]) -> HmmerResult<Option<StockholmMsa>> {
    let mut name = String::new();
    let mut acc: Option<String> = None;
    let mut desc: Option<String> = None;
    let mut author: Option<String> = None;
    let mut cutoffs = StockholmCutoffs::default();
    let mut seq_order: Vec<String> = Vec::new();
    let mut seq_data: HashMap<String, Vec<u8>> = HashMap::new();
    let mut sqacc: HashMap<String, String> = HashMap::new();
    let mut sqdesc: HashMap<String, String> = HashMap::new();
    let mut weights: HashMap<String, f64> = HashMap::new();
    let mut pp: HashMap<String, Vec<u8>> = HashMap::new();
    let mut rf: Option<Vec<u8>> = None;
    let mut mm: Option<Vec<u8>> = None;
    let mut ss_cons: Option<Vec<u8>> = None;
    let mut sa_cons: Option<Vec<u8>> = None;
    let mut pp_cons: Option<Vec<u8>> = None;
    let mut body_lines = Vec::new();
    let mut expected_block_order: Option<Vec<BlockLineKey>> = None;
    let mut current_block_order: Vec<BlockLineKey> = Vec::new();
    let mut current_block_names: HashSet<String> = HashSet::new();

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum BlockLineKey {
        Sequence(String),
        Gr { seq: String, tag: String },
        Gc(String),
    }

    impl BlockLineKey {
        fn label(&self) -> String {
            match self {
                Self::Sequence(name) => format!("sequence {name}"),
                Self::Gr { seq, tag } => format!("#=GR {seq} {tag}"),
                Self::Gc(tag) => format!("#=GC {tag}"),
            }
        }
    }

    fn finish_sequence_block(
        expected_block_order: &mut Option<Vec<BlockLineKey>>,
        current_block_order: &mut Vec<BlockLineKey>,
        current_block_names: &mut HashSet<String>,
    ) -> HmmerResult<()> {
        if current_block_order.is_empty() {
            return Ok(());
        }
        if let Some(expected) = expected_block_order.as_ref() {
            if current_block_order.len() != expected.len() {
                return Err(HmmerError::Format(format!(
                    "Stockholm sequence block has {} ordered lines, expected {}",
                    current_block_order.len(),
                    expected.len()
                )));
            }
        } else {
            *expected_block_order = Some(current_block_order.clone());
        }
        current_block_order.clear();
        current_block_names.clear();
        Ok(())
    }

    fn record_block_line(
        expected_block_order: &Option<Vec<BlockLineKey>>,
        current_block_order: &mut Vec<BlockLineKey>,
        key: BlockLineKey,
    ) -> HmmerResult<()> {
        if let Some(expected) = expected_block_order {
            let position = current_block_order.len();
            if expected.get(position) != Some(&key) {
                let expected_label = expected
                    .get(position)
                    .map(BlockLineKey::label)
                    .unwrap_or_else(|| "end of block".to_string());
                return Err(HmmerError::Format(format!(
                    "Stockholm block line {} is out of order in a later block: got {}, expected {}",
                    position + 1,
                    key.label(),
                    expected_label
                )));
            }
        }
        current_block_order.push(key);
        Ok(())
    }

    for line in lines {
        let trimmed = line.trim();
        if trimmed == "//" || trimmed.starts_with("# STOCKHOLM") {
            continue;
        }
        body_lines.push(line.clone());
        if trimmed.is_empty() {
            finish_sequence_block(
                &mut expected_block_order,
                &mut current_block_order,
                &mut current_block_names,
            )?;
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("#=GF ID") {
            let fields: Vec<&str> = rest.split_whitespace().collect();
            if fields.len() != 1 {
                return Err(HmmerError::Format(format!(
                    "Stockholm #=GF ID annotation must contain exactly one name token, got '{}'",
                    rest.trim()
                )));
            }
            name = fields[0].to_string();
        } else if let Some(rest) = trimmed.strip_prefix("#=GF AC") {
            acc = Some(rest.trim().to_string());
        } else if let Some(rest) = trimmed.strip_prefix("#=GF DE") {
            // C `stockholm_parse_gf` calls `esl_msa_SetDesc`, which frees the
            // existing value and overwrites it: the LAST `#=GF DE` line wins.
            // (esl_msa.c esl_msa_SetDesc.)
            desc = Some(rest.trim().to_string());
        } else if let Some(rest) = trimmed.strip_prefix("#=GF AU") {
            // Likewise C `esl_msa_SetAuthor` overwrites; the LAST `#=GF AU` wins.
            author = Some(rest.trim().to_string());
        } else if let Some(rest) = trimmed.strip_prefix("#=GF GA") {
            cutoffs.ga = Some(parse_stockholm_cutoffs("GA", rest.trim())?);
        } else if let Some(rest) = trimmed.strip_prefix("#=GF TC") {
            cutoffs.tc = Some(parse_stockholm_cutoffs("TC", rest.trim())?);
        } else if let Some(rest) = trimmed.strip_prefix("#=GF NC") {
            cutoffs.nc = Some(parse_stockholm_cutoffs("NC", rest.trim())?);
        } else if let Some(rest) = trimmed.strip_prefix("#=GC RF") {
            record_block_line(
                &expected_block_order,
                &mut current_block_order,
                BlockLineKey::Gc("RF".to_string()),
            )?;
            let rf_str = rest.trim();
            match &mut rf {
                Some(existing) => existing.extend_from_slice(rf_str.as_bytes()),
                None => rf = Some(rf_str.as_bytes().to_vec()),
            }
        } else if let Some(rest) = trimmed.strip_prefix("#=GC MM") {
            record_block_line(
                &expected_block_order,
                &mut current_block_order,
                BlockLineKey::Gc("MM".to_string()),
            )?;
            let mm_str = rest.trim();
            match &mut mm {
                Some(existing) => existing.extend_from_slice(mm_str.as_bytes()),
                None => mm = Some(mm_str.as_bytes().to_vec()),
            }
        } else if let Some(rest) = trimmed.strip_prefix("#=GC SS_cons") {
            record_block_line(
                &expected_block_order,
                &mut current_block_order,
                BlockLineKey::Gc("SS_cons".to_string()),
            )?;
            let ss_str = rest.trim();
            match &mut ss_cons {
                Some(existing) => existing.extend_from_slice(ss_str.as_bytes()),
                None => ss_cons = Some(ss_str.as_bytes().to_vec()),
            }
        } else if let Some(rest) = trimmed.strip_prefix("#=GC SA_cons") {
            record_block_line(
                &expected_block_order,
                &mut current_block_order,
                BlockLineKey::Gc("SA_cons".to_string()),
            )?;
            let sa_str = rest.trim();
            match &mut sa_cons {
                Some(existing) => existing.extend_from_slice(sa_str.as_bytes()),
                None => sa_cons = Some(sa_str.as_bytes().to_vec()),
            }
        } else if let Some(rest) = trimmed.strip_prefix("#=GC PP_cons") {
            record_block_line(
                &expected_block_order,
                &mut current_block_order,
                BlockLineKey::Gc("PP_cons".to_string()),
            )?;
            let pp_str = rest.trim();
            match &mut pp_cons {
                Some(existing) => existing.extend_from_slice(pp_str.as_bytes()),
                None => pp_cons = Some(pp_str.as_bytes().to_vec()),
            }
        } else if let Some(rest) = trimmed.strip_prefix("#=GS ") {
            let mut name_split = rest.splitn(2, char::is_whitespace);
            let seq_name = name_split.next().unwrap_or_default();
            let annotation = name_split.next().unwrap_or_default().trim_start();
            let mut tag_split = annotation.splitn(2, char::is_whitespace);
            let tag = tag_split.next().unwrap_or_default();
            let value = tag_split.next().unwrap_or_default().trim();
            if !seq_name.is_empty() && !tag.is_empty() && !value.is_empty() {
                if tag == "AC" {
                    if sqacc
                        .insert(seq_name.to_string(), value.to_string())
                        .is_some()
                    {
                        return Err(HmmerError::Format(format!(
                            "Stockholm sequence {} has more than one AC annotation",
                            seq_name
                        )));
                    }
                } else if tag == "DE" {
                    if sqdesc
                        .insert(seq_name.to_string(), value.to_string())
                        .is_some()
                    {
                        return Err(HmmerError::Format(format!(
                            "Stockholm sequence {} has more than one DE annotation",
                            seq_name
                        )));
                    }
                } else if tag == "WT" {
                    let weight = value.parse::<f64>().map_err(|e| {
                        HmmerError::Format(format!(
                            "Stockholm #=GS {} WT annotation is not a valid weight: {}",
                            seq_name, e
                        ))
                    })?;
                    if !weight.is_finite() {
                        return Err(HmmerError::Format(format!(
                            "Stockholm #=GS {} WT annotation must be a finite weight",
                            seq_name
                        )));
                    }
                    if weights.insert(seq_name.to_string(), weight).is_some() {
                        return Err(HmmerError::Format(format!(
                            "Stockholm sequence {} has more than one WT annotation",
                            seq_name
                        )));
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("#=GR ") {
            let fields: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
            if fields.len() == 3 {
                record_block_line(
                    &expected_block_order,
                    &mut current_block_order,
                    BlockLineKey::Gr {
                        seq: fields[0].to_string(),
                        tag: fields[1].to_string(),
                    },
                )?;
            }
            if fields.len() == 3 && fields[1] == "PP" {
                pp.entry(fields[0].to_string())
                    .and_modify(|line| line.extend_from_slice(fields[2].trim().as_bytes()))
                    .or_insert_with(|| fields[2].trim().as_bytes().to_vec());
            }
        } else if let Some(rest) = trimmed.strip_prefix("#=GC ") {
            if let Some(tag) = rest.split_whitespace().next() {
                record_block_line(
                    &expected_block_order,
                    &mut current_block_order,
                    BlockLineKey::Gc(tag.to_string()),
                )?;
            }
        } else if trimmed.starts_with('#') {
            // Other annotation — skip
            continue;
        } else {
            // Sequence line: name  sequence
            let parts: Vec<&str> = trimmed.splitn(2, char::is_whitespace).collect();
            if parts.len() == 2 {
                let sqname = parts[0].to_string();
                let sqdata = parts[1].trim().as_bytes();

                if !current_block_names.insert(sqname.clone()) {
                    return Err(HmmerError::Format(format!(
                        "Stockholm sequence {} occurs more than once in the same block",
                        sqname
                    )));
                }
                record_block_line(
                    &expected_block_order,
                    &mut current_block_order,
                    BlockLineKey::Sequence(sqname.clone()),
                )?;

                match seq_data.entry(sqname.clone()) {
                    Entry::Vacant(entry) => {
                        seq_order.push(sqname);
                        entry.insert(sqdata.to_vec());
                    }
                    Entry::Occupied(mut entry) => {
                        entry.get_mut().extend_from_slice(sqdata);
                    }
                }
            }
        }
    }
    finish_sequence_block(
        &mut expected_block_order,
        &mut current_block_order,
        &mut current_block_names,
    )?;

    if seq_order.is_empty() {
        return Ok(None);
    }

    let alen = seq_data
        .get(&seq_order[0])
        .map(|v| v.len())
        .unwrap_or_default();
    for name in &seq_order {
        let len = seq_data.get(name).map(|v| v.len()).unwrap_or_default();
        if len != alen {
            return Err(HmmerError::Format(format!(
                "Stockholm sequence {} has aligned length {}, expected {}",
                name, len, alen
            )));
        }
    }
    if let Some(ref rf) = rf {
        if rf.len() != alen {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GC RF annotation has length {}, expected {}",
                rf.len(),
                alen
            )));
        }
    }
    if let Some(ref mm) = mm {
        if mm.len() != alen {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GC MM annotation has length {}, expected {}",
                mm.len(),
                alen
            )));
        }
    }
    if let Some(ref ss_cons) = ss_cons {
        if ss_cons.len() != alen {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GC SS_cons annotation has length {}, expected {}",
                ss_cons.len(),
                alen
            )));
        }
    }
    if let Some(ref sa_cons) = sa_cons {
        if sa_cons.len() != alen {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GC SA_cons annotation has length {}, expected {}",
                sa_cons.len(),
                alen
            )));
        }
    }
    if let Some(ref pp_cons) = pp_cons {
        if pp_cons.len() != alen {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GC PP_cons annotation has length {}, expected {}",
                pp_cons.len(),
                alen
            )));
        }
    }
    for (name, line) in &pp {
        if !seq_order.iter().any(|seq_name| seq_name == name) {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GR {} PP annotation refers to unknown sequence",
                name
            )));
        }
        if line.len() != alen {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GR {} PP annotation has length {}, expected {}",
                name,
                line.len(),
                alen
            )));
        }
        validate_pp_annotation(line, &format!("#=GR {} PP", name))?;
    }
    for name in sqdesc.keys() {
        if !seq_order.iter().any(|seq_name| seq_name == name) {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GS {} DE annotation refers to unknown sequence",
                name
            )));
        }
    }
    for name in sqacc.keys() {
        if !seq_order.iter().any(|seq_name| seq_name == name) {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GS {} AC annotation refers to unknown sequence",
                name
            )));
        }
    }
    for name in weights.keys() {
        if !seq_order.iter().any(|seq_name| seq_name == name) {
            return Err(HmmerError::Format(format!(
                "Stockholm #=GS {} WT annotation refers to unknown sequence",
                name
            )));
        }
    }
    if !weights.is_empty() && weights.len() != seq_order.len() {
        if let Some(name) = seq_order.iter().find(|name| !weights.contains_key(*name)) {
            return Err(HmmerError::Format(format!(
                "Stockholm record ended without a weight for {}",
                name
            )));
        }
    }
    if let Some(ref pp_cons) = pp_cons {
        validate_pp_annotation(pp_cons, "#=GC PP_cons")?;
    }
    let nseq = seq_order.len();

    let aseq: Vec<Vec<u8>> = seq_order
        .iter()
        .map(|name| seq_data.remove(name).unwrap_or_default())
        .collect();
    let sqdesc_vec: Vec<String> = seq_order
        .iter()
        .map(|name| sqdesc.remove(name).unwrap_or_default())
        .collect();
    let sqacc_vec: Vec<String> = seq_order
        .iter()
        .map(|name| sqacc.remove(name).unwrap_or_default())
        .collect();
    let weight_vec = if weights.is_empty() {
        None
    } else {
        Some(
            seq_order
                .iter()
                .map(|name| {
                    weights.remove(name).ok_or_else(|| {
                        HmmerError::Format(format!(
                            "sequence {name} has no #=GS WT weight, but other sequences do"
                        ))
                    })
                })
                .collect::<HmmerResult<Vec<_>>>()?,
        )
    };
    let pp_vec: Vec<Option<Vec<u8>>> = seq_order.iter().map(|name| pp.remove(name)).collect();

    Ok(Some(StockholmMsa {
        msa: Msa {
            name,
            acc,
            desc,
            author,
            sqname: seq_order,
            sqacc: sqacc_vec,
            sqdesc: sqdesc_vec,
            weights: weight_vec,
            pp: pp_vec,
            aseq,
            nseq,
            alen,
            rf,
            mm,
            ss_cons,
            sa_cons,
            pp_cons,
            cutoffs,
        },
        body_lines,
    }))
}

fn parse_stockholm_cutoffs(tag: &str, value: &str) -> HmmerResult<[f32; 2]> {
    let parts: Vec<&str> = value.split_whitespace().collect();
    let Some(first) = parts.first() else {
        return Err(HmmerError::Format(format!(
            "Missing Stockholm #=GF {tag} cutoff value"
        )));
    };
    let first = parse_stockholm_cutoff_value(tag, first)?;
    let second = match parts.get(1) {
        Some(value) => parse_stockholm_cutoff_value(tag, value)?,
        None => first,
    };
    Ok([first, second])
}

fn parse_stockholm_cutoff_value(tag: &str, value: &str) -> HmmerResult<f32> {
    value
        .trim_end_matches(';')
        .parse()
        .map_err(|_| HmmerError::Format(format!("Bad Stockholm #=GF {tag} cutoff value: {value}")))
}

fn validate_pp_annotation(line: &[u8], label: &str) -> HmmerResult<()> {
    if let Some(&bad) = line
        .iter()
        .find(|&&ch| !(ch == b'.' || ch == b'*' || ch.is_ascii_digit()))
    {
        return Err(HmmerError::Format(format!(
            "Stockholm {} annotation contains invalid PP character '{}'",
            label, bad as char
        )));
    }
    Ok(())
}

/// A full-fidelity Stockholm annotation model, mirroring the subset of Easel's
/// `ESL_MSA` that the text-mode Stockholm writer (`stockholm_write`) consumes.
///
/// This is a parallel, additive model to [`Msa`]/[`StockholmMsa`]: it captures
/// every annotation type and ordering needed to re-serialize a Stockholm file
/// byte-for-byte the way C does (used by `alimask`). It is read in *text mode*:
/// residue / GR / GC characters pass through verbatim (no gap-character
/// normalization), matching `alimask`, which opens the alignment with a NULL
/// alphabet.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct FullStockholm {
    /// Free-text comment lines (`#<comment>`), with the leading `#` and
    /// following whitespace stripped (as in `stockholm_parse_comment`).
    pub comments: Vec<String>,
    /// `#=GF ID` alignment name.
    pub name: Option<String>,
    /// `#=GF AC` accession.
    pub acc: Option<String>,
    /// `#=GF DE` description (last line wins, like `esl_msa_SetDesc`).
    pub desc: Option<String>,
    /// `#=GF AU` author (last line wins, like `esl_msa_SetAuthor`).
    pub au: Option<String>,
    /// `#=GF GA` gathering cutoffs (one or two values).
    pub ga: Option<(f32, Option<f32>)>,
    /// `#=GF NC` noise cutoffs.
    pub nc: Option<(f32, Option<f32>)>,
    /// `#=GF TC` trusted cutoffs.
    pub tc: Option<(f32, Option<f32>)>,
    /// Remaining `#=GF` tags, in input order: `(tag, value)`.
    pub gf: Vec<(String, String)>,

    /// Sequence names, in first-seen order.
    pub sqname: Vec<String>,
    /// Aligned sequence rows (text, verbatim), parallel to `sqname`.
    pub aseq: Vec<Vec<u8>>,
    /// Whether any `#=GS <seq> WT` weight was seen (`eslMSA_HASWGTS`).
    pub has_wgts: bool,
    /// Per-sequence weights (parallel to `sqname`); valid only if `has_wgts`.
    pub wgt: Vec<f64>,
    /// Per-sequence `#=GS <seq> AC` accession (None if unset).
    pub sqacc: Vec<Option<String>>,
    /// Per-sequence `#=GS <seq> DE` description (None if unset).
    pub sqdesc: Vec<Option<String>>,
    /// Remaining `#=GS` tags, in first-seen order. Each entry is
    /// `(tag, per-seq values)` where the per-seq vector is parallel to
    /// `sqname`; each value is `\n`-joined when a sequence has multiple lines
    /// of the same tag (e.g. `DR PDB;`), matching `esl_msa_AddGS`.
    pub gs: Vec<(String, Vec<Option<String>>)>,

    /// Per-sequence `#=GR <seq> SS` (parallel to `sqname`).
    pub ss: Vec<Option<Vec<u8>>>,
    /// Per-sequence `#=GR <seq> SA`.
    pub sa: Vec<Option<Vec<u8>>>,
    /// Per-sequence `#=GR <seq> PP`.
    pub pp: Vec<Option<Vec<u8>>>,
    /// Remaining `#=GR` tags, first-seen order: `(tag, per-seq values)`.
    pub gr: Vec<(String, Vec<Option<Vec<u8>>>)>,

    /// `#=GC SS_cons`.
    pub ss_cons: Option<Vec<u8>>,
    /// `#=GC SA_cons`.
    pub sa_cons: Option<Vec<u8>>,
    /// `#=GC PP_cons`.
    pub pp_cons: Option<Vec<u8>>,
    /// `#=GC RF`.
    pub rf: Option<Vec<u8>>,
    /// `#=GC MM`.
    pub mm: Option<Vec<u8>>,
    /// Remaining `#=GC` tags, first-seen order: `(tag, value)`.
    pub gc: Vec<(String, Vec<u8>)>,

    /// Alignment length (columns).
    pub alen: usize,
}

impl FullStockholm {
    /// C: none (Rust-only)
    ///
    /// The full-fidelity model of an alignment read from another format,
    /// holding what [`Msa`] carries, so it can be written as Stockholm.
    pub fn from_msa(msa: &Msa) -> FullStockholm {
        let opt = |s: &String| (!s.is_empty()).then(|| s.clone());
        let cut = |c: Option<[f32; 2]>| c.map(|[a, b]| (a, Some(b)));
        FullStockholm {
            name: (!msa.name.is_empty()).then(|| msa.name.clone()),
            acc: msa.acc.clone(),
            desc: msa.desc.clone(),
            au: msa.author.clone(),
            ga: cut(msa.cutoffs.ga),
            tc: cut(msa.cutoffs.tc),
            nc: cut(msa.cutoffs.nc),
            sqname: msa.sqname.clone(),
            aseq: msa.aseq.clone(),
            has_wgts: msa.weights.is_some(),
            wgt: msa
                .weights
                .clone()
                .unwrap_or_else(|| vec![1.0; msa.sqname.len()]),
            sqacc: msa.sqacc.iter().map(opt).collect(),
            sqdesc: msa.sqdesc.iter().map(opt).collect(),
            ss: vec![None; msa.sqname.len()],
            sa: vec![None; msa.sqname.len()],
            pp: msa.pp.clone(),
            ss_cons: msa.ss_cons.clone(),
            sa_cons: msa.sa_cons.clone(),
            pp_cons: msa.pp_cons.clone(),
            rf: msa.rf.clone(),
            mm: msa.mm.clone(),
            alen: msa.alen,
            ..FullStockholm::default()
        }
    }

    fn seqidx(&mut self, name: &str) -> usize {
        if let Some(i) = self.sqname.iter().position(|n| n == name) {
            return i;
        }
        self.sqname.push(name.to_string());
        self.aseq.push(Vec::new());
        self.wgt.push(-1.0);
        self.sqacc.push(None);
        self.sqdesc.push(None);
        self.ss.push(None);
        self.sa.push(None);
        self.pp.push(None);
        for (_, vals) in &mut self.gs {
            vals.push(None);
        }
        for (_, vals) in &mut self.gr {
            vals.push(None);
        }
        self.sqname.len() - 1
    }

    fn gs_tagidx(&mut self, tag: &str) -> usize {
        if let Some(i) = self.gs.iter().position(|(t, _)| t == tag) {
            return i;
        }
        self.gs
            .push((tag.to_string(), vec![None; self.sqname.len()]));
        self.gs.len() - 1
    }

    fn gr_tagidx(&mut self, tag: &str) -> usize {
        if let Some(i) = self.gr.iter().position(|(t, _)| t == tag) {
            return i;
        }
        self.gr
            .push((tag.to_string(), vec![None; self.sqname.len()]));
        self.gr.len() - 1
    }

    fn gc_tagidx(&mut self, tag: &str) -> usize {
        if let Some(i) = self.gc.iter().position(|(t, _)| t == tag) {
            return i;
        }
        self.gc.push((tag.to_string(), Vec::new()));
        self.gc.len() - 1
    }
}

/// Read every Stockholm alignment in `path` into the full-fidelity
/// [`FullStockholm`] model (text mode).
///
/// Returns alignments in file order, with an empty vector when no alignment
/// blocks are found. Paths are opened directly without gzip decompression.
/// I/O failures and malformed alignment records return errors. Rows remain
/// text; no biological alphabet is inferred or validated here.
pub fn read_stockholm_full(path: &Path) -> HmmerResult<Vec<FullStockholm>> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    read_stockholm_full_from_reader(BufReader::new(file))
}

/// Read every Stockholm alignment from a reader into [`FullStockholm`] models.
///
/// Faithful text-mode port of the bucketing performed by the Easel Stockholm
/// reader (`stockholm_parse_{gf,gs,gc,gr,sq,comment}`). One `FullStockholm` is
/// returned per `# STOCKHOLM`/`//` record.
///
/// Consumes the reader and returns alignments in block order. Empty input
/// returns an empty vector. I/O and parse errors propagate. Residues remain
/// text; alphabet validation and digital conversion are separate operations.
pub fn read_stockholm_full_from_reader<R: Read>(
    reader: BufReader<R>,
) -> HmmerResult<Vec<FullStockholm>> {
    let mut out = Vec::new();
    let mut cur: Option<FullStockholm> = None;

    for line in reader.lines() {
        let line = line.map_err(HmmerError::Io)?;
        // Strip leading whitespace, as the C reader does before dispatch.
        let p = line.trim_start_matches([' ', '\t']);

        if cur.is_none() {
            // Skip leading blank/comment lines until a Stockholm header.
            if p.is_empty() {
                continue;
            }
            if p.starts_with("# STOCKHOLM") {
                cur = Some(FullStockholm::default());
                continue;
            }
            if p.starts_with('#') {
                continue;
            }
            return Err(HmmerError::Format(format!(
                "Expected Stockholm header, got: {p}"
            )));
        }

        if p == "//" {
            if let Some(mut msa) = cur.take() {
                finalize_full(&mut msa)?;
                out.push(msa);
            }
            continue;
        }
        if p.starts_with("# STOCKHOLM") {
            continue;
        }
        // `cur` is set: the header branch above continues or returns otherwise.
        let Some(msa) = cur.as_mut() else {
            continue;
        };
        if p.is_empty() {
            continue;
        }
        if let Some(rest) = p.strip_prefix('#') {
            if let Some(body) = rest.strip_prefix("=GF") {
                parse_full_gf(msa, body)?;
            } else if let Some(body) = rest.strip_prefix("=GS") {
                parse_full_gs(msa, body)?;
            } else if let Some(body) = rest.strip_prefix("=GC") {
                parse_full_gc(msa, body)?;
            } else if let Some(body) = rest.strip_prefix("=GR") {
                parse_full_gr(msa, body)?;
            } else {
                // Free-text comment: strip leading whitespace after '#'.
                msa.comments
                    .push(rest.trim_start_matches([' ', '\t']).to_string());
            }
        } else {
            // Sequence line: name aseq
            let mut it = p.splitn(2, [' ', '\t']);
            let name = it.next().unwrap_or("");
            let seq = it.next().unwrap_or("").trim_start_matches([' ', '\t']);
            if name.is_empty() {
                continue;
            }
            let idx = msa.seqidx(name);
            msa.aseq[idx].extend_from_slice(seq.as_bytes());
        }
    }

    if cur.is_some() {
        return Err(HmmerError::Format(
            "missing // terminator after MSA".to_string(),
        ));
    }
    Ok(out)
}

/// Tokenize Stockholm markup into (first whitespace-delimited token, remainder
/// with leading whitespace stripped, trailing whitespace preserved), matching
/// `esl_memtok` (which skips the trailing delimiter run after the token).
fn split_tok(s: &str) -> (&str, &str) {
    let s = s.trim_start_matches([' ', '\t']);
    match s.find([' ', '\t']) {
        Some(i) => (&s[..i], s[i..].trim_start_matches([' ', '\t'])),
        None => (s, ""),
    }
}

fn parse_cutoffs(value: &str) -> HmmerResult<(f32, Option<f32>)> {
    // C `esl_memtof` parses a leading real number and ignores trailing junk
    // such as the `;` Rfam/Pfam append (e.g. "27.00 27.00;").
    fn parse_real(tok: &str) -> HmmerResult<f32> {
        let trimmed = tok.trim_end_matches(';');
        trimmed
            .parse::<f32>()
            .map_err(|_| HmmerError::Format(format!("bad #=GF cutoff value: {tok}")))
    }
    let mut it = value.split([' ', '\t']).filter(|t| !t.is_empty());
    let first = it
        .next()
        .ok_or_else(|| HmmerError::Format("missing #=GF cutoff value".to_string()))?;
    let first = parse_real(first)?;
    let second = match it.next() {
        Some(v) => Some(parse_real(v)?),
        None => None,
    };
    Ok((first, second))
}

fn parse_full_gf(msa: &mut FullStockholm, body: &str) -> HmmerResult<()> {
    let (tag, value) = split_tok(body);
    match tag {
        "ID" => msa.name = Some(split_tok(value).0.to_string()),
        "AC" => msa.acc = Some(split_tok(value).0.to_string()),
        "DE" => msa.desc = Some(value.to_string()),
        "AU" => msa.au = Some(value.to_string()),
        "GA" => msa.ga = Some(parse_cutoffs(value)?),
        // C ignores an NC of "undefined" (an Rfam 10 workaround); with NC1
        // unset the NC line is not written back.
        "NC" if split_tok(value).0 == "undefined" => {}
        "NC" => msa.nc = Some(parse_cutoffs(value)?),
        "TC" => msa.tc = Some(parse_cutoffs(value)?),
        _ => msa.gf.push((tag.to_string(), value.to_string())),
    }
    Ok(())
}

fn parse_full_gs(msa: &mut FullStockholm, body: &str) -> HmmerResult<()> {
    let (seqname, rest) = split_tok(body);
    let (tag, value) = split_tok(rest);
    if seqname.is_empty() || tag.is_empty() {
        return Ok(());
    }
    let idx = msa.seqidx(seqname);
    match tag {
        "WT" => {
            let w: f64 = split_tok(value)
                .0
                .parse()
                .map_err(|_| HmmerError::Format("bad #=GS WT value".to_string()))?;
            msa.wgt[idx] = w;
            msa.has_wgts = true;
        }
        "AC" => msa.sqacc[idx] = Some(split_tok(value).0.to_string()),
        "DE" => msa.sqdesc[idx] = Some(value.to_string()),
        _ => {
            let t = msa.gs_tagidx(tag);
            let slot = &mut msa.gs[t].1[idx];
            match slot {
                Some(existing) => {
                    existing.push('\n');
                    existing.push_str(value);
                }
                None => *slot = Some(value.to_string()),
            }
        }
    }
    Ok(())
}

fn parse_full_gc(msa: &mut FullStockholm, body: &str) -> HmmerResult<()> {
    let (tag, value) = split_tok(body);
    if tag.is_empty() {
        return Ok(());
    }
    let bytes = value.as_bytes();
    let append = |slot: &mut Option<Vec<u8>>| match slot {
        Some(v) => v.extend_from_slice(bytes),
        None => *slot = Some(bytes.to_vec()),
    };
    match tag {
        "SS_cons" => append(&mut msa.ss_cons),
        "SA_cons" => append(&mut msa.sa_cons),
        "PP_cons" => append(&mut msa.pp_cons),
        "RF" => append(&mut msa.rf),
        "MM" => append(&mut msa.mm),
        _ => {
            let t = msa.gc_tagidx(tag);
            msa.gc[t].1.extend_from_slice(bytes);
        }
    }
    Ok(())
}

fn parse_full_gr(msa: &mut FullStockholm, body: &str) -> HmmerResult<()> {
    let (seqname, rest) = split_tok(body);
    let (tag, value) = split_tok(rest);
    if seqname.is_empty() || tag.is_empty() {
        return Ok(());
    }
    let idx = msa.seqidx(seqname);
    let bytes = value.as_bytes();
    let append = |slot: &mut Option<Vec<u8>>| match slot {
        Some(v) => v.extend_from_slice(bytes),
        None => *slot = Some(bytes.to_vec()),
    };
    match tag {
        "SS" => append(&mut msa.ss[idx]),
        "SA" => append(&mut msa.sa[idx]),
        "PP" => append(&mut msa.pp[idx]),
        _ => {
            let t = msa.gr_tagidx(tag);
            append(&mut msa.gr[t].1[idx]);
        }
    }
    Ok(())
}

fn finalize_full(msa: &mut FullStockholm) -> HmmerResult<()> {
    msa.alen = msa.aseq.first().map(|s| s.len()).unwrap_or(0);
    check_full_stockholm(msa).map_err(HmmerError::Format)
}

/// Check that a [`FullStockholm`]'s per-sequence vectors are parallel to
/// `sqname` and that every row and aligned annotation is `alen` long, as
/// Easel's Stockholm parser requires. The writer slices all of them by
/// alignment column, so it relies on this.
fn check_full_stockholm(msa: &FullStockholm) -> Result<(), String> {
    let nseq = msa.sqname.len();
    let per_seq = [
        ("aligned sequence", msa.aseq.len()),
        ("weight", msa.wgt.len()),
        ("#=GS AC", msa.sqacc.len()),
        ("#=GS DE", msa.sqdesc.len()),
        ("#=GR SS", msa.ss.len()),
        ("#=GR SA", msa.sa.len()),
        ("#=GR PP", msa.pp.len()),
    ];
    for (what, n) in per_seq {
        if n != nseq {
            return Err(format!(
                "Stockholm alignment has {n} {what} entries for {nseq} sequences"
            ));
        }
    }
    for (tag, vals) in &msa.gs {
        if vals.len() != nseq {
            return Err(format!(
                "Stockholm #=GS {tag} has {} entries for {nseq} sequences",
                vals.len()
            ));
        }
    }
    for (tag, vals) in &msa.gr {
        if vals.len() != nseq {
            return Err(format!(
                "Stockholm #=GR {tag} has {} entries for {nseq} sequences",
                vals.len()
            ));
        }
    }
    let alen = msa.alen;
    for (name, row) in msa.sqname.iter().zip(&msa.aseq) {
        if row.len() != alen {
            return Err(format!(
                "Stockholm sequence {name} has aligned length {}, expected {alen}",
                row.len()
            ));
        }
    }
    let gr_fixed = [("SS", &msa.ss), ("SA", &msa.sa), ("PP", &msa.pp)];
    let gr_other = msa.gr.iter().map(|(tag, vals)| (tag.as_str(), vals));
    for (tag, vals) in gr_fixed.into_iter().chain(gr_other) {
        for (name, val) in msa.sqname.iter().zip(vals) {
            if let Some(v) = val {
                if v.len() != alen {
                    return Err(format!(
                        "Stockholm #=GR {name} {tag} annotation has length {}, expected {alen}",
                        v.len()
                    ));
                }
            }
        }
    }
    let gc_fixed = [
        ("SS_cons", &msa.ss_cons),
        ("SA_cons", &msa.sa_cons),
        ("PP_cons", &msa.pp_cons),
        ("RF", &msa.rf),
        ("MM", &msa.mm),
    ];
    let gc_fixed = gc_fixed
        .into_iter()
        .filter_map(|(tag, v)| v.as_deref().map(|v| (tag, v)));
    let gc_other = msa.gc.iter().map(|(tag, v)| (tag.as_str(), v.as_slice()));
    for (tag, v) in gc_fixed.chain(gc_other) {
        if v.len() != alen {
            return Err(format!(
                "Stockholm #=GC {tag} annotation has length {}, expected {alen}",
                v.len()
            ));
        }
    }
    Ok(())
}

/// Maximum byte-length of a set of strings (Easel `esl_str_GetMaxWidth`).
fn max_width<I: IntoIterator<Item = usize>>(lens: I) -> usize {
    lens.into_iter().max().unwrap_or(0)
}

/// Width of Easel's numeric row prefix, including '|', when names collide.
pub(crate) fn stockholm_name_prefix_width(names: &[String]) -> usize {
    let mut seen = HashSet::new();
    if names.iter().any(|name| !seen.insert(name.as_str())) {
        names.len().ilog10() as usize + 2
    } else {
        0
    }
}

/// Serialize a [`FullStockholm`] to `out`, byte-for-byte matching Easel's
/// `stockholm_write(fp, msa, cpl)` (`esl_msafile_stockholm.c`).
///
/// `cpl` is the characters-per-line block width (200 for `eslMSAFILE_STOCKHOLM`,
/// as `esl_msafile_Write` passes for `alimask`).
///
/// If `abc` is `Some`, the aligned sequences are textized through it (the
/// digital-mode path, line 1231: `esl_abc_TextizeN`): each residue is mapped to
/// its canonical symbol and every gap character (`.`, `_`, `-`) normalizes to
/// `-`. This matches `alimask`, which opens the alignment with an autodetected
/// alphabet (digital mode). If `abc` is `None`, sequences are written verbatim
/// (text mode, line 1232). Annotation lines (`#=GR`/`#=GC`) are always text and
/// never normalized, exactly as in C.
///
/// `cpl` is a positive number of alignment columns per output block; use
/// 200 for normal Stockholm output. `msa` must have consistent row and
/// annotation lengths. Writes to `out` without flushing it, and propagates
/// I/O errors, which may leave partial output. A zero `cpl`, or rows,
/// annotations or per-sequence vectors whose lengths disagree with `alen`
/// and `sqname`, return an [`std::io::ErrorKind::InvalidInput`] error before
/// anything is written.
pub fn write_stockholm_full(
    out: &mut dyn std::io::Write,
    msa: &FullStockholm,
    cpl: usize,
    abc: Option<&crate::alphabet::Alphabet>,
) -> std::io::Result<()> {
    if cpl == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Stockholm columns per line must be positive",
        ));
    }
    check_full_stockholm(msa)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    // In digital mode, sequences are textized through the alphabet: residues
    // map to canonical symbols and all gap chars normalize to '-'. Annotation
    // (#=GR/#=GC) stays text in either mode, so we only transform aseq.
    let textized: Vec<Vec<u8>> = match abc {
        Some(abc) => msa
            .aseq
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&ch| textize_alignment_symbol(ch, abc))
                    .collect()
            })
            .collect(),
        None => msa.aseq.clone(),
    };

    // Unique-name check (esl_msa_CheckUniqueNames). If names collide, C forces
    // a "<i>|" prefix of width uniqwidth.
    let uniqwidth = stockholm_name_prefix_width(&msa.sqname);
    let make_unique = uniqwidth != 0;

    let maxname = max_width(msa.sqname.iter().map(|n| n.len()));

    let mut maxgf = max_width(msa.gf.iter().map(|(t, _)| t.len()));
    if maxgf < 2 {
        maxgf = 2;
    }

    let mut maxgc = max_width(msa.gc.iter().map(|(t, _)| t.len()));
    if (msa.rf.is_some() || msa.mm.is_some()) && maxgc < 2 {
        maxgc = 2;
    }
    if (msa.ss_cons.is_some() || msa.sa_cons.is_some() || msa.pp_cons.is_some()) && maxgc < 7 {
        maxgc = 7;
    }

    let mut maxgr = max_width(msa.gr.iter().map(|(t, _)| t.len()));
    let any_ss = msa.ss.iter().any(Option::is_some);
    let any_sa = msa.sa.iter().any(Option::is_some);
    let any_pp = msa.pp.iter().any(Option::is_some);
    if (any_ss || any_sa || any_pp) && maxgr < 2 {
        maxgr = 2;
    }

    let mut margin = uniqwidth + maxname + 1;
    if maxgc > 0 && maxgc + 6 > margin {
        margin = maxgc + 6;
    }
    if maxgr > 0 && uniqwidth + maxname + maxgr + 7 > margin {
        margin = uniqwidth + maxname + maxgr + 7;
    }

    // Helper: write a left-justified seqname (with optional uniqizing prefix).
    let write_name =
        |out: &mut dyn std::io::Write, i: usize, field: usize| -> std::io::Result<()> {
            if make_unique {
                // "%0*d|%-*s" with uniqwidth-1 and field
                write!(
                    out,
                    "{:0width$}|{}",
                    i,
                    pad_right(&msa.sqname[i], field),
                    width = uniqwidth - 1,
                )
            } else {
                write!(out, "{}", pad_right(&msa.sqname[i], field))
            }
        };

    writeln!(out, "# STOCKHOLM 1.0")?;
    if make_unique {
        writeln!(
            out,
            "# WARNING: seq names have been made unique by adding a prefix of \"<seq#>|\""
        )?;
    }

    // Comments
    for c in &msa.comments {
        writeln!(out, "#{c}")?;
    }
    if !msa.comments.is_empty() {
        writeln!(out)?;
    }

    // GF section
    if let Some(name) = &msa.name {
        writeln!(out, "#=GF {} {}", pad_right("ID", maxgf), name)?;
    }
    if let Some(acc) = &msa.acc {
        writeln!(out, "#=GF {} {}", pad_right("AC", maxgf), acc)?;
    }
    if let Some(desc) = &msa.desc {
        writeln!(out, "#=GF {} {}", pad_right("DE", maxgf), desc)?;
    }
    if let Some(au) = &msa.au {
        writeln!(out, "#=GF {} {}", pad_right("AU", maxgf), au)?;
    }
    write_cutoff(out, "GA", msa.ga, maxgf)?;
    write_cutoff(out, "NC", msa.nc, maxgf)?;
    write_cutoff(out, "TC", msa.tc, maxgf)?;
    for (tag, value) in &msa.gf {
        writeln!(out, "#=GF {} {}", pad_right(tag, maxgf), value)?;
    }
    writeln!(out)?;

    // GS section
    if msa.has_wgts {
        for i in 0..msa.sqname.len() {
            write!(out, "#=GS ")?;
            write_name(out, i, maxname)?;
            writeln!(out, " WT {:.2}", msa.wgt[i])?;
        }
        writeln!(out)?;
    }
    if msa.sqacc.iter().any(Option::is_some) {
        for i in 0..msa.sqname.len() {
            if let Some(acc) = &msa.sqacc[i] {
                write!(out, "#=GS ")?;
                write_name(out, i, maxname)?;
                writeln!(out, " AC {}", acc)?;
            }
        }
        writeln!(out)?;
    }
    if msa.sqdesc.iter().any(Option::is_some) {
        for i in 0..msa.sqname.len() {
            if let Some(de) = &msa.sqdesc[i] {
                write!(out, "#=GS ")?;
                write_name(out, i, maxname)?;
                writeln!(out, " DE {}", de)?;
            }
        }
        writeln!(out)?;
    }
    for (tag, vals) in &msa.gs {
        let gslen = tag.len();
        for (i, v) in vals.iter().enumerate() {
            if let Some(v) = v {
                for tok in v.split('\n').filter(|t| !t.is_empty()) {
                    write!(out, "#=GS ")?;
                    write_name(out, i, maxname)?;
                    writeln!(out, " {} {}", pad_right(tag, gslen), tok)?;
                }
            }
        }
        writeln!(out)?;
    }

    // Alignment blocks
    let alen = msa.alen;
    let mut currpos = 0usize;
    let mut first_block = true;
    while currpos < alen {
        let acpl = (alen - currpos).min(cpl);
        let end = currpos + acpl;
        if !first_block {
            writeln!(out)?;
        }
        first_block = false;

        for i in 0..msa.sqname.len() {
            write_name(out, i, margin - uniqwidth - 1)?;
            out.write_all(b" ")?;
            out.write_all(&textized[i][currpos..end])?;
            writeln!(out)?;

            write_gr(
                out,
                msa,
                i,
                "SS",
                &msa.ss[i],
                maxname,
                margin,
                uniqwidth,
                currpos,
                end,
                make_unique,
            )?;
            write_gr(
                out,
                msa,
                i,
                "SA",
                &msa.sa[i],
                maxname,
                margin,
                uniqwidth,
                currpos,
                end,
                make_unique,
            )?;
            write_gr(
                out,
                msa,
                i,
                "PP",
                &msa.pp[i],
                maxname,
                margin,
                uniqwidth,
                currpos,
                end,
                make_unique,
            )?;
            for (tag, vals) in &msa.gr {
                write_gr(
                    out,
                    msa,
                    i,
                    tag,
                    &vals[i],
                    maxname,
                    margin,
                    uniqwidth,
                    currpos,
                    end,
                    make_unique,
                )?;
            }
        }

        write_gc(out, "SS_cons", &msa.ss_cons, margin, currpos, end)?;
        write_gc(out, "SA_cons", &msa.sa_cons, margin, currpos, end)?;
        write_gc(out, "PP_cons", &msa.pp_cons, margin, currpos, end)?;
        write_gc(out, "RF", &msa.rf, margin, currpos, end)?;
        write_gc(out, "MM", &msa.mm, margin, currpos, end)?;
        for (tag, value) in &msa.gc {
            write_gc_bytes(out, tag, value, margin, currpos, end)?;
        }

        currpos += cpl;
    }
    writeln!(out, "//")?;
    Ok(())
}

/// Render alignment characters as Easel does when writing a digital MSA.
#[cfg(feature = "cli")]
pub(crate) fn textize_alignment_rows(rows: &mut [Vec<u8>], abc: &crate::alphabet::Alphabet) {
    for row in rows {
        for ch in row {
            *ch = textize_alignment_symbol(*ch, abc);
        }
    }
}

fn textize_alignment_symbol(ch: u8, abc: &crate::alphabet::Alphabet) -> u8 {
    let code = if matches!(ch, b'-' | b'.' | b'_') {
        abc.gap_code()
    } else {
        abc.digitize_symbol(ch)
    };
    if matches!(
        code,
        crate::alphabet::DSQ_ILLEGAL | crate::alphabet::DSQ_IGNORED
    ) {
        ch
    } else {
        abc.sym[code as usize]
    }
}

fn write_cutoff(
    out: &mut dyn std::io::Write,
    tag: &str,
    cut: Option<(f32, Option<f32>)>,
    maxgf: usize,
) -> std::io::Result<()> {
    if let Some((a, b)) = cut {
        match b {
            Some(b) => writeln!(out, "#=GF {} {:.1} {:.1}", pad_right(tag, maxgf), a, b),
            None => writeln!(out, "#=GF {} {:.1}", pad_right(tag, maxgf), a),
        }
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_gr(
    out: &mut dyn std::io::Write,
    msa: &FullStockholm,
    i: usize,
    tag: &str,
    data: &Option<Vec<u8>>,
    maxname: usize,
    margin: usize,
    uniqwidth: usize,
    currpos: usize,
    end: usize,
    make_unique: bool,
) -> std::io::Result<()> {
    let Some(data) = data else { return Ok(()) };
    let tagfield = margin - maxname - uniqwidth - 7;
    write!(out, "#=GR ")?;
    if make_unique {
        write!(
            out,
            "{:0width$}|{}",
            i,
            pad_right(&msa.sqname[i], maxname),
            width = uniqwidth - 1,
        )?;
    } else {
        write!(out, "{}", pad_right(&msa.sqname[i], maxname))?;
    }
    write!(out, " {} ", pad_right(tag, tagfield))?;
    out.write_all(&data[currpos..end])?;
    writeln!(out)
}

fn write_gc(
    out: &mut dyn std::io::Write,
    tag: &str,
    data: &Option<Vec<u8>>,
    margin: usize,
    currpos: usize,
    end: usize,
) -> std::io::Result<()> {
    match data {
        Some(d) => write_gc_bytes(out, tag, d, margin, currpos, end),
        None => Ok(()),
    }
}

fn write_gc_bytes(
    out: &mut dyn std::io::Write,
    tag: &str,
    data: &[u8],
    margin: usize,
    currpos: usize,
    end: usize,
) -> std::io::Result<()> {
    let field = margin - 6;
    write!(out, "#=GC {} ", pad_right(tag, field))?;
    out.write_all(&data[currpos..end])?;
    writeln!(out)
}

/// A single aligned row to be serialized by the text-mode MSA writers below.
///
/// These writers operate on already-assembled text alignment rows (as produced
/// by `hmmalign`), independent of the [`Msa`] reader struct. `aseq` holds the
/// aligned text (consensus columns + insert columns, with gap characters).
pub struct WriteRow<'a> {
    pub name: &'a str,
    pub acc: Option<&'a str>,
    pub desc: Option<&'a str>,
    pub aseq: &'a str,
}

/// The common aligned length of `rows` (0 for no rows), or an
/// `InvalidInput` error if they differ. The interleaved writers slice every
/// row by column, so they check this first.
fn write_rows_alen(rows: &[WriteRow<'_>]) -> std::io::Result<usize> {
    let alen = rows.first().map(|r| r.aseq.len()).unwrap_or(0);
    if let Some(row) = rows.iter().find(|r| r.aseq.len() != alen) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "sequence {} has aligned length {}, expected {alen}",
                row.name,
                row.aseq.len()
            ),
        ));
    }
    Ok(alen)
}

/// Write an aligned FASTA (AFA) alignment to `out`.
///
/// Faithful port of Easel's text-mode `esl_msafile_afa_Write`: each record is a
/// `>name [acc] [desc]` header followed by the aligned sequence wrapped at 60
/// columns per line. Aligned text (including gap characters) is emitted verbatim.
///
/// `rows` must contain aligned text rows of equal length in columns.
/// Writes to `out` without flushing it. I/O failures propagate and may
/// leave partial output.
pub fn write_afa(out: &mut dyn std::io::Write, rows: &[WriteRow<'_>]) -> std::io::Result<()> {
    for row in rows {
        write!(out, ">{}", row.name)?;
        if let Some(acc) = row.acc {
            if !acc.is_empty() {
                write!(out, " {}", acc)?;
            }
        }
        if let Some(desc) = row.desc {
            if !desc.is_empty() {
                write!(out, " {}", desc)?;
            }
        }
        writeln!(out)?;
        for chunk in row.aseq.as_bytes().chunks(60) {
            out.write_all(chunk)?;
            writeln!(out)?;
        }
    }
    Ok(())
}

/// Write a CLUSTAL (or CLUSTAL-like) alignment to `out`.
///
/// Faithful port of Easel's text-mode `esl_msafile_clustal_Write`. Emits the
/// magic header (`CLUSTAL 2.1 ...` or `EASEL (...) ...`), then interleaved
/// blocks of 60 columns. Each block is preceded by a blank line, and each block
/// ends with a consensus line: in text mode (where the alphabet is unknown),
/// only `*` (a column with exactly one distinct alphabetic symbol) and ` `
/// appear, matching `make_text_consensus_line`.
///
/// `rows` must contain aligned text rows of equal length in columns.
/// Writes to `out` without flushing it. I/O failures propagate and may
/// leave partial output. Supply ASCII alignment text. Rows of differing
/// lengths return an [`std::io::ErrorKind::InvalidInput`] error before
/// anything is written.
///
/// `clustallike = true` writes an EASEL header using `easel_version`;
/// `false` writes a CLUSTAL 2.1 header and ignores that version string.
pub fn write_clustal(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    clustallike: bool,
    easel_version: &str,
) -> std::io::Result<()> {
    let alen = write_rows_alen(rows)?;
    let consline = text_consensus_line(rows, alen);
    write_clustal_with_consensus(out, rows, alen, clustallike, easel_version, &consline)
}

/// C: esl_msafile_clustal_Write (easel/esl_msafile_clustal.c) for a digital
/// alignment: the consensus line comes from `make_digital_consensus_line`.
/// [`write_clustal`] is the text-mode writer.
fn write_clustal_digital(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    clustallike: bool,
    easel_version: &str,
    abc: &crate::alphabet::Alphabet,
) -> std::io::Result<()> {
    let alen = write_rows_alen(rows)?;
    let consline = digital_consensus_line(rows, alen, abc);
    write_clustal_with_consensus(out, rows, alen, clustallike, easel_version, &consline)
}

/// The body of esl_msafile_clustal_Write once its consensus line is made.
fn write_clustal_with_consensus(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    alen: usize,
    clustallike: bool,
    easel_version: &str,
    consline: &[u8],
) -> std::io::Result<()> {
    let cpl = 60usize;
    let maxnamelen = rows.iter().map(|r| r.name.len()).max().unwrap_or(0);

    if clustallike {
        writeln!(out, "EASEL ({}) multiple sequence alignment", easel_version)?;
    } else {
        writeln!(out, "CLUSTAL 2.1 multiple sequence alignment")?;
    }

    let mut apos = 0usize;
    while apos < alen {
        let end = (apos + cpl).min(alen);
        writeln!(out)?;
        for row in rows {
            let seg = &row.aseq.as_bytes()[apos..end];
            write!(out, "{} ", pad_right(row.name, maxnamelen))?;
            out.write_all(seg)?;
            writeln!(out)?;
        }
        write!(out, "{:<width$} ", "", width = maxnamelen)?;
        out.write_all(&consline[apos..end])?;
        writeln!(out)?;
        apos += cpl;
    }
    Ok(())
}

/// Build the text-mode CLUSTAL consensus line (`esl_msafile_clustal.c`
/// `make_text_consensus_line`). A column gets `*` iff exactly one distinct
/// uppercased A-Z symbol appears in it (no gaps or non-alphabetic symbols);
/// otherwise ` `.
fn text_consensus_line(rows: &[WriteRow<'_>], alen: usize) -> Vec<u8> {
    let mut v = vec![0u32; alen];
    for row in rows {
        for (apos, &ch) in row.aseq.as_bytes().iter().enumerate().take(alen) {
            let x = ch.to_ascii_uppercase() as i32 - b'A' as i32;
            if (0..26).contains(&x) {
                v[apos] |= 1 << x;
            } else {
                v[apos] |= 1 << 26;
            }
        }
    }
    let maxv = (1u32 << 26) - 1;
    let mut consline = vec![b' '; alen];
    for apos in 0..alen {
        let nbits = v[apos].count_ones();
        consline[apos] = if nbits == 1 && v[apos] < maxv {
            b'*'
        } else {
            b' '
        };
    }
    consline
}

/// C: make_digital_consensus_line (easel/esl_msafile_clustal.c). The CLUSTAL
/// consensus line of a digital alignment: `*` for a column of one canonical
/// residue; for protein, `:` or `.` when the column's 2-6 distinct canonical
/// residues all fall in one of CLUSTAL's strong or weak groups; ` ` otherwise,
/// and always when a gap, degenerate residue or other non-canonical symbol
/// appears. Each row's text is mapped through `abc` as Easel digitizes it
/// (case-insensitively).
fn digital_consensus_line(
    rows: &[WriteRow<'_>],
    alen: usize,
    abc: &crate::alphabet::Alphabet,
) -> Vec<u8> {
    // Bits 0..K-1 are canonical residues; bit 63 stands for every other code.
    const OTHER: u64 = 1 << 63;
    let mut v = vec![0u64; alen];
    for row in rows {
        for (apos, &ch) in row.aseq.as_bytes().iter().enumerate().take(alen) {
            let x = abc.digitize_symbol(ch) as usize;
            v[apos] |= if x < abc.k { 1u64 << x } else { OTHER };
        }
    }
    let group = |syms: &str| -> u64 {
        syms.bytes().fold(0u64, |gv, c| {
            let x = abc.digitize_symbol(c) as usize;
            if x < abc.k {
                gv | (1u64 << x)
            } else {
                gv
            }
        })
    };
    const STRONG: [&str; 9] = [
        "STA", "NEQK", "NHQK", "NDEQ", "QHRK", "MILV", "MILF", "HY", "FYW",
    ];
    const WEAK: [&str; 11] = [
        "CSA", "ATV", "SAG", "STNK", "STPA", "SGND", "SNDEQK", "NDEQHK", "NEQHRK", "FVLIM", "HFY",
    ];
    let strong: Vec<u64> = STRONG.iter().map(|g| group(g)).collect();
    let weak: Vec<u64> = WEAK.iter().map(|g| group(g)).collect();
    let is_amino = abc.abc_type == crate::alphabet::AlphabetType::Amino;
    v.iter()
        .map(|&bits| {
            let n = bits.count_ones();
            if n == 0 || n > 6 || bits & OTHER != 0 {
                b' '
            } else if n == 1 {
                b'*'
            } else if !is_amino {
                b' '
            } else if strong.iter().any(|&gv| bits & gv == bits) {
                b':'
            } else if weak.iter().any(|&gv| bits & gv == bits) {
                b'.'
            } else {
                b' '
            }
        })
        .collect()
}

/// Write a PSIBLAST alignment to `out`.
///
/// Faithful port of the text-mode `esl_msafile_psiblast_Write`: interleaved
/// blocks of 60 columns, `name  aseq` rows (names left-justified to a common
/// width followed by two spaces), blocks separated by a blank line.
///
/// Each column is classified as consensus or insert from `rf` (a column is
/// consensus iff `rf[col]` is alphanumeric; if `rf` is `None`, the first row is
/// used as the reference, matching Easel). Within each column an alphanumeric
/// symbol is uppercased in consensus columns and lowercased in insert columns;
/// every non-residue character becomes `-`.
///
/// `rows` must contain aligned text rows of equal length in columns.
/// Writes to `out` without flushing it. I/O failures propagate and may
/// leave partial output. Supply ASCII alignment text. Rows of differing
/// lengths return an [`std::io::ErrorKind::InvalidInput`] error before
/// anything is written.
///
/// If supplied, `rf` is a zero-based reference annotation with one byte per
/// alignment column; it must cover the full alignment width.
pub fn write_psiblast(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    rf: Option<&str>,
) -> std::io::Result<()> {
    let cpl = 60usize;
    let alen = write_rows_alen(rows)?;
    let maxnamelen = rows.iter().map(|r| r.name.len()).max().unwrap_or(0);
    let rf_bytes = rf.map(|s| s.as_bytes());
    let first = rows.first().map(|r| r.aseq.as_bytes());

    let is_consensus = |col: usize| -> bool {
        match rf_bytes {
            Some(rf) => rf.get(col).is_some_and(|c| c.is_ascii_alphanumeric()),
            None => first.is_some_and(|f| f.get(col).is_some_and(|c| c.is_ascii_alphanumeric())),
        }
    };

    let mut pos = 0usize;
    while pos < alen {
        let end = (pos + cpl).min(alen);
        for row in rows {
            let seq = row.aseq.as_bytes();
            let mut buf = Vec::with_capacity(end - pos);
            for (offset, &sym) in seq[pos..end].iter().enumerate() {
                let col = pos + offset;
                let is_residue = sym.is_ascii_alphanumeric();
                let ch = if is_consensus(col) {
                    if is_residue {
                        sym.to_ascii_uppercase()
                    } else {
                        b'-'
                    }
                } else if is_residue {
                    sym.to_ascii_lowercase()
                } else {
                    b'-'
                };
                buf.push(ch);
            }
            write!(out, "{}  ", pad_right(row.name, maxnamelen))?;
            out.write_all(&buf)?;
            writeln!(out)?;
        }
        if end < alen {
            writeln!(out)?;
        }
        pos += cpl;
    }
    Ok(())
}

/// Write a SELEX alignment to `out`.
///
/// Faithful port of the text-mode core of `esl_msafile_selex_Write`: interleaved
/// blocks of 60 columns, each row written as `name aseq` with names
/// left-justified to a common width (minimum 4, to accommodate `#=RF` etc.).
/// Blocks after the first are separated by a blank line. An optional `rf`
/// reference line is written as `#=RF` at the top of each block.
///
/// `rows` must contain aligned text rows of equal length in columns.
/// Writes to `out` without flushing it. I/O failures propagate and may
/// leave partial output. Supply ASCII alignment text. Rows of differing
/// lengths return an [`std::io::ErrorKind::InvalidInput`] error before
/// anything is written.
///
/// If supplied, `rf` is a zero-based reference annotation with one byte per
/// alignment column; it must cover the full alignment width.
pub fn write_selex(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    rf: Option<&str>,
) -> std::io::Result<()> {
    write_selex_annotated(
        out,
        rows,
        SelexAnnotations {
            rf: rf.map(str::as_bytes),
            ..SelexAnnotations::default()
        },
    )
}

#[derive(Default)]
struct SelexAnnotations<'a> {
    ss_cons: Option<&'a [u8]>,
    rf: Option<&'a [u8]>,
    mm: Option<&'a [u8]>,
    ss: &'a [Option<Vec<u8>>],
    sa: &'a [Option<Vec<u8>>],
}

#[cfg(feature = "cli")]
pub(crate) fn write_selex_full(
    out: &mut dyn std::io::Write,
    msa: &FullStockholm,
) -> std::io::Result<()> {
    let rows = msa
        .sqname
        .iter()
        .zip(&msa.aseq)
        .map(|(name, aseq)| {
            Ok(WriteRow {
                name,
                acc: None,
                desc: None,
                aseq: std::str::from_utf8(aseq).map_err(|error| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, error)
                })?,
            })
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    write_selex_annotated(
        out,
        &rows,
        SelexAnnotations {
            ss_cons: msa.ss_cons.as_deref(),
            rf: msa.rf.as_deref(),
            mm: msa.mm.as_deref(),
            ss: &msa.ss,
            sa: &msa.sa,
        },
    )
}

fn write_selex_annotated(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    annotation: SelexAnnotations<'_>,
) -> std::io::Result<()> {
    let cpl = 60usize;
    let alen = write_rows_alen(rows)?;
    let maxnamelen = rows.iter().map(|r| r.name.len()).max().unwrap_or(0).max(4);

    let mut apos = 0usize;
    while apos < alen {
        let end = (apos + cpl).min(alen);
        if apos != 0 {
            writeln!(out)?;
        }
        for (tag, text) in [
            ("#=CS", annotation.ss_cons),
            ("#=RF", annotation.rf),
            ("#=MM", annotation.mm),
        ] {
            if let Some(text) = text {
                write_selex_line(out, tag, maxnamelen, text, apos, end)?;
            }
        }
        for (i, row) in rows.iter().enumerate() {
            write_selex_line(out, row.name, maxnamelen, row.aseq.as_bytes(), apos, end)?;
            for (tag, per_row) in [("#=SS", annotation.ss), ("#=SA", annotation.sa)] {
                if let Some(Some(text)) = per_row.get(i) {
                    write_selex_line(out, tag, maxnamelen, text, apos, end)?;
                }
            }
        }
        apos += cpl;
    }
    Ok(())
}

fn write_selex_line(
    out: &mut dyn std::io::Write,
    name: &str,
    width: usize,
    row: &[u8],
    start: usize,
    end: usize,
) -> std::io::Result<()> {
    write!(out, "{} ", pad_right(name, width))?;
    out.write_all(row.get(start..end.min(row.len())).unwrap_or(&[]))?;
    writeln!(out)
}

/// Write a PHYLIP alignment to `out` (interleaved if `sequential` is false,
/// sequential otherwise).
///
/// Faithful port of the text-mode `phylip_interleaved_Write` /
/// `phylip_sequential_Write`. Header is ` <nseq> <alen>`. Names are truncated /
/// padded to `namewidth` (strict PHYLIP = 10) and only appear on the first line
/// of each sequence. Residues per line default to 60. Text symbols are rectified
/// per `phylip_rectify_output_seq_text`: lowercase to uppercase, `.`/`_`/space to
/// `-`, and `~` to `?`.
///
/// `rows` must contain aligned text rows of equal length in columns.
/// Writes to `out` without flushing it. I/O failures propagate and may
/// leave partial output. Supply ASCII alignment text. Rows of differing
/// lengths return an [`std::io::ErrorKind::InvalidInput`] error before
/// anything is written.
pub fn write_phylip(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    sequential: bool,
) -> std::io::Result<()> {
    let rpl = 60usize;
    let namewidth = 10usize;
    let alen = write_rows_alen(rows)?;

    let rectify = |seg: &[u8]| -> Vec<u8> {
        seg.iter()
            .map(|&ch| {
                let ch = ch.to_ascii_uppercase();
                match ch {
                    b'.' | b'_' | b' ' => b'-',
                    b'~' => b'?',
                    other => other,
                }
            })
            .collect()
    };

    if sequential {
        writeln!(out, " {} {}", rows.len(), alen)?;
        for row in rows {
            let seq = row.aseq.as_bytes();
            let mut apos = 0usize;
            while apos < alen {
                let end = (apos + rpl).min(alen);
                let seg = rectify(&seq[apos..end]);
                if apos == 0 {
                    crate::output::write_pad_truncated(out, row.name, namewidth, namewidth)?;
                    write!(out, " ")?;
                }
                out.write_all(&seg)?;
                writeln!(out)?;
                apos += rpl;
            }
        }
    } else {
        write!(out, " {} {}", rows.len(), alen)?;
        let mut apos = 0usize;
        while apos < alen {
            let end = (apos + rpl).min(alen);
            writeln!(out)?;
            for row in rows {
                let seg = rectify(&row.aseq.as_bytes()[apos..end]);
                if apos == 0 {
                    crate::output::write_pad_truncated(out, row.name, namewidth, namewidth)?;
                    write!(out, " ")?;
                }
                out.write_all(&seg)?;
                writeln!(out)?;
            }
            apos += rpl;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_alphabet_guess_skips_each_formats_names_and_headers() {
        // 600 DNA residues; names full of protein letters.
        let dna = "ACGT".repeat(150);
        let phylip = format!(" 1 600\nEEEEEEEEEE{dna}\n");
        assert_eq!(
            guess_alignment_file_alphabet(phylip.as_bytes(), MsaFormat::Phylip),
            Some(AlphabetType::Dna)
        );
        let clustal = format!("CLUSTAL W EEEEEEEEEEEEEEEE alignment\n\nEEEEEEEE {dna}\n");
        assert_eq!(
            guess_alignment_file_alphabet(clustal.as_bytes(), MsaFormat::Clustal),
            Some(AlphabetType::Dna)
        );
        let afa = format!(">EEEEEEEEEEEEEEEEEEEE\n{dna}\n");
        assert_eq!(
            guess_alignment_file_alphabet(afa.as_bytes(), MsaFormat::Afa),
            Some(AlphabetType::Dna)
        );
        let sto = format!("# STOCKHOLM 1.0\n#=GF DE EEEEEEEEEEEEEEEE\nEEEEEEEE {dna}\n//\n");
        assert_eq!(
            guess_alignment_file_alphabet(sto.as_bytes(), MsaFormat::Stockholm),
            Some(AlphabetType::Dna)
        );
        // Only A, C and G: Easel cannot tell DNA from protein.
        assert_eq!(
            guess_alignment_file_alphabet(
                b"# STOCKHOLM 1.0\ns1 ACGACG\n//\n",
                MsaFormat::Stockholm
            ),
            None
        );
        // A banner with no data after it.
        assert_eq!(
            guess_alignment_file_alphabet(b"\n\n", MsaFormat::Clustal),
            None
        );
    }

    #[test]
    fn psiblast_reader_joins_blocks_and_sets_rf() {
        let text = "q  AC-Dg\ns  ACE-g\n\nq  EF\ns  EF\n";
        let msa = parse_psiblast_alignment(text, "x".into()).unwrap();
        assert_eq!(msa.aseq, vec![b"AC-DgEF".to_vec(), b"ACE-gEF".to_vec()]);
        assert_eq!(msa.rf.as_deref(), Some(&b"xxxx.xx"[..]));
        assert!(parse_psiblast_alignment("q AC\ns ACD\n", "x".into()).is_err());
        assert!(parse_psiblast_alignment("q AC\n\nr AC\n", "x".into()).is_err());
    }

    #[test]
    fn clustal_like_header_need_not_start_with_clustal() {
        let body = "\n\ns1 ACGT\ns2 ACGT\n";
        let muscle = format!("MUSCLE (3.8) multiple sequence alignment{body}");
        assert!(parse_clustal_alignment(&muscle, "x".into(), false).is_err());
        assert!(parse_clustal_alignment(&muscle, "x".into(), true).is_ok());
        let no_word = format!("CLUSTAL W{body}");
        assert!(parse_clustal_alignment(&no_word, "x".into(), false).is_err());
    }

    fn selex(text: &str) -> HmmerResult<Option<Msa>> {
        parse_selex_alignment(text, "x".into())
    }

    fn selex_err(text: &str) -> String {
        match selex(text) {
            Err(HmmerError::Format(msg)) => msg,
            other => panic!("expected a format error, got {other:?}"),
        }
    }

    #[test]
    fn selex_spaces_are_gaps_and_block_spans_all_lines() {
        // The example from esl_msafile_selex.c: names may overlap the data.
        let text = "seq1_longname ACDEFGHIKL\nseq2      MNPQACDEFGHIKLWY\nseq3   ACD EFGHIKLM\n";
        let msa = selex(text).unwrap().unwrap();
        assert_eq!(msa.sqname, ["seq1_longname", "seq2", "seq3"]);
        assert_eq!(
            msa.aseq,
            [
                b".......ACDEFGHIKL..".to_vec(),
                b"...MNPQACDEFGHIKLWY".to_vec(),
                b"ACD.EFGHIKLM.......".to_vec(),
            ]
        );
        assert_eq!(msa.alen, 19);
        assert_eq!(msa.rf, None);
    }

    #[test]
    fn selex_annotation_lines_over_two_blocks() {
        let text = "# a comment\n\
                    #=RF   xxxxx.xxxx\n\
                    #=CS   >>>>...<<<<\n\
                    seq1   ACDEF.GHIK\n\
                    #=SS   HHHHH.EEEE\n\
                    #=SA   0123456789\n\
                    seq2   ACDEFWGHIK\n\
                    \n\
                    #=RF   xxx\n\
                    #=CS   ...\n\
                    seq1   LMN\n\
                    #=SS   CCC\n\
                    # comment inside a block\n\
                    #=SA   111\n\
                    seq2   LMN\n";
        let msa = selex(text).unwrap().unwrap();
        assert_eq!(
            msa.aseq,
            [b"ACDEF.GHIK.LMN".to_vec(), b"ACDEFWGHIK.LMN".to_vec()]
        );
        // C (esl-reformat stockholm) pads the shorter #=CS block with '.'.
        assert_eq!(msa.rf.as_deref(), Some(&b"xxxxx.xxxx.xxx"[..]));
        assert_eq!(msa.ss_cons.as_deref(), Some(&b">>>>...<<<<..."[..]));
        assert_eq!(msa.alen, 14);
    }

    #[test]
    fn selex_quirks_match_easel() {
        // A first line without data leaves the block's leftmost at -1 and
        // its rightmost at the end of the name (C: 16 columns, not 10).
        let msa = selex("seq1\nseq2 ACDEFGHIKL\nseq3 ACDEFGHIKL\n")
            .unwrap()
            .unwrap();
        assert_eq!(msa.aseq[0], b"................");
        assert_eq!(msa.aseq[1], b"......ACDEFGHIKL");
        // A block whose lines have no data still adds the names' width.
        let msa = selex("seq1 ACDEF\nseq2 ACDEF\n\nseq1\nseq2\n\nseq1 GH\nseq2 GH\n")
            .unwrap()
            .unwrap();
        assert_eq!(msa.aseq[0], b"ACDEF.....GH");
        // A repeated #=MM line overwrites; "#=GF" and " #" lines are sequences.
        let msa = selex("#=MM 00000\n#=MM 11111\nseq1 ACDEF\n")
            .unwrap()
            .unwrap();
        assert_eq!(msa.mm.as_deref(), Some(&b"11111"[..]));
        let msa = selex("s1 ACDEF\n#=GF ACDEF\n # x ACDEF\n")
            .unwrap()
            .unwrap();
        assert_eq!(msa.sqname, ["s1", "#=GF", "#"]);
        assert_eq!(msa.aseq[2], b"x.ACDEF");
        // CRLF line ends; annotation is copied verbatim, spaces included.
        let msa = selex("s1 ACDEF\r\ns2 ACDEF\r\n\r\ns1 GH\r\ns2 GH\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(msa.aseq[0], b"ACDEFGH");
        let msa = selex("#=RF xxxx x\ns1   ACDE F\n").unwrap().unwrap();
        assert_eq!(msa.rf.as_deref(), Some(&b"xxxx x"[..]));
        assert_eq!(msa.aseq[0], b"ACDE.F");
        // Only comments and blank lines: no alignment (C: eslEOF).
        assert!(selex("# only a comment\n\n  \n").unwrap().is_none());
        assert!(selex("").unwrap().is_none());
    }

    #[test]
    fn selex_errors_carry_easel_messages() {
        let cases = [
            (
                "s1 ACDEF\ns2 ACDEF\n\ns1 ACDEF\n",
                "expected 2 lines in block, saw 1",
            ),
            ("#=SS HHHHH\ns1 ACDEF\n", "#=SS must follow a sequence"),
            ("#=SA 00000\ns1 ACDEF\n", "#=SA must follow a sequence"),
            (
                "#=RF xxxxx\n#=RF xxxxx\ns1 ACDEF\n",
                "Too many #=RF lines for block",
            ),
            (
                "#=CS .....\n#=CS .....\ns1 ACDEF\n",
                "Too many #=CS lines for block",
            ),
            (
                "s1 ACDEF\n#=SS HHHHH\n#=SS HHHHH\n",
                "Too many #=SS lines for seq",
            ),
            (
                "s1 ACDEF\n#=SA 00000\n#=SA 00000\n",
                "Too many #=SA lines for seq",
            ),
            (
                "s1 ACDEF\ns2 ACDEF\n\ns2 ACDEF\ns1 ACDEF\n",
                "expected sequence s1 at this line of block",
            ),
            (
                "#=RF xxxxx\ns1 ACDEF\n\ns1 ACDEF\n#=RF xxxxx\n",
                "sequence line isn't in expected order in block",
            ),
            (
                "s1 ACDEF\n#=RF xxxxx\n\n#=RF xxxxx\ns1 ACDEF\n",
                "#=RF line isn't in expected order in block",
            ),
            ("s1 ACD\tEF\n", "illegal residue(s) in input line"),
            ("s1 ACD\u{e9}EF\n", "illegal residue(s) in input line"),
            (
                "s1 \u{b}\ns2 ACDEF\n",
                "unexpected inconsistency appending a sequence",
            ),
        ];
        for (text, msg) in cases {
            let err = selex_err(text);
            assert!(err.starts_with(msg), "{text:?}: got {err:?}");
        }
        assert_eq!(
            selex_err("s1 ACDEF\n#=SS HHHHH\n#=SS HHHHH\n"),
            "Too many #=SS lines for seq (at or near line 3)"
        );
        // No sequence lines at all: C aborts on a zero-size allocation.
        assert!(selex("#=RF xxxxx\n#=CS .....\n").is_err());
    }

    #[test]
    fn test_read_20aa_stockholm() {
        let msas = read_stockholm(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/20aa.sto"
        )))
        .unwrap();
        assert_eq!(msas.len(), 1);
        let msa = &msas[0];
        assert_eq!(msa.name, "test");
        assert_eq!(msa.nseq, 10);
        assert_eq!(msa.alen, 20);
        assert!(msa.rf.is_some());
    }

    #[test]
    fn test_read_globins4_stockholm() {
        let msas = read_stockholm(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/globins4.sto"
        )))
        .unwrap();
        assert_eq!(msas.len(), 1);
        let msa = &msas[0];
        assert_eq!(msa.nseq, 4);
        assert!(msa.alen > 100);
    }

    #[test]
    fn stockholm_de_and_au_last_line_wins() {
        // C `esl_msa_SetDesc`/`SetAuthor` (called from stockholm_parse_gf) free
        // and overwrite the field: the LAST #=GF DE / #=GF AU line wins. Verified
        // with `esl-reformat stockholm` on this input (emits "second part" /
        // "Author Two" only).
        let input = b"# STOCKHOLM 1.0\n#=GF ID testaln\n#=GF DE first part\n#=GF DE second part\n#=GF AU Author One\n#=GF AU Author Two\nseq1 ACDEF\nseq2 ACDEG\n//\n";
        let msas = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap();
        let msa = &msas[0];
        assert_eq!(msa.desc.as_deref(), Some("second part"));
        assert_eq!(msa.author.as_deref(), Some("Author Two"));
    }

    #[test]
    fn rejects_unterminated_stockholm_block() {
        let input = b"# STOCKHOLM 1.0\nseq AC\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("missing // terminator"));
    }

    #[test]
    fn rejects_mismatched_stockholm_row_lengths() {
        let input = b"# STOCKHOLM 1.0\nseq1 AC\nseq2 A\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("aligned length"));
    }

    #[test]
    fn parses_stockholm_description_and_pp_annotations() {
        let input =
            b"# STOCKHOLM 1.0\n#=GS s1 DE first desc\ns1 AC\n#=GR s1 PP 9*\n#=GC PP_cons 8*\n//\n";
        let msas = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap();
        let msa = &msas[0];
        assert_eq!(msa.sqdesc[0], "first desc");
        assert!(msa.weights.is_none());
        assert_eq!(msa.pp[0].as_deref(), Some(&b"9*"[..]));
        assert_eq!(msa.pp_cons.as_deref(), Some(&b"8*"[..]));
    }

    #[test]
    fn parses_stockholm_author_and_cutoffs() {
        let input = b"# STOCKHOLM 1.0\n#=GF AU first author\n#=GF AU second author\n#=GF GA 25.0 24.5\n#=GF TC 30.0;\n#=GF NC -1.0 -2.0;\ns1 AC\n//\n";
        let records = read_stockholm_preserved_from_reader(BufReader::new(&input[..])).unwrap();
        let record = &records[0];
        // C `esl_msa_SetAuthor` overwrites: the LAST #=GF AU line wins (verified
        // with `esl-reformat stockholm`).
        assert_eq!(record.msa.author.as_deref(), Some("second author"));
        assert_eq!(record.msa.cutoffs.ga, Some([25.0, 24.5]));
        assert_eq!(record.msa.cutoffs.tc, Some([30.0, 30.0]));
        assert_eq!(record.msa.cutoffs.nc, Some([-1.0, -2.0]));
    }

    #[test]
    fn parses_stockholm_sequence_weights() {
        let input = b"# STOCKHOLM 1.0\n#=GS s1 WT 0.25\n#=GS s2 WT 1.75\ns1 AC\ns2 AC\n//\n";
        let msas = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap();
        assert_eq!(msas[0].weights.as_deref(), Some(&[0.25, 1.75][..]));

        let input = b"# STOCKHOLM 1.0\n#=GS s1 WT 0.25\ns1 AC\ns2 AC\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("without a weight for s2"));
    }

    #[test]
    fn rejects_stockholm_id_with_extra_fields() {
        let input = b"# STOCKHOLM 1.0\n#=GF ID test with cruft\ns1 AC\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("exactly one name token"));
    }

    #[test]
    fn rejects_duplicate_stockholm_sequence_descriptions() {
        let input = b"# STOCKHOLM 1.0\n#=GS s1 DE first\n#=GS s1 DE second\ns1 AC\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("more than one DE annotation"));
    }

    #[test]
    fn rejects_invalid_stockholm_pp_annotations() {
        let input = b"# STOCKHOLM 1.0\ns1 AC\n#=GR s1 PP 9A\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("invalid PP character"));

        let input = b"# STOCKHOLM 1.0\ns1 AC\n#=GR missing PP 9*\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("unknown sequence"));
    }

    #[test]
    fn rejects_stockholm_duplicate_sequence_row_in_block() {
        let input = b"# STOCKHOLM 1.0\ns1 AC\ns1 GU\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("more than once in the same block"));
    }

    #[test]
    fn rejects_stockholm_multiblock_order_mismatch() {
        let input = b"# STOCKHOLM 1.0\ns1 AC\ns2 AC\n\ns2 GU\ns1 GU\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("out of order"));
    }

    #[test]
    fn rejects_stockholm_multiblock_gc_order_mismatch() {
        let input =
            b"# STOCKHOLM 1.0\ns1 AC\n#=GC RF xx\n#=GC PP_cons 99\n\ns1 GU\n#=GC PP_cons 99\n#=GC RF xx\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("out of order"));
        assert!(err.to_string().contains("#=GC PP_cons"));
    }

    #[test]
    fn rejects_stockholm_multiblock_gr_order_mismatch() {
        let input =
            b"# STOCKHOLM 1.0\ns1 AC\ns2 AC\n#=GR s1 PP 99\n#=GR s2 PP 88\n\ns1 GU\ns2 GU\n#=GR s2 PP 88\n#=GR s1 PP 99\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("out of order"));
        assert!(err.to_string().contains("#=GR s2 PP"));
    }

    #[test]
    fn accepts_stockholm_multiblock_same_order() {
        let input = b"# STOCKHOLM 1.0\ns1 AC\ns2 AC\n\ns1 GU\ns2 GU\n//\n";
        let msas = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap();
        assert_eq!(msas[0].aseq[0], b"ACGU");
        assert_eq!(msas[0].aseq[1], b"ACGU");
    }

    #[test]
    fn parses_a2m_consensus_and_insert_columns() {
        let input = b">s1 first\nGAATTC\n>s2 second\nGAaATTC\n";
        let mut reader = &input[..];
        let msas = read_a2m_from_reader(&mut reader, "toy".to_string()).unwrap();
        let msa = &msas[0];
        assert_eq!(msa.name, "toy");
        assert_eq!(msa.sqname, ["s1", "s2"]);
        assert_eq!(msa.sqdesc, ["first", "second"]);
        assert_eq!(msa.alen, 7);
        // Insert-column gaps are '.' (C esl-reformat emits "GA.ATTC"), verified
        // against `esl-reformat afa` on the same A2M input.
        assert_eq!(msa.aseq[0], b"GA.ATTC");
        assert_eq!(msa.aseq[1], b"GAaATTC");
        assert_eq!(msa.rf.as_deref(), Some(&b"xx.xxxx"[..]));
    }

    #[test]
    fn rejects_a2m_rows_with_different_consensus_counts() {
        let input = b">s1\nGAATTC\n>s2\nGAaTTC\n";
        let mut reader = &input[..];
        let err = read_a2m_from_reader(&mut reader, "toy".to_string()).unwrap_err();
        assert!(err.to_string().contains("consensus columns"));
    }

    #[test]
    fn reads_a2m_with_no_consensus_columns_as_all_inserts() {
        // Easel accepts it (hmmbuild builds from such an input).
        let input = b">s1\nacdef\n>s2\nac\n";
        let mut reader = &input[..];
        let msa = read_a2m_from_reader(&mut reader, "toy".to_string())
            .unwrap()
            .remove(0);
        assert_eq!(msa.alen, 5);
        assert_eq!(msa.aseq[0], b"acdef");
        assert_eq!(msa.aseq[1], b"ac...");
        assert_eq!(msa.rf.as_deref(), Some(&b"....."[..]));
    }

    #[test]
    fn full_reader_buckets_tags_and_writer_reflows() {
        // GF specials (ID/AC/DE) + arbitrary XX; GS DE + arbitrary OS; GR SS/PP
        // (input order PP then SS -> writer emits SS then PP); GC SS_cons/RF/MM
        // (writer order SS_cons, ..., RF, MM, then arbitrary). Written in text
        // mode (abc=None) so residues pass through verbatim.
        let input = b"# STOCKHOLM 1.0\n#=GF ID meta\n#=GF AC PF1\n#=GF DE a desc\n#=GF XX extra gf\n#=GS s1 DE seq desc\n#=GS s1 OS extra gs\ns1 ACDEFG\n#=GR s1 PP 999999\n#=GR s1 SS HHHHHH\n#=GC RF xxxxxx\n#=GC SS_cons <<<<<<\n#=GC MM ......\n//\n";
        let msas = read_stockholm_full_from_reader(BufReader::new(&input[..])).unwrap();
        assert_eq!(msas.len(), 1);
        let m = &msas[0];
        assert_eq!(m.name.as_deref(), Some("meta"));
        assert_eq!(m.acc.as_deref(), Some("PF1"));
        assert_eq!(m.desc.as_deref(), Some("a desc"));
        assert_eq!(m.gf, vec![("XX".to_string(), "extra gf".to_string())]);
        assert_eq!(m.sqdesc[0].as_deref(), Some("seq desc"));
        assert_eq!(m.gs[0].0, "OS");
        assert_eq!(m.ss[0].as_deref(), Some(&b"HHHHHH"[..]));
        assert_eq!(m.pp[0].as_deref(), Some(&b"999999"[..]));
        assert_eq!(m.ss_cons.as_deref(), Some(&b"<<<<<<"[..]));
        assert_eq!(m.rf.as_deref(), Some(&b"xxxxxx"[..]));

        let mut out = Vec::new();
        write_stockholm_full(&mut out, m, 200, None).unwrap();
        let s = String::from_utf8(out).unwrap();
        // GF reflow: arbitrary XX after the specials.
        let idx_de = s.find("#=GF DE a desc\n").unwrap();
        let idx_xx = s.find("#=GF XX extra gf\n").unwrap();
        assert!(idx_de < idx_xx);
        // GS: DE group then OS group, each with a blank line after.
        assert!(s.contains("#=GS s1 DE seq desc\n\n#=GS s1 OS extra gs\n\n"));
        // GR reordered: SS before PP.
        let idx_ss = s.find("#=GR s1 SS").unwrap();
        let idx_pp = s.find("#=GR s1 PP").unwrap();
        assert!(idx_ss < idx_pp);
        // GC reordered: SS_cons, then RF, then MM.
        let i_ss = s.find("#=GC SS_cons").unwrap();
        let i_rf = s.find("#=GC RF").unwrap();
        let i_mm = s.find("#=GC MM").unwrap();
        assert!(i_ss < i_rf && i_rf < i_mm);
        assert!(s.ends_with("//\n"));
    }

    #[test]
    fn full_writer_normalizes_gaps_with_alphabet() {
        // Digital-mode write (abc=Some) normalizes '.'/'_' gap chars to '-' in
        // sequences (esl_abc_TextizeN), matching alimask; #=GC RF stays text.
        let input = b"# STOCKHOLM 1.0\ns1 AC.DEF\ns2 AC_DEF\n#=GC RF xx.xxx\n//\n";
        let m = read_stockholm_full_from_reader(BufReader::new(&input[..]))
            .unwrap()
            .remove(0);
        let mut out = Vec::new();
        write_stockholm_full(&mut out, &m, 200, Some(&crate::alphabet::Alphabet::amino())).unwrap();
        let s = String::from_utf8(out).unwrap();
        // Gap chars '.' and '_' normalize to '-'; margin is driven by #=GC RF
        // (maxgc=2 -> margin=8), so names pad to width 7.
        assert!(s.contains("s1      AC-DEF\n"), "{s}");
        assert!(s.contains("s2      AC-DEF\n"), "{s}");
        // RF annotation is not a digitized sequence; its '.' is preserved.
        assert!(s.contains("#=GC RF xx.xxx\n"), "{s}");
    }

    #[test]
    fn full_writer_blockwraps_at_cpl() {
        let input = b"# STOCKHOLM 1.0\ns1 AAAACCCCGG\ns2 AAAACCCCGG\n//\n";
        let m = read_stockholm_full_from_reader(BufReader::new(&input[..]))
            .unwrap()
            .remove(0);
        let mut out = Vec::new();
        write_stockholm_full(&mut out, &m, 5, None).unwrap();
        let s = String::from_utf8(out).unwrap();
        // alen=10, cpl=5 -> two blocks separated by a blank line.
        assert!(
            s.contains("s1 AAAAC\ns2 AAAAC\n\ns1 CCCGG\ns2 CCCGG\n//\n"),
            "{s}"
        );
    }

    #[test]
    fn rejects_stockholm_junk_preamble() {
        let input = b"junk\n# STOCKHOLM 1.0\ns1 AC\n//\n";
        let err = read_stockholm_from_reader(BufReader::new(&input[..])).unwrap_err();
        assert!(err.to_string().contains("Expected Stockholm header"));
    }

    #[test]
    fn text_msa_reader_rejects_oversized_input_before_full_allocation() {
        let input = b"# STOCKHOLM 1.0\ns1 AC\n//\n";
        let err = read_text_msa_to_string_with_limit(&mut &input[..], 8).unwrap_err();
        assert!(err.to_string().contains("MSA input exceeds 8 bytes"));
    }
}

/// C: esl_msafile_a2m_Write (easel/esl_msafile_a2m.c)
///
/// Write an A2M alignment: consensus columns (those whose `rf` character is
/// alphanumeric) in upper case with `-` for gaps; residues in insert columns
/// in lower case, and insert-column gaps omitted. Lines are wrapped at 60
/// characters. For amino acid alignments `O` is written as `X`, as Easel does.
pub fn write_a2m(
    out: &mut dyn std::io::Write,
    rows: &[WriteRow<'_>],
    rf: &str,
    is_amino: bool,
) -> std::io::Result<()> {
    for row in rows {
        write!(out, ">{}", row.name)?;
        if let Some(acc) = row.acc.filter(|acc| !acc.is_empty()) {
            write!(out, " {acc}")?;
        }
        if let Some(desc) = row.desc.filter(|desc| !desc.is_empty()) {
            write!(out, " {desc}")?;
        }
        writeln!(out)?;
        let mut seq = String::with_capacity(row.aseq.len());
        for (ch, rfc) in row.aseq.chars().zip(rf.chars()) {
            if rfc.is_ascii_alphanumeric() {
                if ch.is_ascii_alphabetic() {
                    let up = ch.to_ascii_uppercase();
                    seq.push(if is_amino && up == 'O' { 'X' } else { up });
                } else {
                    seq.push('-');
                }
            } else if ch.is_ascii_alphabetic() {
                let low = ch.to_ascii_lowercase();
                seq.push(if is_amino && low == 'o' { 'x' } else { low });
            }
        }
        let chars: Vec<char> = seq.chars().collect();
        for chunk in chars.chunks(60) {
            writeln!(out, "{}", chunk.iter().collect::<String>())?;
        }
    }
    Ok(())
}

/// Multiple-alignment file formats that can be written (C: the formats
/// `esl_msafile_Write` supports, as named by `esl_msafile_EncodeFormat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MsaFormat {
    /// Stockholm, in 200-column blocks.
    Stockholm,
    /// Pfam: Stockholm with each sequence on one line.
    Pfam,
    /// A2M (consensus columns from `#=GC RF`, else from the first sequence).
    A2m,
    /// PSI-BLAST.
    Psiblast,
    /// Aligned FASTA.
    Afa,
    /// CLUSTAL.
    Clustal,
    /// CLUSTAL-like (MUSCLE style header).
    ClustalLike,
    /// SELEX.
    Selex,
    /// Interleaved PHYLIP.
    Phylip,
    /// Sequential PHYLIP.
    Phylips,
}

impl MsaFormat {
    /// Parse a format name as Easel does (case-insensitive: `stockholm`,
    /// `pfam`, `a2m`, `psiblast`, `afa`, `clustal`, `clustallike`, `selex`,
    /// `phylip`, `phylips`).
    pub fn from_name(name: &str) -> Option<Self> {
        let n = name.to_ascii_lowercase();
        Some(match n.as_str() {
            "stockholm" => Self::Stockholm,
            "pfam" => Self::Pfam,
            "a2m" => Self::A2m,
            "psiblast" => Self::Psiblast,
            "afa" => Self::Afa,
            "clustal" => Self::Clustal,
            "clustallike" => Self::ClustalLike,
            "selex" => Self::Selex,
            "phylip" => Self::Phylip,
            "phylips" => Self::Phylips,
            _ => return None,
        })
    }

    /// The format's name in messages, e.g. `"aligned FASTA"`
    /// (C: esl_msafile_DecodeFormat).
    pub fn description(self) -> &'static str {
        match self {
            Self::Stockholm => "Stockholm",
            Self::Pfam => "Pfam",
            Self::A2m => "UCSC A2M",
            Self::Psiblast => "PSI-BLAST",
            Self::Selex => "SELEX",
            Self::Afa => "aligned FASTA",
            Self::Clustal => "Clustal",
            Self::ClustalLike => "Clustal-like",
            Self::Phylip => "PHYLIP (interleaved)",
            Self::Phylips => "PHYLIP (sequential)",
        }
    }
}

/// C: esl_msafile_GuessAlphabet (hmmer/easel/esl_msafile.c), dispatching to
/// the per-format scanners esl_msafile_{stockholm,a2m,afa,psiblast,selex,
/// clustal,phylip}_GuessAlphabet
///
/// Guess the alphabet of an alignment file from its text, as `hmmbuild` and
/// `alimask` do when no `--amino`/`--dna`/`--rna` is given. Each format's
/// scanner counts the letters on its sequence lines (skipping names,
/// headers and annotation the way that format's reader would) across the
/// whole file, guessing after 500, 5,000 and 50,000 residues and stopping at
/// the first confident guess; otherwise it guesses from all of them.
/// `None` means the alphabet cannot be guessed.
pub fn guess_alignment_file_alphabet(text: &[u8], format: MsaFormat) -> Option<AlphabetType> {
    guess_alignment_file_alphabet_namewidth(text, format, 10)
}

/// C: esl_msafile_GuessAlphabet (hmmer/easel/esl_msafile.c), with the
/// PHYLIP name width that format guessing found (C: `afp->fmtd.namewidth`).
pub(crate) fn guess_alignment_file_alphabet_namewidth(
    text: &[u8],
    format: MsaFormat,
    phylip_namewidth: usize,
) -> Option<AlphabetType> {
    let mut lines = text
        .split(|&c| c == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l));
    let is_blank = |l: &[u8]| l.iter().all(|&c| c == b' ' || c == b'\t');
    // esl_memtok(" \t"): the text after the first token, or None for a blank line.
    let after_first_token = |l: &'_ [u8]| -> Option<(u8, usize)> {
        let start = l.iter().position(|&c| c != b' ' && c != b'\t')?;
        let end = l[start..]
            .iter()
            .position(|&c| c == b' ' || c == b'\t')
            .map_or(l.len(), |e| start + e);
        Some((l[start], end))
    };
    if matches!(
        format,
        MsaFormat::Clustal | MsaFormat::ClustalLike | MsaFormat::Phylip | MsaFormat::Phylips
    ) {
        // The first nonblank line is the CLUSTAL banner or the PHYLIP
        // " <nseq> <alen>" header; with none, there is no alignment data.
        lines.by_ref().find(|l| !is_blank(l))?;
    }
    let mut guess = AlignmentAlphabetGuess::default();
    for line in lines {
        let seq: &[u8] = match format {
            MsaFormat::Stockholm | MsaFormat::Pfam => stockholm_alphabet_residues(line),
            MsaFormat::Selex => match after_first_token(line) {
                Some((first, end)) if first != b'#' => &line[end..],
                _ => continue,
            },
            MsaFormat::Psiblast | MsaFormat::Clustal | MsaFormat::ClustalLike => {
                match after_first_token(line) {
                    Some((_, end)) => &line[end..],
                    None => continue,
                }
            }
            MsaFormat::A2m | MsaFormat::Afa => {
                let trimmed = line.trim_ascii_start();
                if trimmed.is_empty() || trimmed[0] == b'>' {
                    continue;
                }
                trimmed
            }
            MsaFormat::Phylip | MsaFormat::Phylips => {
                if is_blank(line) || line.len() < phylip_namewidth {
                    continue;
                }
                &line[phylip_namewidth..]
            }
        };
        if let Some(alphabet) = guess.add(seq) {
            return Some(alphabet);
        }
    }
    guess.alphabet()
}

fn stockholm_alphabet_residues(line: &[u8]) -> &[u8] {
    let start = line.iter().position(|&b| !matches!(b, b' ' | b'\t'));
    let Some(line) = start.and_then(|start| line.get(start..)) else {
        return &[];
    };
    if line.starts_with(b"#") {
        return &[];
    }
    let token_end = line.iter().position(|&b| matches!(b, b' ' | b'\t'));
    token_end.map_or(&[], |end| &line[end..])
}

#[derive(Default)]
struct AlignmentAlphabetGuess {
    counts: [i64; 26],
    residues: usize,
    step: usize,
}

impl AlignmentAlphabetGuess {
    fn add(&mut self, line: &[u8]) -> Option<AlphabetType> {
        const THRESHOLDS: [usize; 3] = [500, 5_000, 50_000];
        for &c in line {
            if c.is_ascii_alphabetic() {
                self.counts[(c.to_ascii_uppercase() - b'A') as usize] += 1;
                self.residues += 1;
            }
        }
        if THRESHOLDS
            .get(self.step)
            .is_some_and(|&threshold| self.residues > threshold)
        {
            self.step += 1;
            return self.alphabet();
        }
        None
    }

    fn alphabet(&self) -> Option<AlphabetType> {
        crate::alphabet::guess_alphabet_from_counts(&self.counts)
    }
}

/// Easel version string written in CLUSTAL headers (`EASEL_VERSION` in
/// hmmer/configure.ac).
pub(crate) const EASEL_VERSION: &str = "0.49";

/// C: esl_msafile_Write (easel/esl_msafile.c)
///
/// Write `msa` in `format`. `is_amino` selects Easel's amino-acid conventions
/// (A2M writes `O` as `X`). A2M tells consensus from insert columns by
/// `msa.rf`, or without it by whether the first sequence has a residue in the
/// column, as Easel does. Alignment text must be ASCII.
pub fn write_msa(
    out: &mut dyn std::io::Write,
    msa: &Msa,
    format: MsaFormat,
    is_amino: bool,
) -> std::io::Result<()> {
    write_msa_mode(out, msa, format, is_amino, None)
}

/// C: esl_msafile_Write (easel/esl_msafile.c) for an alignment Easel holds
/// in digital mode under `abc`, as a program that opened its input with an
/// alphabet does (e.g. alimask). It differs from [`write_msa`] (Easel's text
/// mode) in the CLUSTAL consensus line, which uses the alphabet: protein
/// columns of related residues get `:` or `.`, and degenerate residues never
/// count as conserved. Rows should already be textized (canonical symbols,
/// `-` for gaps), as Easel writes a digital alignment.
pub fn write_msa_digital(
    out: &mut dyn std::io::Write,
    msa: &Msa,
    format: MsaFormat,
    abc: &crate::alphabet::Alphabet,
) -> std::io::Result<()> {
    let is_amino = abc.abc_type == crate::alphabet::AlphabetType::Amino;
    write_msa_mode(out, msa, format, is_amino, Some(abc))
}

/// [`write_msa`] (`abc` = `None`, Easel text mode) or [`write_msa_digital`].
fn write_msa_mode(
    out: &mut dyn std::io::Write,
    msa: &Msa,
    format: MsaFormat,
    is_amino: bool,
    abc: Option<&crate::alphabet::Alphabet>,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let text = |bytes: &[u8]| -> std::io::Result<String> {
        String::from_utf8(bytes.to_vec())
            .map_err(|_| Error::new(ErrorKind::InvalidData, "alignment text is not ASCII"))
    };
    // Stockholm and Pfam write the alignment bytes directly.
    match format {
        MsaFormat::Stockholm => {
            return crate::report::write_stockholm_msa_inner(out, msa, false, 200);
        }
        MsaFormat::Pfam => {
            return crate::report::write_stockholm_msa_inner(out, msa, false, msa.alen.max(1));
        }
        _ => {}
    }
    let aseq: Vec<String> = msa.aseq.iter().map(|r| text(r)).collect::<Result<_, _>>()?;
    let rows: Vec<WriteRow<'_>> = msa
        .sqname
        .iter()
        .zip(&aseq)
        .enumerate()
        .map(|(i, (name, aseq))| WriteRow {
            name,
            // Easel: an unset accession/description is NULL, not "".
            acc: msa
                .sqacc
                .get(i)
                .map(String::as_str)
                .filter(|s| !s.is_empty()),
            desc: msa
                .sqdesc
                .get(i)
                .map(String::as_str)
                .filter(|s| !s.is_empty()),
            aseq,
        })
        .collect();
    let rf = msa.rf.as_deref().map(text).transpose()?;
    match format {
        MsaFormat::Stockholm | MsaFormat::Pfam => Ok(()),
        MsaFormat::A2m => {
            // Easel (esl_msafile_a2m.c:432-433, 455-456): without RF, a column
            // is consensus when the first sequence has a residue there.
            let rf = match rf {
                Some(rf) => rf,
                None => {
                    let first = rows.first().map_or(&[][..], |r| r.aseq.as_bytes());
                    let alen = write_rows_alen(&rows)?;
                    (0..alen)
                        .map(|col| {
                            if first.get(col).is_some_and(|c| c.is_ascii_alphanumeric()) {
                                'x'
                            } else {
                                '.'
                            }
                        })
                        .collect()
                }
            };
            write_a2m(out, &rows, &rf, is_amino)
        }
        MsaFormat::Psiblast => write_psiblast(out, &rows, rf.as_deref()),
        MsaFormat::Afa => write_afa(out, &rows),
        MsaFormat::Clustal | MsaFormat::ClustalLike => {
            let clustallike = format == MsaFormat::ClustalLike;
            match abc {
                Some(abc) => write_clustal_digital(out, &rows, clustallike, EASEL_VERSION, abc),
                None => write_clustal(out, &rows, clustallike, EASEL_VERSION),
            }
        }
        MsaFormat::Selex => write_selex_annotated(
            out,
            &rows,
            SelexAnnotations {
                ss_cons: msa.ss_cons.as_deref(),
                rf: msa.rf.as_deref(),
                mm: msa.mm.as_deref(),
                ..SelexAnnotations::default()
            },
        ),
        MsaFormat::Phylip => write_phylip(out, &rows, false),
        MsaFormat::Phylips => write_phylip(out, &rows, true),
    }
}
