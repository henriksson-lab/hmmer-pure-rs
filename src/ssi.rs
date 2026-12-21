//! Simple sequence/HMM index for fast random access by name.
//!
//! The in-memory index is used for direct Rust lookup. `write_hmm_ssi()` emits
//! Easel SSI v3 files compatible with C HMMER's `hmmfetch --index`.

use std::collections::HashMap;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::errors::{HmmerError, HmmerResult};
use crate::hmmfile;
use crate::hmmfile_binary;

const SSI_V30_MAGIC: u32 = 0xd3d3c9b3;
const SSI_OFFSZ: u32 = 8;
const SSI_OFFSZ_32: u32 = 4;
const MAX_SSI_FIELD_LEN: usize = 1 << 20;

#[derive(Debug, Clone)]
struct PrimaryKey {
    key: String,
    offset: u64,
}

#[derive(Debug, Clone)]
struct SecondaryKey {
    key: String,
    primary_key: String,
}

/// Return `<path><suffix>` without formatting the path through UTF-8.
pub fn path_with_appended_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut path = path.as_os_str().to_os_string();
    path.push(suffix);
    PathBuf::from(path)
}

/// An index mapping names to file offsets.
#[derive(Debug)]
pub struct Index {
    /// Map from name to byte offset in the file
    pub name_to_offset: HashMap<String, u64>,
    /// Map from accession to byte offset
    pub acc_to_offset: HashMap<String, u64>,
    primary_keys: Vec<PrimaryKey>,
    secondary_keys: Vec<SecondaryKey>,
}

/// An Easel SSI v3 index loaded from disk.
#[derive(Debug)]
pub struct OnDiskIndex {
    /// Indexed filename recorded in the SSI file; may be only a basename.
    pub indexed_path: PathBuf,
    primary_offsets: HashMap<String, u64>,
    secondary_to_primary: HashMap<String, String>,
}

impl OnDiskIndex {
    /// Look up `key` first as a primary HMM name, then as a secondary accession.
    ///
    /// Returns a zero-based byte offset in the indexed HMM file, or `None`
    /// when no key matches. Matching is exact and case-sensitive.
    pub fn lookup(&self, key: &str) -> Option<u64> {
        self.primary_offsets.get(key).copied().or_else(|| {
            self.secondary_to_primary
                .get(key)
                .and_then(|primary| self.primary_offsets.get(primary))
                .copied()
        })
    }
}

impl Index {
    /// Build an in-memory name/accession index from an ASCII or binary HMM file.
    /// Records each HMM's byte offset for SSI-style random access. Simpler
    /// in-memory alternative to the on-disk SSI files built by Easel's
    /// `esl_newssi_*` functions.
    ///
    /// Returns an error on I/O failure, malformed records, or duplicate names
    /// or accessions. Offsets refer to the file as read; rebuilding is required
    /// if its contents change.
    pub fn build_from_hmm_file(path: &Path) -> HmmerResult<Self> {
        Self::from_records(scan_hmm_records(path, false)?)
    }

    fn from_records(records: Vec<HmmRecord>) -> HmmerResult<Self> {
        let mut name_to_offset = HashMap::new();
        let mut acc_to_offset = HashMap::new();
        let mut primary_keys = Vec::with_capacity(records.len());
        let mut secondary_keys = Vec::new();

        for record in records {
            if name_to_offset
                .insert(record.name.clone(), record.offset)
                .is_some()
            {
                return Err(HmmerError::Format(format!(
                    "Duplicate HMM name '{}' cannot be indexed",
                    record.name
                )));
            }
            primary_keys.push(PrimaryKey {
                key: record.name.clone(),
                offset: record.offset,
            });
            if let Some(acc) = record.acc {
                if acc_to_offset.insert(acc.clone(), record.offset).is_some() {
                    return Err(HmmerError::Format(format!(
                        "Duplicate HMM accession '{}' cannot be indexed",
                        acc
                    )));
                }
                secondary_keys.push(SecondaryKey {
                    key: acc,
                    primary_key: record.name,
                });
            }
        }

        Ok(Index {
            name_to_offset,
            acc_to_offset,
            primary_keys,
            secondary_keys,
        })
    }

    /// Look up `key` first as a name, then as an accession, and return the
    /// file offset of the containing HMM record (or `None` if not found).
    /// Analog of `esl_ssi_FindName()` from Easel's `esl_ssi.c`.
    pub fn lookup(&self, key: &str) -> Option<u64> {
        self.name_to_offset
            .get(key)
            .or_else(|| self.acc_to_offset.get(key))
            .copied()
    }

    /// Number of indexed primary names (excludes accession-only aliases).
    pub fn len(&self) -> usize {
        self.name_to_offset.len()
    }

    /// Whether there are no indexed primary HMM names.
    pub fn is_empty(&self) -> bool {
        self.name_to_offset.is_empty()
    }

    /// Number of indexed accession aliases, excluding primary names.
    pub fn accession_len(&self) -> usize {
        self.acc_to_offset.len()
    }
}

struct HmmRecord {
    name: String,
    acc: Option<String>,
    offset: u64,
}

fn scan_hmm_records(path: &Path, strict_database: bool) -> HmmerResult<Vec<HmmRecord>> {
    let mut records = Vec::new();
    let mut alphabet = None;
    let mut add = |hmm: crate::hmm::Hmm, offset| {
        if strict_database {
            if alphabet.is_some_and(|expected| hmm.abc_type != expected) {
                return Err(HmmerError::Alphabet(
                    "HMM file contains different alphabets".into(),
                ));
            }
            alphabet = Some(hmm.abc_type);
        }
        records.push(HmmRecord {
            name: hmm.name,
            acc: hmm.acc,
            offset,
        });
        Ok(())
    };
    if hmmfile_binary::looks_like_binary_hmm_file(path)? {
        scan_binary_hmm_records(path, strict_database, &mut add)?;
    } else if strict_database {
        hmmfile::scan_ascii_hmm_offsets(path, &mut add)?;
    } else {
        scan_ascii_hmm_records(path, &mut add)?;
    }
    Ok(records)
}

fn scan_ascii_hmm_records(
    path: &Path,
    add: &mut impl FnMut(crate::hmm::Hmm, u64) -> HmmerResult<()>,
) -> HmmerResult<()> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    let mut record_offset: Option<u64> = None;
    let mut record_text = String::new();

    loop {
        let offset = reader.stream_position().map_err(HmmerError::Io)?;
        let Some(line) =
            hmmfile::read_capped_text_line(&mut reader, hmmfile::MAX_ASCII_HMM_LINE_LEN)?
        else {
            break;
        };

        let trimmed = line.trim();
        if trimmed.starts_with("HMMER3/")
            || trimmed.split_ascii_whitespace().next() == Some(hmmfile::HMMER2_ASCII_MAGIC)
        {
            if record_offset.is_some() {
                return Err(HmmerError::Format(
                    "Missing // terminator before next HMM record".to_string(),
                ));
            }
            record_offset = Some(offset);
            record_text.clear();
        }
        if record_offset.is_some() {
            record_text.push_str(&line);
        }
        if hmmfile::is_ascii_record_end(trimmed) {
            if let Some(offset) = record_offset.take() {
                let hmm = parse_indexed_ascii_record(offset, &record_text)?;
                add(hmm, offset)?;
            }
            record_text.clear();
        }
    }

    if record_offset.is_some() {
        return Err(HmmerError::Format(
            "Missing // terminator at end of HMM file".to_string(),
        ));
    }
    Ok(())
}

fn scan_binary_hmm_records(
    path: &Path,
    strict_database: bool,
    add: &mut impl FnMut(crate::hmm::Hmm, u64) -> HmmerResult<()>,
) -> HmmerResult<()> {
    let file = std::fs::File::open(path).map_err(HmmerError::Io)?;
    let mut reader = BufReader::new(file);
    let mut expected = None;

    loop {
        let offset = reader.stream_position().map_err(HmmerError::Io)?;
        let Some((hmm, magic)) = hmmfile_binary::read_binary_hmm_with_magic(&mut reader)? else {
            break;
        };
        if strict_database {
            if expected.is_some_and(|expected| expected != magic) {
                return Err(HmmerError::Format(
                    "Binary HMM file contains mixed format versions".into(),
                ));
            }
            expected = Some(magic);
        }
        add(hmm, offset)?;
    }

    Ok(())
}

fn parse_indexed_ascii_record(offset: u64, record_text: &str) -> HmmerResult<crate::hmm::Hmm> {
    let mut hmms = hmmfile::read_hmms(BufReader::new(record_text.as_bytes()))?;
    if hmms.len() != 1 {
        return Err(HmmerError::Format(format!(
            "Expected one HMM record at offset {offset}, found {}",
            hmms.len()
        )));
    }
    let hmm = hmms.remove(0);
    if hmm.name.is_empty() {
        return Err(HmmerError::Format(
            "Every HMM must have a name to be indexed".to_string(),
        ));
    }
    Ok(hmm)
}

/// Write a C/Easel-compatible SSI v3 sidecar for an ASCII or binary HMM file.
///
/// HMM records have no data offset or length in C HMMER's `hmmfetch --index`,
/// so primary keys store only record offsets and accessions are secondary keys.
///
/// Creates `<hmm_path>.ssi` and returns `(sidecar_path, name_count, accession_count)`.
/// Returns an error if that sidecar already exists, input records cannot be
/// indexed, or output fails. The original HMM file is read without modification.
pub fn write_hmm_ssi(hmm_path: &Path) -> HmmerResult<(PathBuf, usize, usize)> {
    write_hmm_ssi_impl(hmm_path, false)
}

#[cfg(feature = "cli")]
pub(crate) fn write_hmm_ssi_for_cli(hmm_path: &Path) -> HmmerResult<(PathBuf, usize, usize)> {
    write_hmm_ssi_impl(hmm_path, true)
}

fn write_hmm_ssi_impl(
    hmm_path: &Path,
    strict_database: bool,
) -> HmmerResult<(PathBuf, usize, usize)> {
    let ssi_path = path_with_appended_suffix(hmm_path, ".ssi");
    if ssi_path.exists() {
        return Err(HmmerError::Format(format!(
            "SSI index {} already exists; delete or rename it",
            ssi_path.display()
        )));
    }

    // C `hmmfetch --index` passes the full filename to esl_newssi_AddFile (which
    // sizes flen from strlen(path)+1) but stores only the basename via
    // esl_FileTail. Mirror that: size from the full path, store the basename.
    let mut index = Index::from_records(scan_hmm_records(hmm_path, strict_database)?)?;
    if strict_database && index.is_empty() {
        return Err(HmmerError::Format("No HMM records found".into()));
    }
    index.secondary_keys.retain(|entry| !entry.key.is_empty());
    let mut out = std::io::BufWriter::new(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&ssi_path)?,
    );
    let (names, accessions) = write_hmm_ssi_tables(
        &mut out,
        hmm_path,
        &path_file_name(hmm_path),
        index.primary_keys,
        index.secondary_keys,
    )?;
    out.flush()?;
    Ok((ssi_path, names, accessions))
}

/// Load `<hmm_path>.ssi`, returning `Ok(None)` when the sidecar is absent.
///
/// Returns an error for invalid SSI data, I/O failure, or a stored filename
/// whose basename differs from `hmm_path`. Does not verify that indexed HMM
/// contents or record offsets are still current.
pub fn read_hmm_ssi(hmm_path: &Path) -> HmmerResult<Option<OnDiskIndex>> {
    let ssi_path = path_with_appended_suffix(hmm_path, ".ssi");
    if !ssi_path.exists() {
        return Ok(None);
    }
    let on_disk = read_ssi_path(&ssi_path)?;
    check_indexed_path(&ssi_path, &on_disk.indexed_path, hmm_path)?;
    Ok(Some(on_disk))
}

fn check_indexed_path(ssi_path: &Path, indexed_path: &Path, hmm_path: &Path) -> HmmerResult<()> {
    if indexed_path.file_name() != hmm_path.file_name() {
        return Err(HmmerError::Format(format!(
            "SSI index {} was built for {} not {}",
            ssi_path.display(),
            indexed_path.display(),
            hmm_path.display()
        )));
    }
    Ok(())
}

/// Read an Easel SSI v3 file from the explicit sidecar path `ssi_path`.
///
/// Supports single-file indexes with 32- or 64-bit offsets. Returns an error
/// for unsupported formats, malformed records or extents, or I/O failure.
/// The indexed HMM file itself is not opened or checked.
pub fn read_ssi_path(ssi_path: &Path) -> HmmerResult<OnDiskIndex> {
    let mut file = std::fs::File::open(ssi_path).map_err(HmmerError::Io)?;
    let SsiHeader {
        indexed_path,
        offsz,
        nprimary,
        nsecondary,
        plen,
        slen,
        poffset,
        soffset,
    } = read_ssi_header(ssi_path, &mut file)?;

    let mut file = BufReader::new(file);
    let mut primary_offsets = HashMap::new();
    file.seek(SeekFrom::Start(poffset))
        .map_err(HmmerError::Io)?;
    for _ in 0..nprimary {
        let key = read_fixed_string(&mut file, plen)?;
        if key.is_empty() {
            return Err(HmmerError::Format(format!(
                "SSI index {} contains empty primary key",
                ssi_path.display()
            )));
        }
        let offset = read_primary_offset(&mut file, offsz, ssi_path, &key, false)?;
        if primary_offsets.insert(key.clone(), offset).is_some() {
            return Err(HmmerError::Format(format!(
                "SSI index {} contains duplicate primary key {key}",
                ssi_path.display()
            )));
        }
    }

    let mut secondary_to_primary = HashMap::new();
    file.seek(SeekFrom::Start(soffset))
        .map_err(HmmerError::Io)?;
    for _ in 0..nsecondary {
        let key = read_fixed_string(&mut file, slen)?;
        let primary = read_fixed_string(&mut file, plen)?;
        if key.is_empty() || primary.is_empty() {
            return Err(HmmerError::Format(format!(
                "SSI index {} contains empty secondary key",
                ssi_path.display()
            )));
        }
        if !primary_offsets.contains_key(&primary) {
            return Err(HmmerError::Format(format!(
                "SSI index {} secondary key {key} references missing primary {primary}",
                ssi_path.display()
            )));
        }
        if secondary_to_primary.insert(key.clone(), primary).is_some() {
            return Err(HmmerError::Format(format!(
                "SSI index {} contains duplicate secondary key {key}",
                ssi_path.display()
            )));
        }
    }

    Ok(OnDiskIndex {
        indexed_path,
        primary_offsets,
        secondary_to_primary,
    })
}

fn read_primary_offset(
    file: &mut impl Read,
    offsz: u32,
    ssi_path: &Path,
    key: &str,
    sequence_records: bool,
) -> HmmerResult<u64> {
    let file_idx = read_u16(file)?;
    let offset = read_offset(file, offsz)?;
    let data_offset = read_offset(file, offsz)?;
    let record_len = read_i64(file)?;
    let valid_metadata = if sequence_records {
        record_len >= 0 && (data_offset == 0 || data_offset >= offset)
    } else {
        data_offset == 0 && record_len == 0
    };
    if file_idx != 0 || !valid_metadata {
        return Err(HmmerError::Format(format!(
            "SSI index {} contains unsupported primary record for {key}",
            ssi_path.display()
        )));
    }
    Ok(offset)
}

/// A reusable reader for the sorted on-disk SSI key tables.
#[cfg(feature = "cli")]
pub(crate) struct SparseIndex<'a> {
    path: &'a Path,
    file: BufReader<std::fs::File>,
    header: SsiHeader,
    sequence_records: bool,
    key_buffer: Vec<u8>,
}

#[cfg(feature = "cli")]
impl<'a> SparseIndex<'a> {
    pub(crate) fn open(path: &'a Path, expected_path: Option<&Path>) -> HmmerResult<Self> {
        Self::open_impl(path, expected_path, false)
    }

    /// A sequence index can carry subsequence offsets and lengths in
    /// addition to the whole-record offsets used by lookup. Easel uses
    /// those offsets in the open sequence file regardless of its basename.
    pub(crate) fn open_sequence(path: &'a Path) -> HmmerResult<Self> {
        Self::open_impl(path, None, true)
    }

    fn open_impl(
        path: &'a Path,
        expected_path: Option<&Path>,
        sequence_records: bool,
    ) -> HmmerResult<Self> {
        let mut file = std::fs::File::open(path)?;
        let header = read_ssi_header(path, &mut file)?;
        if let Some(expected_path) = expected_path {
            check_indexed_path(path, &header.indexed_path, expected_path)?;
        }
        let key_buffer = vec![0; header.plen.max(header.slen)];
        Ok(Self {
            path,
            file: BufReader::new(file),
            header,
            sequence_records,
            key_buffer,
        })
    }

    /// C: esl_ssi_FindName. Only read the records visited by binary search.
    pub(crate) fn lookup(&mut self, key: &str) -> HmmerResult<Option<u64>> {
        let header = &self.header;
        let primary = SsiTable {
            start: header.poffset,
            count: header.nprimary,
            key_len: header.plen,
            stride: header.plen + 2 + 2 * header.offsz as usize + 8,
        };
        if primary.find(&mut self.file, key, &mut self.key_buffer)? {
            return self.read_offset(key).map(Some);
        }
        let secondary = SsiTable {
            start: header.soffset,
            count: header.nsecondary,
            key_len: header.slen,
            stride: header.slen + header.plen,
        };
        if !secondary.find(&mut self.file, key, &mut self.key_buffer)? {
            return Ok(None);
        }
        let primary_key = read_fixed_string(&mut self.file, header.plen)?;
        if !primary.find(&mut self.file, &primary_key, &mut self.key_buffer)? {
            return Err(HmmerError::Format(format!(
                "SSI index {} secondary key {key} references missing primary {primary_key}",
                self.path.display(),
            )));
        }
        self.read_offset(&primary_key).map(Some)
    }

    fn read_offset(&mut self, key: &str) -> HmmerResult<u64> {
        read_primary_offset(
            &mut self.file,
            self.header.offsz,
            self.path,
            key,
            self.sequence_records,
        )
    }
}

#[cfg(feature = "cli")]
struct SsiTable {
    start: u64,
    count: u64,
    key_len: usize,
    stride: usize,
}

#[cfg(feature = "cli")]
impl SsiTable {
    /// Leave the cursor immediately after the matching key.
    fn find(
        &self,
        file: &mut (impl Read + Seek),
        key: &str,
        buffer: &mut [u8],
    ) -> HmmerResult<bool> {
        let buffer = &mut buffer[..self.key_len];
        let mut lo = 0;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            // read_ssi_header has already validated each table's extent.
            file.seek(SeekFrom::Start(self.start + mid * self.stride as u64))?;
            file.read_exact(buffer)?;
            let end = validate_fixed_string_padding(buffer)?;
            let current = String::from_utf8_lossy(&buffer[..end]);
            if current.is_empty() {
                return Err(HmmerError::Format("SSI index contains an empty key".into()));
            }
            match current.as_ref().cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(true),
            }
        }
        Ok(false)
    }
}

struct SsiHeader {
    indexed_path: PathBuf,
    offsz: u32,
    nprimary: u64,
    nsecondary: u64,
    plen: usize,
    slen: usize,
    poffset: u64,
    soffset: u64,
}

/// Open the index as Easel does for sequential HMM consumers, without
/// allocating or reading its key tables.
#[cfg(feature = "cli")]
pub(crate) fn check_ssi_header(path: &Path) -> HmmerResult<()> {
    let mut file = std::fs::File::open(path)?;
    read_ssi_header(path, &mut file).map(drop)
}

fn read_ssi_header(ssi_path: &Path, file: &mut std::fs::File) -> HmmerResult<SsiHeader> {
    let file_len = file.metadata().map_err(HmmerError::Io)?.len();
    let magic = read_u32(file)?;
    if magic != SSI_V30_MAGIC {
        return Err(HmmerError::Format(format!(
            "Bad SSI magic in {}: {magic:#x}",
            ssi_path.display()
        )));
    }
    let _flags = read_u32(file)?;
    let offsz = read_u32(file)?;
    let nfiles = read_u16(file)?;
    let nprimary = read_u64(file)?;
    let nsecondary = read_u64(file)?;
    let flen = read_u32(file)? as usize;
    let plen = read_u32(file)? as usize;
    let slen = read_u32(file)? as usize;
    let frecsize = read_u32(file)? as usize;
    let precsize = read_u32(file)? as usize;
    let srecsize = read_u32(file)? as usize;
    let foffset = read_offset(file, offsz)?;
    let poffset = read_offset(file, offsz)?;
    let soffset = read_offset(file, offsz)?;

    if (offsz != SSI_OFFSZ && offsz != SSI_OFFSZ_32) || nfiles != 1 {
        return Err(HmmerError::Format(format!(
            "Unsupported SSI header in {}: offsz={offsz} nfiles={nfiles}",
            ssi_path.display()
        )));
    }
    if flen > MAX_SSI_FIELD_LEN || plen > MAX_SSI_FIELD_LEN || slen > MAX_SSI_FIELD_LEN {
        return Err(HmmerError::Format(format!(
            "SSI index {} has excessive fixed field length",
            ssi_path.display()
        )));
    }
    if flen == 0 || plen == 0 || (nsecondary > 0 && slen == 0) {
        return Err(HmmerError::Format(format!(
            "SSI index {} has zero-length fixed key field",
            ssi_path.display()
        )));
    }
    let expected_frecsize = flen + 4 * std::mem::size_of::<u32>();
    let expected_precsize = plen + std::mem::size_of::<u16>() + 2 * offsz as usize + 8;
    let expected_srecsize = slen + plen;
    if frecsize != expected_frecsize
        || precsize != expected_precsize
        || srecsize != expected_srecsize
    {
        return Err(HmmerError::Format(format!(
            "SSI index {} has inconsistent record sizes",
            ssi_path.display()
        )));
    }
    validate_ssi_extent(
        ssi_path,
        "file table",
        foffset,
        frecsize as u64,
        nfiles as u64,
        file_len,
    )?;
    let header_len = file.stream_position().map_err(HmmerError::Io)?;
    if foffset < header_len || poffset < header_len || (nsecondary > 0 && soffset < header_len) {
        return Err(HmmerError::Format(format!(
            "SSI index {} table offset points into header",
            ssi_path.display()
        )));
    }
    validate_ssi_extent(
        ssi_path,
        "primary table",
        poffset,
        precsize as u64,
        nprimary,
        file_len,
    )?;
    validate_ssi_extent(
        ssi_path,
        "secondary table",
        soffset,
        srecsize as u64,
        nsecondary,
        file_len,
    )?;

    file.seek(SeekFrom::Start(foffset))
        .map_err(HmmerError::Io)?;
    let indexed_path = read_fixed_path(file, flen)?;
    skip_exact(file, 4 * std::mem::size_of::<u32>())?;

    Ok(SsiHeader {
        indexed_path,
        offsz,
        nprimary,
        nsecondary,
        plen,
        slen,
        poffset,
        soffset,
    })
}

fn validate_ssi_extent(
    ssi_path: &Path,
    label: &str,
    offset: u64,
    record_size: u64,
    count: u64,
    file_len: u64,
) -> HmmerResult<()> {
    let byte_len = record_size.checked_mul(count).ok_or_else(|| {
        HmmerError::Format(format!(
            "SSI index {} {label} extent overflows",
            ssi_path.display()
        ))
    })?;
    let end = offset.checked_add(byte_len).ok_or_else(|| {
        HmmerError::Format(format!(
            "SSI index {} {label} extent overflows",
            ssi_path.display()
        ))
    })?;
    if end > file_len {
        return Err(HmmerError::Format(format!(
            "SSI index {} {label} extent exceeds file length",
            ssi_path.display()
        )));
    }
    Ok(())
}

/// Write an Easel SSI v3 index from already-known HMM record offsets.
///
/// This is used by `hmmpress`, whose index points at generated `.h3m` binary
/// records rather than the original ASCII input file.
///
/// Each record is `(name, optional_accession, zero_based_byte_offset)` into
/// `indexed_path`; offsets are supplied by the caller and are not verified.
/// Empty accessions are omitted. `overwrite` permits replacing `ssi_path`.
/// Returns `(ssi_path, name_count, accession_count)`, or an error on output
/// failure, duplicate names/accessions, embedded NUL bytes, an existing file
/// when overwrite is false, or unrepresentable sizes. An error after file
/// creation can leave a partial index at `ssi_path`.
pub fn write_hmm_ssi_records<I>(
    indexed_path: &Path,
    ssi_path: &Path,
    records: I,
    overwrite: bool,
) -> HmmerResult<(PathBuf, usize, usize)>
where
    I: IntoIterator<Item = (String, Option<String>, u64)>,
{
    write_hmm_ssi_records_with_stored_path(indexed_path, indexed_path, ssi_path, records, overwrite)
}

/// Write an SSI v3 index while allowing the fixed file-table width and stored
/// file-table name to differ. Easel sizes the field from the path passed to
/// `esl_newssi_AddFile()`, but stores only its basename.
///
/// `indexed_path` determines the filename field width; `stored_path` is the
/// value written into that field and must fit it. Record tuples, overwrite
/// behavior, return values, and errors follow [`write_hmm_ssi_records`].
pub fn write_hmm_ssi_records_with_stored_path<I>(
    indexed_path: &Path,
    stored_path: &Path,
    ssi_path: &Path,
    records: I,
    overwrite: bool,
) -> HmmerResult<(PathBuf, usize, usize)>
where
    I: IntoIterator<Item = (String, Option<String>, u64)>,
{
    if ssi_path.exists() && !overwrite {
        return Err(HmmerError::Format(format!(
            "SSI index {} already exists; delete or rename it",
            ssi_path.display()
        )));
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(ssi_path).map_err(HmmerError::Io)?);
    let (nprimary, nsecondary) =
        write_hmm_ssi_records_to(&mut out, indexed_path, stored_path, records)?;
    out.flush().map_err(HmmerError::Io)?;
    Ok((ssi_path.to_path_buf(), nprimary, nsecondary))
}

/// C: esl_newssi_Write (easel/esl_ssi.c), for an HMM file index
///
/// Write an SSI v3 index of HMM records to `out`. Record tuples and
/// `indexed_path`/`stored_path` follow
/// [`write_hmm_ssi_records_with_stored_path`]. Returns the number of names
/// and accessions indexed. Duplicate keys are an error; output written
/// before the error is not undone.
pub fn write_hmm_ssi_records_to<W: Write, I>(
    out: &mut W,
    indexed_path: &Path,
    stored_path: &Path,
    records: I,
) -> HmmerResult<(usize, usize)>
where
    I: IntoIterator<Item = (String, Option<String>, u64)>,
{
    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    for (name, acc, offset) in records {
        primary.push(PrimaryKey {
            key: name.clone(),
            offset,
        });
        if let Some(acc) = acc {
            if !acc.is_empty() {
                secondary.push(SecondaryKey {
                    key: acc,
                    primary_key: name,
                });
            }
        }
    }

    write_hmm_ssi_tables(out, indexed_path, stored_path, primary, secondary)
}

fn write_hmm_ssi_tables<W: Write>(
    out: &mut W,
    indexed_path: &Path,
    stored_path: &Path,
    mut primary: Vec<PrimaryKey>,
    mut secondary: Vec<SecondaryKey>,
) -> HmmerResult<(usize, usize)> {
    primary.sort_by(|a, b| a.key.as_bytes().cmp(b.key.as_bytes()));
    secondary.sort_by(|a, b| a.key.as_bytes().cmp(b.key.as_bytes()));

    let flen = fixed_path_len(indexed_path);
    let plen = primary.iter().map(|p| fixed_len(&p.key)).max().unwrap_or(0);
    let slen = secondary
        .iter()
        .map(|s| fixed_len(&s.key))
        .max()
        .unwrap_or(0);

    let frecsize = checked_add_usize(flen, 4 * std::mem::size_of::<u32>(), "SSI file record")?;
    let precsize = checked_add_usize(
        checked_add_usize(plen, std::mem::size_of::<u16>(), "SSI primary record")?,
        2 * SSI_OFFSZ as usize + 8,
        "SSI primary record",
    )?;
    let srecsize = checked_add_usize(slen, plen, "SSI secondary record")?;
    let foffset = checked_add_usize(
        checked_add_usize(
            checked_add_usize(
                9 * std::mem::size_of::<u32>(),
                2 * std::mem::size_of::<u64>(),
                "SSI header",
            )?,
            std::mem::size_of::<u16>(),
            "SSI header",
        )?,
        3 * SSI_OFFSZ as usize,
        "SSI header",
    )?;
    let poffset = checked_add_usize(foffset, frecsize, "SSI primary offset")?;
    let soffset = checked_add_usize(
        poffset,
        checked_mul_usize(precsize, primary.len(), "SSI secondary offset")?,
        "SSI secondary offset",
    )?;

    write_u32(out, SSI_V30_MAGIC)?;
    write_u32(out, 0)?;
    write_u32(out, SSI_OFFSZ)?;
    write_u16(out, 1)?;
    write_u64(out, checked_u64_usize(primary.len(), "SSI primary count")?)?;
    write_u64(
        out,
        checked_u64_usize(secondary.len(), "SSI secondary count")?,
    )?;
    write_u32(out, checked_u32_usize(flen, "SSI file name length")?)?;
    write_u32(out, checked_u32_usize(plen, "SSI primary key length")?)?;
    write_u32(out, checked_u32_usize(slen, "SSI secondary key length")?)?;
    write_u32(out, checked_u32_usize(frecsize, "SSI file record size")?)?;
    write_u32(out, checked_u32_usize(precsize, "SSI primary record size")?)?;
    write_u32(
        out,
        checked_u32_usize(srecsize, "SSI secondary record size")?,
    )?;
    write_u64(out, checked_u64_usize(foffset, "SSI file table offset")?)?;
    write_u64(out, checked_u64_usize(poffset, "SSI primary table offset")?)?;
    write_u64(
        out,
        checked_u64_usize(soffset, "SSI secondary table offset")?,
    )?;

    write_fixed_path(out, stored_path, flen)?;
    write_u32(out, 0)?; // HMM file format code
    write_u32(out, 0)?; // file flags
    write_u32(out, 0)?; // bpl
    write_u32(out, 0)?; // rpl

    let mut previous: Option<&str> = None;
    for p in &primary {
        if previous == Some(p.key.as_str()) {
            return Err(HmmerError::Format(format!(
                "Duplicate HMM name '{}' cannot be indexed",
                p.key
            )));
        }
        previous = Some(&p.key);
        write_fixed_str(out, &p.key, plen)?;
        write_u16(out, 0)?;
        write_u64(out, p.offset)?;
        write_u64(out, 0)?;
        write_i64(out, 0)?;
    }

    previous = None;
    for s in &secondary {
        if previous == Some(s.key.as_str()) {
            return Err(HmmerError::Format(format!(
                "Duplicate HMM accession '{}' cannot be indexed",
                s.key
            )));
        }
        previous = Some(&s.key);
        write_fixed_str(out, &s.key, slen)?;
        write_fixed_str(out, &s.primary_key, plen)?;
    }

    Ok((primary.len(), secondary.len()))
}

fn fixed_len(s: &str) -> usize {
    s.len() + 1
}

fn fixed_path_len(path: &Path) -> usize {
    path_bytes(path).len() + 1
}

fn write_fixed_str<W: Write>(w: &mut W, s: &str, len: usize) -> HmmerResult<()> {
    let mut buf = vec![0u8; len];
    let bytes = s.as_bytes();
    if bytes.contains(&0) {
        return Err(HmmerError::Format(
            "SSI fixed string contains embedded NUL byte".to_string(),
        ));
    }
    if bytes.len() >= len {
        return Err(HmmerError::Format(format!(
            "SSI string '{}' exceeds fixed field length {}",
            s, len
        )));
    }
    buf[..bytes.len()].copy_from_slice(bytes);
    w.write_all(&buf).map_err(HmmerError::Io)
}

fn write_fixed_path<W: Write>(w: &mut W, path: &Path, len: usize) -> HmmerResult<()> {
    let mut buf = vec![0u8; len];
    let bytes = path_bytes(path);
    if bytes.contains(&0) {
        return Err(HmmerError::Format(
            "SSI fixed path contains embedded NUL byte".to_string(),
        ));
    }
    if bytes.len() >= len {
        return Err(HmmerError::Format(format!(
            "SSI path '{}' exceeds fixed field length {}",
            path.display(),
            len
        )));
    }
    buf[..bytes.len()].copy_from_slice(&bytes);
    w.write_all(&buf).map_err(HmmerError::Io)
}

fn checked_add_usize(a: usize, b: usize, field: &str) -> HmmerResult<usize> {
    a.checked_add(b)
        .ok_or_else(|| HmmerError::Format(format!("{field} size overflows usize")))
}

fn checked_mul_usize(a: usize, b: usize, field: &str) -> HmmerResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| HmmerError::Format(format!("{field} size overflows usize")))
}

fn checked_u32_usize(value: usize, field: &str) -> HmmerResult<u32> {
    u32::try_from(value)
        .map_err(|_| HmmerError::Format(format!("{field} exceeds u32 range: {value}")))
}

fn checked_u64_usize(value: usize, field: &str) -> HmmerResult<u64> {
    u64::try_from(value)
        .map_err(|_| HmmerError::Format(format!("{field} exceeds u64 range: {value}")))
}

#[cfg(unix)]
fn path_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;

    path.as_os_str().as_bytes().to_vec()
}

/// Return the final path component without converting it through UTF-8.
/// Returns an empty path when `path` has no filename component.
pub fn path_file_name(path: &Path) -> PathBuf {
    path.file_name()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(""))
}

#[cfg(not(unix))]
fn path_bytes(path: &Path) -> Vec<u8> {
    path.to_string_lossy().as_bytes().to_vec()
}

#[cfg(unix)]
fn path_from_bytes(bytes: &[u8]) -> PathBuf {
    use std::os::unix::ffi::OsStringExt;

    PathBuf::from(std::ffi::OsString::from_vec(bytes.to_vec()))
}

#[cfg(not(unix))]
fn path_from_bytes(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

fn write_u16<W: Write>(w: &mut W, v: u16) -> HmmerResult<()> {
    w.write_all(&v.to_be_bytes()).map_err(HmmerError::Io)
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> HmmerResult<()> {
    w.write_all(&v.to_be_bytes()).map_err(HmmerError::Io)
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> HmmerResult<()> {
    w.write_all(&v.to_be_bytes()).map_err(HmmerError::Io)
}

fn write_i64<W: Write>(w: &mut W, v: i64) -> HmmerResult<()> {
    w.write_all(&v.to_be_bytes()).map_err(HmmerError::Io)
}

fn read_fixed_string<R: Read>(r: &mut R, len: usize) -> HmmerResult<String> {
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(HmmerError::Io)?;
    let end = validate_fixed_string_padding(&buf)?;
    Ok(String::from_utf8_lossy(&buf[..end]).to_string())
}

fn read_fixed_path<R: Read>(r: &mut R, len: usize) -> HmmerResult<PathBuf> {
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(HmmerError::Io)?;
    let end = validate_fixed_string_padding(&buf)?;
    Ok(path_from_bytes(&buf[..end]))
}

fn validate_fixed_string_padding(buf: &[u8]) -> HmmerResult<usize> {
    let end = buf.iter().position(|&b| b == 0).ok_or_else(|| {
        HmmerError::Format("SSI fixed-width string is missing NUL terminator".to_string())
    })?;
    if buf[end + 1..].iter().any(|&b| b != 0) {
        return Err(HmmerError::Format(
            "SSI fixed-width string has nonzero padding after NUL terminator".to_string(),
        ));
    }
    Ok(end)
}

fn skip_exact<R: Read>(r: &mut R, len: usize) -> HmmerResult<()> {
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(HmmerError::Io)
}

fn read_u16<R: Read>(r: &mut R) -> HmmerResult<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf).map_err(HmmerError::Io)?;
    Ok(u16::from_be_bytes(buf))
}

fn read_u32<R: Read>(r: &mut R) -> HmmerResult<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(HmmerError::Io)?;
    Ok(u32::from_be_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> HmmerResult<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(HmmerError::Io)?;
    Ok(u64::from_be_bytes(buf))
}

fn read_offset<R: Read>(r: &mut R, offsz: u32) -> HmmerResult<u64> {
    match offsz {
        SSI_OFFSZ_32 => read_u32(r).map(u64::from),
        SSI_OFFSZ => read_u64(r),
        _ => Err(HmmerError::Format(format!(
            "Unsupported SSI offset size {offsz}"
        ))),
    }
}

fn read_i64<R: Read>(r: &mut R) -> HmmerResult<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(HmmerError::Io)?;
    Ok(i64::from_be_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fn3_record_with(name: &str, acc: &str) -> Vec<u8> {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/tutorial/fn3.hmm"
        ))
        .unwrap();
        text.replace("NAME  fn3", &format!("NAME  {name}"))
            .replace("ACC   PF00041.13", &format!("ACC   {acc}"))
            .into_bytes()
    }

    /// Smoke test: building an index for `minipfam.hmm` should index >=10 HMMs
    /// and let us look up `14-3-3` by name.
    #[test]
    fn test_build_index() {
        let idx = Index::build_from_hmm_file(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/hmmer/testsuite/minipfam.hmm"
        )))
        .unwrap();
        assert!(
            idx.len() >= 10,
            "minipfam should have at least 10 HMMs, got {}",
            idx.len()
        );
        assert!(idx.lookup("14-3-3").is_some());
    }

    #[test]
    fn write_hmm_ssi_emits_easel_v3_header_and_keys() {
        let dir = tempfile::tempdir().unwrap();
        let hmm_path = dir.path().join("two.hmm");
        let mut data = fn3_record_with("b", "PF00002");
        data.extend_from_slice(&fn3_record_with("a", "PF00001"));
        std::fs::write(&hmm_path, data).unwrap();

        let (ssi_path, nprimary, nsecondary) = write_hmm_ssi(&hmm_path).unwrap();
        assert_eq!(nprimary, 2);
        assert_eq!(nsecondary, 2);

        let bytes = std::fs::read(ssi_path).unwrap();
        assert_eq!(
            u32::from_be_bytes(bytes[0..4].try_into().unwrap()),
            SSI_V30_MAGIC
        );
        assert_eq!(
            u32::from_be_bytes(bytes[8..12].try_into().unwrap()),
            SSI_OFFSZ
        );
        assert_eq!(u16::from_be_bytes(bytes[12..14].try_into().unwrap()), 1);
        assert_eq!(u64::from_be_bytes(bytes[14..22].try_into().unwrap()), 2);
        assert_eq!(u64::from_be_bytes(bytes[22..30].try_into().unwrap()), 2);

        let poffset = u64::from_be_bytes(bytes[62..70].try_into().unwrap()) as usize;
        assert_eq!(&bytes[poffset..poffset + 2], b"a\0");
    }

    #[test]
    fn write_hmm_ssi_records_rejects_embedded_nul_key() {
        let dir = tempfile::tempdir().unwrap();
        let hmm_path = dir.path().join("models.hmm");
        let ssi_path = dir.path().join("models.hmm.ssi");

        let err = write_hmm_ssi_records(
            &hmm_path,
            &ssi_path,
            [("bad\0name".to_string(), None, 0)],
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("embedded NUL"));
    }

    #[test]
    fn read_hmm_ssi_accepts_32_bit_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let ssi_path = dir.path().join("small.ssi");

        let stored_path = "small.hmm";
        let primary = "alpha";
        let secondary = "PF00001";
        let flen = fixed_len(stored_path);
        let plen = fixed_len(primary);
        let slen = fixed_len(secondary);
        let frecsize = flen + 4 * std::mem::size_of::<u32>();
        let precsize = plen + std::mem::size_of::<u16>() + 2 * SSI_OFFSZ_32 as usize + 8;
        let srecsize = slen + plen;
        let foffset = 9 * std::mem::size_of::<u32>()
            + 2 * std::mem::size_of::<u64>()
            + std::mem::size_of::<u16>()
            + 3 * SSI_OFFSZ_32 as usize;
        let poffset = foffset + frecsize;
        let soffset = poffset + precsize;

        let mut out = std::fs::File::create(&ssi_path).unwrap();
        write_u32(&mut out, SSI_V30_MAGIC).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, SSI_OFFSZ_32).unwrap();
        write_u16(&mut out, 1).unwrap();
        write_u64(&mut out, 1).unwrap();
        write_u64(&mut out, 1).unwrap();
        write_u32(&mut out, flen as u32).unwrap();
        write_u32(&mut out, plen as u32).unwrap();
        write_u32(&mut out, slen as u32).unwrap();
        write_u32(&mut out, frecsize as u32).unwrap();
        write_u32(&mut out, precsize as u32).unwrap();
        write_u32(&mut out, srecsize as u32).unwrap();
        write_u32(&mut out, foffset as u32).unwrap();
        write_u32(&mut out, poffset as u32).unwrap();
        write_u32(&mut out, soffset as u32).unwrap();

        write_fixed_str(&mut out, stored_path, flen).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, 0).unwrap();

        write_fixed_str(&mut out, primary, plen).unwrap();
        write_u16(&mut out, 0).unwrap();
        write_u32(&mut out, 1234).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_i64(&mut out, 0).unwrap();

        write_fixed_str(&mut out, secondary, slen).unwrap();
        write_fixed_str(&mut out, primary, plen).unwrap();
        drop(out);

        let on_disk = read_ssi_path(&ssi_path).unwrap();
        assert_eq!(on_disk.indexed_path, PathBuf::from(stored_path));
        assert_eq!(on_disk.lookup(primary), Some(1234));
        assert_eq!(on_disk.lookup(secondary), Some(1234));

        #[cfg(feature = "cli")]
        {
            let mut reader = SparseIndex::open(&ssi_path, Some(Path::new(stored_path))).unwrap();
            for key in [primary, secondary] {
                assert_eq!(reader.lookup(key).unwrap(), Some(1234));
            }
            assert_eq!(reader.lookup("missing").unwrap(), None);
        }
    }

    #[cfg(feature = "cli")]
    #[test]
    fn sparse_sequence_lookup_accepts_subsequence_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let targets = dir.path().join("targets.fa");
        let ssi_path = dir.path().join("targets.fa.ssi");
        std::fs::write(&targets, ">target\nACDE\n").unwrap();
        write_hmm_ssi_records(
            &targets,
            &ssi_path,
            [("target".into(), Some("alias".into()), 0)],
            false,
        )
        .unwrap();

        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&ssi_path)
            .unwrap();
        let header = read_ssi_header(&ssi_path, &mut file).unwrap();
        let metadata = header.poffset + header.plen as u64 + 2 + u64::from(header.offsz);
        file.seek(SeekFrom::Start(metadata)).unwrap();
        write_u64(&mut file, 8).unwrap();
        write_i64(&mut file, 4).unwrap();
        drop(file);

        let mut reader = SparseIndex::open_sequence(&ssi_path).unwrap();
        assert_eq!(reader.lookup("target").unwrap(), Some(0));
        assert_eq!(reader.lookup("alias").unwrap(), Some(0));
        assert_eq!(reader.lookup("missing").unwrap(), None);
        let mut hmm_reader = SparseIndex::open(&ssi_path, Some(&targets)).unwrap();
        assert!(hmm_reader.lookup("target").is_err());
        assert!(read_ssi_path(&ssi_path).is_err());
    }

    #[test]
    fn read_hmm_ssi_rejects_table_extent_beyond_file() {
        let dir = tempfile::tempdir().unwrap();
        let ssi_path = dir.path().join("bad.ssi");

        let stored_path = "bad.hmm";
        let primary = "alpha";
        let flen = fixed_len(stored_path);
        let plen = fixed_len(primary);
        let slen = 0usize;
        let frecsize = flen + 4 * std::mem::size_of::<u32>();
        let precsize = plen + std::mem::size_of::<u16>() + 2 * SSI_OFFSZ as usize + 8;
        let srecsize = slen + plen;
        let foffset = 9 * std::mem::size_of::<u32>()
            + 2 * std::mem::size_of::<u64>()
            + std::mem::size_of::<u16>()
            + 3 * SSI_OFFSZ as usize;
        let poffset = 9_999u64;
        let soffset = foffset as u64 + frecsize as u64;

        let mut out = std::fs::File::create(&ssi_path).unwrap();
        write_u32(&mut out, SSI_V30_MAGIC).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, SSI_OFFSZ).unwrap();
        write_u16(&mut out, 1).unwrap();
        write_u64(&mut out, 1).unwrap();
        write_u64(&mut out, 0).unwrap();
        write_u32(&mut out, flen as u32).unwrap();
        write_u32(&mut out, plen as u32).unwrap();
        write_u32(&mut out, slen as u32).unwrap();
        write_u32(&mut out, frecsize as u32).unwrap();
        write_u32(&mut out, precsize as u32).unwrap();
        write_u32(&mut out, srecsize as u32).unwrap();
        write_u64(&mut out, foffset as u64).unwrap();
        write_u64(&mut out, poffset).unwrap();
        write_u64(&mut out, soffset).unwrap();
        write_fixed_str(&mut out, stored_path, flen).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, 0).unwrap();
        write_u32(&mut out, 0).unwrap();
        drop(out);

        let err = read_ssi_path(&ssi_path).unwrap_err();
        assert!(err
            .to_string()
            .contains("primary table extent exceeds file length"));
    }

    #[test]
    fn read_hmm_ssi_rejects_unterminated_fixed_string() {
        let err = validate_fixed_string_padding(b"alpha").unwrap_err();
        assert!(err.to_string().contains("missing NUL terminator"));
    }

    #[test]
    fn read_hmm_ssi_rejects_nonzero_fixed_string_padding() {
        let err = validate_fixed_string_padding(b"a\0x").unwrap_err();
        assert!(err.to_string().contains("nonzero padding"));
    }

    #[cfg(unix)]
    #[test]
    fn write_hmm_ssi_preserves_non_utf8_path_bytes() {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};

        let dir = tempfile::tempdir().unwrap();
        let hmm_path = dir
            .path()
            .join(std::ffi::OsString::from_vec(b"two-\xff.hmm".to_vec()));
        let mut data = fn3_record_with("b", "PF00002");
        data.extend_from_slice(&fn3_record_with("a", "PF00001"));
        std::fs::write(&hmm_path, data).unwrap();

        let (ssi_path, nprimary, nsecondary) = write_hmm_ssi(&hmm_path).unwrap();
        assert_eq!(nprimary, 2);
        assert_eq!(nsecondary, 2);
        assert!(ssi_path.exists());
        assert_eq!(ssi_path, path_with_appended_suffix(&hmm_path, ".ssi"));
        assert!(ssi_path.as_os_str().as_bytes().contains(&0xff));

        // C stores only the basename (esl_FileTail) in the SSI file table, so the
        // round-tripped path is the basename — its non-UTF8 bytes must still survive.
        let basename = PathBuf::from(std::ffi::OsString::from_vec(b"two-\xff.hmm".to_vec()));
        let on_disk = read_hmm_ssi(&hmm_path).unwrap().unwrap();
        assert_eq!(on_disk.indexed_path, basename);
        assert!(on_disk.indexed_path.as_os_str().as_bytes().contains(&0xff));
    }

    #[test]
    fn read_hmm_ssi_rejects_stale_file_table_basename() {
        let dir = tempfile::tempdir().unwrap();
        let hmm_path = dir.path().join("current.hmm");
        let ssi_path = path_with_appended_suffix(&hmm_path, ".ssi");
        write_hmm_ssi_records_with_stored_path(
            &hmm_path,
            Path::new("other.hmm"),
            &ssi_path,
            [("alpha".to_string(), None, 0)],
            false,
        )
        .unwrap();

        let err = read_hmm_ssi(&hmm_path).unwrap_err();
        assert!(err.to_string().contains("was built for"));
    }

    #[test]
    fn index_rejects_missing_record_terminator() {
        let dir = tempfile::tempdir().unwrap();
        let hmm_path = dir.path().join("bad.hmm");
        std::fs::write(&hmm_path, b"HMMER3/f\nNAME  bad\nLENG  1\n").unwrap();

        let err = Index::build_from_hmm_file(&hmm_path).unwrap_err();
        assert!(err.to_string().contains("Missing // terminator"));
    }

    #[test]
    fn index_rejects_terminated_record_that_full_parser_rejects() {
        let dir = tempfile::tempdir().unwrap();
        let hmm_path = dir.path().join("bad.hmm");
        std::fs::write(&hmm_path, b"HMMER3/f\nNAME  bad\nLENG  1\n//\n").unwrap();

        let err = write_hmm_ssi(&hmm_path).unwrap_err();
        assert!(
            err.to_string().contains("Unexpected EOF in HMM header")
                || err.to_string().contains("Missing ALPH")
        );
        assert!(!path_with_appended_suffix(&hmm_path, ".ssi").exists());
    }
}
