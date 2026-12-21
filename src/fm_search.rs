//! nhmmer target databases from makehmmerdb FM-index files, and FM-index
//! seeding of candidate windows for the long-target pipeline.
//!
//! C: fm_*.c, p7_pipeline.c (FM-index paths) and the makehmmerdb/nhmmer
//! database readers. Moved verbatim from `subcmd/nhmmer.rs` (REFACTOR_PLAN.md
//! Phase 1b); will be reshaped into the `FmDatabase` API.
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, unused_variables)
)]

use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::Arc;

use crate::alphabet::{Alphabet, AlphabetType, DSQ_SENTINEL};
use crate::bg::Bg;
use crate::fm_index::{FmIndex, FmInterval, MmapBytes};
use crate::hmm::{self as p7hmm, Hmm};
use crate::sequence::Sequence;

pub(crate) const MAKEHMMERDB_INDEX_MAGIC: &[u8] = b"HMMERDB_INDEXES\0";

pub(crate) const NHMMER_FM_SEED_MAX_DEPTH: usize = 15;

pub(crate) const NHMMER_FM_SEED_SCORE_THRESHOLD_BITS: f32 = 14.0;

pub(crate) const NHMMER_FM_SEED_SCORE_DENSITY_BITS: f32 = 0.75;

pub(crate) const NHMMER_FM_SEED_DROP_MAX_LEN: usize = 4;

pub(crate) const NHMMER_FM_SEED_DROP_LIMIT_BITS: f32 = 0.3;

pub(crate) const NHMMER_FM_SEED_CONSEC_POS_REQ: usize = 5;

pub(crate) const NHMMER_FM_SCORE_SEED_LIMIT: usize = 256;

pub(crate) const NHMMER_FM_SCORE_TRIE_NORMAL_START_LIMIT: usize = 512;

pub(crate) const NHMMER_FM_SCORE_TRIE_NORMAL_TEXT_LIMIT: usize = 4096;

pub(crate) const NHMMER_FM_CONSENSUS_MATCH_REQ: usize = 11;

pub(crate) const NHMMER_FM_SEED_SSV_LENGTH: usize = 100;

pub(crate) const MAKEHMMERDB_INDEX_MIN_RECORD_BYTES: usize = 64 + 4 + 24 + 256 * 8;

pub(crate) const MAKEHMMERDB_C_MIN_SEQUENCE_META_BYTES: usize = 4 + 8 + 4 + 4 + 2 + 2 + 2 + 2 + 4;

pub(crate) const MAKEHMMERDB_C_AMBIGUITY_BYTES: usize = 8;

pub(crate) const MAKEHMMERDB_MAX_IN_MEMORY_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[cfg(test)]
pub(crate) const NHMMER_FM_WINDOW_LIMIT_REGRESSION_SIZE: usize = 4096;

pub(crate) const NHMMER_FM_WINDOW_SOURCE_LIMIT: usize = 4096;

pub(crate) const NHMMER_FM_MIN_EXTENDED_DIAG_SCORE_BITS: f32 = 0.0;

#[derive(Debug, Clone, Copy)]
pub(crate) struct NhmmerFmSeedConfig {
    pub(crate) max_depth: usize,
    pub(crate) score_threshold_bits: f64,
    pub(crate) score_density_bits: f64,
    pub(crate) drop_max_len: usize,
    pub(crate) drop_lim_bits: f64,
    pub(crate) consec_pos_req: usize,
    pub(crate) consensus_match_req: usize,
    pub(crate) ssv_length: i32,
}

impl Default for NhmmerFmSeedConfig {
    fn default() -> Self {
        Self {
            max_depth: NHMMER_FM_SEED_MAX_DEPTH,
            score_threshold_bits: NHMMER_FM_SEED_SCORE_THRESHOLD_BITS as f64,
            score_density_bits: NHMMER_FM_SEED_SCORE_DENSITY_BITS as f64,
            drop_max_len: NHMMER_FM_SEED_DROP_MAX_LEN,
            drop_lim_bits: NHMMER_FM_SEED_DROP_LIMIT_BITS as f64,
            consec_pos_req: NHMMER_FM_SEED_CONSEC_POS_REQ,
            consensus_match_req: NHMMER_FM_CONSENSUS_MATCH_REQ,
            ssv_length: NHMMER_FM_SEED_SSV_LENGTH as i32,
        }
    }
}

pub(crate) struct NhmmerTargetDb {
    pub(crate) sequences: Vec<Sequence>,
    /// The database totals C reports for an FM-index target, from its
    /// metadata; `None` for databases assembled in tests.
    pub(crate) fm_totals: Option<FmTotals>,
    pub(crate) fm_sequence_meta: Vec<NhmmerFmSequenceMeta>,
    pub(crate) fm_ambiguities: Vec<(usize, usize)>,
    pub(crate) fm_index_records: Vec<NhmmerFmIndexRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NhmmerCandidateWindow {
    pub(crate) n: usize,
    pub(crate) length: usize,
    pub(crate) k: usize,
    pub(crate) fm_frame: Option<NhmmerCandidateFmFrame>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NhmmerCandidateFmFrame {
    pub(crate) fm_n: i64,
    pub(crate) id: i32,
    pub(crate) target_len: usize,
    pub(crate) fm_start: i64,
    pub(crate) fm_bwt_len: i64,
}

#[derive(Clone, Copy)]
pub(crate) struct NhmmerSearchFmContext<'a> {
    pub(crate) record: &'a NhmmerFmIndexRecord,
    pub(crate) seq_meta: &'a [NhmmerFmSequenceMeta],
    pub(crate) ambiguities: &'a [(usize, usize)],
    pub(crate) seq_idx: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct NhmmerScoredCandidateWindow {
    pub(crate) window: NhmmerCandidateWindow,
    pub(crate) score_bits: f32,
}

pub(crate) fn is_likely_raw_makehmmerdb_c_stream(prefix: &[u8]) -> bool {
    matches!(prefix.first(), Some(0 | 1))
        && prefix.get(1) == Some(&0)
        && prefix.get(2) == Some(&4)
        && prefix.get(3) == Some(&2)
}

pub(crate) fn read_makehmmerdb_target_database(
    path: &Path,
    abc: &Alphabet,
) -> Result<NhmmerTargetDb, String> {
    if path == Path::new("-") {
        return Err("nhmmer --tformat fmindex does not support stdin targets yet".to_string());
    }
    let mmap = MmapBytes::open(path, MAKEHMMERDB_MAX_IN_MEMORY_BYTES)?;
    parse_makehmmerdb_target_database(mmap.as_slice(), abc, Some(Arc::clone(&mmap)))
}

/// Database size of an FM-index target as nhmmer reports it.
///
/// C: `fm_meta->seq_data[seq_count-1].target_id + 1` and `fm_meta->char_count`
/// (serial_master, nhmmer.c). A sequence split across blocks has one
/// metadata entry per block, so these differ from counting entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FmTotals {
    pub(crate) targets: u64,
    pub(crate) residues: u64,
}

/// The `FM_METADATA` fields nhmmer uses (C: fm_readFMmeta, fm_general.c).
#[derive(Debug)]
pub(crate) struct MakehmmerdbCMetadata {
    pub(crate) fwd_only: bool,
    pub(crate) freq_sa: usize,
    pub(crate) freq_cnt_b: usize,
    pub(crate) block_count: usize,
    pub(crate) totals: FmTotals,
    pub(crate) sequences: Vec<NhmmerFmSequenceMeta>,
    pub(crate) ambiguities: Vec<(usize, usize)>,
}

#[derive(Debug)]
pub(crate) struct NhmmerFmSequenceMeta {
    /// Index of the original sequence; a sequence split across blocks has
    /// one entry per block, all with the same id.
    pub(crate) target_id: u32,
    pub(crate) name: String,
    pub(crate) acc: String,
    pub(crate) desc: String,
    pub(crate) target_start: usize,
    pub(crate) fm_start: usize,
    pub(crate) length: usize,
}

pub(crate) fn parse_makehmmerdb_target_database(
    bytes: &[u8],
    abc: &Alphabet,
    mapped_bytes: Option<Arc<MmapBytes>>,
) -> Result<NhmmerTargetDb, String> {
    let is_container = bytes.starts_with(b"HMMERDB\0");
    let (payload_bytes, payload_base_offset, index_start_hint) = if is_container {
        let stream_start = find_bytes(bytes, b"HMMERDB_C_STREAM\0")
            .ok_or_else(|| "makehmmerdb file is missing the C FM stream extension".to_string())?;
        let mut cursor = Cursor::new(&bytes[stream_start + b"HMMERDB_C_STREAM\0".len()..]);
        let version = read_u32(&mut cursor)?;
        if version != 1 {
            return Err(format!(
                "unsupported makehmmerdb C stream version {version}"
            ));
        }
        let payload_len = u64_to_usize(
            read_u64(&mut cursor)?,
            "makehmmerdb C stream payload length",
        )?;
        let payload_start = stream_start + b"HMMERDB_C_STREAM\0".len() + 12;
        let payload_end = payload_start
            .checked_add(payload_len)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| "makehmmerdb C stream payload is truncated".to_string())?;
        (
            &bytes[payload_start..payload_end],
            payload_start,
            payload_end,
        )
    } else {
        (bytes, 0, 0)
    };
    let mut payload = Cursor::new(payload_bytes);

    let MakehmmerdbCMetadata {
        fwd_only,
        freq_sa,
        freq_cnt_b,
        block_count,
        totals,
        mut sequences,
        ambiguities,
    } = read_makehmmerdb_c_metadata_payload(&mut payload)?;
    // Each FM record has a fixed header of at least 32 bytes; bound the
    // preallocation by what the payload can hold.
    let block_capacity = block_count.min(makehmmerdb_remaining(&payload) / 32);
    let mut records_by_block = Vec::with_capacity(block_capacity);
    let mut reverse_records_by_block = Vec::with_capacity(block_capacity);
    let mut c_stream_records = Vec::with_capacity(block_capacity * if fwd_only { 1 } else { 2 });
    for block_id in 0..block_count {
        let record = read_makehmmerdb_c_fm_record(
            &mut payload,
            freq_sa,
            freq_cnt_b,
            true,
            payload_base_offset,
            mapped_bytes.is_none(),
        )?;
        c_stream_records.push(NhmmerFmOccSource::from_record(block_id, 0, &record));
        records_by_block.push(record);
        if !fwd_only {
            let reverse_record = read_makehmmerdb_c_fm_record(
                &mut payload,
                freq_sa,
                freq_cnt_b,
                false,
                payload_base_offset,
                mapped_bytes.is_none(),
            )?;
            c_stream_records.push(NhmmerFmOccSource::from_record(block_id, 1, &reverse_record));
            reverse_records_by_block.push(Some(reverse_record));
        } else {
            reverse_records_by_block.push(None);
        }
    }
    if makehmmerdb_remaining(&payload) != 0 {
        return Err("trailing bytes after makehmmerdb C stream records".to_string());
    }
    if records_by_block.is_empty() && !sequences.is_empty() {
        return Err("makehmmerdb C stream has sequence metadata but no FM records".to_string());
    }
    let container_index_records = if is_container {
        parse_makehmmerdb_index_extension_mapped(
            bytes,
            mapped_bytes.clone(),
            index_start_hint,
            &c_stream_records,
        )?
    } else {
        Vec::new()
    };
    validate_makehmmerdb_fm_records(&records_by_block, &ambiguities)?;
    if !container_index_records.is_empty() {
        validate_makehmmerdb_index_records(
            &container_index_records,
            &records_by_block,
            fwd_only,
            ambiguities.len(),
        )?;
    }
    let (mut fm_index_records, raw_block_texts) = if !container_index_records.is_empty() {
        (container_index_records, Vec::new())
    } else {
        // The current container writer puts its index extension before the
        // embedded C stream. Its stream is self-contained, just like a
        // native database, so use the same search records for both.
        build_raw_c_stream_fm_index_records(
            &mut records_by_block,
            &mut reverse_records_by_block,
            fwd_only,
            mapped_bytes.clone(),
        )?
    };
    if !fm_index_records.is_empty() {
        let block_texts = if raw_block_texts.is_empty() {
            records_by_block
                .iter_mut()
                .map(|record| {
                    let text = std::mem::take(&mut record.text);
                    if text.len() == record.text_bases_len {
                        Arc::<[u8]>::from(text.into_boxed_slice())
                    } else {
                        // The C stream reader keeps text packed (`text` is
                        // empty); a short text is never sliced past its end.
                        Arc::<[u8]>::from(
                            text.get(..record.text_bases_len)
                                .unwrap_or_default()
                                .to_vec(),
                        )
                    }
                })
                .collect()
        } else {
            raw_block_texts
        };
        for record in &mut fm_index_records {
            if record.text.is_empty() {
                record.text = Arc::clone(&block_texts[record.block_id]);
            }
            if record.packed_text.is_empty() {
                record.packed_text =
                    Arc::from(records_by_block[record.block_id].packed_text.clone());
            }
            if record.mapped_packed_text.is_none() {
                if let Some(bytes) = mapped_bytes.as_ref() {
                    let block = &records_by_block[record.block_id];
                    if block.packed_text_bytes != 0 {
                        record.mapped_packed_text = Some(MappedPackedBytes {
                            bytes: Arc::clone(bytes),
                            offset: block.packed_text_offset,
                            len: block.packed_text_bytes,
                        });
                    }
                }
            }
        }
    }

    let fm_target_has_text =
        !fm_index_records.is_empty() && fm_index_records.iter().any(|record| record.has_text());
    // Both writers append sequence metadata block by block. Skip finished
    // blocks in that order, retaining the original lookup for other layouts.
    let ordered_blocks = records_by_block
        .windows(2)
        .all(|pair| pair[0].seq_offset + pair[0].seq_count <= pair[1].seq_offset);
    let mut remaining_blocks = records_by_block.as_slice();
    let mut out = Vec::with_capacity(sequences.len());
    for (seq_idx, seq_meta) in sequences.iter_mut().enumerate() {
        if ordered_blocks {
            while remaining_blocks
                .first()
                .is_some_and(|block| block.seq_offset + block.seq_count <= seq_idx)
            {
                remaining_blocks = &remaining_blocks[1..];
            }
        }
        let block = remaining_blocks
            .iter()
            .find(|record| {
                seq_idx >= record.seq_offset
                    && seq_idx < record.seq_offset + record.seq_count
                    && seq_meta.fm_start + seq_meta.length <= record.text_bases_len
            })
            .ok_or_else(|| {
                format!(
                    "sequence {} is outside all makehmmerdb FM text blocks",
                    seq_meta.name
                )
            })?;
        let (dsq, n) = if fm_target_has_text {
            (vec![DSQ_SENTINEL, DSQ_SENTINEL], seq_meta.length)
        } else if !block.packed_text.is_empty() {
            let text =
                unpack_dna_quads_range(&block.packed_text, seq_meta.fm_start, seq_meta.length)?;
            (abc.digitize(&text), text.len())
        } else if let Some(bytes) = mapped_bytes
            .as_ref()
            .filter(|_| block.packed_text_bytes != 0)
        {
            let packed_text = MappedPackedBytes {
                bytes: Arc::clone(bytes),
                offset: block.packed_text_offset,
                len: block.packed_text_bytes,
            };
            let text =
                unpack_mapped_dna_quads_range(&packed_text, seq_meta.fm_start, seq_meta.length)?;
            (abc.digitize(&text), text.len())
        } else {
            let text = &block.text[seq_meta.fm_start..seq_meta.fm_start + seq_meta.length];
            (abc.digitize(text), text.len())
        };
        // The metadata entry only needs coordinates after the target is made.
        out.push(Sequence {
            name: std::mem::take(&mut seq_meta.name),
            acc: std::mem::take(&mut seq_meta.acc),
            desc: std::mem::take(&mut seq_meta.desc),
            dsq,
            n,
            l: n,
            taxid: -1,
        });
    }
    Ok(NhmmerTargetDb {
        sequences: out,
        fm_totals: Some(totals),
        fm_sequence_meta: sequences,
        fm_ambiguities: ambiguities,
        fm_index_records,
    })
}

#[derive(Debug, Clone)]
pub(crate) struct MappedPackedBytes {
    pub(crate) bytes: Arc<MmapBytes>,
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

impl MappedPackedBytes {
    pub(crate) fn byte_at(&self, idx: usize) -> Option<u8> {
        if idx >= self.len {
            return None;
        }
        self.bytes
            .as_slice()
            .get(self.offset.checked_add(idx)?)
            .copied()
    }
}

#[derive(Debug)]
pub(crate) struct NhmmerFmIndexRecord {
    pub(crate) block_id: usize,
    pub(crate) kind: u32,
    pub(crate) text_start: usize,
    pub(crate) text_len: usize,
    pub(crate) text: Arc<[u8]>,
    pub(crate) packed_text: Arc<[u8]>,
    pub(crate) mapped_packed_text: Option<MappedPackedBytes>,
    pub(crate) seq_offset: usize,
    pub(crate) seq_count: usize,
    pub(crate) ambig_offset: usize,
    pub(crate) ambig_count: usize,
    pub(crate) overlap_bases: usize,
    pub(crate) fm: FmIndex,
}

impl NhmmerFmIndexRecord {
    pub(crate) fn has_text(&self) -> bool {
        !self.text.is_empty() || !self.packed_text.is_empty() || self.mapped_packed_text.is_some()
    }
}

#[derive(Debug)]
pub(crate) struct NhmmerFmOccSource {
    pub(crate) block_id: usize,
    pub(crate) kind: u32,
    pub(crate) term_loc: usize,
    pub(crate) freq_cnt_b: usize,
    pub(crate) occ_b_offset: usize,
    pub(crate) occ_b_count: usize,
    pub(crate) occ_sb_offset: usize,
    pub(crate) occ_sb_count: usize,
}

impl NhmmerFmOccSource {
    pub(crate) fn from_record(block_id: usize, kind: u32, record: &NhmmerFmRecord) -> Self {
        Self {
            block_id,
            kind,
            term_loc: record.term_loc,
            freq_cnt_b: record.freq_cnt_b,
            occ_b_offset: record.occ_b_offset,
            occ_b_count: record.occ_b_count,
            occ_sb_offset: record.occ_sb_offset,
            occ_sb_count: record.occ_sb_count,
        }
    }
}

#[cfg(test)]
pub(crate) fn parse_makehmmerdb_index_extension(
    bytes: &[u8],
) -> Result<Vec<NhmmerFmIndexRecord>, String> {
    parse_makehmmerdb_index_extension_mapped(bytes, None, 0, &[])
}

pub(crate) fn parse_makehmmerdb_index_extension_mapped(
    bytes: &[u8],
    mapped_bytes: Option<Arc<MmapBytes>>,
    search_start: usize,
    c_stream_records: &[NhmmerFmOccSource],
) -> Result<Vec<NhmmerFmIndexRecord>, String> {
    let search_start = search_start.min(bytes.len());
    let index_start = if bytes[search_start..].starts_with(MAKEHMMERDB_INDEX_MAGIC) {
        Some(search_start)
    } else {
        find_bytes(&bytes[search_start..], MAKEHMMERDB_INDEX_MAGIC)
            .map(|offset| search_start + offset)
    };
    let Some(index_start) = index_start else {
        return Ok(Vec::new());
    };
    let mut cursor = Cursor::new(&bytes[index_start + MAKEHMMERDB_INDEX_MAGIC.len()..]);
    let version = read_u32(&mut cursor)?;
    if version != 1 {
        return Err(format!(
            "unsupported makehmmerdb FM-index extension version {version}"
        ));
    }
    let _fwd_only = read_u32(&mut cursor)? != 0;
    let record_count = u64_to_usize(
        read_u64(&mut cursor)?,
        "makehmmerdb FM-index record table count",
    )?;
    ensure_makehmmerdb_remaining(
        &cursor,
        record_count,
        MAKEHMMERDB_INDEX_MIN_RECORD_BYTES,
        "makehmmerdb FM-index record table",
    )?;
    let mut records = Vec::with_capacity(record_count);
    for _ in 0..record_count {
        let block_id = u64_to_usize(read_u64(&mut cursor)?, "makehmmerdb FM-index block id")?;
        let text_start = u64_to_usize(read_u64(&mut cursor)?, "makehmmerdb FM-index text start")?;
        let text_len = u64_to_usize(read_u64(&mut cursor)?, "makehmmerdb FM-index text length")?;
        let seq_offset = u64_to_usize(
            read_u64(&mut cursor)?,
            "makehmmerdb FM-index sequence offset",
        )?;
        let seq_count = u64_to_usize(
            read_u64(&mut cursor)?,
            "makehmmerdb FM-index sequence count",
        )?;
        let ambig_offset = u64_to_usize(
            read_u64(&mut cursor)?,
            "makehmmerdb FM-index ambiguity offset",
        )?;
        let ambig_count = u64_to_usize(
            read_u64(&mut cursor)?,
            "makehmmerdb FM-index ambiguity count",
        )?;
        let overlap_bases =
            u64_to_usize(read_u64(&mut cursor)?, "makehmmerdb FM-index overlap bases")?;
        let kind = read_u32(&mut cursor)?;
        let bwt_len = u64_to_usize(read_u64(&mut cursor)?, "makehmmerdb FM-index BWT length")?;
        let sa_len = u64_to_usize(
            read_u64(&mut cursor)?,
            "makehmmerdb FM-index suffix array length",
        )?;
        let c_len = u64_to_usize(
            read_u64(&mut cursor)?,
            "makehmmerdb FM-index C table length",
        )?;
        if c_len != 256 {
            return Err(format!(
                "makehmmerdb FM-index C table has {c_len} entries, expected 256"
            ));
        }
        let bwt_bytes = bwt_len;
        let sa_bytes = checked_count_bytes(sa_len, 4, "makehmmerdb FM-index suffix array")?;
        let c_bytes = checked_count_bytes(c_len, 8, "makehmmerdb FM-index C table")?;
        let remaining_record_bytes = bwt_bytes
            .checked_add(sa_bytes)
            .and_then(|value| value.checked_add(c_bytes))
            .ok_or_else(|| "makehmmerdb FM-index record byte span overflows usize".to_string())?;
        if makehmmerdb_remaining(&cursor) < remaining_record_bytes {
            return Err("makehmmerdb FM-index record payload is truncated".to_string());
        }

        let payload_base = index_start + MAKEHMMERDB_INDEX_MAGIC.len();
        let bwt_offset = payload_base
            .checked_add(cursor.position() as usize)
            .ok_or_else(|| "makehmmerdb FM-index BWT offset overflows usize".to_string())?;
        bwt_offset
            .checked_add(bwt_len)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| "makehmmerdb FM-index BWT is truncated".to_string())?;
        cursor.set_position((cursor.position() as usize + bwt_len) as u64);

        let sa_offset = payload_base
            .checked_add(cursor.position() as usize)
            .ok_or_else(|| {
                "makehmmerdb FM-index suffix-array offset overflows usize".to_string()
            })?;
        let sa_end = sa_offset
            .checked_add(sa_bytes)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| "makehmmerdb FM-index suffix array is truncated".to_string())?;
        let sa = if mapped_bytes.is_none() {
            let mut sa_cursor = Cursor::new(&bytes[sa_offset..sa_end]);
            let mut sa = Vec::with_capacity(sa_len);
            for _ in 0..sa_len {
                sa.push(read_i32(&mut sa_cursor)?);
            }
            Some(sa)
        } else {
            None
        };
        cursor.set_position((cursor.position() as usize + sa_bytes) as u64);

        let mut c = [0usize; 256];
        for value in &mut c {
            *value = u64_to_usize(read_u64(&mut cursor)?, "makehmmerdb FM-index C table value")?;
        }

        let fm = if let Some(mapped) = mapped_bytes.clone() {
            if let Some(occ_source) = c_stream_records
                .iter()
                .find(|source| source.block_id == block_id && source.kind == kind)
            {
                FmIndex::from_mapped_file_parts_with_makehmmerdb_occ(
                    mapped,
                    bwt_offset,
                    bwt_len,
                    sa_offset,
                    sa_len,
                    c,
                    text_len,
                    occ_source.term_loc,
                    occ_source.freq_cnt_b,
                    occ_source.occ_b_offset,
                    occ_source.occ_b_count,
                    occ_source.occ_sb_offset,
                    occ_source.occ_sb_count,
                )?
            } else {
                FmIndex::from_mapped_file_parts(
                    mapped, bwt_offset, bwt_len, sa_offset, sa_len, c, text_len,
                )?
            }
        } else {
            let bwt = bytes[bwt_offset..bwt_offset + bwt_len].to_vec();
            // The suffix array is loaded above whenever the file is not mapped.
            let sa = sa.ok_or_else(|| {
                "internal error: FM-index suffix array was not loaded".to_string()
            })?;
            FmIndex::from_parts_sampled(bwt, sa, c, text_len)?
        };
        records.push(NhmmerFmIndexRecord {
            block_id,
            kind,
            text_start,
            text_len,
            text: Arc::from([]),
            packed_text: Arc::from([]),
            mapped_packed_text: None,
            seq_offset,
            seq_count,
            ambig_offset,
            ambig_count,
            overlap_bases,
            fm,
        });
    }
    Ok(records)
}

pub(crate) fn validate_makehmmerdb_fm_records(
    records_by_block: &[NhmmerFmRecord],
    ambiguities: &[(usize, usize)],
) -> Result<(), String> {
    for record in records_by_block {
        if record.seq_offset.checked_add(record.seq_count).is_none() {
            return Err("makehmmerdb C stream sequence span overflows usize".to_string());
        }
        let Some(ambig_end) = record.ambig_offset.checked_add(record.ambig_count) else {
            return Err("makehmmerdb C stream ambiguity span overflows usize".to_string());
        };
        let Some(block_ambiguities) = ambiguities.get(record.ambig_offset..ambig_end) else {
            return Err(
                "makehmmerdb C stream ambiguity span is outside metadata table".to_string(),
            );
        };
        // makehmmerdb appends one run at a time in each block's text order.
        // Both candidate extraction and seed prechecks use that ordering.
        if block_ambiguities
            .windows(2)
            .any(|runs| runs[0].1 >= runs[1].0)
        {
            return Err("makehmmerdb C stream ambiguity runs are out of order or overlap".into());
        }
        if record.overlap_bases > record.text_bases_len {
            return Err("makehmmerdb C stream overlap exceeds block text length".to_string());
        }
    }
    Ok(())
}

pub(crate) fn validate_makehmmerdb_index_records(
    records: &[NhmmerFmIndexRecord],
    records_by_block: &[NhmmerFmRecord],
    fwd_only: bool,
    ambiguity_count: usize,
) -> Result<(), String> {
    let block_count = records_by_block.len();
    let mut expected_starts = Vec::with_capacity(block_count);
    let mut text_start = 0usize;
    for block in records_by_block {
        expected_starts.push(text_start);
        text_start = text_start
            .checked_add(block.text_bases_len)
            .ok_or_else(|| "makehmmerdb FM-index text span overflows usize".to_string())?;
    }
    let mut seen = vec![[false; 2]; block_count];
    for record in records {
        if record.block_id >= block_count {
            return Err(format!(
                "makehmmerdb FM-index record references block {} but only {block_count} block(s) exist",
                record.block_id
            ));
        }
        if record.kind > 1 {
            return Err(format!(
                "makehmmerdb FM-index record has unsupported strand kind {}",
                record.kind
            ));
        }
        if record.fm.n != record.text_len {
            return Err("makehmmerdb FM-index text length metadata is inconsistent".to_string());
        }
        if record.text_start.checked_add(record.text_len).is_none() {
            return Err("makehmmerdb FM-index text span overflows usize".to_string());
        }
        if record.seq_offset.checked_add(record.seq_count).is_none() {
            return Err("makehmmerdb FM-index sequence span overflows usize".to_string());
        }
        if record
            .ambig_offset
            .checked_add(record.ambig_count)
            .is_none()
        {
            return Err("makehmmerdb FM-index ambiguity span overflows usize".to_string());
        }
        if record.overlap_bases > record.text_len {
            return Err("makehmmerdb FM-index overlap exceeds block text length".to_string());
        }
        let block = &records_by_block[record.block_id];
        if record.text_start != expected_starts[record.block_id]
            || record.text_len != block.text_bases_len
            || record.seq_offset != block.seq_offset
            || record.seq_count != block.seq_count
            || record.ambig_offset != block.ambig_offset
            || record.ambig_count != block.ambig_count
            || record.overlap_bases != block.overlap_bases
        {
            return Err(
                "makehmmerdb FM-index record metadata does not match C stream block".to_string(),
            );
        }
        let Some(ambig_end) = record.ambig_offset.checked_add(record.ambig_count) else {
            return Err("makehmmerdb FM-index ambiguity span overflows usize".to_string());
        };
        if ambig_end > ambiguity_count {
            return Err(
                "makehmmerdb FM-index ambiguity span is outside metadata table".to_string(),
            );
        }
        let kind = record.kind as usize;
        if seen[record.block_id][kind] {
            return Err("makehmmerdb FM-index contains duplicate block/strand record".to_string());
        }
        seen[record.block_id][kind] = true;
    }
    for (block_id, block_seen) in seen.iter().enumerate() {
        if !block_seen[0] {
            return Err(format!(
                "makehmmerdb FM-index is missing forward-strand record for block {block_id}"
            ));
        }
        if !fwd_only && !block_seen[1] {
            return Err(format!(
                "makehmmerdb FM-index is missing reverse-strand record for block {block_id}"
            ));
        }
    }
    Ok(())
}

/// The forward and reverse FM records and their mapped bytes.
type FmIndexRecords = (Vec<NhmmerFmIndexRecord>, Vec<Arc<[u8]>>);

pub(crate) fn build_raw_c_stream_fm_index_records(
    records_by_block: &mut [NhmmerFmRecord],
    reverse_records_by_block: &mut [Option<NhmmerFmRecord>],
    fwd_only: bool,
    mapped_bytes: Option<Arc<MmapBytes>>,
) -> Result<FmIndexRecords, String> {
    let record_passes = if fwd_only { 1 } else { 2 };
    let mut records = Vec::with_capacity(records_by_block.len() * record_passes);
    let mut block_texts = Vec::with_capacity(records_by_block.len());
    let mut text_start = 0usize;

    for (block_id, block) in records_by_block.iter_mut().enumerate() {
        let text_len = block.text_bases_len;
        if text_len == 0 {
            block_texts.push(Arc::from([]));
            text_start = text_start
                .checked_add(text_len)
                .ok_or_else(|| "raw makehmmerdb C-stream text span overflows usize".to_string())?;
            continue;
        }

        let block_text = Arc::from([]);
        let block_mapped_packed_text = mapped_bytes.as_ref().map(|bytes| MappedPackedBytes {
            bytes: Arc::clone(bytes),
            offset: block.packed_text_offset,
            len: block.packed_text_bytes,
        });
        let block_packed_text = if block_mapped_packed_text.is_some() {
            Arc::from([])
        } else {
            Arc::<[u8]>::from(std::mem::take(&mut block.packed_text))
        };
        block_texts.push(Arc::clone(&block_text));
        let fm = if let Some(mapped_bytes) = mapped_bytes.clone() {
            FmIndex::from_makehmmerdb_mapped_packed_dna_parts_mapped_sa(
                Arc::clone(&mapped_bytes),
                block.packed_bwt_offset,
                block.packed_bwt_bytes,
                block.bwt_len,
                mapped_bytes,
                block.raw_sa_offset,
                block.raw_sa_count,
                block.term_loc,
                block.freq_sa,
                block.freq_cnt_b,
                std::mem::take(&mut block.occ_b_codes),
                std::mem::take(&mut block.occ_sb_codes),
            )?
        } else {
            FmIndex::from_makehmmerdb_packed_dna_parts(
                std::mem::take(&mut block.packed_bwt),
                block.bwt_len,
                std::mem::take(&mut block.raw_sa_samples),
                block.term_loc,
                block.freq_sa,
                block.freq_cnt_b,
                std::mem::take(&mut block.occ_b_codes),
                std::mem::take(&mut block.occ_sb_codes),
            )?
        };
        records.push(NhmmerFmIndexRecord {
            block_id,
            kind: 0,
            text_start,
            text_len,
            text: Arc::clone(&block_text),
            packed_text: Arc::clone(&block_packed_text),
            mapped_packed_text: block_mapped_packed_text.clone(),
            seq_offset: block.seq_offset,
            seq_count: block.seq_count,
            ambig_offset: block.ambig_offset,
            ambig_count: block.ambig_count,
            overlap_bases: block.overlap_bases,
            fm,
        });

        if !fwd_only {
            let reverse = reverse_records_by_block
                .get_mut(block_id)
                .and_then(|record| record.as_mut())
                .ok_or_else(|| {
                    "raw makehmmerdb C-stream is missing reverse FM record".to_string()
                })?;
            records.push(NhmmerFmIndexRecord {
                block_id,
                kind: 1,
                text_start,
                text_len,
                text: Arc::clone(&block_text),
                packed_text: Arc::clone(&block_packed_text),
                mapped_packed_text: block_mapped_packed_text.clone(),
                seq_offset: block.seq_offset,
                seq_count: block.seq_count,
                ambig_offset: block.ambig_offset,
                ambig_count: block.ambig_count,
                overlap_bases: block.overlap_bases,
                fm: if let Some(mapped_bytes) = mapped_bytes.clone() {
                    FmIndex::from_makehmmerdb_mapped_packed_dna_parts_mapped_sa(
                        Arc::clone(&mapped_bytes),
                        reverse.packed_bwt_offset,
                        reverse.packed_bwt_bytes,
                        reverse.bwt_len,
                        mapped_bytes,
                        reverse.raw_sa_offset,
                        reverse.raw_sa_count,
                        reverse.term_loc,
                        reverse.freq_sa,
                        reverse.freq_cnt_b,
                        std::mem::take(&mut reverse.occ_b_codes),
                        std::mem::take(&mut reverse.occ_sb_codes),
                    )?
                } else {
                    FmIndex::from_makehmmerdb_packed_dna_parts(
                        std::mem::take(&mut reverse.packed_bwt),
                        reverse.bwt_len,
                        std::mem::take(&mut reverse.raw_sa_samples),
                        reverse.term_loc,
                        reverse.freq_sa,
                        reverse.freq_cnt_b,
                        std::mem::take(&mut reverse.occ_b_codes),
                        std::mem::take(&mut reverse.occ_sb_codes),
                    )?
                },
            });
        }

        text_start = text_start
            .checked_add(text_len)
            .ok_or_else(|| "raw makehmmerdb C-stream text span overflows usize".to_string())?;
    }

    Ok((records, block_texts))
}

type FmBlock<'a> = (&'a NhmmerFmIndexRecord, &'a NhmmerFmIndexRecord);
type FmScoredWindows = Vec<(usize, NhmmerScoredCandidateWindow)>;
type FmSegmentWindows = Vec<(usize, Vec<NhmmerCandidateWindow>)>;

#[derive(Default)]
struct FmScoredSegment<'a> {
    windows: [Vec<NhmmerScoredCandidateWindow>; 2],
    records: [Option<&'a NhmmerFmIndexRecord>; 2],
}

pub(crate) struct FmPreparedSegment<'a> {
    pub(crate) index: usize,
    pub(crate) windows: [Option<Vec<NhmmerCandidateWindow>>; 2],
    pub(crate) records: [Option<&'a NhmmerFmIndexRecord>; 2],
}

pub(crate) struct PreparedFmSearch<'a> {
    db: &'a NhmmerTargetDb,
    blocks: Vec<FmBlock<'a>>,
    scoring: PreparedFmScoring,
    consensus: Vec<usize>,
    alphabet_size: usize,
}

impl<'a> PreparedFmSearch<'a> {
    pub(crate) fn new(
        db: &'a NhmmerTargetDb,
        hmm: &Hmm,
        alphabet: &Alphabet,
        bg: &Bg,
        max_length: i32,
        f1: f64,
        config: NhmmerFmSeedConfig,
    ) -> Option<Self> {
        if db.fm_index_records.is_empty()
            || !db
                .fm_index_records
                .iter()
                .all(NhmmerFmIndexRecord::has_text)
        {
            return None;
        }
        let mut by_block = BTreeMap::<_, [Option<&NhmmerFmIndexRecord>; 2]>::new();
        for record in &db.fm_index_records {
            if record.kind <= 1 {
                by_block.entry(record.block_id).or_default()[record.kind as usize] = Some(record);
            }
        }
        let blocks = by_block
            .into_values()
            .filter_map(|pair| Some((pair[0]?, pair[1]?)))
            .collect();
        Some(Self {
            db,
            blocks,
            scoring: PreparedFmScoring::new(hmm, bg, max_length, f1, config),
            consensus: fm_consensus_codes(hmm, alphabet),
            alphabet_size: alphabet.k,
        })
    }

    pub(crate) fn samples_consensus(&self) -> bool {
        self.consensus.iter().any(|&code| code > self.alphabet_size)
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    fn search_block(
        &self,
        block: FmBlock<'_>,
        consensus: &[usize],
        strands: [bool; 2],
    ) -> [FmScoredWindows; 2] {
        fm_ssv_collect_block_windows(block, self.db, &self.scoring, consensus, strands)
    }

    /// The two strands share one sampled consensus. Domain scoring for this
    /// block must complete before sampling the next block with this RNG.
    pub(crate) fn sampled_block(
        &self,
        block_idx: usize,
        strands: [bool; 2],
        rng: &mut crate::util::random::MersenneTwister,
    ) -> [(&'a NhmmerFmIndexRecord, FmSegmentWindows); 2] {
        let block = self.blocks[block_idx];
        let consensus: Vec<_> = self
            .consensus
            .iter()
            .map(|&code| {
                if code > self.alphabet_size {
                    rng.roll(self.alphabet_size)
                } else {
                    code
                }
            })
            .collect();
        let [forward, reverse] = self.search_block(block, &consensus, strands);
        let group = |hits: FmScoredWindows| -> FmSegmentWindows {
            let mut by_segment = BTreeMap::<usize, Vec<_>>::new();
            for (seq_idx, window) in hits {
                by_segment.entry(seq_idx).or_default().push(window);
            }
            by_segment
                .into_iter()
                .filter_map(|(seq_idx, windows)| {
                    fm_order_seed_windows(windows).map(|windows| (seq_idx, windows))
                })
                .collect()
        };
        let mut reverse = group(reverse);
        // FM diagonals follow the searched strand's coordinates. The Crick
        // sweep visits sequence segments in reverse order within each block.
        reverse.reverse();
        [(block.0, group(forward)), (block.1, reverse)]
    }

    pub(crate) fn precompute_windows(
        &self,
        strands: [bool; 2],
        parallel: bool,
    ) -> Vec<FmPreparedSegment<'a>> {
        let search_block =
            |&block: &FmBlock<'_>| self.search_block(block, &self.consensus, strands);
        let mut scored_by_seq = BTreeMap::<usize, FmScoredSegment<'a>>::new();

        // Process a bounded batch of blocks at once. Results are sparse and
        // collected in block order so changing worker counts preserves tie order.
        for batch in self.blocks.chunks(32) {
            let hits: Vec<_> = if parallel && batch.len() > 1 {
                batch.par_iter().map(search_block).collect()
            } else {
                batch.iter().map(search_block).collect()
            };
            for block_hits in hits {
                for (strand, hits) in block_hits.into_iter().enumerate() {
                    for (seq_idx, window) in hits {
                        if seq_idx < self.db.sequences.len() {
                            scored_by_seq.entry(seq_idx).or_default().windows[strand].push(window);
                        }
                    }
                }
            }
        }
        // Keep the first record for each strand and segment, even when
        // multiple record ranges cover a segment. Visit only candidates.
        for record in &self.db.fm_index_records {
            let strand = record.kind as usize;
            if !strands.get(strand).copied().unwrap_or(false) {
                continue;
            }
            let end = record.seq_offset + record.seq_count;
            for (_, segment) in scored_by_seq.range_mut(record.seq_offset..end) {
                segment.records[strand].get_or_insert(record);
            }
        }
        scored_by_seq
            .into_iter()
            .map(|(index, segment)| FmPreparedSegment {
                index,
                windows: segment.windows.map(fm_order_seed_windows),
                records: segment.records,
            })
            .collect()
    }
}

#[cfg(test)]
pub(crate) fn fm_seed_candidate_windows(
    target_db: &NhmmerTargetDb,
    seq_idx: usize,
    hmm: &Hmm,
    bg: &Bg,
    max_length: i32,
    is_complement: bool,
) -> Option<Vec<NhmmerCandidateWindow>> {
    fm_seed_candidate_windows_with_config(
        target_db,
        seq_idx,
        hmm,
        bg,
        max_length,
        0.02, // default --F1
        is_complement,
        NhmmerFmSeedConfig::default(),
    )
}

// The union of windows is deduped/merged in `fm_finalize_seed_windows`, and the
// real SSV/MSV/Viterbi/Forward scoring re-runs downstream in
// `p7_pipeline_longtarget`, which derives the final hit coordinates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_seed_candidate_windows_with_config(
    target_db: &NhmmerTargetDb,
    seq_idx: usize,
    hmm: &Hmm,
    bg: &Bg,
    max_length: i32,
    f1: f64,
    is_complement: bool,
    config: NhmmerFmSeedConfig,
) -> Option<Vec<NhmmerCandidateWindow>> {
    if target_db.fm_index_records.is_empty() {
        return None;
    }
    let seq_meta = target_db.fm_sequence_meta.get(seq_idx)?;
    let seq = target_db.sequences.get(seq_idx)?;
    let seeds = nhmmer_seed_strings_with_config(hmm, bg, config);
    if seeds.is_empty() {
        return None;
    }

    let desired_len = (config.ssv_length.max(1) as usize).min(seq.n);
    if desired_len == 0 {
        return None;
    }

    let mut windows = Vec::new();
    // When the FM-augment runs in its C-faithful `FM_extendSeed` mode, its
    // windows alone reproduce C `p7_SSVFM_longlarget`'s list; the Rust-only seed
    // sources below are then dropped (and the seed pre-merge / window gate
    // skipped) so the FM residue counters match C. See `fm_ssv_augment_windows`.
    let mut augment_c_faithful = false;
    for record in &target_db.fm_index_records {
        let expected_kind = if is_complement { 1 } else { 0 };
        if record.kind != expected_kind
            || seq_idx < record.seq_offset
            || seq_idx >= record.seq_offset + record.seq_count
        {
            continue;
        }

        let sibling_kind = if is_complement { 0 } else { 1 };
        let sibling = target_db
            .fm_index_records
            .iter()
            .find(|r| r.block_id == record.block_id && r.kind == sibling_kind);
        if let Some(sibling) = sibling {
            let (fmf, fmb) = if is_complement {
                (&sibling.fm, &record.fm)
            } else {
                (&record.fm, &sibling.fm)
            };
            let mut augment_windows = Vec::new();
            let c_faithful = fm_ssv_augment_windows(
                fmf,
                fmb,
                record,
                &target_db.fm_ambiguities,
                &target_db.fm_sequence_meta,
                seq_idx,
                seq,
                hmm,
                bg,
                config,
                is_complement,
                max_length,
                f1,
                desired_len,
                &mut augment_windows,
            );
            if c_faithful && !augment_windows.is_empty() {
                augment_c_faithful = true;
                windows = augment_windows;
                continue;
            }
            windows.extend(augment_windows);
        }

        if seq.dsq.len() <= 2 && seq.n > 0 {
            continue;
        }

        let seed_queries =
            fm_seed_queries_for_record(&seeds, record, seq.n, is_complement, hmm, bg);
        let located =
            fm_locate_seed_queries(&record.fm, &seed_queries, NHMMER_FM_WINDOW_SOURCE_LIMIT);
        for (seed, fm_pos) in located {
            fm_push_seed_window(
                &mut windows,
                &target_db.fm_ambiguities,
                seq_meta,
                seq,
                record,
                hmm,
                bg,
                is_complement,
                seed,
                fm_pos,
                desired_len,
            );
        }
        for (seed, fm_pos) in fm_locate_model_consensus_seeds(
            &record.fm,
            hmm,
            bg,
            is_complement,
            record.text_len,
            seq.n,
            NHMMER_FM_WINDOW_SOURCE_LIMIT,
            config,
        ) {
            fm_push_seed_window(
                &mut windows,
                &target_db.fm_ambiguities,
                seq_meta,
                seq,
                record,
                hmm,
                bg,
                is_complement,
                &seed,
                fm_pos,
                desired_len,
            );
        }
        let score_trie_limit = if record.text_len <= NHMMER_FM_SCORE_TRIE_NORMAL_TEXT_LIMIT
            && seq.n <= NHMMER_FM_SCORE_TRIE_NORMAL_TEXT_LIMIT
        {
            NHMMER_FM_SCORE_SEED_LIMIT
                .min(NHMMER_FM_WINDOW_SOURCE_LIMIT.saturating_sub(windows.len()))
        } else {
            0
        };
        if score_trie_limit > 0 {
            for (seed, fm_pos) in fm_locate_model_score_seeds_with_start_limit(
                &record.fm,
                hmm,
                bg,
                is_complement,
                record.text_len,
                seq.n,
                score_trie_limit,
                NHMMER_FM_SCORE_TRIE_NORMAL_START_LIMIT,
                config,
            ) {
                fm_push_seed_window(
                    &mut windows,
                    &target_db.fm_ambiguities,
                    seq_meta,
                    seq,
                    record,
                    hmm,
                    bg,
                    is_complement,
                    &seed,
                    fm_pos,
                    desired_len,
                );
            }
        }
    }

    if windows.is_empty() {
        return None;
    }
    fm_finalize_seed_windows(windows, desired_len, seq, hmm, bg, augment_c_faithful)
}

/// Reduce the raw FM seed windows to the candidate-window list handed to the
/// long-target pipeline.
///
/// `c_faithful` is `true` when the windows came from the C-faithful FM-augment
/// (`FM_getSeeds` + `FM_extendSeed`); in that case the windows already match C
/// `p7_SSVFM_longlarget`'s extended-diagonal list, so the Rust-specific seed
/// pre-merge (`fm_merge_seed_windows`) and the lenient window gate
/// (`fm_extended_diagonal_passes_window_gate`) are skipped — the downstream
/// `p7_pli_extend_and_merge_windows(.., 0.0)` does C's
/// `p7_pli_ExtendAndMergeWindows(.., 0)` merge, which makes the FM residue
/// counters match C. For the fallback seed-then-rescore path (`c_faithful ==
/// false`) those Rust-only guards stay in place to keep the hit set correct.
pub(crate) fn fm_finalize_seed_windows(
    windows: Vec<NhmmerScoredCandidateWindow>,
    desired_len: usize,
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
    c_faithful: bool,
) -> Option<Vec<NhmmerCandidateWindow>> {
    let mut windows = if c_faithful {
        windows
    } else {
        fm_merge_seed_windows(windows, desired_len, seq, hmm, bg)
    };
    if !c_faithful {
        windows.retain(|scored| {
            fm_extended_diagonal_passes_window_gate(seq, hmm, bg, &scored.window, scored.score_bits)
        });
    }
    fm_order_seed_windows(windows)
}

fn fm_order_seed_windows(
    mut windows: Vec<NhmmerScoredCandidateWindow>,
) -> Option<Vec<NhmmerCandidateWindow>> {
    if windows.is_empty() {
        return None;
    }
    windows.sort_by(|a, b| {
        (a.window.n, a.window.length, a.window.k)
            .cmp(&(b.window.n, b.window.length, b.window.k))
            .then_with(|| b.score_bits.total_cmp(&a.score_bits))
    });
    windows.dedup_by(|next, prev| next.window == prev.window);
    windows.sort_by(|a, b| {
        b.score_bits
            .total_cmp(&a.score_bits)
            .then_with(|| a.window.n.cmp(&b.window.n))
            .then_with(|| a.window.length.cmp(&b.window.length))
            .then_with(|| a.window.k.cmp(&b.window.k))
    });
    windows.sort_by_key(|w| (w.window.n, w.window.length, w.window.k));
    Some(windows.into_iter().map(|w| w.window).collect())
}

pub(crate) fn fm_merge_seed_windows(
    mut windows: Vec<NhmmerScoredCandidateWindow>,
    ssv_length: usize,
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
) -> Vec<NhmmerScoredCandidateWindow> {
    if windows.len() < 2 {
        return windows;
    }

    windows.sort_by(|a, b| {
        fm_window_diag_key(&a.window)
            .cmp(&fm_window_diag_key(&b.window))
            .then_with(|| a.window.n.cmp(&b.window.n))
            .then_with(|| fm_window_model_start(&a.window).cmp(&fm_window_model_start(&b.window)))
    });

    let mut merged = Vec::with_capacity(windows.len());
    let mut current = windows[0].window.clone();
    for scored in windows.into_iter().skip(1) {
        let next = scored.window;
        let current_diag = fm_window_diag_key(&current);
        let next_diag = fm_window_diag_key(&next);
        let current_start0 = current.n - 1;
        let current_model_start = fm_window_model_start(&current);
        let current_end0 = current.n - 1 + current.length - 1;
        let next_end0 = next.n - 1 + next.length - 1;
        if current_diag == next_diag
            && next.n - 1 + next.length < current.n - 1 + current.length + ssv_length
        {
            if next_end0 > current_end0 {
                current.length = next_end0 - current_start0 + 1;
                current.k = current_model_start + current.length - 1;
            }
        } else {
            merged.push(fm_rescore_seed_window(current, seq, hmm, bg));
            current = next;
        }
    }
    merged.push(fm_rescore_seed_window(current, seq, hmm, bg));
    merged
}

pub(crate) fn fm_window_model_start(window: &NhmmerCandidateWindow) -> usize {
    window.k.saturating_sub(window.length).saturating_add(1)
}

pub(crate) fn fm_window_diag_key(window: &NhmmerCandidateWindow) -> isize {
    (window.n as isize - 1) - fm_window_model_start(window) as isize
}

pub(crate) fn fm_rescore_seed_window(
    window: NhmmerCandidateWindow,
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
) -> NhmmerScoredCandidateWindow {
    let model_start = fm_window_model_start(&window);
    let score_bits = fm_diagonal_lod_bits(seq, hmm, bg, model_start, window.n - 1, window.length);
    NhmmerScoredCandidateWindow { window, score_bits }
}

pub(crate) fn fm_extended_diagonal_passes_window_gate(
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
    window: &NhmmerCandidateWindow,
    score_bits: f32,
) -> bool {
    if !score_bits.is_finite() {
        return false;
    }
    if score_bits > NHMMER_FM_MIN_EXTENDED_DIAG_SCORE_BITS {
        return true;
    }
    !fm_diagonal_has_complete_lod(seq, hmm, bg, window)
}

pub(crate) fn fm_diagonal_has_complete_lod(
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
    window: &NhmmerCandidateWindow,
) -> bool {
    let model_start = fm_window_model_start(window);
    (0..window.length).all(|offset| {
        fm_match_lod_bits(seq, hmm, bg, model_start + offset, window.n + offset).is_some()
    })
}

/// Faithful Rust counterpart of C `fm_convertRange2DSQ()`.
///
/// `first` is a 0-based position in FM->T for Watson, or in revcomp(FM->T) for
/// Crick. The returned DSQ is 1-based with sentinels at both ends.
#[cfg(test)]
pub(crate) fn fm_convert_range_to_dsq(
    record: &NhmmerFmIndexRecord,
    ambiguities: &[(usize, usize)],
    first: usize,
    length: usize,
    is_complement: bool,
    fix_ambiguities: bool,
) -> Option<Vec<u8>> {
    let mut dsq = Vec::new();
    fm_convert_range_to_dsq_into(
        record,
        ambiguities,
        first,
        length,
        is_complement,
        fix_ambiguities,
        &mut dsq,
    )?;
    Some(dsq)
}

pub(crate) fn fm_convert_range_to_dsq_into(
    record: &NhmmerFmIndexRecord,
    ambiguities: &[(usize, usize)],
    first: usize,
    length: usize,
    is_complement: bool,
    fix_ambiguities: bool,
    dsq: &mut Vec<u8>,
) -> Option<()> {
    let mut first = first;
    if is_complement {
        first = record
            .fm
            .bwt_len()
            .checked_sub(first.checked_add(length)?)?
            .checked_sub(1)?;
    }
    let end = first.checked_add(length)?;
    if end > record.text_len {
        return None;
    }

    dsq.clear();
    dsq.reserve(length + 2);
    dsq.push(DSQ_SENTINEL);
    if let Some(packed_text) = &record.mapped_packed_text {
        for pos in first..end {
            dsq.push(packed_dna_quad_dsq_at_mapped(packed_text, pos)?);
        }
    } else if !record.packed_text.is_empty() {
        for pos in first..end {
            dsq.push(packed_dna_quad_dsq_at(&record.packed_text, pos)?);
        }
    } else {
        for &base in record.text.get(first..end)? {
            dsq.push(match base {
                b'A' | b'a' => 0,
                b'C' | b'c' => 1,
                b'G' | b'g' => 2,
                b'T' | b't' | b'U' | b'u' => 3,
                _ => 0,
            });
        }
    }
    dsq.push(DSQ_SENTINEL);

    if fix_ambiguities && first < end {
        let past = record.ambig_offset.checked_add(record.ambig_count)?;
        let runs = ambiguities.get(record.ambig_offset..past)?;
        for &(lower, upper) in fm_ambiguity_runs_from(runs, first) {
            if lower >= end {
                break;
            }
            let start = lower.max(first);
            let stop = upper.min(end - 1);
            // DNA unknown/N = Kp-3 in Easel/HMMER.
            dsq[start - first + 1..=stop - first + 1].fill(15);
        }
    }

    if is_complement {
        let last = dsq.len().saturating_sub(2);
        for i in 1..=(last / 2) {
            let j = last - i + 1;
            let a = complement_dna_dsq(dsq[i]);
            let b = complement_dna_dsq(dsq[j]);
            dsq[i] = b;
            dsq[j] = a;
        }
        if last % 2 == 1 {
            let mid = last.div_ceil(2);
            dsq[mid] = complement_dna_dsq(dsq[mid]);
        }
    }

    Some(())
}

/// Faithful Rust counterpart of C `fm_computeSequenceOffset()`.
pub(crate) fn fm_compute_sequence_offset(
    record: &NhmmerFmIndexRecord,
    seq_meta: &[NhmmerFmSequenceMeta],
    pos: usize,
) -> Option<usize> {
    if record.seq_count == 0 {
        return None;
    }
    let mut lo = record.seq_offset;
    let mut hi = lo.checked_add(record.seq_count)?.checked_sub(1)?;
    if hi >= seq_meta.len() {
        return None;
    }
    if lo == hi {
        return Some(lo);
    }
    if seq_meta[hi].fm_start <= pos {
        return Some(hi);
    }
    loop {
        let mid = (lo + hi).div_ceil(2);
        if seq_meta[mid].fm_start <= pos {
            lo = mid;
        } else if mid == 0 || seq_meta[mid - 1].fm_start > pos {
            // C sets hi = mid here; with mid == hi (pos before every start
            // in the block, possible only in a corrupt database) it would
            // never terminate.
            if mid == hi {
                return None;
            }
            hi = mid;
        } else {
            return Some(mid - 1);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NhmmerFmOriginalPosition {
    pub(crate) segment_id: usize,
    pub(crate) seg_pos: usize,
    pub(crate) crosses_segment: bool,
}

/// Faithful Rust counterpart of C `fm_getOriginalPosition()`.
pub(crate) fn fm_get_original_position(
    record: &NhmmerFmIndexRecord,
    seq_meta: &[NhmmerFmSequenceMeta],
    length: usize,
    is_complement: bool,
    fm_pos: usize,
) -> Option<NhmmerFmOriginalPosition> {
    let mut fm_pos = fm_pos;
    if is_complement {
        fm_pos = record.fm.bwt_len().checked_sub(fm_pos)?.checked_sub(1)?;
    }
    let segment_id = fm_compute_sequence_offset(record, seq_meta, fm_pos)?;
    let segment = seq_meta.get(segment_id)?;
    let offset = fm_pos.checked_sub(segment.fm_start)?;
    // The FM reverse coordinate includes the block terminator. At the
    // beginning of the reverse complement C reports segment position 0.
    let seg_pos = if is_complement {
        segment.length.checked_sub(offset)?
    } else {
        offset.checked_add(1)?
    };
    let crosses_segment = seg_pos
        .checked_add(length)
        .and_then(|value| value.checked_sub(1))
        .is_none_or(|end| end > segment.length);
    Some(NhmmerFmOriginalPosition {
        segment_id,
        seg_pos,
        crosses_segment,
    })
}

pub(crate) fn complement_dna_dsq(code: u8) -> u8 {
    match code {
        0 => 3,
        1 => 2,
        2 => 1,
        3 => 0,
        _ => code,
    }
}

/// Letters for the 2-bit packed DNA codes returned by `packed_dna_quad_dsq_at*`
/// (always 0..=3).
const PACKED_DNA_LETTERS: [u8; 4] = *b"ACGT";

pub(crate) fn packed_dna_quad_dsq_at(packed: &[u8], pos: usize) -> Option<u8> {
    let byte = *packed.get(pos / 4)?;
    Some((byte >> (6 - ((pos & 0x3) * 2))) & 0b11)
}

pub(crate) fn packed_dna_quad_dsq_at_mapped(packed: &MappedPackedBytes, pos: usize) -> Option<u8> {
    let byte = packed.byte_at(pos / 4)?;
    Some((byte >> (6 - ((pos & 0x3) * 2))) & 0b11)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_push_seed_window(
    windows: &mut Vec<NhmmerScoredCandidateWindow>,
    ambiguities: &[(usize, usize)],
    seq_meta: &NhmmerFmSequenceMeta,
    seq: &Sequence,
    record: &NhmmerFmIndexRecord,
    hmm: &Hmm,
    bg: &Bg,
    is_complement: bool,
    seed: &NhmmerConsensusSeed,
    fm_pos: usize,
    ssv_length: usize,
) {
    if fm_pos + seed.bases.len() > record.text_len {
        return;
    }
    let block_seed_start = if is_complement {
        fm_pos
    } else {
        record.text_len - fm_pos - seed.bases.len()
    };
    let Some(block_seed_end) = block_seed_start.checked_add(seed.bases.len()) else {
        return;
    };
    if fm_seed_is_wholly_in_leading_overlap(record, block_seed_end) {
        return;
    }
    if fm_seed_overlaps_ambiguity(
        ambiguities,
        record.ambig_offset,
        record.ambig_count,
        block_seed_start,
        block_seed_end,
    ) {
        return;
    }
    let forward_seq_seed_start = match block_seed_start.checked_sub(seq_meta.fm_start) {
        Some(pos) if pos + seed.bases.len() <= seq_meta.length => pos,
        _ => return,
    };
    let seq_seed_start = if is_complement {
        seq.n - forward_seq_seed_start - seed.bases.len()
    } else {
        forward_seq_seed_start
    };
    let (window_start0, window_len, model_end, score_bits) =
        fm_extend_seed_diagonal(seq, hmm, bg, seed, seq_seed_start, ssv_length);
    let window = NhmmerCandidateWindow {
        n: window_start0 + 1,
        length: window_len,
        k: model_end,
        fm_frame: None,
    };
    if !fm_extended_diagonal_passes_window_gate(seq, hmm, bg, &window, score_bits) {
        return;
    }
    windows.push(NhmmerScoredCandidateWindow { window, score_bits });
}

/// Emit a candidate window for a diagonal that has ALREADY been extended by the
/// faithful `fm_ssv::fm_extend_seed` (C `FM_extendSeed`), rather than re-running
/// the local sequence-space extension. This is the FM-augment path: the kernel
/// already produced an extended diagonal `(diag.n, diag.k, diag.length,
/// diag.score)` in C's coordinate/score frame, so we only do the same
/// FM→sequence coordinate mapping as C `FM_window_from_diag()` and credit the
/// kernel's own bit score. `seed_len` is the extended diagonal length, `fm_pos`
/// is `diag.n`, `model_end` is `diag.k + diag.length - 1`, and `score_bits` is
/// `diag.score`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_push_extended_diag_window(
    windows: &mut Vec<NhmmerScoredCandidateWindow>,
    _ambiguities: &[(usize, usize)],
    seq_meta: &[NhmmerFmSequenceMeta],
    seq_idx: usize,
    seq: &Sequence,
    record: &NhmmerFmIndexRecord,
    is_complement: bool,
    seed_len: usize,
    model_end: usize,
    fm_pos: usize,
    score_bits: f32,
) {
    if seed_len == 0 || fm_pos > record.text_len || !score_bits.is_finite() {
        return;
    }
    let diag = crate::simd::fm_ssv::FmDiag {
        n: fm_pos as i64,
        k: model_end.saturating_sub(seed_len).saturating_add(1) as i32,
        length: seed_len as i32,
        score: score_bits,
        complementarity: if is_complement {
            crate::simd::fm_ssv::Complementarity::Complement
        } else {
            crate::simd::fm_ssv::Complementarity::NoComplement
        },
    };
    if let Some(window) = fm_window_from_diag(record, seq_meta, seq_idx, seq.n, &diag) {
        windows.push(window);
    }
}

/// Faithful Rust counterpart of C `FM_window_from_diag()`: convert an
/// FM-coordinate diagonal into the original sequence coordinate frame.
pub(crate) fn fm_window_from_diag(
    record: &NhmmerFmIndexRecord,
    seq_meta: &[NhmmerFmSequenceMeta],
    seq_idx: usize,
    seq_len: usize,
    diag: &crate::simd::fm_ssv::FmDiag,
) -> Option<NhmmerScoredCandidateWindow> {
    if diag.length <= 0 || diag.n < 0 || !diag.score.is_finite() {
        return None;
    }
    let is_complement = diag.complementarity == crate::simd::fm_ssv::Complementarity::Complement;
    let seed_len = diag.length as usize;
    let fm_pos = diag.n as usize;
    let model_end = (diag.k + diag.length - 1) as usize;
    let pos = fm_get_original_position(record, seq_meta, seed_len, is_complement, fm_pos)?;
    if pos.segment_id != seq_idx || pos.seg_pos == 0 {
        return None;
    }
    let seq_seed_start = pos.seg_pos - 1;
    if seq_seed_start >= seq_len {
        return None;
    }
    let window = NhmmerCandidateWindow {
        n: seq_seed_start + 1,
        length: seed_len,
        k: model_end,
        fm_frame: Some(NhmmerCandidateFmFrame {
            fm_n: fm_pos as i64,
            id: pos.segment_id as i32,
            target_len: seq_len,
            fm_start: seq_meta
                .get(seq_idx)
                .map(|meta| meta.fm_start as i64)
                .unwrap_or(0),
            fm_bwt_len: record.fm.bwt_len() as i64,
        }),
    };
    Some(NhmmerScoredCandidateWindow {
        window,
        score_bits: diag.score,
    })
}

/// Convert an FM-coordinate diagonal into whichever original sequence segment
/// it belongs to, matching C `FM_window_from_diag()`'s block-level use.
pub(crate) fn fm_window_from_diag_any_segment(
    record: &NhmmerFmIndexRecord,
    seq_meta: &[NhmmerFmSequenceMeta],
    diag: &crate::simd::fm_ssv::FmDiag,
) -> Option<(usize, NhmmerScoredCandidateWindow)> {
    if diag.length <= 0 || diag.n < 0 || !diag.score.is_finite() {
        return None;
    }
    let is_complement = diag.complementarity == crate::simd::fm_ssv::Complementarity::Complement;
    let seed_len = diag.length as usize;
    let fm_pos = diag.n as usize;
    let model_end = (diag.k + diag.length - 1) as usize;
    let pos = fm_get_original_position(record, seq_meta, seed_len, is_complement, fm_pos)?;
    let seq_len = seq_meta.get(pos.segment_id)?.length;
    if pos.seg_pos > seq_len || (!is_complement && pos.seg_pos == 0) {
        return None;
    }
    let window = NhmmerCandidateWindow {
        n: pos.seg_pos,
        length: seed_len,
        k: model_end,
        fm_frame: Some(NhmmerCandidateFmFrame {
            fm_n: fm_pos as i64,
            id: pos.segment_id as i32,
            target_len: seq_len,
            fm_start: seq_meta
                .get(pos.segment_id)
                .map(|meta| meta.fm_start as i64)
                .unwrap_or(0),
            fm_bwt_len: record.fm.bwt_len() as i64,
        }),
    };
    Some((
        pos.segment_id,
        NhmmerScoredCandidateWindow {
            window,
            score_bits: diag.score,
        },
    ))
}

/// Faithful Rust counterpart of C `FM_extendSeed()`: compute the candidate
/// extension range, extract it through `fm_convertRange2DSQ()`, and keep the
/// best-scoring sub-diagonal.
#[allow(clippy::too_many_arguments)]
fn fm_extend_seed(
    diag: &mut crate::simd::fm_ssv::FmDiag,
    record: &NhmmerFmIndexRecord,
    ambiguities: &[(usize, usize)],
    scores: &crate::simd::fm_ssv::SsvScores,
    config: &crate::simd::fm_ssv::FmSsvConfig,
    fm_n: i64,
    dsq: &mut Vec<u8>,
) -> bool {
    let m = scores.m;
    let kp = scores.kp;
    let extend = config.ssv_length.saturating_sub(diag.length).max(10);

    let mut model_start = (diag.k - extend + 1).max(1);
    let mut model_end = (diag.k + diag.length + extend - 1).min(m);
    let mut target_start = diag.n - (diag.k as i64 - model_start as i64);
    let mut target_end = diag.n + (model_end as i64 - diag.k as i64);

    if target_start < 0 {
        model_start -= target_start as i32;
        target_start = 0;
    }
    if target_end > fm_n - 2 {
        model_end -= (target_end - (fm_n - 2)) as i32;
        target_end = fm_n - 2;
    }
    if model_start > model_end || target_start > target_end {
        return false;
    }

    let is_complement = diag.complementarity == crate::simd::fm_ssv::Complementarity::Complement;
    if fm_convert_range_to_dsq_into(
        record,
        ambiguities,
        target_start as usize,
        (target_end - target_start + 1) as usize,
        is_complement,
        false,
        dsq,
    )
    .is_none()
    {
        return false;
    }

    let mut k = model_start;
    let mut n: usize = 1;
    let mut sc = 0.0_f32;
    let mut hit_start: i64 = n as i64;
    let mut max_sc = 0.0_f32;
    let mut max_hit_start: i64 = n as i64;
    let mut max_hit_end: i64 = n as i64;

    while k <= model_end {
        let c = dsq[n] as usize;
        let cidx = (k as usize) * kp + c;
        sc += scores.scores[cidx];
        if sc < 0.0 {
            sc = 0.0;
            hit_start = n as i64 + 1;
        } else if sc > max_sc {
            max_sc = sc;
            max_hit_start = hit_start;
            max_hit_end = n as i64;
        }
        k += 1;
        n += 1;
    }

    diag.n = target_start + max_hit_start - 1;
    diag.k = model_start + (max_hit_start - 1) as i32;
    diag.length = (max_hit_end - max_hit_start + 1) as i32;
    diag.score = max_sc;
    true
}

// C's parser multiplies each double option by log(2), then stores the
// result in FM_CFG's float field before the kernel applies the score ratio.
fn fm_bits_to_nats(bits: f64) -> f32 {
    (bits * crate::util::cmath::ESL_CONST_LOG2) as f32
}

// The two-sweep C kernel uses the same model scoring tables for every FM block.
struct PreparedFmScoring {
    scores: crate::simd::fm_ssv::SsvScores,
    lookahead: crate::simd::fm_ssv::OptExt,
    alphabet: crate::simd::fm_ssv::FmAlphabet,
    config: crate::simd::fm_ssv::FmSsvConfig,
    seed_threshold_nats: f32,
    window_threshold_nats: f32,
}

impl PreparedFmScoring {
    fn new(hmm: &Hmm, bg: &Bg, max_length: i32, f1: f64, config: NhmmerFmSeedConfig) -> Self {
        use crate::simd::fm_ssv;
        let m = hmm.m;
        let kp = 4usize;
        let ln2 = std::f32::consts::LN_2;

        let mut scores = fm_ssv::SsvScores::new(m as i32, kp);
        let mut best_sc_sum = 0.0f32;
        for k in 1..=m {
            let mut best = 0.0f32;
            for x in 0..kp {
                let p = hmm
                    .mat
                    .get(k)
                    .and_then(|r| r.get(x))
                    .copied()
                    .unwrap_or(0.0);
                let q = bg.f.get(x).copied().unwrap_or(0.0);
                let v = if p > 0.0 && q > 0.0 {
                    ((p as f64) / (q as f64)).ln() as f32
                } else {
                    -1.0e9
                };
                scores.set(k as i32, x, v);
                if v > best {
                    best = v;
                }
            }
            best_sc_sum += best;
        }

        let best_sc_avg = ((best_sc_sum as f64 / (m as f64).sqrt()) as f32).max(5.0);
        let ratio = (best_sc_avg as f64 / 7.0).min(1.0) as f32;
        let sc_thresh_fm = fm_bits_to_nats(config.score_threshold_bits) * ratio;
        let fm_config = fm_ssv::FmSsvConfig {
            max_depth: config.max_depth,
            drop_max_len: config.drop_max_len,
            drop_lim: fm_bits_to_nats(config.drop_lim_bits),
            consec_pos_req: config.consec_pos_req,
            consensus_match_req: config.consensus_match_req,
            score_density_req: fm_bits_to_nats(config.score_density_bits),
            ssv_length: config.ssv_length,
        };

        let sc_thresh_bits = {
            let ml = max_length.max(1) as f32;
            let tloop_total = (ml / (ml + 3.0)).ln() * ml;
            let tmove = (3.0 / (ml + 3.0)).ln();
            let tbmk = (2.0 / (m as f32 * (m as f32 + 1.0))).ln();
            let tec = (1.0f32 / 2.0).ln();
            let mut bg_ml = bg.clone();
            bg_ml.set_length(ml as usize);
            let nullsc = bg_ml.null_one(ml as usize);
            let mmu = hmm.evparam[p7hmm::P7_MMU] as f64;
            let mlambda = hmm.evparam[p7hmm::P7_MLAMBDA] as f64;
            let inv_p = crate::stats::gumbel::invsurv(f1, mmu, mlambda) as f32;
            let sc_thresh_nats = inv_p * ln2 + nullsc - (tmove + tloop_total + tmove + tbmk + tec);
            sc_thresh_nats / ln2
        };

        Self {
            lookahead: fm_ssv::OptExt::build(&scores),
            scores,
            alphabet: fm_ssv::FmAlphabet::dna(),
            config: fm_config,
            seed_threshold_nats: sc_thresh_fm,
            window_threshold_nats: sc_thresh_bits * ln2,
        }
    }
}

fn fm_consensus_codes(hmm: &Hmm, alphabet: &Alphabet) -> Vec<usize> {
    let inferred;
    let consensus = if let Some(consensus) = hmm.consensus.as_deref() {
        consensus.get(1..).unwrap_or_default()
    } else {
        inferred = nhmmer_consensus_bytes(hmm);
        &inferred
    };
    let mut codes = Vec::with_capacity(hmm.m + 1);
    codes.push(0); // Model positions are 1-based.
    for node in 0..hmm.m {
        let code = consensus
            .get(node)
            .and_then(|&ch| alphabet.inmap.get(ch as usize))
            .copied()
            .unwrap_or(crate::alphabet::DSQ_ILLEGAL);
        codes.push(code as usize);
    }
    codes
}

fn fm_ssv_collect_block_windows(
    (forward, reverse): FmBlock<'_>,
    db: &NhmmerTargetDb,
    scoring: &PreparedFmScoring,
    consensus: &[usize],
    strands: [bool; 2],
) -> [FmScoredWindows; 2] {
    use crate::simd::fm_ssv;
    let mut out = [Vec::new(), Vec::new()];
    if strands == [false, false] {
        return out;
    }
    let diags = fm_ssv::fm_get_seeds_with_lookahead(
        &forward.fm,
        &reverse.fm,
        &scoring.alphabet,
        &scoring.scores,
        &scoring.lookahead,
        consensus,
        scoring.seed_threshold_nats,
        &scoring.config,
        !strands[1],
        !strands[0],
    );
    let records = [forward, reverse];
    let fm_n = forward.fm.bwt_len() as i64;
    let mut dsq = Vec::new();
    for mut diag in diags {
        if diag.length <= 0 || diag.k < 1 {
            continue;
        }
        let strand = usize::from(diag.complementarity == fm_ssv::Complementarity::Complement);
        let record = records[strand];
        if !fm_extend_seed(
            &mut diag,
            record,
            &db.fm_ambiguities,
            &scoring.scores,
            &scoring.config,
            fm_n,
            &mut dsq,
        ) {
            continue;
        }
        if diag.length <= 0
            || diag
                .score
                .partial_cmp(&scoring.window_threshold_nats)
                .is_none_or(|order| order.is_lt())
        {
            continue;
        }
        let model_end = (diag.k + diag.length - 1) as usize;
        if model_end == 0 || model_end > scoring.scores.m as usize || diag.n < 0 {
            continue;
        }
        if let Some(window) = fm_window_from_diag_any_segment(record, &db.fm_sequence_meta, &diag) {
            out[strand].push(window);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_ssv_augment_windows(
    fmf: &FmIndex,
    fmb: &FmIndex,
    record: &NhmmerFmIndexRecord,
    ambiguities: &[(usize, usize)],
    seq_meta: &[NhmmerFmSequenceMeta],
    seq_idx: usize,
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
    config: NhmmerFmSeedConfig,
    is_complement: bool,
    max_length: i32,
    f1: f64,
    desired_len: usize,
    windows: &mut Vec<NhmmerScoredCandidateWindow>,
) -> bool {
    use crate::simd::fm_ssv;
    let m = hmm.m;
    if m == 0 {
        return false;
    }
    let Some(current_seq_meta) = seq_meta.get(seq_idx) else {
        return false;
    };
    let kp = 4usize; // ACGT
    let ln2 = std::f32::consts::LN_2;

    // ssv_scores_f in NATS: ln(mat[k][x] / bg[x]), per model node k and base x.
    let mut scores = fm_ssv::SsvScores::new(m as i32, kp);
    let mut best_sc_sum = 0.0f32;
    for k in 1..=m {
        let mut best = 0.0f32;
        for x in 0..kp {
            let p = hmm
                .mat
                .get(k)
                .and_then(|r| r.get(x))
                .copied()
                .unwrap_or(0.0);
            let q = bg.f.get(x).copied().unwrap_or(0.0);
            let v = if p > 0.0 && q > 0.0 {
                ((p as f64) / (q as f64)).ln() as f32
            } else {
                -1.0e9
            };
            scores.set(k as i32, x, v);
            if v > best {
                best = v;
            }
        }
        best_sc_sum += best;
    }

    // Consensus codes (0..3) from the model's consensus residues.
    let cons_bytes = nhmmer_consensus_bytes(hmm);
    let mut consensus = vec![0usize; m + 1];
    for (i, &b) in cons_bytes.iter().enumerate().take(m) {
        consensus[i + 1] = match b {
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => 0,
        };
    }

    // sc_thresh_ratio (C nhmmer.c:996-1007): best_sc_avg = sum(max match score)/
    // sqrt(M) in nats, floored at 5; ratio = min(best_sc_avg/7, 1). Then
    // sc_threshFM = user scthreshFM (bits) * ratio, in nats.
    let best_sc_avg = ((best_sc_sum as f64 / (m as f64).sqrt()) as f32).max(5.0);
    let ratio = (best_sc_avg as f64 / 7.0).min(1.0) as f32;
    let sc_thresh_fm = fm_bits_to_nats(config.score_threshold_bits) * ratio;

    let fm_config = fm_ssv::FmSsvConfig {
        max_depth: config.max_depth,
        drop_max_len: config.drop_max_len,
        drop_lim: fm_bits_to_nats(config.drop_lim_bits),
        consec_pos_req: config.consec_pos_req,
        consensus_match_req: config.consensus_match_req,
        score_density_req: fm_bits_to_nats(config.score_density_bits),
        ssv_length: config.ssv_length,
    };

    // C `p7_SSVFM_longlarget` window threshold `sc_thresh`: the score an
    // *extended* SSV diagonal must reach to become a window. In nats:
    //   invP = gumbel_invsurv(F1, MMU, MLAMBDA)
    //   sc_thresh = invP*ln2 + nullsc - (tmove + tloop_total + tmove + tbmk + tec)
    // with the length model reconfigured to max_length (nu = 2.0). We compare it
    // against `fm_extend_seed_diagonal`'s bit score, so convert to bits.
    let sc_thresh_bits = {
        let ml = max_length.max(1) as f32;
        let tloop_total = (ml / (ml + 3.0)).ln() * ml;
        let tmove = (3.0 / (ml + 3.0)).ln();
        let tbmk = (2.0 / (m as f32 * (m as f32 + 1.0))).ln();
        let tec = (1.0f32 / 2.0).ln(); // nu = 2.0
        let mut bg_ml = bg.clone();
        bg_ml.set_length(ml as usize);
        let nullsc = bg_ml.null_one(ml as usize);
        // evparam[0]=P7_MMU, evparam[1]=P7_MLAMBDA.
        let mmu = hmm.evparam[p7hmm::P7_MMU] as f64;
        let mlambda = hmm.evparam[p7hmm::P7_MLAMBDA] as f64;
        let inv_p = crate::stats::gumbel::invsurv(f1, mmu, mlambda) as f32;
        let sc_thresh_nats = inv_p * ln2 + nullsc - (tmove + tloop_total + tmove + tbmk + tec);
        sc_thresh_nats / ln2
    };

    let want = if is_complement {
        fm_ssv::Complementarity::Complement
    } else {
        fm_ssv::Complementarity::NoComplement
    };
    let alph = fm_ssv::FmAlphabet::dna();
    let mut ssv_windows: Vec<NhmmerScoredCandidateWindow> = Vec::new();
    let diags = fm_ssv::fm_get_seeds(
        fmf,
        fmb,
        &alph,
        &scores,
        &consensus,
        sc_thresh_fm,
        &fm_config,
        /* top_only (Watson / NoComplement) */ !is_complement,
        /* bottom_only (Crick / Complement) */ is_complement,
    );

    let c_faithful = record.has_text();
    let text_len = record.text_len as i64;
    // C's FM_DATA.N is the BWT length, including the terminal symbol. Rust
    // `FmIndex::n` stores only the biological text length, so use the serialized
    // BWT length for faithful FM_extendSeed coordinates.
    let fm_n = record.fm.bwt_len() as i64;
    let mut dsq = Vec::new();
    for mut diag in diags {
        if diag.complementarity != want || diag.length <= 0 {
            continue;
        }
        if diag.k < 1 {
            continue;
        }

        if c_faithful {
            // Faithful C `FM_extendSeed`: extract the diagonal range through
            // `fm_convertRange2DSQ`, extend it with the SSV score table, then
            // window from the extended coordinates.
            if !fm_extend_seed(
                &mut diag,
                record,
                ambiguities,
                &scores,
                &fm_config,
                fm_n,
                &mut dsq,
            ) {
                continue;
            }
            // `scores`/`diag.score` are in NATS; `sc_thresh_bits` is in BITS.
            // C compares the extended diagonal's score against `sc_thresh`
            // (nats), so convert the threshold to nats here. Store the window's
            // score in bits to match the seed-then-rescore path.
            if diag.length <= 0 || diag.score < sc_thresh_bits * ln2 {
                continue;
            }
            let model_end = (diag.k + diag.length - 1) as usize;
            if model_end == 0 || model_end > hmm.m {
                continue;
            }
            if diag.n < 0 {
                continue;
            }
            fm_push_extended_diag_window(
                &mut ssv_windows,
                ambiguities,
                seq_meta,
                seq_idx,
                seq,
                record,
                is_complement,
                diag.length as usize,
                model_end,
                diag.n as usize,
                diag.score / ln2,
            );
        } else {
            // Fallback (multi-segment / coordinate frame we don't reconstruct
            // here): the original seed-then-rescore window construction.
            let model_end = (diag.k + diag.length - 1) as usize;
            if model_end == 0 || model_end > hmm.m {
                continue;
            }
            let fm_pos = text_len - diag.n - diag.length as i64;
            if fm_pos < 0 {
                continue;
            }
            let synthetic = NhmmerConsensusSeed {
                bases: vec![0u8; diag.length as usize],
                model_end,
            };
            fm_push_seed_window(
                &mut ssv_windows,
                ambiguities,
                current_seq_meta,
                seq,
                record,
                hmm,
                bg,
                is_complement,
                &synthetic,
                fm_pos as usize,
                desired_len,
            );
        }
    }

    // C filters extended diagonals by `sc_thresh` before windowing. The
    // seed-then-rescore path's lenient `>0` gate (already applied inside
    // `fm_push_seed_window`) is not enough for the exhaustive kernel's extra
    // seeds, so apply the Gumbel-derived bit threshold here.
    ssv_windows.retain(|w| w.score_bits >= sc_thresh_bits);
    windows.extend(ssv_windows);
    c_faithful
}

pub(crate) struct NhmmerFmSeedQuery<'a> {
    pub(crate) fm_bases: Vec<u8>,
    pub(crate) seed: &'a NhmmerConsensusSeed,
    pub(crate) score_bits: f32,
}

pub(crate) fn fm_seed_queries_for_record<'a>(
    seeds: &'a [NhmmerConsensusSeed],
    record: &NhmmerFmIndexRecord,
    seq_len: usize,
    is_complement: bool,
    hmm: &Hmm,
    bg: &Bg,
) -> Vec<NhmmerFmSeedQuery<'a>> {
    let mut queries = Vec::with_capacity(seeds.len());
    for seed in seeds {
        if seed.bases.len() > record.text_len || seed.bases.len() > seq_len {
            continue;
        }
        let fm_bases = if is_complement {
            reverse_complement_dna_seed(&seed.bases)
        } else {
            let mut reversed_seed = seed.bases.clone();
            reversed_seed.reverse();
            reversed_seed
        };
        queries.push(NhmmerFmSeedQuery {
            fm_bases,
            seed,
            score_bits: fm_seed_model_lod_bits(hmm, bg, seed),
        });
    }
    queries
}

pub(crate) fn fm_locate_seed_queries<'a>(
    fm: &FmIndex,
    queries: &'a [NhmmerFmSeedQuery<'a>],
    limit: usize,
) -> Vec<(&'a NhmmerConsensusSeed, usize)> {
    if limit == 0 {
        return Vec::new();
    }
    let mut indexed_queries: Vec<usize> = (0..queries.len()).collect();
    indexed_queries.sort_by(|&a, &b| {
        queries[a]
            .fm_bases
            .iter()
            .rev()
            .cmp(queries[b].fm_bases.iter().rev())
            .then_with(|| queries[a].fm_bases.cmp(&queries[b].fm_bases))
    });

    let mut located = Vec::new();
    fm_locate_seed_queries_recurse(
        fm,
        queries,
        &indexed_queries,
        0,
        fm.root_interval(),
        &mut located,
        limit,
    );
    located
}

pub(crate) fn fm_locate_seed_queries_recurse<'a>(
    fm: &FmIndex,
    queries: &'a [NhmmerFmSeedQuery<'a>],
    query_ids: &[usize],
    depth: usize,
    interval: FmInterval,
    located: &mut Vec<(&'a NhmmerConsensusSeed, usize)>,
    limit: usize,
) {
    if located.len() >= limit {
        return;
    }
    let mut child_groups = Vec::new();
    let mut child_start = 0usize;
    while child_start < query_ids.len() {
        let query = &queries[query_ids[child_start]];
        if depth == query.fm_bases.len() {
            let mut terminal_end = child_start + 1;
            while terminal_end < query_ids.len()
                && depth == queries[query_ids[terminal_end]].fm_bases.len()
            {
                terminal_end += 1;
            }
            let mut terminals: Vec<usize> = query_ids[child_start..terminal_end].to_vec();
            terminals.sort_by(|&a, &b| {
                queries[b]
                    .score_bits
                    .total_cmp(&queries[a].score_bits)
                    .then_with(|| queries[a].seed.model_end.cmp(&queries[b].seed.model_end))
                    .then_with(|| queries[a].seed.bases.cmp(&queries[b].seed.bases))
            });
            let positions = fm.locate_interval_limited(interval, limit - located.len());
            for query_id in terminals {
                let terminal_query = &queries[query_id];
                for &fm_pos in &positions {
                    located.push((terminal_query.seed, fm_pos));
                    if located.len() >= limit {
                        return;
                    }
                }
            }
            child_start = terminal_end;
            continue;
        }

        let ch = query.fm_bases[query.fm_bases.len() - 1 - depth];
        let mut child_end = child_start + 1;
        while child_end < query_ids.len() {
            let child_query = &queries[query_ids[child_end]];
            if depth == child_query.fm_bases.len()
                || child_query.fm_bases[child_query.fm_bases.len() - 1 - depth] != ch
            {
                break;
            }
            child_end += 1;
        }

        let max_score = query_ids[child_start..child_end]
            .iter()
            .map(|&query_id| queries[query_id].score_bits)
            .fold(f32::NEG_INFINITY, f32::max);
        child_groups.push((child_start, child_end, ch, max_score));
        child_start = child_end;
    }

    child_groups.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    for (child_start, child_end, ch, _) in child_groups {
        if let Some(child_interval) = fm.prepend_interval(interval, ch) {
            fm_locate_seed_queries_recurse(
                fm,
                queries,
                &query_ids[child_start..child_end],
                depth + 1,
                child_interval,
                located,
                limit,
            );
        }
        if located.len() >= limit {
            return;
        }
    }
}

pub(crate) fn fm_extend_seed_diagonal(
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
    seed: &NhmmerConsensusSeed,
    seq_seed_start0: usize,
    ssv_length: usize,
) -> (usize, usize, usize, f32) {
    let seed_len = seed.bases.len();
    let seed_model_start = seed.model_end.saturating_sub(seed_len).saturating_add(1);
    if seed_len == 0 || seed_model_start == 0 || seed.model_end > hmm.m {
        return (seq_seed_start0, seed_len, seed.model_end.min(hmm.m), 0.0);
    }

    let extend = 10usize.max(ssv_length.saturating_sub(seed_len));
    // NOTE: this is the seed-then-rescore approximation's extension window, NOT a
    // 1:1 port of C `FM_extendSeed`; the downstream window extension + MSV
    // rescore recompute final coordinates. Adding C's `model_start = k-extend+1`
    // "+ 1" here was tried and is observably neutral on the current fixtures, so
    // the simpler long-standing no-`+1` form is kept.
    let mut model_start = seed_model_start.saturating_sub(extend).max(1);
    let mut model_end = (seed_model_start + seed_len + extend - 1).min(hmm.m);
    let mut target_start = seq_seed_start0 as isize - (seed_model_start - model_start) as isize;
    let mut target_end = seq_seed_start0 as isize + (model_end - seed_model_start) as isize;

    if target_start < 0 {
        let shift = (-target_start) as usize;
        model_start = model_start.saturating_add(shift);
        target_start = 0;
    }
    let last_target = seq.n.saturating_sub(1) as isize;
    if target_end > last_target {
        let shift = (target_end - last_target) as usize;
        model_end = model_end.saturating_sub(shift);
        target_end = last_target;
    }
    if seq.n == 0 || model_start > model_end || target_start > target_end {
        return (seq_seed_start0, seed_len, seed.model_end, 0.0);
    }

    let mut score = 0.0_f32;
    let mut best_score = 0.0_f32;
    let mut hit_start = 0usize;
    let mut best_start = 0usize;
    let mut best_end = 0usize;
    let scan_len = (model_end - model_start + 1).min((target_end - target_start + 1) as usize);
    for offset in 0..scan_len {
        let model_pos = model_start + offset;
        let seq_pos = target_start as usize + offset + 1;
        let Some(delta) = fm_match_lod_bits(seq, hmm, bg, model_pos, seq_pos) else {
            score = 0.0;
            hit_start = offset + 1;
            continue;
        };
        score += delta;
        if score < 0.0 {
            score = 0.0;
            hit_start = offset + 1;
        } else if score > best_score {
            best_score = score;
            best_start = hit_start;
            best_end = offset;
        }
    }

    if best_score <= 0.0 {
        return (seq_seed_start0, seed_len, seed.model_end, best_score);
    }

    let window_start0 = target_start as usize + best_start;
    let window_len = best_end - best_start + 1;
    let model_end = model_start + best_end;
    (window_start0, window_len, model_end, best_score)
}

pub(crate) fn fm_diagonal_lod_bits(
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
    model_start: usize,
    seq_start0: usize,
    len: usize,
) -> f32 {
    let mut score = 0.0_f32;
    for offset in 0..len {
        let Some(delta) =
            fm_match_lod_bits(seq, hmm, bg, model_start + offset, seq_start0 + 1 + offset)
        else {
            break;
        };
        score += delta;
    }
    score
}

pub(crate) fn fm_seed_model_lod_bits(hmm: &Hmm, bg: &Bg, seed: &NhmmerConsensusSeed) -> f32 {
    let seed_len = seed.bases.len();
    let seed_model_start = seed.model_end.saturating_sub(seed_len).saturating_add(1);
    if seed_len == 0 || seed_model_start == 0 || seed.model_end > hmm.m {
        return 0.0;
    }

    // Seeds come from a nucleotide model; no alphabet scores nothing.
    let Ok(abc) = Alphabet::new(hmm.abc_type) else {
        return 0.0;
    };
    let mut score = 0.0_f32;
    for (offset, &base) in seed.bases.iter().enumerate() {
        let Some(x) = abc.inmap.get(base as usize).copied() else {
            return score;
        };
        let x = x as usize;
        if x >= bg.f.len() {
            return score;
        }
        let model_pos = seed_model_start + offset;
        if model_pos == 0 || model_pos > hmm.m || x >= hmm.mat[model_pos].len() {
            return score;
        }
        let p = hmm.mat[model_pos][x];
        let q = bg.f[x];
        if p <= 0.0 || q <= 0.0 {
            return score;
        }
        score += ((p as f64) / (q as f64)).log2() as f32;
    }
    score
}

pub(crate) fn fm_match_lod_bits(
    seq: &Sequence,
    hmm: &Hmm,
    bg: &Bg,
    model_pos: usize,
    seq_pos: usize,
) -> Option<f32> {
    let x = *seq.dsq.get(seq_pos)? as usize;
    if model_pos == 0 || model_pos > hmm.m || x >= bg.f.len() || x >= hmm.mat[model_pos].len() {
        return None;
    }
    let p = hmm.mat[model_pos][x];
    let q = bg.f[x];
    (p > 0.0 && q > 0.0).then(|| ((p as f64) / (q as f64)).log2() as f32)
}

pub(crate) fn fm_seed_is_wholly_in_leading_overlap(
    record: &NhmmerFmIndexRecord,
    seed_end: usize,
) -> bool {
    record.overlap_bases > 0 && seed_end <= record.overlap_bases
}

/// C: fm_findOverlappingAmbiguityBlock (hmmer/src/fm_general.c).
/// Each block has disjoint, position-ordered ambiguity runs. Skip runs
/// ending before the first requested position, including on Crick.
fn fm_ambiguity_runs_from(runs: &[(usize, usize)], first: usize) -> &[(usize, usize)] {
    let start = runs.partition_point(|&(_, end)| end < first);
    &runs[start..]
}

pub(crate) fn fm_seed_overlaps_ambiguity(
    ambiguities: &[(usize, usize)],
    ambig_offset: usize,
    ambig_count: usize,
    seed_start: usize,
    seed_end: usize,
) -> bool {
    let Some(ambig_end) = ambig_offset.checked_add(ambig_count) else {
        return true;
    };
    let Some(runs) = ambiguities.get(ambig_offset..ambig_end) else {
        return true;
    };
    fm_ambiguity_runs_from(runs, seed_start)
        .first()
        .is_some_and(|&(lower, _)| lower < seed_end)
}

pub(crate) fn reverse_complement_dna_seed(seed: &[u8]) -> Vec<u8> {
    seed.iter()
        .rev()
        .map(|&ch| match ch {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' | b'U' => b'A',
            _ => ch,
        })
        .collect()
}

pub(crate) fn complement_dna_base(ch: u8) -> u8 {
    match ch {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' | b'U' => b'A',
        _ => ch,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NhmmerConsensusSeed {
    pub(crate) bases: Vec<u8>,
    pub(crate) model_end: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct NhmmerFmScoreState {
    pub(crate) score_bits: f32,
    pub(crate) max_score_bits: f32,
    pub(crate) score_peak_len: usize,
    pub(crate) consec_pos: usize,
    pub(crate) max_consec_pos: usize,
    pub(crate) consec_consensus: usize,
}

impl NhmmerFmScoreState {
    pub(crate) fn new() -> Self {
        Self {
            score_bits: 0.0,
            max_score_bits: 0.0,
            score_peak_len: 0,
            consec_pos: 0,
            max_consec_pos: 0,
            consec_consensus: 0,
        }
    }

    pub(crate) fn extend(
        self,
        delta_bits: f32,
        depth: usize,
        consensus_codes: &[Option<usize>],
        node: usize,
        code: usize,
        config: NhmmerFmSeedConfig,
    ) -> Self {
        let score_bits = self.score_bits + delta_bits;
        let consec_pos = if delta_bits > 0.0 {
            self.consec_pos + 1
        } else {
            0
        };
        let consec_consensus =
            nhmmer_next_consec_consensus(consensus_codes, node, code, self.consec_consensus);
        let (max_score_bits, score_peak_len) = if score_bits > self.max_score_bits {
            (score_bits, depth)
        } else if score_bits >= self.max_score_bits - config.drop_lim_bits as f32 {
            (self.max_score_bits, depth)
        } else {
            (self.max_score_bits, self.score_peak_len)
        };
        Self {
            score_bits,
            max_score_bits,
            score_peak_len,
            consec_pos,
            max_consec_pos: self.max_consec_pos.max(consec_pos),
            consec_consensus,
        }
    }

    pub(crate) fn reaches_seed(self, config: NhmmerFmSeedConfig) -> bool {
        self.score_bits >= config.score_threshold_bits as f32
            || (config.consensus_match_req > 0
                && self.consec_consensus == config.consensus_match_req)
    }

    pub(crate) fn can_reach_consensus_seed(
        self,
        remaining_including_next: usize,
        config: NhmmerFmSeedConfig,
    ) -> bool {
        config.consensus_match_req > 0
            && self.consec_consensus + remaining_including_next >= config.consensus_match_req
    }

    pub(crate) fn should_prune_below_threshold(
        self,
        depth: usize,
        max_len: usize,
        config: NhmmerFmSeedConfig,
    ) -> bool {
        self.score_bits <= 0.0
            || depth == max_len
            || (config.drop_max_len > 0 && depth == self.score_peak_len + config.drop_max_len)
            || (self.score_bits < config.score_threshold_bits as f32
                && depth > 4
                && depth > self.consec_consensus
                && self.score_bits / (depth as f32) < config.score_density_bits as f32)
            || (config.consec_pos_req > 0
                && self.max_consec_pos < config.consec_pos_req
                && config.consec_pos_req.saturating_sub(self.consec_pos)
                    == max_len.saturating_sub(depth).saturating_add(1))
    }
}

pub(crate) fn nhmmer_seed_strings_with_config(
    hmm: &Hmm,
    bg: &Bg,
    config: NhmmerFmSeedConfig,
) -> Vec<NhmmerConsensusSeed> {
    let consensus = nhmmer_consensus_bytes(hmm);
    let seed_len = consensus.len().min(config.max_depth).max(1);
    let mut seeds = Vec::new();
    nhmmer_push_consensus_seeds(&consensus, seed_len, &mut seeds);

    // C's FM trie also accepts a seed when it accumulates
    // `--seed_consens_match` consecutive consensus matches (default 10), even
    // before the short diagonal reaches the score threshold. Add that concrete
    // seed tier so FM-index targets do not fall back solely because no exact
    // max-depth consensus seed occurs in the target.
    if config.consensus_match_req > 0 && seed_len > config.consensus_match_req {
        nhmmer_push_consensus_seeds(&consensus, config.consensus_match_req, &mut seeds);
    }
    nhmmer_push_score_threshold_seeds(hmm, bg, &mut seeds, config);
    seeds
}

pub(crate) fn nhmmer_push_consensus_seeds(
    consensus: &[u8],
    seed_len: usize,
    seeds: &mut Vec<NhmmerConsensusSeed>,
) {
    if seed_len == 0 {
        return;
    }
    for (start0, window) in consensus.windows(seed_len).enumerate() {
        if !window
            .iter()
            .all(|&ch| matches!(ch, b'A' | b'C' | b'G' | b'T'))
        {
            continue;
        }
        let model_end = start0 + seed_len;
        if !seeds
            .iter()
            .any(|seed| seed.model_end == model_end && seed.bases == window)
        {
            seeds.push(NhmmerConsensusSeed {
                bases: window.to_vec(),
                model_end,
            });
            if seeds.len() >= 64 {
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_locate_model_consensus_seeds(
    fm: &FmIndex,
    hmm: &Hmm,
    bg: &Bg,
    is_complement: bool,
    text_len: usize,
    seq_len: usize,
    limit: usize,
    config: NhmmerFmSeedConfig,
) -> Vec<(NhmmerConsensusSeed, usize)> {
    let consensus = nhmmer_consensus_bytes(hmm);
    if consensus.is_empty() || text_len == 0 || seq_len == 0 || limit == 0 {
        return Vec::new();
    }

    let full_seed_len = consensus
        .len()
        .min(config.max_depth)
        .min(text_len)
        .min(seq_len);
    let short_seed_len = if config.consensus_match_req > 0 {
        config
            .consensus_match_req
            .min(consensus.len())
            .min(text_len)
            .min(seq_len)
    } else {
        full_seed_len
    };
    if full_seed_len == 0 {
        return Vec::new();
    }

    let mut located = Vec::new();
    let mut starts: Vec<(usize, f32)> = (0..consensus.len())
        .map(|start0| {
            let seed_len = full_seed_len.min(consensus.len() - start0);
            (
                start0,
                fm_consensus_seed_model_lod_bits(&consensus, start0, seed_len, hmm, bg),
            )
        })
        .collect();
    starts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (start0, _) in starts {
        if located.len() >= limit {
            break;
        }
        let remaining = consensus.len() - start0;
        let max_len = full_seed_len.min(remaining);
        if max_len == 0 {
            continue;
        }
        fm_model_consensus_seed_dfs(
            fm,
            &consensus,
            start0,
            max_len,
            full_seed_len,
            short_seed_len,
            fm.root_interval(),
            is_complement,
            &mut Vec::with_capacity(max_len),
            &mut located,
            limit,
        );
    }
    located
}

pub(crate) fn fm_consensus_seed_model_lod_bits(
    consensus: &[u8],
    start0: usize,
    len: usize,
    hmm: &Hmm,
    bg: &Bg,
) -> f32 {
    let Some(seed_end) = start0.checked_add(len) else {
        return f32::NEG_INFINITY;
    };
    if seed_end > consensus.len() || seed_end > hmm.m {
        return f32::NEG_INFINITY;
    }
    let seed = NhmmerConsensusSeed {
        bases: consensus[start0..seed_end].to_vec(),
        model_end: seed_end,
    };
    fm_seed_model_lod_bits(hmm, bg, &seed)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_model_consensus_seed_dfs(
    fm: &FmIndex,
    consensus: &[u8],
    start0: usize,
    max_len: usize,
    full_seed_len: usize,
    short_seed_len: usize,
    interval: FmInterval,
    is_complement: bool,
    current: &mut Vec<u8>,
    located: &mut Vec<(NhmmerConsensusSeed, usize)>,
    limit: usize,
) {
    if current.len() == max_len || located.len() >= limit {
        return;
    }

    let node0 = start0 + current.len();
    let ch = consensus[node0];
    if !matches!(ch, b'A' | b'C' | b'G' | b'T') {
        return;
    }
    let fm_ch = if is_complement {
        complement_dna_base(ch)
    } else {
        ch
    };
    let Some(child_interval) = fm.prepend_interval(interval, fm_ch) else {
        return;
    };

    current.push(ch);
    let len = current.len();
    if len == full_seed_len || (full_seed_len > short_seed_len && len == short_seed_len) {
        let seed = NhmmerConsensusSeed {
            bases: current.clone(),
            model_end: start0 + len,
        };
        for fm_pos in fm.locate_interval_limited(child_interval, limit - located.len()) {
            located.push((seed.clone(), fm_pos));
            if located.len() >= limit {
                current.pop();
                return;
            }
        }
    }

    fm_model_consensus_seed_dfs(
        fm,
        consensus,
        start0,
        max_len,
        full_seed_len,
        short_seed_len,
        child_interval,
        is_complement,
        current,
        located,
        limit,
    );
    current.pop();
}

pub(crate) fn nhmmer_push_score_threshold_seeds(
    hmm: &Hmm,
    bg: &Bg,
    seeds: &mut Vec<NhmmerConsensusSeed>,
    config: NhmmerFmSeedConfig,
) {
    let Some((abc, max_depth, lod_bits, best_suffix, best_prefix, consensus_codes)) =
        nhmmer_fm_lod_tables(hmm, bg, config)
    else {
        return;
    };

    let before = seeds.len();
    let seed_limit = before + NHMMER_FM_SCORE_SEED_LIMIT;
    let mut starts: Vec<(bool, usize, f32)> = (1..=hmm.m)
        .filter_map(|start| {
            let max_len = max_depth.min(hmm.m - start + 1);
            (max_len > 0).then_some((false, start, best_suffix[start][max_len]))
        })
        .collect();
    starts.extend((1..=hmm.m).filter_map(|end| {
        let max_len = max_depth.min(end);
        (max_len > 0).then_some((true, end, best_prefix[end][max_len]))
    }));
    starts.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    for (reverse, anchor, _) in starts {
        if seeds.len() >= before + NHMMER_FM_SCORE_SEED_LIMIT {
            break;
        }
        if reverse {
            let max_len = max_depth.min(anchor);
            let mut current_rev = Vec::with_capacity(max_len);
            nhmmer_score_seed_reverse_dfs(
                anchor,
                anchor,
                max_len,
                &mut current_rev,
                &lod_bits,
                &best_prefix,
                &consensus_codes,
                &abc,
                seeds,
                seed_limit,
                NhmmerFmScoreState::new(),
                config,
            );
        } else {
            let max_len = max_depth.min(hmm.m - anchor + 1);
            let mut current = Vec::with_capacity(max_len);
            nhmmer_score_seed_dfs(
                anchor,
                anchor,
                max_len,
                &mut current,
                &lod_bits,
                &best_suffix,
                &consensus_codes,
                &abc,
                seeds,
                seed_limit,
                NhmmerFmScoreState::new(),
                config,
            );
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn nhmmer_fm_lod_tables(
    hmm: &Hmm,
    bg: &Bg,
    config: NhmmerFmSeedConfig,
) -> Option<(
    Alphabet,
    usize,
    Vec<[f32; 4]>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Option<usize>>,
)> {
    if hmm.m == 0 {
        return None;
    }
    let abc = match hmm.abc_type {
        AlphabetType::Dna => Alphabet::dna(),
        AlphabetType::Rna => Alphabet::rna(),
        _ => return None,
    };
    let max_depth = hmm.m.min(config.max_depth);
    if max_depth == 0 {
        return None;
    }

    let mut lod_bits = vec![[f32::NEG_INFINITY; 4]; hmm.m + 1];
    let mut best_suffix = vec![vec![0.0_f32; max_depth + 1]; hmm.m + 2];
    let mut best_prefix = vec![vec![0.0_f32; max_depth + 1]; hmm.m + 1];
    for (node, lod_row) in lod_bits.iter_mut().enumerate().take(hmm.m + 1).skip(1) {
        for (x, lod_cell) in lod_row.iter_mut().enumerate().take(abc.k.min(4)) {
            if hmm.mat[node][x] > 0.0 && bg.f[x] > 0.0 {
                *lod_cell = ((hmm.mat[node][x] as f64) / (bg.f[x] as f64)).log2() as f32;
            }
        }
    }
    for node in (1..=hmm.m).rev() {
        let best_here = lod_bits[node]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(0.0);
        for len in 1..=max_depth {
            best_suffix[node][len] = best_here + best_suffix[node + 1][len - 1];
        }
    }
    for node in 1..=hmm.m {
        let best_here = lod_bits[node]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(0.0);
        for len in 1..=max_depth {
            best_prefix[node][len] = best_here + best_prefix[node - 1][len - 1];
        }
    }

    let consensus_codes = nhmmer_fm_consensus_codes(hmm, &abc);

    Some((
        abc,
        max_depth,
        lod_bits,
        best_suffix,
        best_prefix,
        consensus_codes,
    ))
}

#[cfg(test)]
pub(crate) fn fm_locate_model_score_seeds(
    fm: &FmIndex,
    hmm: &Hmm,
    bg: &Bg,
    is_complement: bool,
    text_len: usize,
    seq_len: usize,
    limit: usize,
) -> Vec<(NhmmerConsensusSeed, usize)> {
    fm_locate_model_score_seeds_with_start_limit(
        fm,
        hmm,
        bg,
        is_complement,
        text_len,
        seq_len,
        limit,
        usize::MAX,
        NhmmerFmSeedConfig::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_locate_model_score_seeds_with_start_limit(
    fm: &FmIndex,
    hmm: &Hmm,
    bg: &Bg,
    is_complement: bool,
    text_len: usize,
    seq_len: usize,
    limit: usize,
    start_limit: usize,
    config: NhmmerFmSeedConfig,
) -> Vec<(NhmmerConsensusSeed, usize)> {
    let Some((abc, max_depth, lod_bits, best_suffix, best_prefix, consensus_codes)) =
        nhmmer_fm_lod_tables(hmm, bg, config)
    else {
        return Vec::new();
    };
    if text_len == 0 || seq_len == 0 || limit == 0 {
        return Vec::new();
    }

    let mut located = Vec::new();
    let mut starts: Vec<(bool, usize, f32)> = (1..=hmm.m)
        .filter_map(|start| {
            let max_len = max_depth.min(hmm.m - start + 1).min(text_len).min(seq_len);
            (max_len > 0).then_some((false, start, best_suffix[start][max_len]))
        })
        .collect();
    starts.extend((1..=hmm.m).filter_map(|end| {
        let max_len = max_depth.min(end).min(text_len).min(seq_len);
        (max_len > 0).then_some((true, end, best_prefix[end][max_len]))
    }));
    starts.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    starts.truncate(start_limit);
    for (reverse, anchor, _) in starts {
        if located.len() >= limit {
            break;
        }
        if reverse {
            let max_len = max_depth.min(anchor).min(text_len).min(seq_len);
            let mut current_rev = Vec::with_capacity(max_len);
            fm_model_score_seed_reverse_dfs(
                fm,
                anchor,
                anchor,
                max_len,
                is_complement,
                &mut current_rev,
                &lod_bits,
                &best_prefix,
                &consensus_codes,
                &abc,
                &mut located,
                limit,
                NhmmerFmScoreState::new(),
                config,
            );
        } else {
            let max_len = max_depth.min(hmm.m - anchor + 1).min(text_len).min(seq_len);
            let mut current = Vec::with_capacity(max_len);
            fm_model_score_seed_dfs(
                fm,
                anchor,
                anchor,
                max_len,
                fm.root_interval(),
                is_complement,
                &mut current,
                &lod_bits,
                &best_suffix,
                &consensus_codes,
                &abc,
                &mut located,
                limit,
                NhmmerFmScoreState::new(),
                config,
            );
        }
    }
    located
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_model_score_seed_dfs(
    fm: &FmIndex,
    start: usize,
    node: usize,
    max_len: usize,
    interval: FmInterval,
    is_complement: bool,
    current: &mut Vec<u8>,
    lod_bits: &[[f32; 4]],
    best_suffix: &[Vec<f32>],
    consensus_codes: &[Option<usize>],
    abc: &Alphabet,
    located: &mut Vec<(NhmmerConsensusSeed, usize)>,
    limit: usize,
    state: NhmmerFmScoreState,
    config: NhmmerFmSeedConfig,
) {
    if current.len() == max_len || located.len() >= limit {
        return;
    }

    let depth = current.len() + 1;
    let remaining_after = max_len - depth;
    if state.score_bits + best_suffix[node][remaining_after + 1]
        < config.score_threshold_bits as f32
        && !state.can_reach_consensus_seed(remaining_after + 1, config)
    {
        return;
    }

    let mut choices: Vec<(usize, f32)> = (0..abc.k.min(4))
        .filter_map(|x| {
            let sc = lod_bits[node][x];
            sc.is_finite().then_some((x, sc))
        })
        .collect();
    choices.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (x, delta) in choices {
        let next_state = state.extend(delta, depth, consensus_codes, node, x, config);
        if next_state.should_prune_below_threshold(depth, max_len, config)
            && !next_state.reaches_seed(config)
        {
            continue;
        }
        let tail_len = max_len - depth;
        if next_state.score_bits + best_suffix[node + 1][tail_len]
            < config.score_threshold_bits as f32
            && !next_state.can_reach_consensus_seed(tail_len, config)
        {
            continue;
        }

        let ch = match abc.sym[x].to_ascii_uppercase() {
            b'U' => b'T',
            ch => ch,
        };
        let fm_ch = if is_complement {
            complement_dna_base(ch)
        } else {
            ch
        };
        let Some(child_interval) = fm.prepend_interval(interval, fm_ch) else {
            continue;
        };

        current.push(ch);
        let len = current.len();
        if next_state.reaches_seed(config) {
            let seed = NhmmerConsensusSeed {
                bases: current.clone(),
                model_end: start + len - 1,
            };
            for fm_pos in fm.locate_interval_limited(child_interval, limit - located.len()) {
                located.push((seed.clone(), fm_pos));
                if located.len() >= limit {
                    current.pop();
                    return;
                }
            }
        }

        fm_model_score_seed_dfs(
            fm,
            start,
            node + 1,
            max_len,
            child_interval,
            is_complement,
            current,
            lod_bits,
            best_suffix,
            consensus_codes,
            abc,
            located,
            limit,
            next_state,
            config,
        );
        current.pop();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fm_model_score_seed_reverse_dfs(
    fm: &FmIndex,
    end: usize,
    node: usize,
    max_len: usize,
    is_complement: bool,
    current_rev: &mut Vec<u8>,
    lod_bits: &[[f32; 4]],
    best_prefix: &[Vec<f32>],
    consensus_codes: &[Option<usize>],
    abc: &Alphabet,
    located: &mut Vec<(NhmmerConsensusSeed, usize)>,
    limit: usize,
    state: NhmmerFmScoreState,
    config: NhmmerFmSeedConfig,
) {
    if current_rev.len() == max_len || located.len() >= limit || node == 0 {
        return;
    }

    let depth = current_rev.len() + 1;
    let remaining_after = max_len - depth;
    if state.score_bits + best_prefix[node][remaining_after + 1]
        < config.score_threshold_bits as f32
        && !state.can_reach_consensus_seed(remaining_after + 1, config)
    {
        return;
    }

    let mut choices: Vec<(usize, f32)> = (0..abc.k.min(4))
        .filter_map(|x| {
            let sc = lod_bits[node][x];
            sc.is_finite().then_some((x, sc))
        })
        .collect();
    choices.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (x, delta) in choices {
        let next_state = state.extend(delta, depth, consensus_codes, node, x, config);
        if next_state.should_prune_below_threshold(depth, max_len, config)
            && !next_state.reaches_seed(config)
        {
            continue;
        }
        let tail_len = max_len - depth;
        if next_state.score_bits + best_prefix[node - 1][tail_len]
            < config.score_threshold_bits as f32
            && !next_state.can_reach_consensus_seed(tail_len, config)
        {
            continue;
        }

        let ch = match abc.sym[x].to_ascii_uppercase() {
            b'U' => b'T',
            ch => ch,
        };
        current_rev.push(ch);
        let Some(child_interval) =
            fm_interval_for_reverse_model_prefix(fm, current_rev, is_complement)
        else {
            current_rev.pop();
            continue;
        };

        if next_state.reaches_seed(config) {
            let seed = NhmmerConsensusSeed {
                bases: current_rev.iter().rev().copied().collect(),
                model_end: end,
            };
            for fm_pos in fm.locate_interval_limited(child_interval, limit - located.len()) {
                located.push((seed.clone(), fm_pos));
                if located.len() >= limit {
                    current_rev.pop();
                    return;
                }
            }
        }

        fm_model_score_seed_reverse_dfs(
            fm,
            end,
            node - 1,
            max_len,
            is_complement,
            current_rev,
            lod_bits,
            best_prefix,
            consensus_codes,
            abc,
            located,
            limit,
            next_state,
            config,
        );
        current_rev.pop();
    }
}

#[cfg(test)]
pub(crate) fn fm_interval_for_model_seed(
    fm: &FmIndex,
    bases: &[u8],
    is_complement: bool,
) -> Option<FmInterval> {
    let mut interval = fm.root_interval();
    for &ch in bases {
        let fm_ch = if is_complement {
            complement_dna_base(ch)
        } else {
            ch
        };
        interval = fm.prepend_interval(interval, fm_ch)?;
    }
    Some(interval)
}

pub(crate) fn fm_interval_for_reverse_model_prefix(
    fm: &FmIndex,
    current_rev: &[u8],
    is_complement: bool,
) -> Option<FmInterval> {
    let mut interval = fm.root_interval();
    for &ch in current_rev.iter().rev() {
        let fm_ch = if is_complement {
            complement_dna_base(ch)
        } else {
            ch
        };
        interval = fm.prepend_interval(interval, fm_ch)?;
    }
    Some(interval)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn nhmmer_score_seed_dfs(
    start: usize,
    node: usize,
    max_len: usize,
    current: &mut Vec<u8>,
    lod_bits: &[[f32; 4]],
    best_suffix: &[Vec<f32>],
    consensus_codes: &[Option<usize>],
    abc: &Alphabet,
    seeds: &mut Vec<NhmmerConsensusSeed>,
    seed_limit: usize,
    state: NhmmerFmScoreState,
    config: NhmmerFmSeedConfig,
) {
    if current.len() == max_len || seeds.len() >= seed_limit {
        return;
    }

    let depth = current.len() + 1;
    let remaining_after = max_len - depth;
    if state.score_bits + best_suffix[node][remaining_after + 1]
        < config.score_threshold_bits as f32
        && !state.can_reach_consensus_seed(remaining_after + 1, config)
    {
        return;
    }

    let mut choices: Vec<(usize, f32)> = (0..abc.k.min(4))
        .filter_map(|x| {
            let sc = lod_bits[node][x];
            sc.is_finite().then_some((x, sc))
        })
        .collect();
    choices.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (x, delta) in choices {
        let next_state = state.extend(delta, depth, consensus_codes, node, x, config);
        if next_state.should_prune_below_threshold(depth, max_len, config)
            && !next_state.reaches_seed(config)
        {
            continue;
        }
        let tail_len = max_len - depth;
        if next_state.score_bits + best_suffix[node + 1][tail_len]
            < config.score_threshold_bits as f32
            && !next_state.can_reach_consensus_seed(tail_len, config)
        {
            continue;
        }

        let ch = match abc.sym[x].to_ascii_uppercase() {
            b'U' => b'T',
            ch => ch,
        };
        current.push(ch);

        let len = current.len();
        if next_state.reaches_seed(config) {
            let model_end = start + len - 1;
            let seed = NhmmerConsensusSeed {
                bases: current.clone(),
                model_end,
            };
            if nhmmer_push_unique_score_seed(seeds, seed, seed_limit) {
                current.pop();
                return;
            }
        }

        nhmmer_score_seed_dfs(
            start,
            node + 1,
            max_len,
            current,
            lod_bits,
            best_suffix,
            consensus_codes,
            abc,
            seeds,
            seed_limit,
            next_state,
            config,
        );
        current.pop();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn nhmmer_score_seed_reverse_dfs(
    end: usize,
    node: usize,
    max_len: usize,
    current_rev: &mut Vec<u8>,
    lod_bits: &[[f32; 4]],
    best_prefix: &[Vec<f32>],
    consensus_codes: &[Option<usize>],
    abc: &Alphabet,
    seeds: &mut Vec<NhmmerConsensusSeed>,
    seed_limit: usize,
    state: NhmmerFmScoreState,
    config: NhmmerFmSeedConfig,
) {
    if current_rev.len() == max_len || seeds.len() >= seed_limit || node == 0 {
        return;
    }

    let depth = current_rev.len() + 1;
    let remaining_after = max_len - depth;
    if state.score_bits + best_prefix[node][remaining_after + 1]
        < config.score_threshold_bits as f32
        && !state.can_reach_consensus_seed(remaining_after + 1, config)
    {
        return;
    }

    let mut choices: Vec<(usize, f32)> = (0..abc.k.min(4))
        .filter_map(|x| {
            let sc = lod_bits[node][x];
            sc.is_finite().then_some((x, sc))
        })
        .collect();
    choices.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (x, delta) in choices {
        let next_state = state.extend(delta, depth, consensus_codes, node, x, config);
        if next_state.should_prune_below_threshold(depth, max_len, config)
            && !next_state.reaches_seed(config)
        {
            continue;
        }
        let tail_len = max_len - depth;
        if next_state.score_bits + best_prefix[node - 1][tail_len]
            < config.score_threshold_bits as f32
            && !next_state.can_reach_consensus_seed(tail_len, config)
        {
            continue;
        }

        let ch = match abc.sym[x].to_ascii_uppercase() {
            b'U' => b'T',
            ch => ch,
        };
        current_rev.push(ch);

        if next_state.reaches_seed(config) {
            let seed = NhmmerConsensusSeed {
                bases: current_rev.iter().rev().copied().collect(),
                model_end: end,
            };
            if nhmmer_push_unique_score_seed(seeds, seed, seed_limit) {
                current_rev.pop();
                return;
            }
        }

        nhmmer_score_seed_reverse_dfs(
            end,
            node - 1,
            max_len,
            current_rev,
            lod_bits,
            best_prefix,
            consensus_codes,
            abc,
            seeds,
            seed_limit,
            next_state,
            config,
        );
        current_rev.pop();
    }
}

pub(crate) fn nhmmer_fm_consensus_codes(hmm: &Hmm, abc: &Alphabet) -> Vec<Option<usize>> {
    let consensus = nhmmer_consensus_bytes(hmm);
    let mut codes = vec![None; hmm.m + 1];
    for node in 1..=hmm.m.min(consensus.len()) {
        let ch = match consensus[node - 1].to_ascii_uppercase() {
            b'U' => b'T',
            ch => ch,
        };
        let code = abc.inmap[ch as usize];
        if code < abc.k as u8 && (code as usize) < 4 {
            codes[node] = Some(code as usize);
        }
    }
    codes
}

pub(crate) fn nhmmer_next_consec_consensus(
    consensus_codes: &[Option<usize>],
    node: usize,
    x: usize,
    previous: usize,
) -> usize {
    if consensus_codes.get(node).copied().flatten() == Some(x) {
        previous + 1
    } else {
        0
    }
}

pub(crate) fn nhmmer_push_unique_score_seed(
    seeds: &mut Vec<NhmmerConsensusSeed>,
    seed: NhmmerConsensusSeed,
    seed_limit: usize,
) -> bool {
    if !seeds.iter().any(|existing| {
        existing.model_end == seed.model_end && existing.bases.as_slice() == seed.bases.as_slice()
    }) {
        seeds.push(seed);
    }
    seeds.len() >= seed_limit
}

pub(crate) fn nhmmer_consensus_bytes(hmm: &Hmm) -> Vec<u8> {
    if let Some(consensus) = hmm.consensus.as_ref() {
        let bytes: Vec<u8> = consensus
            .iter()
            .skip(1)
            .take(hmm.m)
            .map(|&ch| ch.to_ascii_uppercase())
            .map(|ch| if ch == b'U' { b'T' } else { ch })
            .collect();
        if bytes
            .iter()
            .any(|&ch| matches!(ch, b'A' | b'C' | b'G' | b'T'))
        {
            return bytes;
        }
    }

    // Without a known alphabet, read the most probable residue as DNA.
    let abc = Alphabet::new(hmm.abc_type).unwrap_or_else(|_| Alphabet::dna());
    (1..=hmm.m)
        .map(|node| {
            let best = hmm.mat[node]
                .iter()
                .take(abc.k)
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let ch = abc.sym[best].to_ascii_uppercase();
            if ch == b'U' {
                b'T'
            } else {
                ch
            }
        })
        .collect()
}

#[derive(Debug)]
pub(crate) struct NhmmerFmRecord {
    pub(crate) term_loc: usize,
    pub(crate) seq_offset: usize,
    pub(crate) seq_count: usize,
    pub(crate) ambig_offset: usize,
    pub(crate) ambig_count: usize,
    pub(crate) overlap_bases: usize,
    pub(crate) text_bases_len: usize,
    pub(crate) occ_b_offset: usize,
    pub(crate) occ_b_count: usize,
    pub(crate) occ_sb_offset: usize,
    pub(crate) occ_sb_count: usize,
    pub(crate) freq_sa: usize,
    pub(crate) freq_cnt_b: usize,
    pub(crate) bwt_len: usize,
    pub(crate) packed_bwt_offset: usize,
    pub(crate) packed_bwt_bytes: usize,
    pub(crate) packed_bwt: Vec<u8>,
    pub(crate) packed_text_offset: usize,
    pub(crate) packed_text_bytes: usize,
    pub(crate) packed_text: Vec<u8>,
    pub(crate) raw_sa_offset: usize,
    pub(crate) raw_sa_count: usize,
    pub(crate) raw_sa_samples: Vec<i32>,
    pub(crate) occ_b_codes: Vec<u16>,
    pub(crate) occ_sb_codes: Vec<u32>,
    pub(crate) text: Vec<u8>,
}

pub(crate) fn read_makehmmerdb_c_metadata_payload(
    cursor: &mut Cursor<&[u8]>,
) -> Result<MakehmmerdbCMetadata, String> {
    let fwd_only = read_u8(cursor)? != 0;
    let alph_type = read_u8(cursor)?;
    let alph_size = read_u8(cursor)?;
    let char_bits = read_u8(cursor)?;
    if (alph_type, alph_size, char_bits) != (0, 4, 2) {
        return Err("makehmmerdb FM-index is not a DNA 2-bit database".to_string());
    }
    let freq_sa = read_u32(cursor)? as usize;
    let _freq_cnt_sb = read_u32(cursor)? as usize;
    let freq_cnt_b = read_u32(cursor)? as usize;
    if freq_sa == 0 {
        return Err("makehmmerdb FM-index suffix-array sampling frequency is zero".to_string());
    }
    if freq_cnt_b == 0 {
        return Err("makehmmerdb FM-index occurrence sampling frequency is zero".to_string());
    }
    let block_count = read_u16(cursor)? as usize;
    let seq_count = read_u32(cursor)? as usize;
    let ambig_count = read_u32(cursor)? as usize;
    let char_count = read_u64(cursor)?;

    let sequence_bytes = checked_count_bytes(
        seq_count,
        MAKEHMMERDB_C_MIN_SEQUENCE_META_BYTES,
        "makehmmerdb sequence metadata",
    )?;
    let ambiguity_bytes = checked_count_bytes(
        ambig_count,
        MAKEHMMERDB_C_AMBIGUITY_BYTES,
        "makehmmerdb ambiguity metadata",
    )?;
    let min_payload_bytes = sequence_bytes
        .checked_add(ambiguity_bytes)
        .ok_or_else(|| "makehmmerdb metadata payload byte span overflows usize".to_string())?;
    if makehmmerdb_remaining(cursor) < min_payload_bytes {
        return Err("makehmmerdb metadata payload is truncated".to_string());
    }

    let mut sequences = Vec::with_capacity(seq_count);
    let mut last_target_id = None;
    for _ in 0..seq_count {
        let target_id = read_u32(cursor)?;
        last_target_id = Some(target_id);
        let target_start = u64_to_usize(read_u64(cursor)?, "makehmmerdb sequence target_start")?;
        let fm_start = read_u32(cursor)? as usize;
        let length = read_u32(cursor)? as usize;
        let name_len = read_u16(cursor)? as usize;
        let acc_len = read_u16(cursor)? as usize;
        let source_len = read_u16(cursor)? as usize;
        let desc_len = read_u16(cursor)? as usize;
        let name = read_nul_string(cursor, name_len)?;
        let acc = read_nul_string(cursor, acc_len)?;
        let _source = read_nul_string(cursor, source_len)?;
        let desc = read_nul_string(cursor, desc_len)?;
        sequences.push(NhmmerFmSequenceMeta {
            target_id,
            name,
            acc,
            desc,
            target_start,
            fm_start,
            length,
        });
    }
    ensure_makehmmerdb_remaining(
        cursor,
        ambig_count,
        MAKEHMMERDB_C_AMBIGUITY_BYTES,
        "makehmmerdb ambiguity metadata",
    )?;
    let mut ambiguities = Vec::with_capacity(ambig_count);
    for _ in 0..ambig_count {
        let lower = read_i32(cursor)?;
        let upper = read_i32(cursor)?;
        if lower < 0 || upper < lower {
            return Err("makehmmerdb ambiguity metadata has invalid coordinates".to_string());
        }
        ambiguities.push((lower as usize, upper as usize));
    }
    Ok(MakehmmerdbCMetadata {
        fwd_only,
        freq_sa,
        freq_cnt_b,
        block_count,
        totals: FmTotals {
            targets: last_target_id.map_or(0, |id| u64::from(id) + 1),
            residues: char_count,
        },
        sequences,
        ambiguities,
    })
}

pub(crate) fn read_makehmmerdb_c_fm_record(
    cursor: &mut Cursor<&[u8]>,
    freq_sa: usize,
    freq_cnt_b: usize,
    has_text_and_sa: bool,
    payload_base_offset: usize,
    read_raw_sa_samples: bool,
) -> Result<NhmmerFmRecord, String> {
    if freq_sa == 0 {
        return Err("makehmmerdb FM-index suffix-array sampling frequency is zero".to_string());
    }
    if freq_cnt_b == 0 {
        return Err("makehmmerdb FM-index occurrence sampling frequency is zero".to_string());
    }
    let n = u64_to_usize(read_u64(cursor)?, "makehmmerdb FM-index record length")?;
    let term_loc = read_u32(cursor)? as usize;
    let seq_offset = read_u32(cursor)? as usize;
    let ambig_offset = read_u32(cursor)? as usize;
    let overlap_bases = read_u32(cursor)? as usize;
    let seq_count = read_u32(cursor)? as usize;
    let ambig_count = read_u32(cursor)? as usize;

    let mut packed_text = Vec::new();
    let mut raw_sa_samples = Vec::new();
    let packed_len = n.div_ceil(4);
    let mut packed_text_offset = 0usize;
    let mut packed_text_bytes = 0usize;
    let text_bytes = if has_text_and_sa { packed_len } else { 0 };
    let bwt_bytes = packed_len;
    let sa_count = if has_text_and_sa {
        1usize
            .checked_add(n / freq_sa)
            .ok_or_else(|| "makehmmerdb FM-index suffix-array span overflows usize".to_string())?
    } else {
        0
    };
    let sa_bytes = checked_count_bytes(sa_count, 4, "makehmmerdb FM-index suffix array")?;
    let occ_b_count = 1usize
        .checked_add(n.div_ceil(freq_cnt_b))
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| "makehmmerdb FM-index occurrence table span overflows usize".to_string())?;
    let occ_b_bytes = checked_count_bytes(occ_b_count, 2, "makehmmerdb FM-index occurrence table")?;
    let occ_sb_count = 1usize
        .checked_add(n.div_ceil(65_536))
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| {
            "makehmmerdb FM-index superblock occurrence table span overflows usize".to_string()
        })?;
    let occ_sb_bytes = checked_count_bytes(
        occ_sb_count,
        4,
        "makehmmerdb FM-index superblock occurrence table",
    )?;
    let record_payload_bytes = text_bytes
        .checked_add(bwt_bytes)
        .and_then(|value| value.checked_add(sa_bytes))
        .and_then(|value| value.checked_add(occ_b_bytes))
        .and_then(|value| value.checked_add(occ_sb_bytes))
        .ok_or_else(|| "makehmmerdb FM-index record byte span overflows usize".to_string())?;
    if makehmmerdb_remaining(cursor) < record_payload_bytes {
        return Err("makehmmerdb FM-index record payload is truncated".to_string());
    }

    if has_text_and_sa {
        packed_text_offset = payload_base_offset
            .checked_add(cursor.position() as usize)
            .ok_or_else(|| "makehmmerdb FM-index text offset overflows usize".to_string())?;
        packed_text_bytes = text_bytes;
        if read_raw_sa_samples {
            packed_text = read_packed_dna_quads(cursor, n)?;
        } else {
            advance_makehmmerdb_cursor(cursor, text_bytes)?;
        }
        if n == 0 {
            return Err("makehmmerdb FM-index text record is missing terminal symbol".to_string());
        }
    }
    let packed_bwt_offset = payload_base_offset
        .checked_add(cursor.position() as usize)
        .ok_or_else(|| "makehmmerdb FM-index BWT offset overflows usize".to_string())?;
    let packed_bwt_bytes = bwt_bytes;
    let packed_bwt = if read_raw_sa_samples {
        read_packed_dna_quads(cursor, n)?
    } else {
        advance_makehmmerdb_cursor(cursor, bwt_bytes)?;
        Vec::new()
    };
    if term_loc >= n {
        return Err("makehmmerdb FM-index terminal location is outside BWT".to_string());
    }
    let raw_sa_offset = payload_base_offset
        .checked_add(cursor.position() as usize)
        .ok_or_else(|| "makehmmerdb FM-index suffix-array offset overflows usize".to_string())?;
    if has_text_and_sa {
        if read_raw_sa_samples {
            raw_sa_samples.reserve(sa_count);
            for _ in 0..sa_count {
                raw_sa_samples.push(read_i32(cursor)?);
            }
        } else {
            advance_makehmmerdb_cursor(cursor, sa_bytes)?;
        }
    }
    let occ_b_offset = payload_base_offset
        .checked_add(cursor.position() as usize)
        .ok_or_else(|| {
            "makehmmerdb FM-index occurrence table offset overflows usize".to_string()
        })?;
    let mut occ_b_codes = Vec::with_capacity(occ_b_count);
    for _ in 0..occ_b_count {
        occ_b_codes.push(read_u16(cursor)?);
    }
    let occ_sb_offset = payload_base_offset
        .checked_add(cursor.position() as usize)
        .ok_or_else(|| {
            "makehmmerdb FM-index superblock occurrence table offset overflows usize".to_string()
        })?;
    let mut occ_sb_codes = Vec::with_capacity(occ_sb_count);
    for _ in 0..occ_sb_count {
        occ_sb_codes.push(read_u32(cursor)?);
    }

    if has_text_and_sa {
        Ok(NhmmerFmRecord {
            term_loc,
            seq_offset,
            seq_count,
            ambig_offset,
            ambig_count,
            overlap_bases,
            text_bases_len: n,
            occ_b_offset,
            occ_b_count,
            occ_sb_offset,
            occ_sb_count,
            freq_sa,
            freq_cnt_b,
            bwt_len: n,
            packed_bwt_offset,
            packed_bwt_bytes,
            packed_bwt,
            packed_text_offset,
            packed_text_bytes,
            packed_text,
            raw_sa_offset,
            raw_sa_count: sa_count,
            raw_sa_samples,
            occ_b_codes,
            occ_sb_codes,
            text: Vec::new(),
        })
    } else {
        Ok(NhmmerFmRecord {
            term_loc,
            seq_offset,
            seq_count,
            ambig_offset,
            ambig_count,
            overlap_bases,
            text_bases_len: 0,
            occ_b_offset,
            occ_b_count,
            occ_sb_offset,
            occ_sb_count,
            freq_sa,
            freq_cnt_b,
            bwt_len: n,
            packed_bwt_offset,
            packed_bwt_bytes,
            packed_bwt,
            packed_text_offset,
            packed_text_bytes,
            packed_text,
            raw_sa_offset,
            raw_sa_count: sa_count,
            raw_sa_samples,
            occ_b_codes,
            occ_sb_codes,
            text: Vec::new(),
        })
    }
}

pub(crate) fn unpack_dna_quads_range(
    packed: &[u8],
    start: usize,
    len: usize,
) -> Result<Vec<u8>, String> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| "packed FM DNA text range overflows usize".to_string())?;
    if packed.len() < end.div_ceil(4) {
        return Err("packed FM DNA text range is truncated".to_string());
    }
    let mut out = Vec::with_capacity(len);
    for pos in start..end {
        out.push(
            PACKED_DNA_LETTERS[usize::from(
                packed_dna_quad_dsq_at(packed, pos)
                    .ok_or_else(|| "packed FM DNA text range is truncated".to_string())?,
            )],
        );
    }
    Ok(out)
}

pub(crate) fn unpack_mapped_dna_quads_range(
    packed: &MappedPackedBytes,
    start: usize,
    len: usize,
) -> Result<Vec<u8>, String> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| "packed FM DNA text range overflows usize".to_string())?;
    if packed.len < end.div_ceil(4) {
        return Err("packed FM DNA text range is truncated".to_string());
    }
    let mut out = Vec::with_capacity(len);
    for pos in start..end {
        out.push(
            PACKED_DNA_LETTERS[usize::from(
                packed_dna_quad_dsq_at_mapped(packed, pos)
                    .ok_or_else(|| "packed FM DNA text range is truncated".to_string())?,
            )],
        );
    }
    Ok(out)
}

pub(crate) fn read_packed_dna_quads<R: Read>(
    cursor: &mut R,
    len: usize,
) -> Result<Vec<u8>, String> {
    let mut packed = vec![0u8; len.div_ceil(4)];
    cursor
        .read_exact(&mut packed)
        .map_err(|e| format!("truncated packed FM DNA text: {e}"))?;
    Ok(packed)
}

pub(crate) fn advance_makehmmerdb_cursor(
    cursor: &mut Cursor<&[u8]>,
    byte_count: usize,
) -> Result<(), String> {
    let next = (cursor.position() as usize)
        .checked_add(byte_count)
        .filter(|&pos| pos <= cursor.get_ref().len())
        .ok_or_else(|| "makehmmerdb FM-index record payload is truncated".to_string())?;
    cursor.set_position(next as u64);
    Ok(())
}

pub(crate) fn read_nul_string<R: Read>(cursor: &mut R, len: usize) -> Result<String, String> {
    let mut bytes = vec![0u8; len];
    let mut terminator = [0];
    cursor
        .read_exact(&mut bytes)
        .and_then(|()| cursor.read_exact(&mut terminator))
        .map_err(|e| format!("truncated makehmmerdb string: {e}"))?;
    if terminator[0] != 0 {
        return Err("makehmmerdb string is missing NUL terminator".to_string());
    }
    if bytes.contains(&0) {
        return Err("makehmmerdb string contains embedded NUL byte".to_string());
    }
    // C stores header text as bytes. Use the same lossy conversion as
    // SeqFile for labels that cannot be represented directly as Rust strings.
    Ok(String::from_utf8(bytes)
        .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
}

pub(crate) fn makehmmerdb_remaining(cursor: &Cursor<&[u8]>) -> usize {
    cursor
        .get_ref()
        .len()
        .saturating_sub(cursor.position() as usize)
}

pub(crate) fn u64_to_usize(value: u64, what: &str) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{what} exceeds usize"))
}

pub(crate) fn checked_count_bytes(
    count: usize,
    element_size: usize,
    what: &str,
) -> Result<usize, String> {
    count
        .checked_mul(element_size)
        .ok_or_else(|| format!("{what} byte span overflows usize"))
}

pub(crate) fn ensure_makehmmerdb_remaining(
    cursor: &Cursor<&[u8]>,
    count: usize,
    element_size: usize,
    what: &str,
) -> Result<(), String> {
    let bytes = checked_count_bytes(count, element_size, what)?;
    if makehmmerdb_remaining(cursor) < bytes {
        return Err(format!("{what} is truncated"));
    }
    Ok(())
}

pub(crate) fn read_u8<R: Read>(cursor: &mut R) -> Result<u8, String> {
    let mut buf = [0u8; 1];
    cursor
        .read_exact(&mut buf)
        .map_err(|e| format!("truncated makehmmerdb byte: {e}"))?;
    Ok(buf[0])
}

pub(crate) fn read_u16<R: Read>(cursor: &mut R) -> Result<u16, String> {
    let mut buf = [0u8; 2];
    cursor
        .read_exact(&mut buf)
        .map_err(|e| format!("truncated makehmmerdb u16: {e}"))?;
    Ok(u16::from_le_bytes(buf))
}

pub(crate) fn read_u32<R: Read>(cursor: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    cursor
        .read_exact(&mut buf)
        .map_err(|e| format!("truncated makehmmerdb u32: {e}"))?;
    Ok(u32::from_le_bytes(buf))
}

pub(crate) fn read_i32<R: Read>(cursor: &mut R) -> Result<i32, String> {
    let mut buf = [0u8; 4];
    cursor
        .read_exact(&mut buf)
        .map_err(|e| format!("truncated makehmmerdb i32: {e}"))?;
    Ok(i32::from_le_bytes(buf))
}

pub(crate) fn read_u64<R: Read>(cursor: &mut R) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    cursor
        .read_exact(&mut buf)
        .map_err(|e| format!("truncated makehmmerdb u64: {e}"))?;
    Ok(u64::from_le_bytes(buf))
}

pub(crate) fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(fm_start: usize, length: usize) -> NhmmerFmSequenceMeta {
        NhmmerFmSequenceMeta {
            name: String::new(),
            acc: String::new(),
            desc: String::new(),
            target_id: 0,
            target_start: 0,
            fm_start,
            length,
        }
    }

    #[test]
    fn sequence_offset_before_every_start_terminates() {
        let record = NhmmerFmIndexRecord {
            block_id: 0,
            kind: 0,
            text_start: 0,
            text_len: 8,
            text: Arc::from([]),
            packed_text: Arc::from([]),
            mapped_packed_text: None,
            seq_offset: 0,
            seq_count: 2,
            ambig_offset: 0,
            ambig_count: 0,
            overlap_bases: 0,
            fm: FmIndex::build(b"ACGTACGT"),
        };
        // Corrupt metadata: both sequences start after the position.
        let seqs = [meta(10, 5), meta(20, 5)];
        assert_eq!(fm_compute_sequence_offset(&record, &seqs, 5), None);
        assert_eq!(fm_compute_sequence_offset(&record, &seqs, 12), Some(0));
        assert_eq!(fm_compute_sequence_offset(&record, &seqs, 22), Some(1));
    }
}
