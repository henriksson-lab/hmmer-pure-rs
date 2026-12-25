//! Profile HMM databases prepared for scanning: the library form of
//! `hmmpress`, and the pressed-database reader `hmmscan` and `nhmmscan` use.
//!
//! A pressed database is the models plus their optimized scoring profiles.
//! [`HmmDatabase::press`] builds one in memory; [`HmmDatabase::write_pressed`]
//! writes the four files `hmmpress` writes (`.h3m`, `.h3f`, `.h3p`, `.h3i`),
//! byte for byte, to any writers; [`HmmDatabase::read_pressed`] and
//! [`HmmDatabase::read_pressed_from`] read them back.

use std::collections::HashSet;
use std::io::{self, BufReader, Read, Seek, Write};
use std::path::Path;

use crate::alphabet::{Alphabet, AlphabetType};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::Hmm;
use crate::hmmfile_binary;
use crate::pressed;
use crate::profile::{self, Profile, P7_LOCAL};
use crate::simd::oprofile::OProfile;

/// Models with their optimized profiles, ready to be scanned.
#[derive(Clone)]
pub struct HmmDatabase {
    hmms: Vec<Hmm>,
    profiles: Vec<OProfile>,
}

impl std::fmt::Debug for HmmDatabase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HmmDatabase")
            .field("models", &self.hmms.len())
            .finish()
    }
}

/// How many keys the SSI index of a pressed database holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PressedIndexCounts {
    /// Model names indexed (one per model).
    pub names: usize,
    /// Accessions indexed (models without one are skipped).
    pub accessions: usize,
}

impl HmmDatabase {
    /// Prepare `hmms` for scanning, as `hmmpress` does.
    ///
    /// Every model needs a name, and names and accessions must be unique
    /// across the database (they are its index keys); otherwise
    /// [`HmmerError::Format`] with hmmpress's message. All models must share
    /// one alphabet.
    ///
    /// C: the model loop of hmmpress.c `main`: `p7_ProfileConfig(hmm, bg, gm,
    /// 400, p7_LOCAL)` then `p7_oprofile_Convert`.
    pub fn press(hmms: Vec<Hmm>) -> HmmerResult<Self> {
        prevalidate_index_keys(&hmms)?;
        let Some(first) = hmms.first() else {
            return Ok(Self {
                hmms,
                profiles: Vec::new(),
            });
        };
        let abc_type = first.abc_type;
        if abc_type == AlphabetType::Unknown {
            return Err(HmmerError::Alphabet("model alphabet is unknown".into()));
        }
        if let Some(other) = hmms.iter().find(|h| h.abc_type != abc_type) {
            return Err(HmmerError::Alphabet(format!(
                "model {} has a different alphabet from the first model",
                other.name
            )));
        }
        let abc = Alphabet::new(abc_type)?;
        let mut bg = Bg::new(&abc);
        bg.set_length(400);
        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
        let profiles = hmms
            .iter()
            .map(|hmm| press_profile(hmm, &abc, &bg))
            .collect::<HmmerResult<_>>()?;
        Ok(Self { hmms, profiles })
    }

    /// C: p7_hmmfile_OpenE, then p7_oprofile_ReadMSV/p7_oprofile_ReadRest (hmmer/src/p7_hmmfile.c, impl_sse/io.c)
    ///
    /// Read the pressed database `hmm_path.h3m/.h3f/.h3p` (the files
    /// `hmmpress hmm_path` wrote), checking that they agree.
    pub fn read_pressed(hmm_path: &Path) -> HmmerResult<Self> {
        let [h3f, h3p, _, h3m] = pressed::pressed_sidecar_paths(hmm_path);
        let mut h3m = BufReader::new(std::fs::File::open(h3m)?);
        let mut h3f = BufReader::new(std::fs::File::open(h3f)?);
        let mut h3p = BufReader::new(std::fs::File::open(h3p)?);
        Self::read_pressed_from(&mut h3m, &mut h3f, &mut h3p)
    }

    /// C: none (Rust-only)
    ///
    /// A database from models and their pressed profiles (as read from
    /// `.h3m` and `.h3f`/`.h3p` files), checked to agree: same count, names
    /// and lengths.
    pub fn from_pressed_parts(hmms: Vec<Hmm>, profiles: Vec<OProfile>) -> HmmerResult<Self> {
        pressed::validate_pressed_oprofiles_match_hmms(&hmms, &profiles)?;
        Ok(Self { hmms, profiles })
    }

    /// C: p7_oprofile_ReadMSV/p7_oprofile_ReadRest (hmmer/src/impl_sse/io.c) on in-memory files
    ///
    /// Read a pressed database from the contents of its `.h3m`, `.h3f` and
    /// `.h3p` files (for bytes in memory, wrap each in `std::io::Cursor`).
    /// The `.h3i` index is not needed.
    pub fn read_pressed_from<M, F, P>(h3m: &mut M, h3f: &mut F, h3p: &mut P) -> HmmerResult<Self>
    where
        M: Read + Seek,
        F: Read + Seek,
        P: Read + Seek,
    {
        h3m.rewind()?;
        let (hmms, profiles) = pressed::read_pressed_pairs_from(h3f, h3p, h3m)?;
        Ok(Self { hmms, profiles })
    }

    /// Write the four pressed files, byte for byte as `hmmpress` would.
    ///
    /// `hmm_file` is the path of the HMM file being pressed, as given to
    /// hmmpress: the `.h3i` index records its file name and sizes a field by
    /// the whole path, as Easel does. Returns the number of names and
    /// accessions indexed. Writers are not flushed.
    ///
    /// C: hmmpress.c `main` (`p7_hmmfile_WriteBinary`, `p7_oprofile_Write`,
    /// `esl_newssi_AddKey`, `esl_newssi_Write`).
    pub fn write_pressed<M, F, P, I>(
        &self,
        h3m: &mut M,
        h3f: &mut F,
        h3p: &mut P,
        h3i: &mut I,
        hmm_file: &Path,
    ) -> HmmerResult<PressedIndexCounts>
    where
        M: Write,
        F: Write,
        P: Write,
        I: Write,
    {
        let mut writer = PressedWriter::new(h3m, h3f, h3p);
        writer.records.reserve(self.hmms.len());
        for (hmm, om) in self.hmms.iter().zip(&self.profiles) {
            writer.add(hmm, om)?;
        }
        writer.finish(h3i, hmm_file)
    }

    /// C: none (Rust-only)
    ///
    /// Number of models.
    pub fn len(&self) -> usize {
        self.hmms.len()
    }

    /// C: none (Rust-only)
    pub fn is_empty(&self) -> bool {
        self.hmms.is_empty()
    }

    /// C: none (Rust-only)
    ///
    /// The models, in database order.
    pub fn hmms(&self) -> &[Hmm] {
        &self.hmms
    }

    /// C: none (Rust-only)
    ///
    /// The optimized profiles, in the same order as [`Self::hmms`].
    pub fn profiles(&self) -> &[OProfile] {
        &self.profiles
    }

    /// Models and mutable profiles (a serial scan reconfigures each profile's
    /// length model in place, as C hmmscan does).
    pub(crate) fn parts_mut(&mut self) -> (&[Hmm], &mut [OProfile]) {
        (&self.hmms, &mut self.profiles)
    }

    /// C: none (Rust-only)
    ///
    /// The models, consuming the database.
    pub fn into_hmms(self) -> Vec<Hmm> {
        self.hmms
    }
}

/// C: the index-key checks of hmmpress.c (`esl_newssi_AddKey` failures),
/// done up front so nothing is written for a database that cannot be indexed.
fn prevalidate_index_keys(hmms: &[Hmm]) -> HmmerResult<()> {
    let mut keys = HashSet::new();
    for (idx, hmm) in hmms.iter().enumerate() {
        check_index_name(hmm, idx, &mut keys)?;
        check_index_accession(hmm, &mut keys)?;
    }
    Ok(())
}

fn check_index_name(hmm: &Hmm, idx: usize, keys: &mut HashSet<String>) -> HmmerResult<()> {
    if hmm.name.is_empty() {
        return Err(HmmerError::Format(format!(
            "Every HMM must have a name to be indexed. Failed to find name of HMM #{}",
            idx + 1
        )));
    }
    if !keys.insert(hmm.name.clone()) {
        return Err(HmmerError::Format(format!(
            "HMM name {} occurs more than once",
            hmm.name
        )));
    }
    Ok(())
}

fn check_index_accession(hmm: &Hmm, keys: &mut HashSet<String>) -> HmmerResult<()> {
    if let Some(acc) = &hmm.acc {
        if !acc.is_empty() && !keys.insert(acc.clone()) {
            return Err(HmmerError::Format(format!(
                "HMM accession {} occurs more than once",
                acc
            )));
        }
    }
    Ok(())
}

fn press_profile(hmm: &Hmm, abc: &Alphabet, bg: &Bg) -> HmmerResult<OProfile> {
    let mut gm = Profile::new(hmm.m, abc);
    profile::profile_config_with_alphabet(hmm, bg, &mut gm, abc, 400, P7_LOCAL)?;
    OProfile::convert(&gm)
}

/// Write models and profiles immediately, retaining only the SSI key table.
#[cfg(feature = "cli")]
pub(crate) fn write_pressed_stream<M: Write, F: Write, P: Write, I: Write>(
    models: impl IntoIterator<Item = HmmerResult<Hmm>>,
    h3m: &mut M,
    h3f: &mut F,
    h3p: &mut P,
    h3i: &mut I,
    hmm_file: &Path,
) -> HmmerResult<PressedIndexCounts> {
    let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
    let mut model_env: Option<(Alphabet, Bg)> = None;
    let mut writer = PressedWriter::new(h3m, h3f, h3p);
    // Easel SSI stores names and accessions in distinct tables. A primary
    // name wins lookup if the same string also exists in the alias table.
    let mut names = HashSet::new();
    let mut accessions = HashSet::new();
    for (idx, model) in models.into_iter().enumerate() {
        let model = model?;
        check_index_name(&model, idx, &mut names)?;
        check_index_accession(&model, &mut accessions)?;
        let (abc, bg) = match &model_env {
            Some(env) => env,
            None => {
                let abc = Alphabet::new(model.abc_type)?;
                let mut bg = Bg::new(&abc);
                bg.set_length(400);
                model_env.insert((abc, bg))
            }
        };
        if model.abc_type != abc.abc_type {
            return Err(HmmerError::Alphabet(format!(
                "model {} has a different alphabet from the first model",
                model.name
            )));
        }
        let om = press_profile(&model, abc, bg)?;
        writer.add(&model, &om)?;
    }
    writer.finish(h3i, hmm_file)
}

struct PressedWriter<'a, M: Write, F: Write, P: Write> {
    m: Counting<'a, M>,
    f: Counting<'a, F>,
    p: Counting<'a, P>,
    records: Vec<(String, Option<String>, u64)>,
}

impl<'a, M: Write, F: Write, P: Write> PressedWriter<'a, M, F, P> {
    fn new(h3m: &'a mut M, h3f: &'a mut F, h3p: &'a mut P) -> Self {
        Self {
            m: Counting::new(h3m),
            f: Counting::new(h3f),
            p: Counting::new(h3p),
            records: Vec::new(),
        }
    }

    fn add(&mut self, hmm: &Hmm, om: &OProfile) -> HmmerResult<()> {
        let offsets = [self.m.position()?, self.f.position()?, self.p.position()?];
        self.records
            .push((hmm.name.clone(), hmm.acc.clone(), offsets[0] as u64));
        hmmfile_binary::write_binary_hmm(&mut self.m, hmm)?;
        pressed::write_h3f_record(&mut self.f, hmm, om, offsets)?;
        pressed::write_h3p_record(&mut self.p, hmm, om)
    }

    fn finish<I: Write>(self, h3i: &mut I, hmm_file: &Path) -> HmmerResult<PressedIndexCounts> {
        let stored = crate::ssi::path_file_name(hmm_file);
        let (names, accessions) =
            crate::ssi::write_hmm_ssi_records_to(h3i, hmm_file, &stored, self.records)?;
        Ok(PressedIndexCounts { names, accessions })
    }
}

/// A writer that knows how many bytes went through it (the record offsets
/// hmmpress takes from `ftell`).
struct Counting<'a, W: Write> {
    inner: &'a mut W,
    written: u64,
}

impl<'a, W: Write> Counting<'a, W> {
    fn new(inner: &'a mut W) -> Self {
        Self { inner, written: 0 }
    }

    fn position(&self) -> HmmerResult<i64> {
        i64::try_from(self.written)
            .map_err(|_| HmmerError::Range("pressed file offset exceeds i64".into()))
    }
}

impl<W: Write> Write for Counting<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// The first model named or accessioned `key` (`hmmfetch <hmmfile> <key>`
/// without an index).
///
/// C: onefetch (hmmer/src/hmmfetch.c)
pub fn find_hmm<'a>(hmms: &'a [Hmm], key: &str) -> Option<&'a Hmm> {
    hmms.iter()
        .find(|h| h.name == key || h.acc.as_deref() == Some(key))
}

/// Every model named or accessioned by one of `keys`, in database order
/// (`hmmfetch -f` without an index). Keys may not repeat
/// ([`HmmerError::InvalidArg`]); keys that match nothing are skipped.
///
/// C: multifetch (hmmer/src/hmmfetch.c), the no-SSI branch.
pub fn find_hmms<'a, K: AsRef<str>>(hmms: &'a [Hmm], keys: &[K]) -> HmmerResult<Vec<&'a Hmm>> {
    let mut set = HashSet::new();
    for key in keys {
        if !set.insert(key.as_ref()) {
            return Err(HmmerError::InvalidArg(format!(
                "key {} occurs more than once",
                key.as_ref()
            )));
        }
    }
    Ok(hmms
        .iter()
        .filter(|h| {
            set.contains(h.name.as_str()) || h.acc.as_deref().is_some_and(|a| set.contains(a))
        })
        .collect())
}

/// Lookup of models by name or accession, the in-memory counterpart of an
/// `hmmfetch --index` SSI file.
#[derive(Debug, Clone, Default)]
pub struct HmmIndex {
    keys: std::collections::HashMap<String, usize>,
}

impl HmmIndex {
    /// C: none (Rust-only)
    ///
    /// Index `hmms`. Names and accessions must be unique across the set, as
    /// for an SSI index ([`HmmerError::Format`] otherwise).
    pub fn new(hmms: &[Hmm]) -> HmmerResult<Self> {
        prevalidate_index_keys(hmms)?;
        let mut keys = std::collections::HashMap::new();
        for (i, h) in hmms.iter().enumerate() {
            keys.insert(h.name.clone(), i);
            if let Some(acc) = h.acc.as_ref().filter(|a| !a.is_empty()) {
                keys.insert(acc.clone(), i);
            }
        }
        Ok(Self { keys })
    }

    /// C: none (Rust-only)
    ///
    /// Position of the model named or accessioned `key`.
    pub fn get(&self, key: &str) -> Option<usize> {
        self.keys.get(key).copied()
    }
}
