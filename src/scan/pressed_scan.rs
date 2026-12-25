use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use rayon::prelude::*;

use super::{
    finish_nucleotide_scan, finish_scan, reverse_nucleotide_query, score_model,
    NucleotideScanOptions, NucleotideScanResults, NucleotideScorer, ScanOptions, ScanResults,
};
use crate::alphabet::{Alphabet, AlphabetType};
use crate::errors::{HmmerError, HmmerResult};
use crate::pressed::{self, MsvFilterData};
use crate::profile::{self, Profile, P7_LOCAL};
use crate::simd::oprofile::OProfile;
use crate::{Bg, Pipeline, Sequence, TopHits};

type ScoredModel = (Option<(crate::tophits::Hit, Option<Vec<u8>>)>, [u64; 4]);
const FILTER_BATCH_BYTES: usize = 4 * 1024 * 1024;

#[cfg(all(
    not(feature = "tracehash"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
enum EarlyFilter {
    Rejected([u64; 4]),
    Passed(f64, f32),
}

#[cfg(all(
    not(feature = "tracehash"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const MAX_REUSED_MSV_BYTES: usize = 256 * 1024;

/// Track the logical offset of buffered sidecar records and keep the buffer
/// when the next record starts within it.
struct PressedFile {
    reader: BufReader<File>,
    offset: Option<u64>,
}

impl PressedFile {
    fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            reader: BufReader::new(File::open(path)?),
            offset: Some(0),
        })
    }

    fn position(&mut self) -> io::Result<u64> {
        if let Some(offset) = self.offset {
            return Ok(offset);
        }
        let offset = self.reader.stream_position()?;
        self.offset = Some(offset);
        Ok(offset)
    }

    fn rewind(&mut self) -> io::Result<()> {
        self.seek_to(0)
    }

    fn seek_to(&mut self, offset: u64) -> io::Result<()> {
        let relative = self
            .offset
            .and_then(|current| i64::try_from(i128::from(offset) - i128::from(current)).ok());
        let result = match relative {
            Some(0) => Ok(()),
            Some(delta) => self.reader.seek_relative(delta),
            None => self.reader.seek(SeekFrom::Start(offset)).map(|_| ()),
        };
        self.offset = result.as_ref().ok().map(|_| offset);
        result
    }

    fn advance(&mut self, count: usize) {
        if let Some(offset) = &mut self.offset {
            *offset += count as u64;
        }
    }
}

impl Read for PressedFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let len = self.reader.read(buf)?;
        self.advance(len);
        Ok(len)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        if let Err(error) = self.reader.read_exact(buf) {
            // A partial read can consume bytes even when it fails.
            self.offset = None;
            return Err(error);
        }
        self.advance(buf.len());
        Ok(())
    }
}

/// Bounded batches of MSV/SSV records and random access to the matching
/// full records. Both scan CLIs use the first record to learn the alphabet.
struct PressedModels {
    filters: PressedFile,
    models_and_profiles: Mutex<(PressedFile, PressedFile)>,
    alphabet_code: i32,
}

impl PressedModels {
    fn open(path: &Path) -> HmmerResult<(Self, Alphabet, MsvFilterData)> {
        let [h3f, h3p, h3i, h3m] = pressed::pressed_sidecar_paths(path);
        // C opens the model database before querying .h3f. Check its
        // format tag and SSI header without reading any full model.
        if !crate::hmmfile_binary::looks_like_binary_hmm_file(&h3m)? {
            return Err(HmmerError::Format(format!(
                "Bad pressed HMM magic in {}",
                h3m.display()
            )));
        }
        crate::ssi::check_ssi_header(&h3i)?;

        let mut filters = PressedFile::open(&h3f)?;
        let first = pressed::read_h3f_record(&mut filters)?
            .ok_or_else(|| HmmerError::Format("pressed HMM database contains no models".into()))?;
        let alphabet_type = match first.abc_type {
            1 => AlphabetType::Rna,
            2 => AlphabetType::Dna,
            3 => AlphabetType::Amino,
            _ => return Err(HmmerError::Format("invalid pressed alphabet".into())),
        };
        let alphabet = Alphabet::new(alphabet_type)?;
        let readers = Self {
            filters,
            models_and_profiles: Mutex::new((PressedFile::open(&h3m)?, PressedFile::open(&h3p)?)),
            alphabet_code: first.abc_type,
        };
        Ok((readers, alphabet, first))
    }

    fn read_batch(&mut self, batch: &mut Vec<MsvFilterData>) -> HmmerResult<usize> {
        // Always allow one record to make progress, including a large profile.
        let mut bytes = 0;
        let mut read = 0;
        while read < 64 && bytes < FILTER_BATCH_BYTES {
            let offset = self.filters.position()?;
            let Some(msv) =
                pressed::read_h3f_record_reusing(&mut self.filters, batch.get_mut(read))?
            else {
                break;
            };
            if msv.offsets[1] != offset as i64 || msv.abc_type != self.alphabet_code {
                return Err(HmmerError::Format(format!(
                    "Pressed MSV record {} has an inconsistent offset or alphabet",
                    msv.name
                )));
            }
            bytes += msv.msv_scores.len();
            if read < batch.len() {
                batch[read] = msv;
            } else {
                batch.push(msv);
            }
            read += 1;
        }
        Ok(read)
    }

    fn load(
        &self,
        msv: &MsvFilterData,
        alphabet: &Alphabet,
        staged_msv: Option<OProfile>,
    ) -> HmmerResult<(crate::hmm::Hmm, OProfile)> {
        let (mut hmm, stored) = {
            let mut readers = self.models_and_profiles.lock().map_err(|_| {
                HmmerError::Internal("pressed database reader lock poisoned".into())
            })?;
            let (models, profiles) = &mut *readers;
            let model_offset = checked_offset(msv.offsets[0], ".h3m", msv)?;
            let profile_offset = checked_offset(msv.offsets[2], ".h3p", msv)?;
            models.seek_to(model_offset)?;
            let hmm = crate::hmmfile_binary::read_binary_hmm(models)?
                .ok_or_else(|| missing_record(".h3m", msv))?;
            if hmm.name != msv.name || hmm.m != msv.m || hmm.abc_type != alphabet.abc_type {
                return Err(missing_record(".h3m", msv));
            }
            profiles.seek_to(profile_offset)?;
            let stored =
                pressed::read_h3p_record(profiles)?.ok_or_else(|| missing_record(".h3p", msv))?;
            (hmm, stored)
        };
        let om = pressed::oprofile_from_pressed_records_reusing_msv(msv, &stored, staged_msv)?;
        // C uses the pressed profile cutoff after fetching the rest.
        hmm.cutoff = om.cutoff;
        hmm.evparam = om.evparam;
        Ok((hmm, om))
    }
}

/// The protein CLI reads full records after MSV and bias pass.
pub(crate) struct PressedScanner {
    models: PressedModels,
    alphabet: Alphabet,
    bg: Bg,
    pipeline: Pipeline,
    parallel: bool,
    batch: Vec<MsvFilterData>,
}

struct ProteinScanWorker {
    pipeline: Pipeline,
    #[cfg(all(
        not(feature = "tracehash"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    msv_profile: Option<crate::simd::oprofile::OProfile>,
    #[cfg(all(
        not(feature = "tracehash"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    background: Bg,
}

impl PressedScanner {
    pub(crate) fn open(path: &Path, options: ScanOptions) -> HmmerResult<Self> {
        options.pipeline.validate_for_cli()?;
        let (models, alphabet, _) = PressedModels::open(path)?;
        let bg = Bg::new(&alphabet);
        Ok(Self {
            models,
            alphabet,
            bg,
            pipeline: Pipeline::from_options(&options.pipeline, false),
            parallel: options.threads != 1,
            batch: Vec::new(),
        })
    }

    pub(crate) fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    fn new_worker(&self, _query: &Sequence) -> ProteinScanWorker {
        ProteinScanWorker {
            pipeline: self.pipeline.worker(),
            #[cfg(all(
                not(feature = "tracehash"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            msv_profile: None,
            #[cfg(all(
                not(feature = "tracehash"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            background: {
                let mut background = self.bg.clone();
                background.set_length(_query.n);
                background
            },
        }
    }

    pub(crate) fn scan(&mut self, query: &Sequence) -> HmmerResult<ScanResults> {
        crate::search::validate_cli_comparison_length(query)?;
        crate::search::validate_target(query, &self.alphabet)?;
        // Scoring enters HMMER's floating point mode per model, on the thread
        // that scores it; not here, since threads a rayon pool spawns on first
        // use inherit the spawning thread's mode.
        self.models.filters.rewind()?;
        let mut th = TopHits::new();
        let mut structure = HashMap::new();
        let mut past = [0; 4];
        let mut models = 0;
        let mut nodes = 0;
        let mut worker = self.new_worker(query);
        // A Rayon thread reuses its own buffers across batches. Indexed
        // collection still returns results in pressed database order.
        let workers: Vec<_> = if self.parallel {
            (0..rayon::current_num_threads())
                .map(|_| Mutex::new(None))
                .collect()
        } else {
            Vec::new()
        };
        loop {
            let first_model = models;
            let read = self.models.read_batch(&mut self.batch)?;
            let batch = &self.batch[..read];
            models += batch.len();
            nodes += batch.iter().map(|record| record.m as u64).sum::<u64>();
            if batch.is_empty() {
                break;
            }
            let results = if self.parallel {
                batch
                    .par_iter()
                    .enumerate()
                    .map(|(i, msv)| {
                        // Runs on pool threads this scanner may not own.
                        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
                        let index = rayon::current_thread_index().unwrap_or(0);
                        let mut slot = workers[index].lock().map_err(|_| {
                            HmmerError::Internal("pressed scan worker lock poisoned".into())
                        })?;
                        let worker = slot.get_or_insert_with(|| self.new_worker(query));
                        self.score(msv, query, first_model + i, worker)
                    })
                    .collect::<Vec<_>>()
            } else {
                batch
                    .iter()
                    .enumerate()
                    .map(|(i, msv)| {
                        let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
                        self.score(msv, query, first_model + i, &mut worker)
                    })
                    .collect()
            };
            for result in results {
                let (hit, counts) = result?;
                for (total, count) in past.iter_mut().zip(counts) {
                    *total += count;
                }
                if let Some((hit, cs)) = hit {
                    if let Some(cs) = cs {
                        structure.insert(hit.seqidx as usize, cs);
                    }
                    th.hits.push(hit);
                }
            }
        }
        // A scan may read an unusually large model to make progress. Keep
        // only one batch's worth of buffer capacity for the next query.
        let mut remaining = FILTER_BATCH_BYTES;
        self.batch.retain(|record| {
            let capacity = record
                .name
                .capacity()
                .saturating_add(record.msv_scores.capacity());
            if capacity > remaining {
                return false;
            }
            remaining -= capacity;
            true
        });
        Ok(finish_scan(
            query,
            th,
            past,
            models as u64,
            nodes,
            &self.pipeline,
            |i| structure.get(&i).cloned(),
        ))
    }

    fn score(
        &self,
        msv: &MsvFilterData,
        query: &Sequence,
        index: usize,
        worker: &mut ProteinScanWorker,
    ) -> HmmerResult<ScoredModel> {
        if query.n == 0 {
            return Ok((None, [0; 4]));
        }
        #[cfg(all(
            not(feature = "tracehash"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let (prefiltered, staged_msv) = if !worker.pipeline.do_max && crate::simd::sse::available()
        {
            match Self::filter_msv(msv, query, worker)? {
                EarlyFilter::Rejected(counts) => return Ok((None, counts)),
                EarlyFilter::Passed(pvalue, bias_score) => {
                    let profile = if msv.msv_scores.len() <= MAX_REUSED_MSV_BYTES {
                        worker.msv_profile.take()
                    } else {
                        None
                    };
                    (Some((pvalue, bias_score)), profile)
                }
            }
        } else {
            (None, None)
        };
        #[cfg(any(
            feature = "tracehash",
            not(any(target_arch = "x86_64", target_arch = "aarch64"))
        ))]
        let (prefiltered, staged_msv) = (None, None);
        #[cfg(all(
            not(feature = "tracehash"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let reuse_msv = staged_msv.is_some();
        let (hmm, mut om) = self.models.load(msv, &self.alphabet, staged_msv)?;
        let mut gm = Profile::new(hmm.m, &self.alphabet);
        profile::profile_config_with_alphabet(
            &hmm,
            &self.bg,
            &mut gm,
            &self.alphabet,
            100,
            P7_LOCAL,
        )?;
        crate::pipeline::check_model_inputs_with_alphabet(
            &gm,
            &om,
            &self.bg,
            &hmm,
            &self.alphabet,
        )?;
        let (hit, counts) = score_model(
            &hmm,
            &mut gm,
            &mut om,
            &self.bg,
            query,
            &mut worker.pipeline,
            index,
            true,
            prefiltered,
        )?;
        #[cfg(all(
            not(feature = "tracehash"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if reuse_msv {
            // Keep the decoded MSV stripes and release the full profile tables.
            om.rwv = Vec::new();
            om.twv = Vec::new();
            om.rfv = Vec::new();
            om.tfv = Vec::new();
            om.rfv_a = Vec::new();
            om.tfv_a = Vec::new();
            worker.msv_profile = Some(om);
        }
        Ok((hit.map(|hit| (hit, hmm.cs)), counts))
    }

    #[cfg(all(
        not(feature = "tracehash"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn filter_msv(
        msv: &MsvFilterData,
        query: &Sequence,
        worker: &mut ProteinScanWorker,
    ) -> HmmerResult<EarlyFilter> {
        use crate::pipeline::msv_pvalue;
        use crate::simd::msv_filter::MsvResult;
        // Keep ordinary profiles in scratch without retaining an unusually
        // large record for the rest of the scan on every worker that scores one.
        let reuse = msv.msv_scores.len() <= MAX_REUSED_MSV_BYTES;
        let previous = if reuse {
            worker.msv_profile.take()
        } else {
            None
        };
        let mut om = pressed::msv_oprofile_reusing(msv, previous)?;
        om.reconfig_msv_length(query.n as i32);
        let bg = &mut worker.background;
        let null = bg.null_one(query.n);
        // Both model stripe dimensions and query codes were checked.
        let pipeline = &mut worker.pipeline;
        let score = match unsafe { pipeline.scan_msv_score(query, &om) } {
            MsvResult::Ok(score) => score,
            MsvResult::Overflow => f32::INFINITY,
        };
        let k = om.abc_k;
        if reuse {
            worker.msv_profile = Some(om);
        }
        let pvalue = msv_pvalue(score, null, &msv.evparam);
        if pvalue > pipeline.f1 {
            return Ok(EarlyFilter::Rejected([0; 4]));
        }
        if pipeline.do_biasfilter {
            bg.set_filter(msv.m, pressed::filter_composition(&msv.compo, k));
            bg.set_length(query.n);
            let bias = bg.filter_score(&query.dsq, query.n);
            let bias_pvalue = msv_pvalue(score, bias, &msv.evparam);
            return Ok(if bias_pvalue > pipeline.f1 {
                EarlyFilter::Rejected([1, 0, 0, 0])
            } else {
                EarlyFilter::Passed(bias_pvalue, bias)
            });
        }
        Ok(EarlyFilter::Passed(pvalue, null))
    }
}

/// The nucleotide CLI reads only the SSV record until a candidate survives
/// on at least one requested strand. A custom background needs the full
/// emission tables up front, but still retains only a bounded batch.
pub(crate) struct PressedNucleotideScanner {
    models: PressedModels,
    alphabet: Alphabet,
    default_bg: Bg,
    options: NucleotideScanOptions,
    pipeline: Pipeline,
    pool: Option<rayon::ThreadPool>,
    batch: Vec<MsvFilterData>,
}

impl PressedNucleotideScanner {
    pub(crate) fn open(
        path: &Path,
        options: NucleotideScanOptions,
        workers: usize,
    ) -> HmmerResult<Self> {
        options.pipeline.validate_for_cli()?;
        let (models, alphabet, first) = PressedModels::open(path)?;
        if first.max_length == -1 {
            return Err(HmmerError::Format(
                "No MAXL field in model(s); is this an old model format?\nnhmmer/hmmscan require HMMER 3.1 models or later.".into(),
            ));
        }
        if !matches!(alphabet.abc_type, AlphabetType::Dna | AlphabetType::Rna) {
            return Err(HmmerError::Alphabet(format!(
                "nhmmscan requires a DNA or RNA HMM database; found {:?}",
                alphabet.abc_type,
            )));
        }
        crate::longtarget::ensure_nhmmer_longtarget_accel_available()
            .map_err(HmmerError::Unsupported)?;
        let default_bg = Bg::new(&alphabet);
        let pipeline = Pipeline::from_options(&options.pipeline, true);
        let pool = if workers > 0 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(crate::search::cap_pool_threads(workers))
                    .start_handler(|_| crate::util::simd_env::init())
                    .build()
                    .map_err(|e| HmmerError::Internal(format!("thread pool: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self {
            models,
            alphabet,
            default_bg,
            options,
            pipeline,
            pool,
            batch: Vec::new(),
        })
    }

    pub(crate) fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    pub(crate) fn read_background(&mut self, path: &Path) -> HmmerResult<()> {
        let mut bg = self.default_bg.clone();
        bg.read_file(&self.alphabet, path)?;
        self.options.background = Some(bg);
        Ok(())
    }

    pub(crate) fn scan(&mut self, query: &Sequence) -> HmmerResult<NucleotideScanResults> {
        crate::search::validate_target(query, &self.alphabet)?;
        let reverse = reverse_nucleotide_query(query, &self.alphabet, self.options.strands)?;
        self.models.filters.rewind()?;
        let mut th = TopHits::new();
        let mut past = [0; 4];
        let mut models = 0;
        let mut nodes = 0;
        loop {
            let read = self.models.read_batch(&mut self.batch)?;
            let batch = &self.batch[..read];
            if batch.is_empty() {
                break;
            }
            models += batch.len() as u64;
            nodes += batch.iter().map(|record| record.m as u64).sum::<u64>();
            let score = |msv| {
                let _fp_mode = crate::util::simd_env::FlushToZeroGuard::enter();
                self.score(msv, query, reverse.as_ref())
            };
            let results = match &self.pool {
                Some(pool) => pool.install(|| batch.par_iter().map(score).collect()),
                None => batch.iter().map(score).collect::<Vec<_>>(),
            };
            for result in results {
                let (hits, counts) = result?;
                for (total, count) in past.iter_mut().zip(counts) {
                    *total += count;
                }
                th.hits.extend(hits);
            }
        }
        Ok(finish_nucleotide_scan(
            query,
            th,
            past,
            models,
            nodes,
            &self.pipeline,
            self.options.strands,
        ))
    }

    fn score(
        &self,
        msv: &MsvFilterData,
        query: &Sequence,
        reverse: Option<&Sequence>,
    ) -> HmmerResult<(Vec<crate::tophits::Hit>, [u64; 4])> {
        let custom = self.options.background.as_ref();
        // Preserve the full-model fallback for later legacy profiles without
        // MAXL, which derives the window length from the model transitions.
        let staged = custom.is_none() && msv.max_length > 0;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let candidates = if staged {
            use crate::fm_search::NhmmerCandidateWindow;
            use crate::simd::ssv_longtarget::p7_ssv_filter_longtarget_pressed;
            let forward = (self.options.strands != crate::Strands::Reverse).then_some(query);
            [forward, reverse].map(|strand| {
                strand.map(|sq| {
                    // Query codes and the striped MSV tables were validated
                    // before calling the SSV filter.
                    unsafe {
                        p7_ssv_filter_longtarget_pressed(
                            &sq.dsq,
                            sq.n,
                            msv,
                            self.alphabet.kp,
                            self.pipeline.f1,
                        )
                    }
                    .into_iter()
                    .map(|w| NhmmerCandidateWindow {
                        n: w.n,
                        length: w.length,
                        k: w.k,
                        fm_frame: None,
                    })
                    .collect::<Vec<_>>()
                })
            })
        } else {
            [None, None]
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let candidates = [None, None];
        if staged && candidates.iter().flatten().all(Vec::is_empty) {
            return Ok((Vec::new(), [0; 4]));
        }
        let (mut hmm, mut om) = self.models.load(msv, &self.alphabet, None)?;
        // nhmmscan scores using the pressed profile's window length.
        hmm.max_length = om.max_length;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if let Some(bg) = custom {
            om.rebase_emissions(&self.default_bg, bg, &self.alphabet, hmm.mm.as_deref());
        }
        let scorer = NucleotideScorer {
            alphabet: &self.alphabet,
            background: custom.unwrap_or(&self.default_bg),
            pipeline: &self.pipeline,
            options: &self.options,
            defer_model_cutoffs: custom.is_none() && !staged,
        };
        let score_data = crate::longtarget::LongTargetScoreData::default();
        scorer.score(
            &hmm,
            &om,
            query,
            reverse,
            Some(&score_data),
            [candidates[0].as_deref(), candidates[1].as_deref()],
        )
    }
}

fn checked_offset(offset: i64, sidecar: &str, msv: &MsvFilterData) -> HmmerResult<u64> {
    u64::try_from(offset).map_err(|_| missing_record(sidecar, msv))
}

fn missing_record(sidecar: &str, msv: &MsvFilterData) -> HmmerError {
    HmmerError::Format(format!(
        "Pressed .h3f record {} has no matching {sidecar} record",
        msv.name
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressed_file_keeps_its_position_across_seeks_and_short_reads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sidecar");
        let bytes: Vec<_> = (0..20_000).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let mut reader = PressedFile::open(&path).unwrap();
        let mut record = [0; 8];
        for offset in [0, 40, 16, 8190, 12_301, 600] {
            reader.seek_to(offset).unwrap();
            reader.read_exact(&mut record).unwrap();
            let start = offset as usize;
            assert_eq!(record, bytes[start..start + record.len()]);
            assert_eq!(reader.position().unwrap(), offset + record.len() as u64);
        }

        reader.seek_to(bytes.len() as u64 - 2).unwrap();
        assert_eq!(
            reader.read_exact(&mut record).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        reader.seek_to(12).unwrap();
        reader.read_exact(&mut record).unwrap();
        assert_eq!(record, bytes[12..20]);
    }
}
