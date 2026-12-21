//! Profile HMM construction from multiple sequence alignments: the library
//! form of `hmmbuild`.
//!
//! [`ModelBuilder`] holds the construction settings ([`BuildOptions`],
//! defaults equal `hmmbuild`'s) and builds a calibrated model from each
//! [`Msa`]. Alignments can be read from files (`msa::read_*`) or made in
//! memory with [`Msa::from_rows`]. A model is named after its alignment:
//! give the alignment a name (`#=GF ID` or [`Msa::name`]) first; `hmmbuild`
//! names an unnamed one after its file.

use std::io::Write;

use crate::alphabet::{Alphabet, AlphabetType, DSQ_IGNORED, DSQ_SENTINEL};
use crate::bg::Bg;
use crate::builder::{self, Builder, EffectiveSeqNumber, RelativeWeighting};
use crate::calibrate::CalibrationConfig;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::{Hmm, P7H_ACC, P7H_DESC};
use crate::msa::{self, Msa};
use crate::prior::PriorStrategy;
use crate::sequence_query::ScoreMatrixSource;
use crate::util::cmath::{c_log_f64, ESL_CONST_LOG2R};
use crate::util::scorematrix::ScoreMatrix;

/// How match states are chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Architecture {
    /// Columns with at least this fraction of residues (weighted) become
    /// match states (`--fast --symfrac`, default 0.5).
    Fast { symfrac: f32 },
    /// Columns marked in the alignment's reference annotation (`#=GC RF`)
    /// become match states (`--hand`).
    Hand,
}

/// Settings for [`ModelBuilder`]; `Default` equals the `hmmbuild` defaults.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BuildOptions {
    /// `--fast`/`--symfrac` (default) or `--hand`.
    pub architecture: Architecture,
    /// Sequences shorter than this fraction of the alignment length are
    /// treated as fragments (`--fragthresh`, 0.5).
    pub fragment_threshold: f32,
    /// Relative sequence weighting (`--wpb` default, `--wgsc`, `--wblosum`,
    /// `--wgiven`, `--wnone`).
    pub weighting: RelativeWeighting,
    /// Effective sequence number (`--eent` default with sigma 45,
    /// `--eentexp`, `--eclust`, `--eset`, `--enone`).
    pub effective_seqs: EffectiveSeqNumber,
    /// Prior (`--pnone`, `--plaplace`).
    pub prior: PriorStrategy,
    /// E-value calibration (`--EmL` ... `--Eft`).
    pub calibration: CalibrationConfig,
    /// Calibration seed (`--seed`, 42; 0 = arbitrary).
    pub seed: u32,
    /// Treat inserts as at most this long (`--maxinsertlen`).
    pub max_insert_length: Option<usize>,
    /// Nucleotide models: window length (`--w_length`).
    pub window_length: Option<usize>,
    /// Nucleotide models: tail mass for deriving the window length
    /// (`--w_beta`).
    pub window_beta: Option<f64>,
    /// Gap-open probability (`--popen`). Without `single_sequence_matrix`,
    /// replaces the built model's open probabilities after calibration, as
    /// hmmbuild does (the E-value parameters are not recomputed).
    pub gap_open: Option<f64>,
    /// Gap-extend probability (`--pextend`), as `gap_open`.
    pub gap_extend: Option<f64>,
    /// `--singlemx`: build one-sequence alignments from this substitution
    /// matrix (`--mx`/`--mxfile`; hmmbuild uses BLOSUM62 for protein and
    /// DNA1 for nucleotide alignments unless told otherwise)
    /// with `gap_open`/`gap_extend` (default 0.02/0.4 protein,
    /// 0.03125/0.75 nucleotide). As in hmmbuild, alignments of more than one
    /// sequence are then built normally and get those gap probabilities.
    pub single_sequence_matrix: Option<ScoreMatrixSource>,
    /// Background residue frequencies the model is built against (C: the
    /// `bg` given to p7_Builder; nhmmer `--bgfile`); `None` uses the default.
    pub background: Option<Bg>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            architecture: Architecture::Fast { symfrac: 0.5 },
            fragment_threshold: 0.5,
            weighting: RelativeWeighting::PositionBased,
            effective_seqs: EffectiveSeqNumber::Entropy {
                target_re: None,
                target_sigma: Some(45.0),
            },
            prior: PriorStrategy::Default,
            calibration: CalibrationConfig::default(),
            seed: 42,
            max_insert_length: None,
            window_length: None,
            window_beta: None,
            gap_open: None,
            gap_extend: None,
            single_sequence_matrix: None,
            background: None,
        }
    }
}

impl BuildOptions {
    /// C: none (Rust-only)
    ///
    /// Check that every value is in its valid range.
    pub fn validate(&self) -> HmmerResult<()> {
        let unit = |label: &str, v: f32| {
            if (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(HmmerError::InvalidArg(format!("{label} must be in [0, 1]")))
            }
        };
        if let Architecture::Fast { symfrac } = self.architecture {
            unit("symfrac", symfrac)?;
        }
        unit("fragment_threshold", self.fragment_threshold)?;
        builder::validate_strategies(self.weighting, self.effective_seqs)?;
        self.calibration.validate()?;
        if self.gap_open.is_some_and(|p| !(0.0..0.5).contains(&p)) {
            return Err(HmmerError::InvalidArg(
                "gap_open must be >= 0 and < 0.5".into(),
            ));
        }
        if self.gap_extend.is_some_and(|p| !(0.0..1.0).contains(&p)) {
            return Err(HmmerError::InvalidArg(
                "gap_extend must be >= 0 and < 1".into(),
            ));
        }
        if self.window_length.is_some_and(|w| (1..=3).contains(&w)) {
            return Err(HmmerError::InvalidArg(
                "window_length must be greater than 3".into(),
            ));
        }
        if self.window_beta.is_some_and(|b| !(0.0..=1.0).contains(&b)) {
            return Err(HmmerError::InvalidArg(
                "window_beta must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

/// Builds calibrated profile HMMs from alignments with one set of options.
#[derive(Debug, Clone)]
pub struct ModelBuilder {
    options: BuildOptions,
    alphabet: Alphabet,
    background: Bg,
    /// `--singlemx`: the prepared score system and its gap probabilities.
    single: Option<(Builder, f64, f64)>,
}

impl ModelBuilder {
    /// Prepare to build models in `alphabet` (see [`Msa::guess_alphabet`]).
    ///
    /// Errors: invalid options ([`HmmerError::InvalidArg`]); with
    /// `single_sequence_matrix`, a matrix that cannot be loaded for the
    /// alphabet or has no probabilistic interpretation
    /// ([`HmmerError::InvalidArg`]).
    ///
    /// C: the builder setup in hmmbuild.c `main` (`p7_builder_Create`,
    /// `p7_builder_LoadScoreSystem` / `p7_builder_SetScoreSystem`).
    pub fn new(alphabet: AlphabetType, options: BuildOptions) -> HmmerResult<Self> {
        options.validate()?;
        if alphabet == AlphabetType::Unknown {
            return Err(HmmerError::Alphabet("alphabet is unknown".into()));
        }
        let abc = Alphabet::new(alphabet)?;
        let bg = match &options.background {
            Some(bg) if bg.f.len() != abc.k => {
                return Err(HmmerError::Alphabet(
                    "background does not match the alphabet".into(),
                ))
            }
            Some(bg) => bg.clone(),
            None => Bg::new(&abc),
        };
        let single = match &options.single_sequence_matrix {
            None => None,
            Some(source) => {
                // hmmbuild.c: per-alphabet gap defaults.
                let (popen, pextend) = Builder::default_gap_probs(alphabet);
                let popen = options.gap_open.unwrap_or(popen);
                let pextend = options.gap_extend.unwrap_or(pextend);
                let matrix = match source {
                    ScoreMatrixSource::Builtin(name) => {
                        ScoreMatrix::builtin_for_alphabet(name, &abc)
                    }
                    ScoreMatrixSource::File(path) => {
                        ScoreMatrix::from_file_for_alphabet(path, &abc)
                    }
                    ScoreMatrixSource::Matrix(m) => Ok(m.clone()),
                }
                .map_err(|e| HmmerError::InvalidArg(e.to_string()))?;
                let mut b = Builder::new(alphabet)
                    .with_seed(options.seed)
                    .with_calibration(options.calibration)
                    .with_window(
                        options
                            .window_length
                            .map(|w| w.min(i32::MAX as usize) as i32),
                        options.window_beta,
                    );
                b.set_score_system_from_matrix(matrix, popen, pextend, &bg, &abc)
                    .map_err(HmmerError::InvalidArg)?;
                Some((b, popen, pextend))
            }
        };
        Ok(Self {
            options,
            alphabet: abc,
            background: bg,
            single,
        })
    }

    /// C: none (Rust-only)
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    /// C: none (Rust-only)
    pub fn options(&self) -> &BuildOptions {
        &self.options
    }

    fn hand(&self) -> bool {
        self.options.architecture == Architecture::Hand
    }

    fn symfrac(&self) -> f32 {
        match self.options.architecture {
            Architecture::Fast { symfrac } => symfrac,
            Architecture::Hand => 0.5,
        }
    }

    /// Build and calibrate a model from `msa`, named after it, with the
    /// alignment's accession, description and Stockholm cutoffs.
    ///
    /// Errors: residues outside the alphabet, or rows that do not match
    /// `nseq`/`alen` ([`HmmerError::Format`]),
    /// `--hand` without reference annotation ([`HmmerError::Format`]),
    /// no consensus columns ([`HmmerError::General`]),
    /// calibration failure ([`HmmerError::General`]).
    ///
    /// C: one alignment of hmmbuild.c `usual_master`: `p7_SingleBuilder` (one
    /// sequence with `--singlemx`) or `p7_Builder`, then
    /// `apply_fixed_gap_params`.
    pub fn build(&self, msa: &Msa) -> HmmerResult<Hmm> {
        self.build_model(msa, false).map(|(hmm, _)| hmm)
    }

    fn build_model(
        &self,
        msa: &Msa,
        save_processed: bool,
    ) -> HmmerResult<(Hmm, Option<msa::FullStockholm>)> {
        msa.validate_digitizable(&self.alphabet)?;
        builder::check_msa_shape(msa, &self.alphabet)?;
        let hand = self.hand();
        if hand && msa.rf.is_none() {
            return Err(HmmerError::Format(
                "Model file does not contain an RF line, required for --hand.".into(),
            ));
        }
        let (mut hmm, processed) = match &self.single {
            Some((b, _, _)) if msa.nseq == 1 => (self.build_single(b, msa, true)?, None),
            _ => {
                let (mut hmm, processed) = builder::build_msa_model(
                    msa,
                    &self.alphabet,
                    &self.background,
                    self.symfrac(),
                    self.options.fragment_threshold,
                    hand,
                    self.options.weighting,
                    self.options.effective_seqs,
                    self.options.prior,
                    self.options.calibration,
                    self.options.seed,
                    self.options.max_insert_length,
                    save_processed,
                )
                .map_err(HmmerError::General)?;
                self.apply_window_length(&mut hmm);
                // hmmbuild.c:1047: fixed gap probabilities replace the built
                // ones after calibration, without recalibrating.
                let (popen, pextend) = match &self.single {
                    Some((_, popen, pextend)) => (Some(*popen), Some(*pextend)),
                    None => (self.options.gap_open, self.options.gap_extend),
                };
                if popen.is_some() || pextend.is_some() {
                    apply_fixed_gap_params(&mut hmm, popen, pextend);
                }
                (hmm, processed)
            }
        };
        builder::copy_stockholm_cutoffs_to_hmm(msa.cutoffs, &mut hmm);
        Ok((hmm, processed))
    }

    #[cfg(feature = "cli")]
    pub(crate) fn build_for_cli(
        &self,
        msa: &Msa,
        save_processed: bool,
    ) -> HmmerResult<(Hmm, Option<msa::FullStockholm>)> {
        if let Some((builder, _, _)) = &self.single {
            if msa.nseq == 1 {
                // C dispatches directly to p7_SingleBuilder: it uses the
                // sequence, without RF or MSA annotations and cutoffs.
                msa.validate_digitizable(&self.alphabet)?;
                builder::check_msa_shape(msa, &self.alphabet)?;
                return self
                    .build_single(builder, msa, false)
                    .map(|hmm| (hmm, None));
            }
        }
        self.build_model(msa, save_processed)
    }

    /// C: the `--singlemx` branch of hmmbuild.c `usual_master`
    /// (`esl_sq_FetchFromMSA`, `p7_SingleBuilder`, `eff_nseq = 1`).
    fn build_single(&self, b: &Builder, msa: &Msa, copy_annotations: bool) -> HmmerResult<Hmm> {
        let abc = &self.alphabet;
        let row = msa.aseq.first().map(Vec::as_slice).unwrap_or(&[]);
        let mut dsq = vec![DSQ_SENTINEL];
        for &sym in row {
            if matches!(sym, b'-' | b'.' | b'_' | b'~') || sym.is_ascii_whitespace() {
                continue;
            }
            let code = abc.digitize_symbol(sym);
            if code == DSQ_IGNORED || !abc.is_residue(code) {
                return Err(HmmerError::Format(format!(
                    "single-sequence alignment contains non-residue '{}'",
                    sym as char
                )));
            }
            dsq.push(code);
        }
        if dsq.len() == 1 {
            return Err(HmmerError::Format(
                "single-sequence alignment has no residues".into(),
            ));
        }
        dsq.push(DSQ_SENTINEL);
        let name = msa.sqname.first().map_or("", String::as_str);
        let mut hmm = b
            .single_builder(name, &dsq, dsq.len() - 2, abc, &self.background)
            .map_err(HmmerError::General)?;
        hmm.eff_nseq = 1.0;
        if copy_annotations {
            if let Some(acc) = &msa.acc {
                hmm.acc = Some(acc.clone());
                hmm.flags |= P7H_ACC;
            }
            if let Some(desc) = &msa.desc {
                hmm.desc = Some(desc.trim_end().to_string()); // p7_hmm_SetDescription chops
                hmm.flags |= P7H_DESC;
            }
        }
        Ok(hmm)
    }

    /// C: the window-length part of p7_Builder (nucleotide models only).
    fn apply_window_length(&self, hmm: &mut Hmm) {
        if !matches!(
            self.alphabet.abc_type,
            AlphabetType::Dna | AlphabetType::Rna
        ) {
            return;
        }
        if let Some(w) = self.options.window_length {
            hmm.max_length = w.min(i32::MAX as usize) as i32;
        } else if let Some(beta) = self.options.window_beta {
            if beta == 0.0 {
                hmm.max_length = hmm.m.saturating_mul(4).min(i32::MAX as usize) as i32;
            } else {
                builder::set_max_length_from_beta(hmm, beta);
            }
        }
    }

    /// Write the alignment as `hmmbuild -O` resaves it: Stockholm with the
    /// model's consensus columns marked (`#=GC RF`), fragments and inserts
    /// as the builder saw them, and the relative sequence weights.
    ///
    /// C: the `postmsa` p7_Builder returns, written by
    /// `esl_msafile_Write(.., eslMSAFILE_STOCKHOLM)` in hmmbuild.c.
    pub fn write_processed_alignment(&self, out: &mut dyn Write, msa: &Msa) -> HmmerResult<()> {
        msa.validate_digitizable(&self.alphabet)?;
        builder::check_msa_shape(msa, &self.alphabet)?;
        let abc = &self.alphabet;
        let hand = self.hand();
        let weighting = self.options.weighting;
        let fragthresh = self.options.fragment_threshold;
        let weights = builder::alignment_weights(msa, abc, hand, weighting);
        let model_mask = builder::weighted_model_mask(
            msa,
            abc,
            self.symfrac(),
            f64::from(fragthresh),
            hand,
            &weights,
        );
        let (rf, aseq) = builder::tracealigned_post_msa_rows(msa, abc, &model_mask, fragthresh)?;
        let full = builder::processed_stockholm(msa, rf, aseq, weights, weighting);
        msa::write_stockholm_full(out, &full, 200, None)?;
        Ok(())
    }
}

/// C: apply_fixed_gap_params (hmmer/src/hmmbuild.c)
fn apply_fixed_gap_params(hmm: &mut Hmm, popen: Option<f64>, pextend: Option<f64>) {
    use crate::hmm::{DD, DM, II, IM, MD, MI, MM};
    let m = hmm.m;
    for t in hmm.t.iter_mut().take(m + 1) {
        if let Some(popen) = popen {
            t[MM] = (1.0 - 2.0 * popen) as f32;
            t[MI] = popen as f32;
            t[MD] = popen as f32;
        }
        if let Some(pextend) = pextend {
            t[IM] = (1.0 - pextend) as f32;
            t[II] = pextend as f32;
            t[DM] = (1.0 - pextend) as f32;
            t[DD] = pextend as f32;
        }
    }
    if let Some(last) = hmm.t.get_mut(m) {
        if let Some(popen) = popen {
            last[MM] = (1.0 - popen) as f32;
        }
        last[MD] = 0.0;
        last[DM] = 1.0;
        last[DD] = 0.0;
    }
}

/// C: p7_MeanMatchRelativeEntropy (hmmer/src/p7_hmm.c)
///
/// Mean relative entropy of the match emissions against the background, in
/// bits per position (hmmbuild's `re/pos` column).
pub fn mean_match_relative_entropy(hmm: &Hmm, bg: &Bg) -> f32 {
    let mut sum = 0.0_f32;
    for node in 1..=hmm.m {
        for x in 0..hmm.abc_k {
            let (Some(&p), Some(&f)) = (hmm.mat.get(node).and_then(|r| r.get(x)), bg.f.get(x))
            else {
                continue;
            };
            if p > 0.0 && f > 0.0 {
                sum += p * c_log_f64((p / f) as f64) as f32 * (ESL_CONST_LOG2R as f32);
            }
        }
    }
    sum / hmm.m as f32
}
