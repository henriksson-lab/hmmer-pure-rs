//! Profile HMMs built from a single query sequence, as `phmmer`, `jackhmmer`
//! (first round) and `nhmmer` (sequence queries) build them: a substitution
//! score matrix gives the match emissions, two gap probabilities the
//! transitions, and the model is calibrated for E-values.

use std::path::PathBuf;

use crate::alphabet::{Alphabet, AlphabetType};
use crate::bg::Bg;
use crate::builder::Builder;
use crate::calibrate::CalibrationConfig;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::Hmm;
use crate::sequence::Sequence;
use crate::util::scorematrix::ScoreMatrix;

/// Where the substitution score matrix comes from.
#[derive(Debug, Clone)]
pub enum ScoreMatrixSource {
    /// A built-in matrix by name (`--mx`): `BLOSUM62` (protein default),
    /// `BLOSUM45`, `BLOSUM50`, `BLOSUM80`, `BLOSUM90`, `PAM30`, `PAM70`,
    /// `PAM120`, `PAM240` for protein; `DNA1` (nucleotide default).
    Builtin(String),
    /// A matrix already parsed, e.g. with [`ScoreMatrix::read`].
    Matrix(ScoreMatrix),
    /// A matrix file (`--mxfile`).
    File(PathBuf),
}

/// How a query sequence becomes a model; `Default` equals the `phmmer`
/// defaults (BLOSUM62, gap open 0.02, gap extend 0.4).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SequenceScoring {
    /// Substitution score matrix (`--mx` / `--mxfile`).
    pub matrix: ScoreMatrixSource,
    /// Gap-open probability (`--popen`), in `[0, 0.5)`.
    pub popen: f64,
    /// Gap-extend probability (`--pextend`), in `[0, 1)`.
    pub pextend: f64,
    /// Simulation sizes for E-value calibration (`--EmL` ... `--Eft`).
    pub calibration: CalibrationConfig,
    /// Background residue frequencies the score system and the model are
    /// built against (nhmmer `--bgfile`); `None` uses the default.
    pub background: Option<Bg>,
}

impl Default for SequenceScoring {
    fn default() -> Self {
        Self::protein()
    }
}

impl SequenceScoring {
    /// C: none (Rust-only)
    ///
    /// Protein defaults (`phmmer`, `jackhmmer`): BLOSUM62, 0.02, 0.4.
    pub fn protein() -> Self {
        let (popen, pextend) = Builder::default_gap_probs(AlphabetType::Amino);
        Self {
            matrix: ScoreMatrixSource::Builtin("BLOSUM62".into()),
            popen,
            pextend,
            calibration: CalibrationConfig::default(),
            background: None,
        }
    }

    /// C: none (Rust-only)
    ///
    /// Nucleotide defaults (`nhmmer` with a sequence query): DNA1, 0.03125,
    /// 0.75.
    pub fn nucleotide() -> Self {
        let (popen, pextend) = Builder::default_gap_probs(AlphabetType::Dna);
        Self {
            matrix: ScoreMatrixSource::Builtin("DNA1".into()),
            popen,
            pextend,
            calibration: CalibrationConfig::default(),
            background: None,
        }
    }

    /// C: none (Rust-only)
    ///
    /// Check that every value is in its valid range.
    pub fn validate(&self) -> HmmerResult<()> {
        if !(0.0..0.5).contains(&self.popen) {
            return Err(HmmerError::InvalidArg(
                "popen must be >= 0 and < 0.5".into(),
            ));
        }
        if !(0.0..1.0).contains(&self.pextend) {
            return Err(HmmerError::InvalidArg(
                "pextend must be >= 0 and < 1".into(),
            ));
        }
        self.calibration.validate()
    }
}

/// Builds calibrated models from query sequences with one score system.
///
/// C: `p7_builder_Create` + `p7_builder_LoadScoreSystem` /
/// `p7_builder_SetScoreSystem` once, then `p7_SingleBuilder` per query
/// (hmmer/src/phmmer.c).
#[derive(Debug, Clone)]
pub struct SequenceModelBuilder {
    builder: Builder,
    alphabet: Alphabet,
    background: Bg,
    /// An invalid [`Self::with_window`] setting, reported by [`Self::build`].
    window_error: Option<&'static str>,
}

impl SequenceModelBuilder {
    /// C: none (Rust-only)
    ///
    /// Prepare the score system. `seed` seeds calibration (0 = arbitrary);
    /// the search commands pass their `--seed`.
    ///
    /// A matrix that does not fit the alphabet, or has no probabilistic
    /// interpretation, returns [`HmmerError::InvalidArg`].
    pub fn new(alphabet: AlphabetType, scoring: &SequenceScoring, seed: u32) -> HmmerResult<Self> {
        scoring.validate()?;
        if alphabet == AlphabetType::Unknown {
            return Err(HmmerError::Alphabet("query alphabet is unknown".into()));
        }
        let abc = Alphabet::new(alphabet)?;
        let bg = match &scoring.background {
            Some(bg) if bg.f.len() != abc.k => {
                return Err(HmmerError::Alphabet(
                    "background does not match the query alphabet".into(),
                ))
            }
            Some(bg) => bg.clone(),
            None => Bg::new(&abc),
        };
        let mut builder = Builder::new(alphabet)
            .with_seed(seed)
            .with_calibration(scoring.calibration);
        let (popen, pextend) = (scoring.popen, scoring.pextend);
        match &scoring.matrix {
            ScoreMatrixSource::Builtin(name) => {
                builder.load_score_system(name, popen, pextend, &bg, &abc)
            }
            ScoreMatrixSource::Matrix(m) => {
                if m.abc_type != alphabet || m.kp != abc.kp {
                    return Err(HmmerError::Alphabet(
                        "score matrix alphabet does not match the query alphabet".into(),
                    ));
                }
                builder.set_score_system_from_matrix(m.clone(), popen, pextend, &bg, &abc)
            }
            ScoreMatrixSource::File(path) => {
                builder.set_score_system(Some(path), popen, pextend, &bg, &abc)
            }
        }
        .map_err(HmmerError::InvalidArg)?;
        Ok(Self {
            builder,
            alphabet: abc,
            background: bg,
            window_error: None,
        })
    }

    /// C: none (Rust-only)
    ///
    /// The alphabet queries must be digitized with.
    pub fn alphabet(&self) -> &Alphabet {
        &self.alphabet
    }

    pub(crate) fn background(&self) -> &Bg {
        &self.background
    }

    /// C: none (Rust-only)
    ///
    /// Set nucleotide window settings (`--w_length`, `--w_beta`); see
    /// [`Builder::with_window`]. No effect on protein models.
    ///
    /// A window length of 3 or less, or a beta outside `[0, 1]` (NaN
    /// included), makes [`Self::build`] return [`HmmerError::InvalidArg`].
    pub fn with_window(mut self, w_len: Option<i32>, w_beta: Option<f64>) -> Self {
        self.window_error = if w_len.is_some_and(|w| w <= 3) {
            Some("window length must be greater than 3")
        } else if w_beta.is_some_and(|b| !(0.0..=1.0).contains(&b)) {
            Some("window beta must be in [0, 1]")
        } else {
            None
        };
        self.builder = self.builder.with_window(w_len, w_beta);
        self
    }

    /// Build and calibrate the model for `query`, named after it.
    ///
    /// C: p7_SingleBuilder (hmmer/src/p7_builder.c). An empty query or an
    /// invalid window setting returns [`HmmerError::InvalidArg`]; calibration failures return
    /// [`HmmerError::General`].
    pub fn build(&self, query: &Sequence) -> HmmerResult<Hmm> {
        if let Some(message) = self.window_error {
            return Err(HmmerError::InvalidArg(message.into()));
        }
        crate::search::validate_target(query, &self.alphabet)?;
        if query.n == 0 {
            // phmmer.c/jackhmmer.c skip zero-length queries; a model needs
            // at least one residue.
            return Err(HmmerError::InvalidArg("query sequence is empty".into()));
        }
        self.builder
            .single_builder(
                &query.name,
                &query.dsq,
                query.n,
                &self.alphabet,
                &self.background,
            )
            .map_err(HmmerError::General)
    }
}
