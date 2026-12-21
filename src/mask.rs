//! Model masks on alignments: the library form of `alimask`.
//!
//! `alimask` marks alignment columns in a model mask (`#=GC MM`), so that
//! `hmmbuild` gives those positions background emission probabilities. The
//! columns are chosen by alignment coordinates or by model coordinates, which
//! need the alignment-column position of each model state:
//! [`model_columns`]. Set the mask on an alignment with
//! `msa.mm = Some(mask)`.

use crate::alphabet::{Alphabet, AlphabetType};
use crate::builder::{self, RelativeWeighting};
use crate::errors::{HmmerError, HmmerResult};
use crate::model_build::Architecture;
use crate::msa::Msa;

/// How model states are assigned to alignment columns, as for `hmmbuild`;
/// `Default` equals the `alimask` defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ModelColumnOptions {
    /// `--symfrac` (default 0.5) or `--hand` (reference annotation).
    pub architecture: Architecture,
    /// `--fragthresh` (default 0.5).
    pub fragment_threshold: f32,
    /// Relative weighting (`--wpb` default, `--wgsc`, `--wblosum`,
    /// `--wnone`, `--wgiven`).
    pub weighting: RelativeWeighting,
}

impl Default for ModelColumnOptions {
    fn default() -> Self {
        Self {
            architecture: Architecture::Fast { symfrac: 0.5 },
            fragment_threshold: 0.5,
            weighting: RelativeWeighting::PositionBased,
        }
    }
}

/// The 1-based alignment column of each model state (index 0 is state 1),
/// as the model `hmmbuild` would build from `msa` has them. `alphabet` is
/// not used with [`Architecture::Hand`].
///
/// C: the model-coordinate setup of alimask.c (`p7_builder` architecture
/// selection on the alignment, then the column map).
pub fn model_columns(
    msa: &Msa,
    alphabet: AlphabetType,
    options: &ModelColumnOptions,
) -> HmmerResult<Vec<usize>> {
    model_columns_and_weights(
        msa,
        alphabet,
        options,
        f64::from(options.fragment_threshold),
        false,
    )
    .map(|(columns, _)| columns)
}

pub(crate) fn model_columns_and_weights(
    msa: &Msa,
    alphabet: AlphabetType,
    options: &ModelColumnOptions,
    fragment_threshold: f64,
    retain_weights: bool,
) -> HmmerResult<(Vec<usize>, Option<Vec<f64>>)> {
    match options.architecture {
        Architecture::Hand => {
            let Some(rf) = &msa.rf else {
                return Err(HmmerError::Format(
                    "Model file does not contain an RF line, required for --hand.".into(),
                ));
            };
            let columns: Vec<usize> = rf
                .iter()
                .enumerate()
                .filter_map(|(i, &c)| (!matches!(c, b'.' | b'-' | b'_')).then_some(i + 1))
                .collect();
            if columns.is_empty() {
                return Err(HmmerError::Format(
                    "alimask --hand requires at least one RF consensus column".into(),
                ));
            }
            let weights = if retain_weights && options.weighting != RelativeWeighting::Given {
                let abc = Alphabet::new(alphabet)?;
                Some(builder::alignment_weights(
                    msa,
                    &abc,
                    true,
                    options.weighting,
                ))
            } else {
                None
            };
            Ok((columns, weights))
        }
        Architecture::Fast { symfrac } => {
            if alphabet == AlphabetType::Unknown {
                return Err(HmmerError::Alphabet("alphabet is unknown".into()));
            }
            let abc = Alphabet::new(alphabet)?;
            msa.validate_digitizable(&abc)?;
            builder::check_msa_shape(msa, &abc)?;
            let weights = builder::alignment_weights(msa, &abc, false, options.weighting);
            let columns: Vec<usize> = builder::weighted_model_mask(
                msa,
                &abc,
                symfrac,
                fragment_threshold,
                false,
                &weights,
            )
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (c == b'x').then_some(i + 1))
            .collect();
            if columns.is_empty() {
                return Err(HmmerError::Format(
                    "alimask could not infer any model consensus columns".into(),
                ));
            }
            let weights = (retain_weights && options.weighting != RelativeWeighting::Given)
                .then_some(weights);
            Ok((columns, weights))
        }
    }
}

/// C: none (Rust-only)
///
/// Translate 1-based inclusive model ranges into alignment ranges
/// (`alimask --modelrange`), using `columns` from [`model_columns`].
pub fn model_ranges_to_alignment(
    ranges: &[(usize, usize)],
    columns: &[usize],
) -> HmmerResult<Vec<(usize, usize)>> {
    ranges
        .iter()
        .map(|&(start, end)| {
            if start == 0 {
                return Err(HmmerError::InvalidArg(
                    "Mask ranges can not start before position 1; start 0 is invalid".into(),
                ));
            }
            check_range_order(start, end)?;
            match (columns.get(start - 1), columns.get(end.wrapping_sub(1))) {
                (Some(&a), Some(&b)) if end >= 1 => Ok((a, b)),
                _ => Err(HmmerError::InvalidArg(format!(
                    "Maximum model mask range {} exceeds model length {}",
                    end,
                    columns.len()
                ))),
            }
        })
        .collect()
}

/// C: none (Rust-only)
///
/// The model states whose columns fall in the 1-based inclusive alignment
/// range (`alimask --ali2model`): `Some(((first column, last column),
/// (first state, last state)))`, or `None` when no state maps there.
pub fn alignment_range_to_model(
    range: (usize, usize),
    columns: &[usize],
) -> Option<((usize, usize), (usize, usize))> {
    let (start, end) = range;
    let inside = |&c: &usize| c >= start && c <= end;
    let first = columns.iter().position(inside)?;
    let last = columns.iter().rposition(inside).unwrap_or(first);
    Some(((columns[first], columns[last]), (first + 1, last + 1)))
}

/// A model mask of `alen` columns with the 1-based inclusive `ranges` set to
/// `m`, starting from `base` (an existing mask, `alimask --appendmask`) or
/// from all `.`.
///
/// C: the mask construction of alimask.c.
pub fn range_mask(
    alen: usize,
    ranges: &[(usize, usize)],
    base: Option<&[u8]>,
) -> HmmerResult<Vec<u8>> {
    let mut mask = match base {
        Some(b) if b.len() == alen => b.to_vec(),
        _ => vec![b'.'; alen],
    };
    for &(start, end) in ranges {
        if start == 0 {
            return Err(HmmerError::InvalidArg(
                "Mask ranges can not start before position 1; start 0 is invalid".into(),
            ));
        }
        check_range_order(start, end)?;
        if end > alen {
            return Err(HmmerError::InvalidArg(format!(
                "Maximum mask range {end} exceeds alignment length {alen}"
            )));
        }
        for c in &mut mask[start - 1..end] {
            *c = b'm';
        }
    }
    Ok(mask)
}

/// C: the range check in alimask.c `main` ("<from> can not be larger than
/// <to>").
fn check_range_order(start: usize, end: usize) -> HmmerResult<()> {
    if start > end {
        return Err(HmmerError::InvalidArg(format!(
            "In range ({start}..{end}) <from> can not be larger than <to>"
        )));
    }
    Ok(())
}
