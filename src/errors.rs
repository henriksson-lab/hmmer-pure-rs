//! HMMER error types, mirroring Easel's eslOK/eslFAIL/eslERANGE system.

use thiserror::Error;

/// HMMER/Easel return status codes, mirroring the C enum `eslOK`/`eslFAIL`/...
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    /// Success.
    Ok = 0,
    /// Generic failure.
    Fail = 1,
    /// End of line reached.
    Eol = 2,
    /// End of file reached.
    Eof = 3,
    /// Requested item not found.
    Enotfound = 4,
    /// File format error.
    Eformat = 5,
    /// Multiple matches when one was expected.
    Eambiguous = 6,
    /// Duplicate name encountered.
    Edupname = 7,
    /// Incompatible objects (e.g. alphabet mismatch).
    Eincompat = 8,
    /// Invalid input/argument.
    Einval = 9,
    /// Syntax error in parsed input.
    Esyntax = 10,
    /// Numeric range error (e.g. integer overflow).
    Erange = 16,
    /// No result produced (e.g. empty MSA after filtering).
    Enoresult = 17,
}

/// Top-level HMMER error type, used as the `Err` variant of `HmmerResult`.
///
/// Library functions report every failure through this type; they do not
/// panic or exit. New variants may be added, so match with a wildcard arm.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HmmerError {
    /// Generic/uncategorized error with a free-form message.
    #[error("HMMER error: {0}")]
    General(String),

    /// Filesystem or I/O error from `std::io`.
    #[error("File I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// File or stream format error (e.g. bad HMM file header).
    #[error("Format error: {0}")]
    Format(String),

    /// Requested item (HMM, sequence, key, ...) was not found.
    #[error("Not found: {0}")]
    NotFound(String),

    /// Numeric value outside its allowed range.
    #[error("Value out of range: {0}")]
    Range(String),

    /// Operation produced no result (analog of `eslENORESULT`).
    #[error("No result")]
    NoResult,

    /// Memory allocation failure.
    #[error("Allocation error")]
    Alloc,

    /// Invalid argument (analog of `eslEINVAL`).
    #[error("Invalid argument: {0}")]
    InvalidArg(String),

    /// Wrong, unknown or mismatched alphabet, or a residue that is not legal
    /// in the alphabet (analog of `eslEINCOMPAT` for alphabets).
    #[error("Alphabet error: {0}")]
    Alphabet(String),

    /// The model lacks E-value calibration parameters required by the
    /// operation; calibrate it (e.g. with `calibrate`) first.
    #[error("Model is not calibrated: {0}")]
    NotCalibrated(String),

    /// A requested model-specific bit-score cutoff (GA, TC or NC) is not set
    /// in the model.
    #[error("Missing cutoff: {0}")]
    MissingCutoff(String),

    /// The operation is not available on this platform or build (for
    /// example, a SIMD path the CPU does not support).
    #[error("Unsupported: {0}")]
    Unsupported(String),

    /// An alignment file could not be opened or read: Easel's message, the
    /// file, the format and the line (see [`crate::msa::MsaFile`]).
    #[error("{0}")]
    MsaFile(Box<crate::msa::MsaFileError>),

    /// A sequence file could not be opened or read: Easel's message, the
    /// file, the format and the line (see [`crate::sequence::SeqFile`]).
    #[error("{0}")]
    SeqFile(Box<crate::sequence::SeqFileError>),

    /// An internal invariant was violated. This indicates a bug in the
    /// library and is reported instead of panicking.
    #[error("Internal error (please report): {0}")]
    Internal(String),
}

/// Convenience alias: `Result<T, HmmerError>`.
pub type HmmerResult<T> = Result<T, HmmerError>;
