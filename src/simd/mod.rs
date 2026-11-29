//! SIMD kernels and their profile and matrix types.
//!
//! [`oprofile::OProfile`] and [`probmx::ProbMx`] are public, as are the
//! `unsafe` Forward/Backward parsers in [`fwd_filter`] and [`bck_filter`] and
//! the long-target SSV filter in [`ssv_longtarget`], whose `# Safety` sections
//! state their preconditions. The other kernels are internal to the crate;
//! use [`crate::Pipeline`] or the searchers to run them.

pub mod oprofile;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod optacc;
/// SSE2 intrinsics on x86_64, and the same intrinsics over NEON on aarch64; the
/// striped kernels below are written once against this.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod sse;

// Experimental wider-vector kernels, not wired into the pipeline.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub(crate) mod avx2_fwd;
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub(crate) mod avx2_msv;
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub(crate) mod avx2_vit;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod bck_filter;
pub(crate) mod fm_ssv;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod fwd_filter;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod msv_filter;
pub mod probmx;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod ssv_filter;
pub mod ssv_longtarget;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod vit_filter;

#[allow(dead_code)]
pub(crate) mod neon_fwd;
#[allow(dead_code)]
pub(crate) mod neon_msv;
#[allow(dead_code)]
pub(crate) mod neon_vit;

/// Build an 8-bit immediate shuffle mask for `_mm_shuffle_epi32` / `_mm_shufflelo_epi16`.
/// The four 2-bit fields select source lanes (z = high, w = low).
pub const fn shuffle_mask(z: u32, y: u32, x: u32, w: u32) -> i32 {
    ((z << 6) | (y << 4) | (x << 2) | w) as i32
}
