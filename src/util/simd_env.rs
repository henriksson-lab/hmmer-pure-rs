//! Processor-specific floating point setup matching HMMER's `impl_Init()`.
//!
//! C HMMER calls `impl_Init()` once at the top of each program's `main` and
//! of each worker thread, so every comparison runs with subnormal numbers
//! flushed to zero. The scores this crate reports depend on that mode, so the
//! library enters it around every scoring call with a [`FlushToZeroGuard`],
//! which restores the caller's floating point mode when it is dropped. Threads
//! the library does not own (the caller's thread, rayon's global pool, a pool
//! the caller installed) are therefore left as they were found; only the
//! worker pools the library builds itself keep the mode for their lifetime.

use std::marker::PhantomData;

/// Saved processor floating point control state.
#[cfg(target_arch = "aarch64")]
type ControlWord = u64;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
type ControlWord = u32;
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
type ControlWord = ();

/// Enable the SSE floating point mode used by C HMMER (`impl_Init`) on the
/// calling thread, permanently.
///
/// On x86/x86_64, sets MXCSR flush-to-zero (FTZ) and denormals-are-zero (DAZ)
/// so subnormals are treated as zero. On aarch64, sets FPCR.FZ, which flushes
/// subnormal inputs and outputs alike, so the SSE kernels (run there over NEON,
/// see `simd::sse`) round exactly as they do on x86. No-op elsewhere.
///
/// The mode is never restored: every later floating point operation on this
/// thread, including code outside this crate, flushes subnormals to zero.
/// That is what a HMMER program wants in `main` or in a worker thread it owns
/// (the CLI does this). The library's own scoring entry points do not need
/// it; they enter the mode with a [`FlushToZeroGuard`] and restore the
/// caller's mode afterwards. Prefer the guard when you need the mode for a
/// bounded piece of work on a thread you do not own.
pub fn init() {
    // SAFETY: only sets the per-thread flush-to-zero mode bits; see the
    // functions.
    unsafe { write_control(flush_zero_word(read_control())) };
}

/// RAII guard that enables HMMER's floating point mode (see [`init`]) on the
/// current thread and restores the previous mode when dropped.
///
/// Guards nest: an inner guard restores the mode the outer one set. The
/// guard is tied to the thread that created it (it is neither `Send` nor
/// `Sync`), since the control register it saves is per thread.
#[must_use = "the floating point mode is restored as soon as the guard is dropped"]
pub struct FlushToZeroGuard {
    saved: ControlWord,
    // Per-thread register state: keep the guard on its thread.
    _not_send: PhantomData<*const ()>,
}

impl FlushToZeroGuard {
    /// C: impl_Init (hmmer/src/impl_sse/impl_sse.h), scoped
    ///
    /// Save the current floating point mode and enable flush-to-zero.
    pub fn enter() -> Self {
        let saved = read_control();
        // SAFETY: only sets the per-thread flush-to-zero mode bits.
        unsafe { write_control(flush_zero_word(saved)) };
        Self {
            saved,
            _not_send: PhantomData,
        }
    }
}

impl Default for FlushToZeroGuard {
    fn default() -> Self {
        Self::enter()
    }
}

impl Drop for FlushToZeroGuard {
    fn drop(&mut self) {
        // SAFETY: writes back the exact control word this thread had when
        // the guard was created.
        unsafe { write_control(self.saved) };
    }
}

impl std::fmt::Debug for FlushToZeroGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlushToZeroGuard").finish_non_exhaustive()
    }
}

/// `word` with the flush-to-zero mode bits set.
#[cfg(target_arch = "aarch64")]
fn flush_zero_word(word: ControlWord) -> ControlWord {
    const FPCR_FZ: u64 = 1 << 24;
    word | FPCR_FZ
}

/// `word` with the flush-to-zero mode bits set.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn flush_zero_word(word: ControlWord) -> ControlWord {
    const MXCSR_DAZ: u32 = 1 << 6;
    const MXCSR_FTZ: u32 = 1 << 15;
    word | MXCSR_DAZ | MXCSR_FTZ
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
fn flush_zero_word(word: ControlWord) -> ControlWord {
    word
}

/// Read FPCR on aarch64.
#[cfg(target_arch = "aarch64")]
fn read_control() -> ControlWord {
    let fpcr: u64;
    // SAFETY: reading FPCR has no side effects.
    unsafe {
        std::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags))
    };
    fpcr
}

/// Write FPCR on aarch64.
///
/// # Safety
///
/// `fpcr` must be a value read from FPCR, optionally with only the FZ bit
/// changed, so no other rounding or trap mode changes under the compiler.
#[cfg(target_arch = "aarch64")]
unsafe fn write_control(fpcr: ControlWord) {
    // SAFETY: a per-thread processor mode change; see the function contract.
    unsafe {
        std::arch::asm!("msr fpcr, {}", in(reg) fpcr, options(nomem, nostack, preserves_flags))
    };
}

/// Read MXCSR on x86/x86_64.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn read_control() -> ControlWord {
    let mut csr = 0u32;
    // SAFETY: stmxcsr stores the 32-bit MXCSR into the local we point at.
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags)) };
    csr
}

/// Write MXCSR on x86/x86_64.
///
/// # Safety
///
/// `csr` must be a value read from MXCSR, optionally with only the FTZ and
/// DAZ bits changed, so no other rounding or exception mask changes under
/// the compiler.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn write_control(csr: ControlWord) {
    // SAFETY: a per-thread processor mode change; see the function contract.
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack, preserves_flags)) };
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
fn read_control() -> ControlWord {}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn write_control(_word: ControlWord) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_restores_and_nests() {
        let before = read_control();
        {
            let _outer = FlushToZeroGuard::enter();
            let set = read_control();
            assert_eq!(set, flush_zero_word(before));
            {
                let _inner = FlushToZeroGuard::enter();
                assert_eq!(read_control(), set);
            }
            assert_eq!(read_control(), set);
        }
        assert_eq!(read_control(), before);
    }
}
