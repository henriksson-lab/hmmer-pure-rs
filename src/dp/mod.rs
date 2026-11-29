pub mod generic_backward;
pub mod generic_decoding;
pub mod generic_fwdback;
pub mod generic_msv;
pub mod generic_null2;
pub mod generic_optacc;
pub mod generic_stotrace;
pub mod generic_viterbi;
pub mod gmx;

use crate::alphabet::Dsq;
use crate::errors::{HmmerError, HmmerResult};
use crate::profile::Profile;
use gmx::Gmx;

/// C: none (Rust-only)
///
/// Check that `gm` has at least one node and score tables that fit its
/// `m` and alphabet, as the DP routines index them without further checks.
pub(crate) fn check_profile(gm: &Profile) -> HmmerResult<()> {
    if gm.m == 0 {
        return Err(HmmerError::InvalidArg(
            "profile has no match states; configure it with profile_config".into(),
        ));
    }
    gm.check_capacity(gm.m)
}

/// C: none (Rust-only)
///
/// Check the arguments shared by the sequence DP routines: a usable
/// profile, `dsq[0..=l]` present with residue codes below the profile's
/// `Kp` at `1..=l`, and a matrix `gx` that fits `gm.m` by `l`.
pub(crate) fn check_seq_args(dsq: &[Dsq], l: usize, gm: &Profile, gx: &Gmx) -> HmmerResult<()> {
    check_profile(gm)?;
    if l >= dsq.len() {
        return Err(HmmerError::InvalidArg(format!(
            "sequence length {l} needs {} digital-sequence entries, got {}",
            l.saturating_add(1),
            dsq.len()
        )));
    }
    if dsq[1..=l].iter().any(|&x| x as usize >= gm.abc_kp) {
        return Err(HmmerError::InvalidArg(
            "sequence has a residue code outside the profile's alphabet".into(),
        ));
    }
    gx.check_fits(gm.m, l)
}
