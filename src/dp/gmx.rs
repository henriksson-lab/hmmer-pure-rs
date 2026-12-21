//! P7_GMX - Generic DP matrix for Forward, Backward, Viterbi.
//! Direct port of p7_gmx.c.

use crate::errors::{HmmerError, HmmerResult};

// DP cell state indices
pub const P7G_M: usize = 0; // Match
pub const P7G_I: usize = 1; // Insert
pub const P7G_D: usize = 2; // Delete
pub const P7G_NSCELLS: usize = 3;

// Special state indices
pub const P7G_E: usize = 0;
pub const P7G_N: usize = 1;
pub const P7G_J: usize = 2;
pub const P7G_B: usize = 3;
pub const P7G_C: usize = 4;
pub const P7G_NXCELLS: usize = 5;

/// Generic DP matrix with boundary row and column 0.
///
/// Allocate with [`Gmx::try_new`] and resize with [`Gmx::try_grow_to`].
/// Sequence residues use rows `1..=l`; model match states use columns
/// `1..=m`. Read cells with [`Gmx::cell`] and [`Gmx::special`]; the DP
/// routines check that a matrix fits before writing to it.
/// Values are log scores in nats after Forward/Backward/Viterbi, linear
/// probabilities after posterior decoding, and expected counts after OA.
/// The matrix itself does not enforce or convert between these meanings.
#[derive(Debug)]
pub struct Gmx {
    pub m: usize,
    pub l: usize,
    alloc_w: usize, // M+1
    alloc_r: usize, // L+1

    /// DP cells: dp_mem[i * alloc_w * NSCELLS + k * NSCELLS + s]
    pub dp_mem: Vec<f32>,
    /// Row pointers: offsets into dp_mem for each row i
    row_offsets: Vec<usize>,
    /// Special state scores: xmx[i * NXCELLS + s]
    pub xmx: Vec<f32>,
}

impl Gmx {
    /// Allocate a DP matrix for a model of up to `alloc_m` match states and a
    /// target of up to `alloc_l` residues (boundary row and column 0 are
    /// added). Counterpart of `p7_gmx_Create`.
    ///
    /// Initial cells are negative infinity and the active dimensions `m`
    /// and `l` start at zero. Returns [`HmmerError::Range`] if the matrix
    /// size overflows the address space.
    pub fn try_new(alloc_m: usize, alloc_l: usize) -> HmmerResult<Self> {
        Self::check_alloc(alloc_m, alloc_l)?;
        Ok(Self::new(alloc_m, alloc_l))
    }

    /// Make room for a model of `m` match states and a target of `l`
    /// residues, reallocating with negative-infinity cells if needed. Counterpart of
    /// `p7_gmx_GrowTo`. Prior contents are invalidated; the active dimensions
    /// are reset to zero. Returns [`HmmerError::Range`], leaving the matrix
    /// unchanged, if the size overflows the address space.
    pub fn try_grow_to(&mut self, m: usize, l: usize) -> HmmerResult<()> {
        Self::check_alloc(
            m.max(self.alloc_w.saturating_sub(1)),
            l.max(self.alloc_r.saturating_sub(1)),
        )?;
        self.grow_to(m, l);
        Ok(())
    }

    /// C: none (Rust-only)
    ///
    /// Check that an `alloc_m` by `alloc_l` matrix fits in memory limits.
    fn check_alloc(alloc_m: usize, alloc_l: usize) -> HmmerResult<()> {
        let cells = alloc_m
            .checked_add(1)
            .zip(alloc_l.checked_add(1))
            .and_then(|(w, r)| w.checked_mul(P7G_NSCELLS)?.max(P7G_NXCELLS).checked_mul(r))
            .filter(|&c| c <= isize::MAX as usize / std::mem::size_of::<f32>());
        if cells.is_none() {
            return Err(HmmerError::Range(
                "DP matrix size overflows the address space".into(),
            ));
        }
        Ok(())
    }

    /// C: none (Rust-only)
    ///
    /// Check that rows `0..=l` and columns `0..=m` are allocated, so the DP
    /// routines can index them without bounds failures.
    pub(crate) fn check_fits(&self, m: usize, l: usize) -> HmmerResult<()> {
        let rows = l.checked_add(1);
        let dp_cells = rows
            .and_then(|r| r.checked_mul(self.alloc_w))
            .and_then(|c| c.checked_mul(P7G_NSCELLS));
        let x_cells = rows.and_then(|r| r.checked_mul(P7G_NXCELLS));
        let fits = m < self.alloc_w
            && l < self.alloc_r
            && self.row_offsets.len() >= self.alloc_r
            && dp_cells.is_some_and(|c| c <= self.dp_mem.len())
            && x_cells.is_some_and(|c| c <= self.xmx.len());
        if fits {
            Ok(())
        } else {
            Err(HmmerError::InvalidArg(format!(
                "DP matrix is too small for {m} model nodes and {l} residues"
            )))
        }
    }

    /// Value of core cell `state` (`P7G_M`, `P7G_I` or `P7G_D`) at row `i`,
    /// model node `k`, or `None` outside the allocated matrix.
    pub fn cell(&self, i: usize, k: usize, state: usize) -> Option<f32> {
        if state >= P7G_NSCELLS || k >= self.alloc_w {
            return None;
        }
        let row = *self.row_offsets.get(i)?;
        self.dp_mem.get(row + k * P7G_NSCELLS + state).copied()
    }

    /// Value of special cell `s` (`P7G_E`, `P7G_N`, `P7G_J`, `P7G_B` or
    /// `P7G_C`) at row `i`, or `None` outside the allocated matrix.
    pub fn special(&self, i: usize, s: usize) -> Option<f32> {
        if s >= P7G_NXCELLS {
            return None;
        }
        self.xmx.get(i.checked_mul(P7G_NXCELLS)? + s).copied()
    }

    /// Allocate a new generic DP matrix sized for a model up to `alloc_m` and
    /// a sequence up to `alloc_l`. Reusable and resizable via [`Gmx::grow_to`].
    /// Counterpart of `p7_gmx_Create`.
    ///
    /// `alloc_m` counts model match states; `alloc_l` counts target residues.
    /// Boundary row and column 0 are allocated automatically. Initial cell values
    /// are negative infinity, while active dimensions `m` and `l` start at zero.
    pub(crate) fn new(alloc_m: usize, alloc_l: usize) -> Self {
        let alloc_w = alloc_m + 1;
        let alloc_r = alloc_l + 1;

        let dp_mem = vec![f32::NEG_INFINITY; alloc_r * alloc_w * P7G_NSCELLS];
        let xmx = vec![f32::NEG_INFINITY; alloc_r * P7G_NXCELLS];

        let mut row_offsets = Vec::with_capacity(alloc_r);
        for i in 0..alloc_r {
            row_offsets.push(i * alloc_w * P7G_NSCELLS);
        }

        Gmx {
            m: 0,
            l: 0,
            alloc_w,
            alloc_r,
            dp_mem,
            row_offsets,
            xmx,
        }
    }

    /// Ensure the matrix is large enough for a model of size `m` and sequence of
    /// length `l`; reallocates with `-INFINITY` fill if needed. Any prior data is
    /// invalidated. Counterpart of `p7_gmx_GrowTo`.
    ///
    /// `m` counts model nodes and `l` target residues, excluding boundary cells.
    /// This resets active dimensions to zero even if no allocation is needed;
    /// existing cells are only reinitialized when allocation grows.
    pub(crate) fn grow_to(&mut self, m: usize, l: usize) {
        let new_w = m + 1;
        let new_r = l + 1;

        if new_w > self.alloc_w || new_r > self.alloc_r {
            self.alloc_w = new_w.max(self.alloc_w);
            self.alloc_r = new_r.max(self.alloc_r);

            self.dp_mem = vec![f32::NEG_INFINITY; self.alloc_r * self.alloc_w * P7G_NSCELLS];
            self.xmx = vec![f32::NEG_INFINITY; self.alloc_r * P7G_NXCELLS];

            self.row_offsets.resize(self.alloc_r, 0);
            for i in 0..self.alloc_r {
                self.row_offsets[i] = i * self.alloc_w * P7G_NSCELLS;
            }
        }
        self.m = 0;
        self.l = 0;
    }

    /// Like [`Gmx::grow_to`] but reallocations are zero-filled instead of
    /// `-INFINITY`. For callers that overwrite all active cells before reading.
    pub(crate) fn grow_to_zeroed(&mut self, m: usize, l: usize) {
        let new_w = m + 1;
        let new_r = l + 1;

        if new_w > self.alloc_w || new_r > self.alloc_r {
            self.alloc_w = new_w.max(self.alloc_w);
            self.alloc_r = new_r.max(self.alloc_r);

            self.dp_mem = vec![0.0; self.alloc_r * self.alloc_w * P7G_NSCELLS];
            self.xmx = vec![0.0; self.alloc_r * P7G_NXCELLS];

            self.row_offsets.resize(self.alloc_r, 0);
            for i in 0..self.alloc_r {
                self.row_offsets[i] = i * self.alloc_w * P7G_NSCELLS;
            }
        }
        self.m = 0;
        self.l = 0;
    }

    /// Match score `MMX(i, k)` at sequence position `i`, model node `k`.
    #[inline]
    pub(crate) fn mmx(&self, i: usize, k: usize) -> f32 {
        self.dp_mem[self.row_offsets[i] + k * P7G_NSCELLS + P7G_M]
    }

    /// Insert score `IMX(i, k)`.
    #[inline]
    pub(crate) fn imx(&self, i: usize, k: usize) -> f32 {
        self.dp_mem[self.row_offsets[i] + k * P7G_NSCELLS + P7G_I]
    }

    /// Delete score `DMX(i, k)`.
    #[inline]
    pub(crate) fn dmx(&self, i: usize, k: usize) -> f32 {
        self.dp_mem[self.row_offsets[i] + k * P7G_NSCELLS + P7G_D]
    }

    /// Special-state score `XMX(i, s)` (s in `{E, N, J, B, C}`).
    #[inline]
    pub(crate) fn xmx(&self, i: usize, s: usize) -> f32 {
        self.xmx[i * P7G_NXCELLS + s]
    }

    /// Store `MMX(i, k) = val`.
    #[inline]
    pub(crate) fn set_mmx(&mut self, i: usize, k: usize, val: f32) {
        let idx = self.row_offsets[i] + k * P7G_NSCELLS + P7G_M;
        self.dp_mem[idx] = val;
    }

    /// Store `IMX(i, k) = val`.
    #[inline]
    pub(crate) fn set_imx(&mut self, i: usize, k: usize, val: f32) {
        let idx = self.row_offsets[i] + k * P7G_NSCELLS + P7G_I;
        self.dp_mem[idx] = val;
    }

    /// Store `DMX(i, k) = val`.
    #[inline]
    pub(crate) fn set_dmx(&mut self, i: usize, k: usize, val: f32) {
        let idx = self.row_offsets[i] + k * P7G_NSCELLS + P7G_D;
        self.dp_mem[idx] = val;
    }

    /// Store `XMX(i, s) = val`.
    #[inline]
    pub(crate) fn set_xmx(&mut self, i: usize, s: usize, val: f32) {
        self.xmx[i * P7G_NXCELLS + s] = val;
    }

    /// Borrow the active core cells of two distinct rows for a DP update.
    pub(crate) fn core_rows_for_update(
        &mut self,
        previous: usize,
        current: usize,
        m: usize,
    ) -> (&[[f32; P7G_NSCELLS]], &mut [[f32; P7G_NSCELLS]]) {
        let previous_start = self.row_offsets[previous];
        let current_start = self.row_offsets[current];
        let cells = (m + 1) * P7G_NSCELLS;
        let (previous_cells, current_cells) = if previous < current {
            let (before, after) = self.dp_mem.split_at_mut(current_start);
            (
                &before[previous_start..previous_start + cells],
                &mut after[..cells],
            )
        } else {
            let (before, after) = self.dp_mem.split_at_mut(previous_start);
            (
                &after[..cells],
                &mut before[current_start..current_start + cells],
            )
        };
        (
            previous_cells.as_chunks().0,
            current_cells.as_chunks_mut().0,
        )
    }

    /// Reset bookkeeping so the matrix can be reused for a new calculation
    /// (allocation is preserved). Counterpart of `p7_gmx_Reuse`.
    ///
    /// Cell contents are retained; the next algorithm must initialize or
    /// overwrite them before reading.
    pub fn reuse(&mut self) {
        self.m = 0;
        self.l = 0;
    }

    /// Row width in matrix columns (= `alloc_m + 1`).
    #[inline]
    pub fn row_width(&self) -> usize {
        self.alloc_w
    }
}
