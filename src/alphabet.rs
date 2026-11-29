//! Biological sequence alphabets (DNA, RNA, amino acid).
//! Direct port of Easel's esl_alphabet.

use crate::errors::{HmmerError, HmmerResult};

/// Digital sequence residue type (unsigned 8-bit).
pub type Dsq = u8;

/// Sentinel value marking sequence boundaries in digital sequences.
/// Digital sequences are 1-based: `dsq[0]` = SENTINEL, `dsq[1..L]` = sequence, `dsq[L+1]` = SENTINEL.
pub const DSQ_SENTINEL: Dsq = 255;
pub const DSQ_ILLEGAL: Dsq = 254;
pub const DSQ_IGNORED: Dsq = 253;

/// Alphabet type codes (mirrors Easel's eslUNKNOWN/eslRNA/eslDNA/eslAMINO).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AlphabetType {
    /// Unknown/uninitialized alphabet.
    Unknown = 0,
    /// RNA alphabet: A,C,G,U + degeneracies.
    Rna = 1,
    /// DNA alphabet: A,C,G,T + degeneracies.
    Dna = 2,
    /// Amino acid alphabet: 20 canonical residues + degeneracies.
    Amino = 3,
}

// Canonical alphabet strings (ordering matters — matches Easel exactly)
const DNA_SYMS: &str = "ACGT-RYMKSWHBVDN*~";
const RNA_SYMS: &str = "ACGU-RYMKSWHBVDN*~";
const AMINO_SYMS: &str = "ACDEFGHIKLMNPQRSTVWY-BJZOUX*~";

/// A biological sequence alphabet.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Alphabet {
    pub abc_type: AlphabetType,
    /// Number of canonical residues (4 for DNA/RNA, 20 for amino)
    pub k: usize,
    /// Total alphabet size including gap, degeneracies, special symbols
    pub kp: usize,
    /// Symbol string: `sym[i]` is the character for digital code i
    pub sym: Vec<u8>,
    /// Input map: ASCII char -> digital code (128 entries)
    pub inmap: [Dsq; 128],
    /// Degeneracy matrix: `degen[code][canonical]` = true if canonical is part of code
    pub degen: Vec<Vec<bool>>,
    /// Number of canonical residues per code
    pub ndegen: Vec<usize>,
    /// Complement map (DNA/RNA only): `complement[code]` = complementary code
    pub complement: Option<Vec<Dsq>>,
}

impl Alphabet {
    /// Create one of the standard bio alphabets (DNA, RNA, or Amino).
    /// Counterpart to Easel's `esl_alphabet_Create()`.
    ///
    /// Returns [`HmmerError::Alphabet`] for [`AlphabetType::Unknown`]. Use
    /// [`Self::dna`], [`Self::rna`] or [`Self::amino`] when the type is known.
    pub fn new(abc_type: AlphabetType) -> HmmerResult<Self> {
        match abc_type {
            AlphabetType::Dna => Ok(Self::create_dna()),
            AlphabetType::Rna => Ok(Self::create_rna()),
            AlphabetType::Amino => Ok(Self::create_amino()),
            AlphabetType::Unknown => Err(HmmerError::Alphabet(
                "cannot create an alphabet of unknown type".to_string(),
            )),
        }
    }

    /// Convenience constructor for the standard DNA alphabet.
    pub fn dna() -> Self {
        Self::create_dna()
    }

    /// Convenience constructor for the standard RNA alphabet.
    pub fn rna() -> Self {
        Self::create_rna()
    }

    /// Convenience constructor for the standard amino acid alphabet.
    pub fn amino() -> Self {
        Self::create_amino()
    }

    /// Build the standard DNA alphabet (4 canonical + IUPAC degeneracies + complement).
    fn create_dna() -> Self {
        let sym = DNA_SYMS.as_bytes().to_vec();
        let k = 4;
        let kp = 18;
        let mut abc = Self::init(AlphabetType::Dna, k, kp, sym);
        // Synonyms (must come before SetCaseInsensitive)
        abc.set_equiv(b'U', b'T');
        abc.set_equiv(b'X', b'N');
        abc.set_equiv(b'I', b'A');
        abc.set_equiv(b'_', b'-');
        abc.set_equiv(b'.', b'-');
        abc.set_case_insensitive();
        abc.set_dna_degeneracies();
        abc.set_complement_dna();
        abc
    }

    /// Build the standard RNA alphabet (A,C,G,U + degeneracies + complement).
    fn create_rna() -> Self {
        let sym = RNA_SYMS.as_bytes().to_vec();
        let k = 4;
        let kp = 18;
        let mut abc = Self::init(AlphabetType::Rna, k, kp, sym);
        abc.set_equiv(b'T', b'U');
        abc.set_equiv(b'X', b'N');
        abc.set_equiv(b'I', b'A');
        abc.set_equiv(b'_', b'-');
        abc.set_equiv(b'.', b'-');
        abc.set_case_insensitive();
        abc.set_rna_degeneracies();
        abc.set_complement_rna();
        abc
    }

    /// Build the standard amino acid alphabet (20 canonical + B, J, Z, O, U, X).
    fn create_amino() -> Self {
        let sym = AMINO_SYMS.as_bytes().to_vec();
        let k = 20;
        let kp = 29;
        let mut abc = Self::init(AlphabetType::Amino, k, kp, sym);
        abc.set_equiv(b'_', b'-');
        abc.set_equiv(b'.', b'-');
        abc.set_case_insensitive();
        abc.set_amino_degeneracies();
        abc
    }

    /// Initialize alphabet fields shared by all standard alphabets:
    /// inmap, identity degeneracy for canonical residues, and the all-degenerate "any" symbol.
    fn init(abc_type: AlphabetType, k: usize, kp: usize, sym: Vec<u8>) -> Self {
        let mut inmap = [DSQ_ILLEGAL; 128];

        for &ch in b" \t\r\n" {
            inmap[ch as usize] = DSQ_IGNORED;
        }

        // Map each symbol character to its digital code
        for (i, &ch) in sym.iter().enumerate() {
            if (ch as usize) < 128 {
                inmap[ch as usize] = i as Dsq;
            }
        }

        // Initialize degeneracy: canonical residues map to themselves
        // Also set "any" character (Kp-3) to include all canonical residues
        let mut degen = vec![vec![false; k]; kp];
        let mut ndegen = vec![0usize; kp];
        for i in 0..k {
            degen[i][i] = true;
            ndegen[i] = 1;
        }
        // "any" character (Kp-3) includes all canonical residues
        ndegen[kp - 3] = k;
        for item in degen[kp - 3].iter_mut().take(k) {
            *item = true;
        }

        Alphabet {
            abc_type,
            k,
            kp,
            sym,
            inmap,
            degen,
            ndegen,
            complement: None,
        }
    }

    /// Define an equivalent symbol: input `sym` digitizes to the same code as `equiv`.
    /// Counterpart to Easel's `esl_alphabet_SetEquiv()` (e.g. T->U for RNA input).
    fn set_equiv(&mut self, sym: u8, equiv: u8) {
        let code = self.inmap[equiv as usize];
        self.inmap[sym as usize] = code;
    }

    /// Make the input map case-insensitive by mirroring upper/lower case entries.
    /// Counterpart to Easel's `esl_alphabet_SetCaseInsensitive()`.
    fn set_case_insensitive(&mut self) {
        for lc in b'a'..=b'z' {
            let uc = lc.to_ascii_uppercase();
            let lc_valid =
                self.inmap[lc as usize] != DSQ_ILLEGAL && self.inmap[lc as usize] != DSQ_IGNORED;
            let uc_valid =
                self.inmap[uc as usize] != DSQ_ILLEGAL && self.inmap[uc as usize] != DSQ_IGNORED;

            if uc_valid && !lc_valid {
                self.inmap[lc as usize] = self.inmap[uc as usize];
            } else if lc_valid && !uc_valid {
                self.inmap[uc as usize] = self.inmap[lc as usize];
            }
        }
    }

    /// Define degenerate character `code` as meaning any of `members`.
    /// Counterpart to Easel's `esl_alphabet_SetDegeneracy()`.
    fn set_degeneracy(&mut self, code: u8, members: &[u8]) {
        let code_idx = self.inmap[code as usize] as usize;
        for &m in members {
            let m_idx = self.inmap[m as usize] as usize;
            self.degen[code_idx][m_idx] = true;
        }
        self.ndegen[code_idx] = members.len();
    }

    /// Install the standard IUPAC nucleotide degeneracy table for DNA.
    fn set_dna_degeneracies(&mut self) {
        self.set_degeneracy(b'R', b"AG");
        self.set_degeneracy(b'Y', b"CT");
        self.set_degeneracy(b'M', b"AC");
        self.set_degeneracy(b'K', b"GT");
        self.set_degeneracy(b'S', b"CG");
        self.set_degeneracy(b'W', b"AT");
        self.set_degeneracy(b'H', b"ACT");
        self.set_degeneracy(b'B', b"CGT");
        self.set_degeneracy(b'V', b"ACG");
        self.set_degeneracy(b'D', b"AGT");
        // N = any
        self.set_degeneracy(b'N', b"ACGT");
        // * = nonresidue, ~ = missing: leave empty
    }

    /// Install the standard IUPAC nucleotide degeneracy table for RNA.
    fn set_rna_degeneracies(&mut self) {
        self.set_degeneracy(b'R', b"AG");
        self.set_degeneracy(b'Y', b"CU");
        self.set_degeneracy(b'M', b"AC");
        self.set_degeneracy(b'K', b"GU");
        self.set_degeneracy(b'S', b"CG");
        self.set_degeneracy(b'W', b"AU");
        self.set_degeneracy(b'H', b"ACU");
        self.set_degeneracy(b'B', b"CGU");
        self.set_degeneracy(b'V', b"ACG");
        self.set_degeneracy(b'D', b"AGU");
        self.set_degeneracy(b'N', b"ACGU");
    }

    /// Install standard amino acid ambiguity codes (B, J, Z, O, U, X).
    fn set_amino_degeneracies(&mut self) {
        // B = N or D (Asx)
        self.set_degeneracy(b'B', b"ND");
        // J = I or L
        self.set_degeneracy(b'J', b"IL");
        // Z = Q or E (Glx)
        self.set_degeneracy(b'Z', b"QE");
        // O = pyrrolysine -> maps to K
        self.set_degeneracy(b'O', b"K");
        // U = selenocysteine -> maps to C
        self.set_degeneracy(b'U', b"C");
        // X = any (all 20)
        let all: Vec<u8> = AMINO_SYMS.bytes().take(20).collect();
        self.set_degeneracy(b'X', &all);
    }

    /// Fill in the DNA complement table indexed by digital code.
    fn set_complement_dna(&mut self) {
        let mut comp = vec![0u8; self.kp];
        // A<->T, C<->G
        comp[0] = 3;
        comp[1] = 2;
        comp[2] = 1;
        comp[3] = 0;
        comp[4] = 4; // gap -> gap
                     // R<->Y, M<->K, S<->S, W<->W, H<->D, B<->V
        comp[5] = 6;
        comp[6] = 5;
        comp[7] = 8;
        comp[8] = 7;
        comp[9] = 9;
        comp[10] = 10;
        comp[11] = 14;
        comp[12] = 13;
        comp[13] = 12;
        comp[14] = 11;
        comp[15] = 15; // N -> N
        comp[16] = 16; // * -> *
        comp[17] = 17; // ~ -> ~
        self.complement = Some(comp);
    }

    /// Fill in the RNA complement table (identical to DNA, U at position 3 mirrors T).
    fn set_complement_rna(&mut self) {
        // Same as DNA complement (U maps same as T at position 3)
        self.set_complement_dna();
    }

    // ===== Query methods =====

    /// True if `x` is one of the K canonical residues (codes 0..K-1).
    #[inline]
    pub fn is_canonical(&self, x: Dsq) -> bool {
        (x as usize) < self.k
    }

    /// True if `x` is the gap symbol (code K).
    #[inline]
    pub fn is_gap(&self, x: Dsq) -> bool {
        x as usize == self.k
    }

    /// True if `x` is a degenerate residue code (K+1..Kp-3).
    #[inline]
    pub fn is_degenerate(&self, x: Dsq) -> bool {
        let xu = x as usize;
        xu > self.k && xu < self.kp - 2
    }

    /// True if `x` is any residue (canonical or degenerate), excluding gap/missing/nonresidue.
    #[inline]
    pub fn is_residue(&self, x: Dsq) -> bool {
        let xu = x as usize;
        xu < self.k || (xu > self.k && xu < self.kp - 2)
    }

    /// True if `x` is the missing-data symbol (`~`, code Kp-1).
    #[inline]
    pub fn is_missing(&self, x: Dsq) -> bool {
        x as usize == self.kp - 1
    }

    /// Digital code for the gap symbol `-`.
    #[inline]
    pub fn gap_code(&self) -> Dsq {
        self.k as Dsq
    }

    /// Digital code for the "any residue" symbol (N for nucleic, X for amino).
    #[inline]
    pub fn unknown_code(&self) -> Dsq {
        (self.kp - 3) as Dsq
    }

    /// Digital code for the nonresidue marker `*` (Kp-2).
    #[inline]
    pub fn nonresidue_code(&self) -> Dsq {
        (self.kp - 2) as Dsq
    }

    /// Digital code for the missing-data marker `~` (Kp-1).
    #[inline]
    pub fn missing_code(&self) -> Dsq {
        (self.kp - 1) as Dsq
    }

    // ===== Digitization =====

    /// Digitize a single ASCII character to its digital code, or DSQ_ILLEGAL.
    #[inline]
    ///
    /// Input is an ASCII byte, not an existing digital code. Returns
    /// [`DSQ_IGNORED`] for ignored characters and [`DSQ_ILLEGAL`] for unsupported
    /// characters, including non-ASCII bytes; neither value is a residue code.
    pub fn digitize_symbol(&self, c: u8) -> Dsq {
        if (c as usize) < 128 {
            self.inmap[c as usize]
        } else {
            DSQ_ILLEGAL
        }
    }

    /// True if `c` is explicitly ignored while digitizing text input.
    #[inline]
    pub fn is_ignored_symbol(&self, c: u8) -> bool {
        self.digitize_symbol(c) == DSQ_IGNORED
    }

    /// Digitize an ASCII sequence into a new `Vec<Dsq>`.
    /// Returns a 1-based digital sequence: `dsq[0] = SENTINEL`, `dsq[1..=L]` = residues,
    /// `dsq[L+1] = SENTINEL`. Counterpart to Easel's `esl_abc_Digitize()`.
    ///
    /// Both ignored characters and illegal bytes are silently omitted; the
    /// returned residue count is `result.len() - 2`, which may differ from
    /// `seq.len()`. Use [`Self::digitize_checked`] to reject malformed input.
    pub fn digitize(&self, seq: &[u8]) -> Vec<Dsq> {
        let mut dsq = Vec::with_capacity(seq.len() + 2);
        dsq.push(DSQ_SENTINEL);
        for &c in seq {
            let code = self.digitize_symbol(c);
            if code != DSQ_IGNORED && code != DSQ_ILLEGAL {
                dsq.push(code);
            }
        }
        dsq.push(DSQ_SENTINEL);
        dsq
    }

    /// Checked variant of [`Self::digitize`]. Illegal symbols return an error
    /// instead of being silently dropped.
    ///
    /// Returns a 1-based sequence with leading/trailing [`DSQ_SENTINEL`] bytes.
    /// Ignored characters are skipped. Gaps, missing-data markers, illegal
    /// symbols, and non-ASCII bytes return a format error; the nonresidue marker
    /// `*` is accepted. Input is unaligned sequence text.
    pub fn digitize_checked(&self, seq: &[u8]) -> crate::errors::HmmerResult<Vec<Dsq>> {
        let mut dsq = Vec::with_capacity(seq.len() + 2);
        dsq.push(DSQ_SENTINEL);
        for &c in seq {
            let code = self.digitize_symbol(c);
            if code == DSQ_IGNORED {
                continue;
            }
            if code == DSQ_ILLEGAL || (!self.is_residue(code) && code != self.nonresidue_code()) {
                let display = if c.is_ascii_graphic() || c == b' ' {
                    (c as char).to_string()
                } else {
                    format!("\\x{c:02x}")
                };
                return Err(crate::errors::HmmerError::Format(format!(
                    "Illegal symbol '{display}' in sequence"
                )));
            }
            dsq.push(code);
        }
        dsq.push(DSQ_SENTINEL);
        Ok(dsq)
    }

    /// Convert a 1-based digital sequence back to ASCII text.
    /// Counterpart to Easel's `esl_abc_Textize()`.
    ///
    /// `l` is the residue count, excluding sentinels; `dsq[1..=l]` is read.
    /// The output has no sentinels. Codes outside the alphabet become `?`.
    /// If `dsq` is shorter than `l + 1` elements, only the residues present
    /// are converted.
    pub fn textize(&self, dsq: &[Dsq], l: usize) -> String {
        let residues = dsq.get(1..).unwrap_or(&[]);
        let residues = &residues[..l.min(residues.len())];
        let mut s = String::with_capacity(residues.len());
        for &x in residues {
            let code = x as usize;
            if code < self.kp {
                s.push(self.sym[code] as char);
            } else {
                s.push('?');
            }
        }
        s
    }

    /// Reverse-complement a 1-based digital sequence in place (DNA/RNA only).
    /// Counterpart to Easel's `esl_abc_revcomp()`.
    ///
    /// `n` is the residue count, excluding sentinels. Only indices `1..=n`
    /// are modified; sentinel bytes stay in place. Returns
    /// [`HmmerError::Alphabet`] (leaving `dsq` unchanged) if this alphabet has
    /// no complement table (amino), and [`HmmerError::InvalidArg`] (also
    /// leaving `dsq` unchanged) if the buffer holds fewer than `n + 1`
    /// elements or a residue code has no complement.
    pub fn revcomp(&self, dsq: &mut [Dsq], n: usize) -> HmmerResult<()> {
        let Some(comp) = self.complement.as_ref() else {
            return Err(HmmerError::Alphabet(
                "can't reverse complement a sequence in a non-nucleic alphabet".to_string(),
            ));
        };
        let residues = dsq.get(1..).and_then(|r| r.get(..n)).ok_or_else(|| {
            HmmerError::InvalidArg(format!(
                "can't reverse complement {n} residues of a {}-element digital sequence",
                dsq.len()
            ))
        })?;
        if let Some(&x) = residues.iter().find(|&&x| x as usize >= comp.len()) {
            return Err(HmmerError::InvalidArg(format!(
                "can't reverse complement digital code {x}"
            )));
        }
        // Reverse the sequence portion [1..=n]
        let mut i = 1;
        let mut j = n;
        while i < j {
            let tmp = dsq[i];
            dsq[i] = comp[dsq[j] as usize];
            dsq[j] = comp[tmp as usize];
            i += 1;
            j -= 1;
        }
        if i == j {
            dsq[i] = comp[dsq[i] as usize];
        }
        Ok(())
    }
}

/// C: esl_abc_GuessAlphabet (hmmer/easel/esl_alphabet.c)
///
/// Guess the alphabet of a residue sample from its A..Z histogram `ct`
/// (case folded; other characters not counted). `None` when the sample has
/// ten residues or fewer, or is ambiguous.
pub fn guess_alphabet_from_counts(ct: &[i64; 26]) -> Option<AlphabetType> {
    let idx = |c: u8| (c - b'A') as usize;
    let aaonly = b"EFIJLOPQZ";
    let allcanon = b"ACG";
    let aacanon = b"DHKMRSVWY";

    let n: i64 = ct.iter().sum();

    let (mut n1, mut x1) = (0i64, 0i32);
    for &c in aaonly {
        let x = ct[idx(c)];
        if x > 0 {
            n1 += x;
            x1 += 1;
        }
    }
    let (mut n2, mut x2) = (0i64, 0i32);
    for &c in allcanon {
        let x = ct[idx(c)];
        if x > 0 {
            n2 += x;
            x2 += 1;
        }
    }
    let (mut n3, mut x3) = (0i64, 0i32);
    for &c in aacanon {
        let x = ct[idx(c)];
        if x > 0 {
            n3 += x;
            x3 += 1;
        }
    }
    let nt = ct[idx(b'T')];
    let xt = if nt != 0 { 1 } else { 0 };
    let nu = ct[idx(b'U')];
    let xu = if nu != 0 { 1 } else { 0 };
    let nx = ct[idx(b'X')];
    let nn = ct[idx(b'N')];
    let xn = if nn != 0 { 1 } else { 0 };

    if n <= 10 {
        None
    } else if n > 2000 && nn == n {
        Some(AlphabetType::Dna)
    } else if n1 > 0 {
        Some(AlphabetType::Amino)
    } else if (n - (n2 + nt + nn)) as f64 <= 0.02 * n as f64 && x2 + xt == 4 {
        Some(AlphabetType::Dna)
    } else if (n - (n2 + nu + nn)) as f64 <= 0.02 * n as f64 && x2 + xu == 4 {
        Some(AlphabetType::Rna)
    } else if (n - (n1 + n2 + n3 + nn + nt + nx)) as f64 <= 0.02 * n as f64
        && n3 > n2
        && x1 + x2 + x3 + xn + xt >= 15
    {
        Some(AlphabetType::Amino)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dna_alphabet() {
        let abc = Alphabet::dna();
        assert_eq!(abc.k, 4);
        assert_eq!(abc.kp, 18);
        assert_eq!(abc.sym[0], b'A');
        assert_eq!(abc.sym[1], b'C');
        assert_eq!(abc.sym[2], b'G');
        assert_eq!(abc.sym[3], b'T');
    }

    #[test]
    fn test_amino_alphabet() {
        let abc = Alphabet::amino();
        assert_eq!(abc.k, 20);
        assert_eq!(abc.kp, 29);
        assert_eq!(abc.sym[0], b'A');
        assert_eq!(abc.sym[19], b'Y');
    }

    #[test]
    fn test_digitize_dna() {
        let abc = Alphabet::dna();
        let dsq = abc.digitize(b"ACGT");
        assert_eq!(dsq.len(), 6); // sentinel + 4 residues + sentinel
        assert_eq!(dsq[0], DSQ_SENTINEL);
        assert_eq!(dsq[1], 0); // A
        assert_eq!(dsq[2], 1); // C
        assert_eq!(dsq[3], 2); // G
        assert_eq!(dsq[4], 3); // T
        assert_eq!(dsq[5], DSQ_SENTINEL);
    }

    #[test]
    fn test_case_insensitive() {
        let abc = Alphabet::dna();
        let dsq = abc.digitize(b"acgt");
        assert_eq!(dsq[1], 0);
        assert_eq!(dsq[2], 1);
        assert_eq!(dsq[3], 2);
        assert_eq!(dsq[4], 3);
    }

    #[test]
    fn test_whitespace_is_ignored() {
        let abc = Alphabet::amino();
        assert!(abc.is_ignored_symbol(b' '));
        assert!(abc.is_ignored_symbol(b'\t'));
        assert!(abc.is_ignored_symbol(b'\n'));
        assert_eq!(abc.digitize(b"AC D\tE\nF").len(), 7);
    }

    #[test]
    fn test_textize() {
        let abc = Alphabet::dna();
        let dsq = abc.digitize(b"ACGT");
        let text = abc.textize(&dsq, 4);
        assert_eq!(text, "ACGT");
    }

    #[test]
    fn test_revcomp() {
        let abc = Alphabet::dna();
        let mut dsq = abc.digitize(b"ACGT");
        abc.revcomp(&mut dsq, 4).unwrap();
        let text = abc.textize(&dsq, 4);
        assert_eq!(text, "ACGT"); // ACGT revcomp is ACGT
    }

    #[test]
    fn test_revcomp2() {
        let abc = Alphabet::dna();
        let mut dsq = abc.digitize(b"AACG");
        abc.revcomp(&mut dsq, 4).unwrap();
        let text = abc.textize(&dsq, 4);
        assert_eq!(text, "CGTT");
    }

    #[test]
    fn unknown_alphabet_and_amino_revcomp_are_errors() {
        assert!(matches!(
            Alphabet::new(AlphabetType::Unknown),
            Err(HmmerError::Alphabet(_))
        ));
        let abc = Alphabet::amino();
        let mut dsq = abc.digitize(b"ACDE");
        let before = dsq.clone();
        assert!(matches!(
            abc.revcomp(&mut dsq, 4),
            Err(HmmerError::Alphabet(_))
        ));
        assert_eq!(dsq, before);
    }

    #[test]
    fn test_amino_degeneracy() {
        let abc = Alphabet::amino();
        // B = N or D
        let b_code = abc.digitize_symbol(b'B') as usize;
        let n_code = abc.digitize_symbol(b'N') as usize;
        let d_code = abc.digitize_symbol(b'D') as usize;
        assert!(abc.degen[b_code][n_code]);
        assert!(abc.degen[b_code][d_code]);
        assert_eq!(abc.ndegen[b_code], 2);
    }
}
