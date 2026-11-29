//! Malformed and valid sequence-file inputs for `seqfile_parity.rs`: one per
//! Easel sequence reader error message per format where the input can reach
//! it, plus valid inputs in every format.

/// `(file name, contents, format given with --tformat/--qformat/--informat)`.
pub const CASES: &[(&str, &[u8], Option<&str>)] = &[
    // FASTA (esl_sqio_ascii.c: header_fasta, seebuf, the .fa suffix).
    ("f_badch.fa", b">a\nACDE\nAC1E\n", None),
    ("f_dash.fa", b">a\nAC-E\n", None),
    ("f_nonascii.fa", b">a\nAC\xe9E\n", None),
    ("f_nul.fa", b">a\nAC\x00E\n", None),
    ("f_nohdr.fa", b"garbage\n>a\nACDE\n", None),
    ("f_noname.fa", b">a\nACDE\n> \nACDE\n", None),
    ("f_blank_after_hdr.fa", b">a\n\n\nACDE\nAC1E\n", None),
    ("f_crlf.fa", b">a desc\r\nACDE\r\nAC1E\r\n", None),
    ("f_empty.fa", b"", None),
    ("f_ws.fa", b"\n\n", None),
    ("f_emptyseq.fa", b">a\n>b first\x01second\nACDEFGHIKL\n", None),
    ("f_stop.fa", b">a\nACDEFGHIK*\n", None),
    ("f_asserted", b">a\nACDEFGHIKL\n>b\nAC1\n", Some("fasta")),
    ("f_asserted_embl", b">a\nACDEFGHIKL\n", Some("embl")),
    // Unguessable without a suffix: no unaligned format, no alignment format.
    ("u_garbage", b"this is\nnot a sequence file\n", None),
    ("u_blank", b"\n   \n", None),
    // EMBL / UniProt (header_embl, end_embl).
    ("e_trunc.embl", b"ID   seq1 standard;\nSQ   \n     acdefghikl\n", None),
    ("e_noid", b"XX   foo\n", Some("embl")),
    ("e_noname", b"ID    ;", Some("embl")),
    ("e_nosq", b"ID   x;\nDE   a description\n", None),
    ("e_noac", b"ID   x;\nAC   ;", None),
    ("e_noseq", b"ID   x;\nSQ   \n", None),
    ("e_badch", b"ID   x;\nSQ   \n     ACDE-F 6\n//\n", None),
    ("e_badterm", b"ID   x;\nSQ   \n     ACDEF/\n//\n", None),
    (
        "e_ok",
        b"ID   x1 standard;\nAC   P1; P2;\nDE   first part \nDE   second\nSQ   \n     ACDEFGHIKL 10\n//\nID   x2\nSQ   \n     MNPQRSTVWY\n//\n",
        None,
    ),
    ("e_uniprot_trunc", b"ID   x;\nSQ   \n     ACDEF\n", Some("uniprot")),
    // GenBank / DDBJ (header_genbank, end_genbank).
    ("g_noorigin", b"LOCUS       x\nDEFINITION  d\n", None),
    ("g_noname", b"LOCUS       ", None),
    ("g_version", b"LOCUS       x\nVERSION     \nORIGIN\n", None),
    ("g_noseq", b"LOCUS       x\nORIGIN\n", None),
    ("g_trunc", b"LOCUS       x\nORIGIN\n        1 acdefghikl\n", None),
    ("g_badch", b"LOCUS       x\nORIGIN\n        1 acde-f\n//\n", None),
    ("g_badterm", b"LOCUS       x\nORIGIN\n        1 acdef/\n//\n", None),
    (
        "g_ok",
        b"header line\nLOCUS       x1 10 aa\nDEFINITION  first line\n            second line\nVERSION     X1.2\nORIGIN\n        1 acdefghikl\n//\n",
        None,
    ),
    ("g_ddbj_trunc", b"LOCUS       x\nORIGIN\n        1 acdef\n", Some("ddbj")),
    ("g_suffix.gb", b">a\nACDEFGHIKL\n", None),
    // The daemon format (end_daemon).
    ("d_trunc", b">a\nACDEFGHIKL\n", Some("daemon")),
    ("d_badterm", b">a\nACDEF/x\n", Some("daemon")),
    ("d_two", b">a\nACDEFGHIKL\n//\n>b\nACDEFG\n//\n", Some("daemon")),
    ("d_one", b">a\nACDEFGHIKL\n//\n", Some("daemon")),
    // The hmmpgmd format (fileheader_hmmpgmd).
    ("h_nohash", b">a\nACDEFGHIKL\n", Some("hmmpgmd")),
    ("h_spaces", b"   ", Some("hmmpgmd")),
    ("h_ok", b"#10 1 1 1 1 x\n>1 1\nACGTACGTAC\n", Some("hmmpgmd")),
    // Formats that are not sequence files here.
    ("x_fmindex", b">a\nACDEFGHIKL\n", Some("fmindex")),
    ("x_ncbi", b">a\nACDEFGHIKL\n", Some("ncbi")),
    // Alignments read as sequences (esl_msafile errors, copied to the
    // sequence file's error buffer).
    ("a_noend.sto", b"# STOCKHOLM 1.0\na ACDEFGHIKL\nb ACDEFGHIKL\n", None),
    ("a_ragged", b"# STOCKHOLM 1.0\na ACDEFGHIKL\nb ACDEF\n//\n", None),
    ("a_ragged.afa", b">a\nACDEFGHIKL\n>b\nACDEF\n", Some("afa")),
    ("a_badch", b"# STOCKHOLM 1.0\na ACDE1GHIKL\n//\n", Some("stockholm")),
    (
        "a_ok.sto",
        b"# STOCKHOLM 1.0\n#=GS a DE first one\na ACDEF-GHIKL\nb ACDEFGGHIK.\n//\n",
        None,
    ),
    (
        "a_ok_clustal",
        b"CLUSTAL W (1.83) multiple sequence alignment\n\na    ACDEFGHIKL\nb    ACDEF-HIKL\n     **\n",
        None,
    ),
];
