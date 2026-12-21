//! Convert a legacy HMMER2 ASCII record using C's `read_asc20hmm` conventions.

use super::{
    hmm_token_fields, is_ascii_record_end, parse_hmm_yes_no, CappedLineReader, MAX_HMM_MODEL_LENGTH,
};
use crate::alphabet::{Alphabet, AlphabetType};
use crate::bg::Bg;
use crate::errors::{HmmerError, HmmerResult};
use crate::hmm::*;
use crate::util::{cmath::c_exp_f64, vectorops::f_norm};
use std::io::BufRead;

fn required_line(lines: &mut CappedLineReader<impl BufRead>, context: &str) -> HmmerResult<String> {
    lines
        .next_line()?
        .ok_or_else(|| HmmerError::Format(format!("Unexpected EOF in HMMER2 {context}")))
}

fn field<'a>(fields: &mut impl Iterator<Item = &'a str>, context: &str) -> HmmerResult<&'a str> {
    fields
        .next()
        .ok_or_else(|| HmmerError::Format(format!("Missing field in HMMER2 {context}")))
}

fn number<T: std::str::FromStr>(token: &str, context: &str) -> HmmerResult<T> {
    token
        .parse()
        .map_err(|_| HmmerError::Format(format!("Invalid value {token} in HMMER2 {context}")))
}

fn probability(token: &str, null: f32) -> HmmerResult<f32> {
    if token == "*" {
        return Ok(0.0);
    }
    let score: i32 = number(token, "probability")?;
    let probability = (f64::from(null) * c_exp_f64(f64::from(score) * 0.00069314718)) as f32;
    if !probability.is_finite() {
        return Err(HmmerError::Format(format!(
            "HMMER2 probability out of range: {token}"
        )));
    }
    Ok(probability)
}

fn normalize_transitions(transitions: &mut [f32; NTRANSITIONS]) {
    f_norm(&mut transitions[MM..=MD]);
    f_norm(&mut transitions[IM..=II]);
    f_norm(&mut transitions[DM..=DD]);
}

pub(super) fn read_record(lines: &mut CappedLineReader<impl BufRead>) -> HmmerResult<Hmm> {
    let mut hmm = Hmm::new(0, AlphabetType::Unknown, 0);
    let mut null = Vec::new();

    loop {
        let line = required_line(lines, "header")?;
        let line = line.trim();
        let key = field(&mut line.split_ascii_whitespace(), "header")?;
        let value = line[key.len()..].trim_start();
        let mut fields = hmm_token_fields(value).split_ascii_whitespace();
        match key {
            "HMM" => break,
            "NAME" => hmm.name = field(&mut fields, key)?.to_string(),
            "ACC" => {
                hmm.acc = Some(field(&mut fields, key)?.to_string());
                hmm.flags |= P7H_ACC;
            }
            "DESC" if !value.is_empty() => {
                hmm.desc = Some(value.to_string());
                hmm.flags |= P7H_DESC;
            }
            "DATE" | "COM" if value.is_empty() => {
                return Err(HmmerError::Format(format!("Missing value in HMMER2 {key}")));
            }
            "DATE" => hmm.ctime = Some(value.to_string()),
            "COM" => match &mut hmm.comlog {
                Some(log) => {
                    log.push('\n');
                    log.push_str(value);
                }
                None => hmm.comlog = Some(value.to_string()),
            },
            "LENG" => {
                hmm.m = number(field(&mut fields, key)?, key)?;
                if !(1..=MAX_HMM_MODEL_LENGTH).contains(&hmm.m) {
                    return Err(HmmerError::Format(format!(
                        "Invalid HMMER2 model length {}",
                        hmm.m
                    )));
                }
            }
            "NSEQ" => hmm.nseq = number(field(&mut fields, key)?, key)?,
            "ALPH" => {
                let alphabet = field(&mut fields, key)?;
                (hmm.abc_type, hmm.abc_k) = if alphabet.eq_ignore_ascii_case("amino") {
                    (AlphabetType::Amino, 20)
                } else if alphabet.eq_ignore_ascii_case("nucleic") {
                    (AlphabetType::Dna, 4)
                } else {
                    return Err(HmmerError::Format(format!(
                        "Unknown HMMER2 alphabet: {alphabet}"
                    )));
                };
            }
            "RF" | "CS" | "MAP" => {
                let bit = match key {
                    "RF" => P7H_RF,
                    "CS" => P7H_CS,
                    _ => P7H_MAP,
                };
                if parse_hmm_yes_no(key, field(&mut fields, key)?)? {
                    hmm.flags |= bit;
                }
            }
            "GA" | "TC" | "NC" => {
                let (idx, bit) = match key {
                    "GA" => (P7_GA1, P7H_GA),
                    "TC" => (P7_TC1, P7H_TC),
                    _ => (P7_NC1, P7H_NC),
                };
                for cutoff in &mut hmm.cutoff[idx..idx + 2] {
                    let token = field(&mut fields, key)?;
                    *cutoff = number(token.trim_end_matches(';'), key)?;
                }
                hmm.flags |= bit;
            }
            "NULE" => {
                if hmm.abc_k == 0 {
                    return Err(HmmerError::Format(
                        "ALPH must precede NULE in HMMER2 save files".into(),
                    ));
                }
                null = (0..hmm.abc_k)
                    .map(|_| probability(field(&mut fields, key)?, 1.0 / hmm.abc_k as f32))
                    .collect::<HmmerResult<_>>()?;
            }
            "//" => return Err(HmmerError::Format("Missing HMMER2 model body".into())),
            _ => {}
        }
    }
    if hmm.name.is_empty() || hmm.m == 0 || hmm.abc_k == 0 || null.len() != hmm.abc_k {
        return Err(HmmerError::Format(
            "Missing NAME, LENG, ALPH, or NULE in HMMER2 header".into(),
        ));
    }

    let abc = Alphabet::new(hmm.abc_type)?;
    let bg = Bg::new(&abc);
    hmm.compo.fill(0.0);
    let mut insert = bg.f[..abc.k].to_vec();
    f_norm(&mut insert);
    let end_transitions = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    if hmm.flags & P7H_RF != 0 {
        hmm.rf = Some(vec![b' ']);
    }
    if hmm.flags & P7H_CS != 0 {
        hmm.cs = Some(vec![b' ']);
    }
    if hmm.flags & P7H_MAP != 0 {
        hmm.map = Some(vec![0]);
    }

    required_line(lines, "transition header")?;
    let begin = required_line(lines, "begin transitions")?;
    let mut fields = hmm_token_fields(&begin).split_ascii_whitespace();
    hmm.t[0] = end_transitions;
    hmm.t[0][MM] = probability(field(&mut fields, "begin transitions")?, 1.0)?;
    field(&mut fields, "begin transitions")?;
    hmm.t[0][MD] = probability(field(&mut fields, "begin transitions")?, 1.0)?;
    normalize_transitions(&mut hmm.t[0]);
    hmm.mat[0] = vec![0.0; abc.k];
    hmm.mat[0][0] = 1.0;
    hmm.ins[0] = insert.clone();

    for node in 1..=hmm.m {
        let line = required_line(lines, "match emissions")?;
        let mut fields = hmm_token_fields(&line).split_ascii_whitespace();
        let index: usize = number(field(&mut fields, "match emissions")?, "match node")?;
        if index != node {
            return Err(HmmerError::Format(format!(
                "Expected HMMER2 match node {node}, found {index}"
            )));
        }
        let mut mat = null
            .iter()
            .map(|&null| probability(field(&mut fields, "match emissions")?, null))
            .collect::<HmmerResult<Vec<_>>>()?;
        f_norm(&mut mat);
        hmm.mat.push(mat);
        if let Some(map) = hmm.map.as_mut() {
            let token = field(&mut fields, "MAP")?;
            map.push(if token == "-" {
                0
            } else {
                number(token, "MAP")?
            });
        }

        let line = required_line(lines, "insert emissions")?;
        let mut fields = hmm_token_fields(&line).split_ascii_whitespace();
        let rf = field(&mut fields, "RF")?.as_bytes()[0];
        if let Some(annotation) = hmm.rf.as_mut() {
            annotation.push(rf);
        }
        hmm.ins.push(insert.clone());

        let line = required_line(lines, "transitions")?;
        let mut fields = hmm_token_fields(&line).split_ascii_whitespace();
        let cs = field(&mut fields, "CS")?.as_bytes()[0];
        if let Some(annotation) = hmm.cs.as_mut() {
            annotation.push(cs);
        }
        let mut transitions = end_transitions;
        if node < hmm.m {
            for value in &mut transitions {
                *value = probability(field(&mut fields, "transitions")?, 1.0)?;
            }
            normalize_transitions(&mut transitions);
        }
        hmm.t.push(transitions);
    }
    if !is_ascii_record_end(&required_line(lines, "terminator")?) {
        return Err(HmmerError::Format("Expected HMMER2 closing //".into()));
    }
    for annotation in [&mut hmm.rf, &mut hmm.cs].into_iter().flatten() {
        annotation.push(0);
    }
    set_consensus(&mut hmm, &abc, None);
    crate::calibrate::calibrate(&mut hmm, &abc, &bg).map_err(|error| {
        HmmerError::Format(format!(
            "Failed to calibrate HMMER2 model after input conversion: {error}"
        ))
    })?;
    Ok(hmm)
}
