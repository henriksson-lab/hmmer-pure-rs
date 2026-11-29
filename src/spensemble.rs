//! Segment pair ensemble clustering for multidomain regions.
//! Simplified port of p7_spensemble.c.

/// A segment pair from a stochastic trace.
#[derive(Debug, Clone)]
pub struct SegmentPair {
    pub i: usize,         // sequence start (1-based)
    pub j: usize,         // sequence end
    pub k: usize,         // HMM start (1-based)
    pub m: usize,         // HMM end
    pub trace_idx: usize, // which trace this came from
}

/// Result of clustering: a significant domain envelope.
#[derive(Debug, Clone)]
pub struct DomainEnvelope {
    pub ienv: usize,
    pub jenv: usize,
    pub kenv: usize,
    pub menv: usize,
    pub posterior: f32, // fraction of traces that contain this domain
}

/// Clustering parameters.
pub struct ClusterParams {
    pub min_overlap: f32,    // minimum overlap fraction (default 0.8)
    pub min_posterior: f32,  // minimum posterior for significance (default 0.25)
    pub min_endpointp: f32,  // minimum endpoint probability (default 0.02)
    pub max_diagdiff: usize, // maximum diagonal difference (default 4)
    pub of_smaller: bool,    // use smaller segment as overlap denominator
}

impl Default for ClusterParams {
    /// HMMER 3 default clustering parameters: 80% overlap, 25% posterior cutoff,
    /// 2% endpoint probability, max 4 diagonals difference, denominator = smaller segment.
    fn default() -> Self {
        ClusterParams {
            min_overlap: 0.8,
            min_posterior: 0.25,
            min_endpointp: 0.02,
            max_diagdiff: 4,
            of_smaller: true,
        }
    }
}

/// Cluster a segment-pair ensemble and define domain envelopes.
/// Port of `p7_spensemble_Cluster()`: single-linkage cluster segment pairs by
/// sequence/HMM overlap and diagonal proximity, keep clusters with posterior
/// >= `min_posterior`, then pick consensus i,j,k,m endpoints whose count meets
/// > the `min_endpointp` threshold. `ntraces` is the total number of stochastic
/// > traces the ensemble came from. Also drops envelopes dominated (>=80% covered
/// > in sequence coords) by a higher-posterior neighbor, matching the post-cluster
/// > pruning in `region_trace_ensemble()`.
///
/// Segment endpoints and returned envelope endpoints are 1-based, inclusive
/// sequence/model coordinates. Supply segments grouped by `trace_idx`,
/// with valid increasing endpoints, so repeated segments from a trace are
/// counted together. `ntraces` includes sampled traces that contributed no
/// segments. Fractions in `params` are on a 0-to-1 scale. Returns an empty
/// vector for an empty ensemble or zero traces.
pub fn cluster(
    segments: &[SegmentPair],
    ntraces: usize,
    params: &ClusterParams,
) -> Vec<DomainEnvelope> {
    if segments.is_empty() || ntraces == 0 {
        return Vec::new();
    }

    let (assignments, nclusters) = single_linkage_assignments(segments, params);

    // For each cluster, compute posterior and C-style consensus endpoints.
    let mut envelopes = Vec::new();
    #[cfg(feature = "tracehash")]
    let mut accepted_ordinal = 0usize;
    for cluster_idx in 0..nclusters {
        let mut members = Vec::new();
        let mut trace_count = 0usize;
        let mut last_trace = None;
        for (idx, segment) in segments.iter().enumerate() {
            if assignments[idx] == cluster_idx {
                members.push(idx);
                if last_trace != Some(segment.trace_idx) {
                    trace_count += 1;
                }
                last_trace = Some(segment.trace_idx);
            }
        }
        let posterior = trace_count as f32 / ntraces as f32;

        if posterior < params.min_posterior {
            continue;
        }

        let epc_threshold = ((trace_count as f32) * params.min_endpointp).ceil() as usize;
        let epc_threshold = epc_threshold.max(1);

        let best_i = left_endpoint(&members, segments, |s| s.i, epc_threshold);
        let best_k = left_endpoint(&members, segments, |s| s.k, epc_threshold);
        let best_j = right_endpoint(&members, segments, |s| s.j, epc_threshold);
        let best_m = right_endpoint(&members, segments, |s| s.m, epc_threshold);

        #[cfg(feature = "tracehash")]
        trace_cluster_candidate(
            segments,
            ntraces,
            accepted_ordinal,
            &members,
            trace_count,
            epc_threshold,
            best_i,
            best_j,
            best_k,
            best_m,
        );
        #[cfg(feature = "tracehash")]
        {
            accepted_ordinal += 1;
        }

        if best_i > best_j || best_k > best_m {
            continue;
        }

        envelopes.push(DomainEnvelope {
            ienv: best_i,
            jenv: best_j,
            kenv: best_k,
            menv: best_m,
            posterior,
        });
    }

    // Sort by sequence position
    envelopes.sort_by_key(|e| e.ienv);

    // Remove dominated domains relative to sequence coords, matching
    // region_trace_ensemble() after p7_spensemble_Cluster().
    let mut dominated = vec![false; envelopes.len()];
    for d in 0..envelopes.len() {
        for d2 in (d + 1)..envelopes.len() {
            // i128: coordinates are caller-supplied usizes, so the C int
            // arithmetic must not wrap or overflow here.
            let nov = envelopes[d].jenv.min(envelopes[d2].jenv) as i128
                - envelopes[d].ienv.max(envelopes[d2].ienv) as i128
                + 1;
            if nov == 0 {
                break;
            }
            let n = (envelopes[d].jenv as i128 - envelopes[d].ienv as i128 + 1)
                .min(envelopes[d2].jenv as i128 - envelopes[d2].ienv as i128 + 1);
            if (nov as f32) / (n as f32) >= 0.8 {
                if envelopes[d].posterior > envelopes[d2].posterior {
                    dominated[d2] = true;
                } else {
                    dominated[d] = true;
                }
            }
        }
    }

    envelopes
        .into_iter()
        .enumerate()
        .filter_map(|(idx, env)| if dominated[idx] { None } else { Some(env) })
        .collect()
}

/// Single-linkage clustering driver: assign each segment to a cluster id by
/// flood-filling along `segments_overlap` edges. Mirrors Easel's
/// `esl_cluster_SingleLinkage()` as called from `p7_spensemble_Cluster`.
fn single_linkage_assignments(
    segments: &[SegmentPair],
    params: &ClusterParams,
) -> (Vec<usize>, usize) {
    let n = segments.len();
    let mut available: Vec<usize> = (0..n).rev().collect();
    let mut connected = Vec::with_capacity(n);
    let mut assignments = vec![0usize; n];
    let mut nclusters = 0usize;

    while let Some(v) = available.pop() {
        connected.push(v);
        while let Some(v) = connected.pop() {
            assignments[v] = nclusters;
            let mut idx = available.len();
            while idx > 0 {
                idx -= 1;
                if segments_overlap(&segments[v], &segments[available[idx]], params) {
                    // Swap-remove: the last entry takes slot `idx`.
                    let w = available.swap_remove(idx);
                    connected.push(w);
                }
            }
        }
        nclusters += 1;
    }

    (assignments, nclusters)
}

/// Tracehash hook: dump one accepted cluster candidate (extents and consensus endpoints).
#[cfg(feature = "tracehash")]
#[allow(clippy::too_many_arguments)]
fn trace_cluster_candidate(
    segments: &[SegmentPair],
    ntraces: usize,
    ordinal: usize,
    members: &[usize],
    trace_count: usize,
    endpoint_threshold: usize,
    best_i: usize,
    best_j: usize,
    best_k: usize,
    best_m: usize,
) {
    let span = |coord: fn(&SegmentPair) -> usize| {
        members
            .iter()
            .map(|&idx| coord(&segments[idx]))
            .fold((usize::MAX, 0usize), |(lo, hi), v| (lo.min(v), hi.max(v)))
    };
    let (imin, imax) = span(|s| s.i);
    let (jmin, jmax) = span(|s| s.j);
    let (kmin, kmax) = span(|s| s.k);
    let (mmin, mmax) = span(|s| s.m);
    let mut th = tracehash::th_call!("spensemble_cluster_candidate");
    th.input_usize(ntraces);
    th.input_usize(segments.len());
    th.input_usize(ordinal);
    for segment in segments {
        th.input_usize(segment.trace_idx);
        th.input_usize(segment.i);
        th.input_usize(segment.j);
        th.input_usize(segment.k);
        th.input_usize(segment.m);
    }
    th.output_u64(members.len() as u64);
    th.output_u64(trace_count as u64);
    th.output_u64(endpoint_threshold as u64);
    th.output_u64(imin as u64);
    th.output_u64(imax as u64);
    th.output_u64(jmin as u64);
    th.output_u64(jmax as u64);
    th.output_u64(kmin as u64);
    th.output_u64(kmax as u64);
    th.output_u64(mmin as u64);
    th.output_u64(mmax as u64);
    th.output_u64(best_i as u64);
    th.output_u64(best_j as u64);
    th.output_u64(best_k as u64);
    th.output_u64(best_m as u64);
    th.finish();
}

/// Single-linkage edge predicate: sufficient overlap in both seq and HMM coords,
/// and either start or end diagonals within `max_diagdiff`. Mirrors C's
/// `link_spsamples()` in `p7_spensemble.c`.
fn segments_overlap(a: &SegmentPair, b: &SegmentPair, params: &ClusterParams) -> bool {
    // Sequence overlap
    let seq_ovl = overlap_fraction(a.i, a.j, b.i, b.j, true, params.of_smaller);
    if seq_ovl < params.min_overlap {
        return false;
    }

    // HMM overlap
    let hmm_ovl = overlap_fraction(a.k, a.m, b.k, b.m, false, params.of_smaller);
    if hmm_ovl < params.min_overlap {
        return false;
    }

    // Diagonal proximity
    // i128 so that no caller-supplied usize coordinate can overflow.
    let diag_a_start = (a.i as i128) - (a.k as i128);
    let diag_b_start = (b.i as i128) - (b.k as i128);
    let diag_a_end = (a.j as i128) - (a.m as i128);
    let diag_b_end = (b.j as i128) - (b.m as i128);

    let start_diff = (diag_a_start - diag_b_start).unsigned_abs();
    let end_diff = (diag_a_end - diag_b_end).unsigned_abs();
    let max_diagdiff = params.max_diagdiff as u128;

    start_diff <= max_diagdiff || end_diff <= max_diagdiff
}

/// Overlap fraction of two closed intervals, normalized by either the smaller
/// or larger length (set by `of_smaller`). Returns 0.0 if they don't overlap.
fn overlap_fraction(
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    include_endpoint: bool,
    of_smaller: bool,
) -> f32 {
    // i128 so that no caller-supplied usize coordinate can overflow.
    let endpoint = if include_endpoint { 1i128 } else { 0i128 };
    let overlap_len = a_end.min(b_end) as i128 - a_start.max(b_start) as i128 + endpoint;
    if overlap_len <= 0 {
        return 0.0;
    }
    let a_len = a_end as i128 - a_start as i128 + 1;
    let b_len = b_end as i128 - b_start as i128 + 1;
    let denom = if of_smaller {
        a_len.min(b_len)
    } else {
        a_len.max(b_len)
    };
    overlap_len as f32 / denom as f32
}

/// Pick the leftmost coordinate whose member count meets `threshold` (consensus
/// start endpoint). Falls back to the most-frequent coord if none qualifies.
/// C: the endpoint-count loops of p7_spensemble_Cluster (p7_spensemble.c)
///
/// How many cluster members have each value of `coord`, in increasing order
/// of the value. C counts into an array spanning `min..=max`; a sparse map
/// gives the same answers without allocating that span, which for
/// caller-supplied segments can be arbitrarily wide.
fn endpoint_counts<F>(
    members: &[usize],
    segments: &[SegmentPair],
    coord: F,
) -> std::collections::BTreeMap<usize, usize>
where
    F: Fn(&SegmentPair) -> usize,
{
    let mut counts = std::collections::BTreeMap::new();
    for &idx in members {
        *counts.entry(coord(&segments[idx])).or_insert(0usize) += 1;
    }
    counts
}

/// C: none (Rust-only)
///
/// The smallest value with the largest count: C's `esl_vec_IArgMax` over the
/// dense `min..=max` count array (absent values count zero, and the maximum
/// is at least one, so only present values can win).
fn argmax_first(counts: &std::collections::BTreeMap<usize, usize>) -> usize {
    let mut best = None;
    for (&value, &count) in counts {
        if best.is_none_or(|(_, best_count)| count > best_count) {
            best = Some((value, count));
        }
    }
    best.map_or(0, |(value, _)| value)
}

/// C: the left-endpoint choice of p7_spensemble_Cluster (p7_spensemble.c)
///
/// The smallest value whose count reaches `threshold`, else the most common
/// value.
fn left_endpoint<F>(
    members: &[usize],
    segments: &[SegmentPair],
    coord: F,
    threshold: usize,
) -> usize
where
    F: Fn(&SegmentPair) -> usize,
{
    let counts = endpoint_counts(members, segments, coord);
    counts
        .iter()
        .find(|(_, &count)| count >= threshold)
        .map_or_else(|| argmax_first(&counts), |(&value, _)| value)
}

/// C: the right-endpoint choice of p7_spensemble_Cluster (p7_spensemble.c)
///
/// The largest value whose count reaches `threshold`, else the most common
/// value.
fn right_endpoint<F>(
    members: &[usize],
    segments: &[SegmentPair],
    coord: F,
    threshold: usize,
) -> usize
where
    F: Fn(&SegmentPair) -> usize,
{
    let counts = endpoint_counts(members, segments, coord);
    counts
        .iter()
        .rev()
        .find(|(_, &count)| count >= threshold)
        .map_or_else(|| argmax_first(&counts), |(&value, _)| value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three near-identical segments should cluster into one envelope.
    #[test]
    fn test_single_domain() {
        let segments = vec![
            SegmentPair {
                i: 10,
                j: 50,
                k: 1,
                m: 40,
                trace_idx: 0,
            },
            SegmentPair {
                i: 11,
                j: 49,
                k: 1,
                m: 40,
                trace_idx: 1,
            },
            SegmentPair {
                i: 10,
                j: 51,
                k: 1,
                m: 40,
                trace_idx: 2,
            },
        ];
        let params = ClusterParams::default();
        let envs = cluster(&segments, 10, &params);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].ienv, 10);
        assert!(envs[0].posterior >= 0.25);
    }

    /// Two widely separated segment groups should yield two distinct envelopes.
    #[test]
    fn test_two_domains() {
        let segments = vec![
            // Domain 1: positions 10-50
            SegmentPair {
                i: 10,
                j: 50,
                k: 1,
                m: 40,
                trace_idx: 0,
            },
            SegmentPair {
                i: 11,
                j: 49,
                k: 1,
                m: 40,
                trace_idx: 1,
            },
            SegmentPair {
                i: 10,
                j: 50,
                k: 1,
                m: 40,
                trace_idx: 2,
            },
            // Domain 2: positions 100-140
            SegmentPair {
                i: 100,
                j: 140,
                k: 1,
                m: 40,
                trace_idx: 0,
            },
            SegmentPair {
                i: 101,
                j: 139,
                k: 1,
                m: 40,
                trace_idx: 1,
            },
            SegmentPair {
                i: 100,
                j: 140,
                k: 1,
                m: 40,
                trace_idx: 2,
            },
        ];
        let params = ClusterParams::default();
        let envs = cluster(&segments, 10, &params);
        assert_eq!(envs.len(), 2);
        assert!(envs[0].ienv <= 11);
        assert!(envs[1].ienv >= 100);
    }
}
