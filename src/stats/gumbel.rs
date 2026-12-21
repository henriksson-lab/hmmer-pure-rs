//! Gumbel (type I extreme value) distribution functions.
//! Direct port of Easel's esl_gumbel.c.
//!
//! `x` and the location/offset `mu` use the same units (for example, bits
//! when evaluating calibrated bit scores). `lambda` is a positive rate, or
//! inverse scale, in reciprocal units. Evaluators do not validate parameters.
//! Functions named `log*` return natural logarithms; densities are not point
//! probabilities for these continuous distributions.

use crate::errors::{HmmerError, HmmerResult};
use crate::util::cmath::c_sqrt_f64;
use crate::util::cmath::{c_exp_f64, c_log_f64, c_pow_f64};

const SMALLX1: f64 = 5e-9;

/// Probability density at `x` for a Gumbel with location `mu` and rate `lambda`.
///
/// Let y = lambda*(x-mu); returns lambda * exp(-y - exp(-y)).
/// Useful dynamic range is roughly -6.5 <= y <= 710 for f64.
/// Port of Easel `esl_gumbel_pdf`.
pub fn pdf(x: f64, mu: f64, lambda: f64) -> f64 {
    let y = lambda * (x - mu);
    lambda * c_exp_f64(-y - c_exp_f64(-y))
}

/// Natural logarithm of the Gumbel probability density at `x`.
///
/// Equals log(lambda) - y - exp(-y) where y = lambda*(x-mu).
/// Port of Easel `esl_gumbel_logpdf`.
pub fn logpdf(x: f64, mu: f64, lambda: f64) -> f64 {
    let y = lambda * (x - mu);
    c_log_f64(lambda) - y - c_exp_f64(-y)
}

/// Cumulative distribution P(X <= x) for the Gumbel.
///
/// Returns exp(-exp(-y)) with y = lambda*(x-mu).
/// Port of Easel `esl_gumbel_cdf`.
pub fn cdf(x: f64, mu: f64, lambda: f64) -> f64 {
    let y = lambda * (x - mu);
    c_exp_f64(-c_exp_f64(-y))
}

/// Log cumulative distribution log P(X <= x) for the Gumbel.
///
/// Equals -exp(-y) with y = lambda*(x-mu).
/// Port of Easel `esl_gumbel_logcdf`.
pub fn logcdf(x: f64, mu: f64, lambda: f64) -> f64 {
    let y = lambda * (x - mu);
    -c_exp_f64(-y)
}

/// Right tail mass P(X > x) = 1 - CDF for the Gumbel.
///
/// Uses the 1 - e^x ~ -x approximation when e^-y is tiny to avoid cancellation.
/// Port of Easel `esl_gumbel_surv`.
pub fn surv(x: f64, mu: f64, lambda: f64) -> f64 {
    let y = lambda * (x - mu);
    let ey = -c_exp_f64(-y);
    if ey.abs() < SMALLX1 {
        -ey
    } else {
        1.0 - c_exp_f64(ey)
    }
}

/// Log survival log P(X > x) for the Gumbel.
///
/// Real calculation is log(1 - exp(-exp(-y))); two limiting approximations
/// are used at the small/large-y extremes for numerical stability.
/// Port of Easel `esl_gumbel_logsurv`.
pub fn logsurv(x: f64, mu: f64, lambda: f64) -> f64 {
    let y = lambda * (x - mu);
    let ey = -c_exp_f64(-y);

    if ey.abs() < SMALLX1 {
        -y
    } else if c_exp_f64(ey).abs() < SMALLX1 {
        -c_exp_f64(ey)
    } else {
        c_log_f64(1.0 - c_exp_f64(ey))
    }
}

/// Inverse CDF: return quantile x such that P(X <= x) = p.
///
/// Port of Easel `esl_gumbel_invcdf`.
///
/// `p` is a probability strictly between 0 and 1 for a finite quantile.
/// `mu` is the location and `lambda` the positive inverse scale; the returned
/// quantile has the same units as `mu`. Inputs are not validated.
pub fn invcdf(p: f64, mu: f64, lambda: f64) -> f64 {
    mu - (c_log_f64(-c_log_f64(p)) / lambda)
}

/// Inverse survivor: return quantile x at which the right tail mass equals `p`.
///
/// Uses log(1-p) ~ -p and log(p) ~ (p^p - 1)/p for small `p` to avoid
/// the inf at p < ~1e-15. Port of Easel `esl_gumbel_invsurv`.
///
/// `p` is a probability strictly between 0 and 1 for a finite quantile.
/// `mu` is the location and `lambda` the positive inverse scale; the returned
/// quantile has the same units as `mu`. Inputs are not validated.
pub fn invsurv(p: f64, mu: f64, lambda: f64) -> f64 {
    let log_part = if p < SMALLX1 {
        (c_pow_f64(p, p) - 1.0) / p
    } else {
        c_log_f64(-c_log_f64(1.0 - p))
    };
    mu - (log_part / lambda)
}

/// Evaluate Lawless equation 4.1.6 and its derivative at `lambda`.
///
/// Returns `(f, df)` where the ML estimate of lambda is the root of `f`.
/// Used by Newton-Raphson and bisection inside `fit_complete`.
fn lawless416(x: &[f64], lambda: f64) -> (f64, f64) {
    let n = x.len() as f64;
    let mut esum = 0.0_f64;
    let mut xesum = 0.0_f64;
    let mut xxesum = 0.0_f64;
    let mut xsum = 0.0_f64;

    for &xi in x {
        let e = c_exp_f64(-lambda * xi);
        xsum += xi;
        xesum += xi * e;
        xxesum += xi * xi * e;
        esum += e;
    }

    let f = (1.0 / lambda) - (xsum / n) + (xesum / esum);
    let df = (xesum / esum) * (xesum / esum) - (xxesum / esum) - (1.0 / (lambda * lambda));
    (f, df)
}

/// Maximum likelihood fit of Gumbel parameters (mu, lambda) to complete data.
///
/// Uses `Lawless82`: Newton-Raphson on equation 4.1.6 for lambda, then
/// 4.1.5 to recover mu. Falls back to bisection if Newton-Raphson stalls.
/// Needs ~1000+ samples for a reliable lambda estimate. Returns
/// `HmmerError::NoResult` if the search cannot bracket/converge.
/// Port of Easel `esl_gumbel_FitComplete`.
///
/// `x` contains uncensored observations in a common unit. Use finite samples
/// with nonzero variance. Returns `(location, inverse_scale)`, with units of
/// `x` and reciprocal units respectively. Fewer than two samples returns
/// `HmmerError::InvalidArg`; degenerate or nonfinite data are not prevalidated.
pub fn fit_complete(x: &[f64]) -> HmmerResult<(f64, f64)> {
    let n = x.len();
    if n <= 1 {
        return Err(HmmerError::InvalidArg(
            "Need more than 1 sample for Gumbel fit".to_string(),
        ));
    }

    // 1. Initial guess at lambda
    // Easel's esl_stats_DMean forms both moments in sample order.
    let mut sum = 0.0;
    let mut squared_sum = 0.0;
    for &sample in x {
        sum += sample;
        squared_sum += sample * sample;
    }
    let variance = ((squared_sum - sum * sum / n as f64) / (n - 1) as f64).abs();
    let initial_lambda = std::f64::consts::PI / c_sqrt_f64(6.0 * variance);
    let mut lambda = initial_lambda;

    // 2. Newton/Raphson to solve Lawless 4.1.6
    let tol = 1e-5;
    let mut converged = false;
    for _ in 0..100 {
        let (fx, dfx) = lawless416(x, lambda);
        if fx.abs() < tol {
            converged = true;
            break;
        }
        lambda -= fx / dfx;
        if lambda <= 0.0 {
            lambda = 0.001;
        }
    }

    // 2.5: Fallback to bisection if Newton/Raphson failed
    if !converged {
        let mut left = 0.0_f64;
        let mut right = initial_lambda;
        // Easel evaluates the last Newton iterate before expanding the bracket.
        let (mut fx, _) = lawless416(x, lambda);
        while fx > 0.0 {
            right *= 2.0;
            if right > 1000.0 {
                return Err(HmmerError::NoResult);
            }
            let result = lawless416(x, right);
            fx = result.0;
        }

        converged = false;
        for _ in 0..100 {
            let mid = (left + right) / 2.0;
            let (fx, _) = lawless416(x, mid);
            if fx.abs() < tol {
                lambda = mid;
                converged = true;
                break;
            }
            if fx > 0.0 {
                left = mid;
            } else {
                right = mid;
            }
        }

        if !converged {
            return Err(HmmerError::NoResult);
        }
    }

    // 3. Substitute into Lawless 4.1.5 to find mu
    let esum: f64 = x.iter().map(|&xi| c_exp_f64(-lambda * xi)).sum();
    let mu = -c_log_f64(esum / n as f64) / lambda;

    Ok((mu, lambda))
}

/// ML estimate of `mu` given a known (or fixed) `lambda` for complete data.
///
/// Straight simplification of `fit_complete`: substitute lambda directly
/// into Lawless 4.1.5. Errors if n <= 1. Port of `esl_gumbel_FitCompleteLoc`.
///
/// `x` contains uncensored observations; `lambda` is a positive inverse
/// scale in reciprocal sample units. Returns the location in sample units.
/// The function checks the sample count, but does not validate `lambda` or
/// the finiteness of the observations.
pub fn fit_complete_loc(x: &[f64], lambda: f64) -> HmmerResult<f64> {
    let n = x.len();
    if n <= 1 {
        return Err(HmmerError::InvalidArg(
            "Need more than 1 sample for Gumbel fit".to_string(),
        ));
    }
    let esum: f64 = x.iter().map(|&xi| c_exp_f64(-lambda * xi)).sum();
    let mu = -c_log_f64(esum / n as f64) / lambda;
    Ok(mu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_complete_fit_matches_easel_failure() {
        let x = [5.045302777038887, 5.061639418778941];
        assert!(matches!(fit_complete(&x), Err(HmmerError::NoResult)));
    }

    #[test]
    fn test_surv_basic() {
        // P(X > mu) for standard Gumbel should be 1 - e^{-1} ≈ 0.6321
        let p = surv(0.0, 0.0, 1.0);
        assert!((p - (1.0 - c_exp_f64(-1.0))).abs() < 1e-10);
    }

    #[test]
    fn test_invsurv_basic() {
        let mu = 10.0;
        let lambda = 0.5;
        let p = surv(15.0, mu, lambda);
        let x = invsurv(p, mu, lambda);
        assert!((x - 15.0).abs() < 1e-6, "x={}, expected 15.0", x);
    }
}
