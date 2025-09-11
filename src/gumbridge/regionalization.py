"""
Uncertainty analysis regionalization.

Computes posterior variances from at-site variances.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Sequence


import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Input validation decorator for estimator functions
# ---------------------------------------------------------------------------

def _validate_inputs(func):
    """Decorator to validate input arrays V (variances) and N (counts) before estimation.

    This decorator ensures that the input data meets the requirements for the
    inverse-gamma hyperparameter estimation algorithms (MoM and MLE). It performs
    strict validation and raises informative errors if data quality issues are detected.

    Validation Rules:
    -----------------
    * Shape: Both V and N must be 2D arrays with identical shape (sites x bins)
    * V (variances): Must be finite and non-negative (>= 0). Zero variance is valid
      (represents sites with no observed variability)
    * N (counts): Must be finite and non-negative (>= 0). Zero counts are valid
      (sites with no measurements are ignored in estimation)

    Behavior:
    ---------
    * Converts inputs to float arrays if not already
    * Raises ValueError with detailed location information for any invalid entries
    * Passes validated arrays to the wrapped function unchanged

    Parameters:
    -----------
    func : callable
        The function to be decorated (typically _mom_inverse_gamma or _mle_inverse_gamma)

    Returns:
    --------
    callable
        The decorated function that performs validation before calling the original

    Raises:
    -------
    ValueError
        If V or N contain invalid values, with specific details about locations
        and types of violations

    Examples:
    ---------
    >>> @_validate_inputs
    ... def my_estimator(V, N):
    ...     # Estimation logic here
    ...     pass
    """
    def wrapper(V: np.ndarray, N: np.ndarray, *args, **kwargs):
        V = np.asarray(V, dtype=float)
        N = np.asarray(N, dtype=float)
        if V.shape != N.shape:
            raise ValueError("V and N must have identical shape (sites x bins)")
        if V.ndim != 2:
            raise ValueError("V and N must be 2D arrays")
        
        # Zero any NaNs
        # TODO: verify this does not break MLE
        nan_mask = np.isnan(V) | np.isnan(N)
        if np.any(nan_mask):
            num_nans = np.sum(nan_mask)
            print(f"Warning: Found {num_nans} NaN entries in V or N; converting these to 0.")
            V = np.where(nan_mask, 0.0, V)
            N = np.where(nan_mask, 0.0, N)

        
        # Check for invalid V values
        v_invalid = (V < 0) | ~np.isfinite(V)
        if np.any(v_invalid):
            invalid_sites, invalid_bins = np.where(v_invalid)
            raise ValueError(f"Invalid V values found: V must be non-negative and finite. "
                           f"Found {np.sum(v_invalid)} invalid entries at sites/bins: "
                           f"{list(zip(invalid_sites[:5], invalid_bins[:5]))}{'...' if len(invalid_sites) > 5 else ''}")
        
        # Check for invalid N values
        n_invalid = (N < 0) | ~np.isfinite(N)
        if np.any(n_invalid):
            invalid_sites, invalid_bins = np.where(n_invalid)
            raise ValueError(f"Invalid N values found: N must be non-negative and finite. "
                           f"Found {np.sum(n_invalid)} invalid entries at sites/bins: "
                           f"{list(zip(invalid_sites[:5], invalid_bins[:5]))}{'...' if len(invalid_sites) > 5 else ''}")
        
        return func(V, N, *args, **kwargs)

    return wrapper

    def wrapper(V: np.ndarray, N: np.ndarray, *args, **kwargs):
        V = np.asarray(V, dtype=float)
        N = np.asarray(N, dtype=float)
        if V.shape != N.shape:
            raise ValueError("V and N must have identical shape (sites x bins)")
        if V.ndim != 2:
            raise ValueError("V and N must be 2D arrays")
        
        # Zero any NaNs
        # TODO: verify this does not break MLE
        nan_mask = np.isnan(V) | np.isnan(N) | np.isinf(V)
        if np.any(nan_mask):
            num_nans = np.sum(nan_mask)
            # Most likely from sites/bins with no data
            print(f"Warning: Found {num_nans} NaN entries in V or N; converting these to 0.")
            V = np.where(nan_mask, 0.0, V)
            N = np.where(nan_mask, 0.0, N)

        
        # Check for invalid V values
        v_invalid = (V < 0) | ~np.isfinite(V)
        if np.any(v_invalid):
            invalid_sites, invalid_bins = np.where(v_invalid)
            raise ValueError(f"Invalid V values found: V must be non-negative and finite. "
                           f"Found {np.sum(v_invalid)} invalid entries at sites/bins: "
                           f"{list(zip(invalid_sites[:5], invalid_bins[:5]))}{'...' if len(invalid_sites) > 5 else ''}")
        
        # Check for invalid N values
        n_invalid = (N < 0) | ~np.isfinite(N)
        if np.any(n_invalid):
            invalid_sites, invalid_bins = np.where(n_invalid)
            raise ValueError(f"Invalid N values found: N must be non-negative and finite. "
                           f"Found {np.sum(n_invalid)} invalid entries at sites/bins: "
                           f"{list(zip(invalid_sites[:5], invalid_bins[:5]))}{'...' if len(invalid_sites) > 5 else ''}")
        
        return func(V, N, *args, **kwargs)

    return wrapper

# Optional SciPy imports
try:
    from scipy.optimize import minimize
    from scipy.special import digamma, gammaln
except ImportError:  # pragma: no cover

    def gammaln(x):
        x = np.asarray(x, dtype=float)
        return np.vectorize(math.lgamma)(x)

    def digamma(_):
        raise ImportError("SciPy is required for digamma in mode='mle'. Install scipy or use mode='mom'.")

    def minimize(*args, **kwargs):
        raise ImportError("SciPy is required for minimize in mode='mle'. Install scipy or use mode='mom'.")


@dataclass
class IGParams:
    alpha: Sequence[float]
    beta: Sequence[float]

    @property
    def mean(self) -> np.ndarray:
        alpha = np.asarray(self.alpha)
        beta = np.asarray(self.beta)
        return np.where(alpha > 1, beta / (alpha - 1), np.nan)

    @property
    def var(self) -> np.ndarray:
        alpha = np.asarray(self.alpha)
        beta = np.asarray(self.beta)
        return np.where(alpha > 2, (beta**2) / ((alpha - 1) ** 2 * (alpha - 2)), np.nan)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "alpha": self.alpha,
                "beta": self.beta,
            }
        )


@_validate_inputs
def _mom_inverse_gamma(V: np.ndarray, N: np.ndarray) -> IGParams:
    """Weighted method of moments estimate of inverse-gamma parameters.

    V : np.ndarray
        Array of at-site variances. Rows correspond to sites.
    N : np.ndarray
        Array of counts of measurements at each site.
    """
    V = np.asarray(V, dtype=float)
    N = np.asarray(N, dtype=float)

    n_bins = V.shape[1]
    alphas = np.zeros(n_bins)
    betas = np.zeros(n_bins)

    # Compute parameters for each bin (column)
    for j in range(n_bins):
        V_j = V[:, j]
        N_j = N[:, j]
        denom = np.sum(N_j)
        if denom <= 0 or np.count_nonzero(N_j) < 2:
            alphas[j] = np.nan
            betas[j] = np.nan
            continue
        m_w = float(np.sum(N_j * V_j) / denom)
        diff = V_j - m_w
        v_w = float(np.sum(N_j * diff * diff) / denom)
        if not np.isfinite(v_w) or v_w <= 0:
            alphas[j] = np.nan
            betas[j] = np.nan
            continue

        # Method of moments formulas
        alphas[j] = 2.0 + (m_w * m_w) / v_w
        betas[j] = m_w * (alphas[j] - 1.0)

    # Return as matrix with shape (2, n_bins): [alphas; betas]
    return IGParams(alphas, betas)


@_validate_inputs
def _mle_inverse_gamma(V: np.ndarray, N: np.ndarray) -> IGParams:
    """Maximum likelihood estimate of inverse-gamma parameters.

    V : np.ndarray
        Array of at-site variances. Rows correspond to sites.
    N : np.ndarray
        Array of counts of measurements at each site.
    """
    V = np.asarray(V, dtype=float)
    N = np.asarray(N, dtype=float)

    n_bins = V.shape[1]
    alphas = np.zeros(n_bins)
    betas = np.zeros(n_bins)

    # Process each bin (column) separately
    for j in range(n_bins):
        V_j = V[:, j]
        N_j = N[:, j]
        valid_mask = (V_j > 0) & (N_j > 0)
        if np.sum(valid_mask) < 2:
            alphas[j] = np.nan
            betas[j] = np.nan
            continue

        V_valid = V_j[valid_mask]
        N_valid = N_j[valid_mask]

        # Compute geometric mean for this bin
        gmn_y = _geometric_mean_pos(V_valid)

        if not np.isfinite(gmn_y):
            alphas[j] = np.nan
            betas[j] = np.nan
            continue

        # Use MoM estimates as initial values
        # Create single-bin arrays for MoM computation
        V_single = V_valid.reshape(-1, 1)
        N_single = N_valid.reshape(-1, 1)
        mom_params = _mom_inverse_gamma(V_single, N_single)
        
        alpha0 = mom_params.alpha[0]
        beta0 = mom_params.beta[0]
        
        if not np.isfinite(alpha0) or not np.isfinite(beta0):
            alphas[j] = np.nan
            betas[j] = np.nan
            continue

        try:
            alpha_hat, beta_hat, fit_info = _fit_alpha_beta_mle(N_valid, V_valid, gmn_y, alpha0, beta0)
            if (not np.isfinite(alpha_hat)) or (not np.isfinite(beta_hat)) or alpha_hat <= 1:
                raise ValueError("Invalid MLE result")
            alphas[j] = alpha_hat
            betas[j] = beta_hat
        except Exception:
            # Fallback to MoM initialization if optimizer fails
            alphas[j] = alpha0 if np.isfinite(alpha0) else np.nan
            betas[j] = beta0 if np.isfinite(beta0) else np.nan
        
    return IGParams(alphas, betas)


def _geometric_mean_pos(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[(x > 0) & np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.exp(np.mean(np.log(x))))


def _loglike_alpha_beta(alpha: float, beta: float, n_visit: np.ndarray, s2_hat: np.ndarray, gmn_y: float) -> float:
    """Log marginal likelihood for hierarchical Normal / Inverse-Gamma model.

    Assumed generative model (per site j):
        sigma_j^2 ~ IG(alpha, beta)
        y_{j,i} | sigma_j^2 ~ Normal(0, sigma_j^2),  i=1..n_j

    Let s_j^2 = (1/n_j) * sum_i y_{j,i}^2  (the unbiased constant (n_j-1)/n_j is ignored here
    for simplicity). Then integrating out sigma_j^2 gives the marginal likelihood:

        p(data_j | alpha, beta) ∝ beta^alpha / Γ(alpha) * Γ(alpha + n_j/2)
                                  / (beta + n_j * s_j^2 / 2)^{alpha + n_j/2}

    Terms not depending on (alpha, beta) are omitted (or collapsed using a geometric
    mean approximation gmn_y for numerical stability); this does not affect the MLE.

    Parameters
    ----------
    alpha, beta : float
        Inverse-gamma shape and scale hyperparameters.
    n_visit : array-like
        Sample sizes n_j per site.
    s2_hat : array-like
        Sample variance estimates s_j^2 per site (here provided by the at-site variance
        estimator upstream).
    gmn_y : float
        Geometric mean of s_j^2 (used only inside a constant term that does not affect
        the optimizer's argmax but keeps magnitudes moderate).
    """
    n_visit = np.asarray(n_visit, dtype=float)
    s2_hat = np.asarray(s2_hat, dtype=float)
    term_const = -(n_visit / 2.0) * np.log(2.0 * np.pi * gmn_y)
    term_prior = alpha * np.log(beta) - gammaln(alpha)
    term_gamma = gammaln(alpha + n_visit / 2.0)
    term_scale = -(alpha + n_visit / 2.0) * np.log(n_visit * s2_hat / 2.0 + beta)
    return float(np.sum(term_const + term_prior + term_gamma + term_scale))


def _grad_alpha_beta(alpha: float, beta: float, n_visit: np.ndarray, s2_hat: np.ndarray) -> np.ndarray:
    n_visit = np.asarray(n_visit, dtype=float)
    s2_hat = np.asarray(s2_hat, dtype=float)
    A = alpha + n_visit / 2.0
    B = n_visit * s2_hat / 2.0 + beta
    d_alpha = np.sum(np.log(beta) - digamma(alpha) + digamma(A) - np.log(B))
    d_beta = np.sum(alpha / beta - A / B)
    return np.array([float(d_alpha), float(d_beta)], dtype=float)


def _fit_alpha_beta_mle(
    n_visit: np.ndarray, s2_hat: np.ndarray, gmn_y: float, alpha0: float = 2.5, beta0: float | None = None
) -> tuple[float, float, dict]:
    if beta0 is None:
        mean_term = np.mean(n_visit * s2_hat / 2.0)
        beta0 = float(mean_term) if np.isfinite(mean_term) else 1.0

    def nll(u):
        a = np.exp(u[0])
        b = np.exp(u[1])
        return -_loglike_alpha_beta(a, b, n_visit, s2_hat, gmn_y)

    def nll_grad(u):
        a = np.exp(u[0])
        b = np.exp(u[1])
        ga, gb = _grad_alpha_beta(a, b, n_visit, s2_hat)
        return np.array([-ga * a, -gb * b], dtype=float)

    x0 = np.log([max(alpha0, 1.1), max(beta0, 1e-8)])
    res = minimize(nll, x0=x0, jac=nll_grad, method="L-BFGS-B")
    a_hat, b_hat = np.exp(res.x)
    return float(a_hat), float(b_hat), {"success": bool(res.success), "message": str(res.message)}


def estimate_hyperparameters(
    site_variance_df: pd.DataFrame,
    site_count_df: pd.DataFrame,
    mode: str = "mom",
) -> pd.DataFrame:
    """
    Estimate hyperparameters of the inverse-gamma prior on variances.

    site_variance_df : pd.DataFrame
        DataFrame indexed by "station_id" with columns containing at-site variances
        for fouling and drift for each calibration standard, e.g. "Vf", "Vd_0", "Vd_1", etc.
    site_count_df : pd.DataFrame
        DataFrame indexed by "station_id" with columns containing counts of measurements
        for fouling and each calibration bin, e.g. "Nf", "Nd_0", "Nd_1", etc.
    mode : str, optional
        Method for estimating hyperparameters. One of {"mom","mle"}. Default is "mom".
        "mom" uses method of moments; "mle" uses maximum likelihood estimation.

    """
    mode = mode.lower()
    if mode not in {"mom", "mle"}:
        raise ValueError("mode must be one of {'mom','mle'}")
    V = site_variance_df.to_numpy()
    N = site_count_df.to_numpy()

    if mode == "mom":
        params = _mom_inverse_gamma(V, N)
    elif mode == "mle":
        params = _mle_inverse_gamma(V, N)
    else:
        raise ValueError("mode must be one of {'mom','mle'}")

    return params


def hierarchical_variance(
    site_variance_df: pd.DataFrame,
    site_count_df: pd.DataFrame,
    gamma: IGParams,
) -> pd.DataFrame:
    """
    Hierarchical (posterior-mean) instantaneous variances per site/bin.
    """
    V = site_variance_df.to_numpy()
    N = site_count_df.to_numpy()

    m = gamma.mean
    alpha = gamma.alpha

    w = N / (N + 2.0 * (alpha - 1.0))
    Vp = w * V + (1 - w) * m

    return pd.DataFrame(Vp, index=site_variance_df.index, columns=site_variance_df.columns)
