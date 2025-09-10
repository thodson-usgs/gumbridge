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


# Optional SciPy imports
try:
    from scipy.special import gammaln, digamma
    from scipy.optimize import minimize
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
        return np.where(alpha > 2, (beta**2) / ((alpha - 1)**2 * (alpha - 2)), np.nan)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "alpha": self.alpha,
            "beta": self.beta,
        })


def _mom_inverse_gamma(S: np.ndarray, N: np.ndarray) -> IGParams:
    """ Weighted method of moments estimate of inverse-gamma parameters.
     
    S : np.ndarray
        Array of at-site variances. Rows correspond to sites.
    N : np.ndarray
        Array of counts of measurements at each site.
    """
    S = np.asarray(S, dtype=float)
    N = np.asarray(N, dtype=float)

    # Replace non-positive, non-finite, and nan values with 0
    S = np.where((S > 0) & np.isfinite(S), S, 0)
    N = np.where((S > 0) & np.isfinite(S), N, 0)

    n_bins = S.shape[1]
    alphas = np.zeros(n_bins)
    betas = np.zeros(n_bins)
    
    # Compute parameters for each bin (column)
    for j in range(n_bins):
        S_j = S[:, j]
        N_j = N[:, j]
           
        # Weighted mean and variance for this bin
        m_w = float(np.sum(N_j * S_j) / np.sum(N_j))
        v_w = float(np.sum(N_j * (S_j - m_w)**2) / np.sum(N_j))
        
        # Method of moments formulas
        alphas[j] = 2.0 + (m_w * m_w) / v_w
        betas[j] = m_w * (alphas[j] - 1.0)
    
    # Return as matrix with shape (2, n_bins): [alphas; betas]
    return IGParams(alphas, betas)


def _mle_inverse_gamma(S: np.ndarray, N: np.ndarray) -> IGParams:
    """ Maximum likelihood estimate of inverse-gamma parameters.
     
    S : np.ndarray
        Array of at-site variances. Rows correspond to sites.
    N : np.ndarray
        Array of counts of measurements at each site.
    """
    S = np.asarray(S, dtype=float)
    N = np.asarray(N, dtype=float)

    # Replace non-positive, non-finite, and nan values with 0
    S = np.where((S > 0) & np.isfinite(S), S, 0)
    N = np.where((N > 0) & np.isfinite(N), N, 0)

    n_bins = S.shape[1]
    alphas = np.zeros(n_bins)
    betas = np.zeros(n_bins)
    
    # Process each bin (column) separately
    for j in range(n_bins):
        S_j = S[:, j]
        N_j = N[:, j]
        
        # Filter out non-positive values for this bin
        valid_mask = (S_j > 0) & (N_j > 0) & np.isfinite(S_j) & np.isfinite(N_j)
        
        if np.sum(valid_mask) < 2:  # Need at least 2 valid observations
            alphas[j] = np.nan
            betas[j] = np.nan
            continue
            
        S_valid = S_j[valid_mask]
        N_valid = N_j[valid_mask]
        
        # Compute geometric mean for this bin
        gmn_y = _geometric_mean_pos(S_valid)
        
        if not np.isfinite(gmn_y):
            alphas[j] = np.nan
            betas[j] = np.nan
            continue
        
        # Use MoM estimates as initial values
        m_w = float(np.sum(N_valid * S_valid) / np.sum(N_valid))
        v_w = float(np.sum(N_valid * (S_valid - m_w)**2) / np.sum(N_valid))
        
        if v_w <= 0:
            alphas[j] = np.nan
            betas[j] = np.nan
            continue
            
        alpha0 = 2.0 + (m_w * m_w) / v_w
        beta0 = m_w * (alpha0 - 1.0)
        
        # Fit MLE for this bin
        try:
            alpha_hat, beta_hat, fit_info = _fit_alpha_beta_mle(
                N_valid, S_valid, gmn_y, alpha0, beta0
            )
            alphas[j] = alpha_hat
            betas[j] = beta_hat
        except Exception:
            # Fall back to MoM if MLE fails
            alphas[j] = alpha0
            betas[j] = beta0
    
    return IGParams(alphas, betas)


def _geometric_mean_pos(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[(x > 0) & np.isfinite(x)]
    if x.size == 0:
        return float('nan')
    return float(np.exp(np.mean(np.log(x))))


def _loglike_alpha_beta(
        alpha: float,
        beta: float,
        n_visit: np.ndarray,
        s2_hat: np.ndarray,
        gmn_y: float
        ) -> float:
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


def _grad_alpha_beta(
        alpha: float,
        beta: float,
        n_visit: np.ndarray,
        s2_hat: np.ndarray
        ) -> np.ndarray:
    n_visit = np.asarray(n_visit, dtype=float)
    s2_hat = np.asarray(s2_hat, dtype=float)
    A = alpha + n_visit / 2.0
    B = n_visit * s2_hat / 2.0 + beta
    d_alpha = np.sum(np.log(beta) - digamma(alpha) + digamma(A) - np.log(B))
    d_beta  = np.sum(alpha / beta - A / B)
    return np.array([float(d_alpha), float(d_beta)], dtype=float)


def _fit_alpha_beta_mle(
    n_visit: np.ndarray,
    s2_hat: np.ndarray,
    gmn_y: float,
    alpha0: float = 2.5,
    beta0: float | None = None
    ) -> tuple[float, float, dict]:
    if beta0 is None:
        mean_term = np.mean(n_visit * s2_hat / 2.0)
        beta0 = float(mean_term) if np.isfinite(mean_term) else 1.0

    def nll(u):
        a = np.exp(u[0]); b = np.exp(u[1])
        return -_loglike_alpha_beta(a, b, n_visit, s2_hat, gmn_y)

    def nll_grad(u):
        a = np.exp(u[0]); b = np.exp(u[1])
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
        for fouling and each drift bin, e.g. "Sf", "Sd_0", "Sd_10", etc.
    site_count_df : pd.DataFrame
        DataFrame indexed by "station_id" with columns containing counts of measurements
        for fouling and each drift bin, e.g. "Nf", "Nd_0", "Nd_10", etc.
    mode : str, optional
        Method for estimating hyperparameters. One of {"mom","mle"}. Default is "mom".
        "mom" uses method of moments; "mle" uses maximum likelihood estimation. 

    """
    mode = mode.lower()
    if mode not in {"mom","mle"}:
        raise ValueError("mode must be one of {'mom','mle'}")
    S = site_variance_df.to_numpy()
    N = site_count_df.to_numpy()

    if mode == "mom":
        params = _mom_inverse_gamma(S, N)
    elif mode == "mle":
        params = _mle_inverse_gamma(S, N)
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
    S = site_variance_df.to_numpy()
    N = site_count_df.to_numpy()

    m = gamma.mean
    alpha = gamma.alpha

    w = N / (N + 2.0 * (alpha - 1.0))
    Sp = w * S + (1 - w) * m

    return pd.DataFrame(
        Sp,
        index=site_variance_df.index,
        columns=site_variance_df.columns
        )
