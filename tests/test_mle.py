import numpy as np
import pandas as pd
import pytest

from gumbridge import estimate_hyperparameters

try:
    import scipy  # noqa: F401
except Exception:  # pragma: no cover
    pytest.skip("SciPy required for MLE toy test", allow_module_level=True)

SEED = 42
rng = np.random.default_rng(SEED)


def test_mle_scaling_invariance():
    """MLE estimates should preserve alpha under scaling and scale beta proportionally.

    For an inverse-gamma prior: if X ~ IG(alpha, beta), then cX ~ IG(alpha, c*beta).
    Even if estimator is biased relative to a 'true' generating value, internal
    scaling consistency should approximately hold for sufficiently large samples.
    """
    n_sites = 5000
    N_counts = rng.integers(low=15, high=35, size=n_sites).astype(float)

    # Generate base sample from an inverse-gamma with arbitrary parameters
    alpha0 = 4.7
    beta0 = 7.5
    base_gamma = rng.gamma(shape=alpha0, scale=1.0 / beta0, size=n_sites)
    S_base = 1.0 / base_gamma

    # Scale sample
    scale = 3.25
    S_scaled = scale * S_base

    site_ids_base = [f"b{i:05d}" for i in range(n_sites)]
    site_ids_scaled = [f"s{i:05d}" for i in range(n_sites)]
    S_df_base = pd.DataFrame({"Sf": S_base}, index=site_ids_base)
    N_df_base = pd.DataFrame({"Nf": N_counts}, index=site_ids_base)
    S_df_scaled = pd.DataFrame({"Sf": S_scaled}, index=site_ids_scaled)
    N_df_scaled = pd.DataFrame({"Nf": N_counts}, index=site_ids_scaled)

    params_base = estimate_hyperparameters(S_df_base, N_df_base, mode="mle")
    params_scaled = estimate_hyperparameters(S_df_scaled, N_df_scaled, mode="mle")

    a_base, b_base = params_base.alpha[0], params_base.beta[0]
    a_scaled, b_scaled = params_scaled.alpha[0], params_scaled.beta[0]

    # Basic sanity
    assert np.isfinite(a_base) and np.isfinite(b_base)
    assert np.isfinite(a_scaled) and np.isfinite(b_scaled)
    assert a_base > 0 and b_base > 0 and a_scaled > 0 and b_scaled > 0

    # Alpha should be roughly invariant (allow some deviation)
    assert abs(a_scaled - a_base) / a_base < 0.15  # 15% relative difference
    # Beta should scale approximately by 'scale'
    assert abs((b_scaled / b_base) - scale) / scale < 0.20  # 20% relative difference
