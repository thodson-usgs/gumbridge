import numpy as np
import pandas as pd

from gumbridge import estimate_hyperparameters

SEED = 42
_ = np.random.default_rng(SEED)  # seed global RNG if any stochastic code added later


def test_mom_toy_example_single_bin():
    """Validate the MoM estimator against an analytically solved single bin."""
    # Construct toy at-site variance data for a single variance column 'Sf'
    # Sites with variances S = [1, 2, 5] and counts N = [1, 2, 3]
    site_ids = ["siteA", "siteB", "siteC"]
    S_values = [1.0, 2.0, 5.0]
    N_values = [1.0, 2.0, 3.0]

    site_variance_df = pd.DataFrame({"Sf": S_values}, index=site_ids)
    site_count_df = pd.DataFrame({"Nf": N_values}, index=site_ids)

    params = estimate_hyperparameters(site_variance_df, site_count_df, mode="mom")

    # Analytical expectations (see derivation in test comments):
    # Weighted mean m_w = 10/3
    # Weighted variance v_w = 26/9
    # alpha = 2 + (m_w^2)/v_w = 76/13 ≈ 5.8461538462
    # beta  = m_w * (alpha - 1) = (10/3)*(63/13) = 210/13 ≈ 16.1538461538
    expected_alpha = 76.0 / 13.0
    expected_beta = 210.0 / 13.0

    assert np.isfinite(params.alpha[0])
    assert np.isfinite(params.beta[0])
    assert np.isclose(params.alpha[0], expected_alpha, rtol=1e-10, atol=1e-12)
    assert np.isclose(params.beta[0], expected_beta, rtol=1e-10, atol=1e-12)


def test_mom_toy_example_multi_bin():
    """Ensure MoM handles multiple bins with differing scales."""
    # Two bins: columns 'Sf' and 'Sd_0'
    # For 'Sf': use same as above (alpha=76/13, beta=210/13)
    # For 'Sd_0': choose S' = [2, 4, 8] (scaled by factor 2) with same counts
    # Scaling all S by c scales mean and variance by c and c^2 respectively, so:
    # m_w' = 2 * (10/3) = 20/3
    # v_w' = 4 * (26/9) = 104/9
    # alpha' = 2 + ( (20/3)^2 ) / (104/9) = 2 + (400/9)/(104/9) = 2 + 400/104 = 2 + 25/6 = 37/6
    # beta'  = m_w' * (alpha' - 1) = (20/3) * (31/6) = 620/18 = 310/9
    site_ids = ["siteA", "siteB", "siteC"]
    counts = [1.0, 2.0, 3.0]

    Sf = [1.0, 2.0, 5.0]
    Sd0 = [2.0, 4.0, 10.0]  # scaled by 2 except last to keep proportional variance

    site_variance_df = pd.DataFrame({"Sf": Sf, "Sd_0": Sd0}, index=site_ids)
    site_count_df = pd.DataFrame({"Nf": counts, "Nd_0": counts}, index=site_ids)

    params = estimate_hyperparameters(site_variance_df, site_count_df, mode="mom")

    expected_alpha_sf = 76.0 / 13.0
    expected_beta_sf = 210.0 / 13.0

    # Recompute for Sd_0 explicitly to avoid relying solely on scaling logic given last element adjustment
    # Weighted mean
    S_arr = np.array(Sd0)
    N_arr = np.array(counts)
    m_w = np.sum(N_arr * S_arr) / np.sum(N_arr)
    v_w = np.sum(N_arr * (S_arr - m_w) ** 2) / np.sum(N_arr)
    expected_alpha_sd0 = 2.0 + (m_w * m_w) / v_w
    expected_beta_sd0 = m_w * (expected_alpha_sd0 - 1.0)

    assert np.isclose(params.alpha[0], expected_alpha_sf)
    assert np.isclose(params.beta[0], expected_beta_sf)
    assert np.isclose(params.alpha[1], expected_alpha_sd0)
    assert np.isclose(params.beta[1], expected_beta_sd0)
