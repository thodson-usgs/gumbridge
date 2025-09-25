import numpy as np
import pandas as pd

from gumbridge import estimate_hyperparameters, hierarchical_variance, site_variances

SEED = 42
rng = np.random.default_rng(SEED)


def synthetic_data(n_sites=5, n_records=6):
    """Create a deterministic synthetic calibration dataset."""
    rows = []
    for s in range(n_sites):
        station_id = f"S{s:03d}"
        last_clean = None
        last_cal = None
        for i in range(n_records):
            dt = pd.Timestamp(2024, 1, 1) + pd.Timedelta(days=15 * i)
            if last_clean is None:
                last_clean = dt
            if last_cal is None:
                last_cal = dt
            rows.append(
                dict(
                    station_id=station_id,
                    datetime=dt,
                    Mb=0.0,
                    Ma=rng.normal(scale=0.5),
                    Fs=0.0,
                    Fe=0.0,
                    Vs=10.0 + rng.normal(scale=0.5),
                    Vc=10.0,
                    last_calibration=last_cal,
                    last_cleaning=last_clean,
                )
            )
            last_clean = dt
            last_cal = dt
    return pd.DataFrame(rows)


def compute_V_N():
    """Generate the variance/count matrices used across the tests."""
    df = synthetic_data()
    V, N = site_variances(df, drift_bins=[0, 5, 15])
    return V, N


def test_estimate_hyperparameters_mom():
    """The MoM estimator returns non-negative alpha/beta per bin."""
    V, N = compute_V_N()
    params = estimate_hyperparameters(V, N, mode="mom")
    assert hasattr(params, "alpha") and hasattr(params, "beta")
    assert len(params.alpha) == V.shape[1]
    # Allow NaNs if insufficient data variance; ensure no negative values
    alpha = np.array(params.alpha)
    beta = np.array(params.beta)
    assert not np.any(alpha < 0)
    assert not np.any(beta < 0)


def test_estimate_hyperparameters_mle():
    """The MLE estimator exposes alpha/beta entries for each bin."""
    V, N = compute_V_N()
    params = estimate_hyperparameters(V, N, mode="mle")
    assert hasattr(params, "alpha") and hasattr(params, "beta")
    assert len(params.alpha) == V.shape[1]


def test_hierarchical_variance_shapes():
    """Posterior variances should mirror the input variance frame shape."""
    V, N = compute_V_N()
    params = estimate_hyperparameters(V, N, mode="mom")
    Vp = hierarchical_variance(V, N, params)
    assert Vp.shape == V.shape
    assert list(Vp.columns) == list(V.columns)
