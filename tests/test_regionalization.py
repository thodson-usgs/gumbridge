import numpy as np
import pandas as pd
from umbridge import site_variances, estimate_hyperparameters, hierarchical_variance

SEED = 42
rng = np.random.default_rng(SEED)


def synthetic_data(n_sites=5, n_records=6):
    rows = []
    for s in range(n_sites):
        station_id = f"S{s:03d}"
        last_clean = None
        last_cal = None
        for i in range(n_records):
            dt = pd.Timestamp(2024,1,1) + pd.Timedelta(days=15*i)
            if last_clean is None:
                last_clean = dt
            if last_cal is None:
                last_cal = dt
            rows.append(dict(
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
            ))
            last_clean = dt
            last_cal = dt
    return pd.DataFrame(rows)


def compute_S_N():
    df = synthetic_data()
    S, N = site_variances(df, drift_bins=[0,5,15])
    return S, N


def test_estimate_hyperparameters_mom():
    S, N = compute_S_N()
    params = estimate_hyperparameters(S, N, mode='mom')
    assert hasattr(params, 'alpha') and hasattr(params, 'beta')
    assert len(params.alpha) == S.shape[1]
    # Allow NaNs if insufficient data variance; ensure no negative values
    alpha = np.array(params.alpha)
    beta = np.array(params.beta)
    assert not np.any(alpha < 0)
    assert not np.any(beta < 0)


def test_estimate_hyperparameters_mle():
    S, N = compute_S_N()
    params = estimate_hyperparameters(S, N, mode='mle')
    assert hasattr(params, 'alpha') and hasattr(params, 'beta')
    assert len(params.alpha) == S.shape[1]


def test_hierarchical_variance_shapes():
    S, N = compute_S_N()
    params = estimate_hyperparameters(S, N, mode='mom')
    Sp = hierarchical_variance(S, N, params)
    assert Sp.shape == S.shape
    assert list(Sp.columns) == list(S.columns)
