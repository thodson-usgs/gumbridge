import numpy as np
import pandas as pd
import pytest

from gumbridge import site_variances

# Deterministic seed for reproducibility
SEED = 42
rng = np.random.default_rng(SEED)


def make_readings_df(n_sites=3, n_records=6):
    """Build a reproducible readings DataFrame covering all drift bins."""
    rows = []
    drift_values = [0.0, 5.0, 15.0]  # Will map to each provided drift bin
    for s in range(n_sites):
        station_id = f"STA{s:03d}"
        last_clean = None
        last_cal = None
        for i in range(n_records):
            dt = pd.Timestamp(2024, 1, 1) + pd.Timedelta(days=15 * i)
            if last_clean is None:
                last_clean = dt - pd.Timedelta(days=1)  # ensure positive delta
            if last_cal is None:
                last_cal = dt - pd.Timedelta(days=1)
            vc = drift_values[i % len(drift_values)]
            row = dict(
                station_id=station_id,
                datetime=dt,
                Mb=0.0,
                Ma=rng.normal(scale=0.3),
                Fs=0.0,
                Fe=0.0,
                Vs=vc + rng.normal(scale=0.3),
                Vc=vc,
                last_calibration=last_cal,
                last_cleaning=last_clean,
            )
            rows.append(row)
            last_clean = dt
            last_cal = dt
    return pd.DataFrame(rows)


def test_site_variances_shapes():
    """Check that variance/count shapes match expectations for synthetic data."""
    df = make_readings_df()
    bins = [0, 5, 15]
    V, N = site_variances(df, drift_bins=bins)
    assert "Vf" in V.columns
    drift_cols = sorted([c for c in V.columns if c.startswith("Vd_")])
    # All bins should appear because we constructed data for each
    assert len(drift_cols) == len(bins)
    assert V.shape[0] == 3  # sites
    assert "Nf" in N.columns
    nd_cols = [c for c in N.columns if c.startswith("Nd_")]
    assert len(nd_cols) == len(bins)
    assert N.shape[0] == 3


def test_site_variances_missing_columns():
    """Missing required columns should raise a descriptive ValueError."""
    df = make_readings_df().drop(columns=["Mb"])
    with pytest.raises(ValueError):
        site_variances(df)
