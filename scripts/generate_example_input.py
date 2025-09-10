"""
Generate synthetic inputs and derive site-visit error table (no grouping columns).

Outputs:
- data/readings.csv  (station_id, datetime, Mb, Ma, Fs, Fe, Vs, Vc)
- data/bins.json     (list of calibration bin centers)
- outputs/AllSiteVisitData.csv  (station_id, datetime, errorType, bin, error)
"""

import json
import os
from datetime import datetime, timedelta
from typing import Optional, Sequence

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "outputs")
os.makedirs(DATA, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(11)

# Calibration bins (can be edited by user)
bins = [0.0, 10.0, 50.0, 100.0]
config = {
    "bins": bins,
    "space": "real",
    "sensor_sensitivity": 0.25,  # 2-sigma
    "r": 1.0,
}

with open(os.path.join(DATA, "bins.json"), "w") as f:
    json.dump(config, f, indent=2)


def nearest_bin(values, bins):
    bins = np.asarray(bins, dtype=float)
    vals = np.asarray(values, dtype=float)[:, None]
    idx = np.argmin(np.abs(vals - bins[None, :]), axis=1)
    return bins[idx]


def create_site_visit_file(
    readings_csv: str,
    drift_bins: Optional[Sequence[float]],
) -> pd.DataFrame:
    df = pd.read_csv(readings_csv, parse_dates=["datetime"])
    required = ["station_id", "datetime", "Mb", "Ma", "Fs", "Fe", "Vs", "Vc"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    Ef = (df["Ma"] - df["Mb"]) - (df["Fe"] - df["Fs"])
    Ed = df["Vs"] - df["Vc"]
    bin_vals = nearest_bin(df["Vc"].values, drift_bins)

    rows = []
    for i, r in df.iterrows():
        eF = float(Ef.iloc[i])
        rows.append(
            {
                "station_id": r["station_id"],
                "datetime": r["datetime"],
                "errorType": "F",
                "bin": float("nan"),
                "error": eF,
            }
        )
        eD = float(Ed.iloc[i])
        rows.append(
            {
                "station_id": r["station_id"],
                "datetime": r["datetime"],
                "errorType": "D",
                "bin": float(bin_vals[i]),
                "error": eD,
            }
        )
    return pd.DataFrame(rows)


# --- synthesize readings ---
stations = [f"STA{n:03d}" for n in range(1, 21)]
t0 = datetime(2024, 1, 1)

rows = []
ts_rows = []
for s in stations:
    prev_t = t0
    # site-specific latent variance rates (not used directly; for realism of readings)
    sigma2_f = rng.gamma(shape=3.0, scale=1 / 3.0)
    sigma2_d = {b: rng.gamma(shape=3.0, scale=1 / 3.0) for b in bins}

    n_visits = rng.integers(6, 16)
    for k in range(int(n_visits)):
        dt_days = int(rng.integers(20, 60))
        t = prev_t + timedelta(days=dt_days)
        # Fouling normalized error ~ N(0, sigma2_f)
        eF = rng.normal(0.0, np.sqrt(sigma2_f))
        Mb, Ma, Fs, Fe = 0.0, eF, 0.0, 0.0
        # Drift: choose bin and draw eD
        Vc_true = float(rng.choice(bins))
        eD = rng.normal(0.0, np.sqrt(sigma2_d[Vc_true]))
        Vs, Vc = Vc_true + eD, Vc_true

        # Use previous reading time for last_calibration and last_cleaning
        last_calibration = prev_t.isoformat() if k > 0 else None
        last_cleaning = prev_t.isoformat() if k > 0 else None

        rows.append(
            dict(
                station_id=s,
                datetime=t.isoformat(),
                Mb=Mb,
                Ma=Ma,
                Fs=Fs,
                Fe=Fe,
                Vs=Vs,
                Vc=Vc,
                last_calibration=last_calibration,
                last_cleaning=last_cleaning,
            )
        )
        prev_t = t

    # build a simple time series for CIs (daily over a year), centered around 50 with drift/fouling-like wiggles
    times = [t0 + timedelta(days=i) for i in range(365)]
    base = rng.normal(50.0, 5.0)  # site baseline
    noise = rng.normal(0.0, 1.0, size=len(times))
    value = base + np.cumsum(noise) * 0.8  # random walk
    for tt, vv in zip(times, value, strict=False):
        ts_rows.append(dict(station_id=s, time=tt.isoformat(), value=float(vv)))

readings = pd.DataFrame(rows)
readings.to_csv(os.path.join(DATA, "readings.csv"), index=False)

# Build site-visit error table now and save it (so downstream steps don't need src function)
# sv = create_site_visit_file(os.path.join(DATA, "readings.csv"), bins)
# sv.to_csv(os.path.join(OUT, "AllSiteVisitData.csv"), index=False)


print("Wrote:")
print(" -", os.path.join(DATA, "bins.json"))
print(" -", os.path.join(DATA, "readings.csv"))
# print(" -", os.path.join(OUT, "AllSiteVisitData.csv"))
