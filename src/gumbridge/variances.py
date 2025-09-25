from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .utils import bin_indices

INDEX_COLS = ["station_id", "datetime"]
READINGS_COLS = ["Mb", "Ma", "Fs", "Fe", "Vs", "Vc"]
TIME_DIFF_COLS = ["last_cleaning", "last_calibration"]

# Following TM1D3
# ----------------------------------
# Ma = Monitor before cleaning
# Ma = Monitor after cleaning
# Fs = Field meter reading at the start of servicing
# Fe = Field meter reading at the end of servicing
# Vs = Value of calibration standard
# Vc = Sensor reading of calibration standard


def site_variances(
    readings_df: pd.DataFrame,
    drift_bins: Optional[Sequence[float]] = None,
    transform: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute instantaneous fouling/drift variances for each station.

    Parameters
    ----------
    readings_df : pd.DataFrame
        Site-visit records containing the columns listed in ``READINGS_COLS`` and
        ``TIME_DIFF_COLS``. The frame is sorted internally by station and
        timestamp so the computation is deterministic.
    drift_bins : sequence of float, optional
        Calibration standards used to stratify the drift component. When omitted,
        a single aggregate drift column is produced.
    transform : callable, optional
        Optional transformation applied element-wise to the readings (e.g., log
        transformation). When ``None`` the identity transform is used.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``V`` contains the per-station variances while ``N`` contains the
        measurement counts used as weights by the regionalization step.
    """
    df = readings_df.copy()
    df = df.sort_values(INDEX_COLS)

    if transform is None:
        transform = lambda x: x  # noqa: E731

    # Check required columns
    required = INDEX_COLS + READINGS_COLS + TIME_DIFF_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Apply transformations
    for c in READINGS_COLS:
        df[c] = transform(df[c])

    drift_bins = transform(drift_bins) if drift_bins is not None else None

    # Compute errors for all rows
    Ef = (df["Ma"] - df["Mb"]) - (df["Fe"] - df["Fs"])
    Ed = df["Vs"] - df["Vc"]

    # Compute normalized square errors
    df["Efn"] = normalized_square_errors(
        Ef,
        df["datetime"],
        df["last_cleaning"],
    )

    df["Edn"] = normalized_square_errors(
        Ed,
        df["datetime"],
        df["last_calibration"],
    )

    fouling_mask = ~pd.isna(Ef)

    drift_mask = ~pd.isna(Ed)
    drift = df[drift_mask]
    drift["bin"] = bin_indices(drift["Vc"].values, drift_bins) if drift_bins is not None else 0

    # Compute per station instantaneous fouling variance
    Vf = df[fouling_mask].groupby("station_id")["Efn"].mean().rename("Vf").to_frame()

    # Compute per station instantaneous drift variance
    Vd = drift.groupby(["station_id", "bin"])["Edn"].mean().unstack("bin").add_prefix("Vd_")
    Vd.columns.name = None  # Remove the 'bin' name from columns

    V = Vf.join(Vd, how="outer")

    # Number of fouling measurements
    Nf = df[fouling_mask].groupby("station_id").size().rename("Nf").to_frame()

    # Number of drift measurements
    Nd = drift.groupby(["station_id", "bin"]).size().unstack("bin").add_prefix("Nd_")
    Nd.columns.name = None  # Remove the 'bin' name from columns

    N = Nf.join(Nd, how="outer")

    return V, N


def normalized_square_errors(error, datetime, last_service):
    """Normalize squared errors by days since the last service event."""
    time_deltas = datetime - last_service
    days = time_deltas.dt.days
    result = (error**2) / days
    result[days == 0] = np.nan
    return result
