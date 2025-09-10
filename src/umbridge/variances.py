from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .utils import bin_indices



INDEX_COLS = ["station_id", "datetime"]
READINGS_COLS = ["Mb","Ma","Fs","Fe","Vs","Vc"]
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
        transform: Optional[Callable[[Sequence[float]]]] = None,
        ) -> pd.DataFrame:
    """
    Compute at-site variances.
    """
    df = readings_df.copy()
    df = df.sort_values(INDEX_COLS)

    if transform is None:
        transform = lambda x: x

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
    Sf = (
        df[fouling_mask]
        .groupby("station_id")["Efn"]
        .mean()
        .rename("Sf")
        .to_frame()
    ) 

    # Compute per station instantaneous drift variance
    Sd = (
        drift
        .groupby(["station_id", "bin"])["Edn"]
        .mean()
        .unstack("bin")
        .add_prefix("Sd_")
    )
    Sd.columns.name = None  # Remove the 'bin' name from columns
    
    S = Sf.join(Sd, how="outer")

    # Number of fouling measurements
    Nf = (
        df[fouling_mask]
        .groupby("station_id")
        .size()
        .rename("Nf")
        .to_frame()
    ) 

    # Number of drift measurements
    Nd = (
        drift
        .groupby(["station_id", "bin"])
        .size()
        .unstack("bin")
        .add_prefix("Nd_")
    )
    Nd.columns.name = None  # Remove the 'bin' name from columns
    
    N = Nf.join(Nd, how="outer")

    return S, N


def normalized_square_errors(error, datetime, last_service):
    """
    Compute normalized square errors.

    errors: pd.Series of float
    datetime: pd.Series of datetime
    last_service: pd.Series of datetime
    """
    time_deltas = datetime - last_service
    return (error**2) / time_deltas.dt.days
