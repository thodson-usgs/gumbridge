"""Compute pooled variances for the example readings table.

The script defaults to the repository copy of ``examples/readings.csv`` but a
different CSV can be provided via ``--readings``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gumbridge import estimate_hyperparameters, hierarchical_variance, site_variances


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--readings",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples" / "readings.csv",
        help="Path to the readings CSV (default: repository examples).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    readings_path = args.readings

    if not readings_path.exists():
        raise FileNotFoundError(
            f"Could not locate readings file at {readings_path}. Run from the repository root or pass --readings."
        )

    df = pd.read_csv(
        readings_path,
        parse_dates=["datetime", "last_calibration", "last_cleaning"],
    )

    V, N = site_variances(df, drift_bins=[0, 10, 50, 100])
    params = estimate_hyperparameters(V, N)
    Vp = hierarchical_variance(V, N, params)

    print("Posterior instantaneous variances:")
    print(Vp)


if __name__ == "__main__":
    main()
