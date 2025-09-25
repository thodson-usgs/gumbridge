#!/usr/bin/env python3
"""Demonstrate the combined error model using synthetic site checks.

The script creates a synthetic time series with random fouling/calibration
visits, writes the resulting table to ``error_timeseries_demo.csv``, and, when
Matplotlib is available, saves a companion plot. Use ``--output-dir`` to control
where artifacts are written.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:  # Optional dependency
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - plotting requires optional extra
    plt = None

from gumbridge.model import CombinedErrorModel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for generated CSV/PNG artifacts (default: current working directory).",
    )
    return parser.parse_args(argv)


def generate_check_visits(start_date, end_date, avg_interval_days=30, coincidence_rate=0.5, seed=42):
    """
    Generate random check visit dates with specified coincidence rate.

    Parameters
    ----------
    start_date : datetime
        Start date for generating visits
    end_date : datetime
        End date for generating visits
    avg_interval_days : int
        Average interval between visits in days
    coincidence_rate : float
        Fraction of visits where calibration and fouling checks coincide (0-1)
    seed : int
        Random seed for reproducibility

    Returns
    -------
    tuple
        (fouling_checks, calibration_checks) as lists of numpy datetime64
    """
    rng = np.random.default_rng(seed)

    # Generate base visit schedule
    total_days = (end_date - start_date).days
    n_visits = int(total_days / avg_interval_days)

    # Generate visit dates with some randomness
    visit_intervals = rng.exponential(avg_interval_days, n_visits)
    visit_dates = []

    # Start with coincident check at the beginning
    visit_dates.append(start_date)
    current_date = start_date

    for interval in visit_intervals:
        current_date += timedelta(days=interval)
        if current_date > end_date:
            break
        visit_dates.append(current_date)

    # Decide which visits are coincident (first is always coincident)
    n_actual_visits = len(visit_dates)
    coincident_mask = rng.random(n_actual_visits) < coincidence_rate
    coincident_mask[0] = True  # Force first visit to be coincident

    # Generate separate fouling and calibration schedules
    fouling_checks = []
    calibration_checks = []

    for i, date in enumerate(visit_dates):
        if coincident_mask[i]:
            # Both checks happen on same day
            fouling_checks.append(date)
            calibration_checks.append(date)
        else:
            # Randomly assign to either fouling or calibration
            if rng.random() < 0.5:
                fouling_checks.append(date)
            else:
                calibration_checks.append(date)

    # Convert to numpy datetime64
    fouling_checks = [np.datetime64(d) for d in fouling_checks]
    calibration_checks = [np.datetime64(d) for d in calibration_checks]

    return fouling_checks, calibration_checks


def create_synthetic_timeseries(start_date, end_date, freq="1D"):
    """
    Create a synthetic measurement time series.

    Parameters
    ----------
    start_date : datetime
        Start date
    end_date : datetime
        End date
    freq : str
        Pandas frequency string for time series

    Returns
    -------
    tuple
        (time_array, measurements) where time_array is numpy datetime64 and
        measurements are synthetic sensor readings
    """
    # Create time index
    time_index = pd.date_range(start_date, end_date, freq=freq)
    time_array = time_index.values.astype("datetime64[D]")

    # Generate synthetic measurements (e.g., water quality parameter)
    n_points = len(time_array)
    rng = np.random.default_rng(123)

    # Base signal with trend and seasonal variation
    t = np.arange(n_points)
    trend = 0.01 * t  # Slow trend
    seasonal = 2 * np.sin(2 * np.pi * t / 365.25)  # Annual cycle
    noise = rng.normal(0, 0.5, n_points)  # Random noise

    measurements = 10 + trend + seasonal + noise  # Base level around 10
    measurements = np.maximum(measurements, 0)  # Ensure positive values

    return time_array, measurements


def main(argv: list[str] | None = None) -> None:
    """Run the CI demo with optional command-line overrides."""
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== GUMBridge Model Usage Demo ===\n")

    # Setup time period
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)

    print(f"Simulation period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

    # Generate check visit schedules
    fouling_checks, calibration_checks = generate_check_visits(
        start_date,
        end_date,
        avg_interval_days=45,  # ~8 visits per year
        coincidence_rate=0.5,  # 50% coincidence
    )

    print(f"Generated {len(fouling_checks)} fouling check visits")
    print(f"Generated {len(calibration_checks)} calibration check visits")

    # Count coincident visits
    fouling_set = set(fouling_checks)
    calibration_set = set(calibration_checks)
    coincident_visits = fouling_set.intersection(calibration_set)
    print(
        "Coincident visits: ",
        f"{len(coincident_visits)} ({len(coincident_visits) / max(len(fouling_checks), len(calibration_checks)) * 100:.1f}%)",
    )

    # Extend timeline by one month past the last check
    all_checks = fouling_checks + calibration_checks
    if all_checks:
        last_check = max(all_checks)
        # Convert to datetime and add one month
        last_check_date = pd.to_datetime(last_check).to_pydatetime()
        extended_end_date = last_check_date + timedelta(days=30)  # Approximately one month
        # Use the later of original end_date or extended date
        analysis_end_date = max(end_date, extended_end_date)
    else:
        analysis_end_date = end_date

    print(f"Analysis period extended to: {analysis_end_date.strftime('%Y-%m-%d')}")

    # Create synthetic measurement time series (extended period)
    time_array, measurements = create_synthetic_timeseries(start_date, analysis_end_date, freq="1D")
    print(f"Generated {len(time_array)} daily measurements")

    # Setup error model parameters
    fouling_variance = 0.05  # Variance for fouling error
    calibration_variance = 0.03  # Variance for different measurement ranges
    sensor_variance = 0.1  # Base sensor variance

    print("\nError model parameters:")
    print(f"  Fouling variance: {fouling_variance}")
    print(f"  Calibration variance by bin: {calibration_variance}")
    print(f"  Sensor variance: {sensor_variance}")

    # Create combined error model
    model = CombinedErrorModel(
        fouling_variance=fouling_variance,
        calibration_variance=calibration_variance,
        sensor_variance=sensor_variance,
        fouling_checks=fouling_checks,
        calibration_checks=calibration_checks,
    )

    # Predict error components
    fouling_error, calibration_error, sensor_error = model.predict(time_array, measurements, components=True)
    total_error = fouling_error + calibration_error + sensor_error

    print(f"\nError prediction completed for {len(time_array)} time points")
    print(f"Mean total error variance: {np.mean(total_error):.4f}")
    print(
        "Mean fouling contribution: ",
        f"{np.mean(fouling_error):.4f} ({np.mean(fouling_error) / np.mean(total_error) * 100:.1f}%)",
    )
    print(
        "Mean calibration contribution: ",
        f"{np.mean(calibration_error):.4f} ({np.mean(calibration_error) / np.mean(total_error) * 100:.1f}%)",
    )
    print(
        "Mean sensor contribution: ",
        f"{np.mean(sensor_error):.4f} ({np.mean(sensor_error) / np.mean(total_error) * 100:.1f}%)",
    )

    # Create output DataFrame
    results_df = pd.DataFrame(
        {
            "date": pd.to_datetime(time_array),
            "measurement": measurements,
            "fouling_error": fouling_error,
            "calibration_error": calibration_error,
            "sensor_error": sensor_error,
            "total_error": total_error,
            "error_std": np.sqrt(total_error),
        }
    )

    # Add visit indicators
    fouling_dates = pd.to_datetime([np.datetime64(d, "D") for d in fouling_checks])
    calibration_dates = pd.to_datetime([np.datetime64(d, "D") for d in calibration_checks])

    results_df["fouling_visit"] = results_df["date"].isin(fouling_dates)
    results_df["calibration_visit"] = results_df["date"].isin(calibration_dates)
    results_df["coincident_visit"] = results_df["fouling_visit"] & results_df["calibration_visit"]

    # Save results
    output_file = output_dir / "error_timeseries_demo.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")

    # Display sample data
    print("\nSample results (first 10 rows):")
    print(
        results_df.head(10)[
            ["date", "measurement", "total_error", "error_std", "fouling_visit", "calibration_visit"]
        ].to_string(index=False)
    )

    # Simple visualization if matplotlib available
    if plt is None:
        print("\nMatplotlib not available - skipping visualization")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))

        # Plot error components as stacked areas
        ax.fill_between(results_df["date"], 0, results_df["fouling_error"], alpha=0.6, label="Fouling error", color="orange")
        ax.fill_between(
            results_df["date"],
            results_df["fouling_error"],
            results_df["fouling_error"] + results_df["calibration_error"],
            alpha=0.6,
            label="Calibration error",
            color="red",
        )
        ax.fill_between(
            results_df["date"],
            results_df["fouling_error"] + results_df["calibration_error"],
            results_df["total_error"],
            alpha=0.6,
            label="Sensor error",
            color="blue",
        )

        # Add vertical lines for visits
        fouling_dates = pd.to_datetime([np.datetime64(d, "D") for d in fouling_checks])
        calibration_dates = pd.to_datetime([np.datetime64(d, "D") for d in calibration_checks])
        coincident_dates = fouling_dates.intersection(calibration_dates)

        # Plot fouling checks (green lines)
        for date in fouling_dates:
            if date not in coincident_dates:
                ax.axvline(date, color="green", linestyle="-", alpha=0.7, linewidth=1.5)

        # Plot calibration checks (red lines)
        for date in calibration_dates:
            if date not in coincident_dates:
                ax.axvline(date, color="red", linestyle="-", alpha=0.7, linewidth=1.5)

        # Plot coincident checks (purple lines, thicker)
        for date in coincident_dates:
            ax.axvline(date, color="purple", linestyle="-", alpha=0.8, linewidth=2.5)

        # Create custom legend handles for visit lines
        from matplotlib.lines import Line2D

        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, facecolor="orange", alpha=0.6, label="Fouling error"),
            plt.Rectangle((0, 0), 1, 1, facecolor="red", alpha=0.6, label="Calibration error"),
            plt.Rectangle((0, 0), 1, 1, facecolor="blue", alpha=0.6, label="Sensor error"),
            Line2D([0], [0], color="green", linewidth=1.5, label="Fouling checks"),
            Line2D([0], [0], color="red", linewidth=1.5, label="Calibration checks"),
            Line2D([0], [0], color="purple", linewidth=2.5, label="Coincident visits"),
        ]

        ax.set_xlabel("Date")
        ax.set_ylabel("Error Variance")
        ax.legend(handles=legend_elements, loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.set_title("Error Component Time Series with Site Visits")

        plt.tight_layout()
        plot_file = output_dir / "error_variance_timeseries.png"
        plt.savefig(plot_file, dpi=150, bbox_inches="tight")
        print(f"Plot saved to: {plot_file}")

    print("\n=== Demo completed successfully ===")


if __name__ == "__main__":
    main()
