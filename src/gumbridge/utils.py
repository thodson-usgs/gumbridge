"""Utility helpers for calibration bin lookups."""

from __future__ import annotations

import numpy as np


def bin_indices(values, bins):
    """Return the index of the closest bin center for each value."""

    bins = np.asarray(bins, dtype=float)
    vals = np.asarray(values, dtype=float)[:, None]
    idx = np.argmin(np.abs(vals - bins[None, :]), axis=1)
    return idx


def nearest_bin(values, bins):
    """Return the bin center that is nearest to each value."""

    idx = bin_indices(values, bins)
    bins_array = np.asarray(bins)
    return bins_array[idx]
