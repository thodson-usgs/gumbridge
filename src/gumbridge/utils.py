import numpy as np


def bin_indices(values, bins):
    bins = np.asarray(bins, dtype=float)
    vals = np.asarray(values, dtype=float)[:, None]
    idx = np.argmin(np.abs(vals - bins[None, :]), axis=1)
    return idx


def nearest_bin(values, bins):
    idx = bin_indices(values, bins)
    bins_array = np.asarray(bins)
    return bins_array[idx]
