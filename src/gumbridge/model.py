from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Optional, Sequence

import numpy as np

from .utils import bin_indices


def _time_since(
    time: Sequence[np.datetime64],
    check_times: Sequence[np.datetime64],
) -> Sequence[np.float64]:
    """
    Calculate time since last calibration or fouling check.
    """
    if len(check_times) == 0:
        return np.full_like(time, np.inf, dtype=float)

    # Ensure check_times is sorted
    check_times_sorted = np.sort(check_times)

    # Find the index of the rightmost check_time <= each time point
    indices = np.searchsorted(check_times_sorted, time, side="right") - 1

    # Create result array
    time_since = np.full_like(time, np.inf, dtype=float)

    # Only calculate for points that have a preceding check time
    valid_mask = indices >= 0
    time_since[valid_mask] = (time[valid_mask] - check_times_sorted[indices[valid_mask]]) / np.timedelta64(1, "D")

    return time_since


def _time_to(
    time: Sequence[np.datetime64],
    check_times: Sequence[np.datetime64],
) -> Sequence[float]:
    """
    Calculate time to next calibration or fouling check.
    """
    if len(check_times) == 0:
        return np.full_like(time, np.inf, dtype=float)

    # Ensure check_times is sorted
    check_times_sorted = np.sort(check_times)

    # Find the index of the leftmost check_time > each time point
    indices = np.searchsorted(check_times_sorted, time, side="right")

    # Create result array
    time_to = np.full_like(time, np.inf, dtype=float)

    # Only calculate for points that have a following check time
    valid_mask = indices < len(check_times_sorted)
    time_to[valid_mask] = (check_times_sorted[indices[valid_mask]] - time[valid_mask]) / np.timedelta64(1, "D")

    return time_to


class SensorAccuracyModel:
    def __init__(
        self,
        var: float,
        check_times: Sequence[np.datetime64],
    ):
        """Normal IID Error model with a given variance.

        Parameters
        ----------
        var : float
            Variance of the error, must be non-negative.
        check_times : Sequence[np.datetime64] | None
            Calibration check times.
        """
        if not isinstance(var, (int, float)) or var < 0:
            raise TypeError("Variance must be a non-negative number.")

        self.var = var
        self.check_times = check_times

    def predict(
        self,
        time: Sequence[np.datetime64],
    ) -> Sequence[float]:
        """Predict the error variance.

        Parameters
        ----------
        time : NDArray[np.datetime64]
            Time points for prediction.

        Returns
        -------
        Sequence[float]
            The variance of the normal IID error.
        """

        # Create an indicator array that is 1 if time does not correspond with the same day as a calibration check
        mask = ~np.isin(time, self.check_times)

        # Preserve notation from the Brownian-bridge derivation (T_l: last visit,
        # T_n: next visit, T_b: full interval) to avoid transcription mistakes.
        T_l = _time_since(time, self.check_times)
        T_n = _time_to(time, self.check_times)
        T_b = T_l + T_n

        adjustment = (T_l / T_b) ** 2
        adjustment = np.nan_to_num(adjustment, nan=0.0)

        return mask * (adjustment + 1) * self.var


class WeinerErrorModel:
    def __init__(
        self,
        variance: Sequence[float] | float,
        check_times: Sequence[np.datetime64],
        bins: Optional[Sequence[float]] = None,
        transform: Optional[Callable] = None,
    ):
        """Weiner error model for time series data.

        Parameters
        ----------
        variance : Sequence[float] | float
            Variance values for each bin. If scalar, uses same variance for all bins.
        check_times : Sequence[np.datetime64] | None
            Times when checks (calibrations/cleanings) occurred.
        bins : Sequence[float] | None
            Bins for the error model. If None, defaults to a single bin with value 1.
        """
        self.bins = np.array(bins) if bins is not None else np.array([1])
        self.transform = transform if transform is not None else lambda x: x
        self.check_times = check_times

        # Transform bins
        self.bins = self.transform(self.bins)

        # Handle variance input
        if np.isscalar(variance):
            self.var = np.full(len(self.bins), variance)
        else:
            self.var = np.array(variance)
            if len(self.var) != len(self.bins):
                raise ValueError("Length of variance must match number of bins")

        if len(self.bins) <= 1:
            self._bin_edges = np.empty(0)
        else:
            self._bin_edges = np.mean([self.bins[:-1], self.bins[1:]], axis=0)

    def bin_indices(self, values):
        """Get bin indices for given values."""
        if len(self._bin_edges) == 0:
            return np.zeros_like(values, dtype=int)
        return bin_indices(values, self._bin_edges)

    def predict(
        self,
        time: Sequence[np.datetime64],
        measurement: Optional[Sequence[float]] = None,
    ) -> Sequence[float]:
        """Predict the error variance through time.

        Parameters
        ----------
        time : Sequence[np.datetime64]
            Time points for prediction.
        measurement : Sequence[float] | None
            Measurements corresponding to the time points, if applicable.

        Returns
        -------
        Sequence[float]
            Predicted error variance at the specified times.
        """
        # Put measurements into bins
        if measurement is None:
            i = np.zeros_like(time, dtype=int)
        else:
            i = self.bin_indices(self.transform(measurement))

        var = self.var[i]

        # Preserve Brownian-bridge notation for the time deltas, matching the
        # published derivation and the sensor model above.
        T_l = _time_since(time, self.check_times)
        T_n = _time_to(time, self.check_times)
        T_b = T_l + T_n

        # Replace NaNs to avoid propagating them into the result
        T_l = np.nan_to_num(T_l, nan=1)
        T_n = np.nan_to_num(T_n, nan=1)
        T_b = np.nan_to_num(T_b, nan=1)

        return var * T_l * T_n / T_b


class CombinedErrorModel:
    """Combined error model for fouling, calibration, and measurement errors."""

    def __init__(
        self,
        fouling_variance: float,
        calibration_variance: Sequence[float] | float,
        sensor_variance: float = 0,
        calibration_bins: Sequence[float] | None = None,
        fouling_checks: Sequence[np.datetime64] | None = None,
        calibration_checks: Sequence[np.datetime64] | None = None,
    ):
        """Combined error model for fouling, calibration, and measurement errors.

        Parameters
        ----------
        fouling_variance : float
            Variance for fouling error.
        calibration_variance : Sequence[float] | float
            Variance for calibration error. Can be per-bin or scalar.
        sensor_variance : float
            Variance of the sensor error, defaults to 0.
        calibration_bins : Sequence[float] | None
            Bins for calibration error model. If None, defaults to [0].
        fouling_checks : Sequence[np.datetime64] | None
            Times when fouling checks occurred.
        calibration_checks : Sequence[np.datetime64] | None
            Times when calibration checks occured.
        """
        if calibration_bins is None:
            calibration_bins = np.array([0])

        self.bins = np.array(calibration_bins)
        self.sensor = SensorAccuracyModel(
            var=sensor_variance,
            check_times=calibration_checks,
        )
        self.fouling = WeinerErrorModel(
            variance=fouling_variance,
            check_times=fouling_checks,
        )
        self.calibration = WeinerErrorModel(
            variance=calibration_variance,
            bins=self.bins,
            check_times=calibration_checks,
        )

    def predict(
        self,
        time: Sequence[np.datetime64],
        measurement: Sequence[float] | None = None,
        components: bool = False,
    ) -> Sequence[float]:
        """Predict the error variance of the timeseries

        Parameters
        ----------
        time : Sequence[np.datetime64]
            Time points for prediction.
        measurement : Sequence[float] | None
            Measurements corresponding to the time points, if applicable.
        components : bool
            If True, return the individual components of the error model.

        Returns
        -------
        Sequence[float]
            Error variance at time.
        """
        if len(self.bins) != 1 and measurement is None:
            raise ValueError("Measurements required when bins are specified.")

        fouling = self.fouling.predict(time)
        calibration = self.calibration.predict(time, measurement)
        sensor = self.sensor.predict(time)

        if components:
            result = fouling, calibration, sensor
        else:
            result = fouling + calibration + sensor

        return result
