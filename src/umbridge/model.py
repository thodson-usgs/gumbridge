from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import List, Sequence, Optional

    from numpy.typing import NDArray


def _time_since(
        time: NDArray[np.datetime64],
        check_times: NDArray[np.datetime64],
        ) -> NDArray[np.float64]:
    """
    Calculate time since last calibration.
    """
    if len(check_times) == 0:
        return np.full_like(time, np.inf, dtype=float)
    
    # Ensure check_times is sorted
    check_times_sorted = np.sort(check_times)
    
    # Find the index of the rightmost check_time <= each time point
    indices = np.searchsorted(check_times_sorted, time, side='right') - 1
    
    # Create result array
    time_since = np.full_like(time, np.inf, dtype=float)
    
    # Only calculate for points that have a preceding check time
    valid_mask = indices >= 0
    time_since[valid_mask] = (time[valid_mask] - check_times_sorted[indices[valid_mask]]) / np.timedelta64(1, 'D')
    
    return time_since

def _time_to(
        time: NDArray[np.datetime64],
        check_times: NDArray[np.datetime64],
        ) -> NDArray[np.float64]:
    """
    Calculate time to next calibration.
    """
    if len(check_times) == 0:
        return np.full_like(time, np.inf, dtype=float)
    
    # Ensure check_times is sorted
    check_times_sorted = np.sort(check_times)
    
    # Find the index of the leftmost check_time > each time point
    indices = np.searchsorted(check_times_sorted, time, side='right')
    
    # Create result array
    time_to = np.full_like(time, np.inf, dtype=float)
    
    # Only calculate for points that have a following check time
    valid_mask = indices < len(check_times_sorted)
    time_to[valid_mask] = (check_times_sorted[indices[valid_mask]] - time[valid_mask]) / np.timedelta64(1, 'D')
    
    return time_to


class MeasurementErrorModel:
    def __init__(
        self,
        var: float = 0.0,
    ):
        """Normal IID Error model with a given variance.

        Parameters
        ----------
        var : float
            Variance of the error, must be non-negative.
        """
        if not isinstance(var, (int, float)) or var < 0:
            raise TypeError("Variance must be a non-negative number.")

        self.var = var

    def predict(
        self,
        time: Sequence[np.datetime64],
        check_times: Sequence[np.datetime64],
    ) -> NDArray[np.float64]:
        """Predict the error variance.

        Parameters
        ----------
        time : NDArray[np.datetime64]
            Time points for prediction.
        check_times : NDArray[np.datetime64] | None
            Calibration check times.

        Returns
        -------
        NDArray[np.float64]
            The variance of the normal IID error.
        """
        if check_times is None or len(check_times) == 0:
            return np.full_like(time, self.var, dtype=float)

        # Create an indicator array that is 1 if time does not correspond with the same day as a calibration check
        mask = ~np.isin(time, check_times)

        T_l = _time_since(time, check_times)
        T_n = _time_to(time, check_times)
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
    ):
        """Weiner error model for time series data.

        Parameters
        ----------
        variance : NDArray[np.float64] | List[float] | float
            Variance values for each bin. If scalar, uses same variance for all bins.
        check_times : NDArray[np.datetime64] | None
            Times when checks (calibrations/cleanings) occurred.
        bins : Sequence[float] | None
            Bins for the error model. If None, defaults to a single bin with value 0.
        """
        self.bins = np.array(bins) if bins is not None else np.array([0])
        self.check_times = check_times if check_times is not None else np.array([], dtype='datetime64[ns]')

        # Handle variance input
        if np.isscalar(variance):
            self.var = np.full(len(self.bins), variance)
        else:
            self.var = np.array(variance)
            if len(self.var) != len(self.bins):
                raise ValueError("Length of variance must match number of bins")

        # Precompute bin edges once for efficiency
        if len(self.bins) <= 1:
            self._bin_edges = np.empty(0)
        else:
            self._bin_edges = np.mean([self.bins[:-1], self.bins[1:]], axis=0)

    def bin_indices(self, x: NDArray[np.float64]) -> NDArray[np.int64]:
        """Compute the bin indices for the given data."""
        if self._bin_edges.size == 0:
            return np.zeros_like(x, dtype=int)
        return np.digitize(x, bins=self._bin_edges)

    def predict(
        self,
        time: NDArray[np.datetime64],
        measurement: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """Predict the error variance through time.

        Parameters
        ----------
        time : NDArray[np.datetime64]
            Time points for prediction.
        measurement : NDArray[np.float64] | None
            Measurements corresponding to the time points, if applicable.

        Returns
        -------
        NDArray[np.float64]
            Predicted error variance at the specified times.
        """
        # Put measurements into bins
        if measurement is None:
            i = np.zeros_like(time, dtype=int)
        else:
            i = self.bin_indices(measurement)

        var = self.var[i]

        # If no corrections are available, return the variance directly
        if len(self.correction_times) == 0:
            return var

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
        calibration_variance: NDArray[np.float64] | List[float] | float,
        sensor_variance: float = 0,
        calibration_bins: NDArray[np.float64] | List[float] | None = None,
        fouling_times: NDArray[np.datetime64] | None = None,
        calibration_times: NDArray[np.datetime64] | None = None,
    ):
        """Combined error model for fouling, calibration, and measurement errors.

        Parameters
        ----------
        fouling_variance : float
            Variance for fouling error.
        calibration_variance : NDArray[np.float64] | List[float] | float
            Variance for calibration error. Can be per-bin or scalar.
        sensor_variance : float
            Variance of the sensor error, defaults to 0.
        calibration_bins : NDArray[np.float64] | List[float] | None
            Bins for calibration error model. If None, defaults to [0].
        fouling_times : NDArray[np.datetime64] | None
            Times when fouling corrections (cleanings) occurred.
        calibration_times : NDArray[np.datetime64] | None
            Times when calibrations occurred.
        """
        if calibration_bins is None:
            calibration_bins = np.array([0])

        self.bins = np.array(calibration_bins)
        self.sensor = MeasurementErrorModel(sensor_variance)
        self.fouling = WeinerErrorModel(
            variance=fouling_variance,
            bins=np.array([0]),  # Single bin for fouling
            correction_times=fouling_times,
        )
        self.calibration = WeinerErrorModel(
            variance=calibration_variance,
            bins=self.bins,
            correction_times=calibration_times,
        )

    def predict(
        self,
        time: NDArray[np.datetime64],
        measurement: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Predict the error variance of the timeseries

        Parameters
        ----------
        time : NDArray[np.datetime64]
            Time points for prediction.
        measurement : NDArray[np.float64] | None
            Measurements corresponding to the time points, if applicable.

        Returns
        -------
        NDArray[np.float64]
            Error variance at time.
        """
        if len(self.bins) != 1 and measurement is None:
            raise ValueError("Measurements required when bins are specified.")

        fouling = self.fouling.predict(time)
        calibration = self.calibration.predict(time, measurement)
        sensor = self.sensor.predict(time, self.calibration.correction_times)

        return fouling + calibration + sensor
