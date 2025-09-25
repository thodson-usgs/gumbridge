"""Simple data transformation primitives used across the uncertainty models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class BaseTransform(ABC):
    """Abstract interface for forward and inverse data transforms."""

    @abstractmethod
    def transform(self, data: NDArray) -> NDArray:
        """Map input values to a transformed space."""

    @abstractmethod
    def inverse_transform(self, data: NDArray) -> NDArray:
        """Return transformed values to the original space."""


class IdentityTransform(BaseTransform):
    """Pass-through transform useful for dependency injection."""

    name = "identity"

    def transform(self, data: NDArray) -> NDArray:
        """Return data unchanged."""
        return data

    def inverse_transform(self, data: NDArray) -> NDArray:
        """Return data unchanged."""
        return data


class LogTransform(BaseTransform):
    """Logarithmic transform that pairs with :func:`numpy.exp` as the inverse."""

    name = "log"

    def transform(self, data: NDArray) -> NDArray:
        """Apply the natural logarithm element-wise."""
        return np.log(data)

    def inverse_transform(self, data: NDArray) -> NDArray:
        """Apply the exponential element-wise."""
        return np.exp(data)
