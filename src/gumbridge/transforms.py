from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class BaseTransform(ABC):
    @abstractmethod
    def transform(self, data: NDArray) -> NDArray:
        raise NotImplementedError("This method must be implemented by a subclass.")

    @abstractmethod
    def inverse_transform(self, data: NDArray) -> NDArray:
        raise NotImplementedError("This method must be implemented by a subclass.")


class IdentityTransform(BaseTransform):
    def __init__(self):
        """
        Base class for data transformations.
        """
        self.name = "identity"

    def transform(self, data: NDArray) -> NDArray:
        """
        Apply the transformation to the data.
        """
        return data

    def inverse_transform(self, data: NDArray) -> NDArray:
        """
        Apply the inverse transformation to the data.
        """
        return data


class LogTransform(BaseTransform):
    def transform(self, data: NDArray) -> NDArray:
        return np.log(data)

    def inverse_transform(self, data: NDArray) -> NDArray:
        return np.exp(data)
