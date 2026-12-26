from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from .....errors import InvalidParameterError
from ..window import Window


@dataclass(frozen=True, eq=False)
class CustomWindow(Window):
    """
    Window given as explicit sample values.

    Attributes
    ----------
    values : Float64Array
        1-D window values; their length must equal the STFT frame length.
    """

    values: Float64Array

    def __post_init__(self) -> None:
        """
        Validate the values.

        Raises
        ------
        InvalidParameterError
            If the values are not 1-D float64, contain NaN or infinity, or are
            all zero.
        """
        if self.values.dtype != np.float64 or self.values.ndim != 1:
            raise InvalidParameterError(
                f"values must be 1-D float64, got dtype {self.values.dtype} "
                + f"and shape {self.values.shape}"
            )
        if not np.isfinite(self.values).all():
            raise InvalidParameterError("values must contain only finite values")
        if not np.any(self.values != 0):
            raise InvalidParameterError("values must not be all zero")

    def samples(self, length: int) -> Float64Array:
        """
        Return the window values.

        Parameters
        ----------
        length : int
            Expected number of samples.

        Returns
        -------
        Float64Array
            A copy of `values`.

        Raises
        ------
        InvalidParameterError
            If ``length`` differs from the number of values.
        """
        if length != self.values.size:
            raise InvalidParameterError(
                f"the custom window has {self.values.size} samples, but {length} are needed"
            )
        return self.values.copy()
