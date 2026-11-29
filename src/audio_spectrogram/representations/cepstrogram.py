from dataclasses import dataclass

import numpy as np

from ..array_types import FloatArray
from ..errors import InvalidSpectrogramError
from .axes import validate_axis, validate_values_shape


@dataclass(frozen=True, eq=False)
class Cepstrogram:
    """
    Cepstral coefficients per frame with the time axis, such as MFCCs.

    Attributes
    ----------
    values : FloatArray
        Coefficients shaped ``(coefficients, frames)`` for mono audio or
        ``(channels, coefficients, frames)`` for multichannel audio.
        Coefficient ``k`` is the ``k``-th DCT-II basis, starting from 0.
    times : FloatArray
        Center time of each frame in seconds, strictly increasing.
    """

    values: FloatArray
    times: FloatArray

    def __post_init__(self) -> None:
        """
        Validate the values against the time axis.

        Raises
        ------
        InvalidSpectrogramError
            If the values are not float64, have fewer than two dimensions, or
            do not match the time axis, or the time axis is invalid.
        """
        if self.values.dtype != np.float64:
            raise InvalidSpectrogramError("values must have dtype float64")
        validate_values_shape(self.values.shape, "coefficients")
        validate_axis(self.times, self.values.shape[-1], "times")

    @property
    def coefficient_count(self) -> int:
        """
        Return the number of coefficients per frame.

        Returns
        -------
        int
            Size of the coefficient axis.
        """
        return int(self.values.shape[-2])
