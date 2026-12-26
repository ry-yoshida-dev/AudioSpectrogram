from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy.signal.windows import gaussian

from .....errors import InvalidParameterError
from ..method import WindowMethod
from ..window import Window


@dataclass(frozen=True)
class GaussianWindow(Window, method=WindowMethod.GAUSSIAN):
    """
    Gaussian window.

    Attributes
    ----------
    standard_deviation : float
        Standard deviation of the Gaussian in samples.
    is_periodic : bool
        ``True`` for the periodic (DFT-even) window, ``False`` for the
        symmetric one.
    """

    standard_deviation: float
    is_periodic: bool = True

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `standard_deviation` is not positive.
        TypeError
            If `standard_deviation` is not a real number or `is_periodic` is not a
            boolean.
        ValueError
            If `standard_deviation` is not finite.
        """
        ParameterValidator.require_finite_numbers(standard_deviation=self.standard_deviation)
        ParameterValidator.require_booleans(is_periodic=self.is_periodic)
        if self.standard_deviation <= 0:
            raise InvalidParameterError(
                f"standard_deviation must be positive, got {self.standard_deviation}"
            )

    def samples(self, length: int) -> Float64Array:
        """
        Return the window sampled at ``length`` points.

        Parameters
        ----------
        length : int
            Number of samples.

        Returns
        -------
        Float64Array
            Window values, ``length`` samples long.
        """
        return np.asarray(
            gaussian(length, self.standard_deviation, sym=not self.is_periodic), dtype=np.float64
        )
