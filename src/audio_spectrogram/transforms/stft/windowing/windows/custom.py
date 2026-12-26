from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from .....errors import InvalidParameterError
from ..method import WindowMethod
from ..window import Window


@dataclass(frozen=True)
class CustomWindow(Window, method=WindowMethod.CUSTOM):
    """
    Window given as explicit sample values.

    Attributes
    ----------
    values : tuple[float, ...]
        Window value of each sample, in order; their count must equal the STFT frame
        length. Pass a NumPy window as ``tuple(window.tolist())``.
    """

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        """
        Validate the values.

        Raises
        ------
        TypeError
            If `values` is not a tuple of real numbers.
        ValueError
            If a value is NaN or infinite.
        InvalidParameterError
            If there are no values or all are zero.
        """
        ParameterValidator.require_instances(tuple, values=self.values)
        ParameterValidator.require_finite_numbers(
            **{f"values[{index}]": value for index, value in enumerate(self.values)}
        )
        if not any(value != 0 for value in self.values):
            raise InvalidParameterError("values must not be empty or all zero")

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
            `values` as a float64 array.

        Raises
        ------
        InvalidParameterError
            If ``length`` differs from the number of values.
        """
        if length != len(self.values):
            raise InvalidParameterError(
                f"the custom window has {len(self.values)} samples, but {length} are needed"
            )
        return np.array(self.values, dtype=np.float64)
