from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy.signal import get_window

from ..function import WindowFunction
from ..method import WindowMethod
from ..window import Window


@dataclass(frozen=True)
class StandardWindow(Window, method=WindowMethod.STANDARD):
    """
    Window of a shape that needs no parameter, such as Hann or Hamming.

    Attributes
    ----------
    function : WindowFunction
        Window shape.
    is_periodic : bool
        ``True`` for the periodic (DFT-even) window, the usual choice for
        spectral analysis; ``False`` for the symmetric window used in filter
        design.
    """

    function: WindowFunction = WindowFunction.HANN
    is_periodic: bool = True

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        TypeError
            If `function` is not a `WindowFunction` or `is_periodic` is not a
            boolean.
        """
        ParameterValidator.require_instances(WindowFunction, function=self.function)
        ParameterValidator.require_booleans(is_periodic=self.is_periodic)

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
            get_window(self.function.value, length, fftbins=self.is_periodic), dtype=np.float64
        )
