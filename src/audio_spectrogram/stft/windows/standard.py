from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from scipy.signal import get_window

from ..window import Window
from ..window_function import WindowFunction


@dataclass(frozen=True)
class StandardWindow(Window):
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
