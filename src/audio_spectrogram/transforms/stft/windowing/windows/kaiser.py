import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from scipy.signal.windows import kaiser

from .....errors import InvalidParameterError
from ..window import Window


@dataclass(frozen=True)
class KaiserWindow(Window):
    """
    Kaiser window, trading main-lobe width against side-lobe level with `beta`.

    Attributes
    ----------
    beta : float
        Shape parameter; 0 gives a rectangular window, larger values lower the
        side lobes and widen the main lobe (about 8.6 resembles Blackman).
    is_periodic : bool
        ``True`` for the periodic (DFT-even) window, ``False`` for the
        symmetric one.
    """

    beta: float
    is_periodic: bool = True

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `beta` is negative or not finite.
        """
        if not (math.isfinite(self.beta) and self.beta >= 0):
            raise InvalidParameterError(f"beta must be non-negative and finite, got {self.beta}")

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
        return np.asarray(kaiser(length, self.beta, sym=not self.is_periodic), dtype=np.float64)
