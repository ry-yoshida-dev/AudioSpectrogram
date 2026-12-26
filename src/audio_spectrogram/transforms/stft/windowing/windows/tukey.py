from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy.signal.windows import tukey

from .....errors import InvalidParameterError
from ..method import WindowMethod
from ..window import Window


@dataclass(frozen=True)
class TukeyWindow(Window, method=WindowMethod.TUKEY):
    """
    Tukey (tapered cosine) window: flat in the middle with cosine tapers.

    Attributes
    ----------
    taper_fraction : float
        Fraction of the window inside the cosine tapers, in ``[0, 1]``; 0 gives
        a rectangular window and 1 a Hann window (scipy's ``alpha``).
    is_periodic : bool
        ``True`` for the periodic (DFT-even) window, ``False`` for the
        symmetric one.
    """

    taper_fraction: float = 0.5
    is_periodic: bool = True

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `taper_fraction` is outside ``[0, 1]``.
        TypeError
            If `taper_fraction` is not a real number or `is_periodic` is not a
            boolean.
        ValueError
            If `taper_fraction` is NaN.
        """
        ParameterValidator.require_real_numbers(taper_fraction=self.taper_fraction)
        ParameterValidator.require_booleans(is_periodic=self.is_periodic)
        if not 0.0 <= self.taper_fraction <= 1.0:
            raise InvalidParameterError(
                f"taper_fraction must be in [0, 1], got {self.taper_fraction}"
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
            tukey(length, self.taper_fraction, sym=not self.is_periodic), dtype=np.float64
        )
