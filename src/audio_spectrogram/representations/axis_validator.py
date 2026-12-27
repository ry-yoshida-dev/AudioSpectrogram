import numpy as np
from array_type import Float64Array

from ..errors import InvalidSpectrogramError


class AxisValidator:
    """
    Validation and comparison of the frequency and time axes the representations carry.
    """

    @staticmethod
    def validate_values_shape(shape: tuple[int, ...], name: str) -> None:
        """
        Check that values have at least a bin axis and a frame axis.

        Parameters
        ----------
        shape : tuple[int, ...]
            Shape of the values.
        name : str
            Name of the second-to-last axis, used in the error message.

        Raises
        ------
        InvalidSpectrogramError
            If the values have fewer than two dimensions.
        """
        if len(shape) < 2:
            raise InvalidSpectrogramError(
                f"values must be shaped (..., {name}, frames), got shape {shape}"
            )

    @staticmethod
    def validate(axis: Float64Array, length: int, name: str) -> None:
        """
        Check that ``axis`` is a 1-D, finite, strictly increasing float64 array of ``length``.

        Parameters
        ----------
        axis : Float64Array
            Frequencies in Hz or times in seconds.
        length : int
            Size of the values along the matching axis.
        name : str
            Name of the axis, used in error messages.

        Raises
        ------
        InvalidSpectrogramError
            If the axis has the wrong dtype, shape or length, is not finite, or is
            not strictly increasing.
        """
        if axis.dtype != np.float64:
            raise InvalidSpectrogramError(f"{name} must have dtype float64")
        if axis.shape != (length,):
            raise InvalidSpectrogramError(
                f"{name} must be shaped ({length},) to match the values, got {axis.shape}"
            )
        if not np.isfinite(axis).all():
            raise InvalidSpectrogramError(f"{name} must contain only finite values")
        if np.any(np.diff(axis) <= 0):
            raise InvalidSpectrogramError(f"{name} must be strictly increasing")

    @staticmethod
    def is_same(first: Float64Array, second: Float64Array) -> bool:
        """
        Return whether two frequency or time axes are equal up to rounding.

        Parameters
        ----------
        first : Float64Array
            One axis.
        second : Float64Array
            The other axis.

        Returns
        -------
        bool
            ``True`` if the axes have the same shape and every pair of values
            agrees to a relative tolerance of ``1e-9``.
        """
        return first.shape == second.shape and bool(np.allclose(first, second, rtol=1e-9, atol=0.0))
