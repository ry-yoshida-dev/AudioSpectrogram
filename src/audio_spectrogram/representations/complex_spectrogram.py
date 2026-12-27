from dataclasses import dataclass

import numpy as np
from array_type import Complex128Array, Float64Array

from ..errors import InvalidSpectrogramError
from .axis_validator import AxisValidator
from .spectral_quantity import SpectralQuantity
from .spectrogram import Spectrogram


@dataclass(frozen=True, eq=False)
class ComplexSpectrogram:
    """
    Complex time-frequency representation with its axes, such as an STFT.

    Attributes
    ----------
    values : Complex128Array
        Values shaped ``(frequencies, frames)`` for mono audio or
        ``(channels, frequencies, frames)`` for multichannel audio.
    frequencies : Float64Array
        Frequency of each bin in Hz, strictly increasing.
    times : Float64Array
        Center time of each frame in seconds, strictly increasing.
    """

    values: Complex128Array
    frequencies: Float64Array
    times: Float64Array

    def __post_init__(self) -> None:
        """
        Validate the values against the axes.

        Raises
        ------
        InvalidSpectrogramError
            If the values are not complex128, have fewer than two dimensions,
            do not match the axes, or an axis is invalid.
        """
        if self.values.dtype != np.complex128:
            raise InvalidSpectrogramError("values must have dtype complex128")
        AxisValidator.validate_values_shape(self.values.shape, "frequencies")
        AxisValidator.validate(self.frequencies, self.values.shape[-2], "frequencies")
        AxisValidator.validate(self.times, self.values.shape[-1], "times")

    def magnitude(self) -> Spectrogram:
        """
        Return the magnitude spectrogram.

        Returns
        -------
        Spectrogram
            Absolute values with the same axes.
        """
        values: Float64Array = np.abs(self.values)
        return Spectrogram(values, self.frequencies, self.times, SpectralQuantity.MAGNITUDE)

    def power(self) -> Spectrogram:
        """
        Return the power spectrogram.

        Returns
        -------
        Spectrogram
            Squared magnitudes with the same axes.
        """
        values: Float64Array = self.values.real**2 + self.values.imag**2
        return Spectrogram(values, self.frequencies, self.times, SpectralQuantity.POWER)

    def phase(self) -> Spectrogram:
        """
        Return the phase spectrogram.

        Returns
        -------
        Spectrogram
            Angles in radians, in ``(-pi, pi]``, with the same axes.
        """
        values: Float64Array = np.angle(self.values)
        return Spectrogram(values, self.frequencies, self.times, SpectralQuantity.PHASE)
