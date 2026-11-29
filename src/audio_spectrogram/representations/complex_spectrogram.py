from dataclasses import dataclass

import numpy as np

from ..array_types import ComplexArray, FloatArray
from ..errors import InvalidSpectrogramError
from .axes import validate_axis, validate_values_shape
from .spectral_quantity import SpectralQuantity
from .spectrogram import Spectrogram


@dataclass(frozen=True, eq=False)
class ComplexSpectrogram:
    """
    Complex time-frequency representation with its axes, such as an STFT.

    Attributes
    ----------
    values : ComplexArray
        Values shaped ``(frequencies, frames)`` for mono audio or
        ``(channels, frequencies, frames)`` for multichannel audio.
    frequencies : FloatArray
        Frequency of each bin in Hz, strictly increasing.
    times : FloatArray
        Center time of each frame in seconds, strictly increasing.
    """

    values: ComplexArray
    frequencies: FloatArray
    times: FloatArray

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
        validate_values_shape(self.values.shape, "frequencies")
        validate_axis(self.frequencies, self.values.shape[-2], "frequencies")
        validate_axis(self.times, self.values.shape[-1], "times")

    def magnitude(self) -> Spectrogram:
        """
        Return the magnitude spectrogram.

        Returns
        -------
        Spectrogram
            Absolute values with the same axes.
        """
        values: FloatArray = np.abs(self.values)
        return Spectrogram(values, self.frequencies, self.times, SpectralQuantity.MAGNITUDE)

    def power(self) -> Spectrogram:
        """
        Return the power spectrogram.

        Returns
        -------
        Spectrogram
            Squared magnitudes with the same axes.
        """
        values: FloatArray = self.values.real**2 + self.values.imag**2
        return Spectrogram(values, self.frequencies, self.times, SpectralQuantity.POWER)

    def phase(self) -> Spectrogram:
        """
        Return the phase spectrogram.

        Returns
        -------
        Spectrogram
            Angles in radians, in ``(-pi, pi]``, with the same axes.
        """
        values: FloatArray = np.angle(self.values)
        return Spectrogram(values, self.frequencies, self.times, SpectralQuantity.PHASE)
