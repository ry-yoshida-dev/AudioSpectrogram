from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from array_type import Float64Array

from ..errors import InvalidSpectrogramError
from .axis_validator import AxisValidator
from .spectral_quantity import SpectralQuantity

if TYPE_CHECKING:
    from ..transforms.decibel import DecibelScale


@dataclass(frozen=True, eq=False)
class Spectrogram:
    """
    Real-valued time-frequency representation with its axes.

    Attributes
    ----------
    values : Float64Array
        Values shaped ``(frequencies, frames)`` for mono audio or
        ``(channels, frequencies, frames)`` for multichannel audio.
    frequencies : Float64Array
        Frequency of each bin in Hz, strictly increasing. Bins need not be
        evenly spaced (mel bands are not).
    times : Float64Array
        Center time of each frame in seconds, strictly increasing.
    quantity : SpectralQuantity
        What the values measure.
    """

    values: Float64Array
    frequencies: Float64Array
    times: Float64Array
    quantity: SpectralQuantity

    def __post_init__(self) -> None:
        """
        Validate the values against the axes.

        Raises
        ------
        InvalidSpectrogramError
            If the values are not float64, have fewer than two dimensions, do
            not match the axes, or an axis is invalid.
        """
        if self.values.dtype != np.float64:
            raise InvalidSpectrogramError("values must have dtype float64")
        AxisValidator.validate_values_shape(self.values.shape, "frequencies")
        AxisValidator.validate(self.frequencies, self.values.shape[-2], "frequencies")
        AxisValidator.validate(self.times, self.values.shape[-1], "times")

    def to_decibels(self, scale: DecibelScale) -> Spectrogram:
        """
        Convert a magnitude or power spectrogram to decibels.

        Magnitudes use ``20 * log10`` and powers ``10 * log10``, so both give the
        same levels for the same signal.

        Parameters
        ----------
        scale : DecibelScale
            Reference, floor and dynamic range of the conversion, expressed in
            the unit of this spectrogram's quantity.

        Returns
        -------
        Spectrogram
            Levels in dB with the same axes.

        Raises
        ------
        InvalidSpectrogramError
            If the quantity is neither magnitude nor power.
        """
        match self.quantity:
            case SpectralQuantity.MAGNITUDE:
                levels: Float64Array = scale.convert(self.values, decibels_per_decade=20.0)
            case SpectralQuantity.POWER:
                levels = scale.convert(self.values, decibels_per_decade=10.0)
            case SpectralQuantity.DECIBEL | SpectralQuantity.PHASE:
                raise InvalidSpectrogramError(
                    f"only magnitude or power converts to decibels, got {self.quantity.name}"
                )
        return Spectrogram(levels, self.frequencies, self.times, SpectralQuantity.DECIBEL)
