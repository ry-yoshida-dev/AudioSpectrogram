from dataclasses import dataclass
from typing import Self

import numpy as np
from array_type import Float64Array
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from ....errors import InvalidParameterError, InvalidSpectrogramError
from ....representations import SpectralQuantity, Spectrogram
from ....representations.axis_validator import AxisValidator
from .normalization import MelNormalization
from .parameters import MelFilterbankParameters


@dataclass(frozen=True, eq=False)
class MelFilterbank:
    """
    Bank of triangular filters that maps linear-frequency bins to mel bands.

    Build one with `build`. Band ``i`` rises from edge ``i`` to its center
    (edge ``i + 1``) and falls to edge ``i + 2``, the edges being evenly spaced
    on the mel scale.

    Attributes
    ----------
    weights : Float64Array
        Filter weights shaped ``(bands, input frequencies)``.
    input_frequencies : Float64Array
        Frequencies in Hz of the bins the filterbank applies to.
    center_frequencies : Float64Array
        Center frequency of each band in Hz; the frequency axis of the output.
    """

    weights: Float64Array
    input_frequencies: Float64Array
    center_frequencies: Float64Array

    def __post_init__(self) -> None:
        """
        Validate the weights and the frequencies.

        Raises
        ------
        InvalidParameterError
            If the input frequencies are invalid, the center frequencies are not
            1-D, finite and strictly increasing float64, or the weights are not
            finite, non-negative float64 shaped (bands, input frequencies).
        """
        self._validate_input_frequencies(self.input_frequencies)
        if (
            self.center_frequencies.dtype != np.float64
            or self.center_frequencies.ndim != 1
            or self.center_frequencies.size < 1
            or not np.isfinite(self.center_frequencies).all()
            or np.any(np.diff(self.center_frequencies) <= 0)
        ):
            raise InvalidParameterError(
                "center_frequencies must be 1-D float64 with at least one finite, "
                + "strictly increasing value"
            )
        if self.weights.dtype != np.float64:
            raise InvalidParameterError(
                f"weights must have dtype float64, got {self.weights.dtype}"
            )
        if self.weights.shape != (self.center_frequencies.size, self.input_frequencies.size):
            raise InvalidParameterError(
                "weights must be shaped (bands, input frequencies) = "
                + f"({self.center_frequencies.size}, {self.input_frequencies.size}), "
                + f"got {self.weights.shape}"
            )
        if not np.isfinite(self.weights).all() or np.any(self.weights < 0):
            raise InvalidParameterError("weights must be finite and non-negative")

    @classmethod
    def build(cls, parameters: MelFilterbankParameters, sample_rate: float, fft_size: int) -> Self:
        """
        Build the filterbank for the bins of an FFT.

        Parameters
        ----------
        parameters : MelFilterbankParameters
            Band count, frequency range, scale and normalization; an unset
            maximum frequency means the Nyquist frequency.
        sample_rate : float
            Sample rate of the audio in Hz.
        fft_size : int
            FFT length; the filterbank applies to its ``fft_size // 2 + 1`` bins.

        Returns
        -------
        Self
            The filterbank.

        Raises
        ------
        InvalidParameterError
            If `sample_rate` is not positive, `fft_size` is less than 2, the
            frequency range exceeds the Nyquist frequency, or a band contains no
            FFT bin while empty bands are not allowed.
        TypeError
            If an argument has the wrong type.
        ValueError
            If `sample_rate` is not finite.
        """
        ParameterValidator.require_instances(MelFilterbankParameters, parameters=parameters)
        ParameterValidator.require_finite_numbers(sample_rate=sample_rate)
        ParameterValidator.require_integers(fft_size=fft_size)
        if sample_rate <= 0:
            raise InvalidParameterError(f"sample_rate must be positive, got {sample_rate}")
        if fft_size < 2:
            raise InvalidParameterError(f"fft_size must be at least 2, got {fft_size}")
        nyquist: float = sample_rate / 2
        maximum_frequency: float = (
            nyquist if parameters.maximum_frequency is None else parameters.maximum_frequency
        )
        if maximum_frequency > nyquist or parameters.minimum_frequency >= nyquist:
            raise InvalidParameterError(
                f"the frequency range {parameters.minimum_frequency}-{maximum_frequency} Hz "
                + f"exceeds the Nyquist frequency {nyquist} Hz"
            )
        input_frequencies: Float64Array = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
        return cls._triangular(parameters, input_frequencies, maximum_frequency)

    @classmethod
    def from_frequencies(
        cls, parameters: MelFilterbankParameters, input_frequencies: Float64Array
    ) -> Self:
        """
        Build the filterbank for an arbitrary frequency axis.

        Use this for spectrograms whose bins are not those of a plain FFT,
        such as a frequency axis taken from another `Spectrogram`.

        Parameters
        ----------
        parameters : MelFilterbankParameters
            Band count, frequency range, scale and normalization; an unset
            maximum frequency means the highest input frequency.
        input_frequencies : Float64Array
            1-D, finite, non-negative and strictly increasing frequencies in Hz
            of the bins the filterbank applies to.

        Returns
        -------
        Self
            The filterbank.

        Raises
        ------
        InvalidParameterError
            If the frequencies are invalid, the minimum frequency is not below
            the maximum, or a band contains no input frequency while empty
            bands are not allowed.
        TypeError
            If `parameters` is not `MelFilterbankParameters`.
        """
        ParameterValidator.require_instances(MelFilterbankParameters, parameters=parameters)
        cls._validate_input_frequencies(input_frequencies)
        maximum_frequency: float = (
            float(input_frequencies[-1])
            if parameters.maximum_frequency is None
            else parameters.maximum_frequency
        )
        if maximum_frequency <= parameters.minimum_frequency:
            raise InvalidParameterError(
                f"the maximum frequency {maximum_frequency} Hz must be above the minimum "
                + f"frequency {parameters.minimum_frequency} Hz"
            )
        return cls._triangular(parameters, input_frequencies.copy(), maximum_frequency)

    @staticmethod
    def _validate_input_frequencies(input_frequencies: Float64Array) -> None:
        if (
            input_frequencies.dtype != np.float64
            or input_frequencies.ndim != 1
            or input_frequencies.size < 2
            or not np.isfinite(input_frequencies).all()
            or input_frequencies[0] < 0
            or np.any(np.diff(input_frequencies) <= 0)
        ):
            raise InvalidParameterError(
                "input_frequencies must be 1-D float64 with at least two finite, "
                + "non-negative and strictly increasing values"
            )

    @classmethod
    def _triangular(
        cls,
        parameters: MelFilterbankParameters,
        input_frequencies: Float64Array,
        maximum_frequency: float,
    ) -> Self:
        edge_mels: Float64Array = np.linspace(
            parameters.scale.hz_to_mel(np.array(parameters.minimum_frequency)),
            parameters.scale.hz_to_mel(np.array(maximum_frequency)),
            parameters.band_count + 2,
        )
        edges: Float64Array = parameters.scale.mel_to_hz(edge_mels)
        widths: Float64Array = np.diff(edges)
        offsets: Float64Array = edges[:, np.newaxis] - input_frequencies[np.newaxis, :]
        rising: Float64Array = -offsets[:-2] / widths[:-1, np.newaxis]
        falling: Float64Array = offsets[2:] / widths[1:, np.newaxis]
        weights: Float64Array = np.maximum(0.0, np.minimum(rising, falling))
        match parameters.normalization:
            case MelNormalization.PEAK:
                pass
            case MelNormalization.AREA:
                weights *= (2.0 / (edges[2:] - edges[:-2]))[:, np.newaxis]
        empty_bands: NDArray[np.intp] = np.flatnonzero(~np.any(weights > 0, axis=1))
        if empty_bands.size > 0 and not parameters.is_empty_band_allowed:
            raise InvalidParameterError(
                f"mel bands {empty_bands.tolist()} contain no input frequency; use fewer "
                + "bands, a wider frequency range, a finer frequency axis, or allow empty bands"
            )
        return cls(weights, input_frequencies, edges[1:-1].copy())

    @property
    def band_count(self) -> int:
        """
        Return the number of mel bands.

        Returns
        -------
        int
            Rows of `weights`.
        """
        return int(self.weights.shape[0])

    def apply(self, spectrogram: Spectrogram) -> Spectrogram:
        """
        Map a magnitude or power spectrogram onto the mel bands.

        Parameters
        ----------
        spectrogram : Spectrogram
            Magnitude or power values whose frequency axis is
            `input_frequencies`.

        Returns
        -------
        Spectrogram
            Values shaped ``(..., bands, frames)`` of the same quantity, with
            `center_frequencies` as the frequency axis.

        Raises
        ------
        InvalidSpectrogramError
            If the quantity is neither magnitude nor power, or the frequency
            axis differs from `input_frequencies`.
        """
        match spectrogram.quantity:
            case SpectralQuantity.MAGNITUDE | SpectralQuantity.POWER:
                pass
            case SpectralQuantity.DECIBEL | SpectralQuantity.PHASE:
                raise InvalidSpectrogramError(
                    "mel filterbanks apply to magnitude or power, "
                    + f"got {spectrogram.quantity.name}"
                )
        if not AxisValidator.is_same(spectrogram.frequencies, self.input_frequencies):
            raise InvalidSpectrogramError(
                "the frequency axis does not match the filterbank's "
                + f"{self.input_frequencies.size} input frequencies"
            )
        values: Float64Array = self.weights @ spectrogram.values
        return Spectrogram(
            values, self.center_frequencies.copy(), spectrogram.times, spectrogram.quantity
        )
