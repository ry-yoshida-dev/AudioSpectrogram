import math

import numpy as np
from array_type import Complex128Array, Float64Array, FloatArray
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from parameter_validator import ParameterValidator
from scipy.fft import irfft, rfft
from scipy.signal import ShortTimeFFT

from ...errors import (
    InvalidParameterError,
    InvalidSpectrogramError,
    NonInvertibleSTFTError,
    UncoveredSamplesError,
)
from ...representations import ComplexSpectrogram
from ...representations.axis_validator import AxisValidator
from .parameters import STFTParameters
from .phase_reference import PhaseReference
from .sample_validator import AudioSampleValidator
from .signal_padding import SignalPadding
from .spectrum_scaling import SpectrumScaling
from .uncovered_sample_policy import UncoveredSamplePolicy


class ShortTimeFourierTransform:
    """
    Short-time Fourier transform and its inverse at a fixed sample rate.

    Under centered padding, frame ``p`` is centered on sample
    ``p * hop_length`` and its window starts ``frame_length // 2`` samples
    earlier; under ``SignalPadding.NONE``, frame ``p`` starts on sample
    ``p * hop_length``, so the first frame starts on the first sample. Framing,
    FFTs and overlap-add are vectorized over all frames. Under centered
    padding and over the same frame range, the output equals
    `scipy.signal.ShortTimeFFT` with the same window, hop, padding, scaling
    and phase shift; scipy also decides whether the transform is invertible.

    Parameters
    ----------
    parameters : STFTParameters
        Framing and transform settings.
    sample_rate : float
        Sample rate of the audio in Hz.

    Raises
    ------
    InvalidParameterError
        If `sample_rate` is not positive, or the scaling is ``MAGNITUDE`` and the
        window sums to zero.
    TypeError
        If `parameters` is not `STFTParameters` or `sample_rate` is not a real number.
    ValueError
        If `sample_rate` is not finite.
    """

    def __init__(self, parameters: STFTParameters, sample_rate: float) -> None:
        ParameterValidator.require_instances(STFTParameters, parameters=parameters)
        ParameterValidator.require_finite_numbers(sample_rate=sample_rate)
        if sample_rate <= 0:
            raise InvalidParameterError(f"sample_rate must be positive, got {sample_rate}")
        self._parameters: STFTParameters = parameters
        self._sample_rate: float = float(sample_rate)
        self._window: Float64Array = parameters.build_window().samples(parameters.frame_length)
        nonzero_indices: NDArray[np.intp] = np.flatnonzero(self._window)
        self._first_nonzero: int = int(nonzero_indices[0])
        self._last_nonzero: int = int(nonzero_indices[-1])
        # Distance from a multiple of the hop back to the start of the frame placed on it.
        self._frame_start_offset: int = (
            parameters.frame_length // 2 if parameters.padding.is_centered else 0
        )
        self._frequencies: Float64Array = np.fft.rfftfreq(
            parameters.fft_size, d=1.0 / self._sample_rate
        )
        self._spectrum_factors: Complex128Array = self._build_spectrum_factors()
        self._is_invertible: bool = bool(
            ShortTimeFFT(
                self._window, parameters.hop_length, self._sample_rate, mfft=parameters.fft_size
            ).invertible
        )

    @property
    def parameters(self) -> STFTParameters:
        """
        Return the framing and transform settings.

        Returns
        -------
        STFTParameters
            The settings given at construction.
        """
        return self._parameters

    @property
    def sample_rate(self) -> float:
        """
        Return the sample rate in Hz.

        Returns
        -------
        float
            The sample rate given at construction.
        """
        return self._sample_rate

    @property
    def window(self) -> Float64Array:
        """
        Return the analysis window.

        Returns
        -------
        Float64Array
            A copy of the window, `frame_length` samples long.
        """
        return self._window.copy()

    @property
    def frequencies(self) -> Float64Array:
        """
        Return the frequency of each bin.

        Returns
        -------
        Float64Array
            ``fft_size // 2 + 1`` frequencies in Hz from 0 to at most Nyquist.
        """
        return self._frequencies.copy()

    @property
    def is_invertible(self) -> bool:
        """
        Return whether the window and hop allow reconstructing a signal.

        Returns
        -------
        bool
            ``True`` if the squared windows shifted by the hop sum to a
            positive value at every sample.
        """
        return self._is_invertible

    @property
    def minimum_sample_count(self) -> int:
        """
        Return the shortest signal the transform accepts.

        Returns
        -------
        int
            `frame_length` under ``SignalPadding.NONE``, which needs one whole
            frame inside the signal; 1 under centered padding.
        """
        if self._parameters.padding.is_centered:
            return 1
        return self._parameters.frame_length

    def frame_indices(self, sample_count: int) -> range:
        """
        Return the indices of the frames computed for a signal length.

        Parameters
        ----------
        sample_count : int
            Samples per channel of the signal.

        Returns
        -------
        range
            Frame indices ``p`` in ascending order. Under centered padding,
            frame ``p`` is centered on sample ``p * hop_length`` and these are
            all frames whose non-zero window overlaps the signal, so the first
            may be negative. Under ``SignalPadding.NONE``, frame ``p`` starts on
            sample ``p * hop_length`` and these are all frames inside the
            signal, starting from 0.

        Raises
        ------
        TypeError
            If `sample_count` is not an integer.
        InvalidParameterError
            If `sample_count` is less than `minimum_sample_count`.
        """
        ParameterValidator.require_integers(sample_count=sample_count)
        minimum_sample_count: int = self.minimum_sample_count
        if sample_count < minimum_sample_count:
            raise InvalidParameterError(
                f"sample_count must be at least {minimum_sample_count} under "
                + f"{self._parameters.padding.name} padding, got {sample_count}"
            )
        frame_length: int = self._parameters.frame_length
        hop_length: int = self._parameters.hop_length
        if not self._parameters.padding.is_centered:
            return range(0, (sample_count - frame_length) // hop_length + 1)
        center_offset: int = frame_length // 2
        first: int = -((self._last_nonzero - center_offset) // hop_length)
        stop: int = (sample_count - 1 + center_offset - self._first_nonzero) // hop_length + 1
        return range(first, stop)

    def times(self, sample_count: int) -> Float64Array:
        """
        Return the center time of each frame computed for a signal length.

        Parameters
        ----------
        sample_count : int
            Samples per channel of the signal.

        Returns
        -------
        Float64Array
            Times in seconds; negative for frames centered before the signal.

        Raises
        ------
        InvalidParameterError
            If `sample_count` is less than `minimum_sample_count`.
        """
        indices: range = self.frame_indices(sample_count)
        center_samples: Float64Array = (
            np.arange(indices.start, indices.stop, dtype=np.float64) * self._parameters.hop_length
            - self._frame_start_offset
            + self._parameters.frame_length // 2
        )
        times: Float64Array = center_samples / self._sample_rate
        return times

    def forward(self, audio: FloatArray) -> ComplexSpectrogram:
        """
        Compute the STFT of the audio.

        Parameters
        ----------
        audio : FloatArray
            Floating-point samples shaped ``(samples,)`` or
            ``(channels, samples)``, at least `minimum_sample_count` samples
            long.

        Returns
        -------
        ComplexSpectrogram
            Values shaped ``(frequencies, frames)`` or
            ``(channels, frequencies, frames)``.

        Raises
        ------
        InvalidAudioError
            If the audio is not a finite floating-point array of a valid shape
            and length.
        """
        samples: Float64Array = AudioSampleValidator.validate(audio, self.minimum_sample_count)
        sample_count: int = samples.shape[-1]
        indices: range = self.frame_indices(sample_count)
        frame_length: int = self._parameters.frame_length
        hop_length: int = self._parameters.hop_length
        first_sample: int = self._frame_start(indices.start)
        stop_sample: int = self._frame_start(indices.stop - 1) + frame_length
        padded: Float64Array = self._pad(
            samples[..., max(first_sample, 0) : min(stop_sample, sample_count)],
            max(-first_sample, 0),
            max(stop_sample - sample_count, 0),
        )
        frames: Float64Array = sliding_window_view(padded, frame_length, axis=-1)[
            ..., ::hop_length, :
        ]
        spectra: Complex128Array = np.asarray(
            rfft(frames * self._window, n=self._parameters.fft_size, axis=-1),
            dtype=np.complex128,
        )
        if self._has_spectrum_factors():
            spectra *= self._spectrum_factors
        return ComplexSpectrogram(
            values=np.swapaxes(spectra, -1, -2),
            frequencies=self.frequencies,
            times=self.times(sample_count),
        )

    def inverse(self, spectrogram: ComplexSpectrogram, sample_count: int) -> Float64Array:
        """
        Reconstruct a signal from its STFT by weighted overlap-add.

        Each frame is inverse-transformed, windowed again and overlap-added,
        then divided by the overlap-added squared window. This is the
        least-squares estimate of the signal, so it inverts `forward` exactly
        and gives the closest signal for a modified spectrogram. Samples that
        no frame covers with a non-zero window, which only
        ``SignalPadding.NONE`` leaves, are handled by
        `STFTParameters.uncovered_sample_policy`.

        Parameters
        ----------
        spectrogram : ComplexSpectrogram
            STFT values shaped ``(..., frequencies, frames)`` with this
            transform's frequencies and the frame count of `sample_count`.
        sample_count : int
            Samples per channel of the signal to reconstruct.

        Returns
        -------
        Float64Array
            Samples shaped like the spectrogram without its last two axes, plus
            a final sample axis of length `sample_count`.

        Raises
        ------
        NonInvertibleSTFTError
            If the window and hop leave samples uncovered.
        InvalidParameterError
            If `sample_count` is less than `minimum_sample_count`.
        InvalidSpectrogramError
            If the frequency axis differs from this transform's, or the frame
            count does not match `sample_count`.
        UncoveredSamplesError
            If samples are uncovered under `UncoveredSamplePolicy.RAISE`.
        """
        if not self._is_invertible:
            raise NonInvertibleSTFTError(
                f"a {self._parameters.window.method.value} window of "
                + f"{self._parameters.frame_length} samples with hop_length "
                + f"{self._parameters.hop_length} is not invertible"
            )
        self.validate_frequencies(spectrogram.frequencies)
        self.validate_frame_count(spectrogram.values.shape[-1], sample_count)
        indices: range = self.frame_indices(sample_count)
        frame_length: int = self._parameters.frame_length
        first_sample: int = self._frame_start(indices.start)
        envelope: Float64Array = self._squared_window_envelope(len(indices))
        # Positions of the signal's samples inside the overlap-added buffer.
        source_start: int = max(-first_sample, 0)
        target_start: int = max(first_sample, 0)
        copy_count: int = min(envelope.size - source_start, sample_count - target_start)
        is_covered: NDArray[np.bool_] = envelope > np.finfo(np.float64).tiny
        uncovered_count: int = sample_count - int(
            np.count_nonzero(is_covered[source_start : source_start + copy_count])
        )
        match self._parameters.uncovered_sample_policy:
            case UncoveredSamplePolicy.RAISE if uncovered_count > 0:
                raise UncoveredSamplesError(
                    f"{uncovered_count} of {sample_count} samples are covered by no frame "
                    + f"under {self._parameters.padding.name} padding"
                )
            case UncoveredSamplePolicy.RAISE | UncoveredSamplePolicy.ZERO:
                pass

        frame_spectra: Complex128Array = np.swapaxes(spectrogram.values, -1, -2)
        if self._has_spectrum_factors():
            frame_spectra = frame_spectra / self._spectrum_factors
        segments: Float64Array = np.asarray(
            irfft(frame_spectra, n=self._parameters.fft_size, axis=-1), dtype=np.float64
        )[..., :frame_length]
        summed: Float64Array = self._overlap_add(segments * self._window)
        normalized: Float64Array = np.where(
            is_covered, summed / np.where(is_covered, envelope, 1.0), 0.0
        )
        signal: Float64Array = np.zeros((*segments.shape[:-2], sample_count), dtype=np.float64)
        signal[..., target_start : target_start + copy_count] = normalized[
            ..., source_start : source_start + copy_count
        ]
        return signal

    def validate_frequencies(self, frequencies: Float64Array) -> None:
        """
        Check that a spectrogram's frequency axis is this transform's.

        Parameters
        ----------
        frequencies : Float64Array
            Frequency axis of a spectrogram, in Hz.

        Raises
        ------
        InvalidSpectrogramError
            If the axis differs from `frequencies`.
        """
        if not AxisValidator.is_same(frequencies, self._frequencies):
            raise InvalidSpectrogramError(
                f"the frequency axis does not match this STFT's {self._frequencies.size} bins "
                + f"for fft_size {self._parameters.fft_size} at {self._sample_rate} Hz"
            )

    def validate_frame_count(self, frame_count: int, sample_count: int) -> None:
        """
        Check that a spectrogram's frame count is the one of a signal length.

        Parameters
        ----------
        frame_count : int
            Number of frames of a spectrogram.
        sample_count : int
            Samples per channel of the signal the spectrogram belongs to.

        Raises
        ------
        InvalidParameterError
            If `sample_count` is less than `minimum_sample_count`.
        InvalidSpectrogramError
            If `frame_count` differs from the number of `frame_indices`.
        """
        expected_count: int = len(self.frame_indices(sample_count))
        if frame_count != expected_count:
            raise InvalidSpectrogramError(
                f"{sample_count} samples need {expected_count} frames, got {frame_count}"
            )

    def _frame_start(self, frame_index: int) -> int:
        return frame_index * self._parameters.hop_length - self._frame_start_offset

    def _pad(self, samples: Float64Array, before: int, after: int) -> Float64Array:
        if before == 0 and after == 0:
            return samples
        pad_width: list[tuple[int, int]] = [(0, 0)] * (samples.ndim - 1) + [(before, after)]
        match self._parameters.padding:
            case SignalPadding.NONE | SignalPadding.ZEROS:
                return np.pad(samples, pad_width, mode="constant")
            case SignalPadding.EDGE:
                return np.pad(samples, pad_width, mode="edge")
            case SignalPadding.REFLECT:
                return np.pad(samples, pad_width, mode="reflect")
            case SignalPadding.ODD_REFLECT:
                return np.pad(samples, pad_width, mode="reflect", reflect_type="odd")

    def _overlap_add(self, segments: Float64Array) -> Float64Array:
        """Sum frames shaped ``(..., frames, frame_length)`` at their hop offsets."""
        hop_length: int = self._parameters.hop_length
        frame_count, frame_length = segments.shape[-2:]
        chunk_count: int = -(-frame_length // hop_length)
        leading_shape: tuple[int, ...] = segments.shape[:-2]
        padded: Float64Array = np.zeros((*leading_shape, frame_count, chunk_count * hop_length))
        padded[..., :frame_length] = segments
        chunks: Float64Array = padded.reshape(
            (*leading_shape, frame_count, chunk_count, hop_length)
        )
        summed: Float64Array = np.zeros(
            (*leading_shape, (frame_count + chunk_count - 1) * hop_length), dtype=np.float64
        )
        # Each frame splits into hop-long chunks; chunk j of every frame lands j hops later,
        # so the loop runs over the few chunks per frame, never over frames.
        for chunk_index in range(chunk_count):
            start: int = chunk_index * hop_length
            summed[..., start : start + frame_count * hop_length] += chunks[
                ..., chunk_index, :
            ].reshape((*leading_shape, frame_count * hop_length))
        return summed[..., : (frame_count - 1) * hop_length + frame_length]

    def _squared_window_envelope(self, frame_count: int) -> Float64Array:
        """Overlap-add the squared window over ``frame_count`` frames in linear time."""
        hop_length: int = self._parameters.hop_length
        frame_length: int = self._parameters.frame_length
        chunk_count: int = -(-frame_length // hop_length)
        squared: Float64Array = np.zeros(chunk_count * hop_length)
        squared[:frame_length] = self._window**2
        cumulative: Float64Array = np.concatenate(
            (np.zeros((1, hop_length)), np.cumsum(squared.reshape(chunk_count, hop_length), 0))
        )
        # Block b of the envelope sums chunks j of the frames b - j, for every valid j.
        blocks: NDArray[np.int_] = np.arange(frame_count + chunk_count - 1)
        upper: NDArray[np.int_] = np.minimum(chunk_count - 1, blocks) + 1
        lower: NDArray[np.int_] = np.maximum(0, blocks - frame_count + 1)
        envelope: Float64Array = (cumulative[upper] - cumulative[lower]).reshape(-1)
        return envelope[: (frame_count - 1) * hop_length + frame_length]

    def _build_spectrum_factors(self) -> Complex128Array:
        match self._parameters.scaling:
            case SpectrumScaling.NONE:
                scale: float = 1.0
            case SpectrumScaling.MAGNITUDE:
                window_sum: float = float(np.sum(self._window))
                if window_sum == 0.0:
                    raise InvalidParameterError("MAGNITUDE scaling needs a non-zero window sum")
                scale = 1.0 / window_sum
            case SpectrumScaling.POWER_SPECTRAL_DENSITY:
                scale = 1.0 / math.sqrt(self._sample_rate * float(np.sum(self._window**2)))
        bins: NDArray[np.int_] = np.arange(self._parameters.frequency_bin_count)
        match self._parameters.phase_reference:
            case PhaseReference.FRAME_START:
                shift: int = 0
            case PhaseReference.FRAME_CENTER:
                shift = self._parameters.frame_length // 2
        angles: Float64Array = 2.0 * np.pi * bins * shift / self._parameters.fft_size
        factors: Complex128Array = scale * np.exp(1j * angles).astype(np.complex128)
        return factors

    def _has_spectrum_factors(self) -> bool:
        return (
            self._parameters.scaling is not SpectrumScaling.NONE
            or self._parameters.phase_reference is not PhaseReference.FRAME_START
        )
