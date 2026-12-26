from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.signal import ShortTimeFFT

from audio_spectrogram import (
    Complex128Array,
    ComplexSpectrogram,
    Float64Array,
    InvalidParameterError,
    InvalidSpectrogramError,
    NonInvertibleSTFTError,
    ShortTimeFourierTransform,
    SignalPadding,
    Spectrogram,
    StandardWindow,
    STFTParameters,
    WindowConfig,
    WindowFunction,
)

from .conftest import SAMPLE_RATE, sine

CENTERED_PADDINGS: list[SignalPadding] = [
    SignalPadding.ZEROS,
    SignalPadding.EDGE,
    SignalPadding.REFLECT,
    SignalPadding.ODD_REFLECT,
]
SCIPY_PADDING_NAMES: dict[SignalPadding, Literal["zeros", "edge", "even", "odd"]] = {
    SignalPadding.ZEROS: "zeros",
    SignalPadding.EDGE: "edge",
    SignalPadding.REFLECT: "even",
    SignalPadding.ODD_REFLECT: "odd",
}
FRAMINGS: list[tuple[int, int, int]] = [
    (512, 128, 512),
    (400, 160, 512),
    (255, 64, 256),
    (16, 5, 20),
]


@pytest.mark.parametrize("frequency", [250.0, 1000.0, 3125.0])
def test_sine_peaks_at_its_frequency_bin(stft: ShortTimeFourierTransform, frequency: float) -> None:
    magnitude: Spectrogram = stft.forward(sine(frequency, 8000)).magnitude()

    # Frames that stick out of the signal see a truncated sine, so only interior ones count.
    peak_bins: NDArray[np.int_] = np.argmax(magnitude.values[:, 4:-4], axis=0)

    assert np.all(magnitude.frequencies[peak_bins] == frequency)


def test_sine_peak_magnitude_is_half_the_window_sum(stft: ShortTimeFourierTransform) -> None:
    magnitude: Spectrogram = stft.forward(sine(1000.0, 8000)).magnitude()

    interior_peaks: Float64Array = magnitude.values[32, 5:-5]

    np.testing.assert_allclose(interior_peaks, stft.window.sum() / 2, rtol=1e-6)


def test_frequencies_and_times_axes(stft: ShortTimeFourierTransform) -> None:
    spectrum: ComplexSpectrogram = stft.forward(sine(1000.0, 4000))

    np.testing.assert_allclose(spectrum.frequencies, np.arange(257) * SAMPLE_RATE / 512)
    indices: range = stft.frame_indices(4000)
    np.testing.assert_allclose(spectrum.times, np.array(indices) * 128 / SAMPLE_RATE)
    assert spectrum.times[0] < 0
    assert spectrum.values.shape == (257, len(indices))


def test_multichannel_matches_each_channel(
    stft: ShortTimeFourierTransform, noise: Float64Array
) -> None:
    together: Complex128Array = stft.forward(noise).values

    assert together.shape[0] == 2
    for channel in range(2):
        np.testing.assert_allclose(
            together[channel], stft.forward(noise[channel]).values, atol=1e-12
        )


def test_float32_audio_is_accepted(stft: ShortTimeFourierTransform, noise: Float64Array) -> None:
    single: Complex128Array = stft.forward(noise.astype(np.float32)).values

    np.testing.assert_allclose(
        single, stft.forward(noise.astype(np.float32).astype(np.float64)).values
    )


@pytest.mark.parametrize("padding", CENTERED_PADDINGS)
@pytest.mark.parametrize("framing", FRAMINGS)
def test_forward_matches_scipy_short_time_fft(
    noise: Float64Array, padding: SignalPadding, framing: tuple[int, int, int]
) -> None:
    frame_length, hop_length, fft_size = framing
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(frame_length, hop_length, fft_size, padding=padding), SAMPLE_RATE
    )
    reference: ShortTimeFFT[np.float64, np.float64] = ShortTimeFFT(
        stft.window, hop_length, SAMPLE_RATE, mfft=fft_size, phase_shift=None
    )

    indices: range = stft.frame_indices(4000)

    expected: Complex128Array = reference.stft(
        noise, p0=indices.start, p1=indices.stop, padding=SCIPY_PADDING_NAMES[padding]
    )

    np.testing.assert_allclose(stft.forward(noise).values, expected, atol=1e-10)
    np.testing.assert_allclose(stft.times(4000), reference.t(4000, indices.start, indices.stop))
    assert indices.start == reference.p_min


@pytest.mark.parametrize("function", list(WindowFunction))
@pytest.mark.parametrize("padding", CENTERED_PADDINGS)
@pytest.mark.parametrize("framing", FRAMINGS)
def test_round_trip_reconstructs_the_whole_signal(
    noise: Float64Array,
    function: WindowFunction,
    padding: SignalPadding,
    framing: tuple[int, int, int],
) -> None:
    window: WindowConfig = WindowConfig.from_window(StandardWindow(function))
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(*framing, window, padding), SAMPLE_RATE
    )
    if not stft.is_invertible:
        pytest.skip(f"{function.name} at hop {framing[1]} is not invertible")

    reconstructed: Float64Array = stft.inverse(stft.forward(noise), 4000)

    np.testing.assert_allclose(reconstructed, noise, atol=1e-9)


def test_round_trip_of_mono_audio(stft: ShortTimeFourierTransform, noise: Float64Array) -> None:
    reconstructed: Float64Array = stft.inverse(stft.forward(noise[0]), 4000)

    assert reconstructed.shape == (4000,)
    np.testing.assert_allclose(reconstructed, noise[0], atol=1e-9)


def test_inverse_matches_scipy_short_time_fft(noise: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(400, 160, 512), SAMPLE_RATE
    )
    reference: ShortTimeFFT[np.float64, np.float64] = ShortTimeFFT(
        stft.window, 160, SAMPLE_RATE, mfft=512, phase_shift=None
    )
    modified: Complex128Array = (
        stft.forward(noise).values * np.exp(1j * np.linspace(0, 3, 257))[:, np.newaxis]
    )

    reconstructed: Float64Array = stft.inverse(
        ComplexSpectrogram(modified, stft.frequencies, stft.times(4000)), 4000
    )

    np.testing.assert_allclose(reconstructed, reference.istft(modified, k1=4000), atol=1e-9)


def test_no_padding_keeps_frames_inside_the_signal(noise: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512, padding=SignalPadding.NONE), SAMPLE_RATE
    )

    spectrum: ComplexSpectrogram = stft.forward(noise)

    assert spectrum.values.shape[-1] == (4000 - 512) // 128 + 1
    np.testing.assert_allclose(spectrum.times[0], 256 / SAMPLE_RATE)
    first_frame: Complex128Array = np.fft.rfft(noise[:, :512] * stft.window, axis=-1)
    np.testing.assert_allclose(spectrum.values[..., 0], first_frame, atol=1e-10)


def test_no_padding_round_trip_is_exact_where_the_window_reaches(noise: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512, padding=SignalPadding.NONE), SAMPLE_RATE
    )
    covered_end: int = 512 + 128 * ((4000 - 512) // 128)

    reconstructed: Float64Array = stft.inverse(stft.forward(noise), 4000)

    np.testing.assert_allclose(reconstructed[:, 1:covered_end], noise[:, 1:covered_end], atol=1e-8)
    np.testing.assert_array_equal(reconstructed[:, 0], 0.0)
    np.testing.assert_array_equal(reconstructed[:, covered_end:], 0.0)


def test_inverse_rejects_a_non_invertible_framing(noise: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 512, 512), SAMPLE_RATE
    )
    spectrum: ComplexSpectrogram = stft.forward(noise)

    assert not stft.is_invertible
    with pytest.raises(NonInvertibleSTFTError):
        stft.inverse(spectrum, 4000)


def test_inverse_rejects_a_mismatched_frame_count(
    stft: ShortTimeFourierTransform, noise: Float64Array
) -> None:
    spectrum: ComplexSpectrogram = stft.forward(noise)

    with pytest.raises(InvalidSpectrogramError, match="frames"):
        stft.inverse(spectrum, 3000)


def test_inverse_rejects_a_foreign_frequency_axis(noise: Float64Array) -> None:
    spectrum: ComplexSpectrogram = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512), 8000.0
    ).forward(noise)
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512), SAMPLE_RATE
    )

    with pytest.raises(InvalidSpectrogramError, match="frequency axis"):
        stft.inverse(spectrum, 4000)


@pytest.mark.parametrize(
    ("frame_length", "hop_length", "fft_size"),
    [(1, 1, 1), (512, 0, 512), (512, 128, 256)],
)
def test_parameters_reject_invalid_values(
    frame_length: int, hop_length: int, fft_size: int
) -> None:
    with pytest.raises(InvalidParameterError):
        STFTParameters(frame_length, hop_length, fft_size)


@pytest.mark.parametrize("sample_rate", [0.0, -16000.0, float("nan"), float("inf")])
def test_transform_rejects_an_invalid_sample_rate(sample_rate: float) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        ShortTimeFourierTransform(STFTParameters(512, 128, 512), sample_rate)


def test_unpadded_frame_indices_reject_a_signal_shorter_than_a_frame() -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512, padding=SignalPadding.NONE), SAMPLE_RATE
    )

    with pytest.raises(InvalidParameterError, match="sample_count must be at least 512"):
        stft.frame_indices(511)


@pytest.mark.parametrize("sample_count", [1, 2, 100, 255, 511])
@pytest.mark.parametrize("padding", CENTERED_PADDINGS)
def test_centered_padding_handles_clips_shorter_than_a_frame(
    padding: SignalPadding, sample_count: int
) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512, padding=padding), SAMPLE_RATE
    )
    audio: Float64Array = np.random.default_rng(2).standard_normal((2, sample_count))

    spectrum: ComplexSpectrogram = stft.forward(audio)

    assert stft.minimum_sample_count == 1
    assert spectrum.values.shape[-1] >= 1
    np.testing.assert_allclose(stft.inverse(spectrum, sample_count), audio, atol=1e-9)


@pytest.mark.parametrize("sample_count", [1, 37, 300, 4000])
def test_centered_frames_are_exactly_those_whose_window_overlaps_the_signal(
    sample_count: int,
) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512), SAMPLE_RATE
    )
    nonzero: NDArray[np.int_] = np.flatnonzero(stft.window)

    indices: range = stft.frame_indices(sample_count)

    def overlaps(frame: int) -> bool:
        start: int = frame * 128 - 256
        return bool(start + nonzero[-1] >= 0 and start + nonzero[0] <= sample_count - 1)

    assert all(overlaps(frame) for frame in indices)
    assert not overlaps(indices.start - 1)
    assert not overlaps(indices.stop)


@pytest.mark.parametrize(("frame_length", "hop_length"), [(400, 160), (400, 100), (301, 128)])
def test_no_padding_starts_the_first_frame_on_the_first_sample(
    frame_length: int, hop_length: int, noise: Float64Array
) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(frame_length, hop_length, 512, padding=SignalPadding.NONE), SAMPLE_RATE
    )

    spectrum: ComplexSpectrogram = stft.forward(noise)

    assert stft.frame_indices(4000) == range(0, (4000 - frame_length) // hop_length + 1)
    expected_times: Float64Array = (
        np.arange(spectrum.values.shape[-1], dtype=np.float64) * hop_length + frame_length // 2
    ) / SAMPLE_RATE
    np.testing.assert_allclose(spectrum.times, expected_times)
    first_frame: Complex128Array = np.fft.rfft(
        noise[:, :frame_length] * stft.window, n=512, axis=-1
    )
    np.testing.assert_allclose(spectrum.values[..., 0], first_frame, atol=1e-10)


@pytest.mark.parametrize(("frame_length", "hop_length"), [(400, 160), (301, 128)])
def test_no_padding_accepts_a_signal_of_exactly_one_frame(
    frame_length: int, hop_length: int, noise: Float64Array
) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(frame_length, hop_length, 512, padding=SignalPadding.NONE), SAMPLE_RATE
    )
    audio: Float64Array = noise[0, :frame_length]

    spectrum: ComplexSpectrogram = stft.forward(audio)
    reconstructed: Float64Array = stft.inverse(spectrum, frame_length)

    assert stft.minimum_sample_count == frame_length
    assert spectrum.values.shape[-1] == 1
    np.testing.assert_allclose(reconstructed[1:], audio[1:], atol=1e-9)


def test_no_padding_round_trip_covers_the_leading_samples(noise: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(400, 160, 512, padding=SignalPadding.NONE), SAMPLE_RATE
    )

    reconstructed: Float64Array = stft.inverse(stft.forward(noise), 4000)

    # A periodic Hann window is zero only on its first sample.
    np.testing.assert_allclose(reconstructed[:, 1:400], noise[:, 1:400], atol=1e-9)


def test_validate_frame_count_rejects_a_mismatch(stft: ShortTimeFourierTransform) -> None:
    stft.validate_frame_count(len(stft.frame_indices(4000)), 4000)

    with pytest.raises(InvalidSpectrogramError, match="frames"):
        stft.validate_frame_count(len(stft.frame_indices(4000)) + 1, 4000)


def test_signal_padding_reports_whether_frames_are_centered() -> None:
    assert not SignalPadding.NONE.is_centered
    assert all(padding.is_centered for padding in CENTERED_PADDINGS)
