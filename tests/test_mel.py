from typing import Literal

import librosa
import numpy as np
import pytest
from numpy.typing import NDArray

from audio_spectrogram import (
    DecibelScale,
    Float64Array,
    InvalidParameterError,
    InvalidSpectrogramError,
    MelFilterbank,
    MelFilterbankParameters,
    MelNormalization,
    MelScale,
    MelSpectrogramParameters,
    MelSpectrogramTransform,
    ShortTimeFourierTransform,
    SpectralQuantity,
    Spectrogram,
)

from .conftest import SAMPLE_RATE, sine

LIBROSA_NORMS: dict[MelNormalization, Literal["slaney"] | None] = {
    MelNormalization.PEAK: None,
    MelNormalization.AREA: "slaney",
}


def test_htk_scale_known_values() -> None:
    mels: Float64Array = MelScale.HTK.hz_to_mel(np.array([0.0, 700.0, 1000.0]))

    np.testing.assert_allclose(mels, [0.0, 2595 * np.log10(2), 1000.0], atol=0.1)


def test_slaney_scale_is_linear_below_one_kilohertz() -> None:
    mels: Float64Array = MelScale.SLANEY.hz_to_mel(np.array([0.0, 200.0, 1000.0, 6400.0]))

    np.testing.assert_allclose(mels, [0.0, 3.0, 15.0, 42.0])


@pytest.mark.parametrize("scale", list(MelScale))
def test_scale_matches_librosa_and_round_trips(scale: MelScale) -> None:
    frequencies: Float64Array = np.linspace(0.0, 22050.0, 200)

    mels: Float64Array = scale.hz_to_mel(frequencies)

    expected: Float64Array = librosa.hz_to_mel(frequencies, htk=scale is MelScale.HTK)
    np.testing.assert_allclose(mels, expected, rtol=1e-12)
    np.testing.assert_allclose(scale.mel_to_hz(mels), frequencies, atol=1e-9)


@pytest.mark.parametrize("normalization", list(MelNormalization))
@pytest.mark.parametrize("scale", list(MelScale))
def test_filterbank_matches_librosa(scale: MelScale, normalization: MelNormalization) -> None:
    parameters: MelFilterbankParameters = MelFilterbankParameters(
        40, 50.0, 7000.0, scale, normalization
    )

    filterbank: MelFilterbank = MelFilterbank.build(parameters, SAMPLE_RATE, 1024)

    expected: Float64Array = librosa.filters.mel(
        sr=SAMPLE_RATE,
        n_fft=1024,
        n_mels=40,
        fmin=50.0,
        fmax=7000.0,
        htk=scale is MelScale.HTK,
        norm=LIBROSA_NORMS[normalization],
        dtype=np.float64,
    )
    np.testing.assert_allclose(filterbank.weights, expected, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(
        filterbank.center_frequencies,
        librosa.mel_frequencies(42, fmin=50.0, fmax=7000.0, htk=scale is MelScale.HTK)[1:-1],
    )


@pytest.mark.parametrize("scale", list(MelScale))
def test_peak_filters_are_triangles_that_partition_unity(scale: MelScale) -> None:
    filterbank: MelFilterbank = MelFilterbank.build(
        MelFilterbankParameters(40, scale=scale, normalization=MelNormalization.PEAK),
        SAMPLE_RATE,
        2048,
    )
    frequencies: Float64Array = filterbank.input_frequencies
    centers: Float64Array = filterbank.center_frequencies

    assert filterbank.weights.shape == (40, 1025)
    assert np.all(filterbank.weights >= 0)
    assert np.all(filterbank.weights <= 1)
    assert np.all(np.diff(centers) > 0)
    assert np.all(np.diff(np.argmax(filterbank.weights, axis=1)) > 0)
    between_centers: NDArray[np.bool_] = (frequencies >= centers[0]) & (frequencies <= centers[-1])
    np.testing.assert_allclose(filterbank.weights[:, between_centers].sum(axis=0), 1.0)
    # Each filter overlaps only its two neighbors.
    assert np.all(np.count_nonzero(filterbank.weights > 0, axis=0) <= 2)


@pytest.mark.parametrize("scale", list(MelScale))
def test_area_filters_have_unit_area(scale: MelScale) -> None:
    filterbank: MelFilterbank = MelFilterbank.build(
        MelFilterbankParameters(40, scale=scale, normalization=MelNormalization.AREA),
        SAMPLE_RATE,
        16384,
    )

    areas: Float64Array = np.asarray(
        np.trapezoid(filterbank.weights, filterbank.input_frequencies, axis=1)
    )

    np.testing.assert_allclose(areas, 1.0, rtol=1e-2)


def test_mel_spectrogram_matches_librosa(
    stft: ShortTimeFourierTransform, noise: Float64Array
) -> None:
    transform: MelSpectrogramTransform = MelSpectrogramTransform.from_parameters(
        stft, MelSpectrogramParameters(MelFilterbankParameters(64))
    )

    mel: Spectrogram = transform.compute(noise)

    expected: Float64Array = librosa.feature.melspectrogram(
        y=noise, sr=SAMPLE_RATE, n_fft=512, hop_length=128, n_mels=64, pad_mode="constant"
    )
    # librosa keeps frames 0 to sample_count // hop_length; the STFT starts at frame -1.
    first: int = -stft.frame_indices(4000).start
    np.testing.assert_allclose(
        mel.values[..., first : first + expected.shape[-1]], expected, rtol=1e-6
    )
    assert mel.quantity is SpectralQuantity.POWER
    assert mel.values.shape[:2] == (2, 64)
    np.testing.assert_array_equal(mel.frequencies, transform.filterbank.center_frequencies)
    np.testing.assert_array_equal(mel.times, stft.times(4000))


def test_magnitude_mel_spectrogram(stft: ShortTimeFourierTransform, noise: Float64Array) -> None:
    transform: MelSpectrogramTransform = MelSpectrogramTransform.from_parameters(
        stft, MelSpectrogramParameters(MelFilterbankParameters(32), SpectralQuantity.MAGNITUDE)
    )

    mel: Spectrogram = transform.compute(noise)

    expected: Float64Array = transform.filterbank.weights @ np.abs(stft.forward(noise).values)
    np.testing.assert_allclose(mel.values, expected)
    assert mel.quantity is SpectralQuantity.MAGNITUDE


def test_log_mel_is_the_decibel_mel_spectrogram(
    stft: ShortTimeFourierTransform, noise: Float64Array
) -> None:
    transform: MelSpectrogramTransform = MelSpectrogramTransform.from_parameters(
        stft, MelSpectrogramParameters(MelFilterbankParameters(32))
    )
    scale: DecibelScale = DecibelScale(top_db=None)

    log_mel: Spectrogram = transform.compute_log(noise, scale)

    np.testing.assert_allclose(log_mel.values, 10 * np.log10(transform.compute(noise).values))
    assert log_mel.quantity is SpectralQuantity.DECIBEL


def test_sine_energy_lands_in_the_band_around_its_frequency(
    stft: ShortTimeFourierTransform,
) -> None:
    transform: MelSpectrogramTransform = MelSpectrogramTransform.from_parameters(
        stft, MelSpectrogramParameters(MelFilterbankParameters(40))
    )

    mel: Spectrogram = transform.compute(sine(2000.0, 8000))

    strongest: float = float(mel.frequencies[np.argmax(mel.values[:, 5:-5].mean(axis=1))])
    assert abs(strongest - 2000.0) < 150.0


def test_too_many_bands_for_the_fft_resolution_are_rejected() -> None:
    with pytest.raises(InvalidParameterError, match="contain no input frequency"):
        MelFilterbank.build(MelFilterbankParameters(128), SAMPLE_RATE, 256)


@pytest.mark.parametrize(
    ("sample_rate", "fft_size", "parameters"),
    [
        (SAMPLE_RATE, 512, MelFilterbankParameters(40, maximum_frequency=9000.0)),
        (SAMPLE_RATE, 512, MelFilterbankParameters(40, minimum_frequency=8000.0)),
        (0.0, 512, MelFilterbankParameters(40)),
        (SAMPLE_RATE, 1, MelFilterbankParameters(40)),
    ],
)
def test_build_rejects_invalid_arguments(
    sample_rate: float, fft_size: int, parameters: MelFilterbankParameters
) -> None:
    with pytest.raises(InvalidParameterError):
        MelFilterbank.build(parameters, sample_rate, fft_size)


@pytest.mark.parametrize(
    ("band_count", "minimum_frequency", "maximum_frequency"),
    [(0, 0.0, None), (40, -1.0, None), (40, 100.0, 100.0), (40, 0.0, float("inf"))],
)
def test_parameters_reject_invalid_values(
    band_count: int, minimum_frequency: float, maximum_frequency: float | None
) -> None:
    with pytest.raises(ValueError):
        MelFilterbankParameters(band_count, minimum_frequency, maximum_frequency)


def test_apply_rejects_decibels(stft: ShortTimeFourierTransform, noise: Float64Array) -> None:
    filterbank: MelFilterbank = MelFilterbank.build(MelFilterbankParameters(40), SAMPLE_RATE, 512)
    levels: Spectrogram = stft.forward(noise).power().to_decibels(DecibelScale())

    with pytest.raises(InvalidSpectrogramError, match="DECIBEL"):
        filterbank.apply(levels)


def test_apply_rejects_a_foreign_frequency_axis(
    stft: ShortTimeFourierTransform, noise: Float64Array
) -> None:
    filterbank: MelFilterbank = MelFilterbank.build(MelFilterbankParameters(40), SAMPLE_RATE, 1024)

    with pytest.raises(InvalidSpectrogramError, match="frequency axis"):
        filterbank.apply(stft.forward(noise).power())


def test_transform_rejects_a_phase_quantity(stft: ShortTimeFourierTransform) -> None:
    with pytest.raises(InvalidParameterError, match="quantity"):
        MelSpectrogramTransform.from_parameters(
            stft, MelSpectrogramParameters(MelFilterbankParameters(40), SpectralQuantity.PHASE)
        )


def test_empty_bands_can_be_allowed() -> None:
    parameters: MelFilterbankParameters = MelFilterbankParameters(128, is_empty_band_allowed=True)

    filterbank: MelFilterbank = MelFilterbank.build(parameters, SAMPLE_RATE, 256)

    empty: NDArray[np.bool_] = ~np.any(filterbank.weights > 0, axis=1)
    assert filterbank.band_count == 128
    assert np.any(empty)
    assert not np.all(empty)


def test_from_frequencies_equals_build_on_fft_bins() -> None:
    parameters: MelFilterbankParameters = MelFilterbankParameters(40, 30.0, 7600.0)
    built: MelFilterbank = MelFilterbank.build(parameters, SAMPLE_RATE, 1024)

    from_frequencies: MelFilterbank = MelFilterbank.from_frequencies(
        parameters, built.input_frequencies
    )

    np.testing.assert_allclose(from_frequencies.weights, built.weights)
    np.testing.assert_allclose(from_frequencies.center_frequencies, built.center_frequencies)


def test_from_frequencies_accepts_an_uneven_axis_up_to_its_top() -> None:
    frequencies: Float64Array = np.geomspace(20.0, 12000.0, 400)

    filterbank: MelFilterbank = MelFilterbank.from_frequencies(
        MelFilterbankParameters(24, minimum_frequency=20.0), frequencies
    )

    assert filterbank.weights.shape == (24, 400)
    assert filterbank.center_frequencies[-1] < 12000.0
    assert np.all(np.any(filterbank.weights > 0, axis=1))


@pytest.mark.parametrize(
    "frequencies",
    [
        pytest.param(np.array([0.0]), id="one value"),
        pytest.param(np.array([0.0, 2.0, 1.0]), id="decreasing"),
        pytest.param(np.array([-1.0, 2.0]), id="negative"),
        pytest.param(np.array([[0.0, 1.0]]), id="two dimensions"),
    ],
)
def test_from_frequencies_rejects_an_invalid_axis(frequencies: Float64Array) -> None:
    with pytest.raises(InvalidParameterError, match="input_frequencies"):
        MelFilterbank.from_frequencies(MelFilterbankParameters(4), frequencies)


def test_transform_accepts_a_prebuilt_filterbank(
    stft: ShortTimeFourierTransform, noise: Float64Array
) -> None:
    filterbank: MelFilterbank = MelFilterbank.build(
        MelFilterbankParameters(40, scale=MelScale.HTK), SAMPLE_RATE, 512
    )

    mel: Spectrogram = MelSpectrogramTransform(stft, filterbank).compute(noise)

    np.testing.assert_allclose(mel.values, filterbank.weights @ stft.forward(noise).power().values)


def test_transform_rejects_a_filterbank_for_other_frequencies(
    stft: ShortTimeFourierTransform,
) -> None:
    filterbank: MelFilterbank = MelFilterbank.build(MelFilterbankParameters(40), SAMPLE_RATE, 1024)

    with pytest.raises(InvalidParameterError, match="input frequencies"):
        MelSpectrogramTransform(stft, filterbank)


@pytest.mark.parametrize(
    ("weights", "center_frequencies", "message"),
    [
        (np.ones((2, 3)), np.array([200.0, 100.0]), "center_frequencies"),
        (np.ones((2, 3)), np.array([100.0, np.nan]), "center_frequencies"),
        (-np.ones((2, 3)), np.array([100.0, 200.0]), "non-negative"),
        (np.full((2, 3), np.inf), np.array([100.0, 200.0]), "finite"),
        (np.ones((3, 3)), np.array([100.0, 200.0]), "shaped"),
    ],
)
def test_filterbank_rejects_invalid_fields(
    weights: Float64Array, center_frequencies: Float64Array, message: str
) -> None:
    with pytest.raises(InvalidParameterError, match=message):
        MelFilterbank(weights, np.array([0.0, 100.0, 200.0]), center_frequencies)


def test_filterbank_rejects_invalid_input_frequencies() -> None:
    with pytest.raises(InvalidParameterError, match="input_frequencies"):
        MelFilterbank(np.ones((1, 3)), np.array([0.0, 200.0, 100.0]), np.array([100.0]))


def test_transform_reports_its_quantity(stft: ShortTimeFourierTransform) -> None:
    magnitude: MelSpectrogramTransform = MelSpectrogramTransform.from_parameters(
        stft, MelSpectrogramParameters(MelFilterbankParameters(32), SpectralQuantity.MAGNITUDE)
    )

    assert magnitude.quantity is SpectralQuantity.MAGNITUDE


def test_filterbank_rejects_non_float64_weights() -> None:
    weights: NDArray[np.float32] = np.ones((2, 3), dtype=np.float32)

    with pytest.raises(InvalidParameterError, match="float64"):
        MelFilterbank(
            weights,  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
            np.array([0.0, 100.0, 200.0]),
            np.array([100.0, 200.0]),
        )
