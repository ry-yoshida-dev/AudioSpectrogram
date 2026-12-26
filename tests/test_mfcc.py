import librosa
import numpy as np
import pytest
from numpy.typing import NDArray

from audio_spectrogram import (
    Cepstrogram,
    DecibelScale,
    Float64Array,
    InvalidParameterError,
    InvalidSpectrogramError,
    MelFilterbankParameters,
    MelSpectrogramParameters,
    MelSpectrogramTransform,
    MFCCParameters,
    MFCCTransform,
    ShortTimeFourierTransform,
    SpectralQuantity,
    Spectrogram,
)

from .conftest import SAMPLE_RATE


def _orthonormal_dct_matrix(size: int) -> Float64Array:
    """Write out the orthonormal DCT-II basis, independently of scipy."""
    coefficient: NDArray[np.int_] = np.arange(size)[:, np.newaxis]
    band: NDArray[np.int_] = np.arange(size)[np.newaxis, :]
    matrix: Float64Array = np.sqrt(2.0 / size) * np.cos(
        np.pi * coefficient * (2 * band + 1) / (2 * size)
    )
    matrix[0] /= np.sqrt(2.0)
    return matrix


@pytest.fixture
def mel_transform(stft: ShortTimeFourierTransform) -> MelSpectrogramTransform:
    return MelSpectrogramTransform.from_parameters(
        stft, MelSpectrogramParameters(MelFilterbankParameters(40))
    )


def test_shape_and_time_axis(mel_transform: MelSpectrogramTransform, noise: Float64Array) -> None:
    transform: MFCCTransform = MFCCTransform(mel_transform, MFCCParameters(coefficient_count=13))

    stereo: Cepstrogram = transform.compute(noise)
    mono: Cepstrogram = transform.compute(noise[0])

    frame_count: int = len(mel_transform.stft.frame_indices(4000))
    assert stereo.values.shape == (2, 13, frame_count)
    assert mono.values.shape == (13, frame_count)
    assert stereo.coefficient_count == 13
    np.testing.assert_array_equal(stereo.times, mel_transform.stft.times(4000))


def test_coefficients_are_the_hand_computed_dct_of_log_mel(
    mel_transform: MelSpectrogramTransform, noise: Float64Array
) -> None:
    parameters: MFCCParameters = MFCCParameters(coefficient_count=13)
    transform: MFCCTransform = MFCCTransform(mel_transform, parameters)

    mfcc: Cepstrogram = transform.compute(noise)

    log_mel: Float64Array = mel_transform.compute_log(noise, parameters.decibel_scale).values
    expected: Float64Array = _orthonormal_dct_matrix(40)[:13] @ log_mel
    np.testing.assert_allclose(mfcc.values, expected, atol=1e-9)


def test_dct_of_a_constant_log_mel_has_only_coefficient_zero(
    mel_transform: MelSpectrogramTransform,
) -> None:
    transform: MFCCTransform = MFCCTransform(mel_transform, MFCCParameters(coefficient_count=5))
    log_mel: Spectrogram = mel_transform.compute_log(np.ones(4000), DecibelScale())
    constant: Spectrogram = Spectrogram(
        np.full_like(log_mel.values, -6.0), log_mel.frequencies, log_mel.times, log_mel.quantity
    )

    mfcc: Cepstrogram = transform.from_log_mel(constant)

    np.testing.assert_allclose(mfcc.values[0], -6.0 * np.sqrt(40))
    np.testing.assert_allclose(mfcc.values[1:], 0.0, atol=1e-12)


def test_liftering_scales_each_coefficient(
    mel_transform: MelSpectrogramTransform, noise: Float64Array
) -> None:
    plain: MFCCTransform = MFCCTransform(mel_transform, MFCCParameters(coefficient_count=13))
    liftered: MFCCTransform = MFCCTransform(
        mel_transform, MFCCParameters(coefficient_count=13, lifter=22)
    )

    weights: Float64Array = 1 + 11 * np.sin(np.pi * np.arange(1, 14) / 22)

    np.testing.assert_allclose(liftered.lifter_weights, weights)
    np.testing.assert_allclose(
        liftered.compute(noise).values, plain.compute(noise).values * weights[:, np.newaxis]
    )
    np.testing.assert_array_equal(plain.lifter_weights, np.ones(13))


@pytest.mark.parametrize("lifter", [None, 22])
def test_matches_librosa(
    mel_transform: MelSpectrogramTransform, noise: Float64Array, lifter: int | None
) -> None:
    transform: MFCCTransform = MFCCTransform(
        mel_transform, MFCCParameters(coefficient_count=20, lifter=lifter)
    )

    mfcc: Cepstrogram = transform.compute(noise[0])

    # librosa's ref parameter is typed with an unknown callable.
    expected: Float64Array = librosa.feature.mfcc(  # pyright: ignore[reportUnknownMemberType]
        y=noise[0],
        sr=SAMPLE_RATE,
        n_mfcc=20,
        n_fft=512,
        hop_length=128,
        n_mels=40,
        pad_mode="constant",
        lifter=0 if lifter is None else lifter,
    )
    # librosa keeps frames 0 to sample_count // hop_length; the STFT starts at frame -1.
    first: int = -mel_transform.stft.frame_indices(4000).start
    # librosa builds the mel filters in float32.
    np.testing.assert_allclose(
        mfcc.values[:, first : first + expected.shape[-1]], expected, rtol=1e-5, atol=1e-4
    )


def test_from_log_mel_rejects_power(
    mel_transform: MelSpectrogramTransform, noise: Float64Array
) -> None:
    transform: MFCCTransform = MFCCTransform(mel_transform, MFCCParameters())

    with pytest.raises(InvalidSpectrogramError, match="decibels"):
        transform.from_log_mel(mel_transform.compute(noise))


def test_more_coefficients_than_bands_are_rejected(
    mel_transform: MelSpectrogramTransform,
) -> None:
    with pytest.raises(InvalidParameterError, match="band count"):
        MFCCTransform(mel_transform, MFCCParameters(coefficient_count=41))


@pytest.mark.parametrize(("coefficient_count", "lifter"), [(0, None), (13, 0), (13, -5)])
def test_parameters_reject_invalid_values(coefficient_count: int, lifter: int | None) -> None:
    with pytest.raises(InvalidParameterError):
        MFCCParameters(coefficient_count=coefficient_count, lifter=lifter)


def test_unnormalized_dct_is_the_plain_cosine_sum(
    mel_transform: MelSpectrogramTransform, noise: Float64Array
) -> None:
    parameters: MFCCParameters = MFCCParameters(coefficient_count=13, is_orthonormal=False)

    mfcc: Cepstrogram = MFCCTransform(mel_transform, parameters).compute(noise[0])

    log_mel: Float64Array = mel_transform.compute_log(noise[0], parameters.decibel_scale).values
    coefficient: NDArray[np.int_] = np.arange(13)[:, np.newaxis]
    band: NDArray[np.int_] = np.arange(40)[np.newaxis, :]
    basis: Float64Array = 2.0 * np.cos(np.pi * coefficient * (2 * band + 1) / 80)
    np.testing.assert_allclose(mfcc.values, basis @ log_mel, atol=1e-8)


def test_transform_rejects_a_magnitude_mel_transform(stft: ShortTimeFourierTransform) -> None:
    mel_transform: MelSpectrogramTransform = MelSpectrogramTransform.from_parameters(
        stft, MelSpectrogramParameters(MelFilterbankParameters(40), SpectralQuantity.MAGNITUDE)
    )

    with pytest.raises(InvalidParameterError, match="POWER"):
        MFCCTransform(mel_transform, MFCCParameters())
