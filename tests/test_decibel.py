import librosa
import numpy as np
import pytest

from audio_spectrogram import (
    DecibelReference,
    DecibelScale,
    Float64Array,
    InvalidParameterError,
    InvalidSpectrogramError,
    MaximumScope,
    ShortTimeFourierTransform,
    SpectralQuantity,
    Spectrogram,
)


def _spectrogram(values: Float64Array, quantity: SpectralQuantity) -> Spectrogram:
    return Spectrogram(
        values,
        np.arange(values.shape[-2], dtype=np.float64),
        np.arange(values.shape[-1], dtype=np.float64),
        quantity,
    )


def test_power_and_magnitude_give_the_same_levels() -> None:
    magnitude: Float64Array = np.array([[1.0, 10.0], [0.1, 0.0]])
    scale: DecibelScale = DecibelScale(minimum_value=1e-10, top_db=None)

    from_magnitude: Spectrogram = _spectrogram(magnitude, SpectralQuantity.MAGNITUDE).to_decibels(
        DecibelScale(minimum_value=1e-5, top_db=None)
    )
    from_power: Spectrogram = _spectrogram(magnitude**2, SpectralQuantity.POWER).to_decibels(scale)

    np.testing.assert_allclose(from_magnitude.values, [[0, 20], [-20, -100]])
    np.testing.assert_allclose(from_power.values, from_magnitude.values)
    assert from_power.quantity is SpectralQuantity.DECIBEL


def test_fixed_reference_shifts_levels() -> None:
    power: Spectrogram = _spectrogram(np.array([[1.0, 100.0]]), SpectralQuantity.POWER)

    levels: Spectrogram = power.to_decibels(DecibelScale(reference_value=10.0, top_db=None))

    np.testing.assert_allclose(levels.values, [[-10, 10]])


def test_maximum_reference_puts_the_peak_at_zero() -> None:
    power: Spectrogram = _spectrogram(
        np.array([[[1.0, 4.0]], [[8.0, 2.0]]]), SpectralQuantity.POWER
    )

    levels: Spectrogram = power.to_decibels(
        DecibelScale(reference=DecibelReference.MAXIMUM, top_db=None)
    )

    assert levels.values.max() == 0.0
    np.testing.assert_allclose(levels.values[1, 0, 0], 0.0)
    np.testing.assert_allclose(levels.values[0, 0, 0], -10 * np.log10(8))


def test_top_db_limits_the_dynamic_range() -> None:
    power: Spectrogram = _spectrogram(np.array([[1.0, 1e-3, 1e-12]]), SpectralQuantity.POWER)

    levels: Spectrogram = power.to_decibels(DecibelScale(top_db=20.0))

    np.testing.assert_allclose(levels.values, [[0, -20, -20]])


@pytest.mark.parametrize("quantity", [SpectralQuantity.DECIBEL, SpectralQuantity.PHASE])
def test_only_magnitude_or_power_converts(quantity: SpectralQuantity) -> None:
    with pytest.raises(InvalidSpectrogramError, match="decibels"):
        _spectrogram(np.ones((2, 2)), quantity).to_decibels(DecibelScale())


def test_negative_values_are_rejected() -> None:
    with pytest.raises(InvalidSpectrogramError, match="non-negative"):
        _spectrogram(np.array([[-1.0]]), SpectralQuantity.POWER).to_decibels(DecibelScale())


def test_empty_values_are_rejected() -> None:
    values: Float64Array = np.zeros((2, 0))
    spectrogram: Spectrogram = Spectrogram(
        values, np.array([0.0, 1.0]), np.zeros(0), SpectralQuantity.POWER
    )

    with pytest.raises(InvalidSpectrogramError, match="empty"):
        spectrogram.to_decibels(DecibelScale())


@pytest.mark.parametrize(
    ("reference_value", "minimum_value", "top_db"),
    [(0.0, 1e-10, 80.0), (1.0, 0.0, 80.0), (1.0, 1e-10, -1.0), (float("inf"), 1e-10, None)],
)
def test_scale_rejects_invalid_parameters(
    reference_value: float, minimum_value: float, top_db: float | None
) -> None:
    with pytest.raises(InvalidParameterError):
        DecibelScale(reference_value=reference_value, minimum_value=minimum_value, top_db=top_db)


def test_matches_librosa(stft: ShortTimeFourierTransform, noise: Float64Array) -> None:
    power: Spectrogram = stft.forward(noise[0]).power()
    scale: DecibelScale = DecibelScale(
        reference=DecibelReference.MAXIMUM, minimum_value=1e-8, top_db=60.0
    )

    # librosa's ref parameter is typed with an unknown callable.
    expected: Float64Array = librosa.power_to_db(  # pyright: ignore[reportUnknownMemberType]
        power.values, ref=np.max, amin=1e-8, top_db=60.0
    )

    np.testing.assert_allclose(power.to_decibels(scale).values, expected, atol=1e-9)


def test_per_channel_maximum_reference_puts_each_channel_peak_at_zero() -> None:
    power: Spectrogram = _spectrogram(
        np.array([[[1.0, 4.0]], [[8.0, 2.0]]]), SpectralQuantity.POWER
    )
    scale: DecibelScale = DecibelScale(
        reference=DecibelReference.MAXIMUM,
        reference_scope=MaximumScope.PER_CHANNEL,
        top_db=None,
    )

    levels: Spectrogram = power.to_decibels(scale)

    np.testing.assert_allclose(levels.values.max(axis=(-2, -1)), [0.0, 0.0])
    np.testing.assert_allclose(levels.values[0, 0], [-10 * np.log10(4), 0.0])


def test_per_channel_top_db_limits_each_channel_separately() -> None:
    power: Spectrogram = _spectrogram(
        np.array([[[1.0, 1e-6]], [[1e-4, 1e-8]]]), SpectralQuantity.POWER
    )

    global_levels: Spectrogram = power.to_decibels(DecibelScale(top_db=30.0))
    channel_levels: Spectrogram = power.to_decibels(
        DecibelScale(top_db=30.0, top_db_scope=MaximumScope.PER_CHANNEL)
    )

    np.testing.assert_allclose(global_levels.values, [[[0, -30]], [[-30, -30]]])
    np.testing.assert_allclose(channel_levels.values, [[[0, -30]], [[-40, -70]]])


def test_per_channel_equals_global_for_mono() -> None:
    power: Spectrogram = _spectrogram(np.array([[1.0, 1e-6], [3.0, 0.5]]), SpectralQuantity.POWER)
    per_channel: DecibelScale = DecibelScale(
        reference=DecibelReference.MAXIMUM,
        reference_scope=MaximumScope.PER_CHANNEL,
        top_db=20.0,
        top_db_scope=MaximumScope.PER_CHANNEL,
    )

    expected: Spectrogram = power.to_decibels(
        DecibelScale(reference=DecibelReference.MAXIMUM, top_db=20.0)
    )

    np.testing.assert_allclose(power.to_decibels(per_channel).values, expected.values)
