import numpy as np
import pytest

from audio_spectrogram import (
    Cepstrogram,
    Complex128Array,
    ComplexSpectrogram,
    Float64Array,
    InvalidSpectrogramError,
    SpectralQuantity,
    Spectrogram,
)
from audio_spectrogram.representations.axis_validator import AxisValidator

FREQUENCIES: Float64Array = np.array([0.0, 100.0, 200.0])
TIMES: Float64Array = np.array([0.0, 0.5])


def test_magnitude_power_and_phase_of_a_complex_spectrogram() -> None:
    values: Complex128Array = np.array([[3 + 4j, -1j], [1 + 0j, -2 + 0j], [0j, 1 + 1j]])
    spectrum: ComplexSpectrogram = ComplexSpectrogram(values, FREQUENCIES, TIMES)

    magnitude: Spectrogram = spectrum.magnitude()
    power: Spectrogram = spectrum.power()
    phase: Spectrogram = spectrum.phase()

    np.testing.assert_allclose(magnitude.values, [[5, 1], [1, 2], [0, np.sqrt(2)]])
    np.testing.assert_allclose(power.values, magnitude.values**2)
    np.testing.assert_allclose(
        phase.values, [[np.arctan2(4, 3), -np.pi / 2], [0, np.pi], [0, np.pi / 4]]
    )
    assert magnitude.quantity is SpectralQuantity.MAGNITUDE
    assert power.quantity is SpectralQuantity.POWER
    assert phase.quantity is SpectralQuantity.PHASE
    for derived in (magnitude, power, phase):
        assert derived.frequencies is FREQUENCIES
        assert derived.times is TIMES


@pytest.mark.parametrize(
    ("values", "frequencies", "times", "message"),
    [
        pytest.param(np.zeros(3), FREQUENCIES, TIMES, "shaped", id="one dimension"),
        pytest.param(np.zeros((3, 2), np.float32), FREQUENCIES, TIMES, "dtype", id="float32"),
        pytest.param(np.zeros((2, 2)), FREQUENCIES, TIMES, "frequencies", id="bin count"),
        pytest.param(np.zeros((3, 3)), FREQUENCIES, TIMES, "times", id="frame count"),
        pytest.param(
            np.zeros((3, 2)), FREQUENCIES[::-1].copy(), TIMES, "increasing", id="decreasing"
        ),
        pytest.param(
            np.zeros((3, 2)), FREQUENCIES, np.array([0.0, np.nan]), "finite", id="nan time"
        ),
        pytest.param(
            np.zeros((3, 2)), FREQUENCIES.astype(np.float32), TIMES, "dtype", id="axis dtype"
        ),
    ],
)
def test_spectrogram_rejects_inconsistent_axes(
    values: np.typing.NDArray[np.float64],
    frequencies: np.typing.NDArray[np.float64],
    times: np.typing.NDArray[np.float64],
    message: str,
) -> None:
    with pytest.raises(InvalidSpectrogramError, match=message):
        Spectrogram(values, frequencies, times, SpectralQuantity.POWER)


def test_complex_spectrogram_rejects_real_values() -> None:
    with pytest.raises(InvalidSpectrogramError, match="complex128"):
        ComplexSpectrogram(np.zeros((3, 2)), FREQUENCIES, TIMES)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_cepstrogram_counts_coefficients() -> None:
    cepstrogram: Cepstrogram = Cepstrogram(np.zeros((2, 13, 2)), TIMES)

    assert cepstrogram.coefficient_count == 13


def test_cepstrogram_rejects_a_mismatched_time_axis() -> None:
    with pytest.raises(InvalidSpectrogramError, match="times"):
        Cepstrogram(np.zeros((13, 3)), TIMES)


def test_is_same_axis_tolerates_rounding_only() -> None:
    assert AxisValidator.is_same(FREQUENCIES, FREQUENCIES * (1.0 + 1e-12))
    assert not AxisValidator.is_same(FREQUENCIES, FREQUENCIES * (1.0 + 1e-6))
    assert not AxisValidator.is_same(FREQUENCIES, FREQUENCIES[:-1])
