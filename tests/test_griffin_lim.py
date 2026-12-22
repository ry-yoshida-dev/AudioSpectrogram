import numpy as np
import pytest
from numpy.typing import NDArray

from audio_spectrogram import (
    ComplexSpectrogram,
    DecibelScale,
    Float64Array,
    GriffinLim,
    GriffinLimParameters,
    GriffinLimResult,
    InitialPhase,
    InvalidParameterError,
    InvalidResultError,
    InvalidSpectrogramError,
    NonInvertibleSTFTError,
    ShortTimeFourierTransform,
    SpectralQuantity,
    Spectrogram,
    STFTParameters,
)

from .conftest import SAMPLE_RATE, sine

SAMPLE_COUNT: int = 8000


@pytest.fixture
def signal() -> Float64Array:
    times: Float64Array = np.arange(SAMPLE_COUNT) / SAMPLE_RATE
    noise: Float64Array = np.random.default_rng(1).standard_normal(SAMPLE_COUNT)
    wave: Float64Array = (
        sine(440.0, SAMPLE_COUNT)
        + 0.5 * sine(1234.0, SAMPLE_COUNT) * np.exp(-3.0 * times)
        + 0.2 * noise
    )
    return wave


@pytest.fixture
def magnitude(stft: ShortTimeFourierTransform, signal: Float64Array) -> Spectrogram:
    return stft.forward(signal).magnitude()


def _spectral_convergence(
    stft: ShortTimeFourierTransform, audio: Float64Array, magnitude: Spectrogram
) -> float:
    difference: Float64Array = np.abs(stft.forward(audio).values) - magnitude.values
    return float(np.linalg.norm(difference) / np.linalg.norm(magnitude.values))


def test_classic_griffin_lim_never_increases_spectral_convergence(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    reconstruction: GriffinLim = GriffinLim(stft, GriffinLimParameters(50, momentum=0.0))

    result: GriffinLimResult = reconstruction.reconstruct(magnitude, SAMPLE_COUNT)

    convergences: Float64Array = result.spectral_convergences
    assert convergences.shape == (50,)
    assert np.all(np.diff(convergences) <= 1e-12)
    assert convergences[-1] < 0.25 * convergences[0]


def test_fast_griffin_lim_converges_further_than_classic(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    classic: GriffinLim = GriffinLim(stft, GriffinLimParameters(50, momentum=0.0))
    fast: GriffinLim = GriffinLim(stft, GriffinLimParameters(50, momentum=0.99))

    classic_result: GriffinLimResult = classic.reconstruct(magnitude, SAMPLE_COUNT)
    fast_result: GriffinLimResult = fast.reconstruct(magnitude, SAMPLE_COUNT)

    assert fast_result.final_spectral_convergence < classic_result.final_spectral_convergence
    assert fast_result.final_spectral_convergence < 0.1


def test_last_convergence_belongs_to_the_returned_audio(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    result: GriffinLimResult = GriffinLim(stft, GriffinLimParameters(10)).reconstruct(
        magnitude, SAMPLE_COUNT
    )

    assert result.audio.shape == (SAMPLE_COUNT,)
    np.testing.assert_allclose(
        result.final_spectral_convergence,
        _spectral_convergence(stft, result.audio, magnitude),
    )


def test_multichannel_magnitude(stft: ShortTimeFourierTransform, signal: Float64Array) -> None:
    stereo: Float64Array = np.stack([signal, signal[::-1].copy()])
    magnitude: Spectrogram = stft.forward(stereo).magnitude()

    result: GriffinLimResult = GriffinLim(stft, GriffinLimParameters(20)).reconstruct(
        magnitude, SAMPLE_COUNT
    )

    assert result.audio.shape == (2, SAMPLE_COUNT)
    assert result.spectral_convergences[-1] < result.spectral_convergences[0]


def test_random_initial_phase_is_reproducible(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    parameters: GriffinLimParameters = GriffinLimParameters(3, random_seed=7)

    first: GriffinLimResult = GriffinLim(stft, parameters).reconstruct(magnitude, SAMPLE_COUNT)
    second: GriffinLimResult = GriffinLim(stft, parameters).reconstruct(magnitude, SAMPLE_COUNT)
    other_seed: GriffinLimResult = GriffinLim(
        stft, GriffinLimParameters(3, random_seed=8)
    ).reconstruct(magnitude, SAMPLE_COUNT)

    np.testing.assert_array_equal(first.audio, second.audio)
    assert not np.allclose(first.audio, other_seed.audio)


def test_zero_initial_phase_starts_from_the_magnitude_alone(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    parameters: GriffinLimParameters = GriffinLimParameters(1, initial_phase=InitialPhase.ZERO)

    result: GriffinLimResult = GriffinLim(stft, parameters).reconstruct(magnitude, SAMPLE_COUNT)

    expected: Float64Array = stft.inverse(
        ComplexSpectrogram(
            magnitude.values.astype(np.complex128), magnitude.frequencies, magnitude.times
        ),
        SAMPLE_COUNT,
    )
    np.testing.assert_allclose(result.audio, expected)


def test_rejects_a_non_magnitude_spectrogram(
    stft: ShortTimeFourierTransform, signal: Float64Array
) -> None:
    power: Spectrogram = stft.forward(signal).power()

    with pytest.raises(InvalidSpectrogramError, match="magnitude"):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(power, SAMPLE_COUNT)


def test_rejects_decibels(stft: ShortTimeFourierTransform, magnitude: Spectrogram) -> None:
    levels: Spectrogram = magnitude.to_decibels(DecibelScale())

    with pytest.raises(InvalidSpectrogramError, match="DECIBEL"):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(levels, SAMPLE_COUNT)


def test_rejects_negative_magnitudes(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    negative: Spectrogram = Spectrogram(
        -magnitude.values, magnitude.frequencies, magnitude.times, SpectralQuantity.MAGNITUDE
    )

    with pytest.raises(InvalidSpectrogramError, match="non-negative"):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(negative, SAMPLE_COUNT)


def test_rejects_an_all_zero_magnitude(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    silent: Spectrogram = Spectrogram(
        np.zeros_like(magnitude.values),
        magnitude.frequencies,
        magnitude.times,
        SpectralQuantity.MAGNITUDE,
    )

    with pytest.raises(InvalidSpectrogramError, match="all zero"):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(silent, SAMPLE_COUNT)


def test_rejects_a_mismatched_frame_count(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    with pytest.raises(InvalidSpectrogramError, match="frames"):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(magnitude, SAMPLE_COUNT // 2)


def test_rejects_a_non_invertible_stft(signal: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 600, 512), SAMPLE_RATE
    )
    magnitude: Spectrogram = stft.forward(signal).magnitude()

    with pytest.raises(NonInvertibleSTFTError):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(magnitude, SAMPLE_COUNT)


@pytest.mark.parametrize(("iteration_count", "momentum"), [(0, 0.5), (10, -0.1), (10, 1.0)])
def test_parameters_reject_invalid_values(iteration_count: int, momentum: float) -> None:
    with pytest.raises(InvalidParameterError):
        GriffinLimParameters(iteration_count, momentum)


def test_stops_at_the_target_spectral_convergence(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    parameters: GriffinLimParameters = GriffinLimParameters(
        200, momentum=0.0, target_spectral_convergence=0.3
    )

    result: GriffinLimResult = GriffinLim(stft, parameters).reconstruct(magnitude, SAMPLE_COUNT)

    assert result.iteration_count < 200
    assert result.final_spectral_convergence <= 0.3
    assert np.all(result.spectral_convergences[:-1] > 0.3)


def test_stops_when_the_improvement_stalls(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    parameters: GriffinLimParameters = GriffinLimParameters(
        500, momentum=0.0, minimum_improvement=1e-3
    )

    result: GriffinLimResult = GriffinLim(stft, parameters).reconstruct(magnitude, SAMPLE_COUNT)

    improvements: Float64Array = -np.diff(result.spectral_convergences)
    assert result.iteration_count < 500
    assert improvements[-1] < 1e-3
    assert np.all(improvements[:-1] >= 1e-3)


def test_runs_every_iteration_without_stopping_criteria(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    result: GriffinLimResult = GriffinLim(stft, GriffinLimParameters(7)).reconstruct(
        magnitude, SAMPLE_COUNT
    )

    assert result.iteration_count == 7


def test_phase_estimate_continues_an_earlier_reconstruction(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    parameters: GriffinLimParameters = GriffinLimParameters(20, momentum=0.0)
    reconstruction: GriffinLim = GriffinLim(stft, parameters)
    first: GriffinLimResult = reconstruction.reconstruct(magnitude, SAMPLE_COUNT)
    phase: Spectrogram = stft.forward(first.audio).phase()

    resumed: GriffinLimResult = reconstruction.reconstruct(
        magnitude, SAMPLE_COUNT, phase_estimate=phase
    )

    assert resumed.spectral_convergences[0] <= first.final_spectral_convergence + 1e-12
    assert resumed.final_spectral_convergence < first.final_spectral_convergence


def test_exact_phase_estimate_reconstructs_the_signal(
    stft: ShortTimeFourierTransform, signal: Float64Array, magnitude: Spectrogram
) -> None:
    phase: Spectrogram = stft.forward(signal).phase()

    result: GriffinLimResult = GriffinLim(stft, GriffinLimParameters(1)).reconstruct(
        magnitude, SAMPLE_COUNT, phase_estimate=phase
    )

    np.testing.assert_allclose(result.audio, signal, atol=1e-9)
    assert result.final_spectral_convergence < 1e-12


def test_rejects_a_phase_estimate_that_is_not_phase(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    with pytest.raises(InvalidSpectrogramError, match="phase spectrogram"):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(
            magnitude, SAMPLE_COUNT, phase_estimate=magnitude
        )


def test_rejects_a_phase_estimate_of_another_shape(
    stft: ShortTimeFourierTransform, signal: Float64Array, magnitude: Spectrogram
) -> None:
    stereo_phase: Spectrogram = stft.forward(np.stack([signal, signal])).phase()

    with pytest.raises(InvalidSpectrogramError, match="shape and axes"):
        GriffinLim(stft, GriffinLimParameters()).reconstruct(
            magnitude, SAMPLE_COUNT, phase_estimate=stereo_phase
        )


def test_patience_waits_for_consecutive_stalled_iterations(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    parameters: GriffinLimParameters = GriffinLimParameters(
        500, momentum=0.99, minimum_improvement=1e-3, improvement_patience=5
    )

    result: GriffinLimResult = GriffinLim(stft, parameters).reconstruct(magnitude, SAMPLE_COUNT)

    stalled: NDArray[np.bool_] = -np.diff(result.spectral_convergences) < 1e-3
    assert result.iteration_count < 500
    assert np.all(stalled[-5:])
    # No earlier run of five stalled iterations exists.
    runs: NDArray[np.int_] = np.convolve(
        stalled[:-1].astype(int), np.ones(5, dtype=int), mode="valid"
    )
    assert np.all(runs < 5)


def test_patience_with_momentum_runs_longer_than_a_single_stall(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    def run(patience: int) -> int:
        parameters: GriffinLimParameters = GriffinLimParameters(
            500, momentum=0.99, minimum_improvement=1e-4, improvement_patience=patience
        )
        return GriffinLim(stft, parameters).reconstruct(magnitude, SAMPLE_COUNT).iteration_count

    assert run(1) < run(10)


def test_patience_of_one_matches_the_default(
    stft: ShortTimeFourierTransform, magnitude: Spectrogram
) -> None:
    default: GriffinLimParameters = GriffinLimParameters(
        500, momentum=0.0, minimum_improvement=1e-3
    )
    explicit: GriffinLimParameters = GriffinLimParameters(
        500, momentum=0.0, minimum_improvement=1e-3, improvement_patience=1
    )

    first: GriffinLimResult = GriffinLim(stft, default).reconstruct(magnitude, SAMPLE_COUNT)
    second: GriffinLimResult = GriffinLim(stft, explicit).reconstruct(magnitude, SAMPLE_COUNT)

    np.testing.assert_array_equal(first.spectral_convergences, second.spectral_convergences)


def test_parameters_reject_a_patience_below_one() -> None:
    with pytest.raises(InvalidParameterError, match="improvement_patience"):
        GriffinLimParameters(minimum_improvement=1e-3, improvement_patience=0)


@pytest.mark.parametrize(
    ("target", "improvement"), [(-0.1, None), (None, -1.0), (float("nan"), None)]
)
def test_parameters_reject_invalid_stopping_thresholds(
    target: float | None, improvement: float | None
) -> None:
    with pytest.raises(InvalidParameterError):
        GriffinLimParameters(target_spectral_convergence=target, minimum_improvement=improvement)


@pytest.mark.parametrize("convergences", [np.zeros(0), np.zeros((2, 2))])
def test_result_rejects_invalid_convergences(convergences: Float64Array) -> None:
    with pytest.raises(InvalidResultError, match="spectral_convergences"):
        GriffinLimResult(np.zeros(10), convergences)
