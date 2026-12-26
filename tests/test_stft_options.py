import numpy as np
import pytest
from scipy.signal import ShortTimeFFT

from audio_spectrogram import (
    Complex128Array,
    ComplexSpectrogram,
    CustomWindow,
    Float64Array,
    InvalidParameterError,
    PhaseReference,
    ShortTimeFourierTransform,
    SignalPadding,
    Spectrogram,
    SpectrumScaling,
    STFTParameters,
    TukeyWindow,
    UncoveredSamplePolicy,
    UncoveredSamplesError,
    WindowConfig,
)

from .conftest import SAMPLE_RATE, sine


def test_magnitude_scaling_gives_half_the_sine_amplitude() -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512, scaling=SpectrumScaling.MAGNITUDE), SAMPLE_RATE
    )

    magnitude: Spectrogram = stft.forward(3.0 * sine(1000.0, 8000)).magnitude()

    np.testing.assert_allclose(magnitude.values[32, 5:-5], 1.5, rtol=1e-6)


@pytest.mark.parametrize(
    ("scaling", "scipy_scaling"),
    [
        (SpectrumScaling.MAGNITUDE, "magnitude"),
        (SpectrumScaling.POWER_SPECTRAL_DENSITY, "psd"),
    ],
)
@pytest.mark.parametrize(
    ("phase_reference", "phase_shift"),
    [(PhaseReference.FRAME_START, None), (PhaseReference.FRAME_CENTER, 0)],
)
def test_scaling_and_phase_reference_match_scipy(
    noise: Float64Array,
    scaling: SpectrumScaling,
    scipy_scaling: str,
    phase_reference: PhaseReference,
    phase_shift: int | None,
) -> None:
    parameters: STFTParameters = STFTParameters(
        400, 100, 600, scaling=scaling, phase_reference=phase_reference
    )
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(parameters, SAMPLE_RATE)
    reference: ShortTimeFFT[np.float64, np.float64] = ShortTimeFFT(
        stft.window,
        100,
        SAMPLE_RATE,
        mfft=600,
        phase_shift=phase_shift,
        scale_to="magnitude" if scipy_scaling == "magnitude" else "psd",
    )
    indices: range = stft.frame_indices(4000)

    expected: Complex128Array = reference.stft(noise, p0=indices.start, p1=indices.stop)

    np.testing.assert_allclose(stft.forward(noise).values, expected, atol=1e-12)


@pytest.mark.parametrize("scaling", list(SpectrumScaling))
@pytest.mark.parametrize("phase_reference", list(PhaseReference))
def test_round_trip_with_every_scaling_and_phase_reference(
    noise: Float64Array, scaling: SpectrumScaling, phase_reference: PhaseReference
) -> None:
    parameters: STFTParameters = STFTParameters(
        512, 128, 1024, scaling=scaling, phase_reference=phase_reference
    )
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(parameters, SAMPLE_RATE)

    np.testing.assert_allclose(stft.inverse(stft.forward(noise), 4000), noise, atol=1e-9)


def test_frame_center_phase_of_a_sine_does_not_depend_on_the_frame_length() -> None:
    audio: Float64Array = np.cos(2 * np.pi * 1000.0 * np.arange(8000) / SAMPLE_RATE)
    phases: list[float] = []
    for frame_length in (256, 512, 1024):
        stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
            STFTParameters(
                frame_length, 128, frame_length, phase_reference=PhaseReference.FRAME_CENTER
            ),
            SAMPLE_RATE,
        )
        spectrum: ComplexSpectrogram = stft.forward(audio)
        frame: int = int(np.argmin(np.abs(spectrum.times - 0.25)))
        bin_index: int = int(np.argmin(np.abs(spectrum.frequencies - 1000.0)))
        phases.append(float(np.angle(spectrum.values[bin_index, frame])))

    np.testing.assert_allclose(phases, phases[0], atol=1e-6)


def test_magnitude_scaling_rejects_a_window_summing_to_zero() -> None:
    window: WindowConfig = WindowConfig.from_window(CustomWindow((1.0, -1.0, 1.0, -1.0)))
    parameters: STFTParameters = STFTParameters(4, 1, 4, window, scaling=SpectrumScaling.MAGNITUDE)

    with pytest.raises(InvalidParameterError, match="window sum"):
        ShortTimeFourierTransform(parameters, SAMPLE_RATE)


def test_raise_policy_rejects_uncovered_samples(noise: Float64Array) -> None:
    parameters: STFTParameters = STFTParameters(
        512,
        128,
        512,
        padding=SignalPadding.NONE,
        uncovered_sample_policy=UncoveredSamplePolicy.RAISE,
    )
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(parameters, SAMPLE_RATE)
    spectrum: ComplexSpectrogram = stft.forward(noise)

    with pytest.raises(UncoveredSamplesError, match="covered by no frame"):
        stft.inverse(spectrum, 4000)


def test_raise_policy_accepts_a_fully_covered_signal(noise: Float64Array) -> None:
    # Rectangular frames that start on sample 0 and end on the last sample cover every sample.
    parameters: STFTParameters = STFTParameters(
        400,
        100,
        512,
        WindowConfig.from_window(TukeyWindow(0.0)),
        padding=SignalPadding.NONE,
        uncovered_sample_policy=UncoveredSamplePolicy.RAISE,
    )
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(parameters, SAMPLE_RATE)
    audio: Float64Array = noise[:, :4000]

    np.testing.assert_allclose(stft.inverse(stft.forward(audio), 4000), audio, atol=1e-9)


def test_raise_policy_is_silent_under_centered_padding(noise: Float64Array) -> None:
    parameters: STFTParameters = STFTParameters(
        512, 128, 512, uncovered_sample_policy=UncoveredSamplePolicy.RAISE
    )
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(parameters, SAMPLE_RATE)

    np.testing.assert_allclose(stft.inverse(stft.forward(noise), 4000), noise, atol=1e-9)
