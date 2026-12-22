import numpy as np
import pytest

from audio_spectrogram import Float64Array, ShortTimeFourierTransform, STFTParameters

SAMPLE_RATE: float = 16000.0


def sine(frequency: float, sample_count: int, sample_rate: float = SAMPLE_RATE) -> Float64Array:
    """Return a unit-amplitude sine of `frequency` Hz."""
    times: Float64Array = np.arange(sample_count, dtype=np.float64) / sample_rate
    wave: Float64Array = np.sin(2.0 * np.pi * frequency * times)
    return wave


@pytest.fixture
def noise() -> Float64Array:
    """Return two channels of reproducible white noise."""
    samples: Float64Array = np.random.default_rng(0).standard_normal((2, 4000))
    return samples


@pytest.fixture
def stft() -> ShortTimeFourierTransform:
    """Return a 512-point Hann STFT with hop 128 at 16 kHz."""
    return ShortTimeFourierTransform(STFTParameters(512, 128, 512), SAMPLE_RATE)
