import numpy as np
import pytest

from audio_spectrogram import FloatArray, ShortTimeFourierTransform, STFTParameters

SAMPLE_RATE: float = 16000.0


def sine(frequency: float, sample_count: int, sample_rate: float = SAMPLE_RATE) -> FloatArray:
    """Return a unit-amplitude sine of `frequency` Hz."""
    times: FloatArray = np.arange(sample_count, dtype=np.float64) / sample_rate
    wave: FloatArray = np.sin(2.0 * np.pi * frequency * times)
    return wave


@pytest.fixture
def noise() -> FloatArray:
    """Return two channels of reproducible white noise."""
    samples: FloatArray = np.random.default_rng(0).standard_normal((2, 4000))
    return samples


@pytest.fixture
def stft() -> ShortTimeFourierTransform:
    """Return a 512-point Hann STFT with hop 128 at 16 kHz."""
    return ShortTimeFourierTransform(STFTParameters(512, 128, 512), SAMPLE_RATE)
