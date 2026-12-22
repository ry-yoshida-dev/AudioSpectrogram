import numpy as np
import pytest
from numpy.typing import NDArray

from audio_spectrogram import (
    Float64Array,
    InvalidAudioError,
    ShortTimeFourierTransform,
    SignalPadding,
    STFTParameters,
)

from .conftest import SAMPLE_RATE


@pytest.mark.parametrize(
    "audio",
    [
        pytest.param(np.zeros((1, 2, 4000)), id="three dimensions"),
        pytest.param(np.zeros(()), id="scalar"),
        pytest.param(np.zeros((0, 4000)), id="no channels"),
        pytest.param(np.zeros(0), id="no samples"),
        pytest.param(np.full(4000, np.nan), id="nan"),
        pytest.param(np.full((2, 4000), np.inf), id="infinity"),
    ],
)
def test_forward_rejects_invalid_audio(
    stft: ShortTimeFourierTransform, audio: Float64Array
) -> None:
    with pytest.raises(InvalidAudioError):
        stft.forward(audio)


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.complex128, np.bool_])
def test_forward_rejects_non_float_dtypes(
    stft: ShortTimeFourierTransform, dtype: type[np.generic]
) -> None:
    audio: NDArray[np.generic] = np.zeros(4000, dtype=dtype)

    with pytest.raises(InvalidAudioError, match="floating-point"):
        stft.forward(audio)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_unpadded_framing_rejects_audio_shorter_than_a_frame() -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512, padding=SignalPadding.NONE), SAMPLE_RATE
    )

    with pytest.raises(InvalidAudioError, match="at least 512 samples"):
        stft.forward(np.zeros(511))
