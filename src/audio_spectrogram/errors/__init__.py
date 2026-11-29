"""Exceptions raised by the package."""

from .invalid_audio import InvalidAudioError
from .invalid_parameter import InvalidParameterError
from .invalid_result import InvalidResultError
from .invalid_spectrogram import InvalidSpectrogramError
from .non_invertible_stft import NonInvertibleSTFTError
from .uncovered_samples import UncoveredSamplesError

__all__ = [
    "InvalidAudioError",
    "InvalidParameterError",
    "InvalidResultError",
    "InvalidSpectrogramError",
    "NonInvertibleSTFTError",
    "UncoveredSamplesError",
]
