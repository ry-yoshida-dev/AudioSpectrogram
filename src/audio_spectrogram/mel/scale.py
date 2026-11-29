import math
from enum import Enum

import numpy as np

from ..array_types import FloatArray

_SLANEY_LINEAR_HZ_PER_MEL: float = 200.0 / 3.0
_SLANEY_BREAK_HZ: float = 1000.0
_SLANEY_BREAK_MEL: float = _SLANEY_BREAK_HZ / _SLANEY_LINEAR_HZ_PER_MEL
_SLANEY_LOG_STEP: float = math.log(6.4) / 27.0


class MelScale(Enum):
    """
    Mapping between frequency in Hz and the mel scale.

    Attributes
    ----------
    SLANEY
        Slaney's Auditory Toolbox scale: linear below 1 kHz and logarithmic
        above it (librosa's default).
    HTK
        The HTK scale ``2595 * log10(1 + f / 700)``.
    """

    SLANEY = "slaney"
    HTK = "htk"

    def hz_to_mel(self, frequencies: FloatArray) -> FloatArray:
        """
        Convert frequencies to mels.

        Parameters
        ----------
        frequencies : FloatArray
            Non-negative frequencies in Hz.

        Returns
        -------
        FloatArray
            Mels, shaped like `frequencies`.
        """
        match self:
            case MelScale.SLANEY:
                linear: FloatArray = frequencies / _SLANEY_LINEAR_HZ_PER_MEL
                logarithmic: FloatArray = (
                    _SLANEY_BREAK_MEL
                    + np.log(np.maximum(frequencies, _SLANEY_BREAK_HZ) / _SLANEY_BREAK_HZ)
                    / _SLANEY_LOG_STEP
                )
                mels: FloatArray = np.where(frequencies >= _SLANEY_BREAK_HZ, logarithmic, linear)
            case MelScale.HTK:
                mels = 2595.0 * np.log10(1.0 + frequencies / 700.0)
        return mels

    def mel_to_hz(self, mels: FloatArray) -> FloatArray:
        """
        Convert mels to frequencies.

        Parameters
        ----------
        mels : FloatArray
            Non-negative mels.

        Returns
        -------
        FloatArray
            Frequencies in Hz, shaped like `mels`.
        """
        match self:
            case MelScale.SLANEY:
                linear_frequencies: FloatArray = mels * _SLANEY_LINEAR_HZ_PER_MEL
                logarithmic_frequencies: FloatArray = _SLANEY_BREAK_HZ * np.exp(
                    _SLANEY_LOG_STEP * (np.maximum(mels, _SLANEY_BREAK_MEL) - _SLANEY_BREAK_MEL)
                )
                frequencies: FloatArray = np.where(
                    mels >= _SLANEY_BREAK_MEL, logarithmic_frequencies, linear_frequencies
                )
            case MelScale.HTK:
                frequencies = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
        return frequencies
