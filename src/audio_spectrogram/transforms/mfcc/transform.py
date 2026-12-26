import numpy as np
from array_type import Float64Array, FloatArray
from parameter_validator import ParameterValidator
from scipy.fft import dct

from ...errors import InvalidParameterError, InvalidSpectrogramError
from ...representations import Cepstrogram, SpectralQuantity, Spectrogram
from ..mel import MelSpectrogramTransform
from .parameters import MFCCParameters


class MFCCTransform:
    """
    Mel-frequency cepstral coefficients of audio.

    The coefficients are the DCT-II (orthonormal by default) of the log-mel spectrogram
    along its band axis, truncated to `MFCCParameters.coefficient_count` and
    optionally liftered.

    Parameters
    ----------
    mel_transform : MelSpectrogramTransform
        Transform that produces the mel power spectrogram; its quantity must
        be ``POWER``.
    parameters : MFCCParameters
        Coefficient count, liftering and decibel conversion.

    Raises
    ------
    InvalidParameterError
        If the mel transform's quantity is not power, or `coefficient_count`
        exceeds the mel band count.
    TypeError
        If an argument has the wrong type.
    """

    def __init__(self, mel_transform: MelSpectrogramTransform, parameters: MFCCParameters) -> None:
        ParameterValidator.require_instances(MelSpectrogramTransform, mel_transform=mel_transform)
        ParameterValidator.require_instances(MFCCParameters, parameters=parameters)
        if mel_transform.quantity is not SpectralQuantity.POWER:
            raise InvalidParameterError(
                "MFCCs need a mel transform of POWER, " + f"got {mel_transform.quantity.name}"
            )
        band_count: int = mel_transform.filterbank.band_count
        if parameters.coefficient_count > band_count:
            raise InvalidParameterError(
                f"coefficient_count ({parameters.coefficient_count}) must not exceed "
                + f"the mel band count ({band_count})"
            )
        self._mel_transform: MelSpectrogramTransform = mel_transform
        self._parameters: MFCCParameters = parameters

    @property
    def parameters(self) -> MFCCParameters:
        """
        Return the MFCC settings.

        Returns
        -------
        MFCCParameters
            The settings given at construction.
        """
        return self._parameters

    @property
    def lifter_weights(self) -> Float64Array:
        """
        Return the factor each coefficient is multiplied by.

        Returns
        -------
        Float64Array
            `coefficient_count` weights; all ones without liftering.
        """
        coefficient_indices: Float64Array = np.arange(
            self._parameters.coefficient_count, dtype=np.float64
        )
        lifter: int | None = self._parameters.lifter
        if lifter is None:
            return np.ones_like(coefficient_indices)
        weights: Float64Array = 1.0 + (lifter / 2.0) * np.sin(
            np.pi * (coefficient_indices + 1.0) / lifter
        )
        return weights

    def compute(self, audio: FloatArray) -> Cepstrogram:
        """
        Compute the MFCCs of audio.

        Parameters
        ----------
        audio : FloatArray
            Floating-point samples shaped ``(samples,)`` or ``(channels, samples)``.

        Returns
        -------
        Cepstrogram
            Coefficients shaped ``(..., coefficients, frames)``.

        Raises
        ------
        InvalidAudioError
            If the audio is not a finite floating-point array of a valid shape
            and length.
        """
        log_mel: Spectrogram = self._mel_transform.compute_log(
            audio, self._parameters.decibel_scale
        )
        return self.from_log_mel(log_mel)

    def from_log_mel(self, log_mel: Spectrogram) -> Cepstrogram:
        """
        Compute MFCCs from a log-mel spectrogram.

        Parameters
        ----------
        log_mel : Spectrogram
            Mel band levels in dB, shaped ``(..., bands, frames)``.

        Returns
        -------
        Cepstrogram
            Coefficients shaped ``(..., coefficients, frames)``.

        Raises
        ------
        InvalidSpectrogramError
            If the spectrogram is not in decibels or has fewer bands than
            `coefficient_count`.
        """
        if log_mel.quantity is not SpectralQuantity.DECIBEL:
            raise InvalidSpectrogramError(
                f"MFCCs need a log-mel spectrogram in decibels, got {log_mel.quantity.name}"
            )
        coefficient_count: int = self._parameters.coefficient_count
        if log_mel.values.shape[-2] < coefficient_count:
            raise InvalidSpectrogramError(
                f"{coefficient_count} coefficients need at least as many mel bands, "
                + f"got {log_mel.values.shape[-2]}"
            )
        coefficients: Float64Array = np.asarray(
            dct(
                log_mel.values,
                type=2,
                axis=-2,
                norm="ortho" if self._parameters.is_orthonormal else "backward",
            ),
            dtype=np.float64,
        )[..., :coefficient_count, :]
        liftered: Float64Array = coefficients * self.lifter_weights[:, np.newaxis]
        return Cepstrogram(liftered, log_mel.times)
