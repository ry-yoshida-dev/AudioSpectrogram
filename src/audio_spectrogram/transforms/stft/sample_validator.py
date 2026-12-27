import numpy as np
from array_type import Float64Array, FloatArray

from ...errors import InvalidAudioError


class AudioSampleValidator:
    """
    Validation of the audio arrays the transforms accept.
    """

    @staticmethod
    def validate(audio: FloatArray, minimum_sample_count: int) -> Float64Array:
        """
        Validate ``audio`` and return it as float64 with samples along the last axis.

        Parameters
        ----------
        audio : FloatArray
            Floating-point samples shaped ``(samples,)`` or ``(channels, samples)``.
        minimum_sample_count : int
            Fewest samples per channel the caller can process.

        Returns
        -------
        Float64Array
            ``audio`` as float64, with the same shape.

        Raises
        ------
        InvalidAudioError
            If ``audio`` is not a floating-point array, is not 1-D or 2-D, has no
            channels, has fewer than ``minimum_sample_count`` samples, or contains
            NaN or infinity.
        """
        if audio.dtype.kind != "f":
            raise InvalidAudioError(f"audio must have a floating-point dtype, got {audio.dtype}")
        if audio.ndim not in (1, 2):
            raise InvalidAudioError(
                f"audio must be shaped (samples,) or (channels, samples), got shape {audio.shape}"
            )
        if audio.ndim == 2 and audio.shape[0] == 0:
            raise InvalidAudioError("audio must have at least one channel")
        if audio.shape[-1] < minimum_sample_count:
            raise InvalidAudioError(
                f"audio must have at least {minimum_sample_count} samples, got {audio.shape[-1]}"
            )
        samples: Float64Array = audio.astype(np.float64, copy=False)
        if not np.isfinite(samples).all():
            raise InvalidAudioError("audio must contain only finite values")
        return samples
