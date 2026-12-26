from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ...errors import InvalidResultError


@dataclass(frozen=True, eq=False)
class GriffinLimResult:
    """
    Signal reconstructed by Griffin-Lim and how closely it matches the target.

    Attributes
    ----------
    audio : Float64Array
        Samples shaped ``(samples,)`` or ``(channels, samples)``, matching the
        magnitude spectrogram's leading axes.
    spectral_convergences : Float64Array
        Spectral convergence after each iteration run, which may be fewer than
        `GriffinLimParameters.iteration_count` when a stopping criterion is
        met: the Frobenius norm of the
        difference between the STFT magnitude of that iteration's signal and the
        target magnitude, divided by the norm of the target. The last entry
        belongs to `audio`.
    """

    audio: Float64Array
    spectral_convergences: Float64Array

    def __post_init__(self) -> None:
        """
        Validate the arrays.

        Raises
        ------
        InvalidResultError
            If `spectral_convergences` is not 1-D and non-empty.
        """
        if self.spectral_convergences.ndim != 1 or self.spectral_convergences.size == 0:
            raise InvalidResultError("spectral_convergences must be 1-D and non-empty")

    @property
    def iteration_count(self) -> int:
        """
        Return the number of iterations run.

        Returns
        -------
        int
            Length of `spectral_convergences`.
        """
        return int(self.spectral_convergences.size)

    @property
    def final_spectral_convergence(self) -> float:
        """
        Return the spectral convergence of `audio`.

        Returns
        -------
        float
            The last entry of `spectral_convergences`.
        """
        return float(np.asarray(self.spectral_convergences[-1]))
