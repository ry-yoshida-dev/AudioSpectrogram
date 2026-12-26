from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from ...errors import InvalidParameterError
from ..decibel import DecibelScale


@dataclass(frozen=True)
class MFCCParameters:
    """
    Settings of mel-frequency cepstral coefficients.

    Attributes
    ----------
    coefficient_count : int
        Number of coefficients kept per frame, starting from coefficient 0.
    lifter : int | None
        Sinusoidal liftering parameter ``L``: coefficient ``k`` is multiplied
        by ``1 + (L / 2) * sin(pi * (k + 1) / L)``. ``None`` applies no
        liftering.
    decibel_scale : DecibelScale
        Conversion of the mel power spectrogram to the log-mel spectrogram the
        DCT is applied to.
    is_orthonormal : bool
        ``True`` for the orthonormal DCT-II (librosa's default); ``False`` for
        the unnormalized DCT-II ``2 * sum(x[n] * cos(pi * k * (2n + 1) / 2N))``.
    """

    coefficient_count: int = 20
    lifter: int | None = None
    decibel_scale: DecibelScale = field(default_factory=DecibelScale)
    is_orthonormal: bool = True

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `coefficient_count` or `lifter` is less than 1.
        TypeError
            If a field has the wrong type.
        """
        ParameterValidator.require_integers(
            coefficient_count=self.coefficient_count, lifter=self.lifter
        )
        ParameterValidator.require_instances(DecibelScale, decibel_scale=self.decibel_scale)
        ParameterValidator.require_booleans(is_orthonormal=self.is_orthonormal)
        if self.coefficient_count < 1:
            raise InvalidParameterError(
                f"coefficient_count must be at least 1, got {self.coefficient_count}"
            )
        if self.lifter is not None and self.lifter < 1:
            raise InvalidParameterError(f"lifter must be at least 1, got {self.lifter}")
