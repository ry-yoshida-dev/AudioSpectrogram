from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....errors import InvalidParameterError
from .normalization import MelNormalization
from .scale import MelScale


@dataclass(frozen=True)
class MelFilterbankParameters:
    """
    Layout of a bank of triangular mel filters.

    Attributes
    ----------
    band_count : int
        Number of mel bands; 128 by default, as in librosa.
    minimum_frequency : float
        Lower edge of the lowest filter in Hz.
    maximum_frequency : float | None
        Upper edge of the highest filter in Hz; ``None`` means the Nyquist
        frequency under `MelFilterbank.build`, or the highest input frequency
        under `MelFilterbank.from_frequencies`.
    scale : MelScale
        Mel scale the band edges are evenly spaced on.
    normalization : MelNormalization
        Scaling of each filter.
    is_empty_band_allowed : bool
        Whether a band too narrow to contain any input frequency is kept as an
        all-zero filter instead of being rejected.
    """

    band_count: int = 128
    minimum_frequency: float = 0.0
    maximum_frequency: float | None = None
    scale: MelScale = MelScale.SLANEY
    normalization: MelNormalization = MelNormalization.AREA
    is_empty_band_allowed: bool = False

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `band_count` is less than 1, `minimum_frequency` is negative, or
            `maximum_frequency` is not above `minimum_frequency`.
        TypeError
            If a field has the wrong type.
        ValueError
            If a frequency is not finite.
        """
        ParameterValidator.require_integers(band_count=self.band_count)
        ParameterValidator.require_finite_numbers(minimum_frequency=self.minimum_frequency)
        if self.maximum_frequency is not None:
            ParameterValidator.require_finite_numbers(maximum_frequency=self.maximum_frequency)
        ParameterValidator.require_instances(MelScale, scale=self.scale)
        ParameterValidator.require_instances(MelNormalization, normalization=self.normalization)
        ParameterValidator.require_booleans(is_empty_band_allowed=self.is_empty_band_allowed)
        if self.band_count < 1:
            raise InvalidParameterError(f"band_count must be at least 1, got {self.band_count}")
        if self.minimum_frequency < 0:
            raise InvalidParameterError(
                f"minimum_frequency must be non-negative, got {self.minimum_frequency}"
            )
        if self.maximum_frequency is not None and self.maximum_frequency <= self.minimum_frequency:
            raise InvalidParameterError(
                f"maximum_frequency ({self.maximum_frequency}) must be above "
                + f"minimum_frequency ({self.minimum_frequency})"
            )
