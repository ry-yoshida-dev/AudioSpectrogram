import math
from dataclasses import dataclass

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
        Number of mel bands.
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

    band_count: int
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
            If `band_count` is less than 1, `minimum_frequency` is negative or
            not finite, or `maximum_frequency` is not finite or not above
            `minimum_frequency`.
        """
        if self.band_count < 1:
            raise InvalidParameterError(f"band_count must be at least 1, got {self.band_count}")
        if not (math.isfinite(self.minimum_frequency) and self.minimum_frequency >= 0):
            raise InvalidParameterError(
                f"minimum_frequency must be non-negative and finite, got {self.minimum_frequency}"
            )
        if self.maximum_frequency is not None and not (
            math.isfinite(self.maximum_frequency)
            and self.maximum_frequency > self.minimum_frequency
        ):
            raise InvalidParameterError(
                f"maximum_frequency ({self.maximum_frequency}) must be finite and above "
                + f"minimum_frequency ({self.minimum_frequency})"
            )
