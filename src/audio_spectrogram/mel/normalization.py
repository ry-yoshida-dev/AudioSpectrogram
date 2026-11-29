from enum import Enum


class MelNormalization(Enum):
    """
    Scaling of each triangular mel filter.

    Attributes
    ----------
    PEAK
        Every filter peaks at 1 (librosa ``norm=None``).
    AREA
        Every filter has unit area over frequency in Hz, so wider high-frequency
        bands do not gain energy (Slaney's normalization, librosa
        ``norm="slaney"``).
    """

    PEAK = "peak"
    AREA = "area"
