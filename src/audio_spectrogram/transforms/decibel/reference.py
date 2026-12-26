from enum import Enum


class DecibelReference(Enum):
    """
    Value that maps to 0 dB.

    Attributes
    ----------
    FIXED
        The fixed `DecibelScale.reference_value`.
    MAXIMUM
        The largest value, taken over `DecibelScale.reference_scope` (the whole
        spectrogram or each channel), so every level is at most 0 dB.
    """

    FIXED = "fixed"
    MAXIMUM = "maximum"
