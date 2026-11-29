from enum import Enum


class SpectralQuantity(Enum):
    """
    Physical quantity the values of a real-valued spectrogram hold.

    Attributes
    ----------
    MAGNITUDE
        Absolute value of the complex spectrum (amplitude).
    POWER
        Squared magnitude.
    DECIBEL
        Logarithmic level of a magnitude or power spectrogram.
    PHASE
        Angle of the complex spectrum in radians, in ``(-pi, pi]``.
    """

    MAGNITUDE = "magnitude"
    POWER = "power"
    DECIBEL = "decibel"
    PHASE = "phase"
