from enum import Enum


class SpectrumScaling(Enum):
    """
    Factor every STFT value is multiplied by; the inverse undoes it.

    Attributes
    ----------
    NONE
        Plain FFT of the windowed frame.
    MAGNITUDE
        Divided by the window sum, so a sinusoid of amplitude ``A`` on a bin
        peaks at ``A / 2`` (scipy ``scale_to("magnitude")``).
    POWER_SPECTRAL_DENSITY
        Divided by ``sqrt(sample_rate * sum(window ** 2))``, so squared
        magnitudes are a power spectral density per Hz (scipy
        ``scale_to("psd")``).
    """

    NONE = "none"
    MAGNITUDE = "magnitude"
    POWER_SPECTRAL_DENSITY = "power_spectral_density"
