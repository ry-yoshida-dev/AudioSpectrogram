from enum import Enum


class WindowMethod(Enum):
    """
    Kind of analysis window, as named by the ``method`` key of a window config.

    Attributes
    ----------
    STANDARD
        A shape without parameters, such as Hann or Blackman (`StandardWindow`).
    KAISER
        Kaiser window with shape parameter ``beta`` (`KaiserWindow`).
    GAUSSIAN
        Gaussian window with a standard deviation in samples (`GaussianWindow`).
    TUKEY
        Tapered cosine window with a taper fraction (`TukeyWindow`).
    CUSTOM
        Window given as explicit sample values (`CustomWindow`).
    """

    STANDARD = "Standard"
    KAISER = "Kaiser"
    GAUSSIAN = "Gaussian"
    TUKEY = "Tukey"
    CUSTOM = "Custom"
