from enum import Enum


class UncoveredSamplePolicy(Enum):
    """
    Treatment, when inverting an STFT, of samples no frame covers with a non-zero window.

    Only ``SignalPadding.NONE`` leaves such samples, near either end of the
    signal.

    Attributes
    ----------
    ZERO
        Return zero for those samples.
    RAISE
        Raise `UncoveredSamplesError`.
    """

    ZERO = "zero"
    RAISE = "raise"
