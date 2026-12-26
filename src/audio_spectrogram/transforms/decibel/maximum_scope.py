from enum import Enum


class MaximumScope(Enum):
    """
    Values a maximum is taken over when converting to decibels.

    Attributes
    ----------
    GLOBAL
        The whole spectrogram, across all channels (librosa's behavior).
    PER_CHANNEL
        Each channel separately: every index of the axes before the frequency
        and frame axes. For mono spectrograms this equals ``GLOBAL``.
    """

    GLOBAL = "global"
    PER_CHANNEL = "per_channel"
