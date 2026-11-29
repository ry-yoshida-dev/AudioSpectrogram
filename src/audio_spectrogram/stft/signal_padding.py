from enum import Enum


class SignalPadding(Enum):
    """
    Placement of the frames and the values assumed outside the signal.

    Under every mode except ``NONE``, frame ``p`` is centered on sample
    ``p * hop_length`` and frames continue past both ends for as long as their
    non-zero window overlaps the signal, so every sample is covered equally,
    the inverse reconstructs the whole signal, and even a signal shorter than
    one frame yields frames.

    Attributes
    ----------
    NONE
        No padding: frame ``p`` starts on sample ``p * hop_length``, and only
        frames that lie entirely inside the signal are kept, so the signal
        must be at least one frame long. Samples near either end that no
        frame covers with a non-zero window cannot be reconstructed; see
        `UncoveredSamplePolicy`.
    ZEROS
        Centered frames, zeros outside the signal.
    EDGE
        Centered frames, the first or last sample repeated outside the signal.
    REFLECT
        Centered frames, the signal mirrored on its first or last sample
        without repeating it (even symmetry).
    ODD_REFLECT
        Centered frames, the mirrored signal additionally negated about the
        first or last sample (odd symmetry), which keeps the slope continuous.
    """

    NONE = "none"
    ZEROS = "zeros"
    EDGE = "edge"
    REFLECT = "reflect"
    ODD_REFLECT = "odd_reflect"

    @property
    def is_centered(self) -> bool:
        """
        Return whether frames are centered on multiples of the hop.

        Returns
        -------
        bool
            ``False`` for ``NONE``, ``True`` for every padded mode.
        """
        match self:
            case SignalPadding.NONE:
                return False
            case (
                SignalPadding.ZEROS
                | SignalPadding.EDGE
                | SignalPadding.REFLECT
                | SignalPadding.ODD_REFLECT
            ):
                return True
