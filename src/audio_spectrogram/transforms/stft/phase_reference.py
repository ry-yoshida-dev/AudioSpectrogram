from enum import Enum


class PhaseReference(Enum):
    """
    Sample the phase of each frame's FFT refers to.

    Attributes
    ----------
    FRAME_START
        The first window sample, as in librosa and ``torch.stft``.
    FRAME_CENTER
        The window center (sample ``frame_length // 2``), where the frame's
        time stamp lies, as in scipy's default ``phase_shift=0``. A steady
        sinusoid then keeps the same phase whatever the frame length.
    """

    FRAME_START = "frame_start"
    FRAME_CENTER = "frame_center"
