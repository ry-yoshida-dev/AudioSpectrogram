from enum import Enum


class WindowFunction(Enum):
    """
    Window shapes that need no parameter, as used by `StandardWindow`.

    Each value is the name `scipy.signal.get_window` knows the window by.
    """

    HANN = "hann"
    HAMMING = "hamming"
    BLACKMAN = "blackman"
    BLACKMAN_HARRIS = "blackmanharris"
    NUTTALL = "nuttall"
    FLAT_TOP = "flattop"
    BARTLETT = "bartlett"
    TRIANGULAR = "triang"
    RECTANGULAR = "boxcar"
    COSINE = "cosine"
    BOHMAN = "bohman"
    PARZEN = "parzen"
    LANCZOS = "lanczos"
