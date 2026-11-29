from .invalid_parameter import InvalidParameterError


class NonInvertibleSTFTError(InvalidParameterError):
    """
    Raised when inverting an STFT whose window and hop leave samples uncovered.

    The STFT is invertible only if the squared windows, shifted by the hop,
    sum to a positive value at every sample.
    """
