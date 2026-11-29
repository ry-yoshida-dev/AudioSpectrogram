class InvalidSpectrogramError(ValueError):
    """
    Raised when a spectrogram does not fit the operation applied to it.

    Examples are a frequency axis that differs from the one a transform expects,
    a frame count that does not match the requested signal length, or a quantity
    (such as phase) the operation cannot process.
    """
