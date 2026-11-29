class InvalidAudioError(ValueError):
    """
    Raised when an audio array has the wrong dtype, shape or length, or is not finite.
    """
