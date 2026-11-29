from .invalid_parameter import InvalidParameterError


class UncoveredSamplesError(InvalidParameterError):
    """
    Raised when an inverse STFT would leave samples that no frame covers.

    Raised only under `UncoveredSamplePolicy.RAISE`, for samples near the ends
    of a signal framed without padding.
    """
