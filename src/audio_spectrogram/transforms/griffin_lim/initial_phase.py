from enum import Enum


class InitialPhase(Enum):
    """
    Phase estimate Griffin-Lim starts from.

    Attributes
    ----------
    RANDOM
        Phases drawn uniformly from ``[0, 2 * pi)``, seeded for reproducibility.
    ZERO
        All phases zero.
    """

    RANDOM = "random"
    ZERO = "zero"
