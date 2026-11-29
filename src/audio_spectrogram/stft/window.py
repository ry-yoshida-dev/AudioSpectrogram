from abc import ABC, abstractmethod

from ..array_types import FloatArray


class Window(ABC):
    """
    Analysis window applied to each STFT frame.
    """

    @abstractmethod
    def samples(self, length: int) -> FloatArray:
        """
        Return the window sampled at ``length`` points.

        Parameters
        ----------
        length : int
            Number of samples, the STFT frame length.

        Returns
        -------
        FloatArray
            Real window values, ``length`` samples long.

        Raises
        ------
        InvalidParameterError
            If the window cannot be sampled at ``length`` points.
        """
