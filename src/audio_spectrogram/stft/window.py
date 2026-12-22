from abc import ABC, abstractmethod

from array_type import Float64Array


class Window(ABC):
    """
    Analysis window applied to each STFT frame.
    """

    @abstractmethod
    def samples(self, length: int) -> Float64Array:
        """
        Return the window sampled at ``length`` points.

        Parameters
        ----------
        length : int
            Number of samples, the STFT frame length.

        Returns
        -------
        Float64Array
            Real window values, ``length`` samples long.

        Raises
        ------
        InvalidParameterError
            If the window cannot be sampled at ``length`` points.
        """
