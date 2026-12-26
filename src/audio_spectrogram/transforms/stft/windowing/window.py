from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from array_type import Float64Array

from .method import WindowMethod


class Window(ABC):
    """
    Analysis window applied to each STFT frame.

    Each concrete subclass is a frozen dataclass of the window's parameters and names its
    method in the class statement, such as
    ``class KaiserWindow(Window, method=WindowMethod.KAISER)``, which registers it so that
    `WindowConfig` can look up the window type of a method.

    Attributes
    ----------
    method : WindowMethod
        The method this window implements.
    """

    method: ClassVar[WindowMethod]
    _types: ClassVar[dict[WindowMethod, type[Window]]] = {}

    def __init_subclass__(cls, *, method: WindowMethod) -> None:
        super().__init_subclass__()
        if method in Window._types:
            raise TypeError(f"{method.value} already has a window type")
        cls.method = method
        Window._types[method] = cls

    @staticmethod
    def type_of(method: WindowMethod) -> type[Window]:
        """
        Get the window type of a method.

        Parameters
        ----------
        method : WindowMethod
            The method.

        Returns
        -------
        type[Window]
            The registered window type.
        """
        return Window._types[method]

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
