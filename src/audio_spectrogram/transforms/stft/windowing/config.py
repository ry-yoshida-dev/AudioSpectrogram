from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self, override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from .method import WindowMethod
from .window import Window


@dataclass(frozen=True, eq=False)
class WindowConfig:
    """
    An analysis window as written in a config section: its method and parameters.

    Builds from a section such as ``{method: Kaiser, parameters: {beta: 8.6}}`` through
    DataclassInitializer or DictConfigHandler, and from a window object with
    `from_window`. The parameters are validated on construction, and two configs are equal
    when they build equal windows.

    Attributes
    ----------
    method : WindowMethod
        The kind of window, written by value.
    parameters : dict[str, object | None]
        Fields of the method's window dataclass; missing fields take their defaults.
    """

    method: WindowMethod = WindowMethod.STANDARD
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        """
        Validate the method and its parameters.

        Raises
        ------
        TypeError
            If `method` is not a `WindowMethod`, `parameters` is not a dict, or a
            parameter has the wrong type.
        ValueError
            If a parameter is not a field of the method's window or is out of range.
        """
        ParameterValidator.require_instances(WindowMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        _ = self.build_window()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WindowConfig):
            return NotImplemented
        return self.build_window() == other.build_window()

    @override
    def __hash__(self) -> int:
        return hash(self.build_window())

    @classmethod
    def from_window(cls, window: Window) -> Self:
        """
        Create the config of a window object.

        Parameters
        ----------
        window : Window
            A concrete window, such as ``KaiserWindow(8.6)``.

        Returns
        -------
        Self
            The window's method with every field of the window as a parameter.

        Raises
        ------
        TypeError
            If `window` is not a `Window`.
        """
        ParameterValidator.require_instances(Window, window=window)
        parameters: dict[str, object | None] = dict(vars(window))
        return cls(window.method, parameters)

    def build_window(self) -> Window:
        """
        Build the window of the method.

        Returns
        -------
        Window
            The window.
        """
        return DataclassInitializer.build(Window.type_of(self.method), self.parameters)
