"""Analysis windows applied to each STFT frame and the config that names one."""

from .config import WindowConfig
from .function import WindowFunction
from .method import WindowMethod
from .window import Window
from .windows import CustomWindow, GaussianWindow, KaiserWindow, StandardWindow, TukeyWindow

__all__ = [
    "CustomWindow",
    "GaussianWindow",
    "KaiserWindow",
    "StandardWindow",
    "TukeyWindow",
    "Window",
    "WindowConfig",
    "WindowFunction",
    "WindowMethod",
]
