from dataclasses import dataclass, field

import numpy as np
from parameter_validator import ParameterValidator

from ...errors import InvalidParameterError
from .phase_reference import PhaseReference
from .signal_padding import SignalPadding
from .spectrum_scaling import SpectrumScaling
from .uncovered_sample_policy import UncoveredSamplePolicy
from .windowing import Window, WindowConfig


@dataclass(frozen=True)
class STFTParameters:
    """
    Framing and transform settings of a short-time Fourier transform.

    The defaults frame 2048 samples every 512 samples with a periodic Hann window, as
    librosa does.

    Attributes
    ----------
    frame_length : int
        Window length in samples.
    hop_length : int
        Distance in samples between the centers of consecutive frames.
    fft_size : int
        FFT length; frames are zero-padded at the end up to this length. Must
        be at least `frame_length`. The spectrum has ``fft_size // 2 + 1`` bins.
    window : WindowConfig
        Analysis window as a method and its parameters; a periodic Hann window by
        default. Build one from a window object with `WindowConfig.from_window`.
    padding : SignalPadding
        Frame placement and the values assumed outside the signal.
    scaling : SpectrumScaling
        Factor applied to every STFT value.
    phase_reference : PhaseReference
        Sample each frame's phase refers to.
    uncovered_sample_policy : UncoveredSamplePolicy
        What the inverse does with samples no frame covers.
    """

    frame_length: int = 2048
    hop_length: int = 512
    fft_size: int = 2048
    window: WindowConfig = field(default_factory=WindowConfig)
    padding: SignalPadding = SignalPadding.ZEROS
    scaling: SpectrumScaling = SpectrumScaling.NONE
    phase_reference: PhaseReference = PhaseReference.FRAME_START
    uncovered_sample_policy: UncoveredSamplePolicy = UncoveredSamplePolicy.ZERO

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `frame_length` is less than 2, `hop_length` is less than 1,
            `fft_size` is less than `frame_length`, or the window cannot be
            sampled at `frame_length` points or is all zero there.
        TypeError
            If a field has the wrong type.
        """
        ParameterValidator.require_integers(
            frame_length=self.frame_length, hop_length=self.hop_length, fft_size=self.fft_size
        )
        ParameterValidator.require_instances(WindowConfig, window=self.window)
        ParameterValidator.require_instances(SignalPadding, padding=self.padding)
        ParameterValidator.require_instances(SpectrumScaling, scaling=self.scaling)
        ParameterValidator.require_instances(PhaseReference, phase_reference=self.phase_reference)
        ParameterValidator.require_instances(
            UncoveredSamplePolicy, uncovered_sample_policy=self.uncovered_sample_policy
        )
        if self.frame_length < 2:
            raise InvalidParameterError(f"frame_length must be at least 2, got {self.frame_length}")
        if self.hop_length < 1:
            raise InvalidParameterError(f"hop_length must be at least 1, got {self.hop_length}")
        if self.fft_size < self.frame_length:
            raise InvalidParameterError(
                f"fft_size ({self.fft_size}) must be at least frame_length ({self.frame_length})"
            )
        if not np.any(self.build_window().samples(self.frame_length) != 0):
            raise InvalidParameterError(
                f"the window is all zero at frame_length {self.frame_length}"
            )

    def build_window(self) -> Window:
        """
        Build the analysis window.

        Returns
        -------
        Window
            The window `window` names.
        """
        return self.window.build_window()

    @property
    def frequency_bin_count(self) -> int:
        """
        Return the number of non-negative frequency bins.

        Returns
        -------
        int
            ``fft_size // 2 + 1``.
        """
        return self.fft_size // 2 + 1
