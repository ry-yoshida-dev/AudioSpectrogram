"""Time-frequency representations of audio: STFT, mel spectrogram, MFCC and Griffin-Lim."""

from array_type import Complex128Array, Float64Array

from .array_types import AudioArray
from .decibel import DecibelReference, DecibelScale, MaximumScope
from .errors import (
    InvalidAudioError,
    InvalidParameterError,
    InvalidResultError,
    InvalidSpectrogramError,
    NonInvertibleSTFTError,
    UncoveredSamplesError,
)
from .griffin_lim import GriffinLim, GriffinLimParameters, GriffinLimResult, InitialPhase
from .mel import (
    MelFilterbank,
    MelFilterbankParameters,
    MelNormalization,
    MelScale,
    MelSpectrogramTransform,
)
from .mfcc import MFCCParameters, MFCCTransform
from .representations import Cepstrogram, ComplexSpectrogram, SpectralQuantity, Spectrogram
from .stft import (
    CustomWindow,
    GaussianWindow,
    KaiserWindow,
    PhaseReference,
    ShortTimeFourierTransform,
    SignalPadding,
    SpectrumScaling,
    StandardWindow,
    STFTParameters,
    TukeyWindow,
    UncoveredSamplePolicy,
    Window,
    WindowFunction,
)

__all__ = [
    "AudioArray",
    "Cepstrogram",
    "Complex128Array",
    "ComplexSpectrogram",
    "CustomWindow",
    "DecibelReference",
    "DecibelScale",
    "Float64Array",
    "GaussianWindow",
    "GriffinLim",
    "GriffinLimParameters",
    "GriffinLimResult",
    "InitialPhase",
    "InvalidAudioError",
    "InvalidParameterError",
    "InvalidResultError",
    "InvalidSpectrogramError",
    "KaiserWindow",
    "MFCCParameters",
    "MFCCTransform",
    "MaximumScope",
    "MelFilterbank",
    "MelFilterbankParameters",
    "MelNormalization",
    "MelScale",
    "MelSpectrogramTransform",
    "NonInvertibleSTFTError",
    "PhaseReference",
    "STFTParameters",
    "ShortTimeFourierTransform",
    "SignalPadding",
    "SpectralQuantity",
    "Spectrogram",
    "SpectrumScaling",
    "StandardWindow",
    "TukeyWindow",
    "UncoveredSamplePolicy",
    "UncoveredSamplesError",
    "Window",
    "WindowFunction",
]
