# stft

## Overview

Short-time Fourier transform of audio and its least-squares inverse, with a configurable
window, padding, scaling, phase reference and handling of uncovered samples. Framing, FFTs
and overlap-add run on all frames at once, and under centered padding results equal
`scipy.signal.ShortTimeFFT` over the same frames.

## Components

| Component | Description |
|-----------|-------------|
| [transform.py](transform.py) | `ShortTimeFourierTransform`: forward and inverse STFT at a sample rate |
| [parameters.py](parameters.py) | `STFTParameters`: frame length, hop, FFT size and the options below |
| [window.py](window.py) | `Window`: the interface every analysis window implements |
| [windows/](windows/README.md) | Standard, Kaiser, Gaussian, Tukey and custom windows |
| [window_function.py](window_function.py) | `WindowFunction`: shapes without parameters, such as Hann or Blackman |
| [signal_padding.py](signal_padding.py) | `SignalPadding`: frames inside the signal only, or centered with zero, edge, reflect or odd-reflect padding |
| [spectrum_scaling.py](spectrum_scaling.py) | `SpectrumScaling`: plain FFT, magnitude-calibrated or power spectral density |
| [phase_reference.py](phase_reference.py) | `PhaseReference`: phase relative to the frame start or the frame center |
| [uncovered_sample_policy.py](uncovered_sample_policy.py) | `UncoveredSamplePolicy`: zero or raise for samples no frame covers |
