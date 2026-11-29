# AudioSpectrogram

## Overview

AudioSpectrogram (`audio_spectrogram`) computes time-frequency representations of audio held
in numpy arrays shaped `(samples,)` or `(channels, samples)`, at an explicit sample rate:

| Representation | Entry point | Result |
|----------------|-------------|--------|
| STFT and inverse STFT | `ShortTimeFourierTransform` | `ComplexSpectrogram` |
| Magnitude, power, phase | `ComplexSpectrogram.magnitude` / `power` / `phase` | `Spectrogram` |
| Decibels | `Spectrogram.to_decibels` with `DecibelScale` | `Spectrogram` |
| Mel and log-mel spectrogram | `MelSpectrogramTransform`, `MelFilterbank` | `Spectrogram` |
| MFCC | `MFCCTransform` | `Cepstrogram` |
| Phase reconstruction | `GriffinLim` | `GriffinLimResult` |

Every result carries its frequency axis in Hz and its time axis (frame centers) in seconds
next to the values. The STFT takes standard, Kaiser, Gaussian, Tukey or custom windows
(periodic or symmetric), centered or unpadded framing, magnitude or PSD scaling, and a phase
reference at the frame start or center. Mel filterbanks use the Slaney or HTK scale with
unit-peak or unit-area filters over FFT bins or any frequency axis. Griffin-Lim stops after
a fixed number of iterations or earlier on a convergence target. The package depends only on
numpy and scipy, and does no file I/O, resampling or filtering.

## Installation

```bash
pip install .
```

## Usage

```python
import numpy as np

from audio_spectrogram import (
    DecibelReference,
    DecibelScale,
    GriffinLim,
    GriffinLimParameters,
    KaiserWindow,
    MaximumScope,
    MelFilterbankParameters,
    MelSpectrogramTransform,
    MFCCParameters,
    MFCCTransform,
    ShortTimeFourierTransform,
    STFTParameters,
)

sample_rate = 16000.0
audio = np.random.default_rng(0).standard_normal((2, 16000))

stft = ShortTimeFourierTransform(
    STFTParameters(frame_length=512, hop_length=128, fft_size=512), sample_rate
)
spectrum = stft.forward(audio)
levels = spectrum.power().to_decibels(
    DecibelScale(
        reference=DecibelReference.MAXIMUM,
        reference_scope=MaximumScope.PER_CHANNEL,
        top_db=80.0,
    )
)
print(levels.values.shape, levels.frequencies[:3], levels.times[:3])

reconstructed = stft.inverse(spectrum, sample_count=audio.shape[-1])

kaiser = ShortTimeFourierTransform(
    STFTParameters(frame_length=400, hop_length=160, fft_size=512, window=KaiserWindow(8.0)),
    sample_rate,
)
mel = MelSpectrogramTransform.from_parameters(kaiser, MelFilterbankParameters(band_count=64))
log_mel = mel.compute_log(audio, DecibelScale())

mfcc = MFCCTransform(mel, MFCCParameters(coefficient_count=13, lifter=22)).compute(audio)

estimate = GriffinLim(
    stft, GriffinLimParameters(iteration_count=100, target_spectral_convergence=0.05)
).reconstruct(spectrum.magnitude(), sample_count=audio.shape[-1])
print(estimate.iteration_count, estimate.final_spectral_convergence)
```
