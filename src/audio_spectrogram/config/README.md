# config

## Overview

YAML presets holding every parameter at its default, one per transform in
[transforms/](../transforms/README.md), named after the transform's folder. Each preset
builds the transform's settings dataclass through DictConfigHandler or DataclassInitializer;
copy one into an application config to change it. The STFT window is written as a `method`
(`Standard`, `Kaiser`, `Gaussian`, `Tukey` or `Custom`) and the `parameters` of that
window. Sample rates and audio are data, not configuration, so they are passed to the
transforms in code.

## Components

| Component | Description |
|-----------|-------------|
| [stft.yaml](stft.yaml) | `STFTParameters`: 2048-sample frames every 512 samples with a periodic Hann window |
| [decibel.yaml](decibel.yaml) | `DecibelScale`: fixed reference of 1 with an 80 dB dynamic range |
| [mel.yaml](mel.yaml) | `MelSpectrogramParameters`: 128 Slaney bands of unit area over the power spectrogram |
| [mfcc.yaml](mfcc.yaml) | `MFCCParameters`: 20 orthonormal DCT-II coefficients without liftering |
| [griffin_lim.yaml](griffin_lim.yaml) | `GriffinLimParameters`: 32 fast Griffin-Lim iterations from seeded random phases |

## Examples

```yaml
stft:
  frame_length: 400
  hop_length: 160
  fft_size: 512
  window:
    method: Kaiser
    parameters: {beta: 8.0}
mel:
  filterbank: {band_count: 64}
```

```python
handler = DictConfigHandler(cfg)
stft = ShortTimeFourierTransform(handler.build_dataclass(STFTParameters, "stft"), 16000.0)
mel = MelSpectrogramTransform.from_parameters(
    stft, handler.build_dataclass(MelSpectrogramParameters, "mel")
)
```
