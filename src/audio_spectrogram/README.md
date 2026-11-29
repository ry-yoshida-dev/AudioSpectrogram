# audio_spectrogram

## Overview

Time-frequency representations of audio arrays. Every public symbol is re-exported from
[\_\_init\_\_.py](__init__.py).

## Components

| Component | Description |
|-----------|-------------|
| [array_types.py](array_types.py) | `FloatArray`, `ComplexArray` and `AudioArray` aliases |
| [audio_samples.py](audio_samples.py) | Validation of the audio arrays the transforms accept |
| [representations/](representations/README.md) | Result types carrying values with their frequency and time axes |
| [stft/](stft/README.md) | `ShortTimeFourierTransform`, its parameters and analysis windows |
| [decibel/](decibel/README.md) | `DecibelScale`: magnitude and power to dB |
| [mel/](mel/README.md) | Mel filterbanks and mel spectrograms |
| [mfcc/](mfcc/README.md) | `MFCCTransform`: mel-frequency cepstral coefficients |
| [griffin_lim/](griffin_lim/README.md) | `GriffinLim`: phase reconstruction from a magnitude |
| [errors/](errors/README.md) | Exceptions raised by the package |
