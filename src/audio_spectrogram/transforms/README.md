# transforms

## Overview

The processing classes of the package, one folder per transform. Each transform is driven by
a frozen settings dataclass that builds from a Hydra YAML section through DictConfigHandler
or DataclassInitializer, with a preset of its defaults in [config/](../config/README.md), and
returns a result type from [representations/](../representations/README.md).

## Components

| Component | Description |
|-----------|-------------|
| [stft/](stft/README.md) | `ShortTimeFourierTransform`, its parameters and analysis windows |
| [decibel/](decibel/README.md) | `DecibelScale`: magnitude and power to dB |
| [mel/](mel/README.md) | Mel filterbanks and mel spectrograms |
| [mfcc/](mfcc/README.md) | `MFCCTransform`: mel-frequency cepstral coefficients |
| [griffin_lim/](griffin_lim/README.md) | `GriffinLim`: phase reconstruction from a magnitude |
