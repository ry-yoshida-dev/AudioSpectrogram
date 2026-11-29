# mel

## Overview

Triangular mel filterbanks and the mel and log-mel spectrograms built on them.

## Components

| Component | Description |
|-----------|-------------|
| [scale.py](scale.py) | `MelScale`: Slaney or HTK conversion between Hz and mels |
| [normalization.py](normalization.py) | `MelNormalization`: unit peak or unit area per filter |
| [filterbank_parameters.py](filterbank_parameters.py) | `MelFilterbankParameters`: band count, frequency range, scale and normalization |
| [filterbank.py](filterbank.py) | `MelFilterbank`: filter weights for the bins of an FFT or any frequency axis, applied to a spectrogram |
| [transform.py](transform.py) | `MelSpectrogramTransform`: mel and log-mel spectrograms of audio |
