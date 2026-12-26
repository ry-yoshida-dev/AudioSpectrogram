# filterbank

## Overview

Banks of triangular filters whose edges are evenly spaced on a mel scale, built for the bins
of an FFT or for any frequency axis.

## Components

| Component | Description |
|-----------|-------------|
| [triangular.py](triangular.py) | `MelFilterbank`: filter weights for the bins of an FFT or any frequency axis, applied to a spectrogram |
| [parameters.py](parameters.py) | `MelFilterbankParameters`: band count, frequency range, scale and normalization |
| [scale.py](scale.py) | `MelScale`: Slaney or HTK conversion between Hz and mels |
| [normalization.py](normalization.py) | `MelNormalization`: unit peak or unit area per filter |
