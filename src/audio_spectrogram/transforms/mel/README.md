# mel

## Overview

Triangular mel filterbanks and the mel and log-mel spectrograms built on them.

## Components

| Component | Description |
|-----------|-------------|
| [filterbank/](filterbank/README.md) | `MelFilterbank`, its layout, mel scales and filter normalization |
| [parameters.py](parameters.py) | `MelSpectrogramParameters`: filterbank layout and the quantity it is applied to |
| [transform.py](transform.py) | `MelSpectrogramTransform`: mel and log-mel spectrograms of audio |
