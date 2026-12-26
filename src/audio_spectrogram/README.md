# audio_spectrogram

## Overview

Time-frequency representations of audio arrays. Every public symbol is re-exported from
[\_\_init\_\_.py](__init__.py).

## Components

| Component | Description |
|-----------|-------------|
| [transforms/](transforms/README.md) | STFT, decibel conversion, mel spectrograms, MFCCs and Griffin-Lim |
| [config/](config/README.md) | YAML presets of every transform's settings at their defaults |
| [representations/](representations/README.md) | Result types carrying values with their frequency and time axes |
| [errors/](errors/README.md) | Exceptions raised by the package |
