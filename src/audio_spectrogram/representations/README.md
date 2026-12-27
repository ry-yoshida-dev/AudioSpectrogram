# representations

## Overview

Result types the transforms return. Each one carries its values together with the time axis
in seconds and, for spectrograms, the frequency axis in Hz, so downstream code never
recomputes them. A leading channel axis is kept when the input audio had one.

## Components

| Component | Description |
|-----------|-------------|
| [complex_spectrogram.py](complex_spectrogram.py) | `ComplexSpectrogram`: complex values such as an STFT, with magnitude, power and phase |
| [spectrogram.py](spectrogram.py) | `Spectrogram`: real values of one `SpectralQuantity`, with conversion to dB |
| [spectral_quantity.py](spectral_quantity.py) | `SpectralQuantity`: magnitude, power, decibel or phase |
| [cepstrogram.py](cepstrogram.py) | `Cepstrogram`: cepstral coefficients per frame, such as MFCCs |
| [axis_validator.py](axis_validator.py) | `AxisValidator`: validation of the axes against the values, and comparison of two axes |
