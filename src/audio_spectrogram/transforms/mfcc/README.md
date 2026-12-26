# mfcc

## Overview

Mel-frequency cepstral coefficients: the orthonormal or unnormalized DCT-II of a log-mel
spectrogram, with optional sinusoidal liftering.

## Components

| Component | Description |
|-----------|-------------|
| [parameters.py](parameters.py) | `MFCCParameters`: coefficient count, liftering, decibel conversion and DCT normalization |
| [transform.py](transform.py) | `MFCCTransform`: MFCCs from audio or from a log-mel spectrogram |
