# tests

## Overview

Pytest suite. Results are checked against closed-form values (sine peaks, hand-written DCT
basis, filter areas), against `scipy.signal.ShortTimeFFT`, and against librosa, a dev-only
dependency.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](conftest.py) | Sine and noise signals and a default STFT fixture |
| [test_stft.py](test_stft.py) | Sine peak bins, axes, round trips, short clips, unpadded framing, agreement with `ShortTimeFFT` and parameter validation |
| [test_windows.py](test_windows.py) | Window shapes against scipy, periodic and symmetric forms, custom windows, window configs by method and validation |
| [test_stft_options.py](test_stft_options.py) | Spectrum scaling, phase reference and the uncovered-sample policy |
| [test_audio_validation.py](test_audio_validation.py) | Rejection of audio with an invalid dtype, shape, length or values |
| [test_representations.py](test_representations.py) | Magnitude, power and phase, and axis validation of the result types |
| [test_decibel.py](test_decibel.py) | dB conversion, references, `top_db`, global and per-channel maxima, and agreement with librosa |
| [test_mel.py](test_mel.py) | Mel scales, filterbank properties and validation, arbitrary frequency axes, mel spectrograms and agreement with librosa |
| [test_mfcc.py](test_mfcc.py) | MFCC shape, hand-computed orthonormal and unnormalized DCTs, liftering and agreement with librosa |
| [test_griffin_lim.py](test_griffin_lim.py) | Decreasing spectral convergence, stopping criteria, patience, phase estimates, and input and result validation |
| [test_config_presets.py](test_config_presets.py) | Every preset holds its settings' defaults and builds a working pipeline; window method sections, defaults and unknown keys |
| [test_parameter_types.py](test_parameter_types.py) | Rejection of settings and arguments of the wrong type, and the seed range |
