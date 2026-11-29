# errors

## Overview

Exceptions raised by the package. All derive from `ValueError`.

## Components

| Component | Description |
|-----------|-------------|
| [invalid_audio.py](invalid_audio.py) | `InvalidAudioError`: audio with the wrong dtype, shape or length, or non-finite values |
| [invalid_spectrogram.py](invalid_spectrogram.py) | `InvalidSpectrogramError`: a spectrogram that does not fit the operation |
| [invalid_parameter.py](invalid_parameter.py) | `InvalidParameterError`: a parameter out of range or inconsistent with the others |
| [invalid_result.py](invalid_result.py) | `InvalidResultError`: a result object whose values are inconsistent with each other |
| [non_invertible_stft.py](non_invertible_stft.py) | `NonInvertibleSTFTError`: inverting an STFT whose window and hop leave samples uncovered |
| [uncovered_samples.py](uncovered_samples.py) | `UncoveredSamplesError`: an inverse STFT that would leave samples no frame covers |
