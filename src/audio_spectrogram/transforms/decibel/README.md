# decibel

## Overview

Conversion of magnitude and power spectrograms to decibels, with a reference level, a floor
and an optional dynamic range limit, each relative to a maximum taken globally or per channel.
`Spectrogram.to_decibels` picks the factor (20 for magnitude, 10 for power) from the
spectrogram's quantity.

## Components

| Component | Description |
|-----------|-------------|
| [scale.py](scale.py) | `DecibelScale`: reference, floor and `top_db` of the conversion |
| [reference.py](reference.py) | `DecibelReference`: a fixed reference value or the spectrogram's maximum |
| [maximum_scope.py](maximum_scope.py) | `MaximumScope`: maximum over the whole spectrogram or per channel |
