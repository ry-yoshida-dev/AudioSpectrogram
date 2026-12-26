# windowing

## Overview

Analysis windows applied to each STFT frame: the `Window` interface, its implementations and
the vocabulary of window shapes without parameters.

## Components

| Component | Description |
|-----------|-------------|
| [window.py](window.py) | `Window`: the interface every analysis window implements |
| [windows/](windows/README.md) | Standard, Kaiser, Gaussian, Tukey and custom windows |
| [function.py](function.py) | `WindowFunction`: shapes without parameters, such as Hann or Blackman |
