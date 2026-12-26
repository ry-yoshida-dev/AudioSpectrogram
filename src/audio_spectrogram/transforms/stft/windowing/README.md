# windowing

## Overview

Analysis windows applied to each STFT frame: the `Window` interface, its implementations, the
vocabulary of window shapes without parameters, and `WindowConfig`, which names a window by
its method and parameters so that `STFTParameters` builds from a YAML section. Each
implementation registers its `WindowMethod` in its class statement.

## Components

| Component | Description |
|-----------|-------------|
| [window.py](window.py) | `Window`: the interface every analysis window implements |
| [windows/](windows/README.md) | Standard, Kaiser, Gaussian, Tukey and custom windows |
| [function.py](function.py) | `WindowFunction`: shapes without parameters, such as Hann or Blackman |
| [method.py](method.py) | `WindowMethod`: the kind of window a config names |
| [config.py](config.py) | `WindowConfig`: a window method and its parameters, built from a config section or a window object |
