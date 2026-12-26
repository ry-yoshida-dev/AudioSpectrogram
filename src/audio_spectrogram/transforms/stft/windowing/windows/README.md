# windows

## Overview

Implementations of `Window`. All except `CustomWindow` offer a periodic (default) or a
symmetric form.

## Components

| Component | Description |
|-----------|-------------|
| [standard.py](standard.py) | `StandardWindow`: a shape without parameters, chosen by `WindowFunction` |
| [kaiser.py](kaiser.py) | `KaiserWindow`: Kaiser window with shape parameter `beta` |
| [gaussian.py](gaussian.py) | `GaussianWindow`: Gaussian window with a standard deviation in samples |
| [tukey.py](tukey.py) | `TukeyWindow`: tapered cosine window with a taper fraction |
| [custom.py](custom.py) | `CustomWindow`: window values given as a tuple of floats |
