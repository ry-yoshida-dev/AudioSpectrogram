# griffin_lim

## Overview

Reconstruction of a signal from an STFT magnitude by (fast) Griffin-Lim iteration, stopping
after a fixed iteration count or earlier on a convergence target or an improvement that stalls
for a chosen number of iterations.

## Components

| Component | Description |
|-----------|-------------|
| [reconstruction.py](reconstruction.py) | `GriffinLim`: iterates STFT projections toward the target magnitude |
| [parameters.py](parameters.py) | `GriffinLimParameters`: iteration count, momentum, initial phase, seed, stopping criteria and patience |
| [initial_phase.py](initial_phase.py) | `InitialPhase`: random or zero starting phase |
| [result.py](result.py) | `GriffinLimResult`: the signal and the spectral convergence per iteration |
