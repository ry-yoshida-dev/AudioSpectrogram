import numpy as np
from array_type import Complex128Array, Float64Array
from parameter_validator import ParameterValidator

from ...errors import InvalidSpectrogramError, NonInvertibleSTFTError
from ...representations import ComplexSpectrogram, SpectralQuantity, Spectrogram
from ...representations.axis_validator import AxisValidator
from ..stft import ShortTimeFourierTransform
from .initial_phase import InitialPhase
from .parameters import GriffinLimParameters
from .result import GriffinLimResult


class GriffinLim:
    """
    Signal reconstruction from an STFT magnitude by Griffin-Lim iteration.

    Each iteration combines the target magnitude with the current phase,
    inverts the STFT, and takes the phase of the result's STFT. With non-zero
    momentum, the fast Griffin-Lim update (Perraudin et al., 2013) extrapolates
    the phase from the previous iteration.

    Parameters
    ----------
    stft : ShortTimeFourierTransform
        Transform the magnitude spectrogram was computed with.
    parameters : GriffinLimParameters
        Iteration count, momentum and initial phase.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    """

    def __init__(self, stft: ShortTimeFourierTransform, parameters: GriffinLimParameters) -> None:
        ParameterValidator.require_instances(ShortTimeFourierTransform, stft=stft)
        ParameterValidator.require_instances(GriffinLimParameters, parameters=parameters)
        self._stft: ShortTimeFourierTransform = stft
        self._parameters: GriffinLimParameters = parameters

    @property
    def parameters(self) -> GriffinLimParameters:
        """
        Return the Griffin-Lim settings.

        Returns
        -------
        GriffinLimParameters
            The settings given at construction.
        """
        return self._parameters

    def reconstruct(
        self,
        magnitude: Spectrogram,
        sample_count: int,
        phase_estimate: Spectrogram | None = None,
    ) -> GriffinLimResult:
        """
        Reconstruct a signal whose STFT magnitude approximates `magnitude`.

        Iterates up to `GriffinLimParameters.iteration_count` times, stopping
        early when a configured stopping criterion is met.

        Parameters
        ----------
        magnitude : Spectrogram
            Target STFT magnitude shaped ``(..., frequencies, frames)`` with the
            STFT's frequencies and the frame count of `sample_count`.
        sample_count : int
            Samples per channel of the signal to reconstruct.
        phase_estimate : Spectrogram | None
            Phase in radians to start from, with the same shape and axes as
            `magnitude`, such as the result of an earlier reconstruction.
            ``None`` starts from `GriffinLimParameters.initial_phase`.

        Returns
        -------
        GriffinLimResult
            The signal and the spectral convergence of every iteration run.

        Raises
        ------
        NonInvertibleSTFTError
            If the STFT's window and hop leave samples uncovered.
        InvalidParameterError
            If `sample_count` is less than the STFT's minimum sample count.
        InvalidSpectrogramError
            If the spectrogram is not a magnitude, does not match the STFT's
            frequencies or the frame count of `sample_count`, contains negative
            values, or is all zero, or the phase estimate is not a phase
            spectrogram matching it.
        UncoveredSamplesError
            If the STFT leaves samples uncovered under
            `UncoveredSamplePolicy.RAISE`.
        """
        if not self._stft.is_invertible:
            raise NonInvertibleSTFTError("Griffin-Lim needs an invertible STFT")
        if magnitude.quantity is not SpectralQuantity.MAGNITUDE:
            raise InvalidSpectrogramError(
                f"Griffin-Lim needs a magnitude spectrogram, got {magnitude.quantity.name}"
            )
        self._stft.validate_frequencies(magnitude.frequencies)
        self._stft.validate_frame_count(magnitude.values.shape[-1], sample_count)
        if np.any(magnitude.values < 0):
            raise InvalidSpectrogramError("magnitudes must be non-negative")
        target_norm: float = float(np.linalg.norm(magnitude.values))
        if target_norm == 0.0:
            raise InvalidSpectrogramError("the magnitude spectrogram is all zero")
        if phase_estimate is not None:
            self._validate_phase_estimate(phase_estimate, magnitude)

        parameters: GriffinLimParameters = self._parameters
        momentum_weight: float = parameters.momentum / (1.0 + parameters.momentum)
        phase_factors: Complex128Array = (
            self._initial_phase_factors(magnitude.values.shape)
            if phase_estimate is None
            else np.exp(1j * phase_estimate.values).astype(np.complex128)
        )
        previous: Complex128Array = np.zeros(magnitude.values.shape, dtype=np.complex128)
        convergences: Float64Array = np.empty(parameters.iteration_count, dtype=np.float64)
        audio: Float64Array = np.zeros(0)
        iteration_run_count: int = 0
        for iteration in range(parameters.iteration_count):
            audio = self._stft.inverse(
                ComplexSpectrogram(
                    magnitude.values * phase_factors, magnitude.frequencies, magnitude.times
                ),
                sample_count,
            )
            rebuilt: Complex128Array = self._stft.forward(audio).values
            convergence: float = (
                float(np.linalg.norm(np.abs(rebuilt) - magnitude.values)) / target_norm
            )
            convergences[iteration] = convergence
            iteration_run_count = iteration + 1
            if self._is_finished(convergences[:iteration_run_count]):
                break
            extrapolated: Complex128Array = rebuilt - momentum_weight * previous
            phase_factors = extrapolated / np.maximum(
                np.abs(extrapolated), np.finfo(np.float64).tiny
            )
            previous = rebuilt
        return GriffinLimResult(audio, convergences[:iteration_run_count].copy())

    def _is_finished(self, convergences: Float64Array) -> bool:
        target: float | None = self._parameters.target_spectral_convergence
        if target is not None and convergences[-1] <= target:
            return True
        minimum_improvement: float | None = self._parameters.minimum_improvement
        patience: int = self._parameters.improvement_patience
        if minimum_improvement is None or convergences.size <= patience:
            return False
        recent_improvements: Float64Array = -np.diff(convergences[-(patience + 1) :])
        return bool(np.all(recent_improvements < minimum_improvement))

    @staticmethod
    def _validate_phase_estimate(phase_estimate: Spectrogram, magnitude: Spectrogram) -> None:
        if phase_estimate.quantity is not SpectralQuantity.PHASE:
            raise InvalidSpectrogramError(
                f"phase_estimate must be a phase spectrogram, got {phase_estimate.quantity.name}"
            )
        if (
            phase_estimate.values.shape != magnitude.values.shape
            or not AxisValidator.is_same(phase_estimate.frequencies, magnitude.frequencies)
            or not AxisValidator.is_same(phase_estimate.times, magnitude.times)
        ):
            raise InvalidSpectrogramError(
                "phase_estimate must have the shape and axes of the magnitude spectrogram"
            )

    def _initial_phase_factors(self, shape: tuple[int, ...]) -> Complex128Array:
        match self._parameters.initial_phase:
            case InitialPhase.RANDOM:
                generator: np.random.Generator = np.random.default_rng(self._parameters.random_seed)
                angles: Float64Array = generator.uniform(0.0, 2.0 * np.pi, size=shape)
                factors: Complex128Array = np.exp(1j * angles)
            case InitialPhase.ZERO:
                factors = np.ones(shape, dtype=np.complex128)
        return factors
