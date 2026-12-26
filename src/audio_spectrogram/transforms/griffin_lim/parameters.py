from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ...errors import InvalidParameterError
from .initial_phase import InitialPhase


@dataclass(frozen=True)
class GriffinLimParameters:
    """
    Settings of Griffin-Lim phase reconstruction.

    Attributes
    ----------
    iteration_count : int
        Largest number of projection iterations.
    momentum : float
        Momentum of the fast Griffin-Lim update in ``[0, 1)``; ``0`` gives the
        classic algorithm, whose spectral convergence never increases.
    initial_phase : InitialPhase
        Phase estimate the iterations start from.
    random_seed : int | None
        Seed of the random initial phases under ``InitialPhase.RANDOM``, in
        ``[0, 2**32 - 1]``; ``None`` draws different phases on every call.
    target_spectral_convergence : float | None
        Stop as soon as the spectral convergence reaches this value or lower;
        ``None`` never stops for this reason.
    minimum_improvement : float | None
        Stop once `improvement_patience` consecutive iterations each lower the
        spectral convergence by less than this amount (an increase counts as
        no improvement); ``None`` never stops for this reason.
    improvement_patience : int
        Number of consecutive iterations that must fall short of
        `minimum_improvement` before stopping. With momentum the convergence
        may briefly rise, so a patience of 1 can stop too early there; a
        patience above 1 makes the rule usable with momentum.
    """

    iteration_count: int = 32
    momentum: float = 0.99
    initial_phase: InitialPhase = InitialPhase.RANDOM
    random_seed: int | None = 0
    target_spectral_convergence: float | None = None
    minimum_improvement: float | None = None
    improvement_patience: int = 1

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `iteration_count` is less than 1, `momentum` is outside
            ``[0, 1)``, a stopping threshold is negative, or
            `improvement_patience` is less than 1.
        TypeError
            If a field has the wrong type.
        ValueError
            If a number is not finite or `random_seed` is out of range.
        """
        ParameterValidator.require_integers(
            iteration_count=self.iteration_count, improvement_patience=self.improvement_patience
        )
        ParameterValidator.require_finite_numbers(momentum=self.momentum)
        ParameterValidator.require_instances(InitialPhase, initial_phase=self.initial_phase)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        for name, threshold in (
            ("target_spectral_convergence", self.target_spectral_convergence),
            ("minimum_improvement", self.minimum_improvement),
        ):
            if threshold is not None:
                ParameterValidator.require_finite_numbers(**{name: threshold})
                if threshold < 0:
                    raise InvalidParameterError(f"{name} must be non-negative, got {threshold}")
        if self.iteration_count < 1:
            raise InvalidParameterError(
                f"iteration_count must be at least 1, got {self.iteration_count}"
            )
        if not 0.0 <= self.momentum < 1.0:
            raise InvalidParameterError(f"momentum must be in [0, 1), got {self.momentum}")
        if self.improvement_patience < 1:
            raise InvalidParameterError(
                f"improvement_patience must be at least 1, got {self.improvement_patience}"
            )
