from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ...errors import InvalidParameterError, InvalidSpectrogramError
from .maximum_scope import MaximumScope
from .reference import DecibelReference


@dataclass(frozen=True)
class DecibelScale:
    """
    Conversion of magnitudes or powers to decibels.

    All values are expressed in the unit of the converted quantity: a magnitude
    spectrogram takes amplitude values, a power spectrogram power values.

    Attributes
    ----------
    reference : DecibelReference
        Which value maps to 0 dB.
    reference_value : float
        Value that maps to 0 dB under ``DecibelReference.FIXED``.
    reference_scope : MaximumScope
        Values the maximum is taken over under ``DecibelReference.MAXIMUM``.
    minimum_value : float
        Floor applied to the values and the reference before taking the
        logarithm, so silence maps to a finite level.
    top_db : float | None
        Dynamic range below the loudest level; lower levels are raised to it.
        ``None`` keeps every level.
    top_db_scope : MaximumScope
        Values the loudest level is taken over when measuring `top_db` from it.
    """

    reference: DecibelReference = DecibelReference.FIXED
    reference_value: float = 1.0
    reference_scope: MaximumScope = MaximumScope.GLOBAL
    minimum_value: float = 1e-10
    top_db: float | None = 80.0
    top_db_scope: MaximumScope = MaximumScope.GLOBAL

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        InvalidParameterError
            If `reference_value` or `minimum_value` is not positive, or `top_db`
            is negative.
        TypeError
            If a field has the wrong type.
        ValueError
            If a number is not finite.
        """
        ParameterValidator.require_instances(DecibelReference, reference=self.reference)
        ParameterValidator.require_instances(MaximumScope, reference_scope=self.reference_scope)
        ParameterValidator.require_instances(MaximumScope, top_db_scope=self.top_db_scope)
        ParameterValidator.require_finite_numbers(
            reference_value=self.reference_value, minimum_value=self.minimum_value
        )
        if self.top_db is not None:
            ParameterValidator.require_finite_numbers(top_db=self.top_db)
        if self.reference_value <= 0:
            raise InvalidParameterError(
                f"reference_value must be positive, got {self.reference_value}"
            )
        if self.minimum_value <= 0:
            raise InvalidParameterError(f"minimum_value must be positive, got {self.minimum_value}")
        if self.top_db is not None and self.top_db < 0:
            raise InvalidParameterError(f"top_db must be non-negative, got {self.top_db}")

    def convert(self, values: Float64Array, decibels_per_decade: float) -> Float64Array:
        """
        Convert non-negative values to decibels.

        Parameters
        ----------
        values : Float64Array
            Non-negative magnitudes or powers shaped ``(..., frequencies, frames)``.
        decibels_per_decade : float
            ``20`` for magnitudes, ``10`` for powers.

        Returns
        -------
        Float64Array
            Levels in dB, shaped like `values`.

        Raises
        ------
        InvalidSpectrogramError
            If `values` is empty or contains negative values.
        """
        if values.size == 0:
            raise InvalidSpectrogramError("cannot convert an empty spectrogram to decibels")
        if np.any(values < 0):
            raise InvalidSpectrogramError("only non-negative values convert to decibels")
        match self.reference:
            case DecibelReference.FIXED:
                reference: Float64Array | float = self.reference_value
            case DecibelReference.MAXIMUM:
                reference = self._maximum(values, self.reference_scope)
        levels: Float64Array = decibels_per_decade * (
            np.log10(np.maximum(values, self.minimum_value))
            - np.log10(np.maximum(reference, self.minimum_value))
        )
        if self.top_db is not None:
            levels = np.maximum(levels, self._maximum(levels, self.top_db_scope) - self.top_db)
        return levels

    @staticmethod
    def _maximum(values: Float64Array, scope: MaximumScope) -> Float64Array:
        match scope:
            case MaximumScope.GLOBAL:
                maximum: Float64Array = np.max(values, keepdims=True)
            case MaximumScope.PER_CHANNEL:
                maximum = np.max(values, axis=(-2, -1), keepdims=True)
        return maximum
