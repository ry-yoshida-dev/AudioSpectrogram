from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from ...errors import InvalidParameterError
from ...representations import SpectralQuantity
from .filterbank import MelFilterbankParameters


@dataclass(frozen=True)
class MelSpectrogramParameters:
    """
    Settings of a mel spectrogram computed from an STFT.

    Attributes
    ----------
    filterbank : MelFilterbankParameters
        Layout of the mel filters, built for the STFT's sample rate and FFT size.
    quantity : SpectralQuantity
        ``MAGNITUDE`` or ``POWER``: what the filters are applied to.
    """

    filterbank: MelFilterbankParameters = field(default_factory=MelFilterbankParameters)
    quantity: SpectralQuantity = SpectralQuantity.POWER

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        TypeError
            If a field has the wrong type.
        InvalidParameterError
            If `quantity` is neither magnitude nor power.
        """
        ParameterValidator.require_instances(MelFilterbankParameters, filterbank=self.filterbank)
        ParameterValidator.require_instances(SpectralQuantity, quantity=self.quantity)
        match self.quantity:
            case SpectralQuantity.MAGNITUDE | SpectralQuantity.POWER:
                pass
            case SpectralQuantity.DECIBEL | SpectralQuantity.PHASE:
                raise InvalidParameterError(
                    f"quantity must be MAGNITUDE or POWER, got {self.quantity.name}"
                )
