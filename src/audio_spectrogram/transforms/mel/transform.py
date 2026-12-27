from typing import Self

from array_type import Float64Array, FloatArray
from parameter_validator import ParameterValidator

from ...errors import InvalidParameterError
from ...representations import ComplexSpectrogram, SpectralQuantity, Spectrogram
from ...representations.axis_validator import AxisValidator
from ..decibel import DecibelScale
from ..stft import ShortTimeFourierTransform
from .filterbank import MelFilterbank
from .parameters import MelSpectrogramParameters


class MelSpectrogramTransform:
    """
    Mel spectrogram and log-mel spectrogram of audio.

    Computes the STFT, takes its magnitude or power, and applies a mel
    filterbank. `from_parameters` builds the filterbank for the STFT; the
    constructor accepts any filterbank whose input frequencies are the STFT's.

    Parameters
    ----------
    stft : ShortTimeFourierTransform
        Transform that produces the linear-frequency spectrogram.
    filterbank : MelFilterbank
        Filters whose input frequencies equal the STFT's frequencies.
    quantity : SpectralQuantity
        ``MAGNITUDE`` or ``POWER``: what the filters are applied to.

    Raises
    ------
    InvalidParameterError
        If `quantity` is neither magnitude nor power, or the filterbank's
        input frequencies differ from the STFT's.
    TypeError
        If an argument has the wrong type.
    """

    def __init__(
        self,
        stft: ShortTimeFourierTransform,
        filterbank: MelFilterbank,
        quantity: SpectralQuantity = SpectralQuantity.POWER,
    ) -> None:
        ParameterValidator.require_instances(ShortTimeFourierTransform, stft=stft)
        ParameterValidator.require_instances(MelFilterbank, filterbank=filterbank)
        ParameterValidator.require_instances(SpectralQuantity, quantity=quantity)
        match quantity:
            case SpectralQuantity.MAGNITUDE | SpectralQuantity.POWER:
                pass
            case SpectralQuantity.DECIBEL | SpectralQuantity.PHASE:
                raise InvalidParameterError(
                    f"quantity must be MAGNITUDE or POWER, got {quantity.name}"
                )
        self._stft: ShortTimeFourierTransform = stft
        self._quantity: SpectralQuantity = quantity
        frequencies: Float64Array = stft.frequencies
        if not AxisValidator.is_same(filterbank.input_frequencies, frequencies):
            raise InvalidParameterError(
                "the filterbank's input frequencies differ from the STFT's "
                + f"{frequencies.size} frequencies"
            )
        self._filterbank: MelFilterbank = filterbank

    @classmethod
    def from_parameters(
        cls, stft: ShortTimeFourierTransform, parameters: MelSpectrogramParameters
    ) -> Self:
        """
        Create the transform with a filterbank built for the STFT.

        Parameters
        ----------
        stft : ShortTimeFourierTransform
            Transform that produces the linear-frequency spectrogram.
        parameters : MelSpectrogramParameters
            Layout of the mel filters and the quantity they are applied to.

        Returns
        -------
        Self
            The transform.

        Raises
        ------
        TypeError
            If `parameters` is not `MelSpectrogramParameters`.
        InvalidParameterError
            If the filterbank cannot be built for the STFT's sample rate and FFT
            size.
        """
        ParameterValidator.require_instances(MelSpectrogramParameters, parameters=parameters)
        filterbank: MelFilterbank = MelFilterbank.build(
            parameters.filterbank, stft.sample_rate, stft.parameters.fft_size
        )
        return cls(stft, filterbank, parameters.quantity)

    @property
    def stft(self) -> ShortTimeFourierTransform:
        """
        Return the STFT the mel spectrogram is computed from.

        Returns
        -------
        ShortTimeFourierTransform
            The transform given at construction.
        """
        return self._stft

    @property
    def filterbank(self) -> MelFilterbank:
        """
        Return the mel filterbank.

        Returns
        -------
        MelFilterbank
            Filters over the STFT's frequencies.
        """
        return self._filterbank

    @property
    def quantity(self) -> SpectralQuantity:
        """
        Return what the filters are applied to.

        Returns
        -------
        SpectralQuantity
            ``MAGNITUDE`` or ``POWER``.
        """
        return self._quantity

    def compute(self, audio: FloatArray) -> Spectrogram:
        """
        Compute the mel spectrogram.

        Parameters
        ----------
        audio : FloatArray
            Floating-point samples shaped ``(samples,)`` or ``(channels, samples)``.

        Returns
        -------
        Spectrogram
            Mel band values of the configured quantity, shaped
            ``(..., bands, frames)``, with the band centers as frequencies.

        Raises
        ------
        InvalidAudioError
            If the audio is not a finite floating-point array of a valid shape
            and length.
        """
        spectrum: ComplexSpectrogram = self._stft.forward(audio)
        match self._quantity:
            case SpectralQuantity.MAGNITUDE:
                linear: Spectrogram = spectrum.magnitude()
            case SpectralQuantity.POWER:
                linear = spectrum.power()
            case SpectralQuantity.DECIBEL | SpectralQuantity.PHASE:
                raise AssertionError(f"unreachable: quantity {self._quantity.name}")
        return self._filterbank.apply(linear)

    def compute_log(self, audio: FloatArray, scale: DecibelScale) -> Spectrogram:
        """
        Compute the log-mel spectrogram in decibels.

        Parameters
        ----------
        audio : FloatArray
            Floating-point samples shaped ``(samples,)`` or ``(channels, samples)``.
        scale : DecibelScale
            Reference, floor and dynamic range of the conversion.

        Returns
        -------
        Spectrogram
            Mel band levels in dB, shaped ``(..., bands, frames)``.

        Raises
        ------
        InvalidAudioError
            If the audio is not a finite floating-point array of a valid shape
            and length.
        """
        return self.compute(audio).to_decibels(scale)
