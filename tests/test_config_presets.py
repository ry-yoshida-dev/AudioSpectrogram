from importlib.resources import files
from importlib.resources.abc import Traversable

import numpy as np
import pytest
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from audio_spectrogram import (
    DecibelScale,
    Float64Array,
    GriffinLim,
    GriffinLimParameters,
    KaiserWindow,
    MelSpectrogramParameters,
    MelSpectrogramTransform,
    MFCCParameters,
    MFCCTransform,
    ShortTimeFourierTransform,
    STFTParameters,
    WindowConfig,
)

from .conftest import SAMPLE_RATE

_CONFIG: Traversable = files("audio_spectrogram") / "config"
_DEFAULTS: dict[str, object] = {
    "stft": STFTParameters(),
    "decibel": DecibelScale(),
    "mel": MelSpectrogramParameters(),
    "mfcc": MFCCParameters(),
    "griffin_lim": GriffinLimParameters(),
}


def _handler(name: str) -> DictConfigHandler:
    cfg = OmegaConf.create({name: OmegaConf.create((_CONFIG / f"{name}.yaml").read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def test_there_is_one_preset_per_transform() -> None:
    presets: list[str] = sorted(
        entry.name.removesuffix(".yaml")
        for entry in _CONFIG.iterdir()
        if entry.name.endswith(".yaml")
    )

    assert presets == sorted(_DEFAULTS)


@pytest.mark.parametrize(("name", "defaults"), list(_DEFAULTS.items()))
def test_every_preset_holds_the_defaults(name: str, defaults: object) -> None:
    assert _handler(name).build_dataclass(type(defaults), name) == defaults


def test_presets_build_a_working_pipeline(noise: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        _handler("stft").build_dataclass(STFTParameters, "stft"), SAMPLE_RATE
    )
    mel: MelSpectrogramTransform = MelSpectrogramTransform.from_parameters(
        stft, _handler("mel").build_dataclass(MelSpectrogramParameters, "mel")
    )
    mfcc: MFCCTransform = MFCCTransform(
        mel, _handler("mfcc").build_dataclass(MFCCParameters, "mfcc")
    )
    griffin_lim: GriffinLim = GriffinLim(
        stft, _handler("griffin_lim").build_dataclass(GriffinLimParameters, "griffin_lim")
    )

    log_mel_levels: Float64Array = mel.compute_log(
        noise, _handler("decibel").build_dataclass(DecibelScale, "decibel")
    ).values
    coefficients: Float64Array = mfcc.compute(noise).values
    estimate: Float64Array = griffin_lim.reconstruct(stft.forward(noise).magnitude(), 4000).audio

    assert log_mel_levels.shape[-2] == 128
    assert coefficients.shape[-2] == 20
    assert estimate.shape == noise.shape


def test_window_section_names_a_method_and_its_parameters() -> None:
    cfg = OmegaConf.create(
        {
            "stft": {
                "frame_length": 512,
                "hop_length": 128,
                "fft_size": 1024,
                "window": {"method": "Kaiser", "parameters": {"beta": 8.6, "is_periodic": False}},
            }
        }
    )

    parameters: STFTParameters = DictConfigHandler(cfg).build_dataclass(STFTParameters, "stft")

    assert parameters == STFTParameters(
        512, 128, 1024, WindowConfig.from_window(KaiserWindow(8.6, is_periodic=False))
    )
    np.testing.assert_allclose(
        ShortTimeFourierTransform(parameters, SAMPLE_RATE).window,
        KaiserWindow(8.6, is_periodic=False).samples(512),
    )


def test_missing_sections_take_the_defaults() -> None:
    cfg = OmegaConf.create({"stft": {"hop_length": 256}})

    parameters: STFTParameters = DictConfigHandler(cfg).build_dataclass(STFTParameters, "stft")

    assert parameters == STFTParameters(hop_length=256)
    assert (
        DictConfigHandler(cfg).build_dataclass(
            MelSpectrogramParameters, "mel", is_empty_allowed=True
        )
        == MelSpectrogramParameters()
    )


def test_unknown_keys_are_rejected() -> None:
    cfg = OmegaConf.create({"stft": {"window_length": 512}})

    with pytest.raises(ValueError, match="window_length"):
        DictConfigHandler(cfg).build_dataclass(STFTParameters, "stft")
