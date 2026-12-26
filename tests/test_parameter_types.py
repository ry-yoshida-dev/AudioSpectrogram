from collections.abc import Callable
from typing import cast

import pytest

from audio_spectrogram import (
    DecibelReference,
    DecibelScale,
    GaussianWindow,
    GriffinLim,
    GriffinLimParameters,
    InitialPhase,
    KaiserWindow,
    MelFilterbank,
    MelFilterbankParameters,
    MelScale,
    MFCCParameters,
    ShortTimeFourierTransform,
    SignalPadding,
    StandardWindow,
    STFTParameters,
    TukeyWindow,
    WindowFunction,
)

from .conftest import SAMPLE_RATE


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: STFTParameters(cast(int, 512.0), 128, 512), id="float frame_length"),
        pytest.param(lambda: STFTParameters(512, cast(int, True), 512), id="bool hop_length"),
        pytest.param(
            lambda: STFTParameters(512, 128, 512, padding=cast(SignalPadding, "zeros")),
            id="padding by value",
        ),
        pytest.param(
            lambda: ShortTimeFourierTransform(STFTParameters(512, 128, 512), cast(float, "16000")),
            id="string sample_rate",
        ),
        pytest.param(
            lambda: StandardWindow(cast(WindowFunction, "hann")), id="window function by value"
        ),
        pytest.param(lambda: StandardWindow(is_periodic=cast(bool, 1)), id="integer is_periodic"),
        pytest.param(lambda: KaiserWindow(cast(float, "8")), id="string beta"),
        pytest.param(lambda: GaussianWindow(cast(float, None)), id="missing standard_deviation"),
        pytest.param(lambda: TukeyWindow(cast(float, True)), id="bool taper_fraction"),
        pytest.param(lambda: MelFilterbankParameters(cast(int, 40.0)), id="float band_count"),
        pytest.param(
            lambda: MelFilterbankParameters(40, scale=cast(MelScale, "htk")), id="scale by value"
        ),
        pytest.param(
            lambda: MelFilterbank.build(MelFilterbankParameters(40), SAMPLE_RATE, cast(int, 512.0)),
            id="float fft_size",
        ),
        pytest.param(lambda: MFCCParameters(lifter=cast(int, 22.0)), id="float lifter"),
        pytest.param(
            lambda: MFCCParameters(is_orthonormal=cast(bool, "yes")), id="string is_orthonormal"
        ),
        pytest.param(
            lambda: DecibelScale(reference=cast(DecibelReference, "maximum")),
            id="reference by value",
        ),
        pytest.param(lambda: DecibelScale(top_db=cast(float, "80")), id="string top_db"),
        pytest.param(
            lambda: GriffinLimParameters(iteration_count=cast(int, 32.0)),
            id="float iteration_count",
        ),
        pytest.param(
            lambda: GriffinLimParameters(initial_phase=cast(InitialPhase, "zero")),
            id="initial phase by value",
        ),
        pytest.param(
            lambda: GriffinLim(
                ShortTimeFourierTransform(STFTParameters(512, 128, 512), SAMPLE_RATE),
                cast(GriffinLimParameters, MFCCParameters()),
            ),
            id="foreign parameters",
        ),
    ],
)
def test_settings_reject_values_of_the_wrong_type(build: Callable[[], object]) -> None:
    with pytest.raises(TypeError):
        build()


def test_griffin_lim_rejects_a_seed_out_of_range() -> None:
    with pytest.raises(ValueError, match="random_seed"):
        GriffinLimParameters(random_seed=-1)


def test_griffin_lim_accepts_an_unset_seed() -> None:
    assert GriffinLimParameters(random_seed=None).random_seed is None
