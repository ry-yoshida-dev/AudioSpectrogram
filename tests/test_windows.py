from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from scipy.signal import get_window

from audio_spectrogram import (
    Complex128Array,
    CustomWindow,
    Float64Array,
    GaussianWindow,
    InvalidParameterError,
    KaiserWindow,
    ShortTimeFourierTransform,
    StandardWindow,
    STFTParameters,
    TukeyWindow,
    Window,
    WindowConfig,
    WindowFunction,
    WindowMethod,
)

from .conftest import SAMPLE_RATE


def test_periodic_hann_formula() -> None:
    window: Float64Array = StandardWindow(WindowFunction.HANN).samples(8)

    np.testing.assert_allclose(window, 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(8) / 8))


def test_symmetric_hann_formula() -> None:
    window: Float64Array = StandardWindow(WindowFunction.HANN, is_periodic=False).samples(8)

    np.testing.assert_allclose(window, 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(8) / 7))
    np.testing.assert_allclose(window, window[::-1])


@pytest.mark.parametrize("function", list(WindowFunction))
@pytest.mark.parametrize("is_periodic", [True, False])
def test_standard_windows_match_scipy(function: WindowFunction, is_periodic: bool) -> None:
    window: Float64Array = StandardWindow(function, is_periodic).samples(64)

    np.testing.assert_allclose(window, get_window(function.value, 64, fftbins=is_periodic))


@pytest.mark.parametrize(
    ("window", "scipy_window"),
    [
        (KaiserWindow(8.6), ("kaiser", 8.6)),
        (GaussianWindow(7.5), ("gaussian", 7.5)),
        (TukeyWindow(0.25), ("tukey", 0.25)),
    ],
)
@pytest.mark.parametrize("is_periodic", [True, False])
def test_parametrized_windows_match_scipy(
    window: KaiserWindow | GaussianWindow | TukeyWindow,
    scipy_window: tuple[str, float],
    is_periodic: bool,
) -> None:
    configured: Window = replace(window, is_periodic=is_periodic)

    samples: Float64Array = configured.samples(64)

    np.testing.assert_allclose(samples, get_window(scipy_window, 64, fftbins=is_periodic))


def test_tukey_extremes_are_rectangular_and_hann() -> None:
    np.testing.assert_allclose(TukeyWindow(0.0).samples(32), np.ones(32))
    np.testing.assert_allclose(
        TukeyWindow(1.0).samples(32), StandardWindow(WindowFunction.HANN).samples(32)
    )


@pytest.mark.parametrize(
    "window",
    [
        KaiserWindow(10.0),
        GaussianWindow(80.0),
        TukeyWindow(0.5),
        StandardWindow(WindowFunction.BLACKMAN_HARRIS, is_periodic=False),
        CustomWindow(tuple(np.sqrt(StandardWindow().samples(512)).tolist())),
    ],
)
def test_round_trip_with_any_window(window: Window, noise: Float64Array) -> None:
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(512, 128, 512, WindowConfig.from_window(window)), SAMPLE_RATE
    )

    reconstructed: Float64Array = stft.inverse(stft.forward(noise), 4000)

    np.testing.assert_allclose(reconstructed, noise, atol=1e-8)


def test_custom_window_is_used_as_given(noise: Float64Array) -> None:
    values: Float64Array = np.random.default_rng(3).uniform(0.5, 1.0, 64)
    stft: ShortTimeFourierTransform = ShortTimeFourierTransform(
        STFTParameters(64, 16, 64, WindowConfig.from_window(CustomWindow(tuple(values.tolist())))),
        SAMPLE_RATE,
    )

    np.testing.assert_array_equal(stft.window, values)
    # Frame 2 is centered on sample 32, so its window starts on sample 0.
    first: Complex128Array = stft.forward(noise[0]).values[:, 2 - stft.frame_indices(4000).start]
    np.testing.assert_allclose(first, np.fft.rfft(noise[0, :64] * values), atol=1e-12)


def test_custom_window_length_must_match_the_frame_length() -> None:
    with pytest.raises(InvalidParameterError, match="64 samples, but 128"):
        STFTParameters(128, 32, 128, WindowConfig.from_window(CustomWindow((1.0,) * 64)))


@pytest.mark.parametrize(
    ("values", "error"),
    [
        pytest.param((), InvalidParameterError, id="empty"),
        pytest.param((0.0,) * 8, InvalidParameterError, id="all zero"),
        pytest.param((1.0, float("nan")), ValueError, id="nan"),
        pytest.param((1.0, float("inf")), ValueError, id="infinite"),
        pytest.param((1.0, cast(float, "1")), TypeError, id="string"),
        pytest.param(cast(tuple[float, ...], [1.0, 1.0]), TypeError, id="list"),
    ],
)
def test_custom_window_rejects_invalid_values(
    values: tuple[float, ...], error: type[Exception]
) -> None:
    with pytest.raises(error):
        CustomWindow(values)


def test_window_all_zero_at_the_frame_length_is_rejected() -> None:
    with pytest.raises(InvalidParameterError, match="all zero"):
        STFTParameters(
            2,
            1,
            2,
            WindowConfig.from_window(StandardWindow(WindowFunction.HANN, is_periodic=False)),
        )


@pytest.mark.parametrize(
    "build",
    [
        lambda: KaiserWindow(-1.0),
        lambda: KaiserWindow(float("nan")),
        lambda: GaussianWindow(0.0),
        lambda: TukeyWindow(1.5),
        lambda: TukeyWindow(-0.1),
    ],
)
def test_parametrized_windows_reject_invalid_parameters(build: Callable[[], Window]) -> None:
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize(
    ("method", "parameters", "window"),
    [
        (WindowMethod.STANDARD, {}, StandardWindow()),
        (
            WindowMethod.STANDARD,
            {"function": "blackman", "is_periodic": False},
            StandardWindow(WindowFunction.BLACKMAN, is_periodic=False),
        ),
        (WindowMethod.KAISER, {"beta": 8.6}, KaiserWindow(8.6)),
        (WindowMethod.GAUSSIAN, {"standard_deviation": 7.5}, GaussianWindow(7.5)),
        (WindowMethod.TUKEY, {"taper_fraction": 0.25}, TukeyWindow(0.25)),
        (WindowMethod.CUSTOM, {"values": [0.5, 1.0, 0.5]}, CustomWindow((0.5, 1.0, 0.5))),
    ],
)
def test_config_builds_the_window_of_its_method(
    method: WindowMethod, parameters: dict[str, object | None], window: Window
) -> None:
    config: WindowConfig = WindowConfig(method, parameters)

    assert config.build_window() == window
    assert config == WindowConfig.from_window(window)
    assert hash(config) == hash(WindowConfig.from_window(window))


def test_default_config_is_a_periodic_hann_window() -> None:
    assert WindowConfig().build_window() == StandardWindow(WindowFunction.HANN, is_periodic=True)


@pytest.mark.parametrize(
    ("method", "parameters"),
    [
        pytest.param(WindowMethod.KAISER, {}, id="missing beta"),
        pytest.param(WindowMethod.STANDARD, {"beta": 8.6}, id="unknown parameter"),
        pytest.param(WindowMethod.TUKEY, {"taper_fraction": 2.0}, id="out of range"),
        pytest.param(WindowMethod.STANDARD, {"function": "triangle"}, id="unknown function"),
    ],
)
def test_config_rejects_invalid_parameters(
    method: WindowMethod, parameters: dict[str, object | None]
) -> None:
    with pytest.raises(ValueError):
        WindowConfig(method, parameters)


def test_config_rejects_a_method_given_by_value() -> None:
    with pytest.raises(TypeError):
        WindowConfig(cast(WindowMethod, "Kaiser"), {"beta": 8.6})


def test_every_method_has_a_registered_window() -> None:
    for method in WindowMethod:
        assert Window.type_of(method).method is method
