"""Tests for the SARIMA benchmark state update.

Copyright (c) Walmart Inc.

This source code is licensed under the Apache 2.0 license found in the LICENSE file in the root directory of this source
tree.
"""

from __future__ import annotations

import copy
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from benchmark.models import SARIMA

STEP = 60
LABELS = ["tps", "cpu"]


def _series(start: int, size: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(start, start + size)
    values = np.column_stack(
        [
            100 + 20 * np.sin(2 * np.pi * t / 120) + rng.normal(0, 2, size),
            5 + np.cos(2 * np.pi * t / 90) + rng.normal(0, 0.2, size),
        ]
    )
    return pd.DataFrame(values, index=t * STEP, columns=LABELS)


@pytest.fixture(scope="module")
def fitted() -> SARIMA:
    model = SARIMA(lagged_steps=30, forecast_steps=15, skip_current_step=True, ar_order=3, differencing=1)
    return model.fit(_series(0, 600, seed=0), epochs=20)


def _reference(model: SARIMA, new: pd.DataFrame, gap: int = 0) -> np.ndarray:
    forecasts = []
    for res, label in zip(model._res, LABELS, strict=True):
        if gap:
            res = res.append(res.forecast(gap))
        res = res.append(new[label].values)
        forecasts.append(res.forecast(model._prediction_length)[-model.forecast_steps :].reshape(1, -1, 1))
    return np.clip(np.concatenate(forecasts, axis=-1), 0.0, np.inf)


def test_overlapping_window_matches_refiltering_full_history(fitted: SARIMA) -> None:
    model = copy.deepcopy(fitted)
    window = _series(571, 30, seed=1)
    expected = _reference(model, window.iloc[-1:])

    np.testing.assert_allclose(model.predict(window), expected, rtol=1e-9)


def test_gap_is_bridged_like_forecast_filling(fitted: SARIMA) -> None:
    model = copy.deepcopy(fitted)
    gap = 50
    window = _series(600 + gap, 30, seed=2)
    expected = _reference(model, window, gap=gap)

    np.testing.assert_allclose(model.predict(window), expected, rtol=1e-3)


def test_state_does_not_grow_with_history(fitted: SARIMA) -> None:
    model = copy.deepcopy(fitted)
    for minute in range(1, 21):
        preds = model.predict(_series(570 + minute, 30, seed=minute))
        assert np.isfinite(preds).all()

    assert model._state_timestamp == 619 * STEP
    assert all(res.nobs == 1 for res in model._res)


def test_window_without_new_observations_keeps_the_forecast(fitted: SARIMA) -> None:
    model = copy.deepcopy(fitted)
    window = _series(571, 30, seed=3)
    first = model.predict(window)

    np.testing.assert_array_equal(model.predict(window.iloc[:-1]), first)


def test_saved_model_continues_from_the_updated_state(fitted: SARIMA) -> None:
    model = copy.deepcopy(fitted)
    model.predict(_series(571, 30, seed=4))
    buffer = BytesIO()
    model.save(buffer, compress=False)
    buffer.seek(0)
    loaded = SARIMA.load_model(buffer)

    window = _series(572, 30, seed=5)
    np.testing.assert_allclose(loaded.predict(window), model.predict(window), rtol=1e-12)
