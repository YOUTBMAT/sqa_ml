"""Causality, degenerate-input and determinism tests for the aggression event filter."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import polars as pl

from src.labeling.triple_barrier import TripleBarrierLabeler, aggression_event_mask


def test_event_mask_is_causal() -> None:
    rng = np.random.default_rng(3)
    base = pd.Series(rng.uniform(-1, 1, 200))
    altered = base.copy()
    altered.iloc[120:] = 1.0
    first = aggression_event_mask(base, window=20, threshold=1.5)
    second = aggression_event_mask(altered, window=20, threshold=1.5)
    np.testing.assert_array_equal(first[:120], second[:120])


def test_event_mask_zero_std_and_nan_never_fire() -> None:
    constant = pd.Series(np.full(80, 0.3))
    assert not aggression_event_mask(constant, window=20, threshold=1.5).any()
    values = pd.Series(np.r_[np.full(40, 0.3), 1.0, np.full(39, 0.3)])
    values.iloc[10] = np.nan
    mask = aggression_event_mask(values, window=20, threshold=1.5)
    assert not mask[10:30].any()  # windows holding the NaN are not scored
    assert mask.dtype == bool and len(mask) == len(values)


def test_event_mask_flags_extreme_bar_only_after_full_window() -> None:
    values = pd.Series(np.r_[np.tile([-0.1, 0.1], 20), 0.9])
    mask = aggression_event_mask(values, window=20, threshold=1.5)
    assert mask[-1] and not mask[:19].any()


def _labelable(rows: int = 400) -> pl.DataFrame:
    rng = np.random.default_rng(11)
    close = 100.0 + np.cumsum(rng.normal(0, 0.3, rows))
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(minutes=5 * i) for i in range(rows)],
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "vol_ratio_6_24": np.full(rows, 0.5),
            "vwap_upper_1_dist": np.full(rows, 1.0),
            "vwap_lower_1_dist": np.full(rows, 1.0),
            "aggression_delta_normalized": rng.uniform(-1, 1, rows),
        }
    )


def test_event_sampling_selects_same_timestamps_on_repeat() -> None:
    kwargs = dict(
        num_bars=12, use_rolling_volatility=True, volatility_window=20,
        event_filter=True, event_zscore_window=30, event_z_threshold=1.5,
    )
    data = _labelable()
    first = TripleBarrierLabeler.get_labels(data, **kwargs)
    second = TripleBarrierLabeler.get_labels(data.reverse(), **kwargs)
    assert first.height > 0
    assert first["timestamp"].to_list() == second["timestamp"].to_list()
