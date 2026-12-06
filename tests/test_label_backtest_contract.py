"""Contract: the labeler and the backtester share one set of trade conventions.

Entry at the signal bar close, first future candle checked first, stop wins ambiguous
candles, gaps fill at the open, 36 x 5m = 3h expiry by timestamp, costs only in net PnL.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import polars as pl

from src.backtest.engine import VectorizedBacktester
from src.labeling.triple_barrier import TripleBarrierLabeler

ENTRY = 100  # signal bar; the first 100 bars are noise so rolling volatility is defined
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
STEP = timedelta(minutes=5)


def _bars(n: int = 200, flat_from: int = ENTRY, drop: range | None = None) -> pl.DataFrame:
    """Noisy bars, then perfectly flat bars from `flat_from` on (no barrier is ever touched)."""
    rng = np.random.default_rng(3)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    close[flat_from:] = close[flat_from - 1]
    df = pl.DataFrame(
        {
            "timestamp": [T0 + i * STEP for i in range(n)],
            "open": close, "high": close + 0.001, "low": close - 0.001, "close": close,
            "timeframe": "5m",
            "vol_ratio_6_24": 0.5, "vwap_upper_1_dist": 1.0, "vwap_lower_1_dist": 1.0,
        }
    )
    if drop is not None:
        df = df.with_row_index("_i").filter(~pl.col("_i").is_in(list(drop))).drop("_i")
    return df


def _set(df: pl.DataFrame, i: int, **cols: float) -> pl.DataFrame:
    """Overwrite OHLC values of row i."""
    return df.with_columns(
        [pl.when(pl.int_range(pl.len()) == i).then(v).otherwise(pl.col(c)).alias(c) for c, v in cols.items()]
    )


def _label_and_trade(df: pl.DataFrame, side: int = 1, fee: float = 0.0, slip: float = 0.0):
    """Label every bar, then backtest only the signal at ENTRY; return (label row, trade row or None)."""
    labels = TripleBarrierLabeler.get_labels(
        df, pt_sl=[1.5, 1.0], num_bars=36, timeframe="5m", use_rolling_volatility=True
    ).to_pandas()
    entry_ts = pd.Timestamp(df["timestamp"][ENTRY])
    label = labels[pd.to_datetime(labels["timestamp"]) == entry_ts]
    sides = np.zeros(len(df))
    sides[ENTRY] = side
    trades = VectorizedBacktester(fee_rate=fee, slippage=slip).run(df, sides, np.full(len(df), 0.9))
    return (label.iloc[0] if len(label) else None), (trades.iloc[0] if len(trades) else None)


def _entry_close(df: pl.DataFrame) -> float:
    return float(df["close"][ENTRY])


def _assert_same_outcome(label: pd.Series, trade: pd.Series) -> None:
    assert label["barrier_touched"] == trade["barrier"]
    assert pd.Timestamp(label["t1"]) == trade["exit_time"]
    assert np.isclose(label["target_return"], trade["gross_return"])


def test_horizon_is_36_bars_expiring_at_first_bar_at_or_after_3h() -> None:
    df = _bars()
    label, trade = _label_and_trade(df)
    assert trade["barrier"] == "t1"
    assert trade["exit_time"] - trade["entry_time"] == pd.Timedelta(hours=3)
    assert pd.Timestamp(df["timestamp"][ENTRY + 36]) == trade["exit_time"]
    _assert_same_outcome(label, trade)


def test_expiry_uses_timestamps_when_bars_are_missing() -> None:
    df = _bars(drop=range(ENTRY + 10, ENTRY + 20))  # 10 bars missing inside the horizon
    label, trade = _label_and_trade(df)
    assert trade["exit_time"] - trade["entry_time"] == pd.Timedelta(hours=3)
    _assert_same_outcome(label, trade)


def test_trade_unresolved_at_end_of_data_is_neither_labeled_nor_traded() -> None:
    df = _bars(n=ENTRY + 20)  # fewer than 36 future bars
    label, trade = _label_and_trade(df)
    assert label is None and trade is None


def test_entry_at_signal_close_and_first_future_candle_is_checked() -> None:
    df = _bars()
    entry = _entry_close(df)
    df = _set(df, ENTRY, high=entry * 1.01, low=entry * 0.99)  # entry bar range must be ignored
    df = _set(df, ENTRY + 1, high=entry * 1.5)  # first future candle touches TP
    label, trade = _label_and_trade(df)
    assert trade["entry_price"] == entry
    assert trade["barrier"] == "tp" and trade["exit_time"] == trade["entry_time"] + STEP
    _assert_same_outcome(label, trade)


def test_same_candle_tp_and_sl_resolves_to_stop_in_both() -> None:
    df = _bars()
    entry = _entry_close(df)
    df = _set(df, ENTRY + 3, high=entry * 1.5, low=entry * 0.5)
    for side in (1, -1):
        label, trade = _label_and_trade(df, side=side)
        assert trade["barrier"] == "sl"
        _assert_same_outcome(label, trade)


def test_gap_through_stop_fills_at_open_in_both() -> None:
    df = _bars()
    entry = _entry_close(df)
    gap_open = entry * 0.9
    df = _set(df, ENTRY + 2, open=gap_open, low=gap_open, high=gap_open, close=gap_open)
    label, trade = _label_and_trade(df)
    assert trade["barrier"] == "sl" and trade["exit_price"] == gap_open
    _assert_same_outcome(label, trade)


def test_gap_through_take_profit_fills_at_open_in_both() -> None:
    df = _bars()
    entry = _entry_close(df)
    gap_open = entry * 1.1
    df = _set(df, ENTRY + 2, open=gap_open, low=gap_open, high=gap_open, close=gap_open)
    label, trade = _label_and_trade(df)
    assert trade["barrier"] == "tp" and trade["exit_price"] == gap_open
    _assert_same_outcome(label, trade)


def test_costs_only_affect_net_pnl_not_the_shared_gross_outcome() -> None:
    df = _bars()
    entry = _entry_close(df)
    df = _set(df, ENTRY + 2, high=entry * 1.5)
    label, free = _label_and_trade(df)
    _, costly = _label_and_trade(df, fee=0.001, slip=0.0005)
    assert np.isclose(label["target_return"], free["gross_return"])
    assert np.isclose(free["gross_return"], costly["gross_return"])
    assert free["fees_paid"] == 0 and costly["fees_paid"] > 0 and costly["slippage_cost"] > 0
    assert costly["net_return"] < free["net_return"]
    pnl_free = free["equity"] - free["equity_before"]
    pnl_costly = costly["equity"] - costly["equity_before"]
    assert np.isclose(pnl_free - pnl_costly, costly["fees_paid"] + costly["slippage_cost"])


def test_backtest_horizon_follows_timeframe_like_the_labeler() -> None:
    """Labeler: 36 bars of 1h = 36h. The backtest must not fall back to the 24h default."""
    n = 400
    rng = np.random.default_rng(5)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    close[ENTRY:] = close[ENTRY - 1]
    df = pl.DataFrame(
        {
            "timestamp": [T0 + timedelta(hours=i) for i in range(n)],
            "open": close, "high": close + 0.001, "low": close - 0.001, "close": close,
            "timeframe": "1h",
        }
    )
    sides = np.zeros(n)
    sides[ENTRY] = 1
    trade = VectorizedBacktester().run(df, sides, np.full(n, 0.9)).iloc[0]
    assert trade["exit_time"] - trade["entry_time"] == pd.Timedelta(hours=36)
