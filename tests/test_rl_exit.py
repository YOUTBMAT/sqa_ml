"""Regression tests for the exit environment and pure triple-barrier backtest."""

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from src.backtest.engine import VectorizedBacktester
from src.rl.exit_env import TradeExitEnv


def _bars() -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    count = 20
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(count)],
            "timeframe": ["1h"] * count,
            "open": [100.0 + i for i in range(count)],
            "high": [101.0 + i for i in range(count)],
            "low": [99.0 + i for i in range(count)],
            "close": [100.0 + i for i in range(count)],
            "regime": [1 + (i % 2) for i in range(count)],
            "taker_buy_ratio": [0.5] * count,
            "taker_sell_ratio": [0.5] * count,
            "aggression_delta_normalized": [0.0] * count,
        }
    )


def test_exit_env_observation_and_close_fee() -> None:
    env = TradeExitEnv(
        [
            {
                "pnl_pct": 0.0,
                "regime": 0,
                "taker_buy_ratio": 0.5,
                "taker_sell_ratio": 0.5,
                "aggression_delta_normalized": 0.0,
            },
            {
                "pnl_pct": 0.01,
                "regime": 1,
                "taker_buy_ratio": 0.6,
                "taker_sell_ratio": 0.4,
                "aggression_delta_normalized": 0.2,
            },
        ]
    )
    observation, _ = env.reset()
    assert observation.shape == (6,)
    _, reward, terminated, _, info = env.step(1)
    assert terminated
    assert reward == -0.0005
    assert info["reason"] == "agent_close"


def test_backtest_uses_triple_barrier_exit_without_ppo() -> None:
    bars = _bars().with_columns(pl.lit(0).alias("regime"))
    trades = VectorizedBacktester().run(
        bars,
        np.array([0.0] * 5 + [1.0] + [0.0] * 14),
        np.array([np.nan] * 5 + [0.8] + [np.nan] * 14),
    )
    assert len(trades) == 1
    assert trades.iloc[0]["barrier"] in {"tp", "sl", "t1"}
    assert trades.attrs["equity_curve"].iloc[-1] == pytest.approx(
        trades.iloc[-1]["equity"]
    )
