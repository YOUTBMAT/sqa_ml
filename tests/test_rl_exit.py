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


def _rows(pnls: list[float]) -> list[dict[str, float]]:
    return [
        {
            "pnl_pct": pnl,
            "regime": 0,
            "taker_buy_ratio": 0.5,
            "taker_sell_ratio": 0.5,
            "aggression_delta_normalized": 0.0,
        }
        for pnl in pnls
    ]


def test_episode_reward_telescopes_to_final_pnl_minus_fee() -> None:
    """Holding then closing must not double count PnL already rewarded."""
    env = TradeExitEnv(_rows([0.0, 0.01, 0.03, 0.02]), max_bars=10)
    env.reset()
    total = env.step(0)[1] + env.step(0)[1]
    total += env.step(1)[1]
    assert total == pytest.approx(0.03 - env.fee_rate)


def test_stop_loss_and_time_limit_terminate() -> None:
    env = TradeExitEnv(_rows([0.0, -0.05, -0.06]), stop_loss_pct=0.02)
    env.reset()
    _, reward, terminated, _, info = env.step(0)
    assert terminated and info["reason"] == "stop_loss"
    assert reward == pytest.approx(-0.05 - env.fee_rate)

    env = TradeExitEnv(_rows([0.0, 0.001, 0.002]), max_bars=1)
    env.reset()
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["reason"] == "time_limit"


def test_step_after_termination_and_invalid_action_raise() -> None:
    env = TradeExitEnv(_rows([0.0, 0.01]))
    env.reset()
    with pytest.raises(ValueError):
        env.step(2)
    env.step(1)
    with pytest.raises(RuntimeError):
        env.step(0)


@pytest.mark.parametrize(
    "kwargs",
    [{"fee_rate": -0.1}, {"max_bars": 0}, {"stop_loss_pct": 0.0}],
)
def test_env_rejects_invalid_params(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        TradeExitEnv(_rows([0.0, 0.01]), **kwargs)


def test_env_rejects_bad_market_data() -> None:
    with pytest.raises(ValueError):
        TradeExitEnv([])
    with pytest.raises(ValueError):
        TradeExitEnv([{"pnl_pct": 0.0}])
    bad = _rows([0.0, float("nan")])
    with pytest.raises(ValueError):
        TradeExitEnv(bad)


def test_observations_stay_inside_observation_space() -> None:
    env = TradeExitEnv(_rows([0.0, 0.01, 0.02, 0.03]), max_bars=10)
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(0)
    assert env.observation_space.contains(obs)


def _feature_frame(count: int) -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(minutes=5 * i) for i in range(count)],
            "close": [100.0 + (i % 7) for i in range(count)],
            "regime": [float(i % 3) for i in range(count)],
            "taker_buy_ratio": [0.5] * count,
            "taker_sell_ratio": [0.5] * count,
            "aggression_delta_normalized": [0.1] * count,
            "primary_signal": [1.0] * count,
        }
    )


def test_train_ppo_smoke_saves_model_and_respects_holdout(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.rl import train_ppo as module

    seen: dict[str, int] = {}
    real_build = module._build_episode

    def spy(frame: pl.DataFrame, max_bars: int) -> list[dict[str, float]]:
        seen["rows"] = len(frame)
        return real_build(frame, max_bars)

    monkeypatch.setattr(module, "_load_historical_frame", lambda *_: _feature_frame(100))
    monkeypatch.setattr(module, "_build_episode", spy)
    out = module.train_ppo(total_timesteps=64, max_bars=4, output_path=tmp_path / "ppo.zip")
    assert out.exists()
    assert seen["rows"] < 100


def test_train_ppo_validates_inputs(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.rl import train_ppo as module

    with pytest.raises(ValueError):
        module.train_ppo(total_timesteps=10)
    with pytest.raises(ValueError):
        module.train_ppo(total_timesteps=64, holdout_fraction=1.0)
    monkeypatch.setattr(module, "_load_historical_frame", lambda *_: _feature_frame(3))
    with pytest.raises(ValueError):
        module.train_ppo(total_timesteps=64, max_bars=8, output_path=tmp_path / "x.zip")


def test_smoke_script_runs() -> None:
    import runpy

    runpy.run_path("scripts/smoke_test_exit_env.py", run_name="__main__")
