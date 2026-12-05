"""Train a PPO agent to manage exits using historical feature trajectories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from src.features.storage import FeatureStorage
from src.rl.exit_env import TradeExitEnv
from src.utils.logger import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_FEATURES = (
    "timestamp",
    "close",
    "regime",
    "taker_buy_ratio",
    "taker_sell_ratio",
    "aggression_delta_normalized",
)


def _load_historical_frame(symbol: str, timeframe: str) -> pl.DataFrame:
    """Load persisted features and optionally attach the primary historical signal."""
    feature_path = FeatureStorage(base_dir=str(PROJECT_ROOT / "data" / "features"))
    frame = feature_path.load_features(symbol, timeframe)
    if frame.is_empty():
        raise FileNotFoundError(
            f"Feature data not found for {symbol} ({timeframe}); generate features first."
        )
    missing = [column for column in REQUIRED_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Historical features are missing required columns: {missing}")

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "datasets"
        / f"{symbol.replace('/', '_').replace('-', '_').lower()}_{timeframe}_dataset.parquet"
    )
    if dataset_path.exists():
        labels = pl.read_parquet(dataset_path).select(["timestamp", "primary_signal"])
        frame = frame.join(labels, on="timestamp", how="left")
    if "primary_signal" not in frame.columns:
        frame = frame.with_columns(
            pl.when(pl.col("log_return") >= 0)
            .then(pl.lit(1.0))
            .otherwise(pl.lit(-1.0))
            .alias("primary_signal")
        )
    return frame.sort("timestamp")


def _build_episode(frame: pl.DataFrame, max_bars: int) -> list[dict[str, float]]:
    """Build one recent, finite historical trade trajectory for the exit agent."""
    columns = [
        "close",
        "regime",
        "taker_buy_ratio",
        "taker_sell_ratio",
        "aggression_delta_normalized",
        "primary_signal",
    ]
    clean = frame.select(columns).drop_nulls()
    if len(clean) < max_bars + 1:
        raise ValueError(
            f"At least {max_bars + 1} complete historical rows are required; found {len(clean)}."
        )

    values = clean.tail(max_bars + 1).to_dicts()
    entry_price = float(values[0]["close"])
    side = float(values[0]["primary_signal"])
    if not np.isfinite(entry_price) or entry_price <= 0 or side == 0:
        raise ValueError("The selected historical entry has an invalid price or signal.")

    episode: list[dict[str, float]] = []
    for row in values:
        pnl_pct = side * (float(row["close"]) / entry_price - 1.0)
        episode.append(
            {
                "pnl_pct": float(pnl_pct),
                "regime": float(row["regime"]),
                "taker_buy_ratio": float(row["taker_buy_ratio"]),
                "taker_sell_ratio": float(row["taker_sell_ratio"]),
                "aggression_delta_normalized": float(row["aggression_delta_normalized"]),
            }
        )
    return episode


def train_ppo(
    symbol: str = "ETH/USDT",
    timeframe: str = "5m",
    total_timesteps: int = 50_000,
    max_bars: int = 8,
    holdout_fraction: float = 0.3,
    output_path: str | Path = PROJECT_ROOT / "models" / "ppo_exit_agent.zip",
) -> Path:
    """Train PPO strictly before the reserved final holdout period."""
    if total_timesteps < 64:
        raise ValueError("total_timesteps must be at least 64 for a PPO update.")
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in [0, 1).")
    frame = _load_historical_frame(symbol, timeframe)
    if holdout_fraction > 0:
        timestamps = frame["timestamp"].sort()
        cutoff = timestamps.min() + (timestamps.max() - timestamps.min()) * (1.0 - holdout_fraction)
        training_frame = frame.filter(pl.col("timestamp") < cutoff)
    else:
        training_frame = frame
    episode = _build_episode(training_frame, max_bars)
    env = TradeExitEnv(episode, max_bars=max_bars)

    expected_shape = (6,)
    if env.observation_space.shape != expected_shape:
        raise ValueError(
            f"Unexpected observation shape {env.observation_space.shape}; expected {expected_shape}."
        )
    check_env(env, warn=True)

    model = PPO(
        "MlpPolicy",
        env,
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        learning_rate=3e-4,
        ent_coef=0.05,
        clip_range=0.3,
        seed=42,
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps, progress_bar=False)

    destination = Path(output_path)
    destination = destination if destination.is_absolute() else PROJECT_ROOT / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(destination.with_suffix("")))
    logger.success(
        f"PPO exit agent trained for {total_timesteps} timesteps and saved to {destination}."
    )
    env.close()
    return destination


def main() -> int:
    """Run the PPO training CLI with explicit error reporting."""
    parser = argparse.ArgumentParser(description="Train the SQA-ML PPO exit agent")
    parser.add_argument("--symbol", default="ETH/USDT")
    parser.add_argument("--timeframe", default="5m")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--max-bars", type=int, default=8)
    parser.add_argument("--holdout", type=float, default=0.3)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "models" / "ppo_exit_agent.zip"))
    args = parser.parse_args()

    try:
        train_ppo(
            symbol=args.symbol,
            timeframe=args.timeframe,
            total_timesteps=args.timesteps,
            max_bars=args.max_bars,
            holdout_fraction=args.holdout,
            output_path=args.output,
        )
        return 0
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as exc:
        logger.error(f"PPO training failed: {exc}")
        return 1
    except Exception as exc:
        logger.exception(f"Unexpected PPO training failure: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
