"""Gymnasium environment for learning when to exit an open trade."""

from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TradeExitEnv(gym.Env[np.ndarray, int]):
    """Simulate Hold/Close decisions for one already-open trade.

    The input sequence must be ordered in time and contain the current
    unrealized PnL plus the market features used by the policy.
    """

    metadata = {"render_modes": []}

    _FEATURES = (
        "pnl_pct",
        "regime",
        "taker_buy_ratio",
        "taker_sell_ratio",
        "aggression_delta_normalized",
    )

    def __init__(
        self,
        market_data: Any,
        *,
        fee_rate: float = 0.0005,
        max_bars: int = 24,
        stop_loss_pct: float = 0.02,
    ) -> None:
        super().__init__()
        if fee_rate < 0:
            raise ValueError("fee_rate must be non-negative.")
        if max_bars < 1:
            raise ValueError("max_bars must be at least 1.")
        if stop_loss_pct <= 0:
            raise ValueError("stop_loss_pct must be positive.")

        self.fee_rate = float(fee_rate)
        self.max_bars = int(max_bars)
        self.stop_loss_pct = float(stop_loss_pct)
        self._rows = self._normalize_rows(market_data)
        if not self._rows:
            raise ValueError("market_data must contain at least one row.")

        self.observation_space = spaces.Box(
            low=np.array([-np.inf, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32),
            high=np.array(
                [np.inf, float(self.max_bars), 2.0, 1.0, 1.0, 1.0],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)
        self._index = 0
        self._previous_pnl = 0.0
        self._terminated = False

    @classmethod
    def _normalize_rows(cls, market_data: Any) -> list[dict[str, float]]:
        """Convert Polars/Pandas/dataframe-like or mapping input to numeric rows."""
        if hasattr(market_data, "to_dicts"):
            rows = market_data.to_dicts()
        elif hasattr(market_data, "to_dict"):
            rows = market_data.to_dict(orient="records")
        elif isinstance(market_data, Sequence) and not isinstance(market_data, (str, bytes)):
            rows = list(market_data)
        else:
            raise TypeError("market_data must be a dataframe or a sequence of mappings.")

        normalized: list[dict[str, float]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                raise TypeError("Each market_data row must be a mapping.")
            missing = [feature for feature in cls._FEATURES if feature not in row]
            if missing:
                raise ValueError(f"market_data row is missing required fields: {missing}")
            values = {feature: float(row[feature]) for feature in cls._FEATURES}
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError("market_data features must contain only finite values.")
            normalized.append(values)
        return normalized

    def _observation(self) -> np.ndarray:
        row = self._rows[self._index]
        return np.asarray(
            [
                row["pnl_pct"],
                float(self._index),
                row["regime"],
                row["taker_buy_ratio"],
                row["taker_sell_ratio"],
                row["aggression_delta_normalized"],
            ],
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment to the first observation of the trade."""
        super().reset(seed=seed)
        self._index = 0
        self._previous_pnl = self._rows[0]["pnl_pct"]
        self._terminated = False
        return self._observation(), {"bars_elapsed": 0}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply Hold (0) or Close (1) and return the next state and reward."""
        if self._terminated:
            raise RuntimeError("step() called after the episode terminated; call reset().")
        if not self.action_space.contains(action):
            raise ValueError("action must be 0 (Hold) or 1 (Close).")

        current_pnl = self._rows[self._index]["pnl_pct"]
        close_reward = current_pnl - self._previous_pnl - self.fee_rate
        if action == 1:
            self._terminated = True
            return self._observation(), float(close_reward), True, False, {
                "reason": "agent_close",
                "final_pnl_pct": float(current_pnl),
                "fees_paid": self.fee_rate,
                "bars_elapsed": self._index,
            }

        delta_pnl = current_pnl - self._previous_pnl
        self._previous_pnl = current_pnl
        self._index += 1
        self._index = min(self._index, len(self._rows) - 1)
        next_pnl = self._rows[self._index]["pnl_pct"]
        stop_loss = next_pnl <= -self.stop_loss_pct
        time_limit = self._index >= self.max_bars or self._index >= len(self._rows) - 1
        if stop_loss or time_limit:
            self._terminated = True
            terminal_pnl = next_pnl
            return self._observation(), float(delta_pnl + terminal_pnl - current_pnl - self.fee_rate), True, False, {
                "reason": "stop_loss" if stop_loss else "time_limit",
                "final_pnl_pct": float(terminal_pnl),
                "fees_paid": self.fee_rate,
                "bars_elapsed": self._index,
            }

        return self._observation(), float(delta_pnl), False, False, {
            "reason": "hold",
            "bars_elapsed": self._index,
        }
