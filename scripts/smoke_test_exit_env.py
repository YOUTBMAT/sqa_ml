"""Smoke test for the PPO trade-exit environment."""

import numpy as np

from src.rl.exit_env import TradeExitEnv


def main() -> None:
    """Run five random actions against a synthetic trade path."""
    synthetic_data = [
        {
            "pnl_pct": pnl,
            "regime": regime,
            "taker_buy_ratio": 0.50 + index * 0.01,
            "taker_sell_ratio": 0.50 - index * 0.01,
            "aggression_delta_normalized": index * 0.02,
        }
        for index, (pnl, regime) in enumerate(
            [(0.0, 0), (0.002, 0), (0.004, 1), (0.001, 1), (-0.003, 2), (0.006, 2)]
        )
    ]
    env = TradeExitEnv(synthetic_data, max_bars=10, stop_loss_pct=0.02)
    observation, info = env.reset(seed=7)
    print(f"reset observation={observation.tolist()} info={info}")
    terminated = False

    for step in range(5):
        if terminated:
            observation, info = env.reset(seed=7 + step)
            print(f"reset observation={observation.tolist()} info={info}")
        action = int(env.action_space.sample())
        observation, reward, terminated, truncated, info = env.step(action)
        print(
            f"step={step + 1} action={action} reward={reward:.6f} "
            f"terminated={terminated} truncated={truncated} "
            f"observation={observation.tolist()} info={info}"
        )
    env.close()


if __name__ == "__main__":
    main()
