"""CLI script for launching the SQA-ML automated PAPER trading bot runner."""

import argparse
import asyncio
import sys

from config.settings import settings
from src.execution.runner import BotRunner
from src.utils.logger import logger


def main() -> None:
    """Parse CLI arguments and start BotRunner."""
    parser = argparse.ArgumentParser(description="SQA-ML Automated PAPER Trading Bot CLI")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=settings.SYMBOLS,
        help="List of symbols to trade (e.g., BTC/USDT ETH/USDT)",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default=settings.DEFAULT_TIMEFRAME,
        help="Candle timeframe (e.g., 5m, 1h, 1d)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["PAPER"],
        default="PAPER",
        help="Execution mode (PAPER only; LIVE is disabled)",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=60,
        help="Polling interval in seconds between iterations",
    )
    parser.add_argument(
        "--buy-threshold",
        type=float,
        default=settings.PROB_THRESHOLD,
        help="Minimum P(y=1) to confirm the primary Long/Short signal",
    )

    args = parser.parse_args()

    logger.info("=== INITIALIZING SQA-ML PAPER BOT CLI ===")

    runner = BotRunner(
        symbols=args.symbols,
        timeframe=args.timeframe,
        mode=args.mode,
        poll_interval_seconds=args.poll_interval,
        buy_threshold=args.buy_threshold,
    )

    try:
        asyncio.run(runner.start())
    except KeyboardInterrupt:
        logger.info("Bot execution terminated by user.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error in BotRunner: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
