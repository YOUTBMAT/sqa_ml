"""CLI script for calibrating the meta-label probability threshold on continuous bars.

Thresholds are chosen on the first part of the out-of-sample period and then evaluated once on the
remaining holdout, so the reported result is not the best of a grid search.
"""

import argparse
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

from config.settings import settings
from src.data.dataset import DatasetBuilder
from src.features.storage import FeatureStorage
from src.models.trainer import QuantModelTrainer
from src.models.storage import ModelStorage
from src.backtest.engine import VectorizedBacktester
from src.backtest.metrics import PerformanceMetrics
from src.utils.logger import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIN_CALIBRATION_TRADES = 20
THRESHOLDS = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65]


def evaluate(
    bars,
    sides: np.ndarray,
    window: np.ndarray,
    probabilities: np.ndarray,
    bar_ts: pd.Series,
    end_timestamp: pd.Timestamp | None = None,
) -> dict:
    """Backtest signals in a window, optionally truncating future bars at its end."""
    evaluation_bars = bars
    if end_timestamp is not None:
        evaluation_bars = bars.filter(pl.col("timestamp") < end_timestamp)
    end_index = len(evaluation_bars)
    evaluation_window = window[:end_index]
    evaluation_timestamps = bar_ts.iloc[:end_index]
    evaluation_probabilities = np.where(
        window[:end_index], probabilities[:end_index], np.nan
    )
    trades = VectorizedBacktester().run(
        evaluation_bars,
        np.where(evaluation_window, sides[:end_index], 0.0),
        evaluation_probabilities,
    )
    return PerformanceMetrics.calculate_metrics(
        trades,
        10000.0,
        PerformanceMetrics.span_years(evaluation_timestamps[evaluation_window]),
    )


def split_calibration_holdout(
    bar_ts: pd.Series, scored_ts: pd.Series, holdout: float
) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """Split the out-of-sample scored period in time into calibration and holdout bar masks."""
    if len(scored_ts) == 0:
        raise ValueError("No out-of-sample scored events: calibration and holdout are undefined.")
    cutoff = scored_ts.min() + (scored_ts.max() - scored_ts.min()) * (1.0 - holdout)
    calibration = ((bar_ts >= scored_ts.min()) & (bar_ts < cutoff)).to_numpy()
    return calibration, (bar_ts >= cutoff).to_numpy(), cutoff



def passes_calibration_gate(metrics: dict) -> bool:
    """A threshold is eligible only with PF >= 1.0 on at least 20 trades."""
    return metrics["profit_factor"] >= 1.0 and metrics["total_trades"] >= MIN_CALIBRATION_TRADES


def calibration_rejected() -> dict:
    """Result when no threshold is eligible; the holdout is never scored in this case."""
    return {
        "status": "rejected",
        "reason": "no_profitable_calibration_threshold",
        "holdout_status": "not_executed",
    }


def holdout_decision(threshold: float, score: float, holdout: dict, cutoff: str) -> dict:
    """Result after the single holdout evaluation; approved only with positive expectancy."""
    passed = holdout["profit_factor"] > 1.0 and holdout["total_return_pct"] > 0
    result = {
        "status": "approved" if passed else "rejected",
        "threshold": threshold,
        "calibration": score,
        "holdout_status": "executed_passed" if passed else "executed_failed",
        "holdout": holdout,
        "cutoff": cutoff,
    }
    if not passed:
        result["reason"] = "holdout_not_positive"
    return result


def write_result(path: str | None, result: dict) -> None:
    if not path:
        return
    result_path = Path(path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def print_row(label: str, m: dict) -> None:
    print(
        f"{label:<10} | {m['total_trades']:<8} | {m['win_rate_pct']:>11.2f}% | {m['profit_factor']:>13.4f} | "
        f"{m['sharpe_ratio']:>9.4f} | {m['total_return_pct']:>11.2f}%"
    )


def main() -> int:
    """Parse CLI arguments and run threshold calibration with a time holdout."""
    parser = argparse.ArgumentParser(description="SQA-ML Threshold Calibration")
    parser.add_argument("--symbol", type=str, default=settings.SYMBOLS[0], help="Asset symbol (e.g., ETH/USDT)")
    parser.add_argument("--timeframe", type=str, default=settings.DEFAULT_TIMEFRAME, help="Candle timeframe (e.g., 5m, 1h)")
    parser.add_argument("--holdout", type=float, default=0.3, help="Fraction of the scored period kept for the final check")
    parser.add_argument("--models-dir", type=str, default="models/saved")
    parser.add_argument("--result-json", type=str, default=None)
    parser.add_argument(
        "--require-positive-holdout",
        action="store_true",
        help="Return a nonzero status unless calibration and holdout both show positive expectancy.",
    )
    args = parser.parse_args()
    if not 0.0 < args.holdout < 1.0:
        parser.error("--holdout must be strictly between 0 and 1.")

    logger.info("=== INITIALIZING SQA-ML THRESHOLD CALIBRATION ===")

    df_dataset = DatasetBuilder().load_or_build(args.symbol, args.timeframe)
    bars = FeatureStorage().load_features(args.symbol, args.timeframe)
    if df_dataset.is_empty() or bars.is_empty():
        logger.error(f"Dataset or features for {args.symbol} ({args.timeframe}) unavailable.")
        sys.exit(1)

    _, metadata = ModelStorage(models_dir=args.models_dir).load_model(args.symbol, args.timeframe)
    feature_cols = metadata.get("feature_cols")
    if not isinstance(feature_cols, list) or not feature_cols:
        raise ValueError("Saved model metadata does not contain trained feature columns.")
    missing = [col for col in feature_cols if col not in df_dataset.columns]
    if missing:
        raise ValueError(f"Saved model features are missing from calibration data: {missing}")
    oos_probs = QuantModelTrainer().cross_val_predict_walk_forward(df_dataset, feature_cols=feature_cols)
    p_y1 = oos_probs[:, 1]
    # Only the out-of-sample scored period is simulated; it is split in time into calibration and holdout.
    scored_ts = pd.to_datetime(df_dataset["timestamp"].to_pandas())[~np.isnan(p_y1)]
    bar_ts = pd.to_datetime(bars["timestamp"].to_pandas())
    if len(scored_ts) == 0:
        logger.error("Walk-forward produced no out-of-sample scores; holdout was not executed.")
        write_result(args.result_json, {"status": "rejected", "reason": "no_oos_scores", "holdout_status": "not_executed"})
        return 2 if args.require_positive_holdout else 0
    calib_mask, hold_mask, cutoff = split_calibration_holdout(bar_ts, scored_ts, args.holdout)

    print("\n" + "=" * 90)
    print(f"  THRESHOLD CALIBRATION ({args.symbol} | {args.timeframe}) | calibration period until {cutoff:%Y-%m-%d}")
    print("=" * 90)
    print(f"{'Threshold':<10} | {'Trades':<8} | {'Win Rate (%)':<12} | {'Profit Factor':<14} | {'Sharpe':<10} | {'Return (%)':<12}")
    print("-" * 90)

    best_threshold, best_score = None, -np.inf
    probabilities = VectorizedBacktester.probabilities_from_events(bars, df_dataset, p_y1)
    for th in THRESHOLDS:
        sides = VectorizedBacktester.sides_from_events(bars, df_dataset, p_y1, th)
        m = evaluate(
            bars,
            sides,
            calib_mask,
            probabilities,
            bar_ts,
            end_timestamp=cutoff,
        )
        print_row(f"{th:.2f}", m)
        score = m["sharpe_ratio"] * 0.5 + min(m["profit_factor"], 3.0) * 0.5
        if passes_calibration_gate(m) and score > best_score:
            best_threshold, best_score = th, score

    print("=" * 90)
    if best_threshold is None:
        logger.warning("No threshold reached Profit Factor >= 1 with 20+ trades in the calibration period.")
        print("\nNo profitable threshold found. Holdout NOT executed. Do not trade this model.\n")
        write_result(args.result_json, calibration_rejected())
        return 2 if args.require_positive_holdout else 0

    sides = VectorizedBacktester.sides_from_events(bars, df_dataset, p_y1, best_threshold)
    holdout = evaluate(bars, sides, hold_mask, probabilities, bar_ts)
    print(f"\nHOLDOUT (from {cutoff:%Y-%m-%d}, never used for selection):")
    print_row(f"{best_threshold:.2f}", holdout)
    result = holdout_decision(best_threshold, best_score, holdout, cutoff.isoformat())
    status = result["status"]
    if status == "approved":
        print(f"\nRecommended threshold: {best_threshold} (holdout PF {holdout['profit_factor']:.2f}, {holdout['total_trades']} trades)\n")
    else:
        print(
            f"\nThreshold {best_threshold} failed the positive holdout requirement "
            f"(PF {holdout['profit_factor']:.2f}, return {holdout['total_return_pct']:.2f}%). "
            "Holdout executed and failed. Do not trade this model.\n"
        )
    write_result(args.result_json, result)
    if args.require_positive_holdout and status != "approved":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
