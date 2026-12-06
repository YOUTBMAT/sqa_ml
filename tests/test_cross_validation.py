"""Purged walk-forward CV, OOS scoring fallbacks and holdout separation."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import polars as pl
import pytest

from scripts.calibrate_thresholds import split_calibration_holdout
from src.backtest.engine import VectorizedBacktester
from src.models.trainer import QuantModelTrainer
from src.validation.cross_validation import PurgedGroupTimeSeriesSplit

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_events(n: int = 200, horizon_hours: int = 6, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ts = [START + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": ts,
            "t1": [t + timedelta(hours=horizon_hours) for t in ts],
            "feat_1": rng.normal(size=n),
            "target_label": rng.integers(0, 2, size=n),
            "sample_weight": np.ones(n),
        }
    )


def test_splits_are_ordered_purged_and_embargoed() -> None:
    pdf = make_events().to_pandas()
    cv = PurgedGroupTimeSeriesSplit(n_splits=5, pct_embargo=0.1)
    folds = list(cv.split(pdf))
    assert len(folds) == 4  # first fold has no history and is skipped
    for train_idx, test_idx in folds:
        test_start = pdf["timestamp"].iloc[test_idx[0]]
        test_end = pdf["timestamp"].iloc[test_idx[-1]]
        assert train_idx.max() < test_idx.min()
        assert (pdf["t1"].iloc[train_idx] < test_start).all()
        embargo_start = test_start - (test_end - test_start) * 0.1
        assert (pdf["timestamp"].iloc[train_idx] < embargo_start).all()


@pytest.mark.parametrize("breaker", ["nat", "unsorted", "duplicate", "t1_before_t0"])
def test_split_rejects_invalid_event_times(breaker: str) -> None:
    pdf = make_events(40).to_pandas()
    if breaker == "nat":
        pdf.loc[3, "t1"] = pd.NaT
    elif breaker == "unsorted":
        pdf = pdf.iloc[::-1].reset_index(drop=True)
    elif breaker == "duplicate":
        pdf.loc[5, "timestamp"] = pdf.loc[4, "timestamp"]
    else:
        pdf.loc[7, "t1"] = pdf.loc[7, "timestamp"] - timedelta(hours=1)
    with pytest.raises(ValueError):
        list(PurgedGroupTimeSeriesSplit(n_splits=3).split(pdf))


def test_more_splits_than_rows_yields_no_empty_fold() -> None:
    pdf = make_events(4).to_pandas()
    for train_idx, test_idx in PurgedGroupTimeSeriesSplit(n_splits=10).split(pdf):
        assert len(train_idx) > 0 and len(test_idx) > 0


def make_trainer() -> QuantModelTrainer:
    return QuantModelTrainer(n_estimators=5, max_depth=2, optuna_n_trials=0)


def test_oos_probabilities_ignore_future_data() -> None:
    df = make_events(300)
    changed = df.with_columns(
        pl.when(pl.int_range(pl.len()) >= 240).then(-pl.col("feat_1")).otherwise(pl.col("feat_1")).alias("feat_1"),
        pl.when(pl.int_range(pl.len()) >= 240).then(1 - pl.col("target_label")).otherwise(pl.col("target_label")).alias("target_label"),
    )
    base = make_trainer().cross_val_predict_walk_forward(df, ["feat_1"], n_splits=5)
    other = make_trainer().cross_val_predict_walk_forward(changed, ["feat_1"], n_splits=5)
    np.testing.assert_array_equal(base[:240], other[:240])


def test_single_class_training_fold_is_skipped_not_scored() -> None:
    df = make_events(200).with_columns(
        pl.when(pl.int_range(pl.len()) < 60).then(1).otherwise(pl.col("target_label")).alias("target_label")
    )
    probs = make_trainer().cross_val_predict_walk_forward(df, ["feat_1"], n_splits=5)
    assert np.isnan(probs[:80]).all()  # fold 2 trained on single-class history
    assert not np.isnan(probs[-40:]).any()


def test_unresolved_rows_are_never_scored() -> None:
    df = make_events(200).with_columns(
        pl.when(pl.int_range(pl.len()).is_in([120, 150])).then(None).otherwise(pl.col("t1")).alias("t1"),
        pl.when(pl.int_range(pl.len()) == 130).then(None).otherwise(pl.col("target_label")).alias("target_label"),
        pl.when(pl.int_range(pl.len()) == 170).then(None).otherwise(pl.col("feat_1")).alias("feat_1"),
    )
    probs = make_trainer().cross_val_predict_walk_forward(df, ["feat_1"], n_splits=5)
    assert np.isnan(probs[[120, 130, 150, 170]]).all()
    assert not np.isnan(probs[[121, 131, 171]]).any()


def test_train_reports_undefined_auc_as_nan() -> None:
    df = make_events(50).with_columns(pl.lit(1).alias("target_label"))
    metrics = make_trainer().train(df, ["feat_1"])
    assert np.isnan(metrics["roc_auc"])


def test_oos_auc_is_nan_when_undefined() -> None:
    df = make_events(10).with_columns(pl.lit(1).alias("target_label"))
    assert np.isnan(QuantModelTrainer.oos_roc_auc(df, np.full((10, 2), 0.5)))
    assert np.isnan(QuantModelTrainer.oos_roc_auc(df, np.full((10, 2), np.nan)))


def test_unscored_events_never_create_entries_on_the_timeline() -> None:
    ts = [START + timedelta(hours=i) for i in range(10)]
    bars = pl.DataFrame({"timestamp": ts})
    events = pl.DataFrame({"timestamp": [ts[2], ts[5], ts[7]], "primary_signal": [1, -1, 1]})
    p = np.array([0.9, np.nan, 0.4])
    sides = VectorizedBacktester.sides_from_events(bars, events, p, 0.5)
    probabilities = VectorizedBacktester.probabilities_from_events(bars, events, p)
    assert sides.tolist() == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    assert np.isnan(probabilities[5]) and np.isnan(probabilities[0])


def test_calibration_and_holdout_windows_are_disjoint_and_scored_only() -> None:
    bar_ts = pd.Series(pd.date_range(START, periods=100, freq="h"))
    scored_ts = bar_ts[40:]
    calib, hold, cutoff = split_calibration_holdout(bar_ts, scored_ts, 0.3)
    assert not (calib & hold).any()
    assert not calib[:40].any()
    assert bar_ts[calib].max() < cutoff <= bar_ts[hold].min()
    with pytest.raises(ValueError):
        split_calibration_holdout(bar_ts, scored_ts[:0], 0.3)
