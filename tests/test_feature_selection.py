"""Tests for purged MDA feature ranking."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from src.features.selection import (
    PurgedFeatureSelector,
    save_selected_features,
    split_by_mda,
)
from src.models.trainer import QuantModelTrainer
from scripts.select_features import selection_period


class SignalOnlyClassifier(ClassifierMixin, BaseEstimator):
    """Small estimator used to verify an independent Gaussian noise column."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight=None):
        self.classes_ = np.unique(y)
        self.model_ = LogisticRegression(random_state=0).fit(
            X[["signal"]], y, sample_weight=sample_weight
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X[["signal"]])


def test_mda_scores_informative_feature_and_ignores_gaussian_noise() -> None:
    rng = np.random.default_rng(31)
    size = 1200
    signal = rng.normal(size=size)
    noise = rng.normal(size=size)
    target = (signal + rng.normal(scale=0.45, size=size) > 0).astype(int)
    X = pd.DataFrame({"signal": signal, "noise": noise})

    folds = []
    boundaries = np.array_split(np.arange(size), 6)
    for fold_index in range(1, len(boundaries)):
        train = np.concatenate(boundaries[:fold_index])
        test = boundaries[fold_index]
        folds.append((train, test))

    scores = PurgedFeatureSelector.calculate_mda(
        SignalOnlyClassifier(),
        X,
        target,
        folds,
        random_state=13,
    ).set_index("feature")

    assert scores.loc["signal", "mean_mda"] > 0.1
    assert scores.loc["noise", "mean_mda"] == 0.0
    assert scores.loc["noise", "std_mda"] == 0.0


def test_mda_raises_when_no_cv_fold_has_both_classes() -> None:
    X = pd.DataFrame({"signal": np.arange(20, dtype=float)})
    y = np.zeros(20, dtype=int)
    folds = [(np.arange(0, 10), np.arange(10, 20))]

    with pytest.raises(ValueError, match="No usable CV folds"):
        PurgedFeatureSelector.calculate_mda(
            LogisticRegression(), X, y, folds
        )


def test_trainer_uses_validated_selected_feature_list(tmp_path) -> None:
    selected_path = tmp_path / "selected_features.json"
    selected_path.write_text('["signal", "noise"]', encoding="utf-8")

    assert QuantModelTrainer.configured_feature_cols(
        ["signal", "noise", "unused"], selected_features_path=selected_path
    ) == ["signal", "noise"]


def test_trainer_rejects_selected_features_missing_from_dataset(tmp_path) -> None:
    selected_path = tmp_path / "selected_features.json"
    selected_path.write_text('["missing"]', encoding="utf-8")

    with pytest.raises(ValueError, match="missing from data"):
        QuantModelTrainer.configured_feature_cols(
            ["signal"], selected_features_path=selected_path
        )


def test_selection_period_excludes_final_holdout_timestamps() -> None:
    timestamps = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    dataset = pd.DataFrame(
        {
            "timestamp": timestamps,
            "t1": timestamps + pd.Timedelta(hours=6),
            "feature": np.arange(100),
        }
    )

    selected = selection_period(dataset, 0.3)

    assert selected["timestamp"].max() == timestamps[63]
    assert (selected["t1"] < timestamps[70]).all()
    assert timestamps[70] not in set(selected["timestamp"])


def _scores(values: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"feature": list(values), "mean_mda": list(values.values())})


def test_split_by_mda_keeps_only_strictly_positive_and_treats_nan_as_eliminated() -> None:
    selected, eliminated = split_by_mda(
        _scores({"a": 0.02, "zero": 0.0, "neg": -0.01, "nan": float("nan")})
    )

    assert selected == ["a"]
    assert eliminated == ["zero", "neg", "nan"]


def test_save_then_load_selected_features_round_trips(tmp_path) -> None:
    path = tmp_path / "nested" / "selected_features.json"

    save_selected_features(["a", "b"], path)

    assert QuantModelTrainer.configured_feature_cols(["a", "b", "c"], path) == ["a", "b"]
    assert not list(path.parent.glob("*.tmp"))


def test_save_selected_features_rejects_empty_and_keeps_previous_file(tmp_path) -> None:
    path = tmp_path / "selected_features.json"
    save_selected_features(["a"], path)

    with pytest.raises(ValueError, match="No features"):
        save_selected_features([], path)

    assert json.loads(path.read_text(encoding="utf-8")) == ["a"]


@pytest.mark.parametrize(
    "content, message",
    [
        ("{not json", "valid JSON"),
        ('{"a": 1}', "JSON array"),
        ("[]", "does not contain"),
        ('["a", 3]', "JSON array"),
        ('["a", "a"]', "duplicate"),
    ],
)
def test_loader_rejects_malformed_selected_features(tmp_path, content, message) -> None:
    path = tmp_path / "selected_features.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        QuantModelTrainer.configured_feature_cols(["a"], selected_features_path=path)


def test_loader_falls_back_to_settings_when_file_absent(tmp_path) -> None:
    from config.settings import settings

    result = QuantModelTrainer.configured_feature_cols(
        list(settings.MODEL_FEATURES), selected_features_path=tmp_path / "absent.json"
    )

    assert result == list(settings.MODEL_FEATURES)


def test_mda_rejects_duplicate_feature_names() -> None:
    X = pd.DataFrame(np.ones((10, 2)), columns=["a", "a"])

    with pytest.raises(ValueError, match="unique"):
        PurgedFeatureSelector.calculate_mda(LogisticRegression(), X, np.arange(10) % 2, [])


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_selection_period_rejects_invalid_holdout_fraction(fraction) -> None:
    frame = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=5, freq="h"), "t1": pd.date_range("2026-01-01", periods=5, freq="h")})

    with pytest.raises(ValueError, match="strictly between"):
        selection_period(frame, fraction)


def test_selection_period_drops_events_whose_t1_crosses_the_cutoff() -> None:
    ts = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    frame = pd.DataFrame({"timestamp": ts, "t1": ts + pd.Timedelta(hours=40)})

    selected = selection_period(frame, 0.3)

    cutoff = ts[0] + (ts[-1] - ts[0]) * 0.7
    assert (selected["t1"] < cutoff).all()


def test_selection_period_requires_columns_and_nonempty() -> None:
    with pytest.raises(ValueError, match="timestamp and t1"):
        selection_period(pd.DataFrame({"timestamp": []}), 0.3)
