"""Tests for Population Stability Index drift detection."""

import numpy as np
import polars as pl
import pytest

from src.validation.drift import DataDriftDetector


def test_calculate_psi_is_zero_for_identical_distributions() -> None:
    reference = np.random.default_rng(17).normal(size=2000)

    psi = DataDriftDetector.calculate_psi(reference, reference.copy())

    assert psi == pytest.approx(0.0)


def test_check_feature_drift_detects_moderate_distribution_shift() -> None:
    reference = np.random.default_rng(7).normal(0.0, 1.0, 5000)
    current = np.random.default_rng(8).normal(0.4, 1.0, 5000)

    psi_values, has_severe_drift = DataDriftDetector.check_feature_drift(
        pl.DataFrame({"feature": reference}),
        pl.DataFrame({"feature": current}),
        ["feature"],
    )

    assert 0.10 <= psi_values["feature"] <= 0.25
    assert has_severe_drift is False


def test_check_feature_drift_flags_severe_distribution_shift() -> None:
    reference = np.random.default_rng(7).normal(0.0, 1.0, 5000)
    current = np.random.default_rng(8).normal(0.6, 1.0, 5000)

    psi_values, has_severe_drift = DataDriftDetector.check_feature_drift(
        pl.DataFrame({"feature": reference}),
        pl.DataFrame({"feature": current}),
        ["feature"],
    )

    assert psi_values["feature"] > 0.25
    assert has_severe_drift is True


def test_calculate_psi_handles_nan_and_zero_values() -> None:
    reference = np.array([0.0, 0.0, 1.0, 2.0, np.nan, np.inf])
    current = np.array([0.0, 0.0, 1.0, 2.0, np.nan, -np.inf])

    psi = DataDriftDetector.calculate_psi(reference, current)

    assert psi == pytest.approx(0.0)
    assert np.isfinite(psi)


@pytest.mark.parametrize(
    ("reference", "current"),
    [
        (np.array([np.nan, np.inf]), np.array([1.0])),
        (np.array([1.0]), np.array([np.nan, -np.inf])),
    ],
)
def test_calculate_psi_rejects_samples_without_finite_values(
    reference: np.ndarray, current: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="finite values"):
        DataDriftDetector.calculate_psi(reference, current)


def test_calculate_psi_flags_shift_from_constant_reference() -> None:
    psi = DataDriftDetector.calculate_psi(np.full(500, 1.0), np.full(500, 5.0))

    assert psi > DataDriftDetector.SEVERE_DRIFT_THRESHOLD


def test_calculate_psi_is_zero_for_constant_matching_samples() -> None:
    psi = DataDriftDetector.calculate_psi(np.full(500, 1.0), np.full(50, 1.0))

    assert psi == pytest.approx(0.0)


def test_calculate_psi_rejects_invalid_bin_count() -> None:
    with pytest.raises(ValueError, match="num_bins"):
        DataDriftDetector.calculate_psi(np.array([1.0]), np.array([1.0]), num_bins=0)


def test_check_feature_drift_reports_every_feature_and_flags_any_severe() -> None:
    rng = np.random.default_rng(3)
    train = pl.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
    live = pl.DataFrame({"a": rng.normal(size=500), "b": rng.normal(3.0, 1.0, 500)})

    psi_values, has_severe_drift = DataDriftDetector.check_feature_drift(train, live, ["a", "b"])

    assert set(psi_values) == {"a", "b"}
    assert psi_values["a"] < 0.25 < psi_values["b"]
    assert has_severe_drift is True


def test_check_feature_drift_rejects_empty_feature_list() -> None:
    frame = pl.DataFrame({"a": [1.0]})

    with pytest.raises(ValueError, match="At least one feature"):
        DataDriftDetector.check_feature_drift(frame, frame, [])


def test_check_feature_drift_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="live.b"):
        DataDriftDetector.check_feature_drift(
            pl.DataFrame({"a": [1.0], "b": [1.0]}), pl.DataFrame({"a": [1.0]}), ["a", "b"]
        )
