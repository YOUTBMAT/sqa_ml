"""Calibration result contract: holdout 'not executed' must differ from 'executed and failed'."""

import scripts.calibrate_thresholds as calibrate


def test_rejected_calibration_marks_holdout_not_executed() -> None:
    result = calibrate.calibration_rejected()

    assert result["status"] == "rejected"
    assert result["holdout_status"] == "not_executed"
    assert "holdout" not in result


def test_holdout_failure_is_reported_as_executed_and_failed() -> None:
    holdout = {"profit_factor": 0.8, "total_return_pct": -0.2, "total_trades": 30}

    result = calibrate.holdout_decision(0.55, 1.1, holdout, "2026-01-01T00:00:00")

    assert result["status"] == "rejected"
    assert result["holdout_status"] == "executed_failed"
    assert result["holdout"] == holdout


def test_positive_holdout_is_approved() -> None:
    holdout = {"profit_factor": 1.3, "total_return_pct": 0.4, "total_trades": 30}

    result = calibrate.holdout_decision(0.55, 1.1, holdout, "2026-01-01T00:00:00")

    assert result["status"] == "approved"
    assert result["holdout_status"] == "executed_passed"
    assert result["threshold"] == 0.55


def test_profit_factor_of_exactly_one_is_not_positive() -> None:
    holdout = {"profit_factor": 1.0, "total_return_pct": 0.0, "total_trades": 30}

    assert calibrate.holdout_decision(0.5, 1.0, holdout, "x")["status"] == "rejected"


def test_threshold_gate_needs_pf_and_twenty_trades() -> None:
    assert calibrate.passes_calibration_gate({"profit_factor": 1.0, "total_trades": 20})
    assert not calibrate.passes_calibration_gate({"profit_factor": 1.0, "total_trades": 19})
    assert not calibrate.passes_calibration_gate({"profit_factor": 0.99, "total_trades": 500})
