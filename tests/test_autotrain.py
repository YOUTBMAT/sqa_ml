"""Safety tests for staged autotrain promotion and its persistent entry lock."""

import json
import sys
from pathlib import Path

import pytest

import scripts.autotrain as autotrain


APPROVED = {
    "status": "approved",
    "threshold": 0.62,
    "holdout_status": "executed_passed",
    "holdout": {"profit_factor": 1.2, "total_return_pct": 0.5, "total_trades": 25},
}



def test_safety_lock_records_reason_and_is_atomic(tmp_path, monkeypatch) -> None:
    lock_path = tmp_path / "autotrain_safety_lock.json"
    monkeypatch.setattr(autotrain, "LOCK_PATH", lock_path)

    autotrain.set_safety_lock("Calibration failed.")

    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert payload["active"] is True
    assert payload["reason"] == "Calibration failed."
    assert not lock_path.with_suffix(".json.tmp").exists()


def test_staged_promotion_updates_model_and_calibrated_threshold(tmp_path, monkeypatch) -> None:
    project_root = tmp_path / "project"
    staged_models = tmp_path / "staging" / "models"
    staged_models.mkdir(parents=True)
    staged_features = tmp_path / "staging" / "selected_features.json"
    staged_features.write_text(json.dumps(["roc_24"]) + "\n", encoding="utf-8")
    (staged_models / "eth_usdt_1h_model.joblib").write_bytes(b"trained-model")
    (staged_models / "eth_usdt_1h_metadata.json").write_text(
        json.dumps({"feature_cols": ["roc_24"], "oos_roc_auc": 0.55}),
        encoding="utf-8",
    )
    monkeypatch.setattr(autotrain, "PROJECT_ROOT", project_root)

    autotrain.promote_staged_model(
        "ETH/USDT",
        "1h",
        staged_models,
        staged_features,
        APPROVED,
    )

    production = project_root / "models" / "saved"
    assert (production / "eth_usdt_1h_model.joblib").read_bytes() == b"trained-model"
    metadata = json.loads(
        (production / "eth_usdt_1h_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["calibrated_threshold"] == 0.62
    assert metadata["calibration_status"] == "approved"
    assert json.loads(
        (project_root / "config" / "selected_features.json").read_text(encoding="utf-8")
    ) == ["roc_24"]


def test_staged_promotion_refuses_missing_model_without_touching_production(tmp_path, monkeypatch) -> None:
    project_root = tmp_path / "project"
    production = project_root / "models" / "saved"
    production.mkdir(parents=True)
    existing_model = production / "eth_usdt_1h_model.joblib"
    existing_model.write_bytes(b"production-model")
    staged_models = tmp_path / "staging" / "models"
    staged_models.mkdir(parents=True)
    staged_features = tmp_path / "staging" / "selected_features.json"
    staged_features.write_text('["roc_24"]\n', encoding="utf-8")
    monkeypatch.setattr(autotrain, "PROJECT_ROOT", project_root)

    with pytest.raises(FileNotFoundError, match="Staged model artifact missing"):
        autotrain.promote_staged_model(
            "ETH/USDT",
            "1h",
            staged_models,
            staged_features,
            APPROVED,
        )

    assert existing_model.read_bytes() == b"production-model"


def test_staged_promotion_rejects_failed_calibration_before_writing(tmp_path, monkeypatch) -> None:
    project_root = tmp_path / "project"
    production = project_root / "models" / "saved"
    production.mkdir(parents=True)
    existing_model = production / "eth_usdt_1h_model.joblib"
    existing_model.write_bytes(b"production-model")
    monkeypatch.setattr(autotrain, "PROJECT_ROOT", project_root)

    with pytest.raises(ValueError, match="without approved calibration"):
        autotrain.promote_staged_model(
            "ETH/USDT",
            "1h",
            tmp_path / "staging" / "models",
            tmp_path / "staging" / "selected_features.json",
            {"status": "rejected", "threshold": 0.5},
        )

    assert existing_model.read_bytes() == b"production-model"


@pytest.mark.parametrize(
    "calibration, message",
    [
        ({**APPROVED, "holdout_status": "not_executed"}, "holdout"),
        ({**APPROVED, "holdout_status": "executed_failed"}, "holdout"),
        ({k: v for k, v in APPROVED.items() if k != "holdout"}, "holdout"),
        ({**APPROVED, "holdout": {"profit_factor": 0.9, "total_return_pct": 0.5}}, "holdout"),
        ({**APPROVED, "holdout": {"profit_factor": 1.2, "total_return_pct": -0.1}}, "holdout"),
        ({**APPROVED, "threshold": float("nan")}, "threshold"),
        ({**APPROVED, "threshold": 1.5}, "threshold"),
        ({"status": "rejected", "reason": "no_profitable_calibration_threshold",
          "holdout_status": "not_executed"}, "approved calibration"),
    ],
)
def test_promotion_requires_executed_positive_holdout(tmp_path, monkeypatch, calibration, message) -> None:
    monkeypatch.setattr(autotrain, "PROJECT_ROOT", tmp_path / "project")

    with pytest.raises(ValueError, match=message):
        autotrain.promote_staged_model("ETH/USDT", "5m", tmp_path, tmp_path / "f.json", calibration)

    assert not (tmp_path / "project" / "models").exists()


def test_rejection_reason_distinguishes_holdout_not_executed_from_failed() -> None:
    not_run = autotrain.describe_rejection(
        {"status": "rejected", "reason": "no_profitable_calibration_threshold", "holdout_status": "not_executed"}
    )
    failed = autotrain.describe_rejection(
        {"status": "rejected", "reason": "holdout_not_positive", "holdout_status": "executed_failed"}
    )

    assert "holdout NOT executed" in not_run
    assert "no_profitable_calibration_threshold" in not_run
    assert "holdout executed and failed" in failed
    assert not_run != failed


def test_main_keeps_safety_lock_when_calibration_rejects(tmp_path, monkeypatch) -> None:
    saved = tmp_path / "models" / "saved"
    monkeypatch.setattr(autotrain, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(autotrain, "LOCK_PATH", saved / "autotrain_safety_lock.json")
    monkeypatch.setattr(autotrain, "RUN_LOCK_PATH", saved / "autotrain_running.lock")
    monkeypatch.setattr(autotrain, "download_and_build_features", lambda *a, **k: _async(10))
    monkeypatch.setattr(sys, "argv", ["autotrain"])

    def fake_step(label, command, environment, accepted_codes=(0,)):
        if "calibration" in label:
            result = Path(command[command.index("--result-json") + 1])
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text(json.dumps(
                {"status": "rejected", "reason": "no_profitable_calibration_threshold",
                 "holdout_status": "not_executed"}), encoding="utf-8")

    monkeypatch.setattr(autotrain, "run_step", fake_step)

    assert autotrain.main() == 1
    lock = json.loads((saved / "autotrain_safety_lock.json").read_text(encoding="utf-8"))
    assert lock["active"] is True
    assert "holdout NOT executed" in lock["reason"]
    assert not (saved / "eth_usdt_5m_model.joblib").exists()


async def _async(value: int) -> int:
    return value
