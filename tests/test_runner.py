"""Integration tests for BotRunner execution flow."""

import pytest
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
import polars as pl
import pandas as pd
from datetime import datetime, timezone, timedelta
from pathlib import Path

from src.execution.runner import BotRunner
from src.validation.drift import DataDriftDetector


@pytest.mark.asyncio
@pytest.mark.parametrize("severe_drift", [False, True])
@patch("src.labeling.triple_barrier.TripleBarrierLabeler.get_primary_signal")
@patch("src.execution.runner.CryptoCollector")
@patch("src.execution.runner.ModelStorage")
@patch("src.execution.runner.TelegramNotifier")
async def test_bot_runner_single_iteration(
    mock_notifier_cls: MagicMock,
    mock_storage_cls: MagicMock,
    mock_collector_cls: MagicMock,
    mock_primary_signal: MagicMock,
    severe_drift: bool,
    monkeypatch,
    tmp_path,
) -> None:
    """Test BotRunner processes a symbol iteration correctly with mocked collector and model."""
    # Mock Notifier
    mock_notifier = MagicMock()
    mock_notifier.send_message = AsyncMock(return_value=True)
    mock_notifier.notify_order_execution = AsyncMock(return_value=True)
    mock_notifier_cls.return_value = mock_notifier

    # Mock Primary Signal to return 1 (Long)
    mock_primary_signal.return_value = pd.Series([1] * 250)

    # Mock ModelStorage & Model (binary classifier returns [p_0, p_1])
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = [[0.1, 0.9]]  # High probability for class 1 (p_y1 = 0.9 >= 0.75)
    mock_storage = MagicMock()
    mock_storage.load_model.return_value = (mock_model, {"feature_cols": ["feat_1"]})
    mock_storage_cls.return_value = mock_storage

    # Mock Collector OHLCV candles
    n = 250
    base_time = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    timestamps = [base_time + timedelta(hours=i) for i in range(n)]
    df_mock = pl.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": ["BTC/USDT"] * n,
            "asset_class": ["CRYPTO"] * n,
            "timeframe": ["1h"] * n,
            "open": [100.0 + i * 0.01 for i in range(n)],
            "high": [105.0 + i * 0.01 for i in range(n)],
            "low": [95.0 + i * 0.01 for i in range(n)],
            "close": [102.0 + i * 0.01 for i in range(n)],
            "volume": [1000.0] * n,
            "trades_count": [10] * n,
        }
    )

    mock_collector = MagicMock()
    mock_collector.__aenter__.return_value.fetch_ohlcv_historical = AsyncMock(return_value=df_mock)
    mock_collector_cls.return_value = mock_collector

    runner = BotRunner(symbols=["BTC/USDT"], timeframe="1h", mode="PAPER", poll_interval_seconds=1, buy_threshold=0.75)
    monkeypatch.setattr(
        "src.execution.runner.AUTOTRAIN_SAFETY_LOCK_PATH",
        tmp_path / "autotrain_safety_lock.json",
    )

    # Test invoking process_symbol with a mock execution engine
    mock_engine = MagicMock()
    mock_engine.get_account_balance = AsyncMock(return_value={"free": 10000.0})
    mock_engine.place_order = AsyncMock(return_value={"status": "filled"})
    mock_engine.paper_trader.has_open_position.return_value = False
    mock_engine.paper_trader.mark_equity.return_value = 9500.0
    mock_engine.paper_trader.peak_equity = 10000.0
    mock_engine.paper_trader.day_start_equity = 9800.0

    runner.drift_reference_cache["BTC/USDT"] = pl.DataFrame(
        {
            "vol_parkinson": [0.1] * 20,
            "frac_diff_close": [100.0] * 20,
            "vwap_dist": [0.0] * 20,
            "rsi_adaptive": [50.0] * 20,
        }
    )
    with patch.object(
        DataDriftDetector,
        "check_feature_drift",
        return_value=({"vol_parkinson": 0.30 if severe_drift else 0.0}, severe_drift),
    ):
        await runner._process_symbol("BTC/USDT", mock_engine)
        mock_collector_cls.assert_called_with(public_only=True)
        collection_call = mock_collector.__aenter__.return_value.fetch_ohlcv_historical.await_args
        assert collection_call.args[2] == collection_call.args[3] - timedelta(hours=2500)

    if severe_drift:
        mock_engine.place_order.assert_not_awaited()
        assert runner.protective_mode["BTC/USDT"] is True
        return

    mock_engine.place_order.assert_awaited()
    kwargs = mock_engine.place_order.await_args.kwargs
    # Same barriers as labels/backtest: ATR-14 (true range is 10 on every mock bar), TP 1.5x, SL 1.0x.
    current_price = 102.0 + (n - 1) * 0.01
    assert kwargs["stop_loss"] == pytest.approx(current_price - 10.0)
    assert kwargs["take_profit"] == pytest.approx(current_price + 15.0)
    assert kwargs["entry_bar_ts"] == timestamps[-1]
    assert kwargs["expires_at"] == timestamps[-1] + timedelta(hours=24)
    # Circuit breaker gets real mark-to-market numbers, not hardcoded defaults.
    assert kwargs["current_equity"] == 9500.0 and kwargs["peak_equity"] == 10000.0
    assert kwargs["daily_pnl_pct"] == pytest.approx(9500.0 / 9800.0 - 1.0)


@pytest.mark.asyncio
@patch("src.execution.runner.CryptoCollector")
async def test_active_autotrain_lock_skips_feature_pipeline(
    mock_collector_cls: MagicMock, tmp_path, monkeypatch
) -> None:
    """Keep PAPER position updates active while avoiding expensive entry work under the lock."""
    timestamp = datetime.now(timezone.utc) - timedelta(minutes=10)
    bars = pl.DataFrame(
        {
            "timestamp": [timestamp - timedelta(minutes=5), timestamp],
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.0, 100.0],
            "volume": [10.0, 10.0],
        }
    )
    collector = MagicMock()
    collector.__aenter__.return_value.fetch_ohlcv_historical = AsyncMock(
        return_value=bars
    )
    mock_collector_cls.return_value = collector

    lock_path = tmp_path / "autotrain_safety_lock.json"
    lock_path.write_text('{"active": true, "reason": "test"}', encoding="utf-8")
    monkeypatch.setattr(
        "src.execution.runner.AUTOTRAIN_SAFETY_LOCK_PATH", lock_path
    )
    runner = BotRunner(symbols=["ETH/USDT"], timeframe="5m")
    pipeline_run = MagicMock()
    runner.feature_pipeline.run = pipeline_run
    engine = MagicMock()
    engine.paper_trader.has_open_position.return_value = False

    await runner._process_symbol("ETH/USDT", engine)

    mock_collector_cls.assert_not_called()
    engine.paper_trader.update_positions.assert_not_called()
    pipeline_run.assert_not_called()


def _drift_runner(tmp_path, monkeypatch):
    lock_path = tmp_path / "autotrain_safety_lock.json"
    monkeypatch.setattr("src.execution.runner.AUTOTRAIN_SAFETY_LOCK_PATH", lock_path)
    runner = BotRunner(symbols=["ETH/USDT"], timeframe="5m")
    runner.feature_pipeline.run = MagicMock(
        return_value=pl.DataFrame(
            {
                "vol_parkinson": [0.1] * 100,
                "frac_diff_close": [1.0] * 100,
                "vwap_dist": [0.0] * 100,
                "rsi_adaptive": [50.0] * 100,
            }
        )
    )
    runner.model_storage = MagicMock()
    return runner


def _closed_bars() -> pl.DataFrame:
    ts = datetime.now(timezone.utc) - timedelta(minutes=10)
    return pl.DataFrame(
        {
            "timestamp": [ts - timedelta(minutes=5), ts],
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.0, 100.0],
            "volume": [10.0, 10.0],
        }
    )


@pytest.mark.asyncio
@patch("src.execution.runner.CryptoCollector")
async def test_missing_reference_enables_protective_mode_and_is_not_cached(
    mock_collector_cls: MagicMock, tmp_path, monkeypatch
) -> None:
    mock_collector_cls.return_value.__aenter__.return_value.fetch_ohlcv_historical = AsyncMock(
        return_value=_closed_bars()
    )
    runner = _drift_runner(tmp_path, monkeypatch)
    runner.feature_storage = MagicMock()
    runner.feature_storage.load_features.return_value = pl.DataFrame()
    engine = MagicMock()
    engine.paper_trader.has_open_position.return_value = False
    engine.place_order = AsyncMock()

    await runner._process_symbol("ETH/USDT", engine)

    assert runner.protective_mode["ETH/USDT"] is True
    assert "ETH/USDT" not in runner.drift_reference_cache
    runner.model_storage.load_model.assert_not_called()
    engine.place_order.assert_not_awaited()


@pytest.mark.asyncio
@patch("src.execution.runner.CryptoCollector")
async def test_drift_check_error_enables_protective_mode(
    mock_collector_cls: MagicMock, tmp_path, monkeypatch
) -> None:
    mock_collector_cls.return_value.__aenter__.return_value.fetch_ohlcv_historical = AsyncMock(
        return_value=_closed_bars()
    )
    runner = _drift_runner(tmp_path, monkeypatch)
    runner.drift_reference_cache["ETH/USDT"] = pl.DataFrame(
        {name: [float("nan")] * 5 for name in ("vol_parkinson", "frac_diff_close", "vwap_dist", "rsi_adaptive")}
    )
    engine = MagicMock()
    engine.paper_trader.has_open_position.return_value = False

    await runner._process_symbol("ETH/USDT", engine)

    assert runner.protective_mode["ETH/USDT"] is True
    runner.model_storage.load_model.assert_not_called()
@pytest.mark.parametrize("mode", ["LIVE", "live", "TESTNET", ""])
def test_bot_runner_rejects_non_paper_modes(mode: str) -> None:
    with pytest.raises(RuntimeError, match="LIVE execution is disabled"):
        BotRunner(symbols=["ETH/USDT"], mode=mode)
