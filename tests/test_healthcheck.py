"""Unit tests for healthcheck functionality."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.utils.healthcheck import check_ccxt_api, check_database, check_timescaledb_extension, main, run_healthcheck


@patch("src.utils.healthcheck.engine")
def test_check_database_success(mock_engine: MagicMock) -> None:
    """Test successful database healthcheck."""
    mock_conn = MagicMock()
    mock_conn.execute.return_value.scalar.return_value = 1
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    assert check_database() is True


@patch("src.utils.healthcheck.engine")
def test_check_database_failure(mock_engine: MagicMock) -> None:
    """Test database healthcheck failure on exception."""
    mock_engine.connect.side_effect = Exception("Connection refused")

    assert check_database() is False


@patch("src.utils.healthcheck.ccxt")
def test_check_ccxt_api_success(mock_ccxt: MagicMock) -> None:
    """Test successful CCXT API check."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker.return_value = {"last": 65000.0}
    setattr(mock_ccxt, "binance", MagicMock(return_value=mock_exchange))

    assert check_ccxt_api("BTC/USDT") is True


@patch("src.utils.healthcheck.ccxt")
def test_check_ccxt_api_failure(mock_ccxt: MagicMock) -> None:
    """Test CCXT API check failure."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker.side_effect = Exception("Network timeout")
    setattr(mock_ccxt, "binance", MagicMock(return_value=mock_exchange))

    assert check_ccxt_api("BTC/USDT") is False


@patch("src.utils.healthcheck.check_ccxt_api", return_value=True)
@patch("src.utils.healthcheck.check_timescaledb_extension", return_value=True)
@patch("src.utils.healthcheck.check_database", return_value=True)
def test_run_healthcheck_all_pass(*_: MagicMock) -> None:
    assert run_healthcheck() is True


@patch("src.utils.healthcheck.check_ccxt_api", return_value=True)
@patch("src.utils.healthcheck.check_timescaledb_extension")
@patch("src.utils.healthcheck.check_database", return_value=False)
def test_run_healthcheck_skips_timescale_when_db_down(_db: MagicMock, ts: MagicMock, _c: MagicMock) -> None:
    assert run_healthcheck() is False
    ts.assert_not_called()


@patch("src.utils.healthcheck.TelegramNotifier")
@patch("src.utils.healthcheck.run_healthcheck", return_value=False)
def test_main_sends_telegram_alert_on_failure(_run: MagicMock, notifier_cls: MagicMock) -> None:
    notifier_cls.return_value.send_message = AsyncMock(return_value=True)
    assert main() == 1
    notifier_cls.return_value.send_message.assert_awaited_once()


@patch("src.utils.healthcheck.TelegramNotifier")
@patch("src.utils.healthcheck.run_healthcheck", return_value=True)
def test_main_is_silent_on_success(_run: MagicMock, notifier_cls: MagicMock) -> None:
    assert main() == 0
    notifier_cls.assert_not_called()
