"""Unit tests for data validation, storage, and collectors."""

import pytest
from datetime import datetime, timezone
import polars as pl
from unittest.mock import patch, MagicMock

from src.data.validator import DataValidator
from src.data.storage import DataStorage


def test_data_validator_valid_candles() -> None:
    """Test DataValidator correctly cleans and validates OHLCV data."""
    data = {
        "timestamp": [
            datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc), # duplicate
        ],
        "symbol": ["BTC/USDT", "BTC/USDT", "BTC/USDT"],
        "asset_class": ["CRYPTO", "CRYPTO", "CRYPTO"],
        "timeframe": ["1h", "1h", "1h"],
        "open": [100.0, 105.0, 100.0],
        "high": [110.0, 112.0, 110.0],
        "low": [95.0, 101.0, 95.0],
        "close": [105.0, 108.0, 105.0],
        "volume": [1000.0, 1500.0, 1000.0],
        "trades_count": [10, 15, 10],
    }
    df = pl.DataFrame(data)
    validated_df = DataValidator.validate_ohlcv(df)

    # Should remove duplicate and keep 2 rows, sorted by timestamp
    assert len(validated_df) == 2
    assert validated_df["timestamp"][0] == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)


def test_data_validator_sanity_checks() -> None:
    """Test DataValidator filters out invalid candles (e.g., high < low, negative prices)."""
    data = {
        "timestamp": [
            datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 1, 2, 0, tzinfo=timezone.utc),
        ],
        "symbol": ["BTC/USDT", "BTC/USDT", "BTC/USDT"],
        "asset_class": ["CRYPTO", "CRYPTO", "CRYPTO"],
        "timeframe": ["1h", "1h", "1h"],
        "open": [100.0, -10.0, 100.0],       # negative price invalid
        "high": [110.0, 112.0, 90.0],        # high < low invalid
        "low": [95.0, 101.0, 95.0],
        "close": [105.0, 108.0, 105.0],
        "volume": [1000.0, 1500.0, 1000.0],
        "trades_count": [10, 15, 10],
    }
    df = pl.DataFrame(data)
    validated_df = DataValidator.validate_ohlcv(df)

    # Only row 0 should pass
    assert len(validated_df) == 1
    assert validated_df["open"][0] == 100.0


@patch("src.data.storage.get_db_session")
def test_data_storage_get_latest_timestamp(mock_get_session: MagicMock) -> None:
    """Test retrieving latest timestamp from storage."""
    mock_session = MagicMock()
    mock_session.execute.return_value.scalar.return_value = datetime(2026, 10, 12, 12, 0, tzinfo=timezone.utc)
    mock_get_session.return_value.__enter__.return_value = mock_session

    latest = DataStorage.get_latest_timestamp("BTC/USDT", "1h")
    assert latest == datetime(2026, 10, 12, 12, 0, tzinfo=timezone.utc)


# --- Validator edge cases -------------------------------------------------


def _candles(**overrides: list) -> pl.DataFrame:
    base = {
        "timestamp": [datetime(2026, 1, 1, h, tzinfo=timezone.utc) for h in range(3)],
        "symbol": ["ETH/USDT"] * 3,
        "timeframe": ["1h"] * 3,
        "open": [100.0, 101.0, 102.0],
        "high": [110.0, 111.0, 112.0],
        "low": [90.0, 91.0, 92.0],
        "close": [105.0, 106.0, 107.0],
        "volume": [10.0, 11.0, 12.0],
    }
    base.update(overrides)
    return pl.DataFrame(base)


def test_validator_drops_nan_and_inf_prices() -> None:
    df = _candles(close=[105.0, float("nan"), float("inf")])
    out = DataValidator.validate_ohlcv(df)
    assert out["close"].to_list() == [105.0]


def test_validator_rejects_missing_required_columns() -> None:
    df = _candles().drop("volume")
    with pytest.raises(ValueError, match="volume"):
        DataValidator.validate_ohlcv(df)


# --- Atomic parquet persistence --------------------------------------------

from src.data.parquet_io import read_parquet_safe, write_parquet_atomic  # noqa: E402


def test_atomic_write_creates_backup_of_previous_version(tmp_path) -> None:
    path = tmp_path / "f.parquet"
    write_parquet_atomic(pl.DataFrame({"timestamp": [1], "x": [1]}), path, ["timestamp"])
    write_parquet_atomic(pl.DataFrame({"timestamp": [2], "x": [2]}), path, ["timestamp"])
    assert pl.read_parquet(path)["x"].to_list() == [2]
    assert pl.read_parquet(path.with_suffix(".parquet.bak"))["x"].to_list() == [1]
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_rejects_bad_schema_and_keeps_old_file(tmp_path) -> None:
    path = tmp_path / "f.parquet"
    write_parquet_atomic(pl.DataFrame({"timestamp": [1]}), path, ["timestamp"])
    with pytest.raises(ValueError, match="timestamp"):
        write_parquet_atomic(pl.DataFrame({"y": [1]}), path, ["timestamp"])
    assert pl.read_parquet(path)["timestamp"].to_list() == [1]
    assert not list(tmp_path.glob("*.tmp"))


def test_read_falls_back_to_backup_when_primary_corrupt(tmp_path) -> None:
    path = tmp_path / "f.parquet"
    write_parquet_atomic(pl.DataFrame({"timestamp": [1]}), path, ["timestamp"])
    write_parquet_atomic(pl.DataFrame({"timestamp": [2]}), path, ["timestamp"])
    path.write_bytes(b"garbage")
    assert read_parquet_safe(path, ["timestamp"])["timestamp"].to_list() == [1]


def test_read_raises_when_primary_and_backup_unusable(tmp_path) -> None:
    path = tmp_path / "f.parquet"
    path.write_bytes(b"garbage")
    with pytest.raises(RuntimeError):
        read_parquet_safe(path, ["timestamp"])


def test_read_missing_file_returns_empty(tmp_path) -> None:
    assert read_parquet_safe(tmp_path / "none.parquet", ["timestamp"]).is_empty()


# --- Collectors ----------------------------------------------------------------

import asyncio  # noqa: E402
from unittest.mock import AsyncMock  # noqa: E402

from src.data.collectors.crypto import CryptoCollector  # noqa: E402
from src.data.collectors.stocks import StockCollector  # noqa: E402


def _kline(ts: int) -> list:
    return [ts, "1", "2", "0.5", "1.5", "10", ts + 1, "15", 5, "4", "6", "0"]


def _public_collector() -> CryptoCollector:
    return CryptoCollector(exchange_id="binance", public_only=True)


def test_crypto_paginates_and_stops_on_stall() -> None:
    collector = _public_collector()
    pages = [[_kline(i * 60_000) for i in range(1000)], [_kline(999 * 60_000)]]
    collector._fetch_ohlcv_page = AsyncMock(side_effect=pages)  # type: ignore[method-assign]
    df = asyncio.run(
        collector.fetch_ohlcv_historical(
            "ETH/USDT", "1m",
            datetime(1970, 1, 1, tzinfo=timezone.utc),
            datetime(1970, 1, 3, tzinfo=timezone.utc),
        )
    )
    assert len(df) == 1000
    assert df["timestamp"].is_unique().all()


def test_crypto_page_retries_network_errors_then_succeeds() -> None:
    import ccxt.async_support as ccxt_async

    collector = _public_collector()
    endpoint = AsyncMock(side_effect=[ccxt_async.NetworkError("x"), [_kline(0)]])
    collector.exchange.publicGetKlines = endpoint
    with patch("tenacity.nap.time.sleep"), patch("asyncio.sleep", new=AsyncMock()):
        rows = asyncio.run(collector._fetch_ohlcv_page("ETH/USDT", "1m", 0))
    assert len(rows) == 1 and endpoint.await_count == 2


def test_crypto_does_not_retry_bad_request() -> None:
    import ccxt.async_support as ccxt_async

    collector = _public_collector()
    endpoint = AsyncMock(side_effect=ccxt_async.BadRequest("bad"))
    collector.exchange.publicGetKlines = endpoint
    with pytest.raises(ccxt_async.BadRequest):
        asyncio.run(collector._fetch_ohlcv_page("ETH/USDT", "1m", 0))
    assert endpoint.await_count == 1


def test_stock_collector_rejects_unsupported_timeframe() -> None:
    with pytest.raises(ValueError, match="timeframe"):
        asyncio.run(
            StockCollector().fetch_ohlcv_historical(
                "AAPL", "3m",
                datetime(2026, 1, 1, tzinfo=timezone.utc),
                datetime(2026, 1, 2, tzinfo=timezone.utc),
            )
        )
