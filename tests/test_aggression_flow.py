"""Tests for Binance taker-flow extraction and causal aggression features."""

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from src.data.collectors.crypto import CryptoCollector
from src.features.pipeline import FeaturePipeline


def _ohlcv_with_taker(rows: int = 250) -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    volume = np.full(rows, 100.0)
    taker_buy = np.linspace(40.0, 80.0, rows)
    close = 100.0 + np.arange(rows, dtype=float)
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(rows)],
            "symbol": ["ETH/USDT"] * rows,
            "asset_class": ["CRYPTO"] * rows,
            "timeframe": ["1h"] * rows,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": volume,
            "trades_count": [100] * rows,
            "quote_volume": volume * close,
            "taker_buy_base_volume": taker_buy,
            "taker_buy_quote_volume": taker_buy * close,
        }
    )


def test_binance_kline_parser_preserves_taker_fields() -> None:
    candle = [1704067200000, "100", "101", "99", "100.5", "100", 1704070799999, "10050", 20, "60", "6030", "0"]
    result = CryptoCollector._klines_to_dataframe([candle], "ETH/USDT", "1h")

    assert result["taker_buy_base_volume"].to_list() == [60.0]
    assert result["taker_buy_quote_volume"].to_list() == [6030.0]
    assert result["trades_count"].to_list() == [20]


def test_binance_kline_parser_uses_nulls_for_missing_taker_fields() -> None:
    candle = [1704067200000, "100", "101", "99", "100.5", "100"]
    result = CryptoCollector._klines_to_dataframe([candle], "ETH/USDT", "1h")

    assert result["taker_buy_base_volume"].null_count() == 1
    assert result["taker_buy_quote_volume"].null_count() == 1


def test_aggression_features_match_definition_and_are_rolling() -> None:
    result = FeaturePipeline(rolling_window=5).run(_ohlcv_with_taker())
    row = result.filter(
        pl.col("timestamp") == datetime(2026, 1, 8, 10, tzinfo=timezone.utc)
    ).row(0, named=True)

    expected_ratio = (40.0 + (178 * 40.0 / 249.0)) / 100.0
    np.testing.assert_allclose(row["taker_buy_ratio"], expected_ratio, rtol=1e-6)
    np.testing.assert_allclose(row["taker_sell_ratio"], 1.0 - row["taker_buy_ratio"], rtol=1e-6)
    np.testing.assert_allclose(
        row["aggression_delta_normalized"],
        2.0 * row["taker_buy_ratio"] - 1.0,
        rtol=1e-6,
    )
    assert row["aggression_delta_mean_5"] is not None
    assert row["aggression_delta_std_20"] is not None
    assert row["taker_buy_ratio_lag_1"] is not None
    assert row["taker_buy_ratio_lag_2"] is not None
    assert row["aggression_delta_normalized_sma_3"] is not None
    np.testing.assert_allclose(
        row["aggression_delta_normalized_delta"],
        row["aggression_delta_normalized"] - row["aggression_delta_normalized_lag_1"],
        rtol=1e-6,
    )


def test_aggression_features_do_not_use_future_rows() -> None:
    original = _ohlcv_with_taker()
    modified = original.with_columns(
        pl.when(pl.col("timestamp") > datetime(2026, 1, 8, tzinfo=timezone.utc))
        .then(pl.lit(99.0))
        .otherwise(pl.col("taker_buy_base_volume"))
        .alias("taker_buy_base_volume")
    )
    first = FeaturePipeline(rolling_window=5).run(original)
    second = FeaturePipeline(rolling_window=5).run(modified)
    cutoff = datetime(2026, 1, 8, tzinfo=timezone.utc)
    left = first.filter(pl.col("timestamp") <= cutoff).select("aggression_delta_mean_5")
    right = second.filter(pl.col("timestamp") <= cutoff).select("aggression_delta_mean_5")

    np.testing.assert_allclose(left.to_numpy(), right.to_numpy(), equal_nan=True)
