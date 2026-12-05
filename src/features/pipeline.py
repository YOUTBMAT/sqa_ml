"""Feature pipeline orchestrator integrating stationarity and technical transformations."""

import polars as pl
from src.features.stationarity import StationarityTransformer
from src.features.technical import QuantitativeFeatures
from src.features.regime_hmm import MarketRegimeHMM
from src.utils.logger import logger


class FeaturePipeline:
    """Orchestrator for computing statistical and technical quantitative features."""

    def __init__(self, d_fractional: float = 0.4, rolling_window: int = 20) -> None:
        self.d_fractional = d_fractional
        self.rolling_window = rolling_window

    def run(self, df: pl.DataFrame) -> pl.DataFrame:
        """Execute feature pipeline transformations on OHLCV DataFrame.

        Steps:
        1. Cast numeric columns to Float64 & fill trades_count nulls.
        2. Log returns & Rolling Z-Score.
        3. Fractional Differentiation (FFD).
        4. Volatility estimators (Parkinson, Garman-Klass) & Volatility Percentile.
        5. Dynamic VWAP with Bands.
        6. ADX 14, EMA 200, Hurst Exponent 100.
        7. Adaptive RSI.
        8. Drop warmup period nulls safely using feature subset.
        """
        if df.is_empty():
            logger.warning("Empty DataFrame passed to FeaturePipeline.")
            return df

        logger.info(f"Running FeaturePipeline on {len(df)} rows...")

        # 0. Cast numeric columns explicitly to Float64 without changing source counts.
        numeric_cols = ["open", "high", "low", "close", "volume"]
        cast_exprs = [
            pl.col(c).cast(pl.Float64) for c in numeric_cols if c in df.columns
        ]
        if cast_exprs:
            df = df.with_columns(cast_exprs)

        # 1. Stationarity: Log returns & Rolling Z-Score
        df = StationarityTransformer.log_returns(df, price_col="close", output_col="log_return")
        df = StationarityTransformer.rolling_z_score(df, value_col="close", window=self.rolling_window, output_col="rolling_z_close")
        df = MarketRegimeHMM().add_regime(df, return_col="log_return", output_col="regime")

        aggression_feature_cols: list[str] = []
        if "taker_buy_base_volume" in df.columns:
            if df["taker_buy_base_volume"].null_count() < len(df):
                epsilon = 1e-12
                df = df.with_columns(
                    [
                        pl.when(pl.col("volume") > 0)
                        .then(
                            pl.col("taker_buy_base_volume").cast(pl.Float64)
                            / (pl.col("volume").cast(pl.Float64) + epsilon)
                        )
                        .otherwise(None)
                        .clip(0.0, 1.0)
                        .alias("taker_buy_ratio"),
                        pl.when(pl.col("volume") > 0)
                        .then(
                            (
                                pl.col("volume").cast(pl.Float64)
                                - pl.col("taker_buy_base_volume").cast(pl.Float64)
                            )
                            / (pl.col("volume").cast(pl.Float64) + epsilon)
                        )
                        .otherwise(None)
                        .clip(0.0, 1.0)
                        .alias("taker_sell_ratio"),
                        pl.when(pl.col("volume") > 0)
                        .then(
                            (
                                2.0 * pl.col("taker_buy_base_volume").cast(pl.Float64)
                                - pl.col("volume").cast(pl.Float64)
                            )
                            / (pl.col("volume").cast(pl.Float64) + epsilon)
                        )
                        .otherwise(None)
                        .clip(-1.0, 1.0)
                        .alias("aggression_delta_normalized"),
                    ]
                )
                for window in (5, 20, 50):
                    df = df.with_columns(
                        [
                            pl.col("taker_buy_ratio")
                            .rolling_mean(window_size=window)
                            .alias(f"taker_buy_ratio_mean_{window}"),
                            pl.col("taker_buy_ratio")
                            .rolling_std(window_size=window, min_samples=2)
                            .alias(f"taker_buy_ratio_std_{window}"),
                            pl.col("aggression_delta_normalized")
                            .rolling_mean(window_size=window)
                            .alias(f"aggression_delta_mean_{window}"),
                            pl.col("aggression_delta_normalized")
                            .rolling_std(window_size=window, min_samples=2)
                            .alias(f"aggression_delta_std_{window}"),
                        ]
                    )
                aggression_lag_cols = [
                    pl.col(metric).shift(lag).alias(f"{metric}_lag_{lag}")
                    for metric in (
                        "taker_buy_ratio",
                        "taker_sell_ratio",
                        "aggression_delta_normalized",
                    )
                    for lag in (1, 2)
                ]
                aggression_roll_cols = [
                    pl.col(metric)
                    .rolling_mean(window_size=window)
                    .alias(f"{metric}_sma_{window}")
                    for metric in (
                        "taker_buy_ratio",
                        "taker_sell_ratio",
                        "aggression_delta_normalized",
                    )
                    for window in (3, 5)
                ]
                df = df.with_columns(aggression_lag_cols + aggression_roll_cols)
                df = df.with_columns(
                    [
                        (
                            pl.col("aggression_delta_mean_5")
                            - pl.col("aggression_delta_mean_20")
                        ).alias("aggression_delta_momentum_5"),
                        (
                            pl.col("aggression_delta_mean_20")
                            - pl.col("aggression_delta_mean_50")
                        ).alias("aggression_delta_momentum_20"),
                        (
                            pl.col("aggression_delta_normalized")
                            - pl.col("aggression_delta_normalized_lag_1")
                        ).alias("aggression_delta_normalized_delta"),
                    ]
                )
                aggression_feature_cols = [
                    "taker_buy_ratio",
                    "taker_sell_ratio",
                    "aggression_delta_normalized",
                    *[
                        f"{base}_{stat}_{window}"
                        for base, stat in (
                            ("taker_buy_ratio", "mean"),
                            ("taker_buy_ratio", "std"),
                            ("aggression_delta", "mean"),
                            ("aggression_delta", "std"),
                        )
                        for window in (5, 20, 50)
                    ],
                    "aggression_delta_momentum_5",
                    "aggression_delta_momentum_20",
                    *[
                        f"{metric}_lag_{lag}"
                        for metric in (
                            "taker_buy_ratio",
                            "taker_sell_ratio",
                            "aggression_delta_normalized",
                        )
                        for lag in (1, 2)
                    ],
                    *[
                        f"{metric}_sma_{window}"
                        for metric in (
                            "taker_buy_ratio",
                            "taker_sell_ratio",
                            "aggression_delta_normalized",
                        )
                        for window in (3, 5)
                    ],
                    "aggression_delta_normalized_delta",
                ]
            else:
                logger.warning(
                    "Taker volume columns are present but contain only nulls; "
                    "aggression features were skipped."
                )

        # 2. Stationarity: Fractional Differentiation FFD
        df = StationarityTransformer.transform_fractional_diff(
            df, value_col="close", d=self.d_fractional, output_col="frac_diff_close"
        )

        # 3. Technical: Volatilities & Volatility Percentile
        df = QuantitativeFeatures.parkinson_volatility(df, window=self.rolling_window, output_col="vol_parkinson")
        df = QuantitativeFeatures.garman_klass_volatility(df, window=self.rolling_window, output_col="vol_garman_klass")
        df = QuantitativeFeatures.volatility_percentile(df, vol_col="vol_parkinson", window=100, output_col="vol_parkinson_pct")

        # 4. Technical: Dynamic VWAP & Bands
        df = QuantitativeFeatures.dynamic_vwap_bands(df, window=self.rolling_window, num_std=2.0)

        # 5. Technical: ADX 14, EMA 200 Distance, Hurst 100
        df = QuantitativeFeatures.adx(df, period=14, output_col="adx_14")
        df = QuantitativeFeatures.ema_distance(df, span=200, price_col="close", output_col="ema_200_dist")
        df = QuantitativeFeatures.hurst_exponent(df, window=100, price_col="close", output_col="hurst_100")

        # 6. Technical: Adaptive RSI
        df = QuantitativeFeatures.rsi(df, period=14, output_col="rsi_14")
        df = QuantitativeFeatures.adaptive_rsi(df, base_period=14, vol_window=self.rolling_window, output_col="rsi_adaptive")
        df = QuantitativeFeatures.bollinger_percent_b(df, window=20, num_std=2.0, output_col="bb_percent_b")

        # 7. Technical: Stationary Alpha Features
        df = QuantitativeFeatures.stationary_alpha_features(df)
        df = QuantitativeFeatures.momentum_features(df)
        df = QuantitativeFeatures.volatility_and_band_features(df)
        df = QuantitativeFeatures.volume_flow_features(df, window=24)
        df = QuantitativeFeatures.return_moment_features(df, return_col="log_return", window=30)

        new_feature_cols = [
            *(f"roc_{period}" for period in (3, 6, 12, 24)),
            "tsi_25_13",
            "atr_ratio_14",
            "keltner_upper_dist",
            "keltner_lower_dist",
            "bb_width_z_30",
            "normalized_volume_trend_24",
            "obv_momentum_24",
            "volume_weighted_price_deviation_24",
            "return_skew_30",
            "return_kurtosis_30",
            "rsi_14",
            "bb_percent_b",
            *aggression_feature_cols,
        ]
        df = df.with_columns(
            [
                pl.when(pl.col(col).is_finite())
                .then(pl.col(col))
                .otherwise(None)
                .alias(col)
                for col in new_feature_cols
            ]
        )

        # Reject invalid numeric values in every numeric column. Null trade counts are
        # legitimate for providers that do not publish transaction counts.
        numeric_output_cols = [
            name for name, dtype in df.schema.items()
            if dtype.is_numeric()
            and name not in {
                "trades_count",
                "quote_volume",
                "taker_buy_base_volume",
                "taker_buy_quote_volume",
            }
        ]
        if numeric_output_cols:
            df = df.filter(
                pl.all_horizontal(
                    [pl.col(name).is_not_null() & pl.col(name).is_finite()
                     for name in numeric_output_cols]
                )
            )

        # Log null counts per column before drop_nulls
        null_counts = {col: df[col].null_count() for col in df.columns}
        logger.info(f"Null counts per column before drop_nulls: {null_counts}")

        # 8. Drop warmup rows using core feature subset
        feature_subset = [
            "close",
            "log_return",
            "rolling_z_close",
            "frac_diff_close",
            "vol_parkinson",
            "vol_garman_klass",
            "vol_parkinson_pct",
            "vwap_dist",
            "vwap_upper_1_dist",
            "vwap_lower_1_dist",
            "vwap_upper_2_dist",
            "vwap_lower_2_dist",
            "adx_14",
            "ema_200_dist",
            "hurst_100",
            "rsi_adaptive",
            "rsi_14",
            "bb_percent_b",
            "vol_ratio_6_24",
            "volume_momentum_24",
            "volume_price_trend",
            *new_feature_cols,
        ]
        valid_subset = [col for col in feature_subset if col in df.columns]

        initial_len = len(df)
        df = df.drop_nulls(subset=valid_subset).drop_nans(subset=valid_subset)
        dropped_len = initial_len - len(df)

        logger.success(
            f"FeaturePipeline successfully completed. "
            f"Retained {len(df)} rows (dropped {dropped_len} warmup rows)."
        )
        return df
