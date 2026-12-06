"""Meta-Labeling and Triple Barrier Method labeling module (Marcos López de Prado) unified with ATR and settings."""

import numpy as np
import pandas as pd
import polars as pl
from config.settings import settings
from src.labeling.barriers import (
    atr,
    bars_to_hours,
    rolling_volatility,
    simulate_trade,
    simulate_volatility_trade,
    timeframe_to_seconds,
)
from src.utils.logger import logger


def aggression_event_mask(
    aggression: pd.Series, window: int, threshold: float
) -> np.ndarray:
    """Flag bars whose trailing Z-score of aggression reaches the threshold.

    Uses only the current and past ``window`` bars. Windows with NaNs, too little
    history or (near-)zero dispersion are never scored.
    """
    rolling = aggression.rolling(window, min_periods=window)
    mean, std = rolling.mean(), rolling.std()
    scale = std.where(std > 1e-12 * (1.0 + mean.abs()))
    return ((aggression - mean) / scale).abs().ge(threshold).fillna(False).to_numpy(dtype=bool)


class TripleBarrierLabeler:
    """Implementation of Meta-Labeling and Triple Barrier Method for financial ML."""

    @staticmethod
    def get_primary_signal(df: pd.DataFrame) -> pd.Series:
        """Compute primary signal based on Volatility Squeeze & Breakout.

        Squeeze: vol_ratio_6_24 < 0.75
        LONG (+1): squeeze & vwap_upper_1_dist > 0
        SHORT (-1): squeeze & vwap_lower_1_dist < 0
        NEUTRAL (0): otherwise
        """
        close = df["close"]
        vol_ratio = df["vol_ratio_6_24"] if "vol_ratio_6_24" in df.columns else pd.Series(0.5, index=df.index)

        if "vwap_upper_1_dist" in df.columns:
            long_breakout = df["vwap_upper_1_dist"] > 0
            short_breakout = df["vwap_lower_1_dist"] < 0
        else:
            vwap = df["vwap"] if "vwap" in df.columns else close
            std = close.rolling(20).std().fillna(1.0)
            long_breakout = close > vwap + std
            short_breakout = close < vwap - std

        vol_squeeze = vol_ratio < 0.75

        signal = np.zeros(len(df), dtype=int)
        signal[vol_squeeze & long_breakout] = 1
        signal[vol_squeeze & short_breakout] = -1
        return pd.Series(signal, index=df.index)

    @classmethod
    def get_labels(
        cls,
        df: pl.DataFrame,
        pt_sl: list[float] = settings.PT_SL_RATIO,
        num_bars: int | None = None,
        *,
        max_holding_hours: int | None = None,
        volatility_window: int | None = None,
        timeframe: str | None = None,
        use_rolling_volatility: bool = False,
        event_filter: bool = False,
        event_zscore_window: int | None = None,
        event_z_threshold: float | None = None,
    ) -> pl.DataFrame:
        """Label every primary-signal bar with the shared barrier simulator.

        Output keeps only signal bars whose outcome is resolved, with columns:
        primary_signal, target_label (1 = take profit hit first), target_return (gross barrier return),
        barrier_touched ("tp"/"sl"/"t1") and t1 (actual exit timestamp, used for purging and concurrency).
        """
        if num_bars is not None and max_holding_hours is not None:
            if timeframe is None and num_bars != max_holding_hours:
                raise ValueError("num_bars and max_holding_hours must match when both are provided.")
            if timeframe is not None:
                expected_hours = bars_to_hours(num_bars, timeframe)
                if max_holding_hours != expected_hours:
                    raise ValueError("num_bars and max_holding_hours must describe the same duration.")
        if max_holding_hours is not None:
            holding_hours = max_holding_hours
        elif num_bars is not None and timeframe is not None:
            holding_hours = bars_to_hours(num_bars, timeframe)
        else:
            holding_hours = num_bars
        if holding_hours is None:
            holding_hours = settings.MAX_HOLD_HOURS
        if isinstance(holding_hours, bool) or not isinstance(holding_hours, int) or holding_hours < 1:
            raise ValueError("max_holding_hours must be a positive integer.")
        if volatility_window is None:
            volatility_window = settings.TBM_VOLATILITY_WINDOW
        if isinstance(volatility_window, bool) or not isinstance(volatility_window, int) or volatility_window < 2:
            raise ValueError("volatility_window must be at least 2.")
        if event_zscore_window is None:
            event_zscore_window = settings.EVENT_FILTER_WINDOW
        if isinstance(event_zscore_window, bool) or not isinstance(event_zscore_window, int) or event_zscore_window < 2:
            raise ValueError("event_zscore_window must be at least 2.")
        if event_z_threshold is None:
            event_z_threshold = settings.EVENT_FILTER_Z_THRESHOLD
        if not np.isfinite(event_z_threshold) or event_z_threshold <= 0:
            raise ValueError("event_z_threshold must be finite and positive.")

        logger.info("Starting Meta-Labeling pipeline...")
        if df.is_empty():
            return df
        if "timestamp" not in df.columns:
            raise ValueError("DataFrame must contain a 'timestamp' column.")

        pdf = df.sort("timestamp").to_pandas()
        pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
        open_, high, low, close = (pdf[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close"))
        timestamps = pd.DatetimeIndex(pd.to_datetime(pdf["timestamp"]))
        volatility = rolling_volatility(pdf["close"], volatility_window).to_numpy()
        signals = cls.get_primary_signal(pdf).to_numpy()
        if event_filter:
            if "aggression_delta_normalized" not in pdf.columns:
                raise ValueError(
                    "Event-driven sampling requires the causal "
                    "'aggression_delta_normalized' feature."
                )
            aggression = pd.to_numeric(
                pdf["aggression_delta_normalized"], errors="coerce"
            )
            event_mask = aggression_event_mask(
                aggression, event_zscore_window, event_z_threshold
            )
            signals = np.where(event_mask, signals, 0)
            logger.info(
                f"Event filter retained {int(np.count_nonzero(signals))}/"
                f"{int(np.count_nonzero(cls.get_primary_signal(pdf).to_numpy()))} "
                f"primary-signal bars (window={event_zscore_window}, "
                f"|z|>={event_z_threshold:.2f})."
            )
        pt_mult, sl_mult = pt_sl

        if not use_rolling_volatility:
            rows: list[tuple[int, int, int, int, float, str]] = []
            atr_values = atr(pdf["high"], pdf["low"], pdf["close"], settings.ATR_PERIOD).to_numpy()
            for i in np.flatnonzero(signals):
                if not np.isfinite(atr_values[i]) or atr_values[i] <= 0:
                    continue
                outcome = simulate_trade(
                    open_, high, low, close, i, int(signals[i]), atr_values[i],
                    pt_mult, sl_mult, max_holding_hours=holding_hours, timestamps=timestamps,
                )
                if outcome is None:
                    continue
                ret = (outcome.exit_price - close[i]) / close[i] * signals[i]
                signed_label = 1 if outcome.barrier == "tp" else -1 if outcome.barrier == "sl" else 0
                rows.append((i, outcome.exit_idx, signed_label, int(signed_label == 1), ret, outcome.barrier))
        else:
            rows = []
            for i in np.flatnonzero(signals):
                if not np.isfinite(volatility[i]) or volatility[i] <= 0:
                    continue
                outcome = simulate_volatility_trade(
                    open_, high, low, close, i, int(signals[i]), volatility[i],
                    pt_mult, sl_mult, holding_hours, timestamps,
                )
                if outcome is None:
                    continue
                barrier = outcome.barrier
                resolved_idx = outcome.exit_idx
                ret = (outcome.exit_price - close[i]) / close[i] * signals[i]
                signed_label = 1 if barrier == "tp" else -1 if barrier == "sl" else 0
                rows.append((i, resolved_idx, signed_label, int(signed_label == 1), ret, barrier))


        if not rows:
            logger.warning("Meta-labeling produced no resolved signal records.")
            return pl.DataFrame()

        idx, exit_idx, signed_labels, labels, target_returns, barriers = zip(*rows)
        out = pdf.iloc[list(idx)].copy()
        out["primary_signal"] = signals[list(idx)]
        out["target_label"] = labels
        out["barrier_label"] = signed_labels
        out["target_return"] = target_returns
        out["barrier_touched"] = barriers
        out["t1"] = pdf["timestamp"].to_numpy()[list(exit_idx)]

        result_df = pl.from_pandas(out.reset_index(drop=True))
        logger.success(f"Meta-labeling complete. Produced {len(result_df)} active signal records.")
        return result_df
