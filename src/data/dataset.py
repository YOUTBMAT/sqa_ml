"""Dataset builder module combining features, triple barrier labels, and sample weights."""

from pathlib import Path
import pandas as pd
import polars as pl
from config.settings import settings
from src.data.parquet_io import read_parquet_safe, write_parquet_atomic
from src.features.storage import FeatureStorage
from src.labeling.triple_barrier import TripleBarrierLabeler
from src.labeling.sample_weights import SampleWeights
from src.utils.logger import logger

DATASET_REQUIRED_COLUMNS = ["timestamp", "t1", "sample_weight"]


class DatasetBuilder:
    """Builder for assembling supervised machine learning training datasets with labels and sample weights."""

    def __init__(self, datasets_dir: str = "data/datasets") -> None:
        self.datasets_dir = Path(datasets_dir)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.feature_storage = FeatureStorage()

    def _get_dataset_filepath(self, symbol: str, timeframe: str) -> Path:
        """Sanitize symbol and return dataset parquet file path."""
        sanitized_symbol = symbol.replace("/", "_").replace("-", "_").lower()
        filename = f"{sanitized_symbol}_{timeframe}_dataset.parquet"
        return self.datasets_dir / filename

    def build_dataset(
        self,
        symbol: str,
        timeframe: str,
        pt_sl: list[float] = settings.PT_SL_RATIO,
        num_bars: int | None = None,
        *,
        max_holding_hours: int | None = None,
    ) -> pl.DataFrame:
        """Build supervised ML dataset for a given symbol and timeframe.

        Steps:
        1. Load feature matrix from Parquet via FeatureStorage.
        2. Apply TripleBarrierLabeler to compute labels, returns, and barrier types.
        3. Compute sample concurrency, uniqueness, and sample weights via SampleWeights.
        4. Combine everything into a unified Polars DataFrame.
        """
        logger.info(f"Building ML dataset for {symbol} ({timeframe})...")

        # 1. Load features
        df_features = self.feature_storage.load_features(symbol, timeframe)
        if df_features.is_empty():
            logger.warning(f"No features found for {symbol} ({timeframe}). Cannot build dataset.")
            return pl.DataFrame()

        # 2. Compute Triple Barrier Labels
        df_labeled = TripleBarrierLabeler.get_labels(
            df_features,
            pt_sl=pt_sl,
            num_bars=settings.TBM_NUM_BARS if num_bars is None else num_bars,
            max_holding_hours=max_holding_hours,
            timeframe=timeframe,
            volatility_window=settings.TBM_VOLATILITY_WINDOW,
            use_rolling_volatility=True,
            event_filter=True,
            event_zscore_window=settings.EVENT_FILTER_WINDOW,
            event_z_threshold=settings.EVENT_FILTER_Z_THRESHOLD,
        )
        if df_labeled.is_empty():
            logger.warning(f"Labeling produced empty dataset for {symbol} ({timeframe}).")
            return pl.DataFrame()

        # 3. Compute Sample Weights & Uniqueness
        pdf = df_labeled.to_pandas()
        pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
        pdf = pdf.set_index("timestamp").sort_index()

        # Compute raw weights only. Their normalization is performed by the
        # trainer after each walk-forward split has selected its train window.
        bar_idx = pd.DatetimeIndex(
            pd.to_datetime(df_features["timestamp"].to_pandas())
        ).sort_values()
        barrier_events = pd.DataFrame({"t1": pd.to_datetime(pdf["t1"])}, index=pdf.index)
        num_co = SampleWeights.get_num_co_events(bar_idx, barrier_events)
        uniqueness = SampleWeights.get_sample_uniqueness(barrier_events, num_co)
        pdf["sample_uniqueness"] = uniqueness
        pdf["sample_weight"] = SampleWeights.get_sample_weights(
            barrier_events,
            uniqueness,
            pdf["target_return"],
        )
        pdf = pdf.reset_index()

        # 4. Convert back to Polars
        result_df = pl.from_pandas(pdf)
        logger.success(f"Successfully built dataset for {symbol} with {len(result_df)} samples.")
        return result_df

    def load_or_build(self, symbol: str, timeframe: str) -> pl.DataFrame:
        """Load the persisted dataset, building and saving it first when missing."""
        df = self.load_dataset(symbol, timeframe)
        if df.is_empty():
            logger.info(f"Dataset for {symbol} ({timeframe}) not found. Building it...")
            df = self.build_dataset(symbol, timeframe)
            self.save_dataset(df, symbol, timeframe)
        return df

    def save_dataset(self, df: pl.DataFrame, symbol: str, timeframe: str) -> Path:
        """Persist training dataset to Apache Parquet format with snappy compression."""
        if df.is_empty():
            logger.warning(f"Empty dataset for {symbol} ({timeframe}) not saved.")
            return self._get_dataset_filepath(symbol, timeframe)

        filepath = self._get_dataset_filepath(symbol, timeframe)
        logger.info(f"Saving dataset with {len(df)} samples to {filepath}...")

        write_parquet_atomic(df, filepath, DATASET_REQUIRED_COLUMNS)
        logger.success(f"Successfully saved dataset to {filepath}")
        return filepath

    def load_dataset(self, symbol: str, timeframe: str) -> pl.DataFrame:
        """Load persisted training dataset from Apache Parquet file."""
        filepath = self._get_dataset_filepath(symbol, timeframe)
        logger.info(f"Loading dataset from {filepath}...")
        df = read_parquet_safe(filepath, DATASET_REQUIRED_COLUMNS)
        if df.is_empty():
            logger.warning(f"Dataset file not found at {filepath}")
            return df
        logger.success(f"Loaded {len(df)} samples from {filepath}")
        return df
