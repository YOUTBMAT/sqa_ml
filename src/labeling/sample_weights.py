"""Sample weights and concurrency uniqueness module (Marcos López de Prado)."""

import pandas as pd
import numpy as np
from src.utils.logger import logger


class SampleWeights:
    """Class for computing sample concurrency, uniqueness, and return-weighted sample weights."""

    @staticmethod
    def get_num_co_events(close_idx: pd.DatetimeIndex, barrier_events: pd.DataFrame) -> pd.Series:
        """Compute the number of concurrent active events at each timestamp t.

        barrier_events columns required:
        - index: start timestamp (t0)
        - t1: end/touch timestamp (t1)
        """
        logger.info("Computing concurrent active events...")
        if not close_idx.is_monotonic_increasing or close_idx.has_duplicates:
            raise ValueError("close_idx must be sorted and unique.")
        timestamps = pd.DatetimeIndex(pd.to_datetime(close_idx))
        starts = timestamps.searchsorted(
            pd.DatetimeIndex(barrier_events.index), side="left"
        )
        ends = timestamps.searchsorted(
            pd.DatetimeIndex(pd.to_datetime(barrier_events["t1"])),
            side="right",
        )
        valid = (
            ~pd.isna(barrier_events["t1"]).to_numpy()
            & (starts < ends)
            & (starts < len(timestamps))
        )
        delta = np.zeros(len(timestamps) + 1, dtype=float)
        np.add.at(delta, starts[valid], 1.0)
        np.add.at(delta, np.minimum(ends[valid], len(timestamps)), -1.0)
        return pd.Series(np.cumsum(delta[:-1]), index=close_idx)

    @staticmethod
    def get_sample_uniqueness(barrier_events: pd.DataFrame, num_co_events: pd.Series) -> pd.Series:
        """Compute average uniqueness for each sample over its lifespan [t0, t1]."""
        logger.info("Computing sample uniqueness...")
        if not num_co_events.index.is_monotonic_increasing:
            raise ValueError("num_co_events must be sorted by timestamp.")
        timestamps = pd.DatetimeIndex(num_co_events.index)
        values = num_co_events.to_numpy(dtype=float)
        starts = timestamps.searchsorted(
            pd.DatetimeIndex(barrier_events.index), side="left"
        )
        ends = timestamps.searchsorted(
            pd.DatetimeIndex(pd.to_datetime(barrier_events["t1"])),
            side="right",
        )
        valid = ~pd.isna(barrier_events["t1"]).to_numpy()
        clipped_starts = np.clip(starts, 0, len(values))
        clipped_ends = np.clip(ends, 0, len(values))
        inverse = np.divide(
            1.0,
            values,
            out=np.zeros_like(values, dtype=float),
            where=values > 0,
        )
        prefix_sum = np.concatenate(([0.0], np.cumsum(inverse)))
        prefix_count = np.arange(len(values) + 1, dtype=float)
        sums = prefix_sum[clipped_ends] - prefix_sum[clipped_starts]
        counts = prefix_count[clipped_ends] - prefix_count[clipped_starts]
        result = np.divide(
            sums,
            counts,
            out=np.ones_like(sums, dtype=float),
            where=counts > 0,
        )
        result[(counts > 0) & (sums == 0)] = 1.0
        result[~valid] = 1.0
        return pd.Series(result, index=barrier_events.index).fillna(1.0)

    @classmethod
    def get_sample_weights(
        cls, barrier_events: pd.DataFrame, uniqueness: pd.Series, target_returns: pd.Series
    ) -> pd.Series:
        """Compute raw sample weights without cross-window normalization."""
        if not barrier_events.index.equals(uniqueness.index):
            raise ValueError("barrier_events and uniqueness must have identical indexes.")
        if not barrier_events.index.equals(target_returns.index):
            raise ValueError("barrier_events and target_returns must have identical indexes.")

        logger.info("Computing raw sample weights...")
        return (
            uniqueness.astype(float)
            * target_returns.abs().astype(float)
        ).replace([float("inf"), float("-inf")], pd.NA).fillna(0.0)
