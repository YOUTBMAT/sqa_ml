"""Causal Hidden Markov Model market-regime feature."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.preprocessing import StandardScaler

from src.utils.logger import logger


class DegenerateTransitionError(ValueError):
    """Raised when a fitted HMM has unusable transition probabilities."""


@dataclass
class HMMFitDiagnostics:
    """Counts of rolling HMM refits so fallbacks are observable, not silent."""

    attempts: int = 0
    failures: int = 0
    nonconverged: int = 0
    degenerate_transitions: int = 0


@contextmanager
def _quiet_hmmlearn_numpy_deprecation() -> Iterator[None]:
    """Hide only hmmlearn's own NumPy 2.5 shape-setting deprecation (third-party code)."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Setting the shape on a NumPy array",
            category=DeprecationWarning,
            module=r"hmmlearn\.",
        )
        yield


class MarketRegimeHMM:
    """Infer low-, medium-, and high-volatility regimes without look-ahead."""

    CHOPPY_REGIME = 0

    def __init__(
        self,
        n_components: int = 3,
        window: int = 500,
        min_history: int = 100,
        refit_interval: int = 24,
        random_state: int = 42,
        n_iter: int = 100,
    ) -> None:
        if n_components != 3:
            raise ValueError("MarketRegimeHMM requires exactly three components.")
        if window < min_history or min_history < 2:
            raise ValueError("window must be >= min_history >= 2.")
        if refit_interval < 1:
            raise ValueError("refit_interval must be positive.")
        self.n_components = n_components
        self.window = window
        self.min_history = min_history
        self.refit_interval = refit_interval
        self.random_state = random_state
        self.n_iter = n_iter
        self.min_covar = 1e-3
        self.variance_floor = 1e-10
        self.noise_scale = 1e-5
        self.diagnostics = HMMFitDiagnostics()

    @staticmethod
    def _ordered_state_labels(model: object) -> dict[int, int]:
        """Map the lowest-volatility state to the choppy regime zero."""
        means = np.asarray(model.means_, dtype=float)
        order = np.argsort(means[:, 1])
        return {int(state): int(label) for label, state in enumerate(order)}

    @staticmethod
    def _validate_transition_matrix(model: object) -> None:
        """Reject fits with NaN, negative or zero-sum transition rows (unvisited states)."""
        transition = np.asarray(model.transmat_, dtype=float)
        if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
            raise ValueError("HMM transition matrix must be square.")
        row_sums = transition.sum(axis=1)
        if not np.isfinite(transition).all() or (transition < 0).any() or (row_sums <= 0).any():
            raise DegenerateTransitionError("HMM transition matrix has invalid rows.")
        model.transmat_ = transition / row_sums[:, None]

    def transform(
        self,
        log_returns: np.ndarray,
        volatility: np.ndarray,
    ) -> np.ndarray:
        """Return causal regime labels aligned with the input observations."""
        returns = np.asarray(log_returns, dtype=float)
        vols = np.asarray(volatility, dtype=float)
        if returns.ndim != 1 or vols.ndim != 1 or len(returns) != len(vols):
            raise ValueError("log_returns and volatility must be equal-length 1D arrays.")

        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            logger.warning(
                "hmmlearn is not installed; using neutral regime 0 until the "
                "dependency is installed."
            )
            return np.zeros(len(returns), dtype=np.int8)

        self.diagnostics = HMMFitDiagnostics()
        regimes = np.zeros(len(returns), dtype=np.int8)
        model = None
        scaler = None
        state_labels: dict[int, int] = {}
        last_fit_attempt = -self.refit_interval

        for timestamp in range(len(returns)):
            if timestamp + 1 < self.min_history:
                continue
            if timestamp - last_fit_attempt < self.refit_interval:
                try:
                    if model is not None and scaler is not None:
                        observation = scaler.transform(
                            np.array([[returns[timestamp], vols[timestamp]]])
                        )
                        with _quiet_hmmlearn_numpy_deprecation():
                            state = int(model.predict(observation)[0])
                        regimes[timestamp] = state_labels.get(
                            state, regimes[timestamp - 1]
                        )
                except (ValueError, RuntimeError, IndexError):
                    regimes[timestamp] = regimes[timestamp - 1]
                continue

            start = max(0, timestamp + 1 - self.window)
            history = np.column_stack((returns[start : timestamp + 1], vols[start : timestamp + 1]))
            finite_rows = np.isfinite(history).all(axis=1)
            history = history[finite_rows]
            if len(history) < self.min_history:
                regimes[timestamp] = regimes[timestamp - 1]
                continue

            last_fit_attempt = timestamp
            self.diagnostics.attempts += 1
            try:
                raw_variances = np.var(history, axis=0)
                if np.any(raw_variances <= self.variance_floor):
                    rng = np.random.default_rng(self.random_state + timestamp)
                    history = history + rng.normal(
                        0.0, self.noise_scale, size=history.shape
                    )

                candidate_scaler = StandardScaler()
                scaled_history = candidate_scaler.fit_transform(history)
                candidate = GaussianHMM(
                    n_components=self.n_components,
                    covariance_type="diag",
                    min_covar=self.min_covar,
                    n_iter=self.n_iter,
                    random_state=self.random_state,
                )
                with _quiet_hmmlearn_numpy_deprecation():
                    candidate.fit(scaled_history)
                    if not candidate.monitor_.converged:
                        self.diagnostics.nonconverged += 1
                        raise RuntimeError("GaussianHMM did not converge.")
                    self._validate_transition_matrix(candidate)
                    labels = self._ordered_state_labels(candidate)
                    state = int(candidate.predict(scaled_history[-1:].copy())[0])
                model = candidate
                scaler = candidate_scaler
                state_labels = labels
                regimes[timestamp] = state_labels.get(state, regimes[timestamp - 1])
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                self.diagnostics.failures += 1
                if isinstance(exc, DegenerateTransitionError):
                    self.diagnostics.degenerate_transitions += 1
                logger.warning(
                    f"HMM regime fit failed at position {timestamp}; "
                    f"retaining previous regime: {exc}"
                )
                regimes[timestamp] = regimes[timestamp - 1]

        if self.diagnostics.failures:
            logger.warning(f"HMM refit fallbacks: {self.diagnostics}")
        return regimes

    def add_regime(
        self,
        df: pl.DataFrame,
        return_col: str = "log_return",
        output_col: str = "regime",
    ) -> pl.DataFrame:
        """Add the causal regime feature to a Polars DataFrame."""
        if return_col not in df.columns:
            raise ValueError(f"Missing return column: {return_col}")
        returns = df.get_column(return_col).to_numpy()
        volatility = (
            df.get_column(return_col)
            .rolling_std(window_size=self.min_history, min_samples=2)
            .to_numpy()
        )
        regimes = self.transform(returns, volatility)
        return df.with_columns(pl.Series(output_col, regimes, dtype=pl.Int8))
