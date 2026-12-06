"""LightGBM trainer with causal triple-barrier binary success labeling."""

import json
import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score
from pathlib import Path
from config.settings import settings
from src.labeling.sample_weights import SampleWeights
from src.utils.logger import logger


class QuantModelTrainer:
    """Trainer wrapper for LightGBM Classifier tailored for binary meta-labeling."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        num_leaves: int | None = None,
        min_child_samples: int | None = None,
        learning_rate: float | None = None,
        subsample: float | None = None,
        colsample_bytree: float | None = None,
        random_state: int = 42,
        optuna_n_trials: int = 50,
        optuna_splits: int = 3,
    ) -> None:
        params = settings.MODEL_PARAMS.copy()
        if max_depth is not None:
            params["max_depth"] = max_depth
        if num_leaves is not None:
            params["num_leaves"] = num_leaves
        if min_child_samples is not None:
            params["min_child_samples"] = min_child_samples
        if learning_rate is not None:
            params["learning_rate"] = learning_rate
        if subsample is not None:
            params["subsample"] = subsample
        if colsample_bytree is not None:
            params["colsample_bytree"] = colsample_bytree

        self.model = LGBMClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            objective="binary",
            metric="binary_logloss",
            verbose=-1,
            **params,
        )
        self.feature_cols: list[str] = []
        self.random_state = random_state
        self.optuna_n_trials = optuna_n_trials
        self.optuna_splits = optuna_splits

    @staticmethod
    def _normalized_weights(pdf: pd.DataFrame, weight_col: str) -> np.ndarray:
        """Return finite weights normalized within the supplied training fold."""
        weights = pdf[weight_col].astype(float).fillna(0.0)
        mean = float(weights.mean())
        if not np.isfinite(mean) or mean <= 0:
            return np.ones(len(pdf), dtype=float)
        return (weights / mean).to_numpy()

    @staticmethod
    def _profit_factor_objective_score(
        returns: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
    ) -> float:
        """Score validation predictions using the same return-based edge as the safety gate."""
        active = np.isfinite(probabilities) & (probabilities >= threshold) & np.isfinite(returns)
        selected_returns = returns[active]
        if len(selected_returns) == 0:
            return -1.0
        gross_profit = float(selected_returns[selected_returns > 0].sum())
        gross_loss = float(-selected_returns[selected_returns < 0].sum())
        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else (float("inf") if gross_profit > 0 else 0.0)
        )
        bounded_pf = min(profit_factor, 10.0) if np.isfinite(profit_factor) else 10.0
        win_rate = float((selected_returns > 0).mean())
        trade_factor = min(1.0, len(selected_returns) / 20.0)
        return float((0.7 * (bounded_pf / 10.0) + 0.3 * win_rate) * trade_factor)

    def optimize_hyperparameters(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        target_col: str = "target_label",
        weight_col: str = "sample_weight",
        n_splits: int | None = None,
    ) -> dict[str, float | int]:
        """Tune LightGBM only on nested temporal folds of the supplied training data."""
        if self.optuna_n_trials <= 0 or "target_return" not in df.columns:
            return {}

        try:
            import optuna
        except ImportError:
            logger.warning("Optuna is not installed; using configured LightGBM parameters.")
            return {}

        from src.validation.cross_validation import PurgedGroupTimeSeriesSplit

        required = list(dict.fromkeys(feature_cols + [target_col, "target_return"]))
        optional = [weight_col, "timestamp", "t1"]
        columns = [column for column in required + optional if column in df.columns]
        pdf = df.select(columns).to_pandas().dropna(subset=required)
        if len(pdf) < 20 or pdf[target_col].nunique() < 2:
            return {}
        if "timestamp" not in pdf.columns:
            logger.warning("Optuna requires an explicit timestamp column; skipping optimization.")
            return {}

        split_count = n_splits or self.optuna_splits
        if len(pdf) < split_count * 2:
            return {}
        splitter = PurgedGroupTimeSeriesSplit(n_splits=split_count, pct_embargo=0.01)
        inner_folds = [
            (train_idx, validation_idx)
            for train_idx, validation_idx in splitter.split(pdf)
            if len(train_idx) > 0 and len(validation_idx) > 0
        ]
        if not inner_folds:
            return {}

        base_params = settings.MODEL_PARAMS.copy()
        base_params.pop("colsample_bytree", None)
        base_params["n_estimators"] = int(self.model.get_params()["n_estimators"])

        def objective(trial: "optuna.Trial") -> float:
            params = {
                **base_params,
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 63),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "colsample_bytree": trial.suggest_float("feature_fraction", 0.5, 1.0),
                "min_child_samples": trial.suggest_int("min_data_in_leaf", 10, 40),
                "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
                "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            }
            scores: list[float] = []
            for train_idx, validation_idx in inner_folds:
                train_pdf = pdf.iloc[train_idx]
                validation_pdf = pdf.iloc[validation_idx]
                if train_pdf[target_col].nunique() < 2:
                    continue
                model = LGBMClassifier(
                    objective="binary",
                    metric="binary_logloss",
                    random_state=self.random_state,
                    verbose=-1,
                    **params,
                )
                fit_kwargs = {}
                if weight_col in train_pdf.columns:
                    fit_kwargs["sample_weight"] = self._normalized_weights(train_pdf, weight_col)
                model.fit(train_pdf[feature_cols], train_pdf[target_col].astype(int), **fit_kwargs)
                probabilities = model.predict_proba(validation_pdf[feature_cols])[:, 1]
                scores.append(
                    self._profit_factor_objective_score(
                        validation_pdf["target_return"].to_numpy(dtype=float), probabilities
                    )
                )
            return float(np.mean(scores)) if scores else -1.0

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(objective, n_trials=self.optuna_n_trials, show_progress_bar=False)
        best = study.best_params
        optimized = {
            "learning_rate": float(best["learning_rate"]),
            "num_leaves": int(best["num_leaves"]),
            "max_depth": int(best["max_depth"]),
            "colsample_bytree": float(best["feature_fraction"]),
            "min_child_samples": int(best["min_data_in_leaf"]),
            "lambda_l1": float(best["lambda_l1"]),
            "lambda_l2": float(best["lambda_l2"]),
        }
        self.model.set_params(**optimized)
        logger.info(
            "Optuna selected temporal-fold LightGBM parameters "
            f"(trials={self.optuna_n_trials}, score={study.best_value:.4f})."
        )
        return optimized

    @staticmethod
    def configured_feature_cols(
        available_cols: list[str], selected_features_path: str | Path | None = None
    ) -> list[str]:
        """Resolve available model features from selection output or project defaults."""
        path = (
            Path(selected_features_path)
            if selected_features_path is not None
            else Path(__file__).resolve().parents[2] / "config" / "selected_features.json"
        )
        configured = settings.MODEL_FEATURES
        if path.exists():
            try:
                with path.open(encoding="utf-8") as feature_file:
                    selected = json.load(feature_file)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} is not valid JSON: {exc}") from exc
            if not isinstance(selected, list) or not all(
                isinstance(feature, str) for feature in selected
            ):
                raise ValueError(f"{path} must contain a JSON array of feature names.")
            if not selected:
                raise ValueError(f"{path} does not contain any selected features.")
            if len(set(selected)) != len(selected):
                raise ValueError(f"{path} contains duplicate feature names.")
            configured = selected
        missing = [feature for feature in configured if feature not in available_cols]
        if missing:
            raise ValueError(f"Configured model features are missing from data: {missing}")
        return list(configured)

    def train(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        target_col: str = "target_label",
        weight_col: str = "sample_weight",
    ) -> dict:
        """Train LightGBM binary classifier with sample weights and evaluate performance metrics."""
        logger.info(f"Training LightGBM binary model on {len(df)} samples using {len(feature_cols)} features...")
        self.feature_cols = feature_cols

        required_cols = feature_cols + [target_col]
        optional_weight_cols = [weight_col, "timestamp", "t1", "target_return"]
        selected_cols = list(dict.fromkeys(required_cols + optional_weight_cols))
        available_cols = [column for column in selected_cols if column in df.columns]
        pdf = df.select(available_cols).to_pandas()
        pdf = pdf.dropna(subset=required_cols)

        X = pdf[feature_cols]
        y = pdf[target_col].astype(int)
        if {"timestamp", "t1", "target_return"}.issubset(pdf.columns):
            timestamps = pd.to_datetime(pdf["timestamp"])
            events = pd.DataFrame(
                {"t1": pd.to_datetime(pdf["t1"])},
                index=timestamps,
            )
            concurrency = SampleWeights.get_num_co_events(
                SampleWeights.event_bar_grid(events), events
            )
            uniqueness = SampleWeights.get_sample_uniqueness(events, concurrency)
            weights = SampleWeights.get_sample_weights(
                events,
                uniqueness,
                pdf["target_return"].set_axis(timestamps),
            ).reset_index(drop=True)
        else:
            weights = pd.Series(self._normalized_weights(pdf, weight_col), index=pdf.index)
        weight_mean = float(weights.mean())
        if not np.isfinite(weight_mean) or weight_mean <= 0:
            weights = pd.Series(1.0, index=pdf.index, dtype=float)
        else:
            weights = weights / weight_mean

        if len(X) == 0:
            raise ValueError("Training dataset is empty after removing nulls.")

        self.model.fit(X, y, sample_weight=weights)

        preds_proba = self.model.predict_proba(X)
        preds_class = self.model.predict(X)

        acc = accuracy_score(y, preds_class)
        loss = log_loss(y, preds_proba, labels=[0, 1]) if preds_proba.shape[1] == 2 else float("nan")
        # Undefined (single-class) AUC is reported as NaN, never as a plausible-looking score.
        auc = roc_auc_score(y, preds_proba[:, 1]) if y.nunique() > 1 else float("nan")

        metrics = {
            "accuracy": float(acc),
            "log_loss": float(loss),
            "roc_auc": float(auc),
            "train_samples": int(len(X)),
        }

        logger.success(f"Model training completed successfully. Metrics: {metrics}")
        return metrics

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importance ranking based on split and gain."""
        if not self.feature_cols:
            return pd.DataFrame()

        importances_gain = self.model.booster_.feature_importance(importance_type="gain")
        importances_split = self.model.booster_.feature_importance(importance_type="split")

        fi_df = pd.DataFrame(
            {
                "feature": self.feature_cols,
                "importance_gain": importances_gain,
                "importance_split": importances_split,
            }
        )
        fi_df = fi_df.sort_values(by="importance_gain", ascending=False).reset_index(drop=True)
        return fi_df

    def predict_proba(self, df: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
        """Predict binary class probabilities for new data."""
        pdf = df.select(feature_cols).to_pandas()
        return self.model.predict_proba(pdf)

    @staticmethod
    def oos_roc_auc(df: pl.DataFrame, oos_probs: np.ndarray, target_col: str = "target_label") -> float:
        """ROC AUC over the rows that were actually scored out-of-sample (NaN when undefined)."""
        scored = ~np.isnan(oos_probs[:, 1]) & df[target_col].is_not_null().to_numpy()
        y_true = df[target_col].to_numpy()[scored]
        if scored.sum() == 0 or len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, oos_probs[scored, 1]))

    def cross_val_predict_walk_forward(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        target_col: str = "target_label",
        weight_col: str = "sample_weight",
        n_splits: int = 5,
        pct_embargo: float = 0.01,
    ) -> np.ndarray:
        """Perform Purged Walk-Forward Cross-Validation and return binary OOS probabilities."""
        logger.info(f"Performing Walk-Forward Cross-Validation predictions ({n_splits} splits, embargo={pct_embargo})...")
        from src.validation.cross_validation import PurgedGroupTimeSeriesSplit

        cv = PurgedGroupTimeSeriesSplit(n_splits=n_splits, pct_embargo=pct_embargo)
        full = df.to_pandas()

        # Rows never scored out-of-sample stay NaN: the first fold has no history, and unresolved
        # rows (null label, null t1 or null features) are excluded from CV and never scored.
        oos_probs = np.full((len(full), 2), np.nan)
        required = [column for column in feature_cols + [target_col, "t1"] if column in full.columns]
        eligible = np.flatnonzero(full[required].notna().all(axis=1).to_numpy())
        if len(eligible) < len(full):
            logger.warning(f"{len(full) - len(eligible)} unresolved rows excluded from walk-forward scoring.")
        pdf = full.iloc[eligible].reset_index(drop=True)

        for fold, (train_idx, test_idx) in enumerate(cv.split(pdf)):
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            if pdf[target_col].iloc[train_idx].nunique() < 2:
                logger.warning(f"Fold {fold + 1}: training labels have a single class; fold left unscored.")
                continue

            fold_trainer = QuantModelTrainer()
            fold_trainer.model = clone(self.model)
            fold_df = pl.from_pandas(pdf.iloc[train_idx])
            fold_trainer.optimize_hyperparameters(
                fold_df,
                feature_cols=feature_cols,
                target_col=target_col,
                weight_col=weight_col,
            )
            fold_trainer.train(
                fold_df,
                feature_cols=feature_cols,
                target_col=target_col,
                weight_col=weight_col,
            )
            oos_probs[eligible[test_idx]] = fold_trainer.predict_proba(
                pl.from_pandas(pdf.iloc[test_idx]), feature_cols=feature_cols
            )
            if fold_trainer.model.get_params() != self.model.get_params():
                self.model = clone(fold_trainer.model)

        scored = int((~np.isnan(oos_probs[:, 1])).sum())
        if scored == 0:
            logger.warning("Walk-Forward produced no out-of-sample predictions.")
        else:
            logger.success(f"Walk-Forward OOS binary probability predictions completed ({scored}/{len(full)} scored).")
        return oos_probs
