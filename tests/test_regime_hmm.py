"""HMM regime robustness: degenerate transitions, non-convergence, labelling, causality."""

import types

import numpy as np
import pytest

from src.features.regime_hmm import MarketRegimeHMM


def _series(size: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    returns = rng.normal(0.0, 0.002, size)
    returns[100:200] *= 6.0
    volatility = np.abs(returns) + 1e-4
    return returns, volatility


def _fake_hmm(transmat: np.ndarray, converged: bool = True) -> type:
    class FakeHMM:
        def __init__(self, **_: object) -> None:
            self.monitor_ = types.SimpleNamespace(converged=converged)
            self.means_ = np.array([[0.0, 2.0], [0.0, 0.0], [0.0, 1.0]])
            self.transmat_ = transmat.copy()

        def fit(self, _: np.ndarray) -> "FakeHMM":
            return self

        def predict(self, _: np.ndarray) -> np.ndarray:
            return np.array([1])

    return FakeHMM


def _run(monkeypatch: pytest.MonkeyPatch, fake: type) -> tuple[MarketRegimeHMM, np.ndarray]:
    import hmmlearn.hmm

    monkeypatch.setattr(hmmlearn.hmm, "GaussianHMM", fake)
    model = MarketRegimeHMM(window=150, min_history=100)
    return model, model.transform(*_series())


GOOD = np.full((3, 3), 1.0 / 3.0)


def test_valid_fit_is_counted_and_labelled_by_volatility(monkeypatch: pytest.MonkeyPatch) -> None:
    model, regimes = _run(monkeypatch, _fake_hmm(GOOD))
    assert model.diagnostics.attempts > 0 and model.diagnostics.failures == 0
    assert set(regimes[100:]) == {0}  # predicted state 1 has the lowest vol mean -> regime 0


@pytest.mark.parametrize(
    "bad_row",
    [np.array([np.nan, 0.5, 0.5]), np.zeros(3), np.array([-0.5, 1.0, 0.5])],
)
def test_degenerate_transition_rows_reject_the_fit(
    monkeypatch: pytest.MonkeyPatch, bad_row: np.ndarray
) -> None:
    matrix = GOOD.copy()
    matrix[2] = bad_row
    model, regimes = _run(monkeypatch, _fake_hmm(matrix))
    diag = model.diagnostics
    assert diag.attempts > 0 and diag.failures == diag.attempts
    assert diag.degenerate_transitions == diag.attempts
    assert set(regimes) == {0}


def test_non_convergence_is_counted_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    model, regimes = _run(monkeypatch, _fake_hmm(GOOD, converged=False))
    diag = model.diagnostics
    assert diag.nonconverged == diag.attempts == diag.failures > 0
    assert set(regimes) == {0}


def test_constant_inputs_do_not_crash() -> None:
    size = 250
    regimes = MarketRegimeHMM(window=150, min_history=100).transform(
        np.zeros(size), np.full(size, 0.001)
    )
    assert len(regimes) == size and set(regimes) <= {0, 1, 2}


def test_state_labels_rank_by_volatility_regardless_of_state_order() -> None:
    for means in ([0.5, 0.1, 0.9], [0.9, 0.5, 0.1], [0.1, 0.9, 0.5]):
        model = types.SimpleNamespace(means_=np.array([[0.0, m] for m in means]))
        labels = MarketRegimeHMM._ordered_state_labels(model)
        assert labels[int(np.argmin(means))] == 0 and labels[int(np.argmax(means))] == 2


def test_regimes_have_no_lookahead() -> None:
    returns, volatility = _series()
    full = MarketRegimeHMM(window=150, min_history=100).transform(returns, volatility)
    cut = 220
    prefix = MarketRegimeHMM(window=150, min_history=100).transform(
        returns[:cut], volatility[:cut]
    )
    np.testing.assert_array_equal(full[:cut], prefix)
