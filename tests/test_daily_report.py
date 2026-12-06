"""Unit tests for the daily report message builder."""

from datetime import datetime, timezone

import pytest

from scripts.send_daily_report import build_report_message

NOW = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)


def test_report_includes_floating_pnl_and_recent_trades() -> None:
    state = {
        "balance": 10_000.0,
        "initial_balance": 10_000.0,
        "positions": {"ETH/USDT": {"side": "short", "amount": 1.0, "entry_price": 3000.0}},
        "order_history": [
            {"timestamp": "2026-01-01T12:00:00+00:00"},
            {"timestamp": "2025-12-01T12:00:00+00:00"},
            {"timestamp": "garbage"},
        ],
    }
    message = build_report_message(state, {"ETH/USDT": 2900.0}, NOW)
    assert "Floating PnL:</b> $+100.00" in message
    assert "Trades (Last 24h):</b> 1" in message


def test_report_escapes_html_in_symbol() -> None:
    state = {"balance": 1.0, "initial_balance": 1.0, "positions": {"<b>X": {"entry_price": 1.0, "amount": 1.0}}}
    assert "<b>X" not in build_report_message(state, {}, NOW).replace("<b>&lt;b&gt;X</b>", "")


def test_report_rejects_non_positive_initial_balance() -> None:
    with pytest.raises(ValueError, match="initial_balance"):
        build_report_message({"balance": 1.0, "initial_balance": 0.0}, {}, NOW)
