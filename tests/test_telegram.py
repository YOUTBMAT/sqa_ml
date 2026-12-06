"""Unit tests for TelegramNotifier (HTTP is mocked, no network)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from src.utils.notifications import TelegramNotifier

TOKEN = "123:SECRET-TOKEN"


def _response(status: int, headers: dict[str, str] | None = None) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.headers = headers or {}
    response.text = "body"
    return response


def _send(notifier: TelegramNotifier, responses: list[object]) -> tuple[bool, AsyncMock]:
    post = AsyncMock(side_effect=responses)
    with patch("src.utils.notifications.httpx.AsyncClient") as client_cls, patch(
        "src.utils.notifications.asyncio.sleep", new=AsyncMock()
    ):
        client_cls.return_value.__aenter__.return_value.post = post
        return asyncio.run(notifier.send_message("hi")), post


def test_disabled_notifier_does_not_post() -> None:
    notifier = TelegramNotifier(token="", chat_id="")
    with patch("src.utils.notifications.httpx.AsyncClient") as client_cls:
        assert asyncio.run(notifier.send_message("hi")) is True
        client_cls.assert_not_called()


def test_send_success_posts_once() -> None:
    ok, post = _send(TelegramNotifier(TOKEN, "1"), [_response(200)])
    assert ok is True
    assert post.await_count == 1


def test_rate_limit_is_retried() -> None:
    ok, post = _send(TelegramNotifier(TOKEN, "1"), [_response(429, {"Retry-After": "1"}), _response(200)])
    assert ok is True
    assert post.await_count == 2


def test_client_error_is_not_retried() -> None:
    ok, post = _send(TelegramNotifier(TOKEN, "1"), [_response(401)])
    assert ok is False
    assert post.await_count == 1


def test_network_errors_give_up_after_three_attempts() -> None:
    errors = [httpx.ConnectError("boom")] * 3
    ok, post = _send(TelegramNotifier(TOKEN, "1"), errors)
    assert ok is False
    assert post.await_count == 3
