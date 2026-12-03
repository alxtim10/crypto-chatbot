"""Unit tests for personal-mode v2.0 command parsing and allowlist access control."""

from __future__ import annotations

import pytest

from crypto_chatbot.bot.access import AccessController
from crypto_chatbot.bot.commands import CommandParseError, parse_setup_args
from crypto_chatbot.schemas.market import Timeframe


def test_parse_setup_args_defaults_to_4h() -> None:
    parsed = parse_setup_args(["BTC"])
    assert parsed.symbol == "BTC/USDT:USDT"
    assert parsed.timeframe is Timeframe.H4


def test_parse_setup_args_accepts_supported_timeframes() -> None:
    for raw_tf, expected in [("15m", Timeframe.M15), ("1h", Timeframe.H1), ("4h", Timeframe.H4)]:
        parsed = parse_setup_args(["ETH", raw_tf])
        assert parsed.symbol == "ETH/USDT:USDT"
        assert parsed.timeframe is expected


def test_parse_setup_args_rejects_1d_and_invalid_inputs() -> None:
    with pytest.raises(CommandParseError):
        parse_setup_args(["BTC", "1d"])
    with pytest.raises(CommandParseError):
        parse_setup_args([])
    with pytest.raises(CommandParseError):
        parse_setup_args(["BTC", "4h", "extra"])


def test_access_controller_enforces_allowlist_and_rate_limit() -> None:
    now = [100.0]
    ctrl = AccessController([12345], rate_limit_per_minute=2, clock=lambda: now[0])

    assert ctrl.check_access(None).allowed is False
    assert ctrl.check_access(99999).reason == "not_allowlisted"
    assert ctrl.check_access(12345).allowed is True
    assert ctrl.check_access(12345).allowed is True
    denied = ctrl.check_access(12345)
    assert denied.allowed is False
    assert denied.reason == "rate_limited"
    now[0] += 61.0
    assert ctrl.check_access(12345).allowed is True
