"""Integration tests for personal-mode v2.0 deterministic Telegram BotService."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from crypto_chatbot.analysis.service import AnalysisService
from crypto_chatbot.bot.access import AccessController
from crypto_chatbot.bot.handlers import BotService, SecretRedactingFilter
from crypto_chatbot.market_data.base import OhlcvBatch
from crypto_chatbot.market_data.quality import normalize_ohlcv_rows
from crypto_chatbot.market_data.symbols import resolve_default_perp_symbol
from crypto_chatbot.schemas.market import Timeframe


class _FakeProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Timeframe]] = []

    async def get_closed_ohlcv(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 250,
    ) -> OhlcvBatch:
        self.calls.append((symbol, timeframe))
        mapping = resolve_default_perp_symbol(symbol)
        base_time = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        rows = []
        price = 60_000.0
        step_ms = int(timeframe.duration.total_seconds() * 1000)
        start_ms = int(base_time.timestamp() * 1000)
        for i in range(max(limit, 120)):
            ts = start_ms + i * step_ms
            o = price + i * 10.0
            rows.append([ts, o, o + 50.0, o - 40.0, o + 20.0, 100.0 + i])
        now = base_time + timeframe.duration * (len(rows) + 1)
        return normalize_ohlcv_rows(
            rows,
            symbol=mapping,
            timeframe=timeframe,
            received_time=now,
            now=now,
        )

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_personal_bot_commands_v2() -> None:
    provider = _FakeProvider()
    service = AnalysisService(provider=provider)
    bot = BotService(
        access=AccessController([42]),
        analysis_service=service,
    )

    denied = await bot.handle_start(999)
    assert "Akses ditolak" in denied.text

    start_reply = await bot.handle_start(42)
    assert start_reply.text

    help_reply = await bot.handle_help(42)
    assert "/setup" in help_reply.text
    assert "/status" in help_reply.text
    assert "/track" in help_reply.text

    setup_reply = await bot.handle_setup(42, ["BTC", "4h"])
    assert "BTC/USDT:USDT" in setup_reply.text

    status_reply = await bot.handle_status(42)
    assert "Gate USDT-M" in status_reply.text

    track_reply = await bot.handle_track(42)
    assert "Setup ledger repository" in track_reply.text


def test_secret_redacting_filter_scrubs_secrets() -> None:
    import logging

    flt = SecretRedactingFilter(["super-secret-token-123"])
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Sending request with token super-secret-token-123",
        args=(),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert "super-secret-token-123" not in str(record.msg)
    assert "[REDACTED]" in str(record.msg)
