"""Unit tests for Gate USDT-M 24/7 WebSocket & contract_stats recorder (N-01)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from crypto_chatbot.market_data.gate_ws import (
    STREAM_BOOK_TICKER,
    STREAM_CONTRACT_STATS,
    STREAM_LIQUIDATES,
    STREAM_OBU,
    STREAM_TRADES,
    DailyParquetWriter,
    GateWsRecorder,
    build_recorder_subscribe_frames,
)


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


class _FakeWsSession:
    def __init__(self, frames: Sequence[dict[str, Any]], *, fail_after: bool = False) -> None:
        self._frames = [json.dumps(f) for f in frames]
        self._fail_after = fail_after
        self.sent: list[dict[str, Any]] = []

    async def __aenter__(self) -> _FakeWsSession:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    def __aiter__(self) -> AsyncIterator[str]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[str]:
        for raw in self._frames:
            yield raw
        if self._fail_after:
            raise ConnectionError("simulated disconnect")


class _FakeContractStatsClient:
    def __init__(self, raw_items: Sequence[dict[str, Any]]) -> None:
        self._raw_items = list(raw_items)
        self.calls: int = 0
        self.closed: bool = False

    async def fetch_contract_stats(
        self,
        contract: str,
        *,
        interval: str = "5m",
        from_time: int | None = None,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        self.calls += 1
        return list(self._raw_items)

    async def close(self) -> None:
        self.closed = True


def test_build_recorder_subscribe_frames_covers_all_ws_channels() -> None:
    now = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    frames = build_recorder_subscribe_frames(["BTC_USDT", "ETH"], obu_level=20, now=now)
    channels = [f["channel"] for f in frames]
    assert channels == [
        "futures.trades",
        "futures.book_ticker",
        "futures.public_liquidates",
        "futures.obu",
        "futures.obu",
    ]
    assert frames[0]["payload"] == ["BTC_USDT", "ETH_USDT"]
    assert frames[3]["payload"] == ["ob.BTC_USDT.20"]
    assert frames[4]["payload"] == ["ob.ETH_USDT.20"]


def test_recorder_ingests_trades_dedup_book_ticker_and_liquidations_to_parquet(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC))
    recorder = GateWsRecorder(
        contracts=["BTC_USDT"],
        out_dir=tmp_path,
        enable_contract_stats=False,
        clock=clock,
    )

    ev_ms = int(datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC).timestamp() * 1000)
    # 2 valid trades (signed sizes: +10 buy, -5 sell) + 1 duplicate trade_id=101
    recorder.ingest_ws_payload(
        {
            "channel": "futures.trades",
            "event": "update",
            "result": [
                {
                    "id": 101,
                    "contract": "BTC_USDT",
                    "price": "95000.5",
                    "size": 10,
                    "create_time_ms": ev_ms,
                },
                {
                    "id": 102,
                    "contract": "BTC_USDT",
                    "price": "94999.0",
                    "size": -5,
                    "create_time_ms": ev_ms + 50,
                },
                {
                    "id": 101,
                    "contract": "BTC_USDT",
                    "price": "95000.5",
                    "size": 10,
                    "create_time_ms": ev_ms,
                },
            ],
        }
    )
    recorder.ingest_ws_payload(
        {
            "channel": "futures.book_ticker",
            "event": "update",
            "result": {
                "t": ev_ms + 100,
                "u": 5001,
                "s": "BTC_USDT",
                "b": "95000.0",
                "B": 120,
                "a": "95001.0",
                "A": 80,
            },
        }
    )
    recorder.ingest_ws_payload(
        {
            "channel": "futures.public_liquidates",
            "event": "update",
            "result": [
                {
                    "contract": "BTC_USDT",
                    "price": "95100.0",
                    "size": 25,
                    "time_ms": ev_ms + 200,
                },
                {
                    "contract": "BTC_USDT",
                    "price": "94800.0",
                    "size": -40,
                    "time_ms": ev_ms + 250,
                },
            ],
        }
    )

    flushed = recorder.writer.flush(now=clock())
    assert len(flushed) == 3
    assert recorder.metrics.duplicate_trades == 1

    trades_tbl = pq.read_table(tmp_path / STREAM_TRADES / "BTC_USDT" / "2026-12-01")
    assert trades_tbl.num_rows == 2
    assert trades_tbl.column("size").to_pylist() == [10.0, -5.0]

    ticker_tbl = pq.read_table(tmp_path / STREAM_BOOK_TICKER / "BTC_USDT" / "2026-12-01")
    assert ticker_tbl.num_rows == 1
    assert ticker_tbl.column("best_bid").to_pylist() == [95000.0]

    liq_tbl = pq.read_table(tmp_path / STREAM_LIQUIDATES / "BTC_USDT" / "2026-12-01")
    assert liq_tbl.num_rows == 2
    assert liq_tbl.column("side").to_pylist() == ["SHORT_LIQ", "LONG_LIQ"]


def test_obu_sequence_gap_triggers_resync_and_recovers_on_snapshot(tmp_path: Path) -> None:
    clock = _FakeClock(datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC))
    recorder = GateWsRecorder(
        contracts=["BTC_USDT"],
        out_dir=tmp_path,
        obu_level=20,
        enable_contract_stats=False,
        clock=clock,
    )
    ev_ms = int(clock().timestamp() * 1000)

    # 1. Initial full snapshot (u=100)
    out1 = recorder.ingest_ws_payload(
        {
            "channel": "futures.obu",
            "event": "update",
            "result": {
                "s": "ob.BTC_USDT.20",
                "t": ev_ms,
                "u": 100,
                "full": True,
                "b": [["95000.0", "10"], ["94999.0", "20"]],
                "a": [["95001.0", "15"], ["95002.0", "25"]],
            },
        }
    )
    assert out1 == []

    # 2. Contiguous incremental delta (U=101, u=102) removing 94999.0
    out2 = recorder.ingest_ws_payload(
        {
            "channel": "futures.obu",
            "event": "update",
            "result": {
                "s": "ob.BTC_USDT.20",
                "t": ev_ms + 100,
                "U": 101,
                "u": 102,
                "b": [["94999.0", "0"], ["94998.0", "30"]],
                "a": [["95001.0", "12"]],
            },
        }
    )
    assert out2 == []

    # 3. Sequence gap (U=105 > 102 + 1) -> must emit unsubscribe + subscribe resync frames
    out3 = recorder.ingest_ws_payload(
        {
            "channel": "futures.obu",
            "event": "update",
            "result": {
                "s": "ob.BTC_USDT.20",
                "t": ev_ms + 200,
                "U": 105,
                "u": 106,
                "b": [["95000.0", "5"]],
                "a": [],
            },
        }
    )
    assert len(out3) == 2
    assert out3[0]["event"] == "unsubscribe"
    assert out3[1]["event"] == "subscribe"
    assert out3[1]["payload"] == ["ob.BTC_USDT.20"]
    assert recorder.metrics.obu_resync_count == 1

    # 4. Fresh full snapshot recovers book cleanly (u=110)
    out4 = recorder.ingest_ws_payload(
        {
            "channel": "futures.obu",
            "event": "update",
            "result": {
                "s": "ob.BTC_USDT.20",
                "t": ev_ms + 300,
                "u": 110,
                "full": True,
                "b": [["95010.0", "50"]],
                "a": [["95011.0", "40"]],
            },
        }
    )
    assert out4 == []

    recorder.writer.flush(now=clock())
    tbl = pq.read_table(tmp_path / STREAM_OBU / "BTC_USDT" / "2026-12-01")
    assert tbl.num_rows == 4
    assert tbl.column("quality_flag").to_pylist() == ["", "", "BOOK_GAP_RESYNC", ""]
    assert tbl.column("best_bid").to_pylist()[3] == 95010.0


@pytest.mark.asyncio
async def test_deadman_watchdog_fires_respects_cooldown_and_recovers(tmp_path: Path) -> None:
    clock = _FakeClock(datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC))
    alerts: list[str] = []
    recorder = GateWsRecorder(
        contracts=["BTC_USDT"],
        out_dir=tmp_path,
        deadman_timeout_sec=300.0,
        deadman_cooldown_sec=900.0,
        enable_contract_stats=False,
        on_alert=alerts.append,
        clock=clock,
    )

    # Not yet silent long enough
    clock.advance(200)
    assert await recorder.check_deadman_once() is False
    assert alerts == []

    # Silence exceeds 300s -> dead-man alert fires
    clock.advance(120)
    assert await recorder.check_deadman_once() is True
    assert len(alerts) == 1
    assert "DEADMAN" in alerts[0]

    # Within cooldown -> no duplicate alert
    clock.advance(300)
    assert await recorder.check_deadman_once() is False
    assert len(alerts) == 1

    # Traffic resumes -> recovery alert fires
    recorder.ingest_ws_payload({"channel": "futures.pong", "event": "update"})
    assert await recorder.check_deadman_once() is True
    assert len(alerts) == 2
    assert "RECOVERED" in alerts[1]


@pytest.mark.asyncio
async def test_ws_loop_reconnects_after_disconnect_and_polls_contract_stats(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC))
    ev_ms = int(clock().timestamp() * 1000)

    sessions = [
        _FakeWsSession(
            [
                {
                    "channel": "futures.trades",
                    "event": "update",
                    "result": [
                        {
                            "id": 1,
                            "contract": "BTC_USDT",
                            "price": "95000",
                            "size": 2,
                            "create_time_ms": ev_ms,
                        }
                    ],
                }
            ],
            fail_after=True,
        ),
        _FakeWsSession(
            [
                {
                    "channel": "futures.trades",
                    "event": "update",
                    "result": [
                        {
                            "id": 2,
                            "contract": "BTC_USDT",
                            "price": "95005",
                            "size": -3,
                            "create_time_ms": ev_ms + 1000,
                        }
                    ],
                }
            ],
            fail_after=False,
        ),
    ]
    call_idx = 0

    def fake_connect(*_args: Any, **_kwargs: Any) -> _FakeWsSession:
        nonlocal call_idx
        sess = sessions[min(call_idx, len(sessions) - 1)]
        call_idx += 1
        return sess

    raw_cs_item = {
        "time": int(datetime(2026, 12, 1, 11, 55, 0, tzinfo=UTC).timestamp()),
        "open_interest_usd": 1_500_000_000.0,
        "top_lsr_account": 1.25,
        "top_lsr_size": 1.10,
        "lsr_taker": 0.95,
        "long_liq_usd": 12000.0,
        "short_liq_usd": 5000.0,
        "mark_price": 95002.0,
    }
    cs_client = _FakeContractStatsClient([raw_cs_item])

    recorder = GateWsRecorder(
        contracts=["BTC_USDT"],
        out_dir=tmp_path,
        reconnect_initial_delay=0.05,
        reconnect_max_delay=0.1,
        flush_interval_sec=0.1,
        enable_contract_stats=True,
        contract_stats_client=cs_client,  # type: ignore[arg-type]
        ws_connect=fake_connect,
        clock=clock,
    )

    added_first = await recorder.poll_contract_stats_once()
    added_dup = await recorder.poll_contract_stats_once()
    assert added_first == 1
    assert added_dup == 0

    task = asyncio.create_task(recorder._ws_loop())
    await asyncio.sleep(0.2)
    recorder.stop()
    await task
    recorder.writer.flush(now=clock())

    assert recorder.metrics.reconnect_count >= 1
    trades_tbl = pq.read_table(tmp_path / STREAM_TRADES / "BTC_USDT" / "2026-12-01")
    assert sorted(trades_tbl.column("trade_id").to_pylist()) == [1, 2]
    cs_tbl = pq.read_table(tmp_path / STREAM_CONTRACT_STATS / "BTC_USDT" / "2026-12-01")
    assert cs_tbl.num_rows == 1
    assert cs_tbl.column("open_interest_usd").to_pylist() == [1_500_000_000.0]


def test_daily_parquet_writer_creates_immutable_part_files(tmp_path: Path) -> None:
    writer = DailyParquetWriter(out_dir=tmp_path)
    t1 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 1, 10, 1, 0, tzinfo=UTC)
    writer.append(
        STREAM_TRADES,
        {
            "contract": "ETH_USDT",
            "event_time_ms": int(t1.timestamp() * 1000),
            "price": 3000.0,
            "size": 1.0,
        },
    )
    f1 = writer.flush(now=t1)
    writer.append(
        STREAM_TRADES,
        {
            "contract": "ETH_USDT",
            "event_time_ms": int(t2.timestamp() * 1000),
            "price": 3005.0,
            "size": -2.0,
        },
    )
    f2 = writer.flush(now=t2)

    assert len(f1) == 1
    assert len(f2) == 1
    assert f1[0] != f2[0]
    combined = pq.read_table(tmp_path / STREAM_TRADES / "ETH_USDT" / "2026-12-01")
    assert combined.num_rows == 2
