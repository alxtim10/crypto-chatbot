"""Gate.io USDT-M 24/7 WebSocket & contract_stats recorder (N-01).

Records five market-microstructure streams into immutable daily Parquet part files per contract:
- ``futures.trades`` (tick trades with signed contract ``size``)
- ``futures.obu`` (20-level orderbook with sequence-gap detection & automatic resync)
- ``futures.book_ticker`` (top-of-book bid/ask updates)
- ``futures.public_liquidates`` (public liquidation stream)
- ``contract_stats`` (5m closed REST snapshots via Gate ``/futures/usdt/contract_stats``)

Includes exponential-backoff auto-reconnect, atomic Parquet flushing, and a Telegram
dead-man watchdog alert when WS traffic stalls.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import logging
import math
import os
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import SecretStr

from crypto_chatbot.market_data.gate_contract_stats import (
    DEFAULT_GATE_API_URL,
    GateContractStatsClient,
    normalize_contract_stats_payload,
    to_gate_contract_symbol,
)
from crypto_chatbot.market_data.gate_ws_candles import DEFAULT_GATE_WS_URL

logger = logging.getLogger(__name__)

DEFAULT_RECORDER_OUT_DIR = Path("data/raw/gate/ws")
DEFAULT_OBU_LEVEL = 20
DEFAULT_TOP_N_CONTRACTS = 15
DEFAULT_FLUSH_INTERVAL_SEC = 30.0
DEFAULT_FLUSH_BATCH_SIZE = 2000
DEFAULT_DEADMAN_TIMEOUT_SEC = 300.0
DEFAULT_DEADMAN_CHECK_INTERVAL_SEC = 30.0
DEFAULT_DEADMAN_COOLDOWN_SEC = 900.0
DEFAULT_CONTRACT_STATS_POLL_SEC = 300.0

STREAM_TRADES = "trades"
STREAM_OBU = "obu"
STREAM_BOOK_TICKER = "book_ticker"
STREAM_LIQUIDATES = "public_liquidates"
STREAM_CONTRACT_STATS = "contract_stats"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware UTC")
    return dt.astimezone(UTC)


def _to_epoch_ms(dt: datetime) -> int:
    return int(_ensure_utc(dt).timestamp() * 1000)


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_contract(raw: str) -> str:
    cleaned = raw.strip().upper().replace("-", "_")
    if "/" in cleaned:
        base_quote = cleaned.split(":", 1)[0]
        base, quote = base_quote.split("/", 1)
        return f"{base}_{quote}"
    if "_" not in cleaned:
        return f"{cleaned}_USDT"
    return cleaned


def build_ws_frame(
    channel: str,
    event: str,
    payload: Sequence[str],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a Gate v4 USDT-M futures WebSocket control frame."""
    ts = int(_ensure_utc(now or datetime.now(UTC)).timestamp())
    return {
        "time": ts,
        "channel": channel,
        "event": event,
        "payload": list(payload),
    }


def build_recorder_subscribe_frames(
    contracts: Sequence[str],
    *,
    obu_level: int = DEFAULT_OBU_LEVEL,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Build subscribe frames for trades, obu, book_ticker, and public_liquidates."""
    norm_contracts = [_normalize_contract(c) for c in contracts if c.strip()]
    if not norm_contracts:
        return []
    ts_dt = _ensure_utc(now or datetime.now(UTC))
    frames: list[dict[str, Any]] = [
        build_ws_frame("futures.trades", "subscribe", norm_contracts, now=ts_dt),
        build_ws_frame("futures.book_ticker", "subscribe", norm_contracts, now=ts_dt),
        build_ws_frame("futures.public_liquidates", "subscribe", norm_contracts, now=ts_dt),
    ]
    for contract in norm_contracts:
        frames.append(
            build_ws_frame(
                "futures.obu",
                "subscribe",
                [f"ob.{contract}.{obu_level}"],
                now=ts_dt,
            )
        )
    return frames


def build_obu_resync_frames(
    contract: str,
    *,
    obu_level: int = DEFAULT_OBU_LEVEL,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Build unsubscribe + subscribe frames to force a fresh full OBU snapshot."""
    norm = _normalize_contract(contract)
    stream_name = f"ob.{norm}.{obu_level}"
    ts_dt = _ensure_utc(now or datetime.now(UTC))
    return [
        build_ws_frame("futures.obu", "unsubscribe", [stream_name], now=ts_dt),
        build_ws_frame("futures.obu", "subscribe", [stream_name], now=ts_dt),
    ]


@dataclass(slots=True)
class GateOrderBookState:
    """In-memory L2 orderbook state for one Gate contract with strict sequence checking."""

    contract: str
    depth: int = DEFAULT_OBU_LEVEL
    bids: dict[str, float] = field(default_factory=dict)
    asks: dict[str, float] = field(default_factory=dict)
    last_update_id: int | None = None
    synced: bool = False
    resync_count: int = 0

    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.last_update_id = None
        self.synced = False

    def _apply_side(self, side_map: dict[str, float], updates: Any) -> None:
        if not isinstance(updates, Sequence) or isinstance(updates, (str, bytes)):
            return
        for level in updates:
            if not isinstance(level, Sequence) or len(level) < 2:
                continue
            price_str = str(level[0]).strip()
            price_val = _safe_float(price_str)
            size_val = _safe_float(level[1])
            if price_val is None or price_val <= 0.0 or size_val is None or size_val < 0.0:
                continue
            if size_val == 0.0:
                side_map.pop(price_str, None)
            else:
                side_map[price_str] = size_val

    def apply_obu_result(
        self,
        result: Mapping[str, Any],
        *,
        received_time: datetime,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Apply one ``futures.obu`` result payload.

        Returns ``(record_dict_or_none, needs_resync)``.
        When a sequence gap is detected, state is marked unsynced, ``resync_count`` is
        incremented, and ``needs_resync=True`` is returned so the runner re-subscribes.
        """
        rx_ms = _to_epoch_ms(received_time)
        is_full = bool(result.get("full", False))
        update_id = _safe_int(result.get("u"))
        first_update_id = _safe_int(result.get("U"))
        event_ms = _safe_int(result.get("t")) or rx_ms
        if update_id is None:
            return None, False

        if is_full:
            self.bids.clear()
            self.asks.clear()
            self._apply_side(self.bids, result.get("b"))
            self._apply_side(self.asks, result.get("a"))
            self.last_update_id = update_id
            self.synced = True
            return (
                self._build_snapshot_row(
                    event_ms=event_ms,
                    rx_ms=rx_ms,
                    update_id=update_id,
                    is_snapshot=True,
                    quality_flag="",
                ),
                False,
            )

        if not self.synced or self.last_update_id is None:
            self.resync_count += 1
            return None, True

        # Ignore stale/duplicate updates already applied.
        if update_id <= self.last_update_id:
            return None, False

        # Strict sequence gap check: first_update_id (U) must continue from last_update_id + 1.
        if first_update_id is not None and first_update_id > self.last_update_id + 1:
            self.reset()
            self.resync_count += 1
            return (
                {
                    "contract": self.contract,
                    "event_time_ms": event_ms,
                    "received_time_ms": rx_ms,
                    "available_time_ms": max(event_ms, rx_ms),
                    "update_id": update_id,
                    "is_snapshot": False,
                    "best_bid": math.nan,
                    "best_ask": math.nan,
                    "spread_bps": math.nan,
                    "bid_depth_20": math.nan,
                    "ask_depth_20": math.nan,
                    "imbalance_20": math.nan,
                    "bids_json": "[]",
                    "asks_json": "[]",
                    "quality_flag": "BOOK_GAP_RESYNC",
                },
                True,
            )

        self._apply_side(self.bids, result.get("b"))
        self._apply_side(self.asks, result.get("a"))
        self.last_update_id = update_id
        return (
            self._build_snapshot_row(
                event_ms=event_ms,
                rx_ms=rx_ms,
                update_id=update_id,
                is_snapshot=False,
                quality_flag="",
            ),
            False,
        )

    def _build_snapshot_row(
        self,
        *,
        event_ms: int,
        rx_ms: int,
        update_id: int,
        is_snapshot: bool,
        quality_flag: str,
    ) -> dict[str, Any]:
        top_bids = sorted(
            ((float(p), sz) for p, sz in self.bids.items()),
            key=lambda x: x[0],
            reverse=True,
        )[: self.depth]
        top_asks = sorted(
            ((float(p), sz) for p, sz in self.asks.items()),
            key=lambda x: x[0],
        )[: self.depth]

        best_bid = top_bids[0][0] if top_bids else math.nan
        best_ask = top_asks[0][0] if top_asks else math.nan
        if math.isfinite(best_bid) and math.isfinite(best_ask) and best_bid > 0 and best_ask > 0:
            mid = 0.5 * (best_bid + best_ask)
            spread_bps = ((best_ask - best_bid) / mid) * 10_000.0
        else:
            spread_bps = math.nan

        bid_depth = sum(sz for _, sz in top_bids)
        ask_depth = sum(sz for _, sz in top_asks)
        denom = bid_depth + ask_depth
        imbalance = ((bid_depth - ask_depth) / denom) if denom > 0.0 else 0.0

        return {
            "contract": self.contract,
            "event_time_ms": event_ms,
            "received_time_ms": rx_ms,
            "available_time_ms": max(event_ms, rx_ms),
            "update_id": update_id,
            "is_snapshot": is_snapshot,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread_bps": spread_bps,
            "bid_depth_20": bid_depth,
            "ask_depth_20": ask_depth,
            "imbalance_20": imbalance,
            "bids_json": json.dumps(top_bids, separators=(",", ":")),
            "asks_json": json.dumps(top_asks, separators=(",", ":")),
            "quality_flag": quality_flag,
        }


def parse_trade_items(
    result: Any,
    *,
    received_time: datetime,
) -> list[dict[str, Any]]:
    """Parse Gate ``futures.trades`` update items preserving signed contract ``size``."""
    items: Sequence[Any] = (
        [result]
        if isinstance(result, Mapping)
        else (
            result if isinstance(result, Sequence) and not isinstance(result, (str, bytes)) else []
        )
    )
    rx_ms = _to_epoch_ms(received_time)
    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        contract_raw = str(item.get("contract", "")).strip()
        if not contract_raw:
            continue
        contract = _normalize_contract(contract_raw)
        trade_id = _safe_int(item.get("id"))
        price = _safe_float(item.get("price"))
        size = _safe_float(item.get("size"))
        if trade_id is None or price is None or price <= 0.0 or size is None or size == 0.0:
            continue
        ev_ms = _safe_int(item.get("create_time_ms"))
        if ev_ms is None:
            ev_sec = _safe_float(item.get("create_time"))
            ev_ms = int(ev_sec * 1000) if ev_sec is not None else rx_ms
        rows.append(
            {
                "contract": contract,
                "trade_id": trade_id,
                "event_time_ms": ev_ms,
                "received_time_ms": rx_ms,
                "available_time_ms": max(ev_ms, rx_ms),
                "price": price,
                "size": size,
            }
        )
    return rows


def parse_book_ticker_item(
    result: Any,
    *,
    received_time: datetime,
) -> dict[str, Any] | None:
    """Parse one Gate ``futures.book_ticker`` result payload."""
    if not isinstance(result, Mapping):
        return None
    contract_raw = str(result.get("s", "")).strip()
    if not contract_raw:
        return None
    best_bid = _safe_float(result.get("b"))
    best_bid_size = _safe_float(result.get("B"))
    best_ask = _safe_float(result.get("a"))
    best_ask_size = _safe_float(result.get("A"))
    if (
        best_bid is None
        or best_ask is None
        or best_bid <= 0.0
        or best_ask <= 0.0
        or best_bid_size is None
        or best_ask_size is None
        or best_bid_size < 0.0
        or best_ask_size < 0.0
    ):
        return None
    rx_ms = _to_epoch_ms(received_time)
    ev_ms = _safe_int(result.get("t")) or rx_ms
    update_id = _safe_int(result.get("u")) or 0
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / mid) * 10_000.0
    return {
        "contract": _normalize_contract(contract_raw),
        "event_time_ms": ev_ms,
        "received_time_ms": rx_ms,
        "available_time_ms": max(ev_ms, rx_ms),
        "update_id": update_id,
        "best_bid": best_bid,
        "best_bid_size": best_bid_size,
        "best_ask": best_ask,
        "best_ask_size": best_ask_size,
        "spread_bps": spread_bps,
    }


def parse_liquidation_items(
    result: Any,
    *,
    received_time: datetime,
) -> list[dict[str, Any]]:
    """Parse Gate ``futures.public_liquidates`` update items."""
    items: Sequence[Any] = (
        [result]
        if isinstance(result, Mapping)
        else (
            result if isinstance(result, Sequence) and not isinstance(result, (str, bytes)) else []
        )
    )
    rx_ms = _to_epoch_ms(received_time)
    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        contract_raw = str(item.get("contract", "")).strip()
        if not contract_raw:
            continue
        price = _safe_float(item.get("price"))
        size = _safe_float(item.get("size"))
        if price is None or price <= 0.0 or size is None or size == 0.0:
            continue
        ev_ms = _safe_int(item.get("time_ms"))
        if ev_ms is None:
            ev_sec = _safe_float(item.get("time"))
            ev_ms = int(ev_sec * 1000) if ev_sec is not None else rx_ms
        side = "SHORT_LIQ" if size > 0.0 else "LONG_LIQ"
        rows.append(
            {
                "contract": _normalize_contract(contract_raw),
                "event_time_ms": ev_ms,
                "received_time_ms": rx_ms,
                "available_time_ms": max(ev_ms, rx_ms),
                "price": price,
                "size": size,
                "side": side,
            }
        )
    return rows


class DailyParquetWriter:
    """Append-only immutable daily Parquet part writer partitioned by stream/contract/date."""

    def __init__(
        self,
        out_dir: Path = DEFAULT_RECORDER_OUT_DIR,
        *,
        compression: str = "zstd",
    ) -> None:
        self._out_dir = Path(out_dir)
        self._compression = compression
        self._buffers: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self._buffered_rows = 0
        self._part_seq = 0
        self._written_files: list[Path] = []
        self._written_rows = 0

    @property
    def buffered_rows(self) -> int:
        return self._buffered_rows

    @property
    def written_rows(self) -> int:
        return self._written_rows

    @property
    def written_files(self) -> tuple[Path, ...]:
        return tuple(self._written_files)

    def append(self, stream: str, row: dict[str, Any]) -> None:
        contract = str(row["contract"])
        ts_ms = int(row.get("event_time_ms") or row.get("observed_time_ms") or 0)
        day_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")
        key = (stream, contract, day_str)
        self._buffers.setdefault(key, []).append(row)
        self._buffered_rows += 1

    def flush(self, *, now: datetime | None = None) -> list[Path]:
        """Atomically write all buffered rows into immutable Parquet part files."""
        if not self._buffers:
            return []
        flush_ms = _to_epoch_ms(now or datetime.now(UTC))
        flushed: list[Path] = []
        pending = self._buffers
        self._buffers = {}
        self._buffered_rows = 0

        for (stream, contract, day_str), rows in pending.items():
            if not rows:
                continue
            self._part_seq += 1
            day_dir = self._out_dir / stream / contract / day_str
            day_dir.mkdir(parents=True, exist_ok=True)
            final_path = day_dir / f"part-{flush_ms}-{self._part_seq:06d}.parquet"
            tmp_path = day_dir / f".part-{flush_ms}-{self._part_seq:06d}.parquet.tmp"
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, tmp_path, compression=self._compression)
            os.replace(tmp_path, final_path)
            flushed.append(final_path)
            self._written_files.append(final_path)
            self._written_rows += len(rows)

        return flushed


async def send_telegram_alert(
    bot_token: SecretStr,
    chat_id: int,
    text: str,
    *,
    timeout_sec: float = 10.0,
) -> None:
    """Send a deterministic HTML-escaped Telegram alert without logging secrets."""
    token = bot_token.get_secret_value().strip()
    if not token:
        raise ValueError("Telegram bot token is empty")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": html.escape(text),
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()


async def fetch_top_gate_contracts(
    *,
    top_n: int = DEFAULT_TOP_N_CONTRACTS,
    base_url: str = DEFAULT_GATE_API_URL,
    snapshot_dir: Path | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Fetch top-N Gate USDT-M contracts ranked by 24h quote volume and optionally snapshot."""
    url = f"{base_url.rstrip('/')}/futures/usdt/tickers"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        raw_tickers = resp.json()
    if not isinstance(raw_tickers, list):
        raise ValueError("unexpected /futures/usdt/tickers payload")

    ranked: list[tuple[float, str]] = []
    for item in raw_tickers:
        if not isinstance(item, Mapping):
            continue
        contract = str(item.get("contract", "")).strip().upper()
        if not contract.endswith("_USDT"):
            continue
        vol_quote = _safe_float(item.get("volume_24h_quote")) or 0.0
        ranked.append((vol_quote, contract))
    ranked.sort(key=lambda x: x[0], reverse=True)
    selected = [c for _, c in ranked[: max(1, int(top_n))]]

    if snapshot_dir is not None and selected:
        ts_dt = _ensure_utc(now or datetime.now(UTC))
        snap_dir = Path(snapshot_dir) / "universe"
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_path = snap_dir / f"{ts_dt.strftime('%Y-%m-%d')}.json"
        snap_payload = {
            "snapshot_time_utc": ts_dt.isoformat(),
            "top_n": len(selected),
            "contracts": selected,
        }
        tmp_path = snap_dir / f".{ts_dt.strftime('%Y-%m-%d')}.json.tmp"
        tmp_path.write_text(json.dumps(snap_payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, snap_path)

    return selected


@dataclass(slots=True)
class RecorderMetrics:
    """Live runtime counters for GateWsRecorder observability."""

    frames_received: int = 0
    rows_recorded: int = 0
    dropped_frames: int = 0
    duplicate_trades: int = 0
    reconnect_count: int = 0
    obu_resync_count: int = 0
    deadman_alerts_sent: int = 0
    contract_stats_rows: int = 0


class GateWsRecorder:
    """24/7 Gate USDT-M WebSocket + contract_stats Parquet recorder with dead-man watchdog."""

    def __init__(
        self,
        *,
        contracts: Sequence[str],
        out_dir: Path = DEFAULT_RECORDER_OUT_DIR,
        ws_url: str = DEFAULT_GATE_WS_URL,
        obu_level: int = DEFAULT_OBU_LEVEL,
        flush_interval_sec: float = DEFAULT_FLUSH_INTERVAL_SEC,
        flush_batch_size: int = DEFAULT_FLUSH_BATCH_SIZE,
        reconnect_initial_delay: float = 1.0,
        reconnect_max_delay: float = 60.0,
        deadman_timeout_sec: float = DEFAULT_DEADMAN_TIMEOUT_SEC,
        deadman_check_interval_sec: float = DEFAULT_DEADMAN_CHECK_INTERVAL_SEC,
        deadman_cooldown_sec: float = DEFAULT_DEADMAN_COOLDOWN_SEC,
        enable_contract_stats: bool = True,
        contract_stats_poll_sec: float = DEFAULT_CONTRACT_STATS_POLL_SEC,
        telegram_bot_token: SecretStr | None = None,
        telegram_chat_id: int | None = None,
        on_alert: Callable[[str], Awaitable[None] | None] | None = None,
        ws_connect: Callable[..., Any] | None = None,
        contract_stats_client: GateContractStatsClient | None = None,
        clock: Callable[[], datetime] | None = None,
        max_trade_dedup_per_contract: int = 2048,
    ) -> None:
        self._contracts = tuple(_normalize_contract(c) for c in contracts if c.strip())
        if not self._contracts:
            raise ValueError("at least one contract is required")
        self._ws_url = ws_url
        self._obu_level = max(1, int(obu_level))
        self._flush_interval_sec = max(0.1, float(flush_interval_sec))
        self._flush_batch_size = max(1, int(flush_batch_size))
        self._delay_initial = max(0.05, float(reconnect_initial_delay))
        self._delay_max = max(self._delay_initial, float(reconnect_max_delay))
        self._deadman_timeout_sec = max(1.0, float(deadman_timeout_sec))
        self._deadman_check_interval_sec = max(0.05, float(deadman_check_interval_sec))
        self._deadman_cooldown_sec = max(1.0, float(deadman_cooldown_sec))
        self._enable_contract_stats = bool(enable_contract_stats)
        self._contract_stats_poll_sec = max(5.0, float(contract_stats_poll_sec))
        self._telegram_bot_token = telegram_bot_token
        self._telegram_chat_id = telegram_chat_id
        self._on_alert = on_alert
        self._ws_connect = ws_connect
        self._owns_cs_client = contract_stats_client is None
        self._cs_client = contract_stats_client
        self._clock = clock or (lambda: datetime.now(UTC))

        self._writer = DailyParquetWriter(out_dir=out_dir)
        self._books: dict[str, GateOrderBookState] = {
            c: GateOrderBookState(contract=c, depth=self._obu_level) for c in self._contracts
        }
        self._seen_trade_ids: dict[str, deque[int]] = {
            c: deque(maxlen=max(64, int(max_trade_dedup_per_contract))) for c in self._contracts
        }
        self._seen_cs_ts: dict[str, int] = {}
        self._metrics = RecorderMetrics()

        self._stop_event = asyncio.Event()
        self._last_message_time: datetime = _ensure_utc(self._clock())
        self._deadman_active = False
        self._last_deadman_alert_time: datetime | None = None

    @property
    def contracts(self) -> tuple[str, ...]:
        return self._contracts

    @property
    def metrics(self) -> RecorderMetrics:
        return self._metrics

    @property
    def writer(self) -> DailyParquetWriter:
        return self._writer

    def _is_duplicate_trade(self, contract: str, trade_id: int) -> bool:
        seen = self._seen_trade_ids.setdefault(contract, deque(maxlen=2048))
        if trade_id in seen:
            return True
        seen.append(trade_id)
        return False

    def ingest_ws_payload(
        self,
        payload: Mapping[str, Any],
        *,
        received_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Process one decoded Gate WS frame and return any outbound control frames."""
        rx_time = _ensure_utc(received_time or self._clock())
        self._last_message_time = rx_time
        self._metrics.frames_received += 1

        event = str(payload.get("event", "")).strip().lower()
        channel = str(payload.get("channel", "")).strip().lower()
        if event != "update":
            return []

        result = payload.get("result")
        outbound: list[dict[str, Any]] = []

        if channel == "futures.trades":
            rows = parse_trade_items(result, received_time=rx_time)
            if not rows:
                self._metrics.dropped_frames += 1
                return []
            for row in rows:
                if self._is_duplicate_trade(row["contract"], int(row["trade_id"])):
                    self._metrics.duplicate_trades += 1
                    continue
                self._writer.append(STREAM_TRADES, row)
                self._metrics.rows_recorded += 1

        elif channel == "futures.obu":
            if not isinstance(result, Mapping):
                self._metrics.dropped_frames += 1
                return []
            stream_s = str(result.get("s", "")).strip()
            parts = stream_s.split(".")
            if len(parts) < 3 or parts[0] != "ob":
                self._metrics.dropped_frames += 1
                return []
            contract = _normalize_contract(parts[1])
            book = self._books.setdefault(
                contract, GateOrderBookState(contract=contract, depth=self._obu_level)
            )
            obu_row, needs_resync = book.apply_obu_result(result, received_time=rx_time)
            if obu_row is not None:
                self._writer.append(STREAM_OBU, obu_row)
                self._metrics.rows_recorded += 1
            if needs_resync:
                self._metrics.obu_resync_count += 1
                outbound.extend(
                    build_obu_resync_frames(
                        contract,
                        obu_level=self._obu_level,
                        now=rx_time,
                    )
                )

        elif channel == "futures.book_ticker":
            ticker_row = parse_book_ticker_item(result, received_time=rx_time)
            if ticker_row is None:
                self._metrics.dropped_frames += 1
                return []
            self._writer.append(STREAM_BOOK_TICKER, ticker_row)
            self._metrics.rows_recorded += 1

        elif channel == "futures.public_liquidates":
            liq_rows = parse_liquidation_items(result, received_time=rx_time)
            if not liq_rows:
                self._metrics.dropped_frames += 1
                return []
            for row in liq_rows:
                self._writer.append(STREAM_LIQUIDATES, row)
                self._metrics.rows_recorded += 1

        if self._writer.buffered_rows >= self._flush_batch_size:
            self._writer.flush(now=rx_time)

        return outbound

    async def _emit_alert(self, message: str) -> None:
        if self._on_alert is not None:
            res = self._on_alert(message)
            if res is not None:
                await res
            return
        if self._telegram_bot_token is not None and self._telegram_chat_id is not None:
            try:
                await send_telegram_alert(
                    self._telegram_bot_token,
                    self._telegram_chat_id,
                    message,
                )
            except Exception as exc:
                logger.warning("Failed to send dead-man Telegram alert: %s", exc)
        else:
            logger.warning("Dead-man alert (no Telegram configured): %s", message)

    async def check_deadman_once(self) -> bool:
        """Evaluate dead-man silence threshold once; returns True if an alert was emitted."""
        now = _ensure_utc(self._clock())
        silence_sec = (now - self._last_message_time).total_seconds()
        if silence_sec >= self._deadman_timeout_sec:
            should_fire = (not self._deadman_active) or (
                self._last_deadman_alert_time is not None
                and (now - self._last_deadman_alert_time).total_seconds()
                >= self._deadman_cooldown_sec
            )
            if should_fire:
                self._deadman_active = True
                self._last_deadman_alert_time = now
                self._metrics.deadman_alerts_sent += 1
                await self._emit_alert(
                    f"[GATE-RECORDER DEADMAN] No WS frames for {int(silence_sec)}s "
                    f"(contracts={len(self._contracts)}, "
                    f"reconnects={self._metrics.reconnect_count})"
                )
                return True
            return False

        if self._deadman_active:
            self._deadman_active = False
            await self._emit_alert(
                f"[GATE-RECORDER RECOVERED] WS stream active again "
                f"(frames={self._metrics.frames_received}, rows={self._metrics.rows_recorded})"
            )
            return True
        return False

    async def poll_contract_stats_once(self) -> int:
        """Fetch latest closed 5m contract_stats for all contracts and buffer to Parquet."""
        if not self._enable_contract_stats:
            return 0
        if self._cs_client is None:
            self._cs_client = GateContractStatsClient()
        added = 0
        now = _ensure_utc(self._clock())
        for contract in self._contracts:
            try:
                symbol_map, gate_contract = to_gate_contract_symbol(contract)
                raw_items = await self._cs_client.fetch_contract_stats(
                    gate_contract,
                    interval="5m",
                    limit=6,
                )
                observations = normalize_contract_stats_payload(
                    raw_items,
                    symbol=symbol_map,
                    provider_symbol=gate_contract,
                    interval="5m",
                    received_time=now,
                    as_of=now,
                    closed_only=True,
                )
            except Exception as exc:
                logger.warning("contract_stats poll failed for %s: %s", contract, exc)
                continue
            last_ms = self._seen_cs_ts.get(contract, 0)
            for obs in observations:
                obs_ms = _to_epoch_ms(obs.observed_time)
                if obs_ms <= last_ms:
                    continue
                self._seen_cs_ts[contract] = max(self._seen_cs_ts.get(contract, 0), obs_ms)
                self._writer.append(
                    STREAM_CONTRACT_STATS,
                    {
                        "contract": contract,
                        "event_time_ms": obs_ms,
                        "received_time_ms": _to_epoch_ms(obs.received_time),
                        "available_time_ms": _to_epoch_ms(obs.available_time),
                        "open_interest": obs.open_interest,
                        "open_interest_usd": obs.open_interest_usd,
                        "top_lsr_account": obs.top_lsr_account,
                        "top_lsr_size": obs.top_lsr_size,
                        "lsr_taker": obs.lsr_taker,
                        "lsr_account": obs.lsr_account,
                        "long_liq_usd": obs.long_liq_usd,
                        "short_liq_usd": obs.short_liq_usd,
                        "mark_price": obs.mark_price,
                        "last_funding_rate": obs.last_funding_rate,
                    },
                )
                self._metrics.contract_stats_rows += 1
                self._metrics.rows_recorded += 1
                added += 1
        return added

    async def run_once(self) -> None:
        """Execute one WebSocket session until closed or stopped."""
        for book in self._books.values():
            book.reset()

        connect_fn = self._ws_connect
        if connect_fn is None:
            import websockets

            connect_fn = websockets.connect

        async with connect_fn(self._ws_url, ping_interval=20, ping_timeout=10) as ws:
            subscribe_frames = build_recorder_subscribe_frames(
                self._contracts,
                obu_level=self._obu_level,
                now=self._clock(),
            )
            for frame in subscribe_frames:
                await ws.send(json.dumps(frame))

            async for raw_frame in ws:
                if self._stop_event.is_set():
                    break
                if isinstance(raw_frame, bytes):
                    raw_frame = raw_frame.decode("utf-8", errors="replace")
                try:
                    decoded = json.loads(raw_frame)
                except (TypeError, ValueError):
                    self._metrics.dropped_frames += 1
                    continue
                if not isinstance(decoded, Mapping):
                    self._metrics.dropped_frames += 1
                    continue
                outbound = self.ingest_ws_payload(decoded, received_time=self._clock())
                for ctrl in outbound:
                    await ws.send(json.dumps(ctrl))

    async def _ws_loop(self) -> None:
        delay = self._delay_initial
        while not self._stop_event.is_set():
            try:
                await self.run_once()
                delay = self._delay_initial
                if not self._stop_event.is_set():
                    self._metrics.reconnect_count += 1
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._metrics.reconnect_count += 1
                logger.warning("Gate WS recorder disconnected (%s); retrying in %.1fs", exc, delay)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                delay = min(self._delay_max, delay * 2.0)

    async def _flush_loop(self) -> None:
        while not self._stop_event.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._flush_interval_sec)
            self._writer.flush(now=self._clock())

    async def _deadman_loop(self) -> None:
        while not self._stop_event.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self._deadman_check_interval_sec
                )
            if not self._stop_event.is_set():
                await self.check_deadman_once()

    async def _contract_stats_loop(self) -> None:
        while not self._stop_event.is_set():
            await self.poll_contract_stats_once()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self._contract_stats_poll_sec
                )

    async def run_forever(self) -> None:
        """Run WS loop, periodic Parquet flusher, dead-man watchdog, and contract_stats poller."""
        self._stop_event.clear()
        tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(self._ws_loop(), name="gate-ws-recorder"),
            asyncio.create_task(self._flush_loop(), name="gate-ws-flusher"),
            asyncio.create_task(self._deadman_loop(), name="gate-ws-deadman"),
        ]
        if self._enable_contract_stats:
            tasks.append(
                asyncio.create_task(self._contract_stats_loop(), name="gate-ws-contract-stats")
            )
        try:
            await asyncio.gather(*tasks)
        finally:
            self._stop_event.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._writer.flush(now=self._clock())
            if self._owns_cs_client and self._cs_client is not None:
                await self._cs_client.close()

    def stop(self) -> None:
        self._stop_event.set()


@dataclass(frozen=True, slots=True)
class RecorderFreshnessStatus:
    """Result of checking local WS recorder Parquet output freshness."""

    healthy: bool
    stale_seconds: float | None
    newest_parquet: str | None
    valid_day0_utc: str | None
    reason: str


def check_recorder_freshness(
    out_dir: Path = DEFAULT_RECORDER_OUT_DIR,
    *,
    max_stale_sec: float = DEFAULT_DEADMAN_TIMEOUT_SEC,
    now: datetime | None = None,
) -> RecorderFreshnessStatus:
    """Verify newest WS Parquet part file under ``out_dir`` is fresher than ``max_stale_sec``."""
    root = Path(out_dir)
    if not root.is_dir():
        return RecorderFreshnessStatus(
            healthy=False,
            stale_seconds=None,
            newest_parquet=None,
            valid_day0_utc=None,
            reason="recorder output directory does not exist",
        )

    parquet_files = sorted(root.rglob("*.parquet"))
    if not parquet_files:
        return RecorderFreshnessStatus(
            healthy=False,
            stale_seconds=None,
            newest_parquet=None,
            valid_day0_utc=None,
            reason="no Parquet files recorded yet",
        )

    now_utc = _ensure_utc(now or datetime.now(UTC))
    now_epoch = now_utc.timestamp()
    newest_path = max(parquet_files, key=lambda p: p.stat().st_mtime)
    stale_sec = max(0.0, now_epoch - newest_path.stat().st_mtime)

    # Extract earliest YYYY-MM-DD partition date from recorded directory names
    dates: list[str] = []
    for pf in parquet_files:
        for part in pf.parts:
            if len(part) == 10 and part[4] == "-" and part[7] == "-":
                dates.append(part)
    day0 = min(dates) if dates else None

    healthy = stale_sec <= max(1.0, float(max_stale_sec))
    reason = (
        f"fresh ({stale_sec:.1f}s <= {max_stale_sec:.0f}s)"
        if healthy
        else f"stale ({stale_sec:.1f}s > {max_stale_sec:.0f}s)"
    )
    return RecorderFreshnessStatus(
        healthy=healthy,
        stale_seconds=round(stale_sec, 2),
        newest_parquet=str(newest_path),
        valid_day0_utc=day0,
        reason=reason,
    )
