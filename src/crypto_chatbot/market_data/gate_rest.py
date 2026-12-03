"""Gate.io USDT-M unified REST adapter & daily contract universe snapshots (N-02).

Composes the existing verified Gate REST adapters (`gate_candles`, `gate_funding`,
`gate_risk_tiers`, `gate_contract_stats`) without duplicating transport/normalization logic,
and adds daily point-in-time contract metadata snapshots (`data/raw/gate/contract_snapshots/`)
preserving delisting flags and tick sizes (`order_price_round`) for zero survivorship bias
and 1m intrabar maker resolution.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from crypto_chatbot.market_data.base import DEFAULT_CANDLE_LIMIT, OhlcvBatch
from crypto_chatbot.market_data.gate_candles import (
    GateFuturesMarketDataProvider,
    GateFuturesRestClient,
)
from crypto_chatbot.market_data.gate_contract_stats import (
    DEFAULT_GATE_API_URL,
    GateContractStatsClient,
    normalize_contract_stats_payload,
    to_gate_contract_symbol,
)
from crypto_chatbot.market_data.gate_funding import (
    GateFundingHistoryClient,
    normalize_gate_funding_rate_payload,
)
from crypto_chatbot.market_data.gate_risk_tiers import (
    GateRiskLimitTier,
    GateRiskTiersClient,
    resolve_tier_mmr,
    to_gate_perp_contract_name,
)
from crypto_chatbot.schemas.derivatives import ContractStatsObservation, FundingRateObservation
from crypto_chatbot.schemas.market import Timeframe, UtcDatetime

DEFAULT_CONTRACT_SNAPSHOT_ROOT = Path("data/raw/gate")

CONTRACT_SNAPSHOT_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("snapshot_time_ms", pa.int64(), nullable=False),
        pa.field("contract", pa.string(), nullable=False),
        pa.field("contract_type", pa.string(), nullable=False),
        pa.field("in_delisting", pa.bool_(), nullable=False),
        pa.field("quanto_multiplier", pa.string(), nullable=False),
        pa.field("tick_size", pa.float64(), nullable=True),
        pa.field("order_size_min", pa.int64(), nullable=True),
        pa.field("leverage_min", pa.float64(), nullable=True),
        pa.field("leverage_max", pa.float64(), nullable=True),
        pa.field("maintenance_rate", pa.float64(), nullable=True),
        pa.field("funding_interval_seconds", pa.int64(), nullable=True),
        pa.field("funding_rate", pa.float64(), nullable=True),
        pa.field("mark_price", pa.float64(), nullable=True),
        pa.field("index_price", pa.float64(), nullable=True),
        pa.field("last_price", pa.float64(), nullable=True),
        pa.field("volume_24h_quote", pa.float64(), nullable=True),
        pa.field("position_size", pa.float64(), nullable=True),
    ]
)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware UTC")
    return dt.astimezone(UTC)


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


class GateContractSnapshot(BaseModel):
    """Point-in-time Gate USDT-M futures contract specification snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_time: UtcDatetime
    contract: str = Field(min_length=1)
    contract_type: str = "direct"
    in_delisting: bool = False
    quanto_multiplier: Decimal = Field(gt=0)
    tick_size: float | None = Field(default=None, gt=0.0)
    order_size_min: int | None = Field(default=None, ge=1)
    leverage_min: float | None = Field(default=None, gt=0.0)
    leverage_max: float | None = Field(default=None, gt=0.0)
    maintenance_rate: float | None = Field(default=None, ge=0.0, lt=1.0)
    funding_interval_seconds: int | None = Field(default=None, ge=1)
    funding_rate: float | None = None
    mark_price: float | None = Field(default=None, gt=0.0)
    index_price: float | None = Field(default=None, gt=0.0)
    last_price: float | None = Field(default=None, gt=0.0)
    volume_24h_quote: float | None = Field(default=None, ge=0.0)
    position_size: float | None = Field(default=None, ge=0.0)


def normalize_gate_contract_snapshots(
    raw_contracts: Sequence[Mapping[str, Any]],
    *,
    raw_tickers: Sequence[Mapping[str, Any]] | None = None,
    snapshot_time: datetime | None = None,
) -> tuple[GateContractSnapshot, ...]:
    """Normalize Gate `/futures/usdt/contracts` (plus optional `/tickers`) payloads."""
    ts = _ensure_utc(snapshot_time or datetime.now(UTC))

    vol_by_contract: dict[str, float] = {}
    if raw_tickers:
        for t_item in raw_tickers:
            if not isinstance(t_item, Mapping):
                continue
            c_name = str(t_item.get("contract", "")).strip().upper()
            if not c_name:
                continue
            q_vol = _opt_float(
                t_item.get("volume_24h_quote")
                or t_item.get("volume_24h_settle")
                or t_item.get("volume_24h_usd")
            )
            if q_vol is not None and q_vol >= 0.0:
                vol_by_contract[c_name] = q_vol

    snapshots: list[GateContractSnapshot] = []
    for item in raw_contracts:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", "")).strip().upper()
        if not name or not name.endswith("_USDT"):
            continue
        raw_mult = item.get("quanto_multiplier")
        if raw_mult is None:
            continue
        try:
            mult = Decimal(str(raw_mult).strip())
        except (InvalidOperation, ValueError):
            continue
        if not mult.is_finite() or mult <= 0:
            continue

        tick_size = _opt_float(item.get("order_price_round"))
        if tick_size is not None and tick_size <= 0.0:
            tick_size = None
        mark_p = _opt_float(item.get("mark_price"))
        index_p = _opt_float(item.get("index_price"))
        last_p = _opt_float(item.get("last_price"))
        pos_size = _opt_float(item.get("position_size"))
        mmr = _opt_float(item.get("maintenance_rate"))
        if mmr is not None and not (0.0 <= mmr < 1.0):
            mmr = None

        snapshots.append(
            GateContractSnapshot(
                snapshot_time=ts,
                contract=name,
                contract_type=str(item.get("type") or "direct").strip(),
                in_delisting=bool(item.get("in_delisting", False)),
                quanto_multiplier=mult,
                tick_size=tick_size,
                order_size_min=_opt_int(item.get("order_size_min")),
                leverage_min=_opt_float(item.get("leverage_min")),
                leverage_max=_opt_float(item.get("leverage_max")),
                maintenance_rate=mmr,
                funding_interval_seconds=_opt_int(item.get("funding_interval")),
                funding_rate=_opt_float(item.get("funding_rate")),
                mark_price=mark_p if mark_p is not None and mark_p > 0.0 else None,
                index_price=index_p if index_p is not None and index_p > 0.0 else None,
                last_price=last_p if last_p is not None and last_p > 0.0 else None,
                volume_24h_quote=vol_by_contract.get(name),
                position_size=pos_size if pos_size is not None and pos_size >= 0.0 else None,
            )
        )

    snapshots.sort(key=lambda s: s.contract)
    return tuple(snapshots)


def save_daily_contract_snapshot_parquet(
    snapshots: Sequence[GateContractSnapshot],
    *,
    root_dir: Path = DEFAULT_CONTRACT_SNAPSHOT_ROOT,
    as_of: datetime | None = None,
) -> Path:
    """Persist daily snapshots atomically to `{root_dir}/contract_snapshots/{day}.parquet`."""
    snap_dt = _ensure_utc(as_of or (snapshots[0].snapshot_time if snapshots else datetime.now(UTC)))
    out_dir = Path(root_dir) / "contract_snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{snap_dt.strftime('%Y-%m-%d')}.parquet"
    tmp_path = out_dir / f".{snap_dt.strftime('%Y-%m-%d')}.parquet.tmp"

    rows = [
        {
            "snapshot_time_ms": int(s.snapshot_time.timestamp() * 1000),
            "contract": s.contract,
            "contract_type": s.contract_type,
            "in_delisting": bool(s.in_delisting),
            "quanto_multiplier": str(s.quanto_multiplier),
            "tick_size": s.tick_size,
            "order_size_min": s.order_size_min,
            "leverage_min": s.leverage_min,
            "leverage_max": s.leverage_max,
            "maintenance_rate": s.maintenance_rate,
            "funding_interval_seconds": s.funding_interval_seconds,
            "funding_rate": s.funding_rate,
            "mark_price": s.mark_price,
            "index_price": s.index_price,
            "last_price": s.last_price,
            "volume_24h_quote": s.volume_24h_quote,
            "position_size": s.position_size,
        }
        for s in snapshots
    ]
    table = pa.Table.from_pylist(rows, schema=CONTRACT_SNAPSHOT_PARQUET_SCHEMA)
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)
    return out_path


def load_daily_contract_snapshots_parquet(
    *,
    root_dir: Path = DEFAULT_CONTRACT_SNAPSHOT_ROOT,
    as_of: datetime | None = None,
) -> tuple[GateContractSnapshot, ...]:
    """Load the latest daily contract snapshot whose date is `<= as_of` (point-in-time safe)."""
    snap_dir = Path(root_dir) / "contract_snapshots"
    if not snap_dir.is_dir():
        return ()
    cutoff_day = _ensure_utc(as_of).strftime("%Y-%m-%d") if as_of is not None else None
    candidates = sorted(snap_dir.glob("????-??-??.parquet"))
    if cutoff_day is not None:
        candidates = [p for p in candidates if p.stem <= cutoff_day]
    if not candidates:
        return ()

    table = pq.read_table(candidates[-1])
    as_of_ms = int(_ensure_utc(as_of).timestamp() * 1000) if as_of is not None else None
    items: list[GateContractSnapshot] = []
    for row in table.to_pylist():
        ts_ms = int(row["snapshot_time_ms"])
        if as_of_ms is not None and ts_ms > as_of_ms:
            continue
        items.append(
            GateContractSnapshot(
                snapshot_time=datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC),
                contract=str(row["contract"]),
                contract_type=str(row["contract_type"]),
                in_delisting=bool(row["in_delisting"]),
                quanto_multiplier=Decimal(str(row["quanto_multiplier"])),
                tick_size=row["tick_size"],
                order_size_min=row["order_size_min"],
                leverage_min=row["leverage_min"],
                leverage_max=row["leverage_max"],
                maintenance_rate=row["maintenance_rate"],
                funding_interval_seconds=row["funding_interval_seconds"],
                funding_rate=row["funding_rate"],
                mark_price=row["mark_price"],
                index_price=row["index_price"],
                last_price=row["last_price"],
                volume_24h_quote=row["volume_24h_quote"],
                position_size=row["position_size"],
            )
        )
    return tuple(items)


def resolve_point_in_time_universe(
    *,
    as_of: datetime,
    root_dir: Path = DEFAULT_CONTRACT_SNAPSHOT_ROOT,
    top_n: int = 15,
    include_delisting: bool = True,
) -> tuple[str, ...]:
    """Resolve top-N USDT-M contracts at `as_of` without survivorship bias."""
    snaps = load_daily_contract_snapshots_parquet(root_dir=root_dir, as_of=as_of)
    if not snaps:
        return ()
    eligible = [s for s in snaps if include_delisting or not s.in_delisting]
    eligible.sort(
        key=lambda s: (s.volume_24h_quote if s.volume_24h_quote is not None else -1.0, s.contract),
        reverse=True,
    )
    return tuple(s.contract for s in eligible[: max(1, int(top_n))])


class GateRestClient:
    """Unified Gate USDT-M public REST facade reusing existing D-02/D-06/D-07/D-08 clients."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_GATE_API_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        candles_rest: GateFuturesRestClient | None = None,
        funding_client: GateFundingHistoryClient | None = None,
        risk_tiers_client: GateRiskTiersClient | None = None,
        contract_stats_client: GateContractStatsClient | None = None,
    ) -> None:
        self._owns_candles = candles_rest is None
        self._candles_rest = candles_rest or GateFuturesRestClient(
            base_url=base_url,
            transport=transport,
        )
        self._candles_provider = GateFuturesMarketDataProvider(client=self._candles_rest)

        self._owns_funding = funding_client is None
        self._funding_client = funding_client or GateFundingHistoryClient(
            base_url=base_url,
            transport=transport,
        )

        self._owns_tiers = risk_tiers_client is None
        self._risk_tiers_client = risk_tiers_client or GateRiskTiersClient(
            base_url=base_url,
            transport=transport,
        )

        self._owns_cs = contract_stats_client is None
        self._cs_client = contract_stats_client or GateContractStatsClient(
            base_url=base_url,
            transport=transport,
        )

    async def close(self) -> None:
        if self._owns_candles:
            await self._candles_rest.close()
        if self._owns_funding:
            await self._funding_client.close()
        if self._owns_tiers:
            await self._risk_tiers_client.close()
        if self._owns_cs:
            await self._cs_client.close()

    async def fetch_contract_snapshots(
        self,
        *,
        include_tickers: bool = True,
        as_of: datetime | None = None,
    ) -> tuple[GateContractSnapshot, ...]:
        """Fetch live `/futures/usdt/contracts` (plus optional `/tickers`) snapshot."""
        now = _ensure_utc(as_of or datetime.now(UTC))
        raw_contracts = await self._candles_rest._get_json("/futures/usdt/contracts")
        if not isinstance(raw_contracts, list):
            raise ValueError("unexpected Gate /contracts payload type")
        raw_tickers = await self._candles_rest.fetch_tickers() if include_tickers else None
        return normalize_gate_contract_snapshots(
            [c for c in raw_contracts if isinstance(c, dict)],
            raw_tickers=raw_tickers,
            snapshot_time=now,
        )

    async def capture_daily_contract_snapshot(
        self,
        *,
        root_dir: Path = DEFAULT_CONTRACT_SNAPSHOT_ROOT,
        include_tickers: bool = True,
        as_of: datetime | None = None,
    ) -> tuple[Path, tuple[GateContractSnapshot, ...]]:
        """Fetch Gate contract universe snapshot and persist daily Parquet atomically."""
        now = _ensure_utc(as_of or datetime.now(UTC))
        snaps = await self.fetch_contract_snapshots(
            include_tickers=include_tickers,
            as_of=now,
        )
        out_path = save_daily_contract_snapshot_parquet(snaps, root_dir=root_dir, as_of=now)
        return out_path, snaps

    async def fetch_funding_history(
        self,
        symbol_or_contract: str,
        *,
        days: int = 90,
        as_of: datetime | None = None,
    ) -> tuple[FundingRateObservation, ...]:
        """Fetch and normalize Gate funding rate history (up to 180d REST retention)."""
        now = _ensure_utc(as_of or datetime.now(UTC))
        mapping, contract = to_gate_contract_symbol(symbol_or_contract)
        raw_items = await self._funding_client.fetch_funding_history(
            contract,
            days=days,
            end_time=now,
        )
        return normalize_gate_funding_rate_payload(
            raw_items,
            symbol=mapping,
            provider_symbol=f"GATE:{mapping.base}{mapping.quote}.P",
            received_time=now,
            as_of=now,
            backfill=True,
        )

    async def fetch_risk_tiers(
        self,
        symbol_or_contract: str,
        *,
        force_refresh: bool = False,
    ) -> tuple[GateRiskLimitTier, ...]:
        """Fetch ascending Gate MMR & max-leverage risk limit tiers for a contract."""
        raw = symbol_or_contract.strip().upper()
        contract = raw if raw.endswith("_USDT") else to_gate_perp_contract_name(raw)
        return await self._risk_tiers_client.fetch_tiers(contract, force_refresh=force_refresh)

    async def get_mmr_for_notional(
        self,
        symbol_or_contract: str,
        *,
        notional_usdt: float = 0.0,
    ) -> tuple[float | None, float | None]:
        """Resolve `(maintenance_rate, leverage_max)` for the tier covering `notional_usdt`."""
        tiers = await self.fetch_risk_tiers(symbol_or_contract)
        return resolve_tier_mmr(tiers, notional_usdt=notional_usdt)

    async def fetch_candles(
        self,
        symbol: str,
        *,
        timeframe: Timeframe = Timeframe.M1,
        limit: int = DEFAULT_CANDLE_LIMIT,
    ) -> OhlcvBatch:
        """Fetch closed OHLCV bars (including multi-page >1000 bars when needed)."""
        return await self._candles_provider.get_closed_ohlcv_history(
            symbol,
            timeframe,
            limit=limit,
        )

    async def fetch_1m_candles(
        self,
        symbol: str,
        *,
        limit: int = 1000,
    ) -> OhlcvBatch:
        """Fetch closed 1m Gate futures candles for intrabar resolution or gap-fill."""
        return await self.fetch_candles(symbol, timeframe=Timeframe.M1, limit=limit)

    async def fetch_contract_stats(
        self,
        symbol_or_contract: str,
        *,
        interval: Literal["5m", "1h"] = "5m",
        limit: int = 12,
        as_of: datetime | None = None,
    ) -> tuple[ContractStatsObservation, ...]:
        """Fetch and normalize closed `/futures/usdt/contract_stats` records."""
        now = _ensure_utc(as_of or datetime.now(UTC))
        mapping, contract = to_gate_contract_symbol(symbol_or_contract)
        raw_items = await self._cs_client.fetch_contract_stats(
            contract,
            interval=interval,
            limit=limit,
        )
        return normalize_contract_stats_payload(
            raw_items,
            symbol=mapping,
            provider_symbol=contract,
            interval=interval,
            received_time=now,
            as_of=now,
            closed_only=True,
        )
