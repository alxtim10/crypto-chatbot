"""Gate.io bulk archive download, Parquet conversion, and local Parquet loaders (N-02).

Reuses the verified download.gatedata.org parsers and checksum ledger in
`gate_history_ingest.py` to convert compressed `.csv.gz` archives into typed,
partitioned Parquet files under `data/processed/gate/` matching the canonical v2.0
schemas, and loads closed candles / causal funding / raw trades cleanly without
fabricating or silently repairing missing bars.
"""

from __future__ import annotations

import csv
import gzip
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from crypto_chatbot.market_data.gate_contract_stats import to_gate_contract_symbol
from crypto_chatbot.market_data.gate_history_ingest import (
    DEFAULT_GATE_RAW_DIR,
    DEFAULT_GATEDATA_BASE_URL,
    VERIFIED_GATEDATA_CANDLESTICK_TYPES,
    BulkIngestSummary,
    GateHistoryIngestor,
    iter_gatedata_trades_csv,
    iter_months,
    parse_gatedata_candlesticks_csv,
    parse_gatedata_funding_applies_csv,
    validate_candle_contiguity,
    validate_dataset_type,
)
from crypto_chatbot.market_data.symbols import SymbolMapping
from crypto_chatbot.schemas.derivatives import FundingRateObservation
from crypto_chatbot.schemas.market import MarketCandle, MarketType, QualityFlag, Timeframe
from crypto_chatbot.storage.repositories import (
    DerivativesRepository,
    GateIngestRepository,
    MarketRepository,
)

DEFAULT_GATE_PROCESSED_DIR = Path("data/processed/gate")

_TIMEFRAME_TO_DATASET: dict[Timeframe, str] = {
    tf: dataset for dataset, tf in VERIFIED_GATEDATA_CANDLESTICK_TYPES.items() if tf is not None
}
_DATASET_TO_TIMEFRAME: dict[str, Timeframe] = {
    dataset: tf for tf, dataset in _TIMEFRAME_TO_DATASET.items()
}

CANDLE_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("open_time_ms", pa.int64(), nullable=False),
        pa.field("close_time_ms", pa.int64(), nullable=False),
        pa.field("open", pa.float64(), nullable=False),
        pa.field("high", pa.float64(), nullable=False),
        pa.field("low", pa.float64(), nullable=False),
        pa.field("close", pa.float64(), nullable=False),
        pa.field("raw_contracts", pa.float64(), nullable=True),
        pa.field("base_volume", pa.float64(), nullable=False),
        pa.field("quote_volume", pa.float64(), nullable=True),
    ]
)

FUNDING_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("observed_time_ms", pa.int64(), nullable=False),
        pa.field("funding_rate", pa.float64(), nullable=False),
        pa.field("rate_per_8h", pa.float64(), nullable=False),
    ]
)

TRADES_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("timestamp_ms", pa.int64(), nullable=False),
        pa.field("trade_id", pa.int64(), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
        pa.field("signed_contracts", pa.float64(), nullable=False),
    ]
)

MARK_PRICES_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("timestamp_ms", pa.int64(), nullable=False),
        pa.field("mark_price", pa.float64(), nullable=False),
        pa.field("index_price", pa.float64(), nullable=False),
        pa.field("last_price", pa.float64(), nullable=False),
    ]
)


def _atomic_write_parquet(
    table: pa.Table,
    target_path: Path,
    *,
    compression: str = "zstd",
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    pq.write_table(table, tmp_path, compression=compression)
    os.replace(tmp_path, target_path)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware UTC")
    return dt.astimezone(UTC)


def _month_range(start: datetime | None, end: datetime | None) -> tuple[str, ...]:
    if start is None or end is None:
        return ()
    s_utc = _ensure_utc(start)
    e_utc = _ensure_utc(end)
    return iter_months(s_utc.strftime("%Y%m"), e_utc.strftime("%Y%m"))


def parse_gatedata_mark_prices_csv(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Parse `mark_prices` CSV (`[0]=ts_s, [1]=mark, [2]=index, [3]=last`) verbatim."""
    rows: list[dict[str, Any]] = []
    for row in csv.reader(lines):
        if not row or len(row) < 4:
            continue
        ts_sec = float(row[0].strip())
        rows.append(
            {
                "timestamp_ms": int(ts_sec * 1000.0),
                "mark_price": float(row[1].strip()),
                "index_price": float(row[2].strip()),
                "last_price": float(row[3].strip()),
            }
        )
    return rows


@dataclass(frozen=True, slots=True)
class ParquetConversionResult:
    """Outcome of converting one raw `.csv.gz` archive into a Parquet file."""

    dataset: str
    contract: str
    yyyymm: str
    source_path: str
    output_path: str
    row_count: int
    status: str  # "converted" | "skipped_exists" | "missing_raw" | "unsupported"
    contiguity_ok: bool | None = None


@dataclass(frozen=True, slots=True)
class ArchiveParquetSummary:
    """Combined summary for download and Parquet conversion operations."""

    ingest_summary: BulkIngestSummary | None
    conversions: tuple[ParquetConversionResult, ...]

    @property
    def converted_files(self) -> int:
        return sum(1 for item in self.conversions if item.status == "converted")

    @property
    def skipped_files(self) -> int:
        return sum(1 for item in self.conversions if item.status == "skipped_exists")

    @property
    def total_rows(self) -> int:
        return sum(item.row_count for item in self.conversions)


def convert_candlesticks_gz_to_parquet(
    raw_gz_path: Path,
    out_parquet_path: Path,
    *,
    symbol: SymbolMapping,
    contract_id: str,
    timeframe: Timeframe,
    quanto_multiplier: Decimal | float | str,
    received_time: datetime | None = None,
    validate_contiguity: bool = True,
    overwrite: bool = False,
) -> tuple[int, str, bool]:
    """Convert one `candlesticks_*.csv.gz` file to canonical Parquet schema."""
    if not raw_gz_path.is_file():
        return 0, "missing_raw", True
    if out_parquet_path.is_file() and not overwrite:
        meta = pq.read_metadata(out_parquet_path)
        return int(meta.num_rows), "skipped_exists", True

    with gzip.open(raw_gz_path, "rt", encoding="utf-8") as gz:
        candles = parse_gatedata_candlesticks_csv(
            gz,
            symbol=symbol,
            contract_id=contract_id,
            timeframe=timeframe,
            quanto_multiplier=quanto_multiplier,
            received_time=received_time,
        )

    contig_ok = True
    if validate_contiguity:
        contig = validate_candle_contiguity(candles, timeframe=timeframe)
        contig_ok = (
            contig.is_contiguous and contig.available_eq_close_ok and contig.backfill_flagged_ok
        )

    rows = [
        {
            "open_time_ms": int(c.open_time.timestamp() * 1000),
            "close_time_ms": int(c.close_time.timestamp() * 1000),
            "open": float(c.open),
            "high": float(c.high),
            "low": float(c.low),
            "close": float(c.close),
            "raw_contracts": c.raw_contracts,
            "base_volume": float(c.base_volume),
            "quote_volume": c.quote_volume,
        }
        for c in candles
    ]
    table = pa.Table.from_pylist(rows, schema=CANDLE_PARQUET_SCHEMA)
    _atomic_write_parquet(table, out_parquet_path)
    return len(candles), "converted", contig_ok


def convert_funding_gz_to_parquet(
    raw_gz_path: Path,
    out_parquet_path: Path,
    *,
    symbol: SymbolMapping,
    contract_id: str,
    received_time: datetime | None = None,
    overwrite: bool = False,
) -> tuple[int, str]:
    """Convert one `funding_applies-*.csv.gz` file to canonical Parquet schema."""
    if not raw_gz_path.is_file():
        return 0, "missing_raw"
    if out_parquet_path.is_file() and not overwrite:
        meta = pq.read_metadata(out_parquet_path)
        return int(meta.num_rows), "skipped_exists"

    with gzip.open(raw_gz_path, "rt", encoding="utf-8") as gz:
        obs = parse_gatedata_funding_applies_csv(
            gz,
            symbol=symbol,
            contract_id=contract_id,
            received_time=received_time,
        )
    rows = [
        {
            "observed_time_ms": int(item.observed_time.timestamp() * 1000),
            "funding_rate": float(item.funding_rate),
            "rate_per_8h": float(item.rate_per_8h),
        }
        for item in obs
    ]
    table = pa.Table.from_pylist(rows, schema=FUNDING_PARQUET_SCHEMA)
    _atomic_write_parquet(table, out_parquet_path)
    return len(rows), "converted"


def convert_trades_gz_to_parquet(
    raw_gz_path: Path,
    out_parquet_path: Path,
    *,
    overwrite: bool = False,
) -> tuple[int, str]:
    """Convert one `trades-*.csv.gz` file to Parquet preserving signed contract `size`."""
    if not raw_gz_path.is_file():
        return 0, "missing_raw"
    if out_parquet_path.is_file() and not overwrite:
        meta = pq.read_metadata(out_parquet_path)
        return int(meta.num_rows), "skipped_exists"

    rows: list[dict[str, Any]] = []
    with gzip.open(raw_gz_path, "rt", encoding="utf-8") as gz:
        for tr in iter_gatedata_trades_csv(gz):
            rows.append(
                {
                    "timestamp_ms": int(tr.timestamp.timestamp() * 1000.0),
                    "trade_id": tr.trade_id,
                    "price": tr.price,
                    "signed_contracts": tr.signed_contracts,
                }
            )
    table = pa.Table.from_pylist(rows, schema=TRADES_PARQUET_SCHEMA)
    _atomic_write_parquet(table, out_parquet_path)
    return len(rows), "converted"


def convert_mark_prices_gz_to_parquet(
    raw_gz_path: Path,
    out_parquet_path: Path,
    *,
    overwrite: bool = False,
) -> tuple[int, str]:
    """Convert one `mark_prices-*.csv.gz` file to canonical Parquet schema."""
    if not raw_gz_path.is_file():
        return 0, "missing_raw"
    if out_parquet_path.is_file() and not overwrite:
        meta = pq.read_metadata(out_parquet_path)
        return int(meta.num_rows), "skipped_exists"

    with gzip.open(raw_gz_path, "rt", encoding="utf-8") as gz:
        rows = parse_gatedata_mark_prices_csv(gz)
    table = pa.Table.from_pylist(rows, schema=MARK_PRICES_PARQUET_SCHEMA)
    _atomic_write_parquet(table, out_parquet_path)
    return len(rows), "converted"


def load_processed_candles_parquet(
    symbol_or_contract: str,
    timeframe: Timeframe | str,
    *,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    as_of: datetime | None = None,
    venue: str = "gate",
) -> tuple[MarketCandle, ...]:
    """Load closed `MarketCandle` bars from processed monthly Parquet files.

    Strict point-in-time guarantee: drops any bar with ``close_time > effective_as_of``
    and never interpolates missing bars.
    """
    tf = timeframe if isinstance(timeframe, Timeframe) else Timeframe(timeframe.strip().lower())
    mapping, contract = to_gate_contract_symbol(symbol_or_contract)
    tf_dir = Path(processed_dir) / tf.value
    if not tf_dir.is_dir():
        return ()

    months_filter = set(_month_range(start_time, end_time))
    files = sorted(tf_dir.glob(f"{contract}-*.parquet"))
    if months_filter:
        files = [f for f in files if f.stem.split("-")[-1] in months_filter]
    if not files:
        return ()

    start_ms = int(_ensure_utc(start_time).timestamp() * 1000) if start_time else None
    end_ms = int(_ensure_utc(end_time).timestamp() * 1000) if end_time else None
    as_of_utc = _ensure_utc(as_of) if as_of is not None else None
    provider_symbol = f"GATE:{mapping.base}{mapping.quote}.P"

    by_open: dict[datetime, MarketCandle] = {}
    for path in files:
        table = pq.read_table(path)
        for row in table.to_pylist():
            open_ms = int(row["open_time_ms"])
            close_ms = int(row["close_time_ms"])
            if start_ms is not None and open_ms < start_ms:
                continue
            if end_ms is not None and open_ms > end_ms:
                continue
            open_time = datetime.fromtimestamp(open_ms / 1000.0, tz=UTC)
            close_time = datetime.fromtimestamp(close_ms / 1000.0, tz=UTC)
            if as_of_utc is not None and close_time > as_of_utc:
                continue
            by_open[open_time] = MarketCandle(
                provider="gate_archive",
                venue=venue,
                canonical_symbol=mapping.canonical_symbol,
                provider_symbol=provider_symbol,
                market_type=MarketType.PERPETUAL,
                timeframe=tf,
                open_time=open_time,
                close_time=close_time,
                received_time=as_of_utc or close_time,
                available_time=close_time,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                raw_contracts=(
                    float(row["raw_contracts"]) if row.get("raw_contracts") is not None else None
                ),
                base_volume=float(row["base_volume"]),
                quote_volume=(
                    float(row["quote_volume"]) if row.get("quote_volume") is not None else None
                ),
                base_unit=mapping.base,
                quote_currency=mapping.quote,
                is_closed=True,
                quality_flags=(QualityFlag.BACKFILL, QualityFlag.QUOTE_VOL_ESTIMATED),
            )
    return tuple(by_open[ts] for ts in sorted(by_open))


def load_processed_funding_parquet(
    symbol_or_contract: str,
    *,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    as_of: datetime | None = None,
    venue: str = "gate",
    funding_interval_hours: float = 8.0,
) -> tuple[FundingRateObservation, ...]:
    """Load point-in-time funding observations from processed `funding_applies` Parquet."""
    mapping, contract = to_gate_contract_symbol(symbol_or_contract)
    funding_dir = Path(processed_dir) / "funding_applies"
    if not funding_dir.is_dir():
        return ()

    months_filter = set(_month_range(start_time, end_time))
    files = sorted(funding_dir.glob(f"{contract}-*.parquet"))
    if months_filter:
        files = [f for f in files if f.stem.split("-")[-1] in months_filter]
    if not files:
        return ()

    start_ms = int(_ensure_utc(start_time).timestamp() * 1000) if start_time else None
    end_ms = int(_ensure_utc(end_time).timestamp() * 1000) if end_time else None
    as_of_utc = _ensure_utc(as_of) if as_of is not None else None
    provider_symbol = f"GATE:{mapping.base}{mapping.quote}.P"

    by_time: dict[datetime, FundingRateObservation] = {}
    for path in files:
        table = pq.read_table(path)
        for row in table.to_pylist():
            obs_ms = int(row["observed_time_ms"])
            if start_ms is not None and obs_ms < start_ms:
                continue
            if end_ms is not None and obs_ms > end_ms:
                continue
            obs_time = datetime.fromtimestamp(obs_ms / 1000.0, tz=UTC)
            if as_of_utc is not None and obs_time > as_of_utc:
                continue
            rate = float(row["funding_rate"])
            rate_8h = float(row["rate_per_8h"])
            by_time[obs_time] = FundingRateObservation(
                provider="gate_archive",
                venue=venue,
                canonical_symbol=mapping.canonical_symbol,
                provider_symbol=provider_symbol,
                market_type=MarketType.PERPETUAL,
                observed_time=obs_time,
                next_funding_time=None,
                received_time=as_of_utc or obs_time,
                available_time=obs_time,
                funding_rate=rate,
                funding_interval_hours=funding_interval_hours,
                rate_per_8h=rate_8h,
                annualized_rate=rate_8h * 3.0 * 365.0,
                quality_flags=(QualityFlag.BACKFILL,),
                raw_payload={"observed_time_ms": obs_ms, "source": "gatedata_parquet"},
            )
    return tuple(by_time[ts] for ts in sorted(by_time))


class GateArchiveManager:
    """High-level manager combining `GateHistoryIngestor` downloads with Parquet storage."""

    def __init__(
        self,
        *,
        raw_dir: Path = DEFAULT_GATE_RAW_DIR,
        processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
        base_url: str = DEFAULT_GATEDATA_BASE_URL,
        multipliers: Mapping[str, Decimal] | None = None,
        market_repository: MarketRepository | None = None,
        derivatives_repository: DerivativesRepository | None = None,
        ledger_repository: GateIngestRepository | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._raw_dir = Path(raw_dir)
        self._processed_dir = Path(processed_dir)
        self._multipliers = dict(multipliers or {})
        self._ingestor = GateHistoryIngestor(
            data_dir=self._raw_dir,
            base_url=base_url,
            market_repository=market_repository,
            derivatives_repository=derivatives_repository,
            ledger_repository=ledger_repository,
            multipliers=self._multipliers,
            transport=transport,
        )

    async def close(self) -> None:
        await self._ingestor.close()

    def _raw_path(self, dataset: str, contract: str, yyyymm: str) -> Path:
        return self._raw_dir / dataset / yyyymm / f"{contract}-{yyyymm}.csv.gz"

    def _parquet_path(self, dataset: str, contract: str, yyyymm: str) -> Path:
        tf = _DATASET_TO_TIMEFRAME.get(dataset)
        if tf is not None:
            return self._processed_dir / tf.value / f"{contract}-{yyyymm}.parquet"
        return self._processed_dir / dataset / f"{contract}-{yyyymm}.parquet"

    def convert_existing_raw(
        self,
        *,
        symbols: Sequence[str],
        from_ym: str,
        to_ym: str,
        datasets: Sequence[str] = ("candlesticks_1m", "funding_applies"),
        overwrite: bool = False,
        validate_contiguity: bool = True,
        as_of: datetime | None = None,
    ) -> ArchiveParquetSummary:
        """Convert existing `.csv.gz` archives under `raw_dir` to Parquet without network."""
        months = iter_months(from_ym, to_ym)
        validated = [validate_dataset_type(d) for d in datasets]
        conversions: list[ParquetConversionResult] = []

        for raw_sym in symbols:
            mapping, contract = to_gate_contract_symbol(raw_sym)
            for dataset in validated:
                for yyyymm in months:
                    raw_path = self._raw_path(dataset, contract, yyyymm)
                    out_path = self._parquet_path(dataset, contract, yyyymm)
                    if not raw_path.is_file():
                        conversions.append(
                            ParquetConversionResult(
                                dataset=dataset,
                                contract=contract,
                                yyyymm=yyyymm,
                                source_path=str(raw_path),
                                output_path=str(out_path),
                                row_count=0,
                                status="missing_raw",
                            )
                        )
                        continue

                    tf = _DATASET_TO_TIMEFRAME.get(dataset)
                    if tf is not None:
                        mult = self._multipliers.get(contract)
                        if mult is None:
                            raise ValueError(f"quanto_multiplier required for {contract} {dataset}")
                        n_rows, status, contig_ok = convert_candlesticks_gz_to_parquet(
                            raw_path,
                            out_path,
                            symbol=mapping,
                            contract_id=contract,
                            timeframe=tf,
                            quanto_multiplier=mult,
                            received_time=as_of,
                            validate_contiguity=validate_contiguity,
                            overwrite=overwrite,
                        )
                    elif dataset == "funding_applies":
                        n_rows, status = convert_funding_gz_to_parquet(
                            raw_path,
                            out_path,
                            symbol=mapping,
                            contract_id=contract,
                            received_time=as_of,
                            overwrite=overwrite,
                        )
                        contig_ok = None
                    elif dataset == "trades":
                        n_rows, status = convert_trades_gz_to_parquet(
                            raw_path,
                            out_path,
                            overwrite=overwrite,
                        )
                        contig_ok = None
                    elif dataset == "mark_prices":
                        n_rows, status = convert_mark_prices_gz_to_parquet(
                            raw_path,
                            out_path,
                            overwrite=overwrite,
                        )
                        contig_ok = None
                    else:
                        n_rows, status, contig_ok = 0, "unsupported", None

                    conversions.append(
                        ParquetConversionResult(
                            dataset=dataset,
                            contract=contract,
                            yyyymm=yyyymm,
                            source_path=str(raw_path),
                            output_path=str(out_path),
                            row_count=n_rows,
                            status=status,
                            contiguity_ok=contig_ok,
                        )
                    )

        return ArchiveParquetSummary(ingest_summary=None, conversions=tuple(conversions))

    async def download_and_convert(
        self,
        *,
        symbols: Sequence[str],
        from_ym: str,
        to_ym: str,
        datasets: Sequence[str] = ("candlesticks_1m", "funding_applies"),
        overwrite_parquet: bool = False,
        validate_contiguity: bool = True,
        as_of: datetime | None = None,
    ) -> ArchiveParquetSummary:
        """Download archives from `download.gatedata.org` and convert them to Parquet."""
        ingest_summary = await self._ingestor.ingest_range(
            symbols=symbols,
            from_ym=from_ym,
            to_ym=to_ym,
            datasets=datasets,
            validate_contiguity=validate_contiguity,
            as_of=as_of,
        )
        parquet_summary = self.convert_existing_raw(
            symbols=symbols,
            from_ym=from_ym,
            to_ym=to_ym,
            datasets=datasets,
            overwrite=overwrite_parquet,
            validate_contiguity=validate_contiguity,
            as_of=as_of,
        )
        return ArchiveParquetSummary(
            ingest_summary=ingest_summary,
            conversions=parquet_summary.conversions,
        )
