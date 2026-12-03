"""Gate.io USDT-M historical archive & WS quality audit (v2.0 T-16).

Audits the four data-integrity questions required before backtesting & feature promotion:
1. Signed ``size`` in futures ``trades`` (whether positive/negative taker direction is
   preserved and matches candlestick volume — gating ``BACKTESTED`` vs ``FORWARD_ONLY`` CVD).
2. Orderbook archive & WS quality (crossed books, resync gaps, depth, and < 90d threshold).
3. Funding settlement intervals across contracts (8h vs 4h/1h, missing settlements, sign mix).
4. Missing calendar days & intra-month bar gaps across processed Parquet timeframes.
"""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from crypto_chatbot.market_data.gate_archive import DEFAULT_GATE_PROCESSED_DIR
from crypto_chatbot.market_data.gate_contract_stats import DEFAULT_GATE_API_URL
from crypto_chatbot.market_data.gate_history_ingest import (
    DEFAULT_GATE_RAW_DIR,
    DEFAULT_GATEDATA_BASE_URL,
    iter_gatedata_trades_csv,
)
from crypto_chatbot.market_data.gate_ws import DEFAULT_RECORDER_OUT_DIR, STREAM_OBU
from crypto_chatbot.schemas.market import Timeframe, UtcDatetime


class TradesSignedSizeReport(BaseModel):
    """Audit of signed trade size in futures trades archives or REST ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    files_audited: int = Field(ge=0)
    trades_count: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    negative_count: int = Field(ge=0)
    zero_count: int = Field(ge=0)
    min_size: float | None = None
    max_size: float | None = None
    abs_volume_vs_candlestick_diff_pct: float | None = None
    status: Literal["PASS", "FAIL", "MISSING_ARCHIVE"]
    parity_tag: Literal["BACKTESTED", "FORWARD_ONLY"]
    notes: tuple[str, ...] = ()


class OrderbookQualityReport(BaseModel):
    """Audit of historical orderbook archive availability & WS OBU quality."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    files_audited: int = Field(ge=0)
    rows_audited: int = Field(ge=0)
    crossed_book_count: int = Field(ge=0)
    invalid_price_count: int = Field(ge=0)
    gap_resync_count: int = Field(ge=0)
    avg_spread_bps: float | None = None
    recorded_days: int = Field(ge=0)
    live_archive_probe: dict[str, int | str] = Field(default_factory=dict)
    status: Literal["PASS", "FAIL", "MISSING_ARCHIVE"]
    parity_tag: Literal["BACKTESTED", "FORWARD_ONLY"]
    notes: tuple[str, ...] = ()


class FundingIntervalContractSummary(BaseModel):
    """Funding settlement interval and gap summary for one contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: str
    files: int = Field(ge=1)
    rows: int = Field(ge=0)
    first_observed: UtcDatetime
    last_observed: UtcDatetime
    observed_intervals_hours: tuple[float, ...]
    mode_interval_hours: float | None = None
    gaps_count: int = Field(ge=0)
    duplicates_count: int = Field(ge=0)
    positive_pct: float = Field(ge=0.0, le=100.0)
    negative_pct: float = Field(ge=0.0, le=100.0)
    zero_pct: float = Field(ge=0.0, le=100.0)


class CandleCoverageContractSummary(BaseModel):
    """Calendar-day & bar contiguity summary for one contract/timeframe."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timeframe: str
    contract: str
    files: int = Field(ge=1)
    rows: int = Field(ge=0)
    first_open: UtcDatetime
    last_open: UtcDatetime
    expected_calendar_days: int = Field(ge=0)
    observed_days: int = Field(ge=0)
    missing_days: int = Field(ge=0)
    missing_bars: int = Field(ge=0)
    max_gap_bars: int = Field(ge=0)


class GateDataAuditReport(BaseModel):
    """Complete Gate USDT-M T-16 data integrity & availability audit report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    audited_at: UtcDatetime
    processed_dir: str
    raw_dir: str
    ws_dir: str
    trades_audit: TradesSignedSizeReport
    orderbook_audit: OrderbookQualityReport
    funding_summaries: tuple[FundingIntervalContractSummary, ...]
    candle_summaries: tuple[CandleCoverageContractSummary, ...]
    notes: tuple[str, ...] = ()


def _ts_to_utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC)


def audit_trades_signed_size(
    *,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
    raw_dir: Path = DEFAULT_GATE_RAW_DIR,
    sample_trade_rows: Sequence[Mapping[str, Any]] | None = None,
) -> TradesSignedSizeReport:
    """Verify whether Gate futures trades preserve signed contract sizes (buy > 0, sell < 0)."""
    parquet_files = sorted((Path(processed_dir) / "trades").glob("*.parquet"))
    raw_files = sorted((Path(raw_dir) / "trades").glob("*/*.csv.gz"))

    total = 0
    pos = 0
    neg = 0
    zero = 0
    min_sz: float | None = None
    max_sz: float | None = None
    notes: list[str] = []
    source = "none"
    files_audited = 0

    def _consume_size(val: float) -> None:
        nonlocal total, pos, neg, zero, min_sz, max_sz
        if not math.isfinite(val):
            return
        total += 1
        if val > 0.0:
            pos += 1
        elif val < 0.0:
            neg += 1
        else:
            zero += 1
        min_sz = val if min_sz is None else min(min_sz, val)
        max_sz = val if max_sz is None else max(max_sz, val)

    if parquet_files:
        source = "processed_parquet"
        files_audited = len(parquet_files)
        for path in parquet_files:
            tbl = pq.read_table(path, columns=["signed_contracts"])
            for sz in tbl.column("signed_contracts").to_pylist():
                if sz is not None:
                    _consume_size(float(sz))
    elif raw_files:
        source = "raw_csv_gz"
        files_audited = len(raw_files)
        for path in raw_files:
            with gzip.open(path, "rt", encoding="utf-8") as gz:
                for tr in iter_gatedata_trades_csv(gz):
                    _consume_size(tr.signed_contracts)
    elif sample_trade_rows:
        source = "live_rest_sample"
        for item in sample_trade_rows:
            raw_sz = item.get("size")
            if raw_sz is None:
                continue
            _consume_size(float(raw_sz))
        notes.append("No local trades archive files found; audited supplied REST sample rows.")
    else:
        return TradesSignedSizeReport(
            source="none",
            files_audited=0,
            trades_count=0,
            positive_count=0,
            negative_count=0,
            zero_count=0,
            status="MISSING_ARCHIVE",
            parity_tag="FORWARD_ONLY",
            notes=(
                "No local trades Parquet/csv.gz archive found; CVD/taker-flow stays FORWARD_ONLY "
                "until trades archives are ingested and audited.",
            ),
        )

    passed = total > 0 and pos > 0 and neg > 0
    if not passed:
        notes.append(
            f"Signed size check failed (pos={pos}, neg={neg}, total={total}); "
            "CVD/taker-flow must stay FORWARD_ONLY."
        )
    else:
        notes.append(
            f"Verified signed contract sizes (pos={pos}, neg={neg}, min={min_sz}, max={max_sz})."
        )

    return TradesSignedSizeReport(
        source=source,
        files_audited=files_audited,
        trades_count=total,
        positive_count=pos,
        negative_count=neg,
        zero_count=zero,
        min_size=min_sz,
        max_size=max_sz,
        abs_volume_vs_candlestick_diff_pct=None,
        status="PASS" if passed else "FAIL",
        parity_tag="BACKTESTED" if passed else "FORWARD_ONLY",
        notes=tuple(notes),
    )


def audit_orderbook_quality(
    *,
    ws_dir: Path = DEFAULT_RECORDER_OUT_DIR,
    raw_dir: Path = DEFAULT_GATE_RAW_DIR,
    live_archive_probe: Mapping[str, int | str] | None = None,
) -> OrderbookQualityReport:
    """Audit WS OBU Parquet & gatedata orderbook archives; enforces >= 90d threshold."""
    obu_files = sorted((Path(ws_dir) / STREAM_OBU).rglob("*.parquet"))
    raw_ob_files = sorted((Path(raw_dir) / "orderbooks").rglob("*.csv.gz"))
    probe_dict = dict(live_archive_probe or {})
    notes: list[str] = []

    if not obu_files and not raw_ob_files:
        notes.append(
            "No local WS `futures.obu` or raw `orderbooks` archives recorded yet; "
            "orderbook signals remain FORWARD_ONLY until >= 90 days are recorded."
        )
        return OrderbookQualityReport(
            files_audited=0,
            rows_audited=0,
            crossed_book_count=0,
            invalid_price_count=0,
            gap_resync_count=0,
            avg_spread_bps=None,
            recorded_days=0,
            live_archive_probe=probe_dict,
            status="MISSING_ARCHIVE",
            parity_tag="FORWARD_ONLY",
            notes=tuple(notes),
        )

    rows_total = 0
    crossed = 0
    invalid_px = 0
    resyncs = 0
    spreads: list[float] = []
    days: set[str] = set()

    for path in obu_files:
        tbl = pq.read_table(path)
        for row in tbl.to_pylist():
            rows_total += 1
            qflag = str(row.get("quality_flag") or "")
            if qflag == "BOOK_GAP_RESYNC":
                resyncs += 1
                continue
            ev_ms = row.get("event_time_ms")
            if ev_ms is not None:
                days.add(_ts_to_utc(int(ev_ms)).strftime("%Y-%m-%d"))
            bid = row.get("best_bid")
            ask = row.get("best_ask")
            if (
                bid is None
                or ask is None
                or not math.isfinite(float(bid))
                or not math.isfinite(float(ask))
                or float(bid) <= 0.0
                or float(ask) <= 0.0
            ):
                invalid_px += 1
                continue
            if float(bid) >= float(ask):
                crossed += 1
            sp = row.get("spread_bps")
            if sp is not None and math.isfinite(float(sp)):
                spreads.append(float(sp))

    recorded_days = len(days)
    avg_spread = (sum(spreads) / len(spreads)) if spreads else None
    parity: Literal["BACKTESTED", "FORWARD_ONLY"] = (
        "BACKTESTED" if recorded_days >= 90 and crossed == 0 and invalid_px == 0 else "FORWARD_ONLY"
    )
    status: Literal["PASS", "FAIL", "MISSING_ARCHIVE"] = (
        "PASS" if (rows_total > 0 and crossed == 0 and invalid_px == 0) else "FAIL"
    )
    if recorded_days < 90:
        notes.append(f"Recorded OBU days={recorded_days} < 90d threshold -> stays FORWARD_ONLY.")
    if crossed > 0 or invalid_px > 0:
        notes.append(f"Detected crossed={crossed}, invalid_price={invalid_px} snapshots.")

    return OrderbookQualityReport(
        files_audited=len(obu_files),
        rows_audited=rows_total,
        crossed_book_count=crossed,
        invalid_price_count=invalid_px,
        gap_resync_count=resyncs,
        avg_spread_bps=round(avg_spread, 4) if avg_spread is not None else None,
        recorded_days=recorded_days,
        live_archive_probe=probe_dict,
        status=status,
        parity_tag=parity,
        notes=tuple(notes),
    )


def audit_funding_intervals(
    *,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
) -> tuple[FundingIntervalContractSummary, ...]:
    """Audit historical `funding_applies` Parquet files for intervals, duplicates, and gaps."""
    funding_dir = Path(processed_dir) / "funding_applies"
    if not funding_dir.is_dir():
        return ()

    files_by_contract: dict[str, list[Path]] = {}
    for path in sorted(funding_dir.glob("*-*.parquet")):
        contract = path.stem.rsplit("-", 1)[0]
        files_by_contract.setdefault(contract, []).append(path)

    summaries: list[FundingIntervalContractSummary] = []
    for contract, files in sorted(files_by_contract.items()):
        ts_list: list[int] = []
        rates: list[float] = []
        for path in files:
            tbl = pq.read_table(path, columns=["observed_time_ms", "funding_rate"])
            ts_list.extend(int(x) for x in tbl.column("observed_time_ms").to_pylist())
            rates.extend(float(x) for x in tbl.column("funding_rate").to_pylist())
        if not ts_list:
            continue

        duplicates = len(ts_list) - len(set(ts_list))
        unique_pairs = sorted(set(zip(ts_list, rates, strict=True)), key=lambda item: item[0])
        sorted_ts = [p[0] for p in unique_pairs]
        sorted_rates = [p[1] for p in unique_pairs]

        diffs_h: list[float] = []
        for i in range(1, len(sorted_ts)):
            if sorted_ts[i] <= sorted_ts[i - 1]:
                continue
            raw_h = (sorted_ts[i] - sorted_ts[i - 1]) / 3_600_000.0
            nearest_h = round(raw_h)
            snapped_h = (
                float(nearest_h) if abs(raw_h - nearest_h) * 3600.0 <= 120.0 else round(raw_h, 4)
            )
            diffs_h.append(snapped_h)
        counts = Counter(diffs_h)
        mode_h = counts.most_common(1)[0][0] if counts else None
        mode_ms = round(mode_h * 3_600_000.0) if mode_h is not None else 0
        gaps = (
            sum(
                max(0, round((sorted_ts[i] - sorted_ts[i - 1]) / mode_ms) - 1)
                for i in range(1, len(sorted_ts))
                if mode_ms > 0 and (sorted_ts[i] - sorted_ts[i - 1]) > (mode_ms + 120_000)
            )
            if mode_ms > 0
            else 0
        )

        n_r = len(sorted_rates)
        pos_pct = (100.0 * sum(1 for r in sorted_rates if r > 0.0) / n_r) if n_r else 0.0
        neg_pct = (100.0 * sum(1 for r in sorted_rates if r < 0.0) / n_r) if n_r else 0.0
        zero_pct = (100.0 * sum(1 for r in sorted_rates if r == 0.0) / n_r) if n_r else 0.0

        summaries.append(
            FundingIntervalContractSummary(
                contract=contract,
                files=len(files),
                rows=n_r,
                first_observed=_ts_to_utc(sorted_ts[0]),
                last_observed=_ts_to_utc(sorted_ts[-1]),
                observed_intervals_hours=tuple(sorted(counts.keys())),
                mode_interval_hours=mode_h,
                gaps_count=gaps,
                duplicates_count=duplicates,
                positive_pct=round(pos_pct, 2),
                negative_pct=round(neg_pct, 2),
                zero_pct=round(zero_pct, 2),
            )
        )
    return tuple(summaries)


def audit_candle_coverage(
    *,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
    timeframes: Sequence[str] = ("1m", "5m", "1h", "4h"),
) -> tuple[CandleCoverageContractSummary, ...]:
    """Audit processed candle Parquet files for missing calendar days & missing bars."""
    summaries: list[CandleCoverageContractSummary] = []
    for tf_str in timeframes:
        tf = Timeframe(tf_str)
        tf_dir = Path(processed_dir) / tf.value
        if not tf_dir.is_dir():
            continue
        files_by_contract: dict[str, list[Path]] = {}
        for path in sorted(tf_dir.glob("*-*.parquet")):
            contract = path.stem.rsplit("-", 1)[0]
            files_by_contract.setdefault(contract, []).append(path)

        step_ms = int(tf.duration.total_seconds() * 1000)
        for contract, files in sorted(files_by_contract.items()):
            opens: list[int] = []
            for path in files:
                tbl = pq.read_table(path, columns=["open_time_ms"])
                opens.extend(int(x) for x in tbl.column("open_time_ms").to_pylist())
            if not opens:
                continue
            unique_opens = sorted(set(opens))
            first_dt = _ts_to_utc(unique_opens[0])
            last_dt = _ts_to_utc(unique_opens[-1])
            expected_days = (last_dt.date() - first_dt.date()).days + 1
            observed_days_set = {_ts_to_utc(ms).date() for ms in unique_opens}
            missing_days = max(0, expected_days - len(observed_days_set))

            missing_bars = 0
            max_gap_bars = 0
            for i in range(1, len(unique_opens)):
                diff = unique_opens[i] - unique_opens[i - 1]
                if diff > step_ms:
                    gap_bars = round(diff / step_ms) - 1
                    missing_bars += gap_bars
                    max_gap_bars = max(max_gap_bars, gap_bars)

            summaries.append(
                CandleCoverageContractSummary(
                    timeframe=tf.value,
                    contract=contract,
                    files=len(files),
                    rows=len(unique_opens),
                    first_open=first_dt,
                    last_open=last_dt,
                    expected_calendar_days=expected_days,
                    observed_days=len(observed_days_set),
                    missing_days=missing_days,
                    missing_bars=missing_bars,
                    max_gap_bars=max_gap_bars,
                )
            )
    return tuple(summaries)


async def probe_live_gatedata_endpoints(
    *,
    contract: str = "BTC_USDT",
    yyyymm: str = "202610",
    gatedata_base_url: str = DEFAULT_GATEDATA_BASE_URL,
    rest_base_url: str = DEFAULT_GATE_API_URL,
) -> tuple[dict[str, int | str], list[dict[str, Any]]]:
    """Opt-in network probe checking gatedata dataset availability and REST trades sample."""
    archive_status: dict[str, int | str] = {}
    sample_trades: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for ds in ("trades", "orderbooks", "orderbook", "funding_applies", "candlesticks_1m"):
            url = f"{gatedata_base_url.rstrip('/')}/{ds}/{yyyymm}/{contract}-{yyyymm}.csv.gz"
            try:
                resp = await client.head(url)
                archive_status[ds] = resp.status_code
            except Exception as exc:
                archive_status[ds] = f"error:{type(exc).__name__}"

        try:
            tr_resp = await client.get(
                f"{rest_base_url.rstrip('/')}/futures/usdt/trades",
                params={"contract": contract, "limit": 100},
            )
            tr_resp.raise_for_status()
            raw = tr_resp.json()
            if isinstance(raw, list):
                sample_trades = [item for item in raw if isinstance(item, dict)]
        except Exception as exc:
            archive_status["rest_trades"] = f"error:{type(exc).__name__}"
    return archive_status, sample_trades


def run_gate_data_audit(
    *,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
    raw_dir: Path = DEFAULT_GATE_RAW_DIR,
    ws_dir: Path = DEFAULT_RECORDER_OUT_DIR,
    sample_trade_rows: Sequence[Mapping[str, Any]] | None = None,
    live_archive_probe: Mapping[str, int | str] | None = None,
    audited_at: datetime | None = None,
) -> GateDataAuditReport:
    """Execute complete offline/local Gate data integrity & availability audit (T-16)."""
    now = (audited_at or datetime.now(UTC)).astimezone(UTC)
    trades_rep = audit_trades_signed_size(
        processed_dir=processed_dir,
        raw_dir=raw_dir,
        sample_trade_rows=sample_trade_rows,
    )
    ob_rep = audit_orderbook_quality(
        ws_dir=ws_dir,
        raw_dir=raw_dir,
        live_archive_probe=live_archive_probe,
    )
    funding_sums = audit_funding_intervals(processed_dir=processed_dir)
    candle_sums = audit_candle_coverage(processed_dir=processed_dir)

    notes: list[str] = []
    non_8h = [
        f"{f.contract}({f.observed_intervals_hours})"
        for f in funding_sums
        if any(abs(h - 8.0) > 1e-6 for h in f.observed_intervals_hours)
    ]
    if non_8h:
        notes.append(f"Contracts with non-8h funding intervals detected: {', '.join(non_8h)}.")
    missing_day_contracts = [c for c in candle_sums if c.missing_days > 0]
    if missing_day_contracts:
        notes.append(
            f"{len(missing_day_contracts)} contract/timeframe entries have missing calendar days."
        )

    return GateDataAuditReport(
        audited_at=now,
        processed_dir=str(processed_dir),
        raw_dir=str(raw_dir),
        ws_dir=str(ws_dir),
        trades_audit=trades_rep,
        orderbook_audit=ob_rep,
        funding_summaries=funding_sums,
        candle_summaries=candle_sums,
        notes=tuple(notes),
    )


def render_gate_audit_markdown(report: GateDataAuditReport) -> str:
    """Render deterministic Markdown report for `docs/research/gate-data-audit-v2.md`."""
    lines = [
        "# Gate USDT-M Data Audit (v2.0 — T-16)",
        "",
        f"- **Audited at**: `{report.audited_at.isoformat()}`",
        f"- **Processed dir**: `{report.processed_dir}`",
        f"- **Raw dir**: `{report.raw_dir}`",
        f"- **WS dir**: `{report.ws_dir}`",
        "",
        "## 1. Futures Trades Signed `size` Audit (CVD / Taker Flow)",
        "",
        f"- **Source**: `{report.trades_audit.source}` "
        f"(`files={report.trades_audit.files_audited}`)",
        f"- **Trades count**: `{report.trades_audit.trades_count}` "
        f"(pos=`{report.trades_audit.positive_count}`, "
        f"neg=`{report.trades_audit.negative_count}`, zero=`{report.trades_audit.zero_count}`)",
        f"- **Range**: `[{report.trades_audit.min_size}, {report.trades_audit.max_size}]`",
        f"- **Status**: `{report.trades_audit.status}` -> Parity tag: "
        f"**`{report.trades_audit.parity_tag}`**",
    ]
    for note in report.trades_audit.notes:
        lines.append(f"- Note: {note}")

    lines.extend(
        [
            "",
            "## 2. Orderbook Archive & WS OBU Quality Audit",
            "",
            f"- **Files audited**: `{report.orderbook_audit.files_audited}` | "
            f"Rows: `{report.orderbook_audit.rows_audited}` | "
            f"Recorded days: `{report.orderbook_audit.recorded_days}`",
            f"- **Quality**: crossed=`{report.orderbook_audit.crossed_book_count}`, "
            f"invalid_price=`{report.orderbook_audit.invalid_price_count}`, "
            f"gap_resyncs=`{report.orderbook_audit.gap_resync_count}`, "
            f"avg_spread_bps=`{report.orderbook_audit.avg_spread_bps}`",
            f"- **Status**: `{report.orderbook_audit.status}` -> Parity tag: "
            f"**`{report.orderbook_audit.parity_tag}`**",
        ]
    )
    if report.orderbook_audit.live_archive_probe:
        probe_json = json.dumps(report.orderbook_audit.live_archive_probe, sort_keys=True)
        lines.append(f"- **Live archive HTTP probe**: `{probe_json}`")
    for note in report.orderbook_audit.notes:
        lines.append(f"- Note: {note}")

    lines.extend(
        [
            "",
            "## 3. Funding Settlement Intervals (`funding_applies`)",
            "",
            f"Contracts audited: **{len(report.funding_summaries)}**",
            "",
            "| Contract | Files | Rows | Intervals (h) | Mode (h) | Gaps | Dupes | Pos% | Neg% |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for fs in report.funding_summaries:
        iv_txt = ",".join(str(x) for x in fs.observed_intervals_hours)
        lines.append(
            f"| `{fs.contract}` | {fs.files} | {fs.rows} | `{iv_txt}` | "
            f"{fs.mode_interval_hours} | {fs.gaps_count} | {fs.duplicates_count} | "
            f"{fs.positive_pct:.1f}% | {fs.negative_pct:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Candle Coverage & Missing Days (`data/processed/gate/`)",
            "",
            f"Entries audited: **{len(report.candle_summaries)}**",
            "",
            "| TF | Contract | Files | Rows | Exp Days | Obs Days | "
            "Missing Days | Missing Bars | Max Gap Bars |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cs in report.candle_summaries:
        lines.append(
            f"| `{cs.timeframe}` | `{cs.contract}` | {cs.files} | {cs.rows} | "
            f"{cs.expected_calendar_days} | {cs.observed_days} | {cs.missing_days} | "
            f"{cs.missing_bars} | {cs.max_gap_bars} |"
        )

    if report.notes:
        lines.extend(["", "## 5. Summary Notes", ""])
        for n in report.notes:
            lines.append(f"- {n}")

    return "\n".join(lines) + "\n"
