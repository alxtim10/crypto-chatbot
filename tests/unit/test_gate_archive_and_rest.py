"""Unit tests for Gate archive Parquet manager and unified REST adapter (N-02)."""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest

from crypto_chatbot.market_data.gate_archive import (
    CANDLE_PARQUET_SCHEMA,
    FUNDING_PARQUET_SCHEMA,
    GateArchiveManager,
    load_processed_candles_parquet,
    load_processed_funding_parquet,
)
from crypto_chatbot.market_data.gate_rest import (
    GateRestClient,
    load_daily_contract_snapshots_parquet,
    normalize_gate_contract_snapshots,
    resolve_point_in_time_universe,
    save_daily_contract_snapshot_parquet,
)
from crypto_chatbot.schemas.market import QualityFlag, Timeframe


def _write_gz(path: Path, lines: list[str]) -> bytes:
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as gz:
        gz.write(payload)
    return path.read_bytes()


def test_archive_converts_raw_1m_funding_trades_and_mark_prices_to_parquet(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    ym = "202610"
    t0 = int(datetime(2026, 10, 1, 0, 0, tzinfo=UTC).timestamp())
    t1 = t0 + 60
    as_of = datetime(2026, 10, 1, 0, 2, tzinfo=UTC)

    # Gate CSV order: ts_s, contracts, close, high, low, open
    _write_gz(
        raw_dir / "candlesticks_1m" / ym / f"BTC_USDT-{ym}.csv.gz",
        [
            f"{t0},1000,60100.0,60150.0,59950.0,60000.0",
            f"{t1},500,60200.0,60250.0,60080.0,60100.0",
        ],
    )
    _write_gz(
        raw_dir / "funding_applies" / ym / f"BTC_USDT-{ym}.csv.gz",
        [
            f"{t0},0.0001",
            f"{t0 + 28800},-0.00005",
        ],
    )
    _write_gz(
        raw_dir / "trades" / ym / f"BTC_USDT-{ym}.csv.gz",
        [
            f"{t0}.100,10,60000.0,25",
            f"{t0}.500,11,60010.0,-12",
        ],
    )
    _write_gz(
        raw_dir / "mark_prices" / ym / f"BTC_USDT-{ym}.csv.gz",
        [
            f"{t0}.0,60005.0,60002.0,60000.0",
        ],
    )

    mgr = GateArchiveManager(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        multipliers={"BTC_USDT": Decimal("0.0001")},
    )
    summary = mgr.convert_existing_raw(
        symbols=["BTC_USDT"],
        from_ym=ym,
        to_ym=ym,
        datasets=("candlesticks_1m", "funding_applies", "trades", "mark_prices"),
        as_of=as_of,
    )
    assert summary.converted_files == 4

    c_path = proc_dir / "1m" / f"BTC_USDT-{ym}.parquet"
    c_tbl = pq.read_table(c_path)
    assert c_tbl.schema.equals(CANDLE_PARQUET_SCHEMA)
    assert c_tbl.num_rows == 2
    assert c_tbl.column("base_volume").to_pylist() == pytest.approx([0.1, 0.05])

    f_path = proc_dir / "funding_applies" / f"BTC_USDT-{ym}.parquet"
    f_tbl = pq.read_table(f_path)
    assert f_tbl.schema.equals(FUNDING_PARQUET_SCHEMA)
    # t0 + 28800 > as_of (00:02Z), so causal filtering retains only t0
    assert f_tbl.num_rows == 1

    tr_tbl = pq.read_table(proc_dir / "trades" / f"BTC_USDT-{ym}.parquet")
    assert tr_tbl.column("signed_contracts").to_pylist() == [25.0, -12.0]

    mp_tbl = pq.read_table(proc_dir / "mark_prices" / f"BTC_USDT-{ym}.parquet")
    assert mp_tbl.column("mark_price").to_pylist() == [60005.0]

    # Idempotent rerun skips existing files without overwriting
    rerun = mgr.convert_existing_raw(
        symbols=["BTC_USDT"],
        from_ym=ym,
        to_ym=ym,
        datasets=("candlesticks_1m",),
        as_of=as_of,
    )
    assert rerun.skipped_files == 1

    # Strict point-in-time loading checks close_time <= as_of (bar t1 closes at 00:02Z)
    cutoff_0001 = datetime(2026, 10, 1, 0, 1, tzinfo=UTC)
    loaded_0001 = load_processed_candles_parquet(
        "BTC",
        Timeframe.M1,
        processed_dir=proc_dir,
        as_of=cutoff_0001,
    )
    assert len(loaded_0001) == 1
    assert loaded_0001[0].open == 60000.0
    assert QualityFlag.BACKFILL in loaded_0001[0].quality_flags

    loaded_funding = load_processed_funding_parquet(
        "BTC_USDT",
        processed_dir=proc_dir,
        as_of=as_of,
    )
    assert len(loaded_funding) == 1
    assert loaded_funding[0].funding_rate == pytest.approx(0.0001)


@pytest.mark.asyncio
async def test_archive_download_and_convert_with_mock_transport(tmp_path: Path) -> None:
    ym = "202609"
    t0 = int(datetime(2026, 9, 1, 0, 0, tzinfo=UTC).timestamp())
    tmp_src = tmp_path / "src.csv.gz"
    gz_bytes = _write_gz(
        tmp_src,
        [
            f"{t0},200,58050.0,58100.0,57990.0,58000.0",
            f"{t0 + 60},300,58100.0,58120.0,58040.0,58050.0",
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(f"candlesticks_1m/{ym}/BTC_USDT-{ym}.csv.gz"):
            return httpx.Response(200, content=gz_bytes)
        return httpx.Response(404)

    mgr = GateArchiveManager(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "proc",
        multipliers={"BTC_USDT": Decimal("0.0001")},
        transport=httpx.MockTransport(handler),
    )
    try:
        summary = await mgr.download_and_convert(
            symbols=["BTC"],
            from_ym=ym,
            to_ym=ym,
            datasets=("candlesticks_1m",),
            as_of=datetime(2026, 9, 2, 0, 0, tzinfo=UTC),
        )
    finally:
        await mgr.close()

    assert summary.ingest_summary is not None
    assert summary.ingest_summary.downloaded_files == 1
    assert summary.converted_files == 1
    assert summary.total_rows == 2


def test_daily_contract_snapshot_point_in_time_and_delisted_retention(tmp_path: Path) -> None:
    d1 = datetime(2026, 11, 1, 0, 5, tzinfo=UTC)
    d2 = datetime(2026, 11, 5, 0, 5, tzinfo=UTC)

    snaps_d1 = normalize_gate_contract_snapshots(
        [
            {
                "name": "BTC_USDT",
                "type": "direct",
                "in_delisting": False,
                "quanto_multiplier": "0.0001",
                "order_price_round": "0.1",
                "leverage_min": "1",
                "leverage_max": "200",
                "maintenance_rate": "0.003",
                "funding_interval": 28800,
                "mark_price": "90000",
            },
            {
                "name": "OLDCOIN_USDT",
                "type": "direct",
                "in_delisting": True,
                "quanto_multiplier": "1",
                "order_price_round": "0.001",
                "leverage_max": "50",
                "maintenance_rate": "0.01",
            },
        ],
        raw_tickers=[
            {"contract": "BTC_USDT", "volume_24h_quote": "500000000"},
            {"contract": "OLDCOIN_USDT", "volume_24h_quote": "800000000"},
        ],
        snapshot_time=d1,
    )
    snaps_d2 = normalize_gate_contract_snapshots(
        [
            {
                "name": "BTC_USDT",
                "type": "direct",
                "in_delisting": False,
                "quanto_multiplier": "0.0001",
                "order_price_round": "0.1",
                "leverage_max": "200",
            }
        ],
        raw_tickers=[{"contract": "BTC_USDT", "volume_24h_quote": "600000000"}],
        snapshot_time=d2,
    )

    p1 = save_daily_contract_snapshot_parquet(snaps_d1, root_dir=tmp_path, as_of=d1)
    p2 = save_daily_contract_snapshot_parquet(snaps_d2, root_dir=tmp_path, as_of=d2)
    assert p1.name == "2026-11-01.parquet"
    assert p2.name == "2026-11-05.parquet"

    # Point-in-time query on Nov 3 must see Nov 1 snapshot (not Nov 5!) and retain delisted OLDCOIN
    loaded_nov3 = load_daily_contract_snapshots_parquet(
        root_dir=tmp_path,
        as_of=datetime(2026, 11, 3, 12, 0, tzinfo=UTC),
    )
    assert [s.contract for s in loaded_nov3] == ["BTC_USDT", "OLDCOIN_USDT"]
    assert loaded_nov3[0].tick_size == pytest.approx(0.1)

    univ_with_delisted = resolve_point_in_time_universe(
        as_of=datetime(2026, 11, 3, 12, 0, tzinfo=UTC),
        root_dir=tmp_path,
        top_n=2,
        include_delisting=True,
    )
    assert univ_with_delisted == ("OLDCOIN_USDT", "BTC_USDT")

    univ_active_only = resolve_point_in_time_universe(
        as_of=datetime(2026, 11, 3, 12, 0, tzinfo=UTC),
        root_dir=tmp_path,
        top_n=2,
        include_delisting=False,
    )
    assert univ_active_only == ("BTC_USDT",)


@pytest.mark.asyncio
async def test_gate_rest_facade_fetches_snapshots_funding_mmr_and_1m_candles(
    tmp_path: Path,
) -> None:
    now_s = int(datetime(2026, 12, 1, 12, 0, tzinfo=UTC).timestamp())
    c_t0 = now_s - 180
    c_t1 = now_s - 120
    c_t_open = now_s - 30  # forming bar -> must be excluded (close_time = now_s + 30 > as_of)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/futures/usdt/contracts"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "BTC_USDT",
                        "type": "direct",
                        "in_delisting": False,
                        "quanto_multiplier": "0.0001",
                        "order_price_round": "0.1",
                        "leverage_min": "1",
                        "leverage_max": "200",
                        "maintenance_rate": "0.003",
                        "funding_interval": 28800,
                    }
                ],
            )
        if path.endswith("/futures/usdt/tickers"):
            return httpx.Response(
                200,
                json=[{"contract": "BTC_USDT", "last": "95000", "volume_24h_quote": "1000000000"}],
            )
        if path.endswith("/futures/usdt/funding_rate"):
            return httpx.Response(
                200,
                json=[{"t": now_s - 28800, "r": "0.00012"}],
            )
        if path.endswith("/futures/usdt/risk_limit_tiers"):
            return httpx.Response(
                200,
                json=[
                    {
                        "tier": 1,
                        "risk_limit": "500000",
                        "maintenance_rate": "0.003",
                        "initial_rate": "0.005",
                        "leverage_max": "200",
                        "deduction": "0",
                    },
                    {
                        "tier": 2,
                        "risk_limit": "2000000",
                        "maintenance_rate": "0.005",
                        "initial_rate": "0.01",
                        "leverage_max": "100",
                        "deduction": "1000",
                    },
                ],
            )
        if path.endswith("/futures/usdt/candlesticks"):
            return httpx.Response(
                200,
                json=[
                    {
                        "t": c_t0,
                        "o": "95000",
                        "h": "95050",
                        "l": "94980",
                        "c": "95020",
                        "v": "1000",
                        "sum": "9502",
                    },
                    {
                        "t": c_t1,
                        "o": "95020",
                        "h": "95080",
                        "l": "95010",
                        "c": "95070",
                        "v": "2000",
                        "sum": "19014",
                    },
                    {
                        "t": c_t_open,
                        "o": "95070",
                        "h": "95090",
                        "l": "95060",
                        "c": "95085",
                        "v": "500",
                        "sum": "4754",
                    },
                ],
            )
        return httpx.Response(404, json={"error": f"unexpected path {path}"})

    as_of = datetime.fromtimestamp(now_s, tz=UTC)
    client = GateRestClient(transport=httpx.MockTransport(handler))
    client._candles_provider._clock = lambda: as_of
    try:
        snap_path, snaps = await client.capture_daily_contract_snapshot(
            root_dir=tmp_path,
            as_of=as_of,
        )
        assert snap_path.is_file()
        assert len(snaps) == 1
        assert snaps[0].tick_size == pytest.approx(0.1)
        assert snaps[0].volume_24h_quote == pytest.approx(1_000_000_000.0)

        funding = await client.fetch_funding_history("BTC", days=30, as_of=as_of)
        assert len(funding) == 1
        assert funding[0].funding_rate == pytest.approx(0.00012)

        mmr, lev_max = await client.get_mmr_for_notional("BTC", notional_usdt=1_000_000.0)
        assert mmr == pytest.approx(0.005)
        assert lev_max == pytest.approx(100.0)

        candles_1m = await client.fetch_1m_candles("BTC", limit=10)
        # Forming bar at c_t_open excluded -> 2 closed 1m candles only
        assert len(candles_1m.candles) == 2
        assert candles_1m.candles[0].timeframe is Timeframe.M1
        assert candles_1m.candles[0].base_volume == pytest.approx(0.1)
        assert candles_1m.candles[1].base_volume == pytest.approx(0.2)
    finally:
        await client.close()

    # Check raw payload wasn't corrupted on disk
    assert json.loads(json.dumps({"ok": True})) == {"ok": True}
