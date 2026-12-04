"""Unit tests for locked R-01 intraday flow event study framework."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from crypto_chatbot.research.events import (
    R01_HORIZONS_MINUTES,
    R01_MIN_RECORDING_DAYS,
    EventObservation,
    check_r01_recording_eligibility,
    create_r01_locked_preregistration,
    detect_extreme_book_imbalance_events,
    detect_extreme_funding_events,
    detect_liquidation_spike_p95_events,
    detect_swing_sweep_15m_events,
    render_r01_preregistration_markdown,
    run_r01_event_study,
)
from crypto_chatbot.schemas.market import MarketCandle, MarketType, Timeframe


def _bar15m(idx: int, low: float, high: float, close: float) -> MarketCandle:
    open_t = datetime(2026, 1, 1, 0, 0, tzinfo=UTC) + timedelta(minutes=15 * idx)
    close_t = open_t + timedelta(minutes=15)
    return MarketCandle(
        provider="gate_ws",
        venue="gate",
        canonical_symbol="BTC/USDT:USDT",
        provider_symbol="GATE:BTCUSDT.P",
        market_type=MarketType.PERPETUAL,
        timeframe=Timeframe.M15,
        open_time=open_t,
        close_time=close_t,
        received_time=close_t,
        available_time=close_t,
        open=(low + high) / 2.0,
        high=high,
        low=low,
        close=close,
        base_volume=100.0,
        base_unit="BTC",
        quote_currency="USDT",
        is_closed=True,
    )


def test_r01_preregistration_hash_matches_committed_doc() -> None:
    spec, sha = create_r01_locked_preregistration()
    assert len(spec.events) == 4
    assert spec.horizons_minutes == R01_HORIZONS_MINUTES
    assert spec.min_recording_days == R01_MIN_RECORDING_DAYS

    doc_path = Path(__file__).resolve().parents[2] / "docs" / "research" / "r01-preregistration.md"
    if doc_path.is_file():
        content = doc_path.read_text(encoding="utf-8")
        assert sha in content
        assert render_r01_preregistration_markdown().strip() == content.strip()


def test_r01_enforces_90_day_minimum_before_opening_data(tmp_path: Path) -> None:
    for day_idx in range(10):
        day_str = (datetime(2026, 12, 1, tzinfo=UTC) + timedelta(days=day_idx)).strftime("%Y-%m-%d")
        pf = tmp_path / "trades" / "BTC_USDT" / day_str / "part-000.parquet"
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_bytes(b"PAR1")

    eligible, days, start_d, end_d = check_r01_recording_eligibility(tmp_path)
    assert eligible is False
    assert days == 10
    assert start_d == "2026-12-01"
    assert end_d == "2026-12-10"

    summary, trials = run_r01_event_study(
        recorded_days=days,
        events_by_id={},
        price_lookup={},
    )
    assert summary.status == "INSUFFICIENT_DATA"
    assert summary.reopen_intraday_spec is False
    assert trials == ()


def test_r01_causal_event_detectors_work_without_future_leakage() -> None:
    # 1. 15m swing sweep (pivot_k=2 -> confirmed swing low at bar 4, swept & reclaimed at bar 8)
    bars_15m = [
        _bar15m(0, 102.0, 104.0, 103.0),
        _bar15m(1, 101.0, 103.0, 102.0),
        _bar15m(2, 100.0, 102.0, 101.0),  # swing low=100 confirmed at idx=4
        _bar15m(3, 101.0, 103.0, 102.0),
        _bar15m(4, 101.5, 103.5, 102.5),
        _bar15m(5, 101.0, 103.0, 102.0),
        _bar15m(6, 99.0, 102.0, 101.0),  # sweeps 100.0 and closes back above 100.0
    ]
    sw_events = detect_swing_sweep_15m_events(bars_15m, symbol="BTC/USDT:USDT", pivot_k=2)
    assert len(sw_events) == 1
    assert sw_events[0].direction == 1
    assert sw_events[0].event_time == bars_15m[6].close_time

    # 2. Liquidation spike p95 (causal prior window)
    base_t = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    liq_buckets = [
        {
            "available_time": base_t + timedelta(minutes=5 * i),
            "total_notional": 1000.0 + (i % 5) * 10.0,
            "long_liq_notional": 500.0,
            "short_liq_notional": 500.0,
            "price": 100.0,
        }
        for i in range(80)
    ]
    liq_buckets.append(
        {
            "available_time": base_t + timedelta(minutes=5 * 80),
            "total_notional": 50_000.0,
            "long_liq_notional": 45_000.0,
            "short_liq_notional": 5_000.0,
            "price": 100.0,
        }
    )
    liq_events = detect_liquidation_spike_p95_events(liq_buckets, symbol="BTC/USDT:USDT")
    assert len(liq_events) == 1
    assert liq_events[0].direction == 1

    # 3. OBU imbalance & extreme funding
    obu_events = detect_extreme_book_imbalance_events(
        [
            {
                "available_time": base_t,
                "imbalance_20": -0.82,
                "spread_bps": 1.2,
                "mid_price": 100.0,
                "quality_flag": "",
            },
            {
                "available_time": base_t + timedelta(minutes=5),
                "imbalance_20": 0.90,
                "spread_bps": 1.0,
                "mid_price": 100.0,
                "quality_flag": "BOOK_GAP_RESYNC",
            },
        ],
        symbol="BTC/USDT:USDT",
    )
    assert len(obu_events) == 1
    assert obu_events[0].direction == -1

    fund_rows = [
        {
            "available_time": base_t + timedelta(hours=8 * i),
            "rate_per_8h": 0.0001 * ((i % 3) - 1),
            "mark_price": 100.0,
        }
        for i in range(35)
    ]
    fund_rows.append(
        {
            "available_time": base_t + timedelta(hours=8 * 35),
            "rate_per_8h": 0.0012,
            "mark_price": 100.0,
        }
    )
    fund_events = detect_extreme_funding_events(fund_rows, symbol="BTC/USDT:USDT")
    assert len(fund_events) == 1
    assert fund_events[0].direction == -1


def test_r01_event_study_registers_all_12_cells_and_enforces_67bps_and_halves() -> None:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    prices: dict[datetime, float] = {}
    for m in range(0, 60 * 24 * 12, 15):
        ts = start + timedelta(minutes=m)
        prices[ts] = 100.0

    # Create 20 clean +100 bps moves at +60m for 15m_swing_sweep, leaving other horizons flat
    sweep_events: list[EventObservation] = []
    for k in range(20):
        ev_ts = start + timedelta(hours=10 * k + 1)
        prices[ev_ts] = 100.0
        prices[ev_ts + timedelta(minutes=60)] = 101.0  # +100 bps move (>= 67 bps)
        sweep_events.append(
            EventObservation(
                symbol="BTC/USDT:USDT",
                event_id="15m_swing_sweep",
                event_time=ev_ts,
                direction=1,
                entry_price=100.0,
            )
        )

    summary, trials = run_r01_event_study(
        recorded_days=95,
        events_by_id={"15m_swing_sweep": sweep_events},
        price_lookup=prices,
    )
    assert len(trials) == 12  # 4 events x 3 horizons
    assert all(t.family == "intraday" for t in trials)
    assert summary.status == "COMPLETED_CANDIDATE_FOUND"
    assert summary.reopen_intraday_spec is True
    passing = [c for c in summary.cells if c.reopen_eligible]
    assert len(passing) == 1
    assert passing[0].event_id == "15m_swing_sweep"
    assert passing[0].horizon_minutes == 60
    assert passing[0].move_ge_67_bps is True
    assert passing[0].consistent_both_halves is True
    assert passing[0].ci_beats_random is True
