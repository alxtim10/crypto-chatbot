"""Wave 3 (T-02, T-05, T-06, T-14, T-16, T-18, T-19, T-20) audit & acceptance tests."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from crypto_chatbot import cli
from crypto_chatbot.analysis.backtest import (
    BacktestConfig,
    render_backtest_report,
    run_setup_backtest,
)
from crypto_chatbot.analysis.setup import evaluate_setup_against_candles
from crypto_chatbot.market_data.gate_audit import (
    audit_candle_coverage,
    audit_funding_intervals,
    audit_orderbook_quality,
    audit_trades_signed_size,
    render_gate_audit_markdown,
    run_gate_data_audit,
)
from crypto_chatbot.schemas.market import MarketCandle, MarketType, Timeframe
from crypto_chatbot.storage.repositories import TradeSetupRecord


def _candle(
    idx: int,
    *,
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    timeframe: Timeframe = Timeframe.H4,
    anchor: datetime | None = None,
) -> MarketCandle:
    base = anchor or datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    ot = base + idx * timeframe.duration
    ct = ot + timeframe.duration
    return MarketCandle(
        provider="gate_archive",
        venue="gate",
        canonical_symbol="BTC/USDT:USDT",
        provider_symbol="GATE:BTCUSDT.P",
        market_type=MarketType.PERPETUAL,
        timeframe=timeframe,
        open_time=ot,
        close_time=ct,
        received_time=ct,
        available_time=ct,
        open=open_p,
        high=high_p,
        low=low_p,
        close=close_p,
        base_volume=100.0,
        base_unit="BTC",
        quote_currency="USDT",
        is_closed=True,
    )


def _setup_record() -> TradeSetupRecord:
    anchor = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    return TradeSetupRecord(
        snapshot_id="snap-w3-1",
        venue="gate",
        canonical_symbol="BTC/USDT:USDT",
        timeframe=Timeframe.H4,
        as_of=anchor,
        status="ready",
        bias="long",
        entry_source="Pullback ke EMA 20",
        reference_price=103.0,
        entry_low=99.0,
        entry_high=101.0,
        entry_mid=100.0,
        stop_loss=95.0,
        tp1=105.0,
        tp2=110.0,
        tp3=115.0,
        rr_tp1=1.0,
        rr_tp2=2.0,
        rr_tp3=3.0,
    )


def test_t18_live_ledger_settlement_parity_with_backtest_pending_lifecycle() -> None:
    cfg = BacktestConfig()
    assert cfg.entry_expiry_bars == 6
    assert cfg.bootstrap_resamples == 2000

    rec = _setup_record()

    # 1. TP1 touched before fill -> no_fill_tp1_first
    candles_tp1_first = [
        _candle(0, open_p=102.0, high_p=106.0, low_p=101.5, close_p=105.5),
        _candle(1, open_p=105.5, high_p=106.0, low_p=99.5, close_p=100.0),
    ]
    st, settled_at, r_val = evaluate_setup_against_candles(
        rec, candles_tp1_first, max_bars=24, entry_expiry_bars=6
    )
    assert st == "no_fill_tp1_first"
    assert settled_at == candles_tp1_first[0].close_time
    assert r_val == 0.0

    # 2. Entry expired after entry_expiry_bars=3 -> no_fill_expired
    candles_exp = [
        _candle(i, open_p=102.5, high_p=103.5, low_p=102.0, close_p=103.0) for i in range(6)
    ]
    st_exp, _, r_exp = evaluate_setup_against_candles(
        rec, candles_exp, max_bars=24, entry_expiry_bars=3
    )
    assert st_exp == "no_fill_expired"
    assert r_exp == 0.0

    # 3. Same-bar fill + TP1 does NOT credit TP1; bar 1 hits original SL (not BE!)
    same_bar = [
        _candle(0, open_p=102.0, high_p=106.0, low_p=99.5, close_p=104.0),
        _candle(1, open_p=104.0, high_p=104.5, low_p=94.0, close_p=94.5),
    ]
    st_sb, _, r_sb = evaluate_setup_against_candles(rec, same_bar, max_bars=24, entry_expiry_bars=6)
    assert st_sb == "hit_sl"
    # Fill at entry_high=101 -> SL=95 => (-6/5)R = -1.2R minus costs (< -1.2R)
    assert r_sb is not None
    assert r_sb < -1.2


def test_t19_render_backtest_report_includes_portfolio_and_block_bootstrap() -> None:
    candles: list[MarketCandle] = []
    px = 100.0
    for i in range(720):
        cyc = i % 14
        delta = -0.008 if cyc in (10, 11) else (0.004 if cyc == 12 else 0.0055)
        o = px
        c = px * (1.0 + delta)
        h = max(o, c) * 1.003
        low_p = min(o, c) * 0.997
        candles.append(_candle(i, open_p=o, high_p=h, low_p=low_p, close_p=c))
        px = c

    rep = run_setup_backtest(
        candles,
        config=BacktestConfig(
            warmup_bars=600, max_hold_bars=16, step_bars=1, bootstrap_resamples=300
        ),
    )
    text = render_backtest_report(rep)
    assert "eval_bars=" in text
    assert "Portofolio Harian" in text
    if rep.portfolio is not None and rep.portfolio.block_bootstrap is not None:
        assert "Block Bootstrap 95% Daily CI" in text


def test_t16_gate_data_audit_trades_funding_orderbook_and_missing_days(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    raw_dir = tmp_path / "raw"
    ws_dir = tmp_path / "ws"

    # 1. Raw trades archive with signed contract sizes (+ and -) -> PASS / BACKTESTED
    tr_gz = raw_dir / "trades" / "202610" / "BTC_USDT-202610.csv.gz"
    tr_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(tr_gz, "wt", encoding="utf-8") as gz:
        gz.write("1790812800.1,1,60000.0,15\n1790812801.2,2,59999.0,-8\n")
    tr_ok = audit_trades_signed_size(processed_dir=proc_dir, raw_dir=raw_dir)
    assert tr_ok.status == "PASS"
    assert tr_ok.parity_tag == "BACKTESTED"
    assert tr_ok.positive_count == 1
    assert tr_ok.negative_count == 1

    # Unsigned positive-only sample -> FAIL / FORWARD_ONLY
    tr_unsigned = audit_trades_signed_size(
        processed_dir=tmp_path / "empty_p",
        raw_dir=tmp_path / "empty_r",
        sample_trade_rows=[{"size": 10}, {"size": 25}],
    )
    assert tr_unsigned.status == "FAIL"
    assert tr_unsigned.parity_tag == "FORWARD_ONLY"

    # 2. Funding intervals (8h with 1 missing settlement gap + 1 duplicate)
    f_dir = proc_dir / "funding_applies"
    f_dir.mkdir(parents=True, exist_ok=True)
    t0 = int(datetime(2026, 10, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    h8 = 8 * 3600 * 1000
    f_tbl = pa.Table.from_pylist(
        [
            {"observed_time_ms": t0, "funding_rate": 0.0001, "rate_per_8h": 0.0001},
            {"observed_time_ms": t0, "funding_rate": 0.0001, "rate_per_8h": 0.0001},  # duplicate
            {"observed_time_ms": t0 + h8, "funding_rate": -0.00005, "rate_per_8h": -0.00005},
            # skip t0 + 2*h8 -> 1 gap
            {"observed_time_ms": t0 + 3 * h8, "funding_rate": 0.0002, "rate_per_8h": 0.0002},
        ]
    )
    pq.write_table(f_tbl, f_dir / "BTC_USDT-202610.parquet")
    f_sums = audit_funding_intervals(processed_dir=proc_dir)
    assert len(f_sums) == 1
    assert f_sums[0].mode_interval_hours == 8.0
    assert f_sums[0].gaps_count == 1
    assert f_sums[0].duplicates_count == 1

    # 3. Candle coverage with 1 missing day (Oct 2 omitted between Oct 1 and Oct 3)
    h4_dir = proc_dir / "4h"
    h4_dir.mkdir(parents=True, exist_ok=True)
    oct1 = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    oct3 = datetime(2026, 10, 3, 0, 0, tzinfo=UTC)
    c_tbl = pa.Table.from_pylist(
        [
            {"open_time_ms": int((oct1 + timedelta(hours=4 * k)).timestamp() * 1000)}
            for k in range(6)
        ]
        + [
            {"open_time_ms": int((oct3 + timedelta(hours=4 * k)).timestamp() * 1000)}
            for k in range(6)
        ]
    )
    pq.write_table(c_tbl, h4_dir / "BTC_USDT-202610.parquet")
    c_sums = audit_candle_coverage(processed_dir=proc_dir, timeframes=("4h",))
    assert len(c_sums) == 1
    assert c_sums[0].expected_calendar_days == 3
    assert c_sums[0].observed_days == 2
    assert c_sums[0].missing_days == 1
    assert c_sums[0].missing_bars == 6

    # 4. OBU quality: crossed book fails and < 90d stays FORWARD_ONLY
    obu_day = ws_dir / "obu" / "BTC_USDT" / "2026-10-01"
    obu_day.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "event_time_ms": t0,
                    "best_bid": 60000.0,
                    "best_ask": 60001.0,
                    "spread_bps": 0.16,
                    "quality_flag": "",
                },
                {
                    "event_time_ms": t0 + 1000,
                    "best_bid": 60005.0,
                    "best_ask": 60001.0,
                    "spread_bps": -0.6,
                    "quality_flag": "",
                },
            ]
        ),
        obu_day / "part-1.parquet",
    )
    ob_rep = audit_orderbook_quality(ws_dir=ws_dir, raw_dir=raw_dir)
    assert ob_rep.crossed_book_count == 1
    assert ob_rep.status == "FAIL"
    assert ob_rep.parity_tag == "FORWARD_ONLY"

    # Full run + Markdown rendering + CLI dispatch
    full_rep = run_gate_data_audit(processed_dir=proc_dir, raw_dir=raw_dir, ws_dir=ws_dir)
    md = render_gate_audit_markdown(full_rep)
    assert "Futures Trades Signed" in md
    assert "Funding Settlement Intervals" in md

    out_md = tmp_path / "audit.md"
    rc = cli.main(
        [
            "audit-gate-data",
            "--processed-dir",
            str(proc_dir),
            "--raw-dir",
            str(raw_dir),
            "--ws-dir",
            str(ws_dir),
            "--out",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_md.is_file()
