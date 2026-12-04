"""Unit tests for read-only v3-gate diagnosis and WS recorder freshness checks."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from crypto_chatbot.analysis.gate1 import PortfolioTrade
from crypto_chatbot.analysis.v3_diagnosis import (
    BugAuditResult,
    classify_v3_diagnosis_verdict,
    summarize_trade_slice,
)
from crypto_chatbot.market_data.gate_ws import check_recorder_freshness
from crypto_chatbot.schemas.analysis import Regime, SetupBias


def _sample_trade(
    idx: int,
    *,
    gross_r: float,
    exec_cost_r: float = 0.04,
    funding_r: float = 0.0,
) -> PortfolioTrade:
    sig = datetime(2026, 5, 1, 0, 0, tzinfo=UTC) + timedelta(hours=8 * idx)
    fill = sig + timedelta(hours=1)
    exit_dt = sig + timedelta(hours=4)
    return PortfolioTrade(
        symbol="BTC/USDT:USDT",
        signal_time=sig,
        fill_time=fill,
        exit_time=exit_dt,
        bias=SetupBias.LONG,
        regime=Regime.TRENDING_UP,
        outcome="hit_tp2" if gross_r > 0 else "hit_sl",
        gross_r=gross_r,
        net_r=gross_r + funding_r - exec_cost_r,
        exec_cost_r=exec_cost_r,
        funding_r=funding_r,
        funding_assumed=False,
        be_exit=False,
        intrabar_assumed=False,
        bars_held=2,
        sl_dist_pct=2.0,
        entry_source="bullish_fvg",
    )


def test_v3_diagnosis_verdict_distinguishes_bug_cost_killed_and_no_edge() -> None:
    clean_audit = BugAuditResult(
        accounting_max_abs_err=0.0001,
        accounting_ok=True,
        non_monotonic_timestamps=0,
        invalid_bars_held=0,
        max_exec_cost_r=0.14,
        random_gross_exp_r=-0.002,
        random_net_exp_r=-0.03,
        overlap_1m_ready=50,
        overlap_4h_ready=50,
        overlap_1m_filled=20,
        overlap_4h_filled=22,
        overlap_1m_tp1_first=3,
        overlap_4h_tp1_first=2,
        has_bug=False,
        notes=("ok",),
    )

    cost_killed_trades = [_sample_trade(i, gross_r=0.02, exec_cost_r=0.05) for i in range(10)]
    ck_stats = summarize_trade_slice("ck", cost_killed_trades, bootstrap_resamples=200)
    verdict_ck, _ = classify_v3_diagnosis_verdict(
        bug_audit=clean_audit,
        full_accepted=ck_stats,
        full_1m_only=ck_stats,
        overlap_1m_accepted=ck_stats,
    )
    assert verdict_ck == "COST_KILLED"

    no_edge_trades = [_sample_trade(i, gross_r=-0.03, exec_cost_r=0.03) for i in range(10)]
    ne_stats = summarize_trade_slice("ne", no_edge_trades, bootstrap_resamples=200)
    verdict_ne, _ = classify_v3_diagnosis_verdict(
        bug_audit=clean_audit,
        full_accepted=ne_stats,
        full_1m_only=ne_stats,
        overlap_1m_accepted=ne_stats,
    )
    assert verdict_ne == "NO_EDGE"

    bug_audit = clean_audit.model_copy(update={"has_bug": True})
    verdict_bug, _ = classify_v3_diagnosis_verdict(
        bug_audit=bug_audit,
        full_accepted=ck_stats,
        full_1m_only=ck_stats,
        overlap_1m_accepted=ck_stats,
    )
    assert verdict_bug == "BUG"


def test_check_recorder_freshness_tracks_day0_and_staleness(tmp_path: Path) -> None:
    missing = check_recorder_freshness(tmp_path / "does_not_exist", max_stale_sec=300.0)
    assert missing.healthy is False
    assert missing.valid_day0_utc is None

    day1_file = tmp_path / "trades" / "BTC_USDT" / "2026-12-03" / "part-000.parquet"
    day2_file = tmp_path / "trades" / "BTC_USDT" / "2026-12-04" / "part-000.parquet"
    day1_file.parent.mkdir(parents=True, exist_ok=True)
    day2_file.parent.mkdir(parents=True, exist_ok=True)
    day1_file.write_bytes(b"PAR1")
    day2_file.write_bytes(b"PAR1")

    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)
    fresh_epoch = (now - timedelta(seconds=45)).timestamp()
    stale_epoch = (now - timedelta(seconds=900)).timestamp()
    os.utime(day1_file, (stale_epoch, stale_epoch))
    os.utime(day2_file, (fresh_epoch, fresh_epoch))

    fresh = check_recorder_freshness(tmp_path, max_stale_sec=300.0, now=now)
    assert fresh.healthy is True
    assert fresh.valid_day0_utc == "2026-12-03"

    os.utime(day2_file, (stale_epoch, stale_epoch))
    stale = check_recorder_freshness(tmp_path, max_stale_sec=300.0, now=now)
    assert stale.healthy is False
    assert stale.valid_day0_utc == "2026-12-03"
