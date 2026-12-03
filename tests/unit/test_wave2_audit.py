"""Wave 2 (PRD v1.7 §11 T-01, T-03, T-04, T-07..T-11) audit & acceptance tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from crypto_chatbot import cli
from crypto_chatbot.analysis.backtest import (
    BacktestConfig,
    render_backtest_report,
    run_setup_backtest,
)
from crypto_chatbot.analysis.indicators import MIN_HISTORY_EMA_200, adx_dmi_series, ema200_available
from crypto_chatbot.analysis.service import build_analysis_snapshot
from crypto_chatbot.analysis.setup import MAX_EXEC_COST_R, build_trade_setup
from crypto_chatbot.analysis.smc import analyze_smc
from crypto_chatbot.analysis.structure import StructureAnalysis
from crypto_chatbot.market_data.base import OhlcvBatch
from crypto_chatbot.ml.trials import JsonlTrialRegistry
from crypto_chatbot.schemas.analysis import (
    MarketStructure,
    Regime,
    SetupBias,
    SetupStatus,
    SmcSummary,
    StructureEvent,
    StructureEventType,
    TechnicalMetrics,
)
from crypto_chatbot.schemas.market import MarketCandle, MarketType, ProviderMetadata, Timeframe
from crypto_chatbot.schemas.ml import CostAssumptions


def _make_trending_candles(count: int, *, start_price: float = 50_000.0) -> list[MarketCandle]:
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    candles: list[MarketCandle] = []
    px = start_price
    for i in range(count):
        ot = t0 + timedelta(hours=4 * i)
        ct = ot + timedelta(hours=4)
        o = px
        c = px * 1.002 + (30.0 if i % 3 else -10.0)
        h = max(o, c) + 80.0
        low_p = min(o, c) - 60.0
        candles.append(
            MarketCandle(
                provider="gate_archive",
                venue="gate",
                canonical_symbol="BTC/USDT:USDT",
                provider_symbol="GATE:BTCUSDT.P",
                market_type=MarketType.PERPETUAL,
                timeframe=Timeframe.H4,
                open_time=ot,
                close_time=ct,
                received_time=ct,
                available_time=ct,
                open=o,
                high=h,
                low=low_p,
                close=c,
                base_volume=100.0 + (i % 7) * 10.0,
                quote_volume=100.0 * c,
                base_unit="BTC",
                quote_currency="USDT",
                is_closed=True,
            )
        )
        px = c
    return candles


def _make_batch(candles: list[MarketCandle]) -> OhlcvBatch:
    last = candles[-1]
    return OhlcvBatch(
        metadata=ProviderMetadata(
            provider=last.provider,
            venue=last.venue,
            market_type=last.market_type,
            base_unit=last.base_unit,
            quote_currency=last.quote_currency,
        ),
        canonical_symbol=last.canonical_symbol,
        provider_symbol=last.provider_symbol,
        timeframe=last.timeframe,
        received_time=last.close_time,
        candles=tuple(candles),
    )


def test_t04_cli_backtest_records_two_trials_with_identical_hash_and_obs_frequency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    candles = _make_trending_candles(640)
    fixture_path = tmp_path / "candles.json"
    raw_rows = [
        [
            int(c.open_time.timestamp() * 1000),
            c.open,
            c.high,
            c.low,
            c.close,
            c.base_volume,
        ]
        for c in candles
    ]
    fixture_path.write_text(
        json.dumps(
            {
                "raw_ohlcv": raw_rows,
                "received_time": (candles[-1].close_time + timedelta(seconds=1)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    trials_path = tmp_path / "trials.jsonl"
    monkeypatch.setenv("TRIALS_JSONL_PATH", str(trials_path))

    args = [
        "backtest",
        "BTC",
        "4h",
        "--fixture",
        str(fixture_path),
        "--warmup",
        "600",
        "--json",
    ]
    assert cli.main(args) == 0
    assert cli.main(args) == 0

    records = JsonlTrialRegistry(trials_path).list_trials(family="setup_backtest")
    assert len(records) == 2
    assert records[0].trial_id != records[1].trial_id
    assert records[0].params_sha256 == records[1].params_sha256
    assert records[0].obs_frequency == "per_trade"
    assert records[1].obs_frequency == "per_trade"


def test_t08_randomized_candidate_sets_always_monotonic_or_wait() -> None:
    rng = np.random.default_rng(2026)
    t_piv = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)

    for trial in range(400):
        is_long = trial % 2 == 0
        last = float(rng.uniform(50.0, 50_000.0))
        atr = last * float(rng.uniform(0.01, 0.04))
        sh_levels = sorted(float(last * rng.uniform(0.95, 1.25)) for _ in range(4))
        sl_levels = sorted(float(last * rng.uniform(0.75, 1.05)) for _ in range(4))

        swing_highs = tuple(
            StructureEvent(
                event_type=StructureEventType.SWING_HIGH,
                event_time=t_piv,
                confirmation_time=t_piv,
                level=lvl,
            )
            for lvl in sh_levels
        )
        swing_lows = tuple(
            StructureEvent(
                event_type=StructureEventType.SWING_LOW,
                event_time=t_piv,
                confirmation_time=t_piv,
                level=lvl,
            )
            for lvl in sl_levels
        )
        struct = StructureAnalysis(
            pivots=(),
            market_structure=MarketStructure.BULLISH if is_long else MarketStructure.BEARISH,
            last_swing_highs=swing_highs,
            last_swing_lows=swing_lows,
        )
        pd_a = float(last * rng.uniform(0.85, 1.15))
        pd_b = float(last * rng.uniform(0.85, 1.15))
        pw_a = float(last * rng.uniform(0.80, 1.20))
        pw_b = float(last * rng.uniform(0.80, 1.20))
        metrics = TechnicalMetrics(
            last_close=last,
            ema_20=last * (0.99 if is_long else 1.01),
            ema_50=last * (0.97 if is_long else 1.03),
            ema_200=last * (0.90 if is_long else 1.10),
            atr_14=atr,
            adx_14=30.0,
            prev_day_high=max(pd_a, pd_b),
            prev_day_low=min(pd_a, pd_b),
            prev_week_high=max(pw_a, pw_b),
            prev_week_low=min(pw_a, pw_b),
        )
        smc = SmcSummary(
            dealing_range_high=sh_levels[-1],
            dealing_range_low=sl_levels[0],
            equilibrium=0.5 * (sh_levels[-1] + sl_levels[0]),
        )
        setup = build_trade_setup(
            metrics=metrics,
            regime=Regime.TRENDING_UP if is_long else Regime.TRENDING_DOWN,
            structure=struct,
            smc=smc,
            require_ema200=True,
        )
        if setup.status is SetupStatus.READY:
            assert setup.entry_mid is not None
            assert setup.tp1 is not None
            assert setup.tp2 is not None
            assert setup.tp3 is not None
            if setup.bias is SetupBias.LONG:
                assert setup.entry_mid < setup.tp1 < setup.tp2 < setup.tp3
            else:
                assert setup.entry_mid > setup.tp1 > setup.tp2 > setup.tp3 > 0.0
        else:
            assert setup.status is SetupStatus.WAIT


def test_t09_live_snapshot_passes_atr14_for_dealing_range_and_dx_zero_guard() -> None:
    adx, pdi, mdi = adx_dmi_series([100.0] * 70, [100.0] * 70, [100.0] * 70, period=14)
    assert np.all(np.isfinite(adx[27:]))
    assert adx[-1] == 0.0
    assert pdi[-1] == 0.0
    assert mdi[-1] == 0.0

    # Tiny range <= 0.1 * ATR must trigger range_invalid in analyze_smc
    candles = _make_trending_candles(200)
    t_piv = candles[10].close_time
    tiny_struct = StructureAnalysis(
        pivots=(),
        market_structure=MarketStructure.MIXED,
        last_swing_highs=(
            StructureEvent(
                event_type=StructureEventType.SWING_HIGH,
                event_time=t_piv,
                confirmation_time=t_piv,
                level=50_005.0,
            ),
        ),
        last_swing_lows=(
            StructureEvent(
                event_type=StructureEventType.SWING_LOW,
                event_time=t_piv,
                confirmation_time=t_piv,
                level=50_000.0,
            ),
        ),
    )
    smc = analyze_smc(candles, structure=tiny_struct, atr_14=100.0)
    assert smc.range_invalid is True
    assert smc.dealing_zone is None


def test_t10_300_closed_bars_returns_wait_ema200_unavailable_in_both_live_and_backtest() -> None:
    candles_300 = _make_trending_candles(300)
    assert MIN_HISTORY_EMA_200 == 600
    assert ema200_available(300) is False
    assert ema200_available(600) is True

    # Live path (`build_analysis_snapshot`) must NOT silently bypass EMA200 on 300 bars
    live_snap = build_analysis_snapshot(_make_batch(candles_300))
    assert live_snap.trade_setup is not None
    assert live_snap.trade_setup.status is SetupStatus.WAIT
    assert live_snap.trade_setup.wait_reason is not None
    assert "WAIT_EMA200_UNAVAILABLE" in live_snap.trade_setup.wait_reason

    # Backtest path (`BacktestConfig` defaults to `require_ema200=True`) on 300 bars
    bt_cfg = BacktestConfig(warmup_bars=250, step_bars=1, max_hold_bars=12)
    assert bt_cfg.require_ema200 is True
    assert BacktestConfig().warmup_bars == 600
    bt_report = run_setup_backtest(candles_300, config=bt_cfg)
    assert bt_report.eval_start == candles_300[249].close_time
    assert bt_report.eval_end == candles_300[-1].close_time
    assert bt_report.eval_bars == bt_report.evaluated_bars
    assert bt_report.ready_signals == 0
    assert bt_report.wait_signals == bt_report.evaluated_bars
    assert any(
        "WAIT_EMA200_UNAVAILABLE" in ev.reason
        for ev in bt_report.decision_log
        if ev.action == "HOLD"
    )

    rendered = render_backtest_report(bt_report)
    assert f"eval_bars={bt_report.eval_bars}" in rendered


def test_t11_min_sl_pct_implied_matches_cost_gate_formula() -> None:
    t_piv = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    struct = StructureAnalysis(
        pivots=(),
        market_structure=MarketStructure.BULLISH,
        last_swing_highs=(
            StructureEvent(
                event_type=StructureEventType.SWING_HIGH,
                event_time=t_piv,
                confirmation_time=t_piv,
                level=72_000.0,
            ),
        ),
        last_swing_lows=(
            StructureEvent(
                event_type=StructureEventType.SWING_LOW,
                event_time=t_piv,
                confirmation_time=t_piv,
                level=63_200.0,
            ),
        ),
    )
    metrics = TechnicalMetrics(
        last_close=65_000.0,
        ema_20=64_600.0,
        ema_50=63_800.0,
        ema_200=60_000.0,
        atr_14=800.0,
        adx_14=32.0,
    )
    gate_costs = CostAssumptions(
        fee_bps_per_side=5.0,
        maker_fee_bps_per_side=2.0,
        spread_bps=0.0,
        slippage_bps=3.0,
        funding_bps_per_24h=0.0,
        execution_style="taker",
    )
    # Using Gate taker exit cost + maker entry equivalent (0.10% worst RT -> 0.6667% min SL)
    setup_legacy = build_trade_setup(
        metrics=metrics,
        regime=Regime.TRENDING_UP,
        structure=struct,
        smc=SmcSummary(),
        cost_assumptions=CostAssumptions(),
        require_ema200=True,
    )
    assert setup_legacy.status is SetupStatus.READY
    assert setup_legacy.min_sl_pct_implied == pytest.approx((0.0030 / MAX_EXEC_COST_R) * 100.0)

    # Arbitrary explicit cost rate verifies formula c_exec / MAX_EXEC_COST_R
    setup_gate = build_trade_setup(
        metrics=metrics,
        regime=Regime.TRENDING_UP,
        structure=struct,
        smc=SmcSummary(),
        cost_assumptions=gate_costs,
        require_ema200=True,
    )
    assert setup_gate.status is SetupStatus.READY
    expected_implied = round((gate_costs.round_trip_cost_rate / MAX_EXEC_COST_R) * 100.0, 4)
    assert setup_gate.min_sl_pct_implied == pytest.approx(expected_implied)
