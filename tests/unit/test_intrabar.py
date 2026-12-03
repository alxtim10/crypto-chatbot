"""Tests for Gate cost model, T-22 costs freeze, N-05 1m intrabar resolver & 5 mandatory tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from crypto_chatbot.alerts.worker import compute_active_params_sha256
from crypto_chatbot.analysis.backtest import BacktestConfig, run_setup_backtest
from crypto_chatbot.analysis.costs import load_gate_cost_config
from crypto_chatbot.analysis.forward_proof import freeze_variant_params
from crypto_chatbot.analysis.intrabar import (
    INTRABAR_ASSUMED_FLAG,
    index_1m_candles_by_4h,
    resolve_setup_with_1m,
)
from crypto_chatbot.schemas.analysis import SetupBias, SetupStatus, TradeSetup
from crypto_chatbot.schemas.market import MarketCandle, MarketType, Timeframe

FIXTURE_1000 = Path(__file__).resolve().parents[1] / "fixtures" / "parity_1000_candles.json"
ANCHOR_4H = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)


def _candle_4h(
    idx: int,
    *,
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    is_closed: bool = True,
) -> MarketCandle:
    open_t = ANCHOR_4H + timedelta(hours=4 * idx)
    close_t = open_t + timedelta(hours=4)
    return MarketCandle(
        provider="gate_archive",
        venue="gate",
        canonical_symbol="BTC/USDT:USDT",
        provider_symbol="GATE:BTCUSDT.P",
        market_type=MarketType.PERPETUAL,
        timeframe=Timeframe.H4,
        open_time=open_t,
        close_time=close_t,
        received_time=close_t if is_closed else open_t + timedelta(minutes=30),
        available_time=close_t,
        open=open_p,
        high=high_p,
        low=low_p,
        close=close_p,
        base_volume=1000.0,
        quote_volume=1000.0 * close_p,
        base_unit="BTC",
        quote_currency="USDT",
        is_closed=is_closed,
    )


def _candles_1m_for_4h(
    bar_4h_idx: int,
    *,
    open_p: float = 103.0,
    high_p: float = 103.5,
    low_p: float = 102.5,
    close_p: float = 103.0,
    overrides: dict[int, tuple[float, float, float, float]] | None = None,
    drop_minutes: set[int] | None = None,
    unclosed_minutes: set[int] | None = None,
) -> list[MarketCandle]:
    base_t = ANCHOR_4H + timedelta(hours=4 * bar_4h_idx)
    out: list[MarketCandle] = []
    ov = overrides or {}
    dropped = drop_minutes or set()
    unclosed = unclosed_minutes or set()
    for m in range(240):
        if m in dropped:
            continue
        o, h, lo, c = ov.get(m, (open_p, high_p, low_p, close_p))
        open_t = base_t + timedelta(minutes=m)
        close_t = open_t + timedelta(minutes=1)
        is_c = m not in unclosed
        out.append(
            MarketCandle(
                provider="gate_archive",
                venue="gate",
                canonical_symbol="BTC/USDT:USDT",
                provider_symbol="GATE:BTCUSDT.P",
                market_type=MarketType.PERPETUAL,
                timeframe=Timeframe.M1,
                open_time=open_t,
                close_time=close_t,
                received_time=close_t,
                available_time=close_t,
                open=o,
                high=h,
                low=lo,
                close=c,
                base_volume=10.0,
                quote_volume=10.0 * c,
                base_unit="BTC",
                quote_currency="USDT",
                is_closed=is_c,
            )
        )
    return out


def _sample_setup() -> TradeSetup:
    return TradeSetup(
        status=SetupStatus.READY,
        bias=SetupBias.LONG,
        entry_source="test_zone",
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


def _load_fixture_candles() -> tuple[MarketCandle, ...]:
    raw = json.loads(FIXTURE_1000.read_text(encoding="utf-8"))["raw_ohlcv"]
    out: list[MarketCandle] = []
    for row in raw:
        open_t = datetime.fromtimestamp(float(row[0]) / 1000.0, tz=UTC)
        close_t = open_t + timedelta(hours=4)
        o, h, lo, c, vol = (
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
        )
        out.append(
            MarketCandle(
                provider="fixture",
                venue="gate",
                canonical_symbol="BTC/USDT:USDT",
                provider_symbol="GATE:BTCUSDT.P",
                market_type=MarketType.PERPETUAL,
                timeframe=Timeframe.H4,
                open_time=open_t,
                close_time=close_t,
                received_time=close_t,
                available_time=close_t,
                open=o,
                high=h,
                low=lo,
                close=c,
                base_volume=vol,
                quote_volume=vol * c,
                base_unit="BTC",
                quote_currency="USDT",
                is_closed=True,
            )
        )
    return tuple(out)


def test_gate_cost_model_and_freeze_includes_costs_hash(tmp_path: Path) -> None:
    gate_cfg = load_gate_cost_config("config/costs.gate.yaml")
    assert gate_cfg.maker_bps == pytest.approx(2.0)
    assert gate_cfg.taker_bps == pytest.approx(5.0)
    assert gate_cfg.slippage_taker_bps_default == pytest.approx(3.0)
    assert gate_cfg.worst_round_trip_bps == pytest.approx(10.0)
    assert gate_cfg.tp_round_trip_bps == pytest.approx(4.0)
    assert gate_cfg.min_sl_pct_implied == pytest.approx((0.0010 / 0.15) * 100.0)

    costs = gate_cfg.to_cost_assumptions()
    assert costs.execution_style == "gate_limit"
    assert costs.round_trip_cost_bps == pytest.approx(10.0)
    assert costs.realized_round_trip_cost_bps(tp_exit_fraction=1.0) == pytest.approx(4.0)
    assert costs.realized_round_trip_cost_bps(tp_exit_fraction=0.0) == pytest.approx(10.0)

    frozen_path = tmp_path / "frozen.json"
    art = freeze_variant_params("v3", output_path=frozen_path)
    assert art.costs_config_sha256 is not None
    assert art.params["execution_venue"] == "gate_futures_usdt"
    assert art.params["maker_fill_rule"] == "trade_through_1_tick"
    assert art.params_sha256 == compute_active_params_sha256()


def test_intrabar_trade_through_and_same_1m_sl_first_and_missing_fallback() -> None:
    setup = _sample_setup()
    tick = 0.1
    bar0 = _candle_4h(0, open_p=103.0, high_p=116.0, low_p=94.0, close_p=115.0)

    # 1. Exact touch at limit 101.0 (not traded through by tick=0.1) does NOT fill -> expired
    touch_only_1m = _candles_1m_for_4h(0, open_p=103.0, high_p=104.0, low_p=101.0, close_p=103.0)
    res_touch = resolve_setup_with_1m(
        setup,
        [bar0],
        bars_1m_by_4h=index_1m_candles_by_4h(touch_only_1m),
        start_bar_index=0,
        max_hold_bars=6,
        entry_expiry_bars=1,
        tick_size=tick,
    )
    assert res_touch is not None
    assert res_touch.cancel_reason == "NO_FILL_EXPIRED"

    # 2. Trades through limit (low=100.9 <= 100.9), then later 1m bar hits SL+TP3 -> SL first!
    fill_then_tie_1m = _candles_1m_for_4h(
        0,
        open_p=103.0,
        high_p=104.0,
        low_p=102.0,
        close_p=103.0,
        overrides={
            10: (102.0, 102.2, 100.9, 101.5),  # traded through entry_high=101.0 -> fill at 101.0
            20: (102.0, 116.0, 94.0, 115.5),  # hits both SL (95) and TP3 (115) -> SL wins
        },
    )
    res_tie = resolve_setup_with_1m(
        setup,
        [bar0],
        bars_1m_by_4h=index_1m_candles_by_4h(fill_then_tie_1m),
        start_bar_index=0,
        max_hold_bars=6,
        tick_size=tick,
    )
    assert res_tie is not None
    assert res_tie.outcome == "hit_sl"
    assert res_tie.intrabar_assumed is False
    assert res_tie.exit_price == pytest.approx(95.0)
    assert res_tie.tp_exit_fraction == pytest.approx(0.0)

    # 3. Missing 1m bars on that 4h bar -> falls back cleanly & tags INTRABAR_ASSUMED
    incomplete_1m = _candles_1m_for_4h(0, drop_minutes={55})
    res_missing = resolve_setup_with_1m(
        setup,
        [bar0],
        bars_1m_by_4h=index_1m_candles_by_4h(incomplete_1m),
        start_bar_index=0,
        max_hold_bars=6,
        tick_size=tick,
    )
    assert res_missing is not None
    assert res_missing.intrabar_assumed is True


def test_mandatory_n05_shift_and_lookahead_canary() -> None:
    candles = list(_load_fixture_candles())
    cfg = BacktestConfig(
        warmup_bars=600,
        max_hold_bars=24,
        step_bars=1,
        bootstrap_resamples=200,
        use_intrabar_resolver=False,
    )
    baseline = run_setup_backtest(candles, config=cfg)

    # Forward shift (+1 bar lag): shifting execution window +1 bar must not surge expectancy.
    lagged_trades_r: list[float] = []
    bars_1m_empty: dict[datetime, tuple[MarketCandle, ...]] = {}
    candle_by_close = {c.close_time: i for i, c in enumerate(candles)}
    for t in baseline.trades:
        sig_idx = candle_by_close[t.signal_time]
        if sig_idx + 2 >= len(candles):
            continue
        setup = TradeSetup(
            status=SetupStatus.READY,
            bias=t.bias,
            entry_source=t.entry_source,
            entry_low=t.entry_low,
            entry_high=t.entry_high,
            entry_mid=t.entry_mid,
            stop_loss=t.stop_loss,
            tp1=t.tp1,
            tp2=t.tp2,
            tp3=t.tp3,
            rr_tp1=abs(t.tp1 - t.entry_mid) / abs(t.entry_mid - t.stop_loss),
            rr_tp2=abs(t.tp2 - t.entry_mid) / abs(t.entry_mid - t.stop_loss),
            rr_tp3=abs(t.tp3 - t.entry_mid) / abs(t.entry_mid - t.stop_loss),
        )
        shifted_future = candles[sig_idx + 2 : sig_idx + 2 + 30]
        sim_shifted = resolve_setup_with_1m(
            setup,
            shifted_future,
            bars_1m_by_4h=bars_1m_empty,
            start_bar_index=sig_idx + 2,
            max_hold_bars=24,
            entry_expiry_bars=6,
        )
        if sim_shifted is not None and sim_shifted.cancel_reason is None and sim_shifted.fill_time:
            lagged_trades_r.append(sim_shifted.gross_r - t.exec_cost_r)

    assert len(baseline.trades) > 0
    if lagged_trades_r:
        lagged_mean = float(np.mean(lagged_trades_r))
        assert lagged_mean - baseline.net_expectancy_r < 0.25


def test_mandatory_n05_closed_bar_enforcement() -> None:
    candles = list(_load_fixture_candles())
    unclosed_tail = MarketCandle(
        provider="fixture",
        venue="gate",
        canonical_symbol="BTC/USDT:USDT",
        provider_symbol="GATE:BTCUSDT.P",
        market_type=MarketType.PERPETUAL,
        timeframe=Timeframe.H4,
        open_time=candles[-1].close_time,
        close_time=candles[-1].close_time + timedelta(hours=4),
        received_time=candles[-1].close_time + timedelta(minutes=15),
        available_time=candles[-1].close_time + timedelta(hours=4),
        open=candles[-1].close,
        high=candles[-1].close * 1.10,
        low=candles[-1].close * 0.90,
        close=candles[-1].close * 1.05,
        base_volume=99999.0,
        quote_volume=99999.0 * candles[-1].close,
        base_unit="BTC",
        quote_currency="USDT",
        is_closed=False,
    )
    cfg = BacktestConfig(warmup_bars=600, max_hold_bars=24, bootstrap_resamples=200)
    r1 = run_setup_backtest(candles, config=cfg)
    r2 = run_setup_backtest([*candles, unclosed_tail], config=cfg)
    assert r1.model_dump(mode="json") == r2.model_dump(mode="json")

    unclosed_1m = _candles_1m_for_4h(0, unclosed_minutes={10})
    indexed = index_1m_candles_by_4h(unclosed_1m)
    assert len(indexed[ANCHOR_4H]) == 239


def test_mandatory_n05_random_entry_loses_about_costs() -> None:
    rng = np.random.default_rng(42)
    # Build driftless 1m random walk (240 bars per 4h, 300 x 4h = 72,000 1m bars)
    n_4h = 300
    total_1m = n_4h * 240
    rets_1m = rng.normal(0.0, 0.0012, size=total_1m)
    prices = np.empty(total_1m + 1, dtype=np.float64)
    prices[0] = 10_000.0
    for i in range(total_1m):
        prices[i + 1] = max(100.0, prices[i] * (1.0 + float(rets_1m[i])))

    candles_1m: list[MarketCandle] = []
    candles_4h: list[MarketCandle] = []
    for h_idx in range(n_4h):
        slice_start = h_idx * 240
        base_t = ANCHOR_4H + timedelta(hours=4 * h_idx)
        for m in range(240):
            p0 = float(prices[slice_start + m])
            p1 = float(prices[slice_start + m + 1])
            ot = base_t + timedelta(minutes=m)
            ct = ot + timedelta(minutes=1)
            candles_1m.append(
                MarketCandle(
                    provider="gate_archive",
                    venue="gate",
                    canonical_symbol="BTC/USDT:USDT",
                    provider_symbol="GATE:BTCUSDT.P",
                    market_type=MarketType.PERPETUAL,
                    timeframe=Timeframe.M1,
                    open_time=ot,
                    close_time=ct,
                    received_time=ct,
                    available_time=ct,
                    open=p0,
                    high=max(p0, p1),
                    low=min(p0, p1),
                    close=p1,
                    base_volume=10.0,
                    quote_volume=10.0 * p1,
                    base_unit="BTC",
                    quote_currency="USDT",
                    is_closed=True,
                )
            )
        seg = prices[slice_start : slice_start + 241]
        candles_4h.append(
            _candle_4h(
                h_idx,
                open_p=float(seg[0]),
                high_p=float(np.max(seg)),
                low_p=float(np.min(seg)),
                close_p=float(seg[-1]),
            )
        )

    bars_by_4h = index_1m_candles_by_4h(candles_1m)
    gate_costs = load_gate_cost_config("config/costs.gate.yaml").to_cost_assumptions()
    net_rs: list[float] = []
    exec_costs_r: list[float] = []
    for idx in range(10, n_4h - 26):
        bar = candles_4h[idx]
        bias = SetupBias.LONG if rng.random() < 0.5 else SetupBias.SHORT
        entry_px = bar.close
        sl_dist = 0.015 * entry_px
        if bias is SetupBias.LONG:
            setup = TradeSetup(
                status=SetupStatus.READY,
                bias=bias,
                entry_source="random_test",
                entry_low=entry_px * 0.995,
                entry_high=entry_px * 1.005,
                entry_mid=entry_px,
                stop_loss=entry_px - sl_dist,
                tp1=entry_px + sl_dist,
                tp2=entry_px + 2.0 * sl_dist,
                tp3=entry_px + 3.0 * sl_dist,
                rr_tp1=1.0,
                rr_tp2=2.0,
                rr_tp3=3.0,
            )
        else:
            setup = TradeSetup(
                status=SetupStatus.READY,
                bias=bias,
                entry_source="random_test",
                entry_low=entry_px * 0.995,
                entry_high=entry_px * 1.005,
                entry_mid=entry_px,
                stop_loss=entry_px + sl_dist,
                tp1=entry_px - sl_dist,
                tp2=entry_px - 2.0 * sl_dist,
                tp3=entry_px - 3.0 * sl_dist,
                rr_tp1=1.0,
                rr_tp2=2.0,
                rr_tp3=3.0,
            )
        sim = resolve_setup_with_1m(
            setup,
            candles_4h[idx + 1 : idx + 25],
            bars_1m_by_4h=bars_by_4h,
            start_bar_index=idx + 1,
            max_hold_bars=24,
            entry_expiry_bars=1,
            tick_size=0.01,
        )
        if sim is not None and sim.cancel_reason is None and sim.fill_time is not None:
            cost_rate = (
                gate_costs.realized_round_trip_cost_bps(tp_exit_fraction=sim.tp_exit_fraction)
                / 10_000.0
            )
            c_r = (cost_rate * sim.fill_price) / sl_dist
            exec_costs_r.append(c_r)
            net_rs.append(sim.gross_r - c_r)

    assert len(net_rs) >= 200
    mean_net = float(np.mean(net_rs))
    mean_cost = float(np.mean(exec_costs_r))
    # Driftless random entries lose roughly execution costs (no phantom positive edge)
    assert mean_net < 0.05
    assert abs(mean_net + mean_cost) < 0.15


def test_mandatory_n05_resolver_parity_and_determinism() -> None:
    candles = _load_fixture_candles()
    cfg_disabled = BacktestConfig(
        warmup_bars=600,
        max_hold_bars=24,
        bootstrap_resamples=200,
        use_intrabar_resolver=False,
    )
    cfg_enabled_no_1m = BacktestConfig(
        warmup_bars=600,
        max_hold_bars=24,
        bootstrap_resamples=200,
        use_intrabar_resolver=True,
    )

    rep_legacy = run_setup_backtest(candles, config=cfg_disabled)
    rep_fallback_1 = run_setup_backtest(candles, config=cfg_enabled_no_1m, candles_1m=[])
    rep_fallback_2 = run_setup_backtest(candles, config=cfg_enabled_no_1m, candles_1m=[])

    # 1. Determinism: identical inputs produce bit-for-bit identical reports
    assert rep_fallback_1.model_dump(mode="json") == rep_fallback_2.model_dump(mode="json")

    # 2. Parity: missing 1m falls back identically to legacy 4h execution and tags INTRABAR_ASSUMED
    assert len(rep_legacy.trades) == len(rep_fallback_1.trades)
    assert rep_fallback_1.intrabar_assumed_trades == len(rep_fallback_1.trades)
    for t_leg, t_fb in zip(rep_legacy.trades, rep_fallback_1.trades, strict=True):
        assert t_leg.outcome == t_fb.outcome
        assert t_leg.gross_r == t_fb.gross_r
        assert t_leg.net_r == t_fb.net_r
        assert t_fb.intrabar_assumed is True
        assert INTRABAR_ASSUMED_FLAG in t_fb.flags
