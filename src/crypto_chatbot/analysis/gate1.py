"""Multi-asset V3 Gate benchmark and Promotion Gate 1 evaluator (T-21, T-12, PROJECT_PLAN §8.1)."""

from __future__ import annotations

import itertools
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from crypto_chatbot.alerts.config import load_universe
from crypto_chatbot.analysis.backtest import (
    BacktestConfig,
    CostSensitivityPoint,
    _coerce_funding_pairs,
    _compute_cost_sensitivity,
    _compute_signed_funding_r,
    run_setup_backtest,
)
from crypto_chatbot.analysis.bootstrap import (
    compute_portfolio_and_block_bootstrap,
    stationary_block_bootstrap_ci,
)
from crypto_chatbot.analysis.costs import GateCostConfig, load_gate_cost_config
from crypto_chatbot.analysis.intrabar import (
    INTRABAR_ASSUMED_FLAG,
    index_1m_candles_by_4h,
    resolve_setup_with_1m,
)
from crypto_chatbot.market_data.gate_archive import (
    DEFAULT_GATE_PROCESSED_DIR,
    load_processed_candles_parquet,
    load_processed_funding_parquet,
)
from crypto_chatbot.ml.statistics import (
    deflated_sharpe_ratio,
    minimum_track_record_length,
)
from crypto_chatbot.ml.trials import (
    SR_UNKNOWN_FLAG,
    TrialRecord,
    prepare_dsr_trial_inputs,
)
from crypto_chatbot.schemas.analysis import Regime, SetupBias, SetupStatus, TradeSetup
from crypto_chatbot.schemas.derivatives import FundingRateObservation
from crypto_chatbot.schemas.market import MarketCandle, Timeframe, UtcDatetime
from crypto_chatbot.schemas.ml import CostAssumptions

DEFAULT_RISK_PER_TRADE_PCT = 0.005  # 0.5% equity risk per trade (PROJECT_PLAN §5)
DEFAULT_MAX_CONCURRENT_POSITIONS = 3
DEFAULT_DAILY_LOSS_STOP_R = -4.0  # -2.0% equity daily loss stop at 0.5% per R


class PortfolioTrade(BaseModel):
    """Executed V3 (or matched random) trade tagged with contract and portfolio timing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    signal_time: UtcDatetime
    fill_time: UtcDatetime
    exit_time: UtcDatetime
    bias: SetupBias
    regime: Regime
    outcome: str
    gross_r: float
    net_r: float
    exec_cost_r: float = Field(ge=0.0)
    funding_r: float = 0.0
    funding_assumed: bool = True
    be_exit: bool = False
    intrabar_assumed: bool = False
    bars_held: int = Field(ge=1)
    sl_dist_pct: float = Field(gt=0.0)
    entry_source: str | None = None
    flags: tuple[str, ...] = ()


class SymbolReplaySummary(BaseModel):
    """Per-contract diagnostics across contiguous 4h evaluation segments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    segments: int = Field(ge=0)
    bars_total: int = Field(ge=0)
    eval_bars: int = Field(ge=0)
    skipped_gap_bars: int = Field(ge=0)
    ready_signals: int = Field(ge=0)
    no_fill_tp1_first: int = Field(ge=0)
    no_fill_expired: int = Field(ge=0)
    candidate_trades: int = Field(ge=0)
    accepted_trades: int = Field(ge=0)
    net_r: float
    expectancy_r: float
    intrabar_assumed_trades: int = Field(ge=0)
    funding_assumed_trades: int = Field(ge=0)


class WalkForwardFoldSummary(BaseModel):
    """Per-fold chronological out-of-sample result inside the dev window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int = Field(ge=0)
    start_time: UtcDatetime
    end_time: UtcDatetime
    trades: int = Field(ge=0)
    total_net_r: float
    expectancy_r: float
    profitable: bool


class Gate1CriterionResult(BaseModel):
    """Evaluation outcome for a single Gate 1 threshold (PROJECT_PLAN §8.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    criterion_id: str
    description: str
    passed: bool
    value: float | None = None
    threshold: str
    detail: str


class Gate1EvaluationReport(BaseModel):
    """Full V3 Gate multi-asset benchmark and Gate 1 decision record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at: UtcDatetime
    trial_id: str | None = None
    frozen_params_sha256: str | None = None
    venue: str = "gate_futures_usdt"
    timeframe: Timeframe = Timeframe.H4
    universe: tuple[str, ...]
    eval_start: UtcDatetime
    eval_end: UtcDatetime
    split_time: UtcDatetime
    total_eval_bars: int = Field(ge=0)
    candidate_trades: int = Field(ge=0)
    portfolio_trades: int = Field(ge=0)
    skipped_max_concurrent: int = Field(ge=0)
    skipped_daily_stop: int = Field(ge=0)
    dev_trades_count: int = Field(ge=0)
    holdout_trades_count: int = Field(ge=0)
    intrabar_assumed_fraction: float = Field(ge=0.0, le=1.0)
    funding_assumed_fraction: float = Field(ge=0.0, le=1.0)
    dev_expectancy_1x: float
    dev_expectancy_15x: float
    dev_block_ci_low: float
    dev_block_ci_high: float
    random_trades_count: int = Field(ge=0)
    random_expectancy_1x: float
    beats_random_diff_ci_low: float
    beats_random_diff_ci_high: float
    dsr_trials_m: int = Field(ge=1)
    dsr_observed_sr: float
    dsr_value: float = Field(ge=0.0, le=1.0)
    psr_value: float = Field(ge=0.0, le=1.0)
    min_trl_obs: float | None = None
    wf_profitable_folds: int = Field(ge=0)
    wf_total_folds: int = Field(ge=1)
    cpcv_profitable_fraction: float = Field(ge=0.0, le=1.0)
    cpcv_total_paths: int = Field(ge=0)
    holdout_expectancy_1x: float
    portfolio_max_dd_p95_r: float = Field(ge=0.0)
    portfolio_max_dd_p95_pct_equity: float = Field(ge=0.0)
    max_contract_name: str
    max_contract_share: float | None = None
    per_symbol: tuple[SymbolReplaySummary, ...] = ()
    cost_sensitivity_dev: tuple[CostSensitivityPoint, ...] = ()
    walk_forward_folds: tuple[WalkForwardFoldSummary, ...] = ()
    criteria: tuple[Gate1CriterionResult, ...]
    approved_for_paper: bool
    decision: Literal["APPROVED_FOR_PAPER", "REJECTED_GATE1"]


def segment_contiguous_candles(
    candles: Sequence[MarketCandle],
    *,
    warmup_bars: int = 600,
) -> tuple[tuple[tuple[MarketCandle, ...], ...], int]:
    """Split closed candles on timestamp gaps into contiguous slices >= warmup_bars + 2."""
    closed = sorted((c for c in candles if c.is_closed), key=lambda c: c.open_time)
    if not closed:
        return (), 0

    dedup: dict[datetime, MarketCandle] = {}
    for c in closed:
        dedup[c.open_time.astimezone(UTC)] = c
    ordered = [dedup[ts] for ts in sorted(dedup)]

    segments: list[list[MarketCandle]] = []
    curr: list[MarketCandle] = [ordered[0]]
    for bar in ordered[1:]:
        step = curr[-1].timeframe.duration
        if (bar.open_time.astimezone(UTC) - curr[-1].open_time.astimezone(UTC)) == step:
            curr.append(bar)
        else:
            segments.append(curr)
            curr = [bar]
    segments.append(curr)

    min_len = warmup_bars + 2
    valid = tuple(tuple(seg) for seg in segments if len(seg) >= min_len)
    kept_bars = sum(len(seg) for seg in valid)
    return valid, max(0, len(ordered) - kept_bars)


def apply_portfolio_risk_limits(
    candidate_trades: Sequence[PortfolioTrade],
    *,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT_POSITIONS,
    daily_loss_stop_r: float = DEFAULT_DAILY_LOSS_STOP_R,
) -> tuple[tuple[PortfolioTrade, ...], int, int]:
    """Chronologically admit trades under max concurrent cap and UTC daily loss stop."""
    ordered = sorted(
        candidate_trades,
        key=lambda t: (t.fill_time, t.exit_time, t.symbol),
    )
    accepted: list[PortfolioTrade] = []
    active_by_symbol: dict[str, datetime] = {}
    daily_realized_r: dict[date, float] = defaultdict(float)
    settled_ids: set[int] = set()
    skipped_concurrent = 0
    skipped_daily_stop = 0

    for trade in ordered:
        ft = trade.fill_time.astimezone(UTC)
        # Reclaim settled trades before fill_time to update concurrency and UTC daily PnL
        for prev_idx, prev in enumerate(accepted):
            if prev_idx not in settled_ids and prev.exit_time.astimezone(UTC) <= ft:
                settled_ids.add(prev_idx)
                daily_realized_r[prev.exit_time.astimezone(UTC).date()] += prev.net_r

        active_by_symbol = {sym: ex for sym, ex in active_by_symbol.items() if ex > ft}
        if trade.symbol in active_by_symbol:
            skipped_concurrent += 1
            continue
        if len(active_by_symbol) >= max_concurrent:
            skipped_concurrent += 1
            continue
        if daily_realized_r[ft.date()] <= daily_loss_stop_r:
            skipped_daily_stop += 1
            continue

        accepted.append(trade)
        active_by_symbol[trade.symbol] = trade.exit_time.astimezone(UTC)

    return tuple(accepted), skipped_concurrent, skipped_daily_stop


def _eval_v3_symbol_segments(
    *,
    symbol: str,
    candles_4h: Sequence[MarketCandle],
    candles_1m: Sequence[MarketCandle],
    funding_history: Sequence[FundingRateObservation],
    config: BacktestConfig,
    tick_size: float | None = None,
) -> tuple[list[PortfolioTrade], SymbolReplaySummary, tuple[tuple[MarketCandle, ...], ...]]:
    segments, skipped_bars = segment_contiguous_candles(candles_4h, warmup_bars=config.warmup_bars)
    if not segments:
        summary = SymbolReplaySummary(
            symbol=symbol,
            segments=0,
            bars_total=len(candles_4h),
            eval_bars=0,
            skipped_gap_bars=skipped_bars,
            ready_signals=0,
            no_fill_tp1_first=0,
            no_fill_expired=0,
            candidate_trades=0,
            accepted_trades=0,
            net_r=0.0,
            expectancy_r=0.0,
            intrabar_assumed_trades=0,
            funding_assumed_trades=0,
        )
        return [], summary, ()

    trades_out: list[PortfolioTrade] = []
    eval_bars = 0
    ready_signals = 0
    no_fill_tp1_first = 0
    no_fill_expired = 0
    cfg = config.model_copy(
        update={
            "use_intrabar_resolver": config.use_intrabar_resolver,
            "intrabar_tick_size": tick_size,
            "record_decision_log": False,
        }
    )

    for seg in segments:
        seg_start = seg[0].open_time.astimezone(UTC)
        seg_end = seg[-1].close_time.astimezone(UTC)
        seg_1m = [
            bar for bar in candles_1m if seg_start <= bar.open_time.astimezone(UTC) <= seg_end
        ]
        rep = run_setup_backtest(
            seg,
            config=cfg,
            candles_1m=seg_1m,
            funding_history=funding_history,
        )
        eval_bars += rep.evaluated_bars
        ready_signals += rep.ready_signals
        no_fill_tp1_first += rep.no_fill_tp1_first
        no_fill_expired += rep.no_fill_expired
        for t in rep.trades:
            if t.fill_time is None or t.exit_time is None:
                continue
            sl_pct = (abs(t.entry_mid - t.stop_loss) / t.entry_mid) * 100.0
            trades_out.append(
                PortfolioTrade(
                    symbol=symbol,
                    signal_time=t.signal_time,
                    fill_time=t.fill_time,
                    exit_time=t.exit_time,
                    bias=t.bias,
                    regime=t.regime,
                    outcome=t.outcome,
                    gross_r=t.gross_r,
                    net_r=t.net_r,
                    exec_cost_r=t.exec_cost_r,
                    funding_r=t.funding_r,
                    funding_assumed=t.funding_assumed,
                    be_exit=t.be_exit,
                    intrabar_assumed=t.intrabar_assumed,
                    bars_held=t.bars_held,
                    sl_dist_pct=round(sl_pct, 4),
                    entry_source=t.entry_source,
                    flags=t.flags,
                )
            )

    summary = SymbolReplaySummary(
        symbol=symbol,
        segments=len(segments),
        bars_total=len(candles_4h),
        eval_bars=eval_bars,
        skipped_gap_bars=skipped_bars,
        ready_signals=ready_signals,
        no_fill_tp1_first=no_fill_tp1_first,
        no_fill_expired=no_fill_expired,
        candidate_trades=len(trades_out),
        accepted_trades=len(trades_out),
        net_r=round(sum(t.net_r for t in trades_out), 4),
        expectancy_r=(
            round(float(np.mean([t.net_r for t in trades_out])), 4) if trades_out else 0.0
        ),
        intrabar_assumed_trades=sum(1 for t in trades_out if t.intrabar_assumed),
        funding_assumed_trades=sum(1 for t in trades_out if t.funding_assumed),
    )
    return trades_out, summary, segments


def _simulate_random_symbol_candidates(
    args: tuple[
        str,
        list[PortfolioTrade],
        tuple[tuple[MarketCandle, ...], ...],
        tuple[tuple[datetime, float], ...],
        dict[datetime, tuple[MarketCandle, ...]] | None,
        Path | None,
        CostAssumptions,
        int,
        int,
        int,
        float | None,
        int,
    ],
) -> tuple[str, list[PortfolioTrade]]:
    (
        sym,
        sym_refs,
        segs,
        funding_pairs,
        bars_1m_override,
        processed_dir,
        cost_assumptions,
        warmup_bars,
        max_hold_bars,
        entry_expiry_bars,
        tick,
        sym_seed,
    ) = args
    if not segs or not sym_refs:
        return sym, []

    rng = np.random.default_rng(sym_seed)
    exec_costs = cost_assumptions.model_copy(update={"funding_bps_per_24h": 0.0})
    median_sl_ratio = float(np.median([t.sl_dist_pct / 100.0 for t in sym_refs]))
    sl_ratio = max(0.01, min(0.08, median_sl_ratio))
    if bars_1m_override is not None:
        bars_1m = bars_1m_override
    elif processed_dir is not None:
        candles_1m = load_processed_candles_parquet(sym, Timeframe.M1, processed_dir=processed_dir)
        bars_1m = index_1m_candles_by_4h(candles_1m)
    else:
        bars_1m = {}

    eligible_slots: list[tuple[int, int]] = []
    for s_idx, seg in enumerate(segs):
        for b_idx in range(warmup_bars - 1, len(seg) - 2):
            eligible_slots.append((s_idx, b_idx))
    if not eligible_slots:
        return sym, []

    target_signals = min(len(eligible_slots), max(len(sym_refs) * 2, len(sym_refs)))
    picked_pos = sorted(
        rng.choice(len(eligible_slots), size=target_signals, replace=False).tolist()
    )
    next_allowed_per_seg: dict[int, int] = defaultdict(int)
    out: list[PortfolioTrade] = []
    for pos in picked_pos:
        s_idx, b_idx = eligible_slots[pos]
        if b_idx < next_allowed_per_seg[s_idx]:
            continue
        seg = segs[s_idx]
        bar = seg[b_idx]
        bias = SetupBias.LONG if rng.random() < 0.5 else SetupBias.SHORT
        entry_px = bar.close
        sl_dist = sl_ratio * entry_px
        if sl_dist <= 0.0:
            continue
        if bias is SetupBias.LONG:
            setup = TradeSetup(
                status=SetupStatus.READY,
                bias=bias,
                entry_source="random_baseline",
                entry_low=entry_px * 0.998,
                entry_high=entry_px * 1.002,
                entry_mid=entry_px,
                stop_loss=entry_px - sl_dist,
                tp1=entry_px + 1.0 * sl_dist,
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
                entry_source="random_baseline",
                entry_low=entry_px * 0.998,
                entry_high=entry_px * 1.002,
                entry_mid=entry_px,
                stop_loss=entry_px + sl_dist,
                tp1=entry_px - 1.0 * sl_dist,
                tp2=entry_px - 2.0 * sl_dist,
                tp3=entry_px - 3.0 * sl_dist,
                rr_tp1=1.0,
                rr_tp2=2.0,
                rr_tp3=3.0,
            )

        future = seg[b_idx + 1 : b_idx + 1 + entry_expiry_bars + max_hold_bars]
        sim = resolve_setup_with_1m(
            setup,
            future,
            bars_1m_by_4h=bars_1m,
            start_bar_index=b_idx + 1,
            max_hold_bars=max_hold_bars,
            entry_expiry_bars=entry_expiry_bars,
            tick_size=tick,
        )
        if sim is None or sim.cancel_reason is not None or sim.fill_time is None:
            continue
        if sim.exit_time is None:
            continue
        exec_bps = exec_costs.realized_round_trip_cost_bps(
            tp_exit_fraction=sim.tp_exit_fraction,
            include_funding=False,
        )
        exec_cost_r = ((exec_bps / 10_000.0) * sim.fill_price) / sl_dist
        fund_r, fund_assumed = _compute_signed_funding_r(
            is_long=(bias is SetupBias.LONG),
            fill_time=sim.fill_time,
            exit_time=sim.exit_time,
            fill_price=sim.fill_price,
            risk=sl_dist,
            remaining_history=sim.remaining_history,
            funding_history=[p for p in funding_pairs if p[0] <= sim.exit_time] or None,
        )
        net_r = sim.gross_r - exec_cost_r + fund_r
        out.append(
            PortfolioTrade(
                symbol=sym,
                signal_time=bar.close_time.astimezone(UTC),
                fill_time=sim.fill_time,
                exit_time=sim.exit_time,
                bias=bias,
                regime=Regime.TRANSITIONAL,
                outcome=sim.outcome,
                gross_r=round(sim.gross_r, 4),
                net_r=round(net_r, 4),
                exec_cost_r=round(exec_cost_r, 6),
                funding_r=round(fund_r, 6),
                funding_assumed=fund_assumed,
                be_exit=sim.be_exit,
                intrabar_assumed=sim.intrabar_assumed,
                bars_held=sim.bars_held,
                sl_dist_pct=round(sl_ratio * 100.0, 4),
                flags=(INTRABAR_ASSUMED_FLAG,) if sim.intrabar_assumed else (),
            )
        )
        next_allowed_per_seg[s_idx] = sim.exit_bar_idx + 1
    return sym, out


def simulate_matched_random_entries(
    *,
    segments_by_symbol: Mapping[str, tuple[tuple[MarketCandle, ...], ...]],
    bars_1m_by_symbol: Mapping[str, dict[datetime, tuple[MarketCandle, ...]]] | None = None,
    processed_dir: Path | None = None,
    funding_by_symbol: Mapping[str, tuple[tuple[datetime, float], ...]],
    reference_trades: Sequence[PortfolioTrade],
    cost_assumptions: CostAssumptions,
    warmup_bars: int = 600,
    max_hold_bars: int = 24,
    entry_expiry_bars: int = 6,
    seed: int = 42,
    tick_size_by_symbol: Mapping[str, float] | None = None,
    workers: int = 1,
) -> tuple[PortfolioTrade, ...]:
    """Replay random-direction entries matching V3 symbol cadence, SL/TP scale, and Gate costs."""
    if not reference_trades:
        return ()
    tick_map = tick_size_by_symbol or {}

    refs_by_sym: dict[str, list[PortfolioTrade]] = defaultdict(list)
    for t in reference_trades:
        refs_by_sym[t.symbol].append(t)

    sym_items = sorted(refs_by_sym.items())
    sub_seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(len(sym_items))]
    tasks = [
        (
            sym,
            sym_refs,
            segments_by_symbol.get(sym, ()),
            funding_by_symbol.get(sym, ()),
            bars_1m_by_symbol.get(sym, {}) if bars_1m_by_symbol is not None else None,
            processed_dir,
            cost_assumptions,
            warmup_bars,
            max_hold_bars,
            entry_expiry_bars,
            tick_map.get(sym),
            sub_seed,
        )
        for (sym, sym_refs), sub_seed in zip(sym_items, sub_seeds, strict=True)
    ]

    random_candidates: list[PortfolioTrade] = []
    if workers > 1 and len(tasks) > 1 and bars_1m_by_symbol is None:
        by_sym: dict[str, list[PortfolioTrade]] = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for sym, sym_cands in pool.map(_simulate_random_symbol_candidates, tasks):
                by_sym[sym] = sym_cands
        for sym, _ in sym_items:
            random_candidates.extend(by_sym.get(sym, ()))
    else:
        for task in tasks:
            _, sym_cands = _simulate_random_symbol_candidates(task)
            random_candidates.extend(sym_cands)

    accepted_rand, _, _ = apply_portfolio_risk_limits(random_candidates)
    return accepted_rand


def evaluate_gate1_criteria(
    *,
    portfolio_trades: Sequence[PortfolioTrade],
    random_trades: Sequence[PortfolioTrade],
    universe: Sequence[str],
    eval_start: datetime,
    eval_end: datetime,
    total_eval_bars: int,
    candidate_trades_count: int,
    skipped_max_concurrent: int,
    skipped_daily_stop: int,
    per_symbol_summaries: Sequence[SymbolReplaySummary],
    prior_trials: Sequence[TrialRecord] = (),
    frozen_params_sha256: str | None = None,
    trial_id: str | None = None,
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT,
    bootstrap_resamples: int = 2000,
    bootstrap_mean_block_length: float = 5.0,
    bootstrap_seed: int = 42,
) -> Gate1EvaluationReport:
    """Evaluate all 10 Promotion Gate 1 criteria from PROJECT_PLAN §8.1."""
    start_utc = eval_start.astimezone(UTC)
    end_utc = eval_end.astimezone(UTC)
    split_time = start_utc + 0.75 * (end_utc - start_utc)

    ordered = sorted(portfolio_trades, key=lambda t: (t.signal_time, t.exit_time, t.symbol))
    dev_trades = [t for t in ordered if t.exit_time.astimezone(UTC) <= split_time]
    holdout_trades = [t for t in ordered if t.signal_time.astimezone(UTC) >= split_time]

    dev_rand = [t for t in random_trades if t.exit_time.astimezone(UTC) <= split_time]

    # 1. Dev expectancies (1.0x and 1.5x) & block bootstrap CI
    dev_rs_1x = [t.net_r for t in dev_trades]
    dev_rs_15x = [t.gross_r + t.funding_r - (1.5 * t.exec_cost_r) for t in dev_trades]
    dev_exp_1x = float(np.mean(dev_rs_1x)) if dev_rs_1x else 0.0
    dev_exp_15x = float(np.mean(dev_rs_15x)) if dev_rs_15x else 0.0

    dev_pf = compute_portfolio_and_block_bootstrap(
        dev_trades,
        resamples=bootstrap_resamples,
        mean_block_length=bootstrap_mean_block_length,
        seed=bootstrap_seed,
    )
    dev_ci_low = dev_pf.block_bootstrap.trade_expectancy_r_ci_low if dev_pf.block_bootstrap else 0.0
    dev_ci_high = (
        dev_pf.block_bootstrap.trade_expectancy_r_ci_high if dev_pf.block_bootstrap else 0.0
    )

    # Full portfolio P95 MaxDD (% equity at 0.5% risk per R)
    full_pf = compute_portfolio_and_block_bootstrap(
        ordered,
        resamples=bootstrap_resamples,
        mean_block_length=bootstrap_mean_block_length,
        seed=bootstrap_seed,
    )
    dd_p95_r = (
        full_pf.block_bootstrap.max_drawdown_r_p95
        if full_pf.block_bootstrap is not None
        else full_pf.portfolio_max_drawdown_r
    )
    dd_p95_pct = dd_p95_r * risk_per_trade_pct * 100.0

    # 2. Paired daily difference vs Random-Entry baseline over dev days
    rand_exp_1x = float(np.mean([t.net_r for t in dev_rand])) if dev_rand else 0.0
    v3_by_day: dict[date, float] = defaultdict(float)
    rand_by_day: dict[date, float] = defaultdict(float)
    for t in dev_trades:
        v3_by_day[t.exit_time.astimezone(UTC).date()] += t.net_r
    for t in dev_rand:
        rand_by_day[t.exit_time.astimezone(UTC).date()] += t.net_r
    all_days = sorted(set(v3_by_day) | set(rand_by_day))
    if len(all_days) >= 5:
        diff_series = [v3_by_day[d] - rand_by_day[d] for d in all_days]
        diff_ci_low, diff_ci_high, _ = stationary_block_bootstrap_ci(
            diff_series,
            resamples=bootstrap_resamples,
            mean_block_length=bootstrap_mean_block_length,
            seed=bootstrap_seed,
        )
    elif all_days:
        mean_diff = float(np.mean([v3_by_day[d] - rand_by_day[d] for d in all_days]))
        diff_ci_low, diff_ci_high = mean_diff, mean_diff
    else:
        diff_ci_low, diff_ci_high = 0.0, 0.0

    # 3. DSR using Trial Registry M (same obs_frequency='per_trade')
    if len(dev_rs_1x) >= 2:
        sr_obs = (
            float(np.mean(dev_rs_1x) / np.std(dev_rs_1x, ddof=1))
            if float(np.std(dev_rs_1x, ddof=1)) > 1e-12
            else 0.0
        )
    else:
        sr_obs = 0.0

    trial_pool = list(prior_trials)
    if not any(t.trial_id == trial_id for t in trial_pool) and trial_id is not None:
        trial_pool.append(
            TrialRecord.create(
                trial_id=trial_id,
                family="setup_backtest_v17",
                variant_params={"variant": "v3-gate", "timeframe": "4h"},
                data_window=f"{start_utc.strftime('%Y-%m-%d')}..{end_utc.strftime('%Y-%m-%d')}",
                symbols=tuple(universe),
                timeframe="4h",
                obs_frequency="per_trade",
                sr_per_obs=sr_obs if len(dev_rs_1x) >= 10 else None,
                n_obs=len(dev_rs_1x),
                flags=() if len(dev_rs_1x) >= 10 else (SR_UNKNOWN_FLAG,),
            )
        )
    if trial_pool and len(dev_rs_1x) >= 2:
        m_trials, known_sharpes = prepare_dsr_trial_inputs(trial_pool, obs_frequency="per_trade")
        if m_trials > 1 and len(known_sharpes) >= 2:
            dsr_res = deflated_sharpe_ratio(
                dev_rs_1x,
                trials=m_trials,
                trial_sharpes=known_sharpes,
                obs_frequency="per_trade",
            )
        else:
            dsr_res = deflated_sharpe_ratio(
                dev_rs_1x,
                trials=max(1, m_trials),
                variance_of_trial_sharpes=0.0,
                obs_frequency="per_trade",
            )
        dsr_m = dsr_res.trials
        dsr_val = dsr_res.deflated_sharpe_ratio
        psr_val = dsr_res.probabilistic_sharpe_ratio
        dsr_sr = dsr_res.observed_sharpe
    elif len(dev_rs_1x) >= 2:
        dsr_res = deflated_sharpe_ratio(dev_rs_1x, trials=1, obs_frequency="per_trade")
        dsr_m = 1
        dsr_val = dsr_res.deflated_sharpe_ratio
        psr_val = dsr_res.probabilistic_sharpe_ratio
        dsr_sr = dsr_res.observed_sharpe
    else:
        dsr_m, dsr_val, psr_val, dsr_sr = max(1, len(trial_pool)), 0.0, 0.0, 0.0

    dev_days_span = max(1.0 / 365.0, (split_time - start_utc).total_seconds() / (86400.0 * 365.0))
    trades_per_year = len(dev_rs_1x) / dev_days_span
    min_trl = (
        minimum_track_record_length(dsr_sr, obs_per_year=max(1.0, trades_per_year))
        if dsr_sr > 0.0
        else None
    )

    # 4. Walk-forward 4 folds on dev window
    n_wf = 4
    wf_folds: list[WalkForwardFoldSummary] = []
    span = split_time - start_utc
    for f_idx in range(n_wf):
        w_start = start_utc + (span * f_idx) / n_wf
        w_end = start_utc + (span * (f_idx + 1)) / n_wf
        f_trades = [
            t
            for t in dev_trades
            if (
                t.signal_time.astimezone(UTC) >= w_start
                and (
                    t.signal_time.astimezone(UTC) < w_end
                    if f_idx < n_wf - 1
                    else t.signal_time.astimezone(UTC) <= w_end
                )
            )
        ]
        f_total = float(sum(t.net_r for t in f_trades))
        f_exp = float(np.mean([t.net_r for t in f_trades])) if f_trades else 0.0
        wf_folds.append(
            WalkForwardFoldSummary(
                fold_index=f_idx,
                start_time=w_start,
                end_time=w_end,
                trades=len(f_trades),
                total_net_r=round(f_total, 4),
                expectancy_r=round(f_exp, 4),
                profitable=(len(f_trades) > 0 and f_total > 0.0),
            )
        )
    wf_profitable = sum(1 for f in wf_folds if f.profitable)

    # 5. CPCV profitable path fraction (6 chronological groups, C(6,2) = 15 test paths)
    n_groups = 6
    group_totals: list[float] = []
    for g_idx in range(n_groups):
        g_start = start_utc + (span * g_idx) / n_groups
        g_end = start_utc + (span * (g_idx + 1)) / n_groups
        g_rs = [
            t.net_r
            for t in dev_trades
            if (
                t.signal_time.astimezone(UTC) >= g_start
                and (
                    t.signal_time.astimezone(UTC) < g_end
                    if g_idx < n_groups - 1
                    else t.signal_time.astimezone(UTC) <= g_end
                )
            )
        ]
        group_totals.append(float(sum(g_rs)))
    combos = list(itertools.combinations(range(n_groups), 2))
    cpcv_profitable_paths = sum(1 for a, b in combos if (group_totals[a] + group_totals[b]) > 0.0)
    cpcv_frac = cpcv_profitable_paths / len(combos) if combos else 0.0

    # 6. Untouched 25% holdout
    holdout_rs = [t.net_r for t in holdout_trades]
    holdout_exp = float(np.mean(holdout_rs)) if holdout_rs else 0.0

    # 7. Largest single-contract share of total net R
    net_by_sym: dict[str, float] = defaultdict(float)
    for t in ordered:
        net_by_sym[t.symbol] += t.net_r
    total_portfolio_r = float(sum(t.net_r for t in ordered))
    if net_by_sym:
        max_sym, max_sym_r = max(net_by_sym.items(), key=lambda item: item[1])
    else:
        max_sym, max_sym_r = "N/A", 0.0
    if total_portfolio_r > 0.0:
        share_val = max_sym_r / total_portfolio_r
        max_contract_share: float | None = share_val
        concentration_ok = share_val < 0.40
    else:
        max_contract_share = None
        concentration_ok = False

    # Cost sensitivity on dev
    dev_sens_input: list[Any] = [
        type(
            "_TradeProxy",
            (),
            {
                "gross_r": t.gross_r,
                "funding_r": t.funding_r,
                "exec_cost_r": t.exec_cost_r,
            },
        )()
        for t in dev_trades
    ]
    dev_cost_sens, _ = _compute_cost_sensitivity(dev_sens_input) if dev_sens_input else ((), None)

    criteria = (
        Gate1CriterionResult(
            criterion_id="G1-1",
            description="Out-of-sample filled trades (dev)",
            passed=len(dev_trades) >= 100,
            value=float(len(dev_trades)),
            threshold=">= 100",
            detail=f"dev_trades={len(dev_trades)} (target >= 100)",
        ),
        Gate1CriterionResult(
            criterion_id="G1-2",
            description="Block-bootstrap 95% CI lower bound of expectancy at 1.0x costs",
            passed=dev_ci_low > 0.0,
            value=round(dev_ci_low, 4),
            threshold="> 0",
            detail=f"95% CI=[{dev_ci_low:+.4f}, {dev_ci_high:+.4f}] R (target > 0)",
        ),
        Gate1CriterionResult(
            criterion_id="G1-3",
            description="Expectancy at 1.5x costs (dev)",
            passed=len(dev_trades) > 0 and dev_exp_15x >= 0.0,
            value=round(dev_exp_15x, 4),
            threshold=">= 0",
            detail=f"dev_expectancy_1.5x={dev_exp_15x:+.4f} R (target >= 0)",
        ),
        Gate1CriterionResult(
            criterion_id="G1-4",
            description="Beats random entry (95% CI lower bound of difference)",
            passed=len(dev_trades) > 0 and diff_ci_low > 0.0,
            value=round(diff_ci_low, 4),
            threshold="> 0",
            detail=(
                f"daily diff 95% CI=[{diff_ci_low:+.4f}, {diff_ci_high:+.4f}] R "
                f"(v3={dev_exp_1x:+.4f} vs random={rand_exp_1x:+.4f})"
            ),
        ),
        Gate1CriterionResult(
            criterion_id="G1-5",
            description="DSR (M from Trial Registry)",
            passed=dsr_val >= 0.95,
            value=round(dsr_val, 4),
            threshold=">= 0.95",
            detail=f"DSR={dsr_val:.4f} (M={dsr_m}, target >= 0.95)",
        ),
        Gate1CriterionResult(
            criterion_id="G1-6",
            description="Profitable walk-forward folds",
            passed=wf_profitable >= 3,
            value=float(wf_profitable),
            threshold=">= 3 of 4",
            detail=f"profitable_folds={wf_profitable}/{n_wf} (target >= 3)",
        ),
        Gate1CriterionResult(
            criterion_id="G1-7",
            description="CPCV profitable path fraction",
            passed=cpcv_frac >= 0.60,
            value=round(cpcv_frac, 4),
            threshold=">= 0.60",
            detail=f"cpcv_profitable={cpcv_profitable_paths}/{len(combos)} ({cpcv_frac:.2%})",
        ),
        Gate1CriterionResult(
            criterion_id="G1-8",
            description="Untouched 25% holdout (trades >= 30 and expectancy > 0)",
            passed=len(holdout_trades) >= 30 and holdout_exp > 0.0,
            value=round(holdout_exp, 4),
            threshold="trades >= 30 and exp > 0",
            detail=f"holdout_trades={len(holdout_trades)}, exp={holdout_exp:+.4f} R",
        ),
        Gate1CriterionResult(
            criterion_id="G1-9",
            description="Portfolio P95 max drawdown (block bootstrap)",
            passed=dd_p95_pct <= 15.0,
            value=round(dd_p95_pct, 2),
            threshold="<= 15.0% equity",
            detail=f"P95_MaxDD={dd_p95_r:.2f} R ({dd_p95_pct:.2f}% eq at 0.5%/R)",
        ),
        Gate1CriterionResult(
            criterion_id="G1-10",
            description="Largest single-contract share of total R",
            passed=concentration_ok,
            value=round(max_contract_share * 100.0, 2) if max_contract_share is not None else None,
            threshold="< 40%",
            detail=(
                f"max_contract={max_sym} ({max_sym_r:+.2f} R / {total_portfolio_r:+.2f} R)"
                if max_contract_share is None
                else f"max_contract={max_sym} ({max_contract_share * 100.0:.2f}%)"
            ),
        ),
    )
    approved = all(c.passed for c in criteria)
    intrabar_frac = sum(1 for t in ordered if t.intrabar_assumed) / len(ordered) if ordered else 0.0
    funding_frac = sum(1 for t in ordered if t.funding_assumed) / len(ordered) if ordered else 0.0

    return Gate1EvaluationReport(
        generated_at=datetime.now(UTC),
        trial_id=trial_id,
        frozen_params_sha256=frozen_params_sha256,
        venue="gate_futures_usdt",
        timeframe=Timeframe.H4,
        universe=tuple(universe),
        eval_start=start_utc,
        eval_end=end_utc,
        split_time=split_time,
        total_eval_bars=total_eval_bars,
        candidate_trades=candidate_trades_count,
        portfolio_trades=len(ordered),
        skipped_max_concurrent=skipped_max_concurrent,
        skipped_daily_stop=skipped_daily_stop,
        dev_trades_count=len(dev_trades),
        holdout_trades_count=len(holdout_trades),
        intrabar_assumed_fraction=round(intrabar_frac, 4),
        funding_assumed_fraction=round(funding_frac, 4),
        dev_expectancy_1x=round(dev_exp_1x, 4),
        dev_expectancy_15x=round(dev_exp_15x, 4),
        dev_block_ci_low=round(dev_ci_low, 4),
        dev_block_ci_high=round(dev_ci_high, 4),
        random_trades_count=len(dev_rand),
        random_expectancy_1x=round(rand_exp_1x, 4),
        beats_random_diff_ci_low=round(diff_ci_low, 4),
        beats_random_diff_ci_high=round(diff_ci_high, 4),
        dsr_trials_m=dsr_m,
        dsr_observed_sr=round(dsr_sr, 4),
        dsr_value=round(dsr_val, 4),
        psr_value=round(psr_val, 4),
        min_trl_obs=round(min_trl.n_obs, 1) if min_trl is not None else None,
        wf_profitable_folds=wf_profitable,
        wf_total_folds=n_wf,
        cpcv_profitable_fraction=round(cpcv_frac, 4),
        cpcv_total_paths=len(combos),
        holdout_expectancy_1x=round(holdout_exp, 4),
        portfolio_max_dd_p95_r=round(dd_p95_r, 4),
        portfolio_max_dd_p95_pct_equity=round(dd_p95_pct, 2),
        max_contract_name=max_sym,
        max_contract_share=(
            round(max_contract_share, 4) if max_contract_share is not None else None
        ),
        per_symbol=tuple(per_symbol_summaries),
        cost_sensitivity_dev=dev_cost_sens,
        walk_forward_folds=tuple(wf_folds),
        criteria=criteria,
        approved_for_paper=approved,
        decision="APPROVED_FOR_PAPER" if approved else "REJECTED_GATE1",
    )


def _process_single_gate_symbol(
    args: tuple[str, Path, BacktestConfig],
) -> tuple[
    str,
    list[PortfolioTrade],
    SymbolReplaySummary,
    tuple[tuple[MarketCandle, ...], ...],
    tuple[tuple[datetime, float], ...],
    float,
]:
    t0 = time.monotonic()
    sym, processed_dir, bt_cfg = args
    candles_4h = load_processed_candles_parquet(sym, Timeframe.H4, processed_dir=processed_dir)
    candles_1m = load_processed_candles_parquet(sym, Timeframe.M1, processed_dir=processed_dir)
    funding_obs = load_processed_funding_parquet(sym, processed_dir=processed_dir)
    sym_trades, sym_summary, segs = _eval_v3_symbol_segments(
        symbol=sym,
        candles_4h=candles_4h,
        candles_1m=candles_1m,
        funding_history=funding_obs,
        config=bt_cfg,
    )
    return (
        sym,
        sym_trades,
        sym_summary,
        segs,
        _coerce_funding_pairs(funding_obs, use_available_time=False),
        time.monotonic() - t0,
    )


def run_v3_gate_benchmark_and_evaluate(
    *,
    universe: Sequence[str] | None = None,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
    gate_costs: GateCostConfig | None = None,
    frozen_params_sha256: str | None = None,
    prior_trials: Sequence[TrialRecord] = (),
    trial_id: str | None = None,
    warmup_bars: int = 600,
    max_hold_bars: int = 24,
    entry_expiry_bars: int = 6,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
    workers: int = 1,
    verbose: bool = False,
) -> tuple[Gate1EvaluationReport, TrialRecord]:
    """Run full multi-asset `v3-gate` benchmark on Gate Parquet data and evaluate Gate 1."""
    symbols = tuple(universe) if universe is not None else load_universe()
    costs_cfg = gate_costs or load_gate_cost_config()
    costs = costs_cfg.to_cost_assumptions()
    bt_cfg = BacktestConfig(
        warmup_bars=warmup_bars,
        max_hold_bars=max_hold_bars,
        entry_expiry_bars=entry_expiry_bars,
        cost_assumptions=costs,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=seed,
        require_ema200=True,
        use_intrabar_resolver=True,
        record_decision_log=False,
    )

    candidate_trades: list[PortfolioTrade] = []
    summaries_raw: list[SymbolReplaySummary] = []
    segments_by_sym: dict[str, tuple[tuple[MarketCandle, ...], ...]] = {}
    funding_by_sym: dict[str, tuple[tuple[datetime, float], ...]] = {}

    eval_starts: list[datetime] = []
    eval_ends: list[datetime] = []
    total_eval_bars = 0

    tasks = [(sym, processed_dir, bt_cfg) for sym in symbols]
    results_by_sym: dict[
        str,
        tuple[
            str,
            list[PortfolioTrade],
            SymbolReplaySummary,
            tuple[tuple[MarketCandle, ...], ...],
            tuple[tuple[datetime, float], ...],
            float,
        ],
    ] = {}
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_process_single_gate_symbol, task): task[0] for task in tasks}
            for done_cnt, fut in enumerate(as_completed(futures), start=1):
                res = fut.result()
                results_by_sym[res[0]] = res
                if verbose:
                    print(
                        f"[gate1] ({done_cnt}/{len(tasks)}) {res[0]}: "
                        f"eval={res[2].eval_bars}, cand={len(res[1])}, elapsed={res[5]:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
    else:
        for done_cnt, task in enumerate(tasks, start=1):
            res = _process_single_gate_symbol(task)
            results_by_sym[res[0]] = res
            if verbose:
                print(
                    f"[gate1] ({done_cnt}/{len(tasks)}) {res[0]}: "
                    f"eval={res[2].eval_bars}, cand={len(res[1])}, elapsed={res[5]:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

    for sym in symbols:
        _, sym_trades, sym_summary, segs, sym_fund, _ = results_by_sym[sym]
        summaries_raw.append(sym_summary)
        segments_by_sym[sym] = segs
        funding_by_sym[sym] = sym_fund
        candidate_trades.extend(sym_trades)
        total_eval_bars += sym_summary.eval_bars
        for seg in segs:
            eval_starts.append(seg[warmup_bars - 1].close_time.astimezone(UTC))
            eval_ends.append(seg[-1].close_time.astimezone(UTC))

    if not eval_starts or not eval_ends:
        raise ValueError(
            "No eligible contiguous 4h evaluation segments found in Gate processed data."
        )

    eval_start = min(eval_starts)
    eval_end = max(eval_ends)

    accepted_trades, skipped_conc, skipped_stop = apply_portfolio_risk_limits(candidate_trades)
    accepted_counts: dict[str, int] = defaultdict(int)
    accepted_net_r: dict[str, list[float]] = defaultdict(list)
    for t in accepted_trades:
        accepted_counts[t.symbol] += 1
        accepted_net_r[t.symbol].append(t.net_r)

    final_summaries = tuple(
        s.model_copy(
            update={
                "accepted_trades": accepted_counts[s.symbol],
                "net_r": round(sum(accepted_net_r[s.symbol]), 4),
                "expectancy_r": (
                    round(float(np.mean(accepted_net_r[s.symbol])), 4)
                    if accepted_net_r[s.symbol]
                    else 0.0
                ),
            }
        )
        for s in summaries_raw
    )

    if verbose:
        print(
            f"[gate1] simulating matched random baseline across {len(accepted_trades)} "
            f"accepted trades (workers={workers})...",
            file=sys.stderr,
            flush=True,
        )
    random_trades = simulate_matched_random_entries(
        segments_by_symbol=segments_by_sym,
        bars_1m_by_symbol=None,
        processed_dir=processed_dir,
        funding_by_symbol=funding_by_sym,
        reference_trades=accepted_trades,
        cost_assumptions=costs,
        warmup_bars=warmup_bars,
        max_hold_bars=max_hold_bars,
        entry_expiry_bars=entry_expiry_bars,
        seed=seed,
        workers=workers,
    )

    dev_rs_preview = [
        t.net_r
        for t in accepted_trades
        if t.exit_time.astimezone(UTC) <= (eval_start + 0.75 * (eval_end - eval_start))
    ]
    sr_preview: float | None = None
    if len(dev_rs_preview) >= 10:
        sd = float(np.std(dev_rs_preview, ddof=1))
        sr_preview = float(np.mean(dev_rs_preview) / sd) if sd > 1e-12 else 0.0

    created_trial = TrialRecord.create(
        trial_id=trial_id,
        family="setup_backtest_v17",
        variant_params={
            "variant": "v3-gate",
            "venue": costs_cfg.venue,
            "warmup_bars": warmup_bars,
            "entry_expiry_bars": entry_expiry_bars,
            "max_hold_bars": max_hold_bars,
            "require_ema200": True,
            "cost_worst_bps": costs.round_trip_cost_bps,
            "cost_tp_bps": costs_cfg.tp_round_trip_bps,
            "intrabar_1m": True,
            "frozen_params_sha256": frozen_params_sha256,
        },
        data_window=f"{eval_start.strftime('%Y-%m-%d')}..{eval_end.strftime('%Y-%m-%d')}",
        symbols=symbols,
        timeframe="4h",
        obs_frequency="per_trade",
        sr_per_obs=sr_preview,
        n_obs=len(dev_rs_preview),
        status="unconfirmed",
        flags=() if sr_preview is not None else (SR_UNKNOWN_FLAG,),
    )

    report = evaluate_gate1_criteria(
        portfolio_trades=accepted_trades,
        random_trades=random_trades,
        universe=symbols,
        eval_start=eval_start,
        eval_end=eval_end,
        total_eval_bars=total_eval_bars,
        candidate_trades_count=len(candidate_trades),
        skipped_max_concurrent=skipped_conc,
        skipped_daily_stop=skipped_stop,
        per_symbol_summaries=final_summaries,
        prior_trials=prior_trials,
        frozen_params_sha256=frozen_params_sha256,
        trial_id=created_trial.trial_id,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=seed,
    )
    final_trial = created_trial.model_copy(
        update={
            "status": "gate1_approved" if report.approved_for_paper else "gate1_rejected",
        }
    )
    return report, final_trial


def render_gate1_markdown_report(report: Gate1EvaluationReport) -> str:
    """Render deterministic Markdown benchmark & Gate 1 decision report (`benchmark-v3-gate.md`)."""
    lines = [
        "# Gate USDT-M V3 Benchmark & Promotion Gate 1 Report (`v3-gate`)",
        "",
        "> **Governance Notice**: Historical backtest metrics are unconfirmed research "
        "measurements only. Live execution stays disabled until Gate 1 AND Gate 2 "
        "(Forward Standard, 100 settled 4h setups / 60 days) both pass.",
        "",
        "## 1. Run Configuration & Parity",
        f"- **Generated (UTC)**: `{report.generated_at.isoformat()}`",
        (
            f"- **Trial ID**: `{report.trial_id or 'N/A'}` "
            f"(`family = setup_backtest_v17`, `DSR M = {report.dsr_trials_m}`)"
        ),
        f"- **Frozen Params SHA-256**: `{report.frozen_params_sha256 or 'N/A'}`",
        f"- **Venue / Timeframe**: `{report.venue}` | `{report.timeframe.value}`",
        (
            f"- **Evaluation Window (UTC)**: `{report.eval_start.isoformat()}` .. "
            f"`{report.eval_end.isoformat()}` "
            f"(75% Dev / 25% Holdout split at `{report.split_time.isoformat()}`)"
        ),
        (
            f"- **Portfolio Risk Limits**: `0.5%` equity/trade, max 1 position/contract, "
            f"max 3 concurrent positions (`skipped_concurrent={report.skipped_max_concurrent}`), "
            f"`-2%` UTC daily stop (`skipped_daily_stop={report.skipped_daily_stop}`)"
        ),
        (
            f"- **Data Parity**: `intrabar_assumed_fraction="
            f"{report.intrabar_assumed_fraction * 100.0:.2f}%`, "
            f"`funding_assumed_fraction={report.funding_assumed_fraction * 100.0:.2f}%`"
        ),
        "",
        f"## 2. Gate 1 Decision: **`{report.decision}`**",
        "",
        "| ID | Criterion | Target | Observed | Result |",
        "|---|---|---|---|---|",
    ]
    for crit in report.criteria:
        obs_str = crit.detail
        status_str = "PASS" if crit.passed else "FAIL"
        lines.append(
            f"| `{crit.criterion_id}` | {crit.description} | `{crit.threshold}` | "
            f"{obs_str} | **{status_str}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Dev Cost Sensitivity & Walk-Forward Breakdown",
            "",
            "| Cost Mult | Net Expectancy (R) | Total Net R | Profit Factor | Max DD (R) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for pt in report.cost_sensitivity_dev:
        pf_txt = f"{pt.profit_factor:.2f}" if pt.profit_factor is not None else "N/A"
        lines.append(
            f"| `{pt.multiplier:.2f}x` | {pt.net_expectancy_r:+.4f} R | "
            f"{pt.total_net_r:+.2f} R | {pf_txt} | {pt.max_drawdown_r:.2f} R |"
        )

    lines.extend(
        [
            "",
            "| WF Fold | Window (UTC) | Trades | Total Net R | Expectancy (R) | Profitable |",
            "|---:|---|---:|---:|---:|---|",
        ]
    )
    for wf in report.walk_forward_folds:
        win = f"`{wf.start_time.strftime('%Y-%m-%d')}..{wf.end_time.strftime('%Y-%m-%d')}`"
        prof = "YES" if wf.profitable else "NO"
        lines.append(
            f"| {wf.fold_index} | {win} | {wf.trades} | {wf.total_net_r:+.2f} R | "
            f"{wf.expectancy_r:+.4f} R | {prof} |"
        )

    lines.extend(
        [
            "",
            "## 4. Per-Contract Portfolio Contribution",
            "",
            "| Contract | Segs | Eval Bars | Skipped | Ready | Cand | Accepted | "
            "Net R | Exp (R) | Intrabar Assumed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sym_sum in report.per_symbol:
        lines.append(
            f"| `{sym_sum.symbol}` | {sym_sum.segments} | {sym_sum.eval_bars} | "
            f"{sym_sum.skipped_gap_bars} | {sym_sum.ready_signals} | {sym_sum.candidate_trades} | "
            f"{sym_sum.accepted_trades} | {sym_sum.net_r:+.2f} R | {sym_sum.expectancy_r:+.4f} R | "
            f"{sym_sum.intrabar_assumed_trades} |"
        )
    lines.append("")
    return "\n".join(lines)
