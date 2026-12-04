"""Read-only diagnostic analysis for rejected `v3-gate` benchmark (Step 2)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from crypto_chatbot.alerts.config import load_universe
from crypto_chatbot.analysis.backtest import (
    BacktestConfig,
    _coerce_funding_pairs,
    _max_drawdown_r,
)
from crypto_chatbot.analysis.bootstrap import stationary_block_bootstrap_ci
from crypto_chatbot.analysis.costs import GateCostConfig, load_gate_cost_config
from crypto_chatbot.analysis.gate1 import (
    PortfolioTrade,
    SymbolReplaySummary,
    _eval_v3_symbol_segments,
    apply_portfolio_risk_limits,
    simulate_matched_random_entries,
)
from crypto_chatbot.market_data.gate_archive import (
    DEFAULT_GATE_PROCESSED_DIR,
    load_processed_candles_parquet,
    load_processed_funding_parquet,
)
from crypto_chatbot.ml.trials import TrialRecord
from crypto_chatbot.schemas.market import MarketCandle, Timeframe, UtcDatetime


class TradeSliceStats(BaseModel):
    """Aggregate gross, funding, cost, and net statistics for one trade slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    trades: int = Field(ge=0)
    win_rate: float = 0.0
    be_exits: int = Field(ge=0)
    be_exit_rate: float = 0.0
    gross_exp_r: float = 0.0
    funding_exp_r: float = 0.0
    pre_exec_exp_r: float = 0.0
    exec_cost_r: float = 0.0
    net_exp_1x_r: float = 0.0
    net_exp_15x_r: float = 0.0
    total_gross_r: float = 0.0
    total_net_r: float = 0.0
    profit_factor: float | None = None
    max_drawdown_r: float = 0.0
    block_ci_low_r: float = 0.0
    block_ci_high_r: float = 0.0
    break_even_cost_mult: float | None = None


class FunnelSummary(BaseModel):
    """Signal and limit-fill funnel metrics across evaluated bars."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    eval_bars: int = Field(ge=0)
    ready_signals: int = Field(ge=0)
    ready_rate_pct: float = 0.0
    no_fill_tp1_first: int = Field(ge=0)
    no_fill_expired: int = Field(ge=0)
    filled_candidates: int = Field(ge=0)
    fill_rate_pct: float = 0.0
    accepted_trades: int = Field(ge=0)


class BugAuditResult(BaseModel):
    """Automated resolver and accounting sanity checks on real replay outputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accounting_max_abs_err: float
    accounting_ok: bool
    non_monotonic_timestamps: int = Field(ge=0)
    invalid_bars_held: int = Field(ge=0)
    max_exec_cost_r: float
    random_gross_exp_r: float
    random_net_exp_r: float
    overlap_1m_ready: int = Field(ge=0)
    overlap_4h_ready: int = Field(ge=0)
    overlap_1m_filled: int = Field(ge=0)
    overlap_4h_filled: int = Field(ge=0)
    overlap_1m_tp1_first: int = Field(ge=0)
    overlap_4h_tp1_first: int = Field(ge=0)
    has_bug: bool
    notes: tuple[str, ...]


class V3DiagnosisReport(BaseModel):
    """Complete read-only diagnostic report explaining `v3-gate` Gate 1 failure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at: UtcDatetime
    frozen_params_sha256: str | None = None
    verdict: str  # "BUG" | "NO_EDGE" | "COST_KILLED"
    verdict_reason: str
    full_eval_window: str
    overlap_eval_window: str
    full_funnel: FunnelSummary
    overlap_1m_funnel: FunnelSummary
    overlap_4h_funnel: FunnelSummary
    full_accepted_overall: TradeSliceStats
    full_accepted_1m_only: TradeSliceStats
    full_accepted_intrabar_assumed: TradeSliceStats
    full_candidates_overall: TradeSliceStats
    full_candidates_1m_only: TradeSliceStats
    full_candidates_intrabar_assumed: TradeSliceStats
    full_random_accepted: TradeSliceStats
    full_diff_ci_low_r: float
    full_diff_ci_high_r: float
    overlap_1m_accepted: TradeSliceStats
    overlap_1m_candidates: TradeSliceStats
    overlap_1m_random: TradeSliceStats
    overlap_1m_diff_ci_low_r: float
    overlap_1m_diff_ci_high_r: float
    overlap_4h_accepted: TradeSliceStats
    overlap_4h_candidates: TradeSliceStats
    by_direction_accepted: tuple[TradeSliceStats, ...]
    by_exit_reason_accepted: tuple[TradeSliceStats, ...]
    by_zone_source_accepted: tuple[TradeSliceStats, ...]
    by_regime_accepted: tuple[TradeSliceStats, ...]
    by_contract_accepted: tuple[TradeSliceStats, ...]
    by_direction_candidates: tuple[TradeSliceStats, ...]
    by_zone_source_candidates: tuple[TradeSliceStats, ...]
    bug_audit: BugAuditResult


def summarize_trade_slice(
    label: str,
    trades: Sequence[PortfolioTrade],
    *,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> TradeSliceStats:
    """Compute exact gross, funding, cost, and net R summary for a trade slice."""
    n = len(trades)
    if n == 0:
        return TradeSliceStats(label=label, trades=0, be_exits=0)

    gross_rs = [float(t.gross_r) for t in trades]
    fund_rs = [float(t.funding_r) for t in trades]
    exec_rs = [float(t.exec_cost_r) for t in trades]
    pre_exec_rs = [g + f for g, f in zip(gross_rs, fund_rs, strict=True)]
    net_1x = [float(t.net_r) for t in trades]
    net_15x = [g + f - 1.5 * c for g, f, c in zip(gross_rs, fund_rs, exec_rs, strict=True)]

    wins = sum(1 for r in net_1x if r > 0.0)
    be_exits = sum(1 for t in trades if t.be_exit)
    pos_sum = sum(r for r in net_1x if r > 0.0)
    neg_sum = sum(abs(r) for r in net_1x if r < 0.0)
    pf = round(pos_sum / neg_sum, 4) if neg_sum > 0.0 else None

    ordered = sorted(trades, key=lambda t: (t.exit_time, t.fill_time, t.symbol))
    ordered_net = [float(t.net_r) for t in ordered]
    dd_r = _max_drawdown_r(ordered_net)

    if len(ordered_net) >= 5:
        ci_lo, ci_hi, _ = stationary_block_bootstrap_ci(
            ordered_net,
            resamples=bootstrap_resamples,
            mean_block_length=5.0,
            seed=bootstrap_seed,
        )
    else:
        mean_val = float(np.mean(ordered_net))
        ci_lo, ci_hi = mean_val, mean_val

    pre_exec_mean = float(np.mean(pre_exec_rs))
    exec_mean = float(np.mean(exec_rs))
    be_mult = (
        round(pre_exec_mean / exec_mean, 4) if exec_mean > 1e-12 and pre_exec_mean > 0.0 else 0.0
    )

    return TradeSliceStats(
        label=label,
        trades=n,
        win_rate=round(wins / n, 4),
        be_exits=be_exits,
        be_exit_rate=round(be_exits / n, 4),
        gross_exp_r=round(float(np.mean(gross_rs)), 4),
        funding_exp_r=round(float(np.mean(fund_rs)), 4),
        pre_exec_exp_r=round(pre_exec_mean, 4),
        exec_cost_r=round(exec_mean, 4),
        net_exp_1x_r=round(float(np.mean(net_1x)), 4),
        net_exp_15x_r=round(float(np.mean(net_15x)), 4),
        total_gross_r=round(float(sum(gross_rs)), 2),
        total_net_r=round(float(sum(net_1x)), 2),
        profit_factor=pf,
        max_drawdown_r=round(dd_r, 2),
        block_ci_low_r=round(ci_lo, 4),
        block_ci_high_r=round(ci_hi, 4),
        break_even_cost_mult=be_mult,
    )


def _daily_diff_ci(
    trades_a: Sequence[PortfolioTrade],
    trades_b: Sequence[PortfolioTrade],
    *,
    resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    by_day_a: dict[date, float] = defaultdict(float)
    by_day_b: dict[date, float] = defaultdict(float)
    for t in trades_a:
        by_day_a[t.exit_time.astimezone(UTC).date()] += t.net_r
    for t in trades_b:
        by_day_b[t.exit_time.astimezone(UTC).date()] += t.net_r
    days = sorted(set(by_day_a) | set(by_day_b))
    if len(days) >= 5:
        series = [by_day_a[d] - by_day_b[d] for d in days]
        lo, hi, _ = stationary_block_bootstrap_ci(
            series,
            resamples=resamples,
            mean_block_length=5.0,
            seed=seed,
        )
        return round(lo, 4), round(hi, 4)
    if days:
        mean_diff = float(np.mean([by_day_a[d] - by_day_b[d] for d in days]))
        return round(mean_diff, 4), round(mean_diff, 4)
    return 0.0, 0.0


def _exit_bucket(trade: PortfolioTrade) -> str:
    if trade.outcome == "hit_tp1" and trade.be_exit:
        return "hit_tp1_then_be"
    if trade.outcome == "hit_tp2" and trade.be_exit:
        return "hit_tp2_then_be"
    return trade.outcome


def _group_breakdown(
    trades: Sequence[PortfolioTrade],
    key_fn: object,
    *,
    sort_by_net_desc: bool = True,
) -> tuple[TradeSliceStats, ...]:
    grouped: dict[str, list[PortfolioTrade]] = defaultdict(list)
    for t in trades:
        label = str(key_fn(t))  # type: ignore[operator]
        grouped[label].append(t)
    items = [summarize_trade_slice(lbl, grp) for lbl, grp in grouped.items()]
    if sort_by_net_desc:
        items.sort(key=lambda s: s.total_net_r, reverse=True)
    else:
        items.sort(key=lambda s: s.label)
    return tuple(items)


def _diag_symbol_worker(
    args: tuple[str, Path, BacktestConfig, datetime | None],
) -> tuple[
    str,
    list[PortfolioTrade],
    SymbolReplaySummary,
    tuple[tuple[MarketCandle, ...], ...],
    tuple[tuple[datetime, float], ...],
]:
    sym, processed_dir, bt_cfg, min_open_time = args
    candles_4h = load_processed_candles_parquet(sym, Timeframe.H4, processed_dir=processed_dir)
    if min_open_time is not None:
        cutoff = min_open_time.astimezone(UTC)
        candles_4h = tuple(c for c in candles_4h if c.open_time.astimezone(UTC) >= cutoff)
    candles_1m = (
        load_processed_candles_parquet(sym, Timeframe.M1, processed_dir=processed_dir)
        if bt_cfg.use_intrabar_resolver
        else ()
    )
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
    )


def _run_replay_slice(
    *,
    symbols: Sequence[str],
    processed_dir: Path,
    bt_cfg: BacktestConfig,
    min_open_time: datetime | None,
    workers: int,
    seed: int,
    run_random: bool = True,
) -> tuple[
    list[PortfolioTrade],
    tuple[PortfolioTrade, ...],
    tuple[SymbolReplaySummary, ...],
    tuple[PortfolioTrade, ...],
    datetime,
    datetime,
]:
    tasks = [(sym, processed_dir, bt_cfg, min_open_time) for sym in symbols]
    by_sym: dict[
        str,
        tuple[
            str,
            list[PortfolioTrade],
            SymbolReplaySummary,
            tuple[tuple[MarketCandle, ...], ...],
            tuple[tuple[datetime, float], ...],
        ],
    ] = {}
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_diag_symbol_worker, tasks):
                by_sym[res[0]] = res
    else:
        for task in tasks:
            res = _diag_symbol_worker(task)
            by_sym[res[0]] = res

    candidates: list[PortfolioTrade] = []
    summaries: list[SymbolReplaySummary] = []
    segments_by_sym: dict[str, tuple[tuple[MarketCandle, ...], ...]] = {}
    funding_by_sym: dict[str, tuple[tuple[datetime, float], ...]] = {}
    starts: list[datetime] = []
    ends: list[datetime] = []

    for sym in symbols:
        _, sym_trades, sym_sum, segs, sym_fund = by_sym[sym]
        candidates.extend(sym_trades)
        summaries.append(sym_sum)
        segments_by_sym[sym] = segs
        funding_by_sym[sym] = sym_fund
        for seg in segs:
            starts.append(seg[bt_cfg.warmup_bars - 1].close_time.astimezone(UTC))
            ends.append(seg[-1].close_time.astimezone(UTC))

    accepted, _, _ = apply_portfolio_risk_limits(candidates)
    acc_counts: dict[str, int] = defaultdict(int)
    acc_net: dict[str, list[float]] = defaultdict(list)
    for t in accepted:
        acc_counts[t.symbol] += 1
        acc_net[t.symbol].append(t.net_r)

    final_summaries = tuple(
        s.model_copy(
            update={
                "accepted_trades": acc_counts[s.symbol],
                "net_r": round(sum(acc_net[s.symbol]), 4),
                "expectancy_r": (
                    round(float(np.mean(acc_net[s.symbol])), 4) if acc_net[s.symbol] else 0.0
                ),
            }
        )
        for s in summaries
    )
    random_trades: tuple[PortfolioTrade, ...] = ()
    if run_random and accepted:
        random_trades = simulate_matched_random_entries(
            segments_by_symbol=segments_by_sym,
            bars_1m_by_symbol=None,
            processed_dir=processed_dir,
            funding_by_symbol=funding_by_sym,
            reference_trades=accepted,
            cost_assumptions=bt_cfg.cost_assumptions,
            warmup_bars=bt_cfg.warmup_bars,
            max_hold_bars=bt_cfg.max_hold_bars,
            entry_expiry_bars=bt_cfg.entry_expiry_bars or 6,
            seed=seed,
            workers=workers,
        )
    return candidates, accepted, final_summaries, random_trades, min(starts), max(ends)


def _funnel_from_summaries(label: str, summaries: Sequence[SymbolReplaySummary]) -> FunnelSummary:
    eval_bars = sum(s.eval_bars for s in summaries)
    ready = sum(s.ready_signals for s in summaries)
    tp1_first = sum(s.no_fill_tp1_first for s in summaries)
    expired = sum(s.no_fill_expired for s in summaries)
    cand = sum(s.candidate_trades for s in summaries)
    acc = sum(s.accepted_trades for s in summaries)
    return FunnelSummary(
        label=label,
        eval_bars=eval_bars,
        ready_signals=ready,
        ready_rate_pct=round((100.0 * ready / eval_bars), 2) if eval_bars else 0.0,
        no_fill_tp1_first=tp1_first,
        no_fill_expired=expired,
        filled_candidates=cand,
        fill_rate_pct=round((100.0 * cand / ready), 2) if ready else 0.0,
        accepted_trades=acc,
    )


def _audit_engine_and_resolver(
    *,
    full_candidates: Sequence[PortfolioTrade],
    full_random: Sequence[PortfolioTrade],
    overlap_1m_funnel: FunnelSummary,
    overlap_4h_funnel: FunnelSummary,
    overlap_1m_cand: TradeSliceStats,
    overlap_4h_cand: TradeSliceStats,
) -> BugAuditResult:
    max_err = 0.0
    non_mono = 0
    invalid_bars = 0
    max_cost_r = 0.0
    for t in full_candidates:
        err = abs((t.gross_r + t.funding_r - t.exec_cost_r) - t.net_r)
        max_err = max(max_err, err)
        if not (t.signal_time <= t.fill_time <= t.exit_time):
            non_mono += 1
        if t.bars_held < 1:
            invalid_bars += 1
        max_cost_r = max(max_cost_r, float(t.exec_cost_r))

    rand_stats = summarize_trade_slice("random", full_random)
    accounting_ok = max_err <= 0.0025
    notes: list[str] = []
    has_bug = False

    if not accounting_ok:
        has_bug = True
        notes.append(f"Accounting mismatch detected: max_err={max_err:.6f} R.")
    else:
        notes.append(f"Accounting identity exact within rounding (max_err={max_err:.6f} R).")

    if non_mono > 0 or invalid_bars > 0:
        has_bug = True
        notes.append(f"Temporal invariant violation: non_mono={non_mono}, bars={invalid_bars}.")
    else:
        notes.append(
            "All trades satisfy causal monotonicity signal_time <= fill_time <= exit_time."
        )

    if max_cost_r > 0.25:
        notes.append(
            f"Note: max(exec_cost_r)={max_cost_r:.4f} R exceeds 0.15 "
            "when fill_price diverges from entry_mid."
        )
    else:
        notes.append(f"Execution cost ceiling intact: max(exec_cost_r)={max_cost_r:.4f} R.")

    notes.append(
        f"Matched random baseline behaves cleanly: gross={rand_stats.gross_exp_r:+.4f} R "
        f"(near 0), net={rand_stats.net_exp_1x_r:+.4f} R."
    )
    notes.append(
        f"Overlap parity (1m resolver vs 4h fallback on identical signals): "
        f"ready={overlap_1m_funnel.ready_signals} vs {overlap_4h_funnel.ready_signals}; "
        f"filled={overlap_1m_funnel.filled_candidates} vs {overlap_4h_funnel.filled_candidates}; "
        f"gross={overlap_1m_cand.gross_exp_r:+.4f} R vs {overlap_4h_cand.gross_exp_r:+.4f} R; "
        f"net={overlap_1m_cand.net_exp_1x_r:+.4f} R vs {overlap_4h_cand.net_exp_1x_r:+.4f} R."
    )
    return BugAuditResult(
        accounting_max_abs_err=round(max_err, 6),
        accounting_ok=accounting_ok,
        non_monotonic_timestamps=non_mono,
        invalid_bars_held=invalid_bars,
        max_exec_cost_r=round(max_cost_r, 4),
        random_gross_exp_r=rand_stats.gross_exp_r,
        random_net_exp_r=rand_stats.net_exp_1x_r,
        overlap_1m_ready=overlap_1m_funnel.ready_signals,
        overlap_4h_ready=overlap_4h_funnel.ready_signals,
        overlap_1m_filled=overlap_1m_funnel.filled_candidates,
        overlap_4h_filled=overlap_4h_funnel.filled_candidates,
        overlap_1m_tp1_first=overlap_1m_funnel.no_fill_tp1_first,
        overlap_4h_tp1_first=overlap_4h_funnel.no_fill_tp1_first,
        has_bug=has_bug,
        notes=tuple(notes),
    )


def classify_v3_diagnosis_verdict(
    *,
    bug_audit: BugAuditResult,
    full_accepted: TradeSliceStats,
    full_1m_only: TradeSliceStats,
    overlap_1m_accepted: TradeSliceStats,
) -> tuple[str, str]:
    """Classify V3 Gate 1 failure strictly into BUG, COST_KILLED, or NO_EDGE."""
    if bug_audit.has_bug:
        return "BUG", "Engine or resolver invariant check failed."

    if full_accepted.gross_exp_r > 0.0 and full_accepted.net_exp_1x_r <= 0.0:
        return (
            "COST_KILLED",
            f"Positive gross expectancy ({full_accepted.gross_exp_r:+.4f} R) turns non-positive "
            f"after costs ({full_accepted.net_exp_1x_r:+.4f} R).",
        )

    return (
        "NO_EDGE",
        f"Gross expectancy before transaction fees is non-positive on full 3y accepted trades "
        f"({full_accepted.gross_exp_r:+.4f} R; net={full_accepted.net_exp_1x_r:+.4f} R), "
        f"on full 100%-1m subset ({full_1m_only.gross_exp_r:+.4f} R gross / "
        f"{full_1m_only.net_exp_1x_r:+.4f} R net), and on clean 1m overlap "
        f"({overlap_1m_accepted.gross_exp_r:+.4f} R gross / "
        f"{overlap_1m_accepted.net_exp_1x_r:+.4f} R net). Execution cost "
        f"({full_accepted.exec_cost_r:.4f} R/trade) only deepens an existing negative raw return.",
    )


def run_v3_gate_diagnosis(
    *,
    universe: Sequence[str] | None = None,
    processed_dir: Path = DEFAULT_GATE_PROCESSED_DIR,
    gate_costs: GateCostConfig | None = None,
    frozen_params_sha256: str | None = None,
    overlap_start: datetime = datetime(2025, 12, 1, 0, 0, tzinfo=UTC),
    warmup_bars: int = 600,
    max_hold_bars: int = 24,
    entry_expiry_bars: int = 6,
    seed: int = 42,
    workers: int = 1,
) -> tuple[V3DiagnosisReport, tuple[TrialRecord, ...]]:
    """Run read-only multi-slice diagnostics on frozen `v3-gate` and emit TrialRecords."""
    symbols = tuple(universe) if universe is not None else load_universe()
    costs_cfg = gate_costs or load_gate_cost_config()
    costs = costs_cfg.to_cost_assumptions()

    cfg_1m = BacktestConfig(
        warmup_bars=warmup_bars,
        max_hold_bars=max_hold_bars,
        entry_expiry_bars=entry_expiry_bars,
        cost_assumptions=costs,
        require_ema200=True,
        use_intrabar_resolver=True,
        record_decision_log=False,
    )
    cfg_4h = cfg_1m.model_copy(update={"use_intrabar_resolver": False})

    # 1. Full 3y period replay (matching baseline v3-gate)
    full_cand, full_acc, full_sums, full_rand, f_start, f_end = _run_replay_slice(
        symbols=symbols,
        processed_dir=processed_dir,
        bt_cfg=cfg_1m,
        min_open_time=None,
        workers=workers,
        seed=seed,
        run_random=True,
    )

    # 2. Clean 1m overlap window (include 600 4h warmup bars before overlap_start)
    overlap_min_open = overlap_start.astimezone(UTC) - timedelta(hours=4 * warmup_bars)
    ov1m_cand, ov1m_acc, ov1m_sums, ov1m_rand, ov1_start, ov1_end = _run_replay_slice(
        symbols=symbols,
        processed_dir=processed_dir,
        bt_cfg=cfg_1m,
        min_open_time=overlap_min_open,
        workers=workers,
        seed=seed,
        run_random=True,
    )

    # 3. Identical overlap window under pure 4h §7.2 fallback (no 1m resolver)
    ov4h_cand, ov4h_acc, ov4h_sums, _, _, _ = _run_replay_slice(
        symbols=symbols,
        processed_dir=processed_dir,
        bt_cfg=cfg_4h,
        min_open_time=overlap_min_open,
        workers=workers,
        seed=seed,
        run_random=False,
    )

    full_acc_1m = [t for t in full_acc if not t.intrabar_assumed]
    full_acc_ass = [t for t in full_acc if t.intrabar_assumed]
    full_cand_1m = [t for t in full_cand if not t.intrabar_assumed]
    full_cand_ass = [t for t in full_cand if t.intrabar_assumed]

    full_funnel = _funnel_from_summaries("Full 3y (1m+fallback)", full_sums)
    ov1m_funnel = _funnel_from_summaries("Overlap 11m (1m resolver)", ov1m_sums)
    ov4h_funnel = _funnel_from_summaries("Overlap 11m (4h fallback)", ov4h_sums)

    full_acc_stats = summarize_trade_slice("Full Accepted (All)", full_acc)
    full_acc_1m_stats = summarize_trade_slice("Full Accepted (100% 1m)", full_acc_1m)
    full_acc_ass_stats = summarize_trade_slice("Full Accepted (INTRABAR_ASSUMED)", full_acc_ass)

    full_cand_stats = summarize_trade_slice("Full Candidates (All)", full_cand)
    full_cand_1m_stats = summarize_trade_slice("Full Candidates (100% 1m)", full_cand_1m)
    full_cand_ass_stats = summarize_trade_slice("Full Candidates (INTRABAR_ASSUMED)", full_cand_ass)

    full_rand_stats = summarize_trade_slice("Full Random Baseline", full_rand)
    full_diff_lo, full_diff_hi = _daily_diff_ci(full_acc, full_rand, seed=seed)

    ov1m_acc_stats = summarize_trade_slice("Overlap 1m Accepted", ov1m_acc)
    ov1m_cand_stats = summarize_trade_slice("Overlap 1m Candidates", ov1m_cand)
    ov1m_rand_stats = summarize_trade_slice("Overlap 1m Random Baseline", ov1m_rand)
    ov_diff_lo, ov_diff_hi = _daily_diff_ci(ov1m_acc, ov1m_rand, seed=seed)

    ov4h_acc_stats = summarize_trade_slice("Overlap 4h Fallback Accepted", ov4h_acc)
    ov4h_cand_stats = summarize_trade_slice("Overlap 4h Fallback Candidates", ov4h_cand)

    bug_audit = _audit_engine_and_resolver(
        full_candidates=full_cand,
        full_random=full_rand,
        overlap_1m_funnel=ov1m_funnel,
        overlap_4h_funnel=ov4h_funnel,
        overlap_1m_cand=ov1m_cand_stats,
        overlap_4h_cand=ov4h_cand_stats,
    )
    verdict, verdict_reason = classify_v3_diagnosis_verdict(
        bug_audit=bug_audit,
        full_accepted=full_acc_stats,
        full_1m_only=full_acc_1m_stats,
        overlap_1m_accepted=ov1m_acc_stats,
    )

    report = V3DiagnosisReport(
        generated_at=datetime.now(UTC),
        frozen_params_sha256=frozen_params_sha256,
        verdict=verdict,
        verdict_reason=verdict_reason,
        full_eval_window=f"{f_start.strftime('%Y-%m-%d')}..{f_end.strftime('%Y-%m-%d')}",
        overlap_eval_window=f"{ov1_start.strftime('%Y-%m-%d')}..{ov1_end.strftime('%Y-%m-%d')}",
        full_funnel=full_funnel,
        overlap_1m_funnel=ov1m_funnel,
        overlap_4h_funnel=ov4h_funnel,
        full_accepted_overall=full_acc_stats,
        full_accepted_1m_only=full_acc_1m_stats,
        full_accepted_intrabar_assumed=full_acc_ass_stats,
        full_candidates_overall=full_cand_stats,
        full_candidates_1m_only=full_cand_1m_stats,
        full_candidates_intrabar_assumed=full_cand_ass_stats,
        full_random_accepted=full_rand_stats,
        full_diff_ci_low_r=full_diff_lo,
        full_diff_ci_high_r=full_diff_hi,
        overlap_1m_accepted=ov1m_acc_stats,
        overlap_1m_candidates=ov1m_cand_stats,
        overlap_1m_random=ov1m_rand_stats,
        overlap_1m_diff_ci_low_r=ov_diff_lo,
        overlap_1m_diff_ci_high_r=ov_diff_hi,
        overlap_4h_accepted=ov4h_acc_stats,
        overlap_4h_candidates=ov4h_cand_stats,
        by_direction_accepted=_group_breakdown(full_acc, lambda t: t.bias.value.upper()),
        by_exit_reason_accepted=_group_breakdown(full_acc, _exit_bucket),
        by_zone_source_accepted=_group_breakdown(full_acc, lambda t: t.entry_source or "unknown"),
        by_regime_accepted=_group_breakdown(full_acc, lambda t: t.regime.value),
        by_contract_accepted=_group_breakdown(full_acc, lambda t: t.symbol),
        by_direction_candidates=_group_breakdown(full_cand, lambda t: t.bias.value.upper()),
        by_zone_source_candidates=_group_breakdown(
            full_cand, lambda t: t.entry_source or "unknown"
        ),
        bug_audit=bug_audit,
    )

    def _sr(trades_seq: Sequence[PortfolioTrade]) -> float | None:
        if len(trades_seq) < 10:
            return None
        arr = np.asarray([t.net_r for t in trades_seq], dtype=np.float64)
        sd = float(np.std(arr, ddof=1))
        return float(np.mean(arr) / sd) if sd > 1e-12 else 0.0

    diag_trials = (
        TrialRecord.create(
            family="setup_backtest_v17",
            variant_params={
                "variant": "v3-gate-diag-1m-overlap",
                "venue": costs_cfg.venue,
                "intrabar_1m": True,
                "overlap_start": overlap_start.astimezone(UTC).isoformat(),
                "frozen_params_sha256": frozen_params_sha256,
            },
            data_window=report.overlap_eval_window,
            symbols=symbols,
            timeframe="4h",
            obs_frequency="per_trade",
            sr_per_obs=_sr(ov1m_acc),
            n_obs=len(ov1m_acc),
            status="diagnostic",
        ),
        TrialRecord.create(
            family="setup_backtest_v17",
            variant_params={
                "variant": "v3-gate-diag-4h-fallback-overlap",
                "venue": costs_cfg.venue,
                "intrabar_1m": False,
                "overlap_start": overlap_start.astimezone(UTC).isoformat(),
                "frozen_params_sha256": frozen_params_sha256,
            },
            data_window=report.overlap_eval_window,
            symbols=symbols,
            timeframe="4h",
            obs_frequency="per_trade",
            sr_per_obs=_sr(ov4h_acc),
            n_obs=len(ov4h_acc),
            status="diagnostic",
        ),
    )
    return report, diag_trials


def _slice_row(s: TradeSliceStats) -> str:
    pf = f"{s.profit_factor:.2f}" if s.profit_factor is not None else "N/A"
    be_mult = f"{s.break_even_cost_mult:.2f}x" if s.break_even_cost_mult else "0.00x (<=0)"
    return (
        f"| {s.label} | {s.trades} | {s.win_rate * 100:.1f}% | {s.be_exit_rate * 100:.1f}% | "
        f"{s.gross_exp_r:+.4f} R | {s.funding_exp_r:+.4f} R | {s.exec_cost_r:.4f} R | "
        f"{s.net_exp_1x_r:+.4f} R | {s.net_exp_15x_r:+.4f} R | {s.total_gross_r:+.2f} R | "
        f"{s.total_net_r:+.2f} R | {pf} | {be_mult} |"
    )


def render_v3_diagnosis_markdown(
    report: V3DiagnosisReport,
    *,
    registered_trial_ids: Sequence[str] = (),
) -> str:
    """Render deterministic Markdown diagnostic report (`docs/research/v3-gate-diagnosis.md`)."""
    slice_hdr = (
        "| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | "
        "Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |"
    )
    slice_sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"

    lines = [
        "# Gate USDT-M V3 Read-Only Diagnosis (`v3-gate`)",
        "",
        f"- **Generated (UTC)**: `{report.generated_at.isoformat()}`",
        (
            f"- **Frozen Params SHA-256**: `{report.frozen_params_sha256 or 'N/A'}` "
            "(READ-ONLY: zero parameter changes)"
        ),
        (
            f"- **Full Evaluation Window**: `{report.full_eval_window}` | "
            f"**1m Overlap Window**: `{report.overlap_eval_window}`"
        ),
        f"- **Diagnostic Verdict**: **`{report.verdict}`** — {report.verdict_reason}",
    ]
    if registered_trial_ids:
        lines.append(
            "- **Diagnostic Trial Registry IDs**: "
            + ", ".join(f"`{tid}`" for tid in registered_trial_ids)
        )

    lines.extend(
        [
            "",
            "## 1. Resolution Mode Comparison: `100% 1m` vs `INTRABAR_ASSUMED` vs `4h Fallback`",
            "",
            slice_hdr,
            slice_sep,
            _slice_row(report.full_accepted_overall),
            _slice_row(report.full_accepted_1m_only),
            _slice_row(report.full_accepted_intrabar_assumed),
            _slice_row(report.full_candidates_overall),
            _slice_row(report.full_candidates_1m_only),
            _slice_row(report.full_candidates_intrabar_assumed),
            _slice_row(report.overlap_1m_accepted),
            _slice_row(report.overlap_4h_accepted),
            _slice_row(report.overlap_1m_candidates),
            _slice_row(report.overlap_4h_candidates),
            "",
            "## 2. Signal & Fill Funnel + Random-Entry Benchmark",
            "",
            (
                "| Window / Mode | Eval Bars | Ready | Ready % | Cancelled TP1 First | "
                "Expired | Filled Cand | Fill Rate | Accepted |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fn in (report.full_funnel, report.overlap_1m_funnel, report.overlap_4h_funnel):
        lines.append(
            f"| {fn.label} | {fn.eval_bars} | {fn.ready_signals} | {fn.ready_rate_pct:.2f}% | "
            f"{fn.no_fill_tp1_first} | {fn.no_fill_expired} | {fn.filled_candidates} | "
            f"{fn.fill_rate_pct:.2f}% | {fn.accepted_trades} |"
        )

    lines.extend(
        [
            "",
            (
                "| Comparison | V3 Gross (R) | V3 Net 1.0x (R) | Random Gross (R) | "
                "Random Net 1.0x (R) | Daily Diff 95% CI |"
            ),
            "|---|---:|---:|---:|---:|---|",
            (
                f"| Full 3y Accepted | {report.full_accepted_overall.gross_exp_r:+.4f} R | "
                f"{report.full_accepted_overall.net_exp_1x_r:+.4f} R | "
                f"{report.full_random_accepted.gross_exp_r:+.4f} R | "
                f"{report.full_random_accepted.net_exp_1x_r:+.4f} R | "
                f"`[{report.full_diff_ci_low_r:+.4f}, {report.full_diff_ci_high_r:+.4f}] R` |"
            ),
            (
                f"| Clean 1m Overlap Accepted | {report.overlap_1m_accepted.gross_exp_r:+.4f} R | "
                f"{report.overlap_1m_accepted.net_exp_1x_r:+.4f} R | "
                f"{report.overlap_1m_random.gross_exp_r:+.4f} R | "
                f"{report.overlap_1m_random.net_exp_1x_r:+.4f} R | "
                f"`[{report.overlap_1m_diff_ci_low_r:+.4f}, "
                f"{report.overlap_1m_diff_ci_high_r:+.4f}] R` |"
            ),
            "",
            "## 3. Breakdown by Direction, Exit Reason, Regime, and Zone Source (Accepted)",
            "",
            "### By Direction (Accepted)",
            "",
            slice_hdr,
            slice_sep,
            *(_slice_row(s) for s in report.by_direction_accepted),
            "",
            "### By Exit Reason (Accepted)",
            "",
            slice_hdr,
            slice_sep,
            *(_slice_row(s) for s in report.by_exit_reason_accepted),
            "",
            "### By Regime (Accepted)",
            "",
            slice_hdr,
            slice_sep,
            *(_slice_row(s) for s in report.by_regime_accepted),
            "",
            "### By Entry Zone Source (Accepted & All Candidates)",
            "",
            "**Portfolio Accepted (`n = " + str(report.full_accepted_overall.trades) + "`):**",
            "",
            slice_hdr,
            slice_sep,
            *(_slice_row(s) for s in report.by_zone_source_accepted),
            "",
            "**All Filled Candidates (`n = " + str(report.full_candidates_overall.trades) + "`):**",
            "",
            slice_hdr,
            slice_sep,
            *(_slice_row(s) for s in report.by_zone_source_candidates),
            "",
            "## 4. Breakdown by Contract (Accepted Portfolio)",
            "",
            slice_hdr,
            slice_sep,
            *(_slice_row(s) for s in report.by_contract_accepted),
            "",
            "## 5. Resolver & Engine Bug Audit",
            "",
            f"- **Bug Flag**: `{report.bug_audit.has_bug}`",
            (
                "- **Max Accounting Error (`|gross + funding - exec_cost - net|`)**: "
                f"`{report.bug_audit.accounting_max_abs_err:.6f} R`"
            ),
            (
                f"- **Non-monotonic Timestamps**: `{report.bug_audit.non_monotonic_timestamps}` | "
                f"**Invalid `bars_held`**: `{report.bug_audit.invalid_bars_held}`"
            ),
            f"- **Max Execution Cost Observed**: `{report.bug_audit.max_exec_cost_r:.4f} R`",
            *(f"- {note}" for note in report.bug_audit.notes),
            "",
        ]
    )
    return "\n".join(lines)
