"""Unit tests for Wave 4 Gate 1 evaluator, portfolio risk limits, and CLI (T-12, T-21)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from crypto_chatbot.analysis.gate1 import (
    PortfolioTrade,
    SymbolReplaySummary,
    apply_portfolio_risk_limits,
    evaluate_gate1_criteria,
    render_gate1_markdown_report,
)
from crypto_chatbot.cli import main as cli_main
from crypto_chatbot.ml.trials import TrialRecord
from crypto_chatbot.schemas.analysis import Regime, SetupBias

START = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
END = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)


def _make_trade(
    idx: int,
    *,
    symbol: str,
    net_r: float,
    start_dt: datetime = START,
    exec_cost_r: float = 0.04,
) -> PortfolioTrade:
    sig = start_dt + timedelta(hours=32 * idx)
    fill = sig + timedelta(hours=4)
    ex = sig + timedelta(hours=20)
    gross_r = net_r + exec_cost_r
    return PortfolioTrade(
        symbol=symbol,
        signal_time=sig,
        fill_time=fill,
        exit_time=ex,
        bias=SetupBias.LONG,
        regime=Regime.TRENDING_UP,
        outcome="hit_tp2" if net_r > 0 else "hit_sl",
        gross_r=gross_r,
        net_r=net_r,
        exec_cost_r=exec_cost_r,
        funding_r=0.0,
        funding_assumed=False,
        be_exit=False,
        intrabar_assumed=False,
        bars_held=4,
        sl_dist_pct=2.0,
    )


def _synthetic_passing_inputs() -> tuple[
    list[PortfolioTrade], list[PortfolioTrade], list[TrialRecord]
]:
    symbols = ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT")
    split_dt = START + 0.75 * (END - START)
    dev_step_hours = max(24, int(((split_dt - START).total_seconds() / 3600.0) / 170.0))
    hold_step_hours = max(24, int(((END - split_dt).total_seconds() / 3600.0) / 70.0))

    v3_trades: list[PortfolioTrade] = []
    rand_trades: list[PortfolioTrade] = []
    for i in range(160):
        sym = symbols[i % len(symbols)]
        net = 0.65 if (i % 5 != 0) else -0.45
        t_start = START + timedelta(hours=dev_step_hours * i)
        v3_trades.append(_make_trade(0, symbol=sym, net_r=net, start_dt=t_start))
        rand_trades.append(
            _make_trade(0, symbol=sym, net_r=-0.05 if i % 2 == 0 else -0.02, start_dt=t_start)
        )

    for j in range(60):
        sym = symbols[j % len(symbols)]
        t_start = split_dt + timedelta(hours=12 + hold_step_hours * j)
        v3_trades.append(_make_trade(0, symbol=sym, net_r=0.40, start_dt=t_start))
        rand_trades.append(_make_trade(0, symbol=sym, net_r=-0.04, start_dt=t_start))

    prior_trials = [
        TrialRecord.create(
            trial_id=f"hist-{k}",
            family="setup_backtest_v17",
            variant_params={"k": k},
            data_window="2024..2026",
            symbols=symbols,
            timeframe="4h",
            obs_frequency="per_trade",
            sr_per_obs=val,
            n_obs=100,
        )
        for k, val in enumerate((0.03, -0.25))
    ]
    return v3_trades, rand_trades, prior_trials


def test_apply_portfolio_risk_limits_enforces_concurrency_and_daily_stop() -> None:
    base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    # 4 overlapping losing trades (-1.5R each -> after 3 settle on day 1, sum=-4.5R <= -4.0R stop)
    early_losses = [
        PortfolioTrade(
            symbol=f"SYM{i}/USDT:USDT",
            signal_time=base,
            fill_time=base + timedelta(minutes=i),
            exit_time=base + timedelta(hours=4),
            bias=SetupBias.LONG,
            regime=Regime.TRENDING_UP,
            outcome="hit_sl",
            gross_r=-1.46,
            net_r=-1.5,
            exec_cost_r=0.04,
            bars_held=1,
            sl_dist_pct=2.0,
        )
        for i in range(4)
    ]
    # 5th trade enters later the same UTC day after those 3 settled -> blocked by -4.0R daily stop!
    same_day_later = PortfolioTrade(
        symbol="ADA/USDT:USDT",
        signal_time=base + timedelta(hours=8),
        fill_time=base + timedelta(hours=10),
        exit_time=base + timedelta(hours=14),
        bias=SetupBias.LONG,
        regime=Regime.TRENDING_UP,
        outcome="hit_tp2",
        gross_r=1.5,
        net_r=1.46,
        exec_cost_r=0.04,
        bars_held=1,
        sl_dist_pct=2.0,
    )
    accepted, skip_conc, skip_stop = apply_portfolio_risk_limits(
        [*early_losses, same_day_later],
        max_concurrent=3,
        daily_loss_stop_r=-4.0,
    )
    assert len(accepted) == 3
    assert skip_conc == 1
    assert skip_stop == 1


def test_gate1_all_pass_and_single_failure_gates_and_no_banned_words() -> None:
    v3_trades, rand_trades, prior_trials = _synthetic_passing_inputs()
    symbols = ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT")
    rep_pass = evaluate_gate1_criteria(
        portfolio_trades=v3_trades,
        random_trades=rand_trades,
        universe=symbols,
        eval_start=START,
        eval_end=END,
        total_eval_bars=12_000,
        candidate_trades_count=len(v3_trades),
        skipped_max_concurrent=0,
        skipped_daily_stop=0,
        per_symbol_summaries=tuple(
            SymbolReplaySummary(
                symbol=s,
                segments=1,
                bars_total=3600,
                eval_bars=3000,
                skipped_gap_bars=0,
                ready_signals=120,
                no_fill_tp1_first=10,
                no_fill_expired=5,
                candidate_trades=55,
                accepted_trades=55,
                net_r=20.0,
                expectancy_r=0.36,
                intrabar_assumed_trades=0,
                funding_assumed_trades=0,
            )
            for s in symbols
        ),
        prior_trials=prior_trials,
        trial_id="v3-gate-pass-test",
        bootstrap_resamples=300,
    )
    assert rep_pass.approved_for_paper is True
    assert rep_pass.decision == "APPROVED_FOR_PAPER"
    assert all(c.passed for c in rep_pass.criteria)

    md = render_gate1_markdown_report(rep_pass)
    assert "APPROVED_FOR_PAPER" in md
    for banned in ("proof", "verified", "winner"):
        assert banned not in md.lower()

    # Single-contract concentration >= 40% fails G1-10
    concentrated = [
        t.model_copy(update={"symbol": "BTC/USDT:USDT"}) if idx % 4 != 3 else t
        for idx, t in enumerate(v3_trades)
    ]
    rep_conc = evaluate_gate1_criteria(
        portfolio_trades=concentrated,
        random_trades=rand_trades,
        universe=symbols,
        eval_start=START,
        eval_end=END,
        total_eval_bars=12_000,
        candidate_trades_count=len(concentrated),
        skipped_max_concurrent=0,
        skipped_daily_stop=0,
        per_symbol_summaries=(),
        prior_trials=prior_trials,
        trial_id="v3-gate-conc-fail",
        bootstrap_resamples=300,
    )
    assert rep_conc.approved_for_paper is False
    g10 = {c.criterion_id: c for c in rep_conc.criteria}["G1-10"]
    assert g10.passed is False

    # Insufficient holdout trades (< 30) fails G1-8
    split_dt = START + 0.75 * (END - START)
    low_holdout = [t for t in v3_trades if t.signal_time < split_dt][:160] + [
        t for t in v3_trades if t.signal_time >= split_dt
    ][:10]
    rep_hold = evaluate_gate1_criteria(
        portfolio_trades=low_holdout,
        random_trades=rand_trades,
        universe=symbols,
        eval_start=START,
        eval_end=END,
        total_eval_bars=12_000,
        candidate_trades_count=len(low_holdout),
        skipped_max_concurrent=0,
        skipped_daily_stop=0,
        per_symbol_summaries=(),
        prior_trials=prior_trials,
        trial_id="v3-gate-holdout-fail",
        bootstrap_resamples=300,
    )
    assert rep_hold.approved_for_paper is False
    g8 = {c.criterion_id: c for c in rep_hold.criteria}["G1-8"]
    assert g8.passed is False


def test_cli_benchmark_v3_gate_requires_frozen_params(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_frozen = tmp_path / "missing_frozen.json"
    rc = cli_main(
        [
            "benchmark-v3-gate",
            "--frozen-params",
            str(missing_frozen),
            "--trials-file",
            str(tmp_path / "trials.jsonl"),
        ]
    )
    assert rc == 2
    assert "freeze-params v3" in capsys.readouterr().err
