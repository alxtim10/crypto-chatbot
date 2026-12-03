"""Unit tests for PRD v1.7 Wave 3 tasks (T-21, T-22, T-23, T-24)."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from crypto_chatbot.analysis.backtest import BACKTEST_PROFILE, ParityTag
from crypto_chatbot.analysis.forward_proof import (
    ForwardLedgerEntry,
    evaluate_forward_proof,
    freeze_variant_params,
    load_frozen_params,
)
from crypto_chatbot.cli import main as cli_main
from crypto_chatbot.schemas.market import Timeframe


def test_t22_freeze_params_cli_and_forward_evaluator(tmp_path: Path) -> None:
    out_file = tmp_path / "frozen_params.json"
    rc = cli_main(["freeze-params", "v3", "--output", str(out_file)])
    assert rc == 0
    assert out_file.exists()

    loaded = load_frozen_params(out_file)
    assert loaded.variant == "v3"
    assert len(loaded.params_sha256) == 64

    frozen_at = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    frozen = freeze_variant_params("v3", frozen_at=frozen_at)

    # Mix of mismatched hash, pre-freeze, and insufficient valid entries -> NOT_MET
    mixed_entries = [
        ForwardLedgerEntry(
            setup_id="bad-hash",
            timeframe=Timeframe.H4,
            emitted_at=frozen_at + timedelta(days=2),
            settled_at=frozen_at + timedelta(days=3),
            net_r_1x=1.0,
            exec_cost_r=0.05,
            params_sha256="0" * 64,
        ),
        ForwardLedgerEntry(
            setup_id="pre-freeze",
            timeframe=Timeframe.H4,
            emitted_at=frozen_at - timedelta(days=1),
            settled_at=frozen_at + timedelta(days=1),
            net_r_1x=1.0,
            exec_cost_r=0.05,
            params_sha256=frozen.params_sha256,
        ),
        ForwardLedgerEntry(
            setup_id="valid-1",
            timeframe=Timeframe.H4,
            emitted_at=frozen_at + timedelta(days=5),
            settled_at=frozen_at + timedelta(days=6),
            net_r_1x=0.8,
            exec_cost_r=0.05,
            params_sha256=frozen.params_sha256,
        ),
    ]
    eval_not_met = evaluate_forward_proof(
        mixed_entries,
        frozen=frozen,
        timeframe=Timeframe.H4,
        bootstrap_resamples=200,
    )
    assert eval_not_met.status == "NOT_MET"
    assert eval_not_met.excluded_hash_mismatch == 1
    assert eval_not_met.excluded_before_freeze == 1
    assert eval_not_met.eligible_settled_filled == 1
    assert len(eval_not_met.reasons) >= 1

    # 110 positive entries spanning 70 days -> MET
    passing_entries = [
        ForwardLedgerEntry(
            setup_id=f"ok-{i}",
            timeframe=Timeframe.H4,
            emitted_at=frozen_at + timedelta(hours=12 * i + 1),
            settled_at=frozen_at + timedelta(hours=12 * i + 16),
            net_r_1x=0.35 + (0.05 if i % 2 == 0 else -0.05),
            exec_cost_r=0.05,
            params_sha256=frozen.params_sha256,
            forward_only_guards_fired=("l2_orderbook_imbalance_guard",) if i % 5 == 0 else (),
        )
        for i in range(130)
    ]
    eval_met = evaluate_forward_proof(
        passing_entries,
        frozen=frozen,
        timeframe=Timeframe.H4,
        bootstrap_resamples=300,
    )
    assert eval_met.status == "MET"
    assert eval_met.reasons == ()
    assert eval_met.with_forward_only_expectancy_r is not None
    assert eval_met.without_forward_only_expectancy_r is not None


# ---------------------------------------------------------------------------
# T-21: Parity Profile, Benchmark Report & Banned Claims Grep
# ---------------------------------------------------------------------------


def test_t21_parity_profile_and_banned_words_discipline() -> None:
    assert BACKTEST_PROFILE["ema200_gate"] is ParityTag.BACKTESTED
    assert BACKTEST_PROFILE["l2_orderbook_imbalance_guard"] is ParityTag.FORWARD_ONLY
    assert BACKTEST_PROFILE["dxy_macro_context"] is ParityTag.CONTEXT_ONLY

    repo_root = Path(__file__).resolve().parents[1]
    # No banned words in user templates
    banned_re = re.compile(r"\b(?:deployed\s+winner|verified|proof)\b", re.IGNORECASE)
    for rel_path in ("src/crypto_chatbot/bot/templates.py",):
        text = (repo_root / rel_path).read_text(encoding="utf-8")
        assert banned_re.search(text) is None, f"Banned claim word found in {rel_path}"
