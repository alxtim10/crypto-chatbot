"""Unit tests for retained PRD v1.7 Wave 5 task (T-25: MMR Leverage Ceiling)."""

from __future__ import annotations

from crypto_chatbot.analysis.setup import compute_leverage_ceiling


def test_t25_mmr_leverage_reduces_to_v16_at_zero_and_is_monotonic() -> None:
    """MMR=0 reproduces v1.6 exactly; MMR=0.01 yields leverage <= MMR=0."""
    for sl_pct in (0.01, 0.02, 0.035, 0.05, 0.10):
        for cost in (0.001, 0.003, 0.005):
            v16 = min(20, max(1, int(0.75 / (sl_pct + cost))))
            lev_0, assumed_0 = compute_leverage_ceiling(sl_pct, cost, maintenance_margin_rate=0.0)
            lev_1pct, assumed_1pct = compute_leverage_ceiling(
                sl_pct, cost, maintenance_margin_rate=0.01
            )
            lev_def, assumed_def = compute_leverage_ceiling(sl_pct, cost)
            assert lev_0 == v16
            assert assumed_0 is False
            assert assumed_1pct is False
            assert assumed_def is True
            assert lev_1pct <= lev_0
            assert lev_def == lev_1pct
