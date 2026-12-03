"""Unit tests for N-08 Trial Registry `SR_UNKNOWN` handling in DSR and JSONL import."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from crypto_chatbot.ml.statistics import deflated_sharpe_ratio
from crypto_chatbot.ml.trials import (
    SR_UNKNOWN_FLAG,
    JsonlTrialRegistry,
    TrialRecord,
    import_trials_jsonl,
    prepare_dsr_trial_inputs,
)


def test_sr_unknown_trial_counted_in_m_but_excluded_from_sigma_trials() -> None:
    t0 = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)
    t_unknown = TrialRecord.create(
        trial_id="scalp_v1-trial-001",
        family="intraday",
        variant_params={"strategy": "scalp_v1"},
        data_window="2025-12..2026-10",
        symbols=("BTC/USDT:USDT",),
        timeframe="5m",
        obs_frequency="per_trade",
        sr_per_obs=None,
        n_obs=None,
        status="rejected",
        created_at=t0,
        git_sha="e67b701",
    )
    assert t_unknown.sr_per_obs is None
    assert t_unknown.n_obs is None
    assert SR_UNKNOWN_FLAG in t_unknown.flags
    assert t_unknown.has_unknown_sr is True

    t_known_1 = TrialRecord.create(
        trial_id="intraday-trial-002",
        family="intraday",
        variant_params={"event": "liq_spike", "horizon_m": 60},
        data_window="2026-01..2026-10",
        symbols=("BTC/USDT:USDT",),
        timeframe="5m",
        obs_frequency="per_trade",
        sr_per_obs=0.04,
        n_obs=120,
        created_at=t0,
    )
    t_known_2 = TrialRecord.create(
        trial_id="intraday-trial-003",
        family="intraday",
        variant_params={"event": "book_imbalance", "horizon_m": 60},
        data_window="2026-01..2026-10",
        symbols=("BTC/USDT:USDT",),
        timeframe="5m",
        obs_frequency="per_trade",
        sr_per_obs=0.14,
        n_obs=120,
        created_at=t0,
    )

    m_total, known_sharpes = prepare_dsr_trial_inputs(
        [t_unknown, t_known_1, t_known_2],
        obs_frequency="per_trade",
    )
    assert m_total == 3
    assert known_sharpes == (0.04, 0.14)

    rng = np.random.default_rng(42)
    returns = rng.normal(loc=0.05, scale=1.0, size=200)

    # DSR with M=3 (including SR_UNKNOWN) and sigma_trials from the 2 known SRs only
    dsr_with_unknown = deflated_sharpe_ratio(
        returns,
        trials=m_total,
        trial_sharpes=[None, 0.04, 0.14],
        obs_frequency="per_trade",
        trial_frequencies=["per_trade", "per_trade", "per_trade"],
    )
    dsr_explicit_known = deflated_sharpe_ratio(
        returns,
        trials=3,
        trial_sharpes=[0.04, 0.14],
        obs_frequency="per_trade",
    )
    dsr_m2 = deflated_sharpe_ratio(
        returns,
        trials=2,
        trial_sharpes=[0.04, 0.14],
        obs_frequency="per_trade",
    )
    assert dsr_with_unknown.deflated_sharpe_ratio == pytest.approx(
        dsr_explicit_known.deflated_sharpe_ratio, abs=1e-12
    )
    assert dsr_with_unknown.expected_max_sharpe_under_null > dsr_m2.expected_max_sharpe_under_null
    assert dsr_with_unknown.deflated_sharpe_ratio < dsr_m2.deflated_sharpe_ratio


def test_sr_unknown_with_fewer_than_two_known_sharpes_raises() -> None:
    rng = np.random.default_rng(7)
    returns = rng.normal(loc=0.05, scale=1.0, size=100)
    with pytest.raises(ValueError, match="at least 2 finite non-null"):
        deflated_sharpe_ratio(
            returns,
            trials=2,
            trial_sharpes=[None, 0.10],
            obs_frequency="per_trade",
        )


def test_import_committed_trials_v2_jsonl(tmp_path: Path) -> None:
    src_jsonl = Path(__file__).resolve().parents[2] / "docs" / "research" / "trials-v2.jsonl"
    assert src_jsonl.is_file()
    reg = JsonlTrialRegistry(tmp_path / "imported.jsonl")
    n = import_trials_jsonl(src_jsonl, reg)
    assert n >= 4

    v17_trials = reg.list_trials(family="setup_backtest_v17")
    v17_ids = {t.trial_id for t in v17_trials}
    assert {"trl-acf21a07801d43af", "trl-1e7e53d8d9c04b12", "trl-7fd3afbfb4f443ff"} <= v17_ids

    intraday_trials = reg.list_trials(family="intraday")
    assert len(intraday_trials) >= 1
    scalp = next(t for t in intraday_trials if t.trial_id == "scalp_v1-trial-001")
    assert scalp.status == "rejected"
    assert scalp.sr_per_obs is None
    assert scalp.n_obs is None
    assert SR_UNKNOWN_FLAG in scalp.flags
