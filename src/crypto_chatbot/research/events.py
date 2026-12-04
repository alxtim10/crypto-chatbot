"""Locked R-01 intraday flow & microstructure event study framework (PROJECT_PLAN §8.3)."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from crypto_chatbot.analysis.bootstrap import stationary_block_bootstrap_ci
from crypto_chatbot.ml.trials import TrialRecord
from crypto_chatbot.schemas.market import MarketCandle, UtcDatetime

R01_SPEC_VERSION = "r01-spec-v1.0"
R01_MIN_RECORDING_DAYS = 90
R01_HORIZONS_MINUTES: tuple[int, ...] = (15, 60, 240)
R01_MIN_MOVE_BPS = 67.0
R01_DEFAULT_ROUND_TRIP_COST_BPS = 10.0  # Gate worst-case maker+taker+slippage


class R01EventDefinition(BaseModel):
    """Pre-registered causal event specification locked prior to opening WS archives."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    stream_source: str
    causal_window: str
    trigger_rule: str
    direction_rule: str
    parameters: dict[str, int | float | str]
    rationale: str


LOCKED_R01_EVENTS: tuple[R01EventDefinition, ...] = (
    R01EventDefinition(
        event_id="15m_swing_sweep",
        stream_source="candles_15m (derived from futures.trades / candlesticks_1m)",
        causal_window="Trailing 20 closed 15m bars with confirmed pivot k=2 (no lookahead)",
        trigger_rule=(
            "Low breaks below most recent confirmed 15m swing low and closes strictly back "
            "above it (+1); or High breaks above confirmed 15m swing high and closes strictly "
            "back below it (-1)."
        ),
        direction_rule="+1 (long reversal) on swept swing low; -1 (short reversal) on swept high",
        parameters={"pivot_k_15m": 2, "min_history_bars": 25, "cooldown_bars": 4},
        rationale="Liquidity sweep rejection at local 15m structure extremes.",
    ),
    R01EventDefinition(
        event_id="liquidation_spike_p95",
        stream_source="futures.public_liquidates (5m aggregated buckets)",
        causal_window="Trailing 288 closed 5m buckets (24h causal history, min 72 buckets)",
        trigger_rule=(
            "Bucket total liquidation notional exceeds strict causal 95th percentile (> p95) "
            "computed strictly on prior buckets [t-288 : t) with non-zero directional dominance."
        ),
        direction_rule=(
            "+1 (mean-reversion bounce) when forced SELL liquidations dominate (>60% short "
            "squeeze candidate on long liq); -1 when forced BUY liquidations dominate."
        ),
        parameters={
            "bucket_minutes": 5,
            "lookback_buckets": 288,
            "min_history_buckets": 72,
            "quantile": 0.95,
            "min_dominance_ratio": 0.60,
            "cooldown_minutes": 30,
        },
        rationale="Forced liquidation cascades can create short-lived liquidity vacuum reversals.",
    ),
    R01EventDefinition(
        event_id="extreme_book_imbalance",
        stream_source="futures.obu (20-level L2 orderbook snapshots)",
        causal_window="Point-in-time closed 1m snapshot with synced L2 book (quality_flag == '')",
        trigger_rule=(
            "Synced 20-level depth imbalance |(bid_depth_20 - ask_depth_20) / total| >= 0.70 "
            "and top-of-book spread <= 5.0 bps."
        ),
        direction_rule="+1 when bid-heavy (imbalance >= +0.70); -1 when ask-heavy (<= -0.70)",
        parameters={
            "obu_depth_levels": 20,
            "imbalance_abs_min": 0.70,
            "max_spread_bps": 5.0,
            "cooldown_minutes": 30,
        },
        rationale="Extreme top-20 orderbook skew tests short-horizon order-flow pressure.",
    ),
    R01EventDefinition(
        event_id="extreme_funding",
        stream_source="contract_stats / funding_applies (point-in-time available_time)",
        causal_window="Trailing 90 closed funding observations (min 30) or fixed abs threshold",
        trigger_rule=(
            "8h-normalized funding rate exceeds causal 95th/5th percentile AND "
            "|rate_per_8h| >= 0.0005 (5 bps/8h)."
        ),
        direction_rule=(
            "-1 (fade crowded longs) when funding >= +threshold; +1 (fade crowded shorts) "
            "when funding <= -threshold"
        ),
        parameters={
            "lookback_obs": 90,
            "min_history_obs": 30,
            "abs_rate_8h_min": 0.0005,
            "quantile_high": 0.95,
            "quantile_low": 0.05,
            "cooldown_minutes": 240,
        },
        rationale="Crowded perpetual positioning via extreme positive/negative funding.",
    ),
)


class R01Preregistration(BaseModel):
    """Canonical locked specification for R-01 prior to opening recorded WS archives."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec_version: str = R01_SPEC_VERSION
    min_recording_days: int = R01_MIN_RECORDING_DAYS
    horizons_minutes: tuple[int, ...] = R01_HORIZONS_MINUTES
    min_move_bps: float = R01_MIN_MOVE_BPS
    round_trip_cost_bps: float = R01_DEFAULT_ROUND_TRIP_COST_BPS
    bootstrap_resamples: int = 2000
    bootstrap_mean_block_length: float = 5.0
    bootstrap_seed: int = 42
    trial_family: str = "intraday"
    events: tuple[R01EventDefinition, ...] = LOCKED_R01_EVENTS
    reopen_criteria: tuple[str, ...] = (
        (
            "Continuous Gate WS recording >= 90 calendar days "
            "(trades, obu, public_liquidates, contract_stats)"
        ),
        (
            "Block-bootstrap 95% CI lower bound of net excess return after costs "
            "vs same-hour random timestamps > 0"
        ),
        (
            "Positive net excess return consistent across both chronological halves "
            "(H1 > 0 and H2 > 0)"
        ),
        "Mean absolute gross forward move magnitude >= 67.0 bps (MIN_SL_PCT_IMPLIED = 0.67%)",
        (
            "All (event, horizon) cells registered in Trial Registry family 'intraday' "
            "alongside scalp_v1-trial-001"
        ),
    )


def compute_r01_preregistration_sha256(spec: R01Preregistration) -> str:
    """Compute canonical deterministic SHA-256 lock digest for an R-01 preregistration."""
    encoded = json.dumps(
        spec.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def create_r01_locked_preregistration() -> tuple[R01Preregistration, str]:
    """Return canonical locked R-01 spec and its SHA-256 hash lock."""
    spec = R01Preregistration()
    return spec, compute_r01_preregistration_sha256(spec)


class EventObservation(BaseModel):
    """Single causal triggered R-01 event aligned to its exact UTC trigger timestamp."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    event_id: str
    event_time: UtcDatetime
    direction: Literal[1, -1]
    entry_price: float = Field(gt=0.0)


class R01EventStudyCell(BaseModel):
    """Evaluation outcome for one `(event_id, horizon_minutes)` cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    horizon_minutes: int = Field(gt=0)
    n_events: int = Field(ge=0)
    n_random: int = Field(ge=0)
    mean_gross_bps: float = 0.0
    mean_abs_move_bps: float = 0.0
    mean_net_bps: float = 0.0
    random_net_bps: float = 0.0
    excess_net_bps: float = 0.0
    excess_ci_low_bps: float = 0.0
    excess_ci_high_bps: float = 0.0
    h1_excess_net_bps: float = 0.0
    h2_excess_net_bps: float = 0.0
    consistent_both_halves: bool = False
    move_ge_67_bps: bool = False
    ci_beats_random: bool = False
    reopen_eligible: bool = False
    trial_id: str | None = None


class R01StudySummary(BaseModel):
    """Overall R-01 study decision across all locked `(event, horizon)` pairs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preregistration_sha256: str
    status: Literal["INSUFFICIENT_DATA", "COMPLETED_NO_EDGE", "COMPLETED_CANDIDATE_FOUND"]
    recorded_days: int = Field(ge=0)
    required_days: int = R01_MIN_RECORDING_DAYS
    cells: tuple[R01EventStudyCell, ...] = ()
    reopen_intraday_spec: bool = False
    note: str = ""


def check_r01_recording_eligibility(
    ws_dir: Path,
    *,
    required_days: int = R01_MIN_RECORDING_DAYS,
) -> tuple[bool, int, str | None, str | None]:
    """Count distinct UTC calendar dates with recorded WS Parquet streams under ``ws_dir``."""
    root = Path(ws_dir)
    if not root.is_dir():
        return False, 0, None, None
    dates: set[str] = set()
    for pf in root.rglob("*.parquet"):
        for part in pf.parts:
            if len(part) == 10 and part[4] == "-" and part[7] == "-":
                dates.add(part)
    if not dates:
        return False, 0, None, None
    ordered = sorted(dates)
    return len(ordered) >= required_days, len(ordered), ordered[0], ordered[-1]


def detect_swing_sweep_15m_events(
    candles_15m: Sequence[MarketCandle],
    *,
    symbol: str,
    pivot_k: int = 2,
    cooldown_bars: int = 4,
) -> list[EventObservation]:
    """Detect causal 15m swing sweep rejections using only closed bars & confirmed pivots."""
    closed = sorted((c for c in candles_15m if c.is_closed), key=lambda c: c.open_time)
    if len(closed) < (2 * pivot_k + 2):
        return []

    events: list[EventObservation] = []
    last_swing_high: float | None = None
    last_swing_low: float | None = None
    next_allowed_idx = 0

    for t in range(2 * pivot_k, len(closed)):
        # Confirm pivot at p = t - pivot_k using ONLY closed bars [p - k .. p + k] (<= t)
        p = t - pivot_k
        p_bar = closed[p]
        win = closed[p - pivot_k : p + pivot_k + 1]
        if all(p_bar.high >= w.high for w in win if w is not p_bar):
            last_swing_high = float(p_bar.high)
        if all(p_bar.low <= w.low for w in win if w is not p_bar):
            last_swing_low = float(p_bar.low)

        if t < next_allowed_idx:
            continue
        curr = closed[t]
        ev_time = curr.close_time.astimezone(UTC)
        if last_swing_low is not None and curr.low < last_swing_low < curr.close:
            events.append(
                EventObservation(
                    symbol=symbol,
                    event_id="15m_swing_sweep",
                    event_time=ev_time,
                    direction=1,
                    entry_price=float(curr.close),
                )
            )
            next_allowed_idx = t + cooldown_bars
        elif last_swing_high is not None and curr.high > last_swing_high > curr.close:
            events.append(
                EventObservation(
                    symbol=symbol,
                    event_id="15m_swing_sweep",
                    event_time=ev_time,
                    direction=-1,
                    entry_price=float(curr.close),
                )
            )
            next_allowed_idx = t + cooldown_bars
    return events


def detect_liquidation_spike_p95_events(
    buckets: Sequence[Mapping[str, Any]],
    *,
    symbol: str,
    lookback_buckets: int = 288,
    min_history_buckets: int = 72,
    quantile: float = 0.95,
    min_dominance_ratio: float = 0.60,
    cooldown_minutes: int = 30,
) -> list[EventObservation]:
    """Detect causal liquidation spikes (> trailing p95) without future percentile leakage."""
    ordered = sorted(buckets, key=lambda b: b["available_time"])
    events: list[EventObservation] = []
    last_event_time: datetime | None = None

    for idx, row in enumerate(ordered):
        if idx < min_history_buckets:
            continue
        ev_time = row["available_time"].astimezone(UTC)
        if last_event_time is not None and (ev_time - last_event_time) < timedelta(
            minutes=cooldown_minutes
        ):
            continue
        hist_start = max(0, idx - lookback_buckets)
        hist_totals = np.asarray(
            [float(ordered[j]["total_notional"]) for j in range(hist_start, idx)],
            dtype=np.float64,
        )
        thresh = float(np.quantile(hist_totals, quantile))
        curr_total = float(row["total_notional"])
        if curr_total <= 0.0 or curr_total <= thresh:
            continue
        long_liq = float(row.get("long_liq_notional", 0.0))
        short_liq = float(row.get("short_liq_notional", 0.0))
        denom = long_liq + short_liq
        if denom <= 0.0:
            continue
        long_share = long_liq / denom
        short_share = short_liq / denom
        px = float(row["price"])
        if px <= 0.0:
            continue
        if long_share >= min_dominance_ratio:
            events.append(
                EventObservation(
                    symbol=symbol,
                    event_id="liquidation_spike_p95",
                    event_time=ev_time,
                    direction=1,
                    entry_price=px,
                )
            )
            last_event_time = ev_time
        elif short_share >= min_dominance_ratio:
            events.append(
                EventObservation(
                    symbol=symbol,
                    event_id="liquidation_spike_p95",
                    event_time=ev_time,
                    direction=-1,
                    entry_price=px,
                )
            )
            last_event_time = ev_time
    return events


def detect_extreme_book_imbalance_events(
    obu_snapshots: Sequence[Mapping[str, Any]],
    *,
    symbol: str,
    imbalance_abs_min: float = 0.70,
    max_spread_bps: float = 5.0,
    cooldown_minutes: int = 30,
) -> list[EventObservation]:
    """Detect synced L2 20-level extreme orderbook imbalance events cleanly."""
    ordered = sorted(obu_snapshots, key=lambda r: r["available_time"])
    events: list[EventObservation] = []
    last_event_time: datetime | None = None

    for row in ordered:
        if row.get("quality_flag", "") != "":
            continue
        imb = float(row["imbalance_20"])
        spread_bps = float(row["spread_bps"])
        mid = float(row["mid_price"])
        if not (
            math.isfinite(imb) and math.isfinite(spread_bps) and math.isfinite(mid) and mid > 0
        ):
            continue
        if spread_bps > max_spread_bps or abs(imb) < imbalance_abs_min:
            continue
        ev_time = row["available_time"].astimezone(UTC)
        if last_event_time is not None and (ev_time - last_event_time) < timedelta(
            minutes=cooldown_minutes
        ):
            continue
        direction: Literal[1, -1] = 1 if imb >= imbalance_abs_min else -1
        events.append(
            EventObservation(
                symbol=symbol,
                event_id="extreme_book_imbalance",
                event_time=ev_time,
                direction=direction,
                entry_price=mid,
            )
        )
        last_event_time = ev_time
    return events


def detect_extreme_funding_events(
    funding_rows: Sequence[Mapping[str, Any]],
    *,
    symbol: str,
    lookback_obs: int = 90,
    min_history_obs: int = 30,
    abs_rate_8h_min: float = 0.0005,
    cooldown_minutes: int = 240,
) -> list[EventObservation]:
    """Detect extreme crowded-funding events using strict causal prior quantiles."""
    ordered = sorted(funding_rows, key=lambda r: r["available_time"])
    events: list[EventObservation] = []
    last_event_time: datetime | None = None

    for idx, row in enumerate(ordered):
        if idx < min_history_obs:
            continue
        ev_time = row["available_time"].astimezone(UTC)
        if last_event_time is not None and (ev_time - last_event_time) < timedelta(
            minutes=cooldown_minutes
        ):
            continue
        hist_start = max(0, idx - lookback_obs)
        hist = np.asarray(
            [float(ordered[j]["rate_per_8h"]) for j in range(hist_start, idx)],
            dtype=np.float64,
        )
        q95 = float(np.quantile(hist, 0.95))
        q05 = float(np.quantile(hist, 0.05))
        rate = float(row["rate_per_8h"])
        px = float(row["mark_price"])
        if px <= 0.0 or not math.isfinite(rate):
            continue
        if rate >= max(abs_rate_8h_min, q95):
            events.append(
                EventObservation(
                    symbol=symbol,
                    event_id="extreme_funding",
                    event_time=ev_time,
                    direction=-1,
                    entry_price=px,
                )
            )
            last_event_time = ev_time
        elif rate <= min(-abs_rate_8h_min, q05):
            events.append(
                EventObservation(
                    symbol=symbol,
                    event_id="extreme_funding",
                    event_time=ev_time,
                    direction=1,
                    entry_price=px,
                )
            )
            last_event_time = ev_time
    return events


def sample_same_hour_timestamps(
    events: Sequence[EventObservation],
    eligible_prices_by_time: Mapping[datetime, float],
    *,
    seed: int = 42,
) -> list[EventObservation]:
    """Sample same-UTC-hour random timestamps with matching event directions."""
    if not events or not eligible_prices_by_time:
        return []
    rng = np.random.default_rng(seed)
    by_hour: dict[int, list[datetime]] = defaultdict(list)
    for ts in sorted(eligible_prices_by_time):
        by_hour[ts.astimezone(UTC).hour].append(ts.astimezone(UTC))

    random_obs: list[EventObservation] = []
    for ev in events:
        hour_pool = by_hour.get(ev.event_time.astimezone(UTC).hour, ())
        if not hour_pool:
            continue
        pick = hour_pool[int(rng.integers(0, len(hour_pool)))]
        px = eligible_prices_by_time[pick]
        if px <= 0.0:
            continue
        random_obs.append(
            EventObservation(
                symbol=ev.symbol,
                event_id=f"{ev.event_id}_random",
                event_time=pick,
                direction=ev.direction,
                entry_price=px,
            )
        )
    return random_obs


def _forward_return_bps(
    ev: EventObservation,
    horizon_minutes: int,
    price_lookup: Mapping[datetime, float],
) -> tuple[float, float] | None:
    target_ts = ev.event_time.astimezone(UTC) + timedelta(minutes=horizon_minutes)
    exit_px = price_lookup.get(target_ts)
    if exit_px is None or exit_px <= 0.0 or ev.entry_price <= 0.0:
        return None
    raw_bps = ((exit_px - ev.entry_price) / ev.entry_price) * 10_000.0
    signed_gross = float(ev.direction) * raw_bps
    return signed_gross, abs(raw_bps)


def evaluate_r01_event_horizon(
    *,
    event_id: str,
    horizon_minutes: int,
    events: Sequence[EventObservation],
    random_events: Sequence[EventObservation],
    price_lookup: Mapping[datetime, float],
    spec: R01Preregistration,
    prereg_sha256: str,
) -> tuple[R01EventStudyCell, TrialRecord]:
    """Evaluate one `(event_id, horizon)` cell against §8.3 criteria and build TrialRecord."""
    ev_pairs: list[tuple[datetime, float, float]] = []
    for ev in sorted(events, key=lambda e: e.event_time):
        res = _forward_return_bps(ev, horizon_minutes, price_lookup)
        if res is not None:
            ev_pairs.append((ev.event_time, res[0], res[1]))

    rand_nets: list[float] = []
    for rev in sorted(random_events, key=lambda e: e.event_time):
        res = _forward_return_bps(rev, horizon_minutes, price_lookup)
        if res is not None:
            rand_nets.append(res[0] - spec.round_trip_cost_bps)

    if len(ev_pairs) < 4:
        cell = R01EventStudyCell(
            event_id=event_id,
            horizon_minutes=horizon_minutes,
            n_events=len(ev_pairs),
            n_random=len(rand_nets),
        )
        trial = TrialRecord.create(
            family=spec.trial_family,
            variant_params={
                "spec_version": spec.spec_version,
                "preregistration_sha256": prereg_sha256,
                "event_id": event_id,
                "horizon_minutes": horizon_minutes,
            },
            data_window="r01_insufficient",
            symbols=tuple(sorted({e.symbol for e in events})) or ("BTC/USDT:USDT",),
            timeframe=f"{horizon_minutes}m",
            obs_frequency="per_event",
            sr_per_obs=None,
            n_obs=len(ev_pairs),
            status="insufficient_data",
        )
        return cell.model_copy(update={"trial_id": trial.trial_id}), trial

    gross_arr = np.asarray([p[1] for p in ev_pairs], dtype=np.float64)
    abs_arr = np.asarray([p[2] for p in ev_pairs], dtype=np.float64)
    net_arr = gross_arr - spec.round_trip_cost_bps

    rand_mean = float(np.mean(rand_nets)) if rand_nets else 0.0
    excess_series = (net_arr - rand_mean).tolist()
    ci_lo, ci_hi, _ = stationary_block_bootstrap_ci(
        excess_series,
        resamples=spec.bootstrap_resamples,
        mean_block_length=spec.bootstrap_mean_block_length,
        seed=spec.bootstrap_seed,
    )

    mid = len(excess_series) // 2
    h1_mean = float(np.mean(excess_series[:mid])) if mid > 0 else 0.0
    h2_mean = float(np.mean(excess_series[mid:])) if len(excess_series) > mid else 0.0
    consistent = h1_mean > 0.0 and h2_mean > 0.0
    move_ok = float(np.mean(abs_arr)) >= spec.min_move_bps
    ci_ok = ci_lo > 0.0
    eligible = ci_ok and consistent and move_ok

    sd = float(np.std(net_arr, ddof=1)) if len(net_arr) >= 2 else 0.0
    sr_obs = float(np.mean(net_arr) / sd) if sd > 1e-12 else 0.0
    symbols = tuple(sorted({e.symbol for e in events})) or ("BTC/USDT:USDT",)
    data_win = f"{ev_pairs[0][0].strftime('%Y-%m-%d')}..{ev_pairs[-1][0].strftime('%Y-%m-%d')}"
    trial = TrialRecord.create(
        family=spec.trial_family,
        variant_params={
            "spec_version": spec.spec_version,
            "preregistration_sha256": prereg_sha256,
            "event_id": event_id,
            "horizon_minutes": horizon_minutes,
        },
        data_window=data_win,
        symbols=symbols,
        timeframe=f"{horizon_minutes}m",
        obs_frequency="per_event",
        sr_per_obs=sr_obs,
        n_obs=len(net_arr),
        status="r01_candidate" if eligible else "rejected",
    )
    cell = R01EventStudyCell(
        event_id=event_id,
        horizon_minutes=horizon_minutes,
        n_events=len(ev_pairs),
        n_random=len(rand_nets),
        mean_gross_bps=round(float(np.mean(gross_arr)), 2),
        mean_abs_move_bps=round(float(np.mean(abs_arr)), 2),
        mean_net_bps=round(float(np.mean(net_arr)), 2),
        random_net_bps=round(rand_mean, 2),
        excess_net_bps=round(float(np.mean(excess_series)), 2),
        excess_ci_low_bps=round(ci_lo, 2),
        excess_ci_high_bps=round(ci_hi, 2),
        h1_excess_net_bps=round(h1_mean, 2),
        h2_excess_net_bps=round(h2_mean, 2),
        consistent_both_halves=consistent,
        move_ge_67_bps=move_ok,
        ci_beats_random=ci_ok,
        reopen_eligible=eligible,
        trial_id=trial.trial_id,
    )
    return cell, trial


def run_r01_event_study(
    *,
    recorded_days: int,
    events_by_id: Mapping[str, Sequence[EventObservation]],
    price_lookup: Mapping[datetime, float],
    spec: R01Preregistration | None = None,
) -> tuple[R01StudySummary, tuple[TrialRecord, ...]]:
    """Run full pre-registered R-01 study only when `recorded_days >= 90`."""
    locked_spec, sha = (
        (spec, compute_r01_preregistration_sha256(spec))
        if spec is not None
        else create_r01_locked_preregistration()
    )
    if recorded_days < locked_spec.min_recording_days:
        return (
            R01StudySummary(
                preregistration_sha256=sha,
                status="INSUFFICIENT_DATA",
                recorded_days=recorded_days,
                required_days=locked_spec.min_recording_days,
                cells=(),
                reopen_intraday_spec=False,
                note=(
                    f"INSUFFICIENT_DATA: recorded_days={recorded_days} < "
                    f"required={locked_spec.min_recording_days} (§8.3)."
                ),
            ),
            (),
        )

    cells: list[R01EventStudyCell] = []
    trials: list[TrialRecord] = []
    for ev_def in locked_spec.events:
        ev_list = list(events_by_id.get(ev_def.event_id, ()))
        rand_list = sample_same_hour_timestamps(
            ev_list,
            price_lookup,
            seed=locked_spec.bootstrap_seed,
        )
        for horizon in locked_spec.horizons_minutes:
            cell, trial = evaluate_r01_event_horizon(
                event_id=ev_def.event_id,
                horizon_minutes=horizon,
                events=ev_list,
                random_events=rand_list,
                price_lookup=price_lookup,
                spec=locked_spec,
                prereg_sha256=sha,
            )
            cells.append(cell)
            trials.append(trial)

    any_eligible = any(c.reopen_eligible for c in cells)
    return (
        R01StudySummary(
            preregistration_sha256=sha,
            status="COMPLETED_CANDIDATE_FOUND" if any_eligible else "COMPLETED_NO_EDGE",
            recorded_days=recorded_days,
            required_days=locked_spec.min_recording_days,
            cells=tuple(cells),
            reopen_intraday_spec=any_eligible,
            note=(
                "Candidate event/horizon passed all §8.3 gates; intraday spec eligible for design."
                if any_eligible
                else "No locked (event, horizon) cleared all §8.3 gates; intraday stays closed."
            ),
        ),
        tuple(trials),
    )


def render_r01_preregistration_markdown() -> str:
    """Render hash-locked Markdown preregistration specification for R-01."""
    spec, sha = create_r01_locked_preregistration()
    lines = [
        "# R-01 Pre-Registration: Intraday Flow & Microstructure Event Study",
        "",
        "> **Pre-Registration Lock**: Events, parameters, horizons, cost assumptions, and "
        "promotion criteria in this document are locked **before** opening recorded 90-day WS "
        "data (`PROJECT_PLAN.md` §8.3).",
        "",
        f"- **Spec Version**: `{spec.spec_version}`",
        f"- **Preregistration SHA-256 Lock**: `{sha}`",
        f"- **Minimum Continuous WS Recording**: `{spec.min_recording_days}` calendar days "
        "(`trades`, `obu` 20-level, `book_ticker`, `public_liquidates`, `contract_stats`)",
        f"- **Locked Horizons**: `{list(spec.horizons_minutes)}` minutes (`15m`, `60m`, `240m`)",
        (
            f"- **Minimum Forward Move Magnitude**: `>= {spec.min_move_bps:.1f} bps` "
            "(`0.67%` Gate cost gate)"
        ),
        f"- **Assumed Round-Trip Cost**: `{spec.round_trip_cost_bps:.1f} bps`",
        (
            f"- **Trial Registry Family**: `{spec.trial_family}` "
            "(counts alongside `scalp_v1-trial-001`; "
            "every `(event, horizon)` = 12 registered cells)"
        ),
        "",
        "## Locked Events & Causal Rules (4 Events x 3 Horizons = 12 Pre-Registered Tests)",
        "",
        (
            "| Event ID | Stream Source | Causal Window | Trigger Rule | Direction | "
            "Locked Parameters |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for ev in spec.events:
        params_txt = ", ".join(f"`{k}={v}`" for k, v in ev.parameters.items())
        lines.append(
            f"| `{ev.event_id}` | {ev.stream_source} | {ev.causal_window} | "
            f"{ev.trigger_rule} | {ev.direction_rule} | {params_txt} |"
        )

    lines.extend(
        [
            "",
            "## Reopening Criteria (All Must Pass Before Designing Any Intraday Strategy)",
            "",
            *(f"{idx}. {crit}." for idx, crit in enumerate(spec.reopen_criteria, start=1)),
            "",
            "If zero `(event, horizon)` pairs pass all criteria, intraday research is closed "
            "without further parameter searching.",
            "",
        ]
    )
    return "\n".join(lines)
