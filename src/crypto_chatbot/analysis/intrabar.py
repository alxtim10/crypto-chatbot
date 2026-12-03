"""1m intrabar fill/SL/TP resolver for 4h setups (N-05, PROJECT_PLAN §7.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from crypto_chatbot.schemas.analysis import SetupBias, TradeSetup
from crypto_chatbot.schemas.market import MarketCandle, Timeframe

INTRABAR_ASSUMED_FLAG = "INTRABAR_ASSUMED"
FOUR_HOUR_SECONDS = 4 * 3600
ONE_MINUTE_SECONDS = 60
EXPECTED_1M_BARS_PER_4H = FOUR_HOUR_SECONDS // ONE_MINUTE_SECONDS


@dataclass(frozen=True, slots=True)
class IntrabarOutcome:
    """Resolved simulation outcome for one READY 4h setup."""

    outcome: str
    fill_time: datetime | None = None
    exit_time: datetime | None = None
    gross_r: float = 0.0
    exit_bar_idx: int = 0
    bars_held: int = 0
    exit_price: float = 0.0
    fill_price: float = 0.0
    be_exit: bool = False
    cancel_reason: str | None = None
    remaining_history: tuple[tuple[datetime, float], ...] = ()
    tp_exit_fraction: float = 0.0
    intrabar_assumed: bool = False


def index_1m_candles_by_4h(
    candles_1m: Sequence[MarketCandle] | None,
    *,
    as_of: datetime | None = None,
) -> dict[datetime, tuple[MarketCandle, ...]]:
    """Group closed 1m candles into sorted UTC 4h buckets without repairing missing bars."""
    if not candles_1m:
        return {}
    cutoff = as_of.astimezone(UTC) if as_of is not None else None
    dedup_by_open: dict[datetime, MarketCandle] = {}
    for bar in candles_1m:
        if bar.timeframe is not Timeframe.M1 or not bar.is_closed:
            continue
        close_utc = bar.close_time.astimezone(UTC)
        avail_utc = bar.available_time.astimezone(UTC)
        if cutoff is not None and (close_utc > cutoff or avail_utc > cutoff):
            continue
        dedup_by_open[bar.open_time.astimezone(UTC)] = bar

    grouped: dict[datetime, list[MarketCandle]] = {}
    for open_ts in sorted(dedup_by_open):
        epoch_s = int(open_ts.timestamp())
        bucket_epoch = (epoch_s // FOUR_HOUR_SECONDS) * FOUR_HOUR_SECONDS
        bucket_open = datetime.fromtimestamp(bucket_epoch, tz=UTC)
        grouped.setdefault(bucket_open, []).append(dedup_by_open[open_ts])

    return {bucket: tuple(bars) for bucket, bars in grouped.items()}


def has_complete_1m_coverage(
    bar_4h: MarketCandle,
    bucket_1m: Sequence[MarketCandle],
    *,
    expected_bars: int = EXPECTED_1M_BARS_PER_4H,
) -> bool:
    """Return True iff `bucket_1m` spans the full 4h bar with zero missing minutes."""
    if bar_4h.timeframe is not Timeframe.H4:
        return False
    if len(bucket_1m) != expected_bars:
        return False
    bar_open = bar_4h.open_time.astimezone(UTC)
    bar_close = bar_4h.close_time.astimezone(UTC)
    step = timedelta(minutes=1)
    for idx, bar in enumerate(bucket_1m):
        if not bar.is_closed:
            return False
        if bar.open_time.astimezone(UTC) != bar_open + idx * step:
            return False
        if bar.close_time.astimezone(UTC) > bar_close:
            return False
    return True


def _effective_tick_size(setup: TradeSetup, explicit_tick_size: float | None) -> float:
    if explicit_tick_size is not None and explicit_tick_size > 0.0:
        return float(explicit_tick_size)
    ref = float(setup.entry_mid or setup.entry_high or setup.entry_low or 1.0)
    return max(1e-8, abs(ref) * 1e-6)


def resolve_setup_with_1m(
    setup: TradeSetup,
    future_4h_candles: Sequence[MarketCandle],
    *,
    bars_1m_by_4h: Mapping[datetime, Sequence[MarketCandle]],
    start_bar_index: int,
    max_hold_bars: int,
    entry_expiry_bars: int | None = 6,
    tick_size: float | None = None,
    expected_1m_bars_per_4h: int = EXPECTED_1M_BARS_PER_4H,
    is_boundary_fn: object | None = None,
) -> IntrabarOutcome | None:
    """Resolve pending fills, SL, TP1-3, BE, and time stops using closed 1m candles.

    Rules (PROJECT_PLAN §7.1 & §5):
    - Limit maker (entry, TP1-3): filled only when a 1m bar trades through the level by
      `>= tick_size` (`trade_through_1_tick`).
    - SL / time stop: first 1m bar touching `current_sl` (or gap at open -> `bar.open`).
    - Conservative same-1m-bar tie-breaks: SL before TP; fill before TP (TP blocked on
      exact fill 1m bar).
    - TP1 before fill -> `NO_FILL_TP1_FIRST`; unfilled after `entry_expiry_bars` ->
      `NO_FILL_EXPIRED`.
    - Breakeven SL (`current_sl = fill_price`) activates at the start of the NEXT 4h bar
      following the 4h bar in which TP1 was hit.
    - Missing/incomplete 1m bars on any encountered 4h bar -> falls back to conservative
      PRD §7.2 4h bar rules for that 4h bar and marks `intrabar_assumed=True`.
    """
    if (
        setup.entry_low is None
        or setup.entry_high is None
        or setup.entry_mid is None
        or setup.stop_loss is None
        or setup.tp1 is None
        or setup.tp2 is None
        or setup.tp3 is None
        or setup.rr_tp1 is None
        or setup.rr_tp2 is None
        or setup.rr_tp3 is None
    ):
        return None

    risk = abs(setup.entry_mid - setup.stop_loss)
    if risk <= 0.0 or not future_4h_candles:
        return None

    tick = _effective_tick_size(setup, tick_size)
    is_long = setup.bias is SetupBias.LONG
    entry_limit = setup.entry_high if is_long else setup.entry_low

    triggered = False
    fill_time: datetime | None = None
    fill_price = setup.entry_mid
    trigger_offset = 0
    current_sl = setup.stop_loss
    remaining = 1.0
    realized_r = 0.0
    tp_exited = 0.0
    hit_tp1 = False
    hit_tp2 = False
    tp1_hit_4h_offset: int | None = None
    intrabar_assumed = False
    remaining_history: list[tuple[datetime, float]] = []

    for offset, bar_4h in enumerate(future_4h_candles):
        bar_idx = start_bar_index + offset
        if not triggered and entry_expiry_bars is not None and offset >= entry_expiry_bars:
            return IntrabarOutcome(
                outcome="no_fill_expired",
                cancel_reason="NO_FILL_EXPIRED",
                intrabar_assumed=intrabar_assumed,
            )

        # Breakeven SL applies starting on the next 4h bar after TP1 (§5)
        if triggered and hit_tp1 and tp1_hit_4h_offset is not None and offset > tp1_hit_4h_offset:
            current_sl = fill_price

        bar_4h_open = bar_4h.open_time.astimezone(UTC)
        bucket_1m = bars_1m_by_4h.get(bar_4h_open, ())
        if has_complete_1m_coverage(bar_4h, bucket_1m, expected_bars=expected_1m_bars_per_4h):
            for m_bar in bucket_1m:
                just_triggered_1m = False
                if not triggered:
                    traded_through = (
                        (m_bar.low <= entry_limit - tick)
                        if is_long
                        else (m_bar.high >= entry_limit + tick)
                    )
                    tp1_touched = (m_bar.high >= setup.tp1) if is_long else (m_bar.low <= setup.tp1)
                    if tp1_touched and not traded_through:
                        return IntrabarOutcome(
                            outcome="no_fill_tp1_first",
                            cancel_reason="NO_FILL_TP1_FIRST",
                            intrabar_assumed=intrabar_assumed,
                        )
                    if not traded_through:
                        continue
                    triggered = True
                    just_triggered_1m = True
                    trigger_offset = offset
                    fill_time = m_bar.close_time.astimezone(UTC)
                    if is_long:
                        fill_price = entry_limit if m_bar.open >= entry_limit else m_bar.open
                    else:
                        fill_price = entry_limit if m_bar.open <= entry_limit else m_bar.open
                    remaining_history.append((fill_time, remaining))

                if fill_time is None:
                    continue

                # 1. Conservative SL first on 1m bar (gap-at-open if gapped through)
                gap_sl = (m_bar.open <= current_sl) if is_long else (m_bar.open >= current_sl)
                touched_sl = gap_sl or (
                    (m_bar.low <= current_sl) if is_long else (m_bar.high >= current_sl)
                )
                if touched_sl:
                    exit_px = m_bar.open if gap_sl else current_sl
                    ref_entry = (
                        setup.entry_mid
                        if (gap_sl and just_triggered_1m and not hit_tp1)
                        else fill_price
                    )
                    leg_r = (
                        (exit_px - ref_entry) / risk if is_long else (ref_entry - exit_px) / risk
                    )
                    realized_r += remaining * leg_r
                    bars_held = max(1, offset - trigger_offset + 1)
                    sl_outcome = "hit_tp2" if hit_tp2 else ("hit_tp1" if hit_tp1 else "hit_sl")
                    was_be_exit = hit_tp1 and (current_sl == fill_price)
                    return IntrabarOutcome(
                        outcome=sl_outcome,
                        fill_time=fill_time,
                        exit_time=m_bar.close_time.astimezone(UTC),
                        gross_r=realized_r,
                        exit_bar_idx=bar_idx,
                        bars_held=bars_held,
                        exit_price=exit_px,
                        fill_price=fill_price,
                        be_exit=was_be_exit,
                        remaining_history=tuple(remaining_history),
                        tp_exit_fraction=tp_exited,
                        intrabar_assumed=intrabar_assumed,
                    )

                if just_triggered_1m:
                    continue

                m_close = m_bar.close_time.astimezone(UTC)
                if not hit_tp1 and (
                    (m_bar.high >= setup.tp1 + tick) if is_long else (m_bar.low <= setup.tp1 - tick)
                ):
                    hit_tp1 = True
                    tp1_hit_4h_offset = offset
                    leg_tp1 = (
                        (setup.tp1 - fill_price) / risk
                        if is_long
                        else (fill_price - setup.tp1) / risk
                    )
                    realized_r += 0.40 * leg_tp1
                    remaining -= 0.40
                    tp_exited += 0.40
                    remaining_history.append((m_close, remaining))

                if not hit_tp2 and (
                    (m_bar.high >= setup.tp2 + tick) if is_long else (m_bar.low <= setup.tp2 - tick)
                ):
                    hit_tp2 = True
                    leg_tp2 = (
                        (setup.tp2 - fill_price) / risk
                        if is_long
                        else (fill_price - setup.tp2) / risk
                    )
                    realized_r += 0.40 * leg_tp2
                    remaining -= 0.40
                    tp_exited += 0.40
                    remaining_history.append((m_close, remaining))

                if (m_bar.high >= setup.tp3 + tick) if is_long else (m_bar.low <= setup.tp3 - tick):
                    leg_tp3 = (
                        (setup.tp3 - fill_price) / risk
                        if is_long
                        else (fill_price - setup.tp3) / risk
                    )
                    realized_r += remaining * leg_tp3
                    tp_exited += remaining
                    bars_held = max(1, offset - trigger_offset + 1)
                    return IntrabarOutcome(
                        outcome="hit_tp3",
                        fill_time=fill_time,
                        exit_time=m_close,
                        gross_r=realized_r,
                        exit_bar_idx=bar_idx,
                        bars_held=bars_held,
                        exit_price=setup.tp3,
                        fill_price=fill_price,
                        remaining_history=tuple(remaining_history),
                        tp_exit_fraction=min(1.0, tp_exited),
                        intrabar_assumed=intrabar_assumed,
                    )
        else:
            # Missing or incomplete 1m coverage on this 4h bar -> conservative 4h §7.2 fallback
            intrabar_assumed = True
            just_triggered_4h = False
            tp1_blocked_4h = False
            if not triggered:
                fill_touched = bar_4h.low <= setup.entry_high and bar_4h.high >= setup.entry_low
                tp1_touched = (bar_4h.high >= setup.tp1) if is_long else (bar_4h.low <= setup.tp1)
                if entry_expiry_bars is not None and tp1_touched and not fill_touched:
                    return IntrabarOutcome(
                        outcome="no_fill_tp1_first",
                        cancel_reason="NO_FILL_TP1_FIRST",
                        intrabar_assumed=True,
                    )
                if not fill_touched:
                    continue
                triggered = True
                just_triggered_4h = True
                trigger_offset = offset
                fill_time = bar_4h.close_time.astimezone(UTC)
                if entry_expiry_bars is not None and tp1_touched:
                    tp1_blocked_4h = True
                if is_long:
                    fill_price = (
                        setup.entry_high if bar_4h.open >= setup.entry_high else bar_4h.open
                    )
                elif bar_4h.open <= setup.entry_low:
                    fill_price = setup.entry_low
                else:
                    fill_price = bar_4h.open
                remaining_history.append((fill_time, remaining))

            if fill_time is None:
                continue

            gap_sl = (bar_4h.open <= current_sl) if is_long else (bar_4h.open >= current_sl)
            touched_sl = gap_sl or (
                (bar_4h.low <= current_sl) if is_long else (bar_4h.high >= current_sl)
            )
            if touched_sl:
                exit_px = bar_4h.open if gap_sl else current_sl
                ref_entry = (
                    setup.entry_mid
                    if (gap_sl and just_triggered_4h and not hit_tp1)
                    else fill_price
                )
                leg_r = (exit_px - ref_entry) / risk if is_long else (ref_entry - exit_px) / risk
                realized_r += remaining * leg_r
                bars_held = max(1, offset - trigger_offset + 1)
                sl_outcome = "hit_tp2" if hit_tp2 else ("hit_tp1" if hit_tp1 else "hit_sl")
                was_be_exit = hit_tp1 and (current_sl == fill_price)
                return IntrabarOutcome(
                    outcome=sl_outcome,
                    fill_time=fill_time,
                    exit_time=bar_4h.close_time.astimezone(UTC),
                    gross_r=realized_r,
                    exit_bar_idx=bar_idx,
                    bars_held=bars_held,
                    exit_price=exit_px,
                    fill_price=fill_price,
                    be_exit=was_be_exit,
                    remaining_history=tuple(remaining_history),
                    tp_exit_fraction=tp_exited,
                    intrabar_assumed=True,
                )

            bar_close = bar_4h.close_time.astimezone(UTC)
            if (
                not tp1_blocked_4h
                and not hit_tp1
                and ((bar_4h.high >= setup.tp1) if is_long else (bar_4h.low <= setup.tp1))
            ):
                hit_tp1 = True
                tp1_hit_4h_offset = offset
                leg_tp1 = (
                    (setup.tp1 - fill_price) / risk if is_long else (fill_price - setup.tp1) / risk
                )
                realized_r += 0.40 * leg_tp1
                remaining -= 0.40
                tp_exited += 0.40
                remaining_history.append((bar_close, remaining))

            if (
                not tp1_blocked_4h
                and not hit_tp2
                and ((bar_4h.high >= setup.tp2) if is_long else (bar_4h.low <= setup.tp2))
            ):
                hit_tp2 = True
                leg_tp2 = (
                    (setup.tp2 - fill_price) / risk if is_long else (fill_price - setup.tp2) / risk
                )
                realized_r += 0.40 * leg_tp2
                remaining -= 0.40
                tp_exited += 0.40
                remaining_history.append((bar_close, remaining))

            if not tp1_blocked_4h and (
                (bar_4h.high >= setup.tp3) if is_long else (bar_4h.low <= setup.tp3)
            ):
                leg_tp3 = (
                    (setup.tp3 - fill_price) / risk if is_long else (fill_price - setup.tp3) / risk
                )
                realized_r += remaining * leg_tp3
                tp_exited += remaining
                bars_held = max(1, offset - trigger_offset + 1)
                return IntrabarOutcome(
                    outcome="hit_tp3",
                    fill_time=fill_time,
                    exit_time=bar_close,
                    gross_r=realized_r,
                    exit_bar_idx=bar_idx,
                    bars_held=bars_held,
                    exit_price=setup.tp3,
                    fill_price=fill_price,
                    remaining_history=tuple(remaining_history),
                    tp_exit_fraction=min(1.0, tp_exited),
                    intrabar_assumed=True,
                )

        if not triggered or fill_time is None:
            continue

        if callable(is_boundary_fn) and is_boundary_fn(bar_4h):
            bars_held = max(1, offset - trigger_offset + 1)
            leg_flat = (
                (bar_4h.close - fill_price) / risk
                if is_long
                else (fill_price - bar_4h.close) / risk
            )
            realized_r += remaining * leg_flat
            return IntrabarOutcome(
                outcome="flat_boundary",
                fill_time=fill_time,
                exit_time=bar_4h.close_time.astimezone(UTC),
                gross_r=realized_r,
                exit_bar_idx=bar_idx,
                bars_held=bars_held,
                exit_price=bar_4h.close,
                fill_price=fill_price,
                remaining_history=tuple(remaining_history),
                tp_exit_fraction=tp_exited,
                intrabar_assumed=intrabar_assumed,
            )

        bars_held_now = offset - trigger_offset + 1
        if entry_expiry_bars is not None and bars_held_now >= max_hold_bars:
            leg_end = (
                (bar_4h.close - fill_price) / risk
                if is_long
                else (fill_price - bar_4h.close) / risk
            )
            realized_r += remaining * leg_end
            final_outcome = "hit_tp2" if hit_tp2 else ("hit_tp1" if hit_tp1 else "expired")
            return IntrabarOutcome(
                outcome=final_outcome,
                fill_time=fill_time,
                exit_time=bar_4h.close_time.astimezone(UTC),
                gross_r=realized_r,
                exit_bar_idx=bar_idx,
                bars_held=bars_held_now,
                exit_price=bar_4h.close,
                fill_price=fill_price,
                remaining_history=tuple(remaining_history),
                tp_exit_fraction=tp_exited,
                intrabar_assumed=intrabar_assumed,
            )

    if not triggered or fill_time is None:
        if entry_expiry_bars is not None:
            return IntrabarOutcome(
                outcome="no_fill_expired",
                cancel_reason="NO_FILL_EXPIRED",
                intrabar_assumed=intrabar_assumed,
            )
        return None

    last_candle = future_4h_candles[-1]
    last_bar_idx = start_bar_index + len(future_4h_candles) - 1
    bars_held = max(1, (len(future_4h_candles) - 1) - trigger_offset + 1)
    leg_end = (
        (last_candle.close - fill_price) / risk
        if is_long
        else (fill_price - last_candle.close) / risk
    )
    realized_r += remaining * leg_end
    final_outcome = "hit_tp2" if hit_tp2 else ("hit_tp1" if hit_tp1 else "expired")
    return IntrabarOutcome(
        outcome=final_outcome,
        fill_time=fill_time,
        exit_time=last_candle.close_time.astimezone(UTC),
        gross_r=realized_r,
        exit_bar_idx=last_bar_idx,
        bars_held=bars_held,
        exit_price=last_candle.close,
        fill_price=fill_price,
        remaining_history=tuple(remaining_history),
        tp_exit_fraction=tp_exited,
        intrabar_assumed=intrabar_assumed,
    )
