# R-01 Pre-Registration: Intraday Flow & Microstructure Event Study

> **Pre-Registration Lock**: Events, parameters, horizons, cost assumptions, and promotion criteria in this document are locked **before** opening recorded 90-day WS data (`PROJECT_PLAN.md` §8.3).

- **Spec Version**: `r01-spec-v1.0`
- **Preregistration SHA-256 Lock**: `fafadb0a5ae64b4b9164130511834e6fc517b7bc0e6a7413b418118c89eb5971`
- **Minimum Continuous WS Recording**: `90` calendar days (`trades`, `obu` 20-level, `book_ticker`, `public_liquidates`, `contract_stats`)
- **Locked Horizons**: `[15, 60, 240]` minutes (`15m`, `60m`, `240m`)
- **Minimum Forward Move Magnitude**: `>= 67.0 bps` (`0.67%` Gate cost gate)
- **Assumed Round-Trip Cost**: `10.0 bps`
- **Trial Registry Family**: `intraday` (counts alongside `scalp_v1-trial-001`; every `(event, horizon)` = 12 registered cells)

## Locked Events & Causal Rules (4 Events x 3 Horizons = 12 Pre-Registered Tests)

| Event ID | Stream Source | Causal Window | Trigger Rule | Direction | Locked Parameters |
|---|---|---|---|---|---|
| `15m_swing_sweep` | candles_15m (derived from futures.trades / candlesticks_1m) | Trailing 20 closed 15m bars with confirmed pivot k=2 (no lookahead) | Low breaks below most recent confirmed 15m swing low and closes strictly back above it (+1); or High breaks above confirmed 15m swing high and closes strictly back below it (-1). | +1 (long reversal) on swept swing low; -1 (short reversal) on swept high | `pivot_k_15m=2`, `min_history_bars=25`, `cooldown_bars=4` |
| `liquidation_spike_p95` | futures.public_liquidates (5m aggregated buckets) | Trailing 288 closed 5m buckets (24h causal history, min 72 buckets) | Bucket total liquidation notional exceeds strict causal 95th percentile (> p95) computed strictly on prior buckets [t-288 : t) with non-zero directional dominance. | +1 (mean-reversion bounce) when forced SELL liquidations dominate (>60% short squeeze candidate on long liq); -1 when forced BUY liquidations dominate. | `bucket_minutes=5`, `lookback_buckets=288`, `min_history_buckets=72`, `quantile=0.95`, `min_dominance_ratio=0.6`, `cooldown_minutes=30` |
| `extreme_book_imbalance` | futures.obu (20-level L2 orderbook snapshots) | Point-in-time closed 1m snapshot with synced L2 book (quality_flag == '') | Synced 20-level depth imbalance |(bid_depth_20 - ask_depth_20) / total| >= 0.70 and top-of-book spread <= 5.0 bps. | +1 when bid-heavy (imbalance >= +0.70); -1 when ask-heavy (<= -0.70) | `obu_depth_levels=20`, `imbalance_abs_min=0.7`, `max_spread_bps=5.0`, `cooldown_minutes=30` |
| `extreme_funding` | contract_stats / funding_applies (point-in-time available_time) | Trailing 90 closed funding observations (min 30) or fixed abs threshold | 8h-normalized funding rate exceeds causal 95th/5th percentile AND |rate_per_8h| >= 0.0005 (5 bps/8h). | -1 (fade crowded longs) when funding >= +threshold; +1 (fade crowded shorts) when funding <= -threshold | `lookback_obs=90`, `min_history_obs=30`, `abs_rate_8h_min=0.0005`, `quantile_high=0.95`, `quantile_low=0.05`, `cooldown_minutes=240` |

## Reopening Criteria (All Must Pass Before Designing Any Intraday Strategy)

1. Continuous Gate WS recording >= 90 calendar days (trades, obu, public_liquidates, contract_stats).
2. Block-bootstrap 95% CI lower bound of net excess return after costs vs same-hour random timestamps > 0.
3. Positive net excess return consistent across both chronological halves (H1 > 0 and H2 > 0).
4. Mean absolute gross forward move magnitude >= 67.0 bps (MIN_SL_PCT_IMPLIED = 0.67%).
5. All (event, horizon) cells registered in Trial Registry family 'intraday' alongside scalp_v1-trial-001.

If zero `(event, horizon)` pairs pass all criteria, intraday research is closed without further parameter searching.
