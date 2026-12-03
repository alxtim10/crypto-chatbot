"""Deterministic, causal volatility estimators for crypto price series.

Provides model-free realized volatility estimators (close-to-close, Parkinson, Garman-Klass).
Every function is causal (uses only closed candles up to the evaluation bar) and returns `None`
when history is insufficient.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict

from crypto_chatbot.analysis.indicators import validate_closed_candles
from crypto_chatbot.schemas.market import MarketCandle

ANNUALIZATION_TRADING_DAYS = 365

STATISTICS_PARAMETERS: dict[str, int | float | str] = {
    "realized_vol_window": 20,
    "realized_vol_annualization_days": ANNUALIZATION_TRADING_DAYS,
}

MIN_HISTORY_REALIZED_VOL = 21
MIN_HISTORY_PARKINSON = 20
MIN_HISTORY_GARMAN_KLASS = 20


class StatisticalMetrics(BaseModel):
    """Model-free realized volatility measurements for a closed candle series."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    realized_vol_cc: float | None = None
    realized_vol_cc_annualized: float | None = None
    parkinson_vol: float | None = None
    garman_klass_vol: float | None = None


def _as_1d_float64(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional")
    return arr


def log_return_series(closes: ArrayLike) -> NDArray[np.float64]:
    """Natural-log returns `ln(close_t / close_{t-1})`; first element and non-positive are NaN."""
    arr = _as_1d_float64(closes, "closes")
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(1, n):
        prev = arr[t - 1]
        curr = arr[t]
        if np.isfinite(prev) and np.isfinite(curr) and prev > 0.0 and curr > 0.0:
            out[t] = math.log(curr / prev)
    return out


def realized_volatility_cc(
    closes: ArrayLike,
    *,
    window: int = 20,
) -> float | None:
    """Close-to-close realized volatility: sample std of the last `window` log returns."""
    if window < 2:
        raise ValueError("window must be >= 2")
    log_rets = log_return_series(closes)
    finite = log_rets[np.isfinite(log_rets)]
    if len(finite) < window:
        return None
    recent = finite[-window:]
    vol = float(np.std(recent, ddof=1))
    return vol if math.isfinite(vol) else None


def annualize_volatility(
    per_bar_vol: float,
    *,
    bars_per_year: float,
) -> float:
    """Scale a per-bar volatility to an annualized figure by sqrt(bars_per_year)."""
    if bars_per_year <= 0.0:
        raise ValueError("bars_per_year must be > 0")
    return per_bar_vol * math.sqrt(bars_per_year)


def parkinson_volatility(
    highs: ArrayLike,
    lows: ArrayLike,
    *,
    window: int = 20,
) -> float | None:
    """Parkinson high-low range volatility estimator over the last `window` bars."""
    if window < 1:
        raise ValueError("window must be >= 1")
    h = _as_1d_float64(highs, "highs")
    low_arr = _as_1d_float64(lows, "lows")
    if len(h) != len(low_arr):
        raise ValueError("highs and lows must have equal length")
    if len(h) < window:
        return None
    h_win = h[-window:]
    low_win = low_arr[-window:]
    if not (np.all(np.isfinite(h_win)) and np.all(np.isfinite(low_win))):
        return None
    if np.any(h_win <= 0.0) or np.any(low_win <= 0.0) or np.any(h_win < low_win):
        return None
    log_hl = np.log(h_win / low_win)
    factor = 1.0 / (4.0 * math.log(2.0))
    var = factor * float(np.mean(log_hl**2))
    if var < 0.0 or not math.isfinite(var):
        return None
    return math.sqrt(var)


def garman_klass_volatility(
    opens: ArrayLike,
    highs: ArrayLike,
    lows: ArrayLike,
    closes: ArrayLike,
    *,
    window: int = 20,
) -> float | None:
    """Garman-Klass OHLC volatility estimator over the last `window` bars."""
    if window < 1:
        raise ValueError("window must be >= 1")
    o = _as_1d_float64(opens, "opens")
    h = _as_1d_float64(highs, "highs")
    low_arr = _as_1d_float64(lows, "lows")
    c = _as_1d_float64(closes, "closes")
    if not (len(o) == len(h) == len(low_arr) == len(c)):
        raise ValueError("opens, highs, lows, and closes must have equal length")
    if len(c) < window:
        return None
    o_w, h_w, low_w, c_w = o[-window:], h[-window:], low_arr[-window:], c[-window:]
    for arr in (o_w, h_w, low_w, c_w):
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            return None
    if np.any(h_w < low_w):
        return None
    log_hl = np.log(h_w / low_w)
    log_co = np.log(c_w / o_w)
    per_bar = 0.5 * log_hl**2 - (2.0 * math.log(2.0) - 1.0) * log_co**2
    var = float(np.mean(per_bar))
    if var < 0.0 or not math.isfinite(var):
        return None
    return math.sqrt(var)


def compute_statistical_metrics(
    candles: Sequence[MarketCandle],
    *,
    realized_vol_window: int = 20,
) -> StatisticalMetrics:
    """Compute realized volatility measurements for a closed candle series."""
    validate_closed_candles(candles)
    n = len(candles)

    opens = np.fromiter((c.open for c in candles), dtype=np.float64, count=n)
    highs = np.fromiter((c.high for c in candles), dtype=np.float64, count=n)
    lows = np.fromiter((c.low for c in candles), dtype=np.float64, count=n)
    closes = np.fromiter((c.close for c in candles), dtype=np.float64, count=n)

    rv_cc = (
        realized_volatility_cc(closes, window=realized_vol_window)
        if n >= MIN_HISTORY_REALIZED_VOL
        else None
    )
    bars_per_year = (365.0 * 86_400.0) / candles[0].timeframe.duration.total_seconds()
    rv_cc_annual = (
        annualize_volatility(rv_cc, bars_per_year=bars_per_year) if rv_cc is not None else None
    )
    parkinson = (
        parkinson_volatility(highs, lows, window=realized_vol_window)
        if n >= MIN_HISTORY_PARKINSON
        else None
    )
    garman_klass = (
        garman_klass_volatility(opens, highs, lows, closes, window=realized_vol_window)
        if n >= MIN_HISTORY_GARMAN_KLASS
        else None
    )

    return StatisticalMetrics(
        realized_vol_cc=rv_cc,
        realized_vol_cc_annualized=rv_cc_annual,
        parkinson_vol=parkinson,
        garman_klass_vol=garman_klass,
    )
