# V3 Setup Engine Golden Diff Report (`v1.7-final` vs v2.0 Post-Reset)

- **Generated UTC**: `2026-12-03T03:47:55.230508+00:00`
- **Baseline commit**: `v1.7-final` (`e67b701`, via `/tmp/wt-v17`)
- **Candidate**: v2.0 post-reset working tree (`src/`)
- **Cost config**: Legacy `CostAssumptions()` (identical on both sides to isolate pruning effects only)
- **Gate 4h data note**: `data/processed/gate/4h/` only contains 1 month (`202610`, 3 symbols). Full 11-month 5m archives (`2025-12`..`2026-10`) from `data/processed/gate/5m/` were deterministically aggregated into closed 4h bars (`48 x 5m`) for 5 symbols (`BTC`, `ETH`, `SOL`, `XRP`, `DOGE`), warmed up over 600+ bars, and compared across the last 6 months (`2026-05-01`..`2026-10-31`).

## Per-Dataset Comparison

| Dataset | Bars Evaluated | READY (v1.7) | READY (v2.0) | WAIT (v1.7) | WAIT (v2.0) | Diff Count | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| `fixture:BTC/USDT:4h` | 400 | 95 | 95 | 305 | 305 | 0 | **IDENTICAL** |
| `gate:BTC/USDT:USDT:4h` | 276 | 37 | 37 | 239 | 239 | 0 | **IDENTICAL** |
| `gate:DOGE/USDT:USDT:4h` | 276 | 64 | 64 | 212 | 212 | 0 | **IDENTICAL** |
| `gate:ETH/USDT:USDT:4h` | 276 | 60 | 60 | 216 | 216 | 0 | **IDENTICAL** |
| `gate:SOL/USDT:USDT:4h` | 276 | 56 | 56 | 220 | 220 | 0 | **IDENTICAL** |
| `gate:XRP/USDT:USDT:4h` | 276 | 62 | 62 | 214 | 214 | 0 | **IDENTICAL** |

## Verdict

- **Total bars compared**: `1780`
- **Total bar-level diffs** (status, bias, wait_reason, entry_low/mid/high, stop_loss, tp1/2/3, score): `0`
- **Conclusion**: **100% BIT-FOR-BIT IDENTICAL.** Pruning LLM, sentiment, macro/DXY, OU/Hurst, screener, 1d, V4, and NetRR_blend had zero effect on V3 setup outputs or confluence score. V3 remains valid as **V3** (no rename to V3.1, `CALC_VERSION` unchanged).
