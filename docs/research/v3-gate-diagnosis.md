# Gate USDT-M V3 Read-Only Diagnosis (`v3-gate`)

- **Generated (UTC)**: `2026-12-04T06:56:56.596453+00:00`
- **Frozen Params SHA-256**: `2301bddc9b72333134a0c5c20faa63b7b6efc0dc52515a4130ed47f86e0daa24` (READ-ONLY: zero parameter changes)
- **Full Evaluation Window**: `2024-02-09..2026-11-01` | **1m Overlap Window**: `2025-12-01..2026-11-01`
- **Diagnostic Verdict**: **`NO_EDGE`** — Gross expectancy before transaction fees is non-positive on full 3y accepted trades (-0.0086 R; net=-0.0291 R), on full 100%-1m subset (-0.0807 R gross / -0.1012 R net), and on clean 1m overlap (+0.0152 R gross / -0.0052 R net). Execution cost (0.0193 R/trade) only deepens an existing negative raw return.
- **Diagnostic Trial Registry IDs**: `trl-78fc06d11e274baa`, `trl-7432601ca9aa4e1d`

## 1. Resolution Mode Comparison: `100% 1m` vs `INTRABAR_ASSUMED` vs `4h Fallback`

| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Accepted (All) | 1108 | 54.1% | 22.2% | -0.0086 R | -0.0011 R | 0.0193 R | -0.0291 R | -0.0387 R | -9.57 R | -32.20 R | 0.94 | 0.00x (<=0) |
| Full Accepted (100% 1m) | 168 | 50.6% | 19.1% | -0.0807 R | +0.0005 R | 0.0210 R | -0.1012 R | -0.1117 R | -13.55 R | -17.00 R | 0.79 | 0.00x (<=0) |
| Full Accepted (INTRABAR_ASSUMED) | 940 | 54.7% | 22.8% | +0.0042 R | -0.0014 R | 0.0190 R | -0.0162 R | -0.0257 R | +3.98 R | -15.20 R | 0.96 | 0.15x |
| Full Candidates (All) | 2909 | 53.6% | 19.1% | +0.0082 R | -0.0011 R | 0.0183 R | -0.0112 R | -0.0203 R | +23.99 R | -32.49 R | 0.97 | 0.39x |
| Full Candidates (100% 1m) | 532 | 50.2% | 19.0% | -0.0920 R | +0.0002 R | 0.0214 R | -0.1132 R | -0.1239 R | -48.93 R | -60.22 R | 0.77 | 0.00x (<=0) |
| Full Candidates (INTRABAR_ASSUMED) | 2377 | 54.4% | 19.1% | +0.0307 R | -0.0014 R | 0.0176 R | +0.0117 R | +0.0029 R | +72.91 R | +27.73 R | 1.03 | 1.66x |
| Overlap 1m Accepted | 363 | 54.5% | 20.1% | +0.0152 R | -0.0001 R | 0.0204 R | -0.0052 R | -0.0154 R | +5.52 R | -1.90 R | 0.99 | 0.74x |
| Overlap 4h Fallback Accepted | 415 | 54.5% | 23.4% | -0.0258 R | +0.0002 R | 0.0215 R | -0.0471 R | -0.0579 R | -10.72 R | -19.55 R | 0.90 | 0.00x (<=0) |
| Overlap 1m Candidates | 1130 | 54.1% | 18.9% | +0.0024 R | -0.0005 R | 0.0201 R | -0.0181 R | -0.0281 R | +2.77 R | -20.41 R | 0.96 | 0.10x |
| Overlap 4h Fallback Candidates | 1149 | 54.1% | 19.0% | +0.0017 R | -0.0004 R | 0.0203 R | -0.0190 R | -0.0291 R | +1.96 R | -21.81 R | 0.96 | 0.07x |

## 2. Signal & Fill Funnel + Random-Entry Benchmark

| Window / Mode | Eval Bars | Ready | Ready % | Cancelled TP1 First | Expired | Filled Cand | Fill Rate | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full 3y (1m+fallback) | 55510 | 10829 | 19.51% | 6496 | 1424 | 2909 | 26.86% | 1108 |
| Overlap 11m (1m resolver) | 22106 | 4270 | 19.32% | 2628 | 512 | 1130 | 26.46% | 363 |
| Overlap 11m (4h fallback) | 22007 | 4170 | 18.95% | 2517 | 504 | 1149 | 27.55% | 415 |

| Comparison | V3 Gross (R) | V3 Net 1.0x (R) | Random Gross (R) | Random Net 1.0x (R) | Daily Diff 95% CI |
|---|---:|---:|---:|---:|---|
| Full 3y Accepted | -0.0086 R | -0.0291 R | -0.0191 R | -0.0370 R | `[-0.1107, +0.1315] R` |
| Clean 1m Overlap Accepted | +0.0152 R | -0.0052 R | -0.0073 R | -0.0255 R | `[-0.1823, +0.2242] R` |

## 3. Breakdown by Direction, Exit Reason, Regime, and Zone Source (Accepted)

### By Direction (Accepted)

| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SHORT | 552 | 58.0% | 23.2% | +0.0473 R | +0.0042 R | 0.0190 R | +0.0326 R | +0.0231 R | +26.13 R | +18.01 R | 1.08 | 2.72x |
| LONG | 556 | 50.2% | 21.2% | -0.0642 R | -0.0064 R | 0.0197 R | -0.0903 R | -0.1001 R | -35.70 R | -50.20 R | 0.82 | 0.00x (<=0) |

### By Exit Reason (Accepted)

| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hit_tp3 | 102 | 100.0% | 0.0% | +1.6369 R | -0.0011 R | 0.0118 R | +1.6239 R | +1.6180 R | +166.96 R | +165.64 R | N/A | 138.22x |
| hit_tp2 | 75 | 100.0% | 0.0% | +1.3936 R | +0.0017 R | 0.0112 R | +1.3841 R | +1.3786 R | +104.52 R | +103.81 R | N/A | 124.86x |
| hit_tp1 | 100 | 100.0% | 0.0% | +0.8375 R | -0.0026 R | 0.0132 R | +0.8217 R | +0.8151 R | +83.75 R | +82.17 R | N/A | 63.20x |
| hit_tp1_then_be | 210 | 99.1% | 100.0% | +0.3216 R | -0.0010 R | 0.0204 R | +0.3002 R | +0.2901 R | +67.53 R | +63.05 R | 1016.25 | 15.75x |
| hit_tp2_then_be | 36 | 100.0% | 100.0% | +1.0481 R | -0.0021 R | 0.0173 R | +1.0286 R | +1.0199 R | +37.73 R | +37.03 R | N/A | 60.29x |
| expired | 199 | 39.2% | 0.0% | -0.1209 R | -0.0010 R | 0.0150 R | -0.1369 R | -0.1444 R | -24.06 R | -27.24 R | 0.46 | 0.00x (<=0) |
| hit_sl | 386 | 0.0% | 0.0% | -1.1554 R | -0.0013 R | 0.0263 R | -1.1830 R | -1.1962 R | -446.00 R | -456.65 R | 0.00 | 0.00x (<=0) |

### By Regime (Accepted)

| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trending_down | 240 | 59.6% | 23.8% | +0.0986 R | +0.0029 R | 0.0190 R | +0.0825 R | +0.0730 R | +23.67 R | +19.80 R | 1.20 | 5.34x |
| transitional | 207 | 54.1% | 25.1% | -0.0088 R | -0.0013 R | 0.0230 R | -0.0330 R | -0.0445 R | -1.82 R | -6.84 R | 0.93 | 0.00x (<=0) |
| trending_up | 215 | 52.1% | 23.3% | -0.0271 R | -0.0065 R | 0.0193 R | -0.0529 R | -0.0626 R | -5.82 R | -11.38 R | 0.89 | 0.00x (<=0) |
| ranging | 109 | 47.7% | 20.2% | -0.0925 R | +0.0011 R | 0.0287 R | -0.1201 R | -0.1345 R | -10.08 R | -13.10 R | 0.80 | 0.00x (<=0) |
| high_volatility | 337 | 53.4% | 19.3% | -0.0460 R | -0.0011 R | 0.0142 R | -0.0614 R | -0.0685 R | -15.51 R | -20.68 R | 0.86 | 0.00x (<=0) |

### By Entry Zone Source (Accepted & All Candidates)

**Portfolio Accepted (`n = 1108`):**

| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reli ke Bearish FVG | 392 | 58.4% | 20.4% | +0.0789 R | +0.0038 R | 0.0168 R | +0.0660 R | +0.0576 R | +30.94 R | +25.86 R | 1.17 | 4.94x |
| Reli ke EMA 20 | 26 | 61.5% | 26.9% | +0.1538 R | +0.0029 R | 0.0210 R | +0.1357 R | +0.1252 R | +4.00 R | +3.53 R | 1.40 | 7.47x |
| Pullback ke EMA 20 | 6 | 50.0% | 16.7% | +0.0801 R | -0.0130 R | 0.0277 R | +0.0394 R | +0.0256 R | +0.48 R | +0.24 R | 1.07 | 2.42x |
| Zona pullback berbasis ATR | 78 | 55.1% | 26.9% | +0.0232 R | -0.0043 R | 0.0297 R | -0.0108 R | -0.0256 R | +1.81 R | -0.84 R | 0.98 | 0.64x |
| Zona reli pullback berbasis ATR | 65 | 56.9% | 33.9% | -0.0331 R | +0.0055 R | 0.0261 R | -0.0537 R | -0.0667 R | -2.15 R | -3.49 R | 0.89 | 0.00x (<=0) |
| Reli ke Bearish Order Block | 69 | 55.1% | 27.5% | -0.0965 R | +0.0059 R | 0.0239 R | -0.1145 R | -0.1264 R | -6.66 R | -7.90 R | 0.77 | 0.00x (<=0) |
| Pullback ke Bullish FVG | 404 | 51.7% | 21.3% | -0.0159 R | -0.0068 R | 0.0161 R | -0.0388 R | -0.0468 R | -6.41 R | -15.66 R | 0.91 | 0.00x (<=0) |
| Pullback ke Bullish Order Block | 68 | 35.3% | 14.7% | -0.4644 R | -0.0059 R | 0.0287 R | -0.4991 R | -0.5134 R | -31.58 R | -33.94 R | 0.32 | 0.00x (<=0) |

**All Filled Candidates (`n = 2909`):**

| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reli ke Bearish FVG | 1186 | 55.9% | 17.4% | +0.0490 R | +0.0036 R | 0.0159 R | +0.0368 R | +0.0288 R | +58.15 R | +43.63 R | 1.10 | 3.32x |
| Reli ke EMA 20 | 48 | 62.5% | 29.2% | +0.2020 R | +0.0039 R | 0.0245 R | +0.1814 R | +0.1692 R | +9.69 R | +8.71 R | 1.49 | 8.42x |
| Pullback ke EMA 20 | 32 | 53.1% | 15.6% | +0.0841 R | +0.0006 R | 0.0246 R | +0.0601 R | +0.0478 R | +2.69 R | +1.92 R | 1.13 | 3.44x |
| Zona reli pullback berbasis ATR | 135 | 54.8% | 24.4% | +0.0167 R | +0.0050 R | 0.0264 R | -0.0047 R | -0.0179 R | +2.26 R | -0.63 R | 0.99 | 0.82x |
| Reli ke Bearish Order Block | 174 | 56.9% | 24.1% | -0.0262 R | +0.0045 R | 0.0223 R | -0.0439 R | -0.0551 R | -4.55 R | -7.65 R | 0.91 | 0.00x (<=0) |
| Zona pullback berbasis ATR | 150 | 54.7% | 26.0% | -0.0182 R | -0.0045 R | 0.0297 R | -0.0524 R | -0.0673 R | -2.73 R | -7.86 R | 0.90 | 0.00x (<=0) |
| Pullback ke Bullish FVG | 1020 | 51.1% | 18.0% | -0.0041 R | -0.0073 R | 0.0160 R | -0.0273 R | -0.0353 R | -4.15 R | -27.89 R | 0.94 | 0.00x (<=0) |
| Pullback ke Bullish Order Block | 164 | 44.5% | 20.1% | -0.2279 R | -0.0073 R | 0.0253 R | -0.2604 R | -0.2731 R | -37.37 R | -42.71 R | 0.56 | 0.00x (<=0) |

## 4. Breakdown by Contract (Accepted Portfolio)

| Slice | Trades | Win Rate | BE Exit | Gross Exp | Funding Exp | Exec Cost/Trade | Net 1.0x | Net 1.5x | Total Gross | Total Net | PF | BE Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ADA/USDT:USDT | 59 | 62.7% | 20.3% | +0.1683 R | +0.0009 R | 0.0165 R | +0.1528 R | +0.1445 R | +9.93 R | +9.01 R | 1.41 | 10.28x |
| BTC/USDT:USDT | 71 | 54.9% | 23.9% | +0.1556 R | -0.0003 R | 0.0320 R | +0.1233 R | +0.1073 R | +11.05 R | +8.75 R | 1.31 | 4.85x |
| HYPE/USDT:USDT | 36 | 72.2% | 36.1% | +0.2039 R | -0.0001 R | 0.0148 R | +0.1890 R | +0.1816 R | +7.34 R | +6.80 R | 1.64 | 13.78x |
| SOL/USDT:USDT | 66 | 62.1% | 25.8% | +0.1136 R | -0.0010 R | 0.0187 R | +0.0940 R | +0.0847 R | +7.50 R | +6.21 R | 1.24 | 6.04x |
| ZEC/USDT:USDT | 38 | 55.3% | 15.8% | +0.1445 R | -0.0008 R | 0.0120 R | +0.1316 R | +0.1256 R | +5.49 R | +5.00 R | 1.29 | 11.94x |
| PUMP/USDT:USDT | 25 | 60.0% | 20.0% | +0.1443 R | +0.0002 R | 0.0110 R | +0.1335 R | +0.1280 R | +3.61 R | +3.34 R | 1.37 | 13.11x |
| XMR/USDT:USDT | 45 | 60.0% | 26.7% | +0.0682 R | -0.0049 R | 0.0211 R | +0.0421 R | +0.0316 R | +3.07 R | +1.90 R | 1.10 | 3.00x |
| WLD/USDT:USDT | 50 | 58.0% | 30.0% | +0.0312 R | +0.0004 R | 0.0136 R | +0.0180 R | +0.0112 R | +1.56 R | +0.90 R | 1.04 | 2.32x |
| TRUMP/USDT:USDT | 38 | 47.4% | 13.2% | -0.0092 R | -0.0034 R | 0.0193 R | -0.0320 R | -0.0416 R | -0.35 R | -1.21 R | 0.94 | 0.00x (<=0) |
| ETH/USDT:USDT | 64 | 51.6% | 20.3% | -0.0045 R | -0.0025 R | 0.0241 R | -0.0311 R | -0.0431 R | -0.29 R | -1.99 R | 0.94 | 0.00x (<=0) |
| PEPE/USDT:USDT | 55 | 52.7% | 16.4% | -0.0259 R | -0.0003 R | 0.0156 R | -0.0418 R | -0.0496 R | -1.43 R | -2.30 R | 0.91 | 0.00x (<=0) |
| XRP/USDT:USDT | 57 | 59.7% | 28.1% | -0.0268 R | +0.0014 R | 0.0211 R | -0.0464 R | -0.0570 R | -1.52 R | -2.65 R | 0.89 | 0.00x (<=0) |
| BNB/USDT:USDT | 72 | 52.8% | 19.4% | -0.0020 R | -0.0089 R | 0.0277 R | -0.0386 R | -0.0525 R | -0.14 R | -2.78 R | 0.92 | 0.00x (<=0) |
| UNI/USDT:USDT | 64 | 50.0% | 18.8% | -0.0620 R | -0.0002 R | 0.0144 R | -0.0766 R | -0.0837 R | -3.97 R | -4.90 R | 0.83 | 0.00x (<=0) |
| WLFI/USDT:USDT | 26 | 53.8% | 19.2% | -0.1930 R | -0.0008 R | 0.0240 R | -0.2178 R | -0.2298 R | -5.02 R | -5.66 R | 0.56 | 0.00x (<=0) |
| DOGE/USDT:USDT | 60 | 51.7% | 20.0% | -0.0753 R | -0.0016 R | 0.0177 R | -0.0945 R | -0.1034 R | -4.52 R | -5.67 R | 0.81 | 0.00x (<=0) |
| INIT/USDT:USDT | 25 | 40.0% | 28.0% | -0.2953 R | +0.0096 R | 0.0154 R | -0.3012 R | -0.3089 R | -7.38 R | -7.53 R | 0.46 | 0.00x (<=0) |
| XLM/USDT:USDT | 56 | 50.0% | 16.1% | -0.1185 R | +0.0014 R | 0.0220 R | -0.1391 R | -0.1501 R | -6.63 R | -7.79 R | 0.73 | 0.00x (<=0) |
| NEAR/USDT:USDT | 80 | 47.5% | 17.5% | -0.0921 R | -0.0018 R | 0.0141 R | -0.1080 R | -0.1150 R | -7.37 R | -8.64 R | 0.79 | 0.00x (<=0) |
| SUI/USDT:USDT | 59 | 52.5% | 28.8% | -0.1329 R | +0.0010 R | 0.0148 R | -0.1467 R | -0.1541 R | -7.84 R | -8.66 R | 0.68 | 0.00x (<=0) |
| LTC/USDT:USDT | 62 | 45.2% | 25.8% | -0.2042 R | -0.0032 R | 0.0238 R | -0.2312 R | -0.2431 R | -12.66 R | -14.33 R | 0.58 | 0.00x (<=0) |

## 5. Resolver & Engine Bug Audit

- **Bug Flag**: `False`
- **Max Accounting Error (`|gross + funding - exec_cost - net|`)**: `0.000100 R`
- **Non-monotonic Timestamps**: `0` | **Invalid `bars_held`**: `0`
- **Max Execution Cost Observed**: `0.1354 R`
- Accounting identity exact within rounding (max_err=0.000100 R).
- All trades satisfy causal monotonicity signal_time <= fill_time <= exit_time.
- Execution cost ceiling intact: max(exec_cost_r)=0.1354 R.
- Matched random baseline behaves cleanly: gross=-0.0191 R (near 0), net=-0.0370 R.
- Overlap parity (1m resolver vs 4h fallback on identical signals): ready=4270 vs 4170; filled=1130 vs 1149; gross=+0.0024 R vs +0.0017 R; net=-0.0181 R vs -0.0190 R.
