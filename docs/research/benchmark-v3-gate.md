# Gate USDT-M V3 Benchmark & Promotion Gate 1 Report (`v3-gate`)

> **Governance Notice**: Historical backtest metrics are unconfirmed research measurements only. Live execution stays disabled until Gate 1 AND Gate 2 (Forward Standard, 100 settled 4h setups / 60 days) both pass.

## 1. Run Configuration & Parity
- **Generated (UTC)**: `2026-12-03T09:29:40.281412+00:00`
- **Trial ID**: `trl-7fd3afbfb4f443ff` (`family = setup_backtest_v17`, `DSR M = 3`)
- **Frozen Params SHA-256**: `2301bddc9b72333134a0c5c20faa63b7b6efc0dc52515a4130ed47f86e0daa24`
- **Venue / Timeframe**: `gate_futures_usdt` | `4h`
- **Evaluation Window (UTC)**: `2024-02-09T00:00:00+00:00` .. `2026-11-01T00:00:00+00:00` (75% Dev / 25% Holdout split at `2026-02-25T00:00:00+00:00`)
- **Portfolio Risk Limits**: `0.5%` equity/trade, max 1 position/contract, max 3 concurrent positions (`skipped_concurrent=1798`), `-2%` UTC daily stop (`skipped_daily_stop=3`)
- **Data Parity**: `intrabar_assumed_fraction=84.84%`, `funding_assumed_fraction=5.69%`

## 2. Gate 1 Decision: **`REJECTED_GATE1`**

| ID | Criterion | Target | Observed | Result |
|---|---|---|---|---|
| `G1-1` | Out-of-sample filled trades (dev) | `>= 100` | dev_trades=836 (target >= 100) | **PASS** |
| `G1-2` | Block-bootstrap 95% CI lower bound of expectancy at 1.0x costs | `> 0` | 95% CI=[-0.1084, +0.0534] R (target > 0) | **FAIL** |
| `G1-3` | Expectancy at 1.5x costs (dev) | `>= 0` | dev_expectancy_1.5x=-0.0385 R (target >= 0) | **FAIL** |
| `G1-4` | Beats random entry (95% CI lower bound of difference) | `> 0` | daily diff 95% CI=[-0.1373, +0.1679] R (v3=-0.0290 vs random=-0.0426) | **FAIL** |
| `G1-5` | DSR (M from Trial Registry) | `>= 0.95` | DSR=0.0000 (M=3, target >= 0.95) | **FAIL** |
| `G1-6` | Profitable walk-forward folds | `>= 3 of 4` | profitable_folds=2/4 (target >= 3) | **FAIL** |
| `G1-7` | CPCV profitable path fraction | `>= 0.60` | cpcv_profitable=4/15 (26.67%) | **FAIL** |
| `G1-8` | Untouched 25% holdout (trades >= 30 and expectancy > 0) | `trades >= 30 and exp > 0` | holdout_trades=268, exp=-0.0375 R | **FAIL** |
| `G1-9` | Portfolio P95 max drawdown (block bootstrap) | `<= 15.0% equity` | P95_MaxDD=108.39 R (54.20% eq at 0.5%/R) | **FAIL** |
| `G1-10` | Largest single-contract share of total R | `< 40%` | max_contract=ADA/USDT:USDT (+9.01 R / -32.20 R) | **FAIL** |

## 3. Dev Cost Sensitivity & Walk-Forward Breakdown

| Cost Mult | Net Expectancy (R) | Total Net R | Profit Factor | Max DD (R) |
|---:|---:|---:|---:|---:|
| `1.00x` | -0.0290 R | -24.26 R | 0.94 | 50.52 R |
| `1.25x` | -0.0338 R | -28.22 R | 0.93 | 52.92 R |
| `1.50x` | -0.0385 R | -32.18 R | 0.92 | 55.79 R |
| `2.00x` | -0.0480 R | -40.09 R | 0.90 | 61.62 R |

| WF Fold | Window (UTC) | Trades | Total Net R | Expectancy (R) | Profitable |
|---:|---|---:|---:|---:|---|
| 0 | `2024-02-09..2024-08-13` | 212 | +9.64 R | +0.0455 R | YES |
| 1 | `2024-08-13..2025-02-16` | 221 | -16.18 R | -0.0732 R | NO |
| 2 | `2025-02-16..2025-08-22` | 206 | -22.41 R | -0.1088 R | NO |
| 3 | `2025-08-22..2026-02-25` | 197 | +4.70 R | +0.0238 R | YES |

## 4. Per-Contract Portfolio Contribution

| Contract | Segs | Eval Bars | Skipped | Ready | Cand | Accepted | Net R | Exp (R) | Intrabar Assumed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BTC/USDT:USDT` | 1 | 3175 | 0 | 605 | 170 | 71 | +8.75 R | +0.1233 R | 115 |
| `ETH/USDT:USDT` | 1 | 3219 | 0 | 674 | 167 | 64 | -1.99 R | -0.0311 R | 109 |
| `SOL/USDT:USDT` | 1 | 3179 | 0 | 631 | 172 | 66 | +6.21 R | +0.0940 R | 131 |
| `XRP/USDT:USDT` | 1 | 3411 | 0 | 646 | 159 | 57 | -2.65 R | -0.0464 R | 126 |
| `BNB/USDT:USDT` | 1 | 3327 | 0 | 539 | 162 | 72 | -2.78 R | -0.0386 R | 141 |
| `DOGE/USDT:USDT` | 1 | 3199 | 0 | 641 | 166 | 60 | -5.67 R | -0.0945 R | 108 |
| `ADA/USDT:USDT` | 1 | 3177 | 0 | 638 | 164 | 59 | +9.01 R | +0.1528 R | 133 |
| `LTC/USDT:USDT` | 1 | 3148 | 0 | 603 | 166 | 62 | -14.33 R | -0.2312 R | 141 |
| `XLM/USDT:USDT` | 2 | 2835 | 0 | 630 | 153 | 56 | -7.79 R | -0.1391 R | 137 |
| `ZEC/USDT:USDT` | 2 | 1750 | 0 | 364 | 109 | 38 | +5.00 R | +0.1316 R | 83 |
| `XMR/USDT:USDT` | 2 | 1794 | 0 | 291 | 103 | 45 | +1.90 R | +0.0421 R | 103 |
| `HYPE/USDT:USDT` | 1 | 1855 | 0 | 330 | 96 | 36 | +6.80 R | +0.1890 R | 77 |
| `SUI/USDT:USDT` | 1 | 3404 | 0 | 641 | 160 | 59 | -8.66 R | -0.1467 R | 120 |
| `NEAR/USDT:USDT` | 1 | 3043 | 0 | 628 | 173 | 80 | -8.64 R | -0.1080 R | 154 |
| `UNI/USDT:USDT` | 1 | 3084 | 0 | 644 | 174 | 64 | -4.90 R | -0.0766 R | 161 |
| `WLD/USDT:USDT` | 1 | 3278 | 0 | 644 | 165 | 50 | +0.90 R | +0.0180 R | 147 |
| `PEPE/USDT:USDT` | 1 | 3178 | 0 | 686 | 170 | 55 | -2.30 R | -0.0418 R | 142 |
| `TRUMP/USDT:USDT` | 1 | 1870 | 330 | 372 | 92 | 38 | -1.21 R | -0.0320 R | 84 |
| `WLFI/USDT:USDT` | 1 | 1217 | 0 | 155 | 56 | 26 | -5.66 R | -0.2178 R | 48 |
| `PUMP/USDT:USDT` | 1 | 1068 | 387 | 243 | 73 | 25 | +3.34 R | +0.1335 R | 58 |
| `INIT/USDT:USDT` | 1 | 1299 | 553 | 224 | 59 | 25 | -7.53 R | -0.3012 R | 59 |
