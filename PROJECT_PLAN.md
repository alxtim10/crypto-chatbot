# crypto-chatbot v2.0 — Project Plan (Scope through Backtesting)

Personal edge-discovery, validation, and execution engine for **Gate USDT-M perpetual futures**.
This document is the single source of truth for v2.0. It merges the revised final plan with the retained statistical, setup, backtest, and governance foundations from PRD v1.7 (archived read-only in `docs/archive/v1.7/` and tagged `v1.7-final`).

---

## 0. Backlog & Wave Status

Update this table upon completion of every task/wave. Status values: `Not started`, `In progress`, `Done`, `Blocked`.
Task specifications for `T-xx` follow PRD v1.7 §11 in `docs/archive/v1.7/PRD-crypto-chatbot-v1.7.0.md` (tag `v1.7-final`).

### Wave 0 — Reset

| ID | Task | Status |
|---|---|---|
| N-03 | Prune non-edge modules (LLM, sentiment, macro/DXY, OU/Hurst, 15m screener, 1d, V4, NetRR_blend, `scalp_v1`) | Done |
| N-04 | Consolidate `PROJECT_PLAN.md` v2.0 as single source of truth | Done |
| N-08 | Reset cleanup: archive `v1.7-final` docs to `docs/archive/v1.7/`, Trial Registry `SR_UNKNOWN` + `docs/research/trials-v2.jsonl`, V3 golden diff (`docs/research/v3-golden-diff.md`, 0/1780 diffs), `FEATURE_VERSION = ml-feat-v1.3.0`, `AGENTS.md` rule, full pytest + Postgres integration tests | Done (Postgres 7/7 passed; `docs/research/trials-v2.jsonl` imported into `trials` table) |

### Wave 1 — Data

| ID | Task | Status |
|---|---|---|
| N-01 | Gate WebSocket 24/7 recorder on VPS (`trades`, `obu` 20-level, `book_ticker`, `public_liquidates`, `contract_stats`), auto-reconnect, book resync, Telegram dead-man alert | Done (`market_data/gate_ws.py`, CLI `record-gate-ws`) |
| N-02 | Complete `market_data/gate_archive.py` + `market_data/gate_rest.py` (reusing existing Gate adapters): daily contract snapshots, funding, MMR tiers, 1m data | Done (`market_data/gate_archive.py`, `market_data/gate_rest.py`, CLI `gate-snapshot` & `ingest-gate-history` Parquet conversion) |

### Wave 2 — Statistics & Engine Bug Fixes (PRD v1.7 §11)

| ID | Task | Status |
|---|---|---|
| T-01, T-03, T-04, T-07, T-08, T-09, T-10, T-11 | Corrected PSR/kurtosis, Bartlett autocorrelation guard, Trial Registry, inner-model calibration, TP monotonicity, dealing-range/DX guards, unified `ema200_available` (`warmup_bars=600`), `MIN_SL_PCT_IMPLIED` | Done (audited v1.7 + fixed live `atr_14`, live/backtest `require_ema200=True`, CLI meta/dual trial hooks, `eval_bars` output, and `test_wave2_audit.py`) |

### Wave 3 — Methodology & Backtest Core (PRD v1.7 §11)

| ID | Task | Status |
|---|---|---|
| T-02, T-05, T-06, T-14, T-18, T-19, T-20 | SR std error, DSR from Trial Registry, MinTRL, embargo + uniqueness weights, pending lifecycle + intrabar order, stationary block bootstrap + portfolio DD, signed historical funding + cost sweep | Done |
| T-16 | Feature set + Gate data audit (signed `size` in futures trades archive, orderbook archive quality, funding intervals, missing days) | Done |

### Wave 4 — V3 Decision (Gate 1)

| ID | Task | Status |
|---|---|---|
| N-05 | 1m intrabar resolver (`analysis/intrabar.py`) + 5 mandatory tests (shift, closed-bar, random entry, resolver parity vs legacy, determinism) | Done (`analysis/intrabar.py`, `analysis/backtest.py`, `tests/unit/test_intrabar.py`) |
| T-22 | Freeze `v3-gate` parameters (`freeze-params v3`) before first Gate benchmark run | Done (`frozen_params.json`, `analysis/costs.py`, `costs_config_sha256` bound) |
| T-21 + T-12 | Benchmark `v3-gate` + Promotion Gate 1 decision (`backtest -> paper`) | Done (`REJECTED_GATE1` 1/10 — `docs/research/benchmark-v3-gate.md`, read-only diagnosis `NO_EDGE` in `docs/research/v3-gate-diagnosis.md`; trials in `docs/research/trials-v2.jsonl` & Postgres; Wave 5 held per §8.1) |

### Wave 5 — Only if Gate 1 Passes

| ID | Task | Status |
|---|---|---|
| T-13, T-15, T-17 | Meta-labeling on V3 (base-rate abstention, weighted mean-loss L2 + inner-CV `lambda`, gates G1–G8) | Not started |
| T-25 | Leverage ceiling with Gate MMR tiers | Not started |
| N-09 | `exec/gate.py`: Gate testnet integration, then paper trading toward Gate 2 (Forward Proof §8.3) | Not started |

### Parallel Research Track (after ≥ 90 days of WS recording)

| ID | Task | Status |
|---|---|---|
| R-01 | Intraday flow event study (locked events & 15/60/240m horizons before opening data; family `intraday`) | In progress (framework `research/events.py` + hash-locked `docs/research/r01-preregistration.md` done; awaiting ≥90d VPS WS recording) |

---

## 1. Core Decisions (v2.0 Revised)

| Area | v2.0 Specification |
|---|---|
| Purpose | Personal edge engine: backtest → paper → live |
| Automated execution | In scope, **only** after Gate 2 (Forward Proof §8.3) passes and tax treatment is confirmed |
| Venue | Gate USDT-M perpetual futures for data, backtest, paper, and live |
| Active strategy | **V3 (4h) only**, frozen parameters, **limit (maker) entry at zone**, taker SL and time stop (`v3-gate`) |
| Intraday / scalping | **`sweep_v1` removed**. `scalp_v1-trial-001` (nearly identical range-edge sweep + maker entry + SL outside sweep) was Rejected/no edge; result accepted as-is without re-backtesting. Intraday is deferred to event-study research track **R-01** |
| LLM / Narration | **Removed**. Telegram outputs use deterministic templates only |
| Backtest engine | Bar-based 4h engine + **1m intrabar resolver** (`analysis/intrabar.py`). No full event-driven engine (`engine/` and `strategies/` packages are not built) |
| Telegram UX | Personal-only: alerts, `/setup`, `/status`, `/track`, `/help` |

### Pruned from v1.x

- LLM narration, Gemini integration, Numeric Output Guard, fact ledger, chat memory.
- Sentiment & news pipelines, Fear & Greed, prediction markets, whale tracker, TradingView webhook, Pine export.
- DXY / macro context (`CONTEXT_ONLY`).
- OU half-life and Hurst exponent.
- 15m momentum screener, `1d` timeframe, V4 setup variant, `NetRR_blend`.
- `scalp_v1` code (preserved read-only at git tag `v1.7-final`; trial counted in family `intraday`).
- Multi-user UX, `/analyze`, `/compare`, `/screener`, `/memory`, `/forget`, `/whale`.

---

## 2. Invariants & Non-Negotiable Rules

1. **Secrets hygiene**: Never commit, print, or log `.env`, API keys, bot tokens, or credentials. Type secrets as `SecretStr`.
2. **Deterministic computation**: 100% of market facts, indicators, setups, costs, and metrics are computed deterministically in Python.
3. **Point-in-time integrity**: Closed candles only (`close_time <= received_time`); never use data before its `available_time`; UTC internally.
4. **Honest insufficiency**: Return `INSUFFICIENT_DATA` instead of guessing or silently repairing data.
5. **Parity disclosure**: Every component is tagged `BACKTESTED` or `FORWARD_ONLY`. Only `BACKTESTED` components may be cited with historical performance.
6. **No unregistered trials & committed artifacts**: Every backtest, diagnostic, or ML run inserts a row in the Trial Registry (`trials`). Every research report (`docs/research/*`) and trials file (`trials*.jsonl`) must be committed in the same PR as the run that produced it; untracked run artifacts are a rule violation.
7. **Claims discipline**: Never claim "proven", "verified", or "validated" edge before Gate 2 (Forward Proof §8.3) passes.
8. **Execution gate**: Automated live execution is prohibited until Gate 2 passes and tax treatment is confirmed.

---

## 3. Architecture & Code Layout

All services run on a single Ubuntu VPS via Docker Compose: `recorder` (24/7), `postgres`, and `backtest` (on-demand).

```text
src/crypto_chatbot/
├── analysis/
│   ├── setup.py, smc.py, indicators.py, statistics.py, bootstrap.py   # RETAINED
│   ├── backtest.py       # RETAINED, delegates intrabar ordering to intrabar.py
│   └── intrabar.py       # NEW (N-05): 1m resolver for fill/SL/TP ordering inside 4h bars
├── ml/                   # RETAINED: statistics, trials, models, validation, features, meta_labels
├── market_data/
│   ├── gate_archive.py   # N-02: gatedata download + Parquet conversion (reusing gate_history_ingest.py)
│   ├── gate_ws.py        # N-01: WS recorder (trades, obu, book_ticker, public_liquidates, contract_stats)
│   └── gate_rest.py      # N-02: contracts, funding, MMR tiers, daily snapshots
├── research/             # NEW (R-01): intraday flow event study
│   └── events.py
├── exec/                 # NEW (N-09, post Gate 1): Gate testnet -> paper -> live limit execution
│   └── gate.py
└── bot/                  # Deterministic templates: alert, /setup, /status, /track, /help
```

---

## 4. Data & Universe

All data originates from Gate USDT-M futures: historical archives from `download.gatedata.org` and live public WebSocket streams.

| Data | Historical | Live | Parity Status |
|---|---|---|---|
| Candles 1m–4h | gatedata `candlesticks` / built from trades | `futures.candlesticks` | `BACKTESTED` |
| Trades (tick) | gatedata `trades` | `futures.trades` | `BACKTESTED` |
| CVD / taker flow | From trades `size` (if signed) | From trades stream | `BACKTESTED` if T-16 audit passes, else `FORWARD_ONLY` |
| Funding | gatedata `funding_applies` | REST / `contract_stats` | `BACKTESTED` (signed, §7.3) |
| Mark price, MMR per tier | gatedata `mark_prices`, REST contracts | `futures.tickers` | `BACKTESTED` |
| Orderbook 20 levels | gatedata `orderbooks` (quality audited) | `futures.obu` | `FORWARD_ONLY` until ≥ 90d recorded |
| Liquidations | Not in free archive | `futures.public_liquidates` | `FORWARD_ONLY` until ≥ 90d recorded |
| Contract list | Daily REST snapshot | — | Point-in-time universe, including delisted |

- **V3 Universe**: Benchmark symbol basket from v1.6/v1.7 mapped to Gate USDT-M contracts; 4h history ≥ 3 years; existing 1m data in `data/processed/gate/` used for intrabar resolution.
- **Recorder Universe (R-01)**: Top 15 Gate USDT-M contracts by 30-day volume at each daily snapshot, plus delisted contracts.
- **Storage**: Daily Parquet per contract (`data/raw/gate/`, `data/processed/gate/`); backtest results, `trials`, setup ledger, and trades in PostgreSQL.

---

## 5. Strategy: Baseline V3 (4h, `v3-gate`)

Only one active strategy exists: **V3 on 4h**.

- Setup rules follow PRD v1.7 §5 after T-08..T-11 and T-18: zone entry (FVG/OB/EMA20/ATR), SL, TP1/TP2/TP3 (40/40/20 split), 6-bar entry expiry, cancel if TP1 touched before fill (`NO_FILL_TP1_FIRST`), breakeven starting the next 4h bar after TP1.
- **Entry is always limit (maker) at the zone**, never market. SL and time stop are taker.
- Freeze parameters, universe, and `config/costs.gate.yaml` via `crypto-chatbot freeze-params v3` **before** the first Gate benchmark run. No tuning on Gate data.
- Because Gate maker/taker costs lower `MIN_SL_PCT_IMPLIED` from `2.0%` (v1.7 taker assumption) to `≈ 0.67%`, V3 on Gate admits more setups and is registered as a distinct trial (`v3-gate`).
- **Optional ML Filter (Wave 5, post Gate 1)**: Meta-labeling (T-17) may filter V3 setups only if it passes gates G1–G8 (§8.2) and Forward Proof is run with the filter active.
- **Sizing & Risk Limits**: Fixed `0.5%` equity risk per trade (`size = risk / sl_distance`), leverage capped by `Lev_max` with Gate MMR (§5.4), max 1 position per contract, max 3 open positions total, daily loss stop at `2%` equity.

---

## 6. Cost Model & Cost Gate (`config/costs.gate.yaml`)

Cost gate: `exec_cost_R = c_rt_worst / SL% <= 0.15`.

| Trade Scenario | Components | Round Trip |
|---|---|---|
| Hit TP | maker 0.02% + maker 0.02% | 0.04% |
| Hit SL / time stop | maker 0.02% + taker 0.05% + slippage 0.03% | 0.10% (`c_rt_worst`) |
| Unfilled entry | — | 0.00% |

```text
MIN_SL_PCT_IMPLIED = c_rt_worst / 0.15 = 0.10% / 0.15 ≈ 0.67%
```

**Tax scenario**: Reported separately (outside cost multipliers). A 1% notional transaction tax equals ≈ 0.25–0.5R per V3 trade (at 2–4% SL); tax status must be confirmed before live execution.

---

## 7. Backtest Engine & 1m Intrabar Resolver (`analysis/intrabar.py`)

Retains the v1.7 4h bar-based engine and adds a **1m intrabar resolver** (`analysis/intrabar.py`) to order fill/SL/TP events within each 4h bar using existing 1m data.

### 7.1 Resolver Rules

| Event | Rule |
|---|---|
| Limit maker (entry, TP) | Filled only if a 1m bar trades through the limit price by ≥ 1 tick (`trade_through_1_tick`) |
| SL, time stop | First 1m bar touching the level, filled as taker + slippage |
| SL & TP in same 1m bar | SL first (conservative) |
| Gap through SL | Filled at the open of the 1m bar after the gap |
| Missing 1m data for that 4h bar | Fall back to conservative PRD §7.2 4h rules and tag trade `INTRABAR_ASSUMED` |

### 7.2 Mandatory Pre-Use Tests (N-05)

1. **Shift test**: shift all features forward 1 bar; drastic improvement indicates lookahead.
2. **Closed-bar test**: setups are never emitted from unclosed 4h bars.
3. **Random entry test**: random entries with matching SL/TP distances and costs must lose approximately transaction costs.
4. **Resolver parity test**: with resolver disabled, output matches v1.7 legacy mode identically.
5. **Determinism test**: repeated identical runs produce bit-for-bit identical trades.

---

## 8. Validation, Promotion Gates & Intraday Research (R-01)

All statistics use PRD v1.7 corrected formulas (§6.4, §7.4, §7.5: raw kurtosis PSR, SR std error, Bartlett autocorrelation guard, Trial Registry DSR with `SR_UNKNOWN` counted in `M` but excluded from `sigma_trials`, MinTRL, stationary block bootstrap `B=2000`, `L=5d`, `seed=42`).

### 8.1 Gate 1: Backtest → Paper (V3 `v3-gate` only)

| Criterion | Target |
|---|---|
| Out-of-sample filled trades (dev) | ≥ 100 |
| Block-bootstrap 95% CI lower bound of expectancy at 1.0× costs | > 0 |
| Expectancy at 1.5× costs | ≥ 0 |
| Beats random entry (95% CI lower bound of difference) | > 0 |
| DSR (`M` from Trial Registry) | ≥ 0.95 |
| Profitable walk-forward folds | ≥ 3 of 4 |
| CPCV profitable path fraction | ≥ 0.60 |
| Untouched 25% holdout | Trades ≥ 30 **and** expectancy > 0 |
| Portfolio P95 max drawdown (block bootstrap) | ≤ 15% equity |
| Largest single-contract share of total R | < 40% |

If V3 fails Gate 1: no strategy enters paper trading. Bot remains in alert + recorder mode, and R-01 becomes the sole research path. Any V3 revision is a new trial and must use a fresh post-date holdout.

### 8.2 Gate 2: Paper → Live (Forward Proof, PRD §8.3)

Only setups emitted after `frozen_at` with matching `params_sha256` count:
- **4h (V3)**: ≥ **100** settled filled setups over ≥ **60 days**, block-bootstrap 95% CI lower bound of expectancy > 0 at 1.0× costs and expectancy ≥ 0 at 1.5× costs.

### 8.3 Intraday Research Track (`R-01`, Event Study)

- Starts only after ≥ **90 days** of continuous WS recording (`trades`, `obu`, `public_liquidates`, `contract_stats`).
- Events and horizons (`15m`, `60m`, `240m`) are locked **before** opening the data (15m swing sweep, liquidation spike > p95, extreme book imbalance, extreme funding).
- Every `(event, horizon)` pair is registered in Trial Registry family `intraday` alongside `scalp_v1-trial-001`.
- An intraday strategy spec may be reopened **only** if an event shows block-bootstrap 95% CI net return lower bound > 0 after costs vs same-hour random timestamps, is consistent across both halves of the sample, and moves ≥ 67 bps. Otherwise intraday is permanently closed.
