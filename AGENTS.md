# AGENTS.md: crypto-chatbot

Personal crypto edge-discovery, validation, and execution engine for **Gate USDT-M perpetual futures**. Python computes 100% of market facts, setups, backtests, and Telegram templates deterministically. No LLM narration in runtime outputs.

## Sources of truth

- `PROJECT_PLAN.md`: v2.0 scope, data/strategy/backtest specifications, promotion gates, Forward Proof standard, and phase status (§0).
- `config/costs.gate.yaml`: Gate USDT-M fee, slippage, fill-rule, and cost-gate configuration.
- `.agents/skills/crypto-research-engineer/SKILL.md`: detailed engineering rules. Load it for any engineering task.
- `.agents/skills/socratic-tutor/SKILL.md`: only when the user explicitly asks to be taught or quizzed.

## Non-negotiable rules

1. Never commit, print, or log secrets (`.env`, API keys, bot tokens, credentials).
2. 100% of market numbers, setups, and Telegram outputs come from deterministic Python code.
3. Closed candles only; never use data before its `available_time`; UTC internally.
4. Return `INSUFFICIENT_DATA` instead of guessing or silently repairing data.
5. Indicator and rule outputs are measurements, never success probabilities.
6. Every backtest or ML run must register in the Trial Registry (`trials`). Never claim "proven" or "verified" edge before Forward Proof (§8.3) passes. Every research report (`docs/research/*`) and trials file (`trials*.jsonl`) must be committed in the same PR as the run that produced it; untracked run output files are a rule violation.
7. Automated live execution is prohibited until Forward Proof (§8.3) passes and tax treatment is confirmed.
8. Work one phase at a time against its acceptance criteria; update `PROJECT_PLAN.md` §0 when done.

## Language

Reply to the user in Indonesian. Code, identifiers, docs, and commit messages in English.

## Commands

Runtime: `.venv` (Python 3.14):

- Lint and format: `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
- Types: `.venv/bin/mypy src tests`
- Tests: `.venv/bin/pytest`
- Live network tests (opt-in, never required in CI): `.venv/bin/pytest -m live`
- Config health check: `.venv/bin/crypto-chatbot check-config`
