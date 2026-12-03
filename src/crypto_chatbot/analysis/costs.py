"""Gate USDT-M cost model loader (`config/costs.gate.yaml`, PROJECT_PLAN §6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from crypto_chatbot.alerts.config import _find_config_file, _parse_simple_yaml
from crypto_chatbot.schemas.ml import CostAssumptions

DEFAULT_GATE_COSTS_PATH = Path("config/costs.gate.yaml")


class GateCostConfig(BaseModel):
    """Typed Gate USDT-M futures cost model parsed from `config/costs.gate.yaml`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    venue: str = "gate_futures_usdt"
    fee_maker: float = Field(default=0.0002, ge=0.0)
    fee_taker: float = Field(default=0.0005, ge=0.0)
    slippage_taker_bps_default: float = Field(default=3.0, ge=0.0)
    slippage_model: str = "book_depth"
    maker_fill_rule: str = "trade_through_1_tick"
    funding: str = "signed_historical"
    cost_multipliers: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)
    max_exec_cost_r: float = Field(default=0.15, gt=0.0)

    @property
    def maker_bps(self) -> float:
        return self.fee_maker * 10_000.0

    @property
    def taker_bps(self) -> float:
        return self.fee_taker * 10_000.0

    @property
    def worst_round_trip_bps(self) -> float:
        return self.maker_bps + self.taker_bps + self.slippage_taker_bps_default

    @property
    def tp_round_trip_bps(self) -> float:
        return 2.0 * self.maker_bps

    @property
    def min_sl_pct_implied(self) -> float:
        return ((self.worst_round_trip_bps / 10_000.0) / self.max_exec_cost_r) * 100.0

    def to_cost_assumptions(self) -> CostAssumptions:
        """Build `CostAssumptions(execution_style='gate_limit')` from YAML config."""
        return CostAssumptions(
            fee_bps_per_side=self.taker_bps,
            maker_fee_bps_per_side=self.maker_bps,
            spread_bps=0.0,
            slippage_bps=self.slippage_taker_bps_default,
            funding_bps_per_24h=0.0,
            execution_style="gate_limit",
        )


def load_gate_cost_config(path: Path | str | None = None) -> GateCostConfig:
    """Load `GateCostConfig` from YAML file (defaults to `config/costs.gate.yaml`)."""
    target = Path(path) if path is not None else DEFAULT_GATE_COSTS_PATH
    resolved = _find_config_file(target)
    if resolved is None:
        return GateCostConfig()

    raw: dict[str, Any] = _parse_simple_yaml(resolved.read_text(encoding="utf-8"))
    fee_raw = raw.get("fee")
    slip_raw = raw.get("slippage")
    fee_block: dict[str, Any] = fee_raw if isinstance(fee_raw, dict) else {}
    slip_block: dict[str, Any] = slip_raw if isinstance(slip_raw, dict) else {}
    mult_raw = raw.get("cost_multipliers")
    if isinstance(mult_raw, (list, tuple)) and mult_raw:
        multipliers = tuple(float(x) for x in mult_raw)
    else:
        multipliers = (1.0, 1.25, 1.5, 2.0)

    return GateCostConfig(
        venue=str(raw.get("venue", "gate_futures_usdt")),
        fee_maker=float(fee_block.get("maker", 0.0002)),
        fee_taker=float(fee_block.get("taker", 0.0005)),
        slippage_taker_bps_default=float(slip_block.get("taker_bps_default", 3.0)),
        slippage_model=str(slip_block.get("model", "book_depth")),
        maker_fill_rule=str(raw.get("maker_fill_rule", "trade_through_1_tick")),
        funding=str(raw.get("funding", "signed_historical")),
        cost_multipliers=multipliers,
        max_exec_cost_r=float(raw.get("max_exec_cost_r", 0.15)),
    )
