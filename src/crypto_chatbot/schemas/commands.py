"""Validated argument schemas for personal-mode Telegram commands (v2.0)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator

from crypto_chatbot.market_data.symbols import resolve_default_perp_symbol
from crypto_chatbot.schemas.market import (
    PRIMARY_TIMEFRAMES,
    TRADING_STYLE_ALIASES,
    Timeframe,
)


def _normalize_timeframe(value: object) -> object:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        alias_tf = TRADING_STYLE_ALIASES.get(cleaned)
        if alias_tf is not None:
            return alias_tf.value
        return cleaned
    return value


def _require_primary_tf(value: Timeframe) -> Timeframe:
    if value not in PRIMARY_TIMEFRAMES:
        ordered = sorted(PRIMARY_TIMEFRAMES, key=lambda t: t.duration)
        supported = ", ".join(tf.value for tf in ordered)
        raise ValueError(f"timeframe must be a primary analysis timeframe ({supported})")
    return value


class SetupCommandArgs(BaseModel):
    """Arguments for `/setup <SYMBOL> [TF]`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    timeframe: Timeframe = Timeframe.H4

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("symbol must be a string")
        return resolve_default_perp_symbol(value).canonical_symbol

    @field_validator("timeframe", mode="before")
    @classmethod
    def _validate_timeframe(cls, value: object) -> object:
        return _normalize_timeframe(value)

    @field_validator("timeframe", mode="after")
    @classmethod
    def _require_primary_timeframe(cls, value: Timeframe) -> Timeframe:
        return _require_primary_tf(value)
