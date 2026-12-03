"""Command argument parsers for personal-mode Telegram bot (v2.0)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError

from crypto_chatbot.market_data.symbols import SymbolError
from crypto_chatbot.schemas.commands import SetupCommandArgs
from crypto_chatbot.schemas.market import PRIMARY_TIMEFRAMES


class CommandParseError(ValueError):
    """Raised when command arguments fail deterministic validation."""


def _supported_tf_text() -> str:
    ordered = sorted(PRIMARY_TIMEFRAMES, key=lambda tf: tf.duration)
    return ", ".join(tf.value for tf in ordered)


def parse_setup_args(args: Sequence[str]) -> SetupCommandArgs:
    """Parse `/setup <SYMBOL> [TF=4h]` into validated `SetupCommandArgs`."""
    tokens = [token.strip() for token in args if token.strip()]
    if not tokens:
        raise CommandParseError(
            "Format: /setup &lt;SIMBOL&gt; [TF]. "
            f"Contoh: /setup BTC 4h (TF: {_supported_tf_text()})."
        )
    if len(tokens) > 2:
        raise CommandParseError("Terlalu banyak argumen. Contoh: /setup BTC 4h")

    symbol = tokens[0]
    timeframe = tokens[1] if len(tokens) == 2 else "4h"
    try:
        return SetupCommandArgs.model_validate({"symbol": symbol, "timeframe": timeframe})
    except (ValidationError, SymbolError, ValueError) as exc:
        raise CommandParseError(
            f"Argumen tidak valid ({exc}). Gunakan: /setup &lt;SIMBOL&gt; [{_supported_tf_text()}]"
        ) from None
