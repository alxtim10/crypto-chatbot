"""PostgreSQL engine creation and schema initialization."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, text

from crypto_chatbot.storage.models import Base


def create_db_engine(database_url: str) -> Engine:
    """Create a synchronous SQLAlchemy PostgreSQL engine."""
    if not database_url.startswith("postgresql"):
        raise ValueError("database_url must be a PostgreSQL URL (postgresql+psycopg://...)")
    return create_engine(database_url, pool_pre_ping=True)


def init_db(engine: Engine) -> None:
    """Create tables registered on `Base.metadata` and ensure backwards-compatible columns."""
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "ALTER TABLE market_candles "
                "ADD COLUMN IF NOT EXISTS raw_contracts DOUBLE PRECISION;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE market_candles "
                "ADD COLUMN IF NOT EXISTS taker_buy_base_volume DOUBLE PRECISION;"
            )
        )
        conn.execute(
            text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS market_type VARCHAR(16);")
        )
        conn.execute(
            text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS params_sha256 VARCHAR(64);")
        )
        conn.execute(
            text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS user_action VARCHAR(16);")
        )
        conn.execute(
            text(
                "ALTER TABLE trade_setups "
                "ADD COLUMN IF NOT EXISTS user_action_at TIMESTAMP WITH TIME ZONE;"
            )
        )
        conn.execute(
            text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS telegram_chat_id BIGINT;")
        )
        conn.execute(
            text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS telegram_message_id BIGINT;")
        )
        conn.execute(
            text(
                "ALTER TABLE alert_runs "
                "ADD COLUMN IF NOT EXISTS armed_count INTEGER NOT NULL DEFAULT 0;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE alert_runs "
                "ADD COLUMN IF NOT EXISTS expired_count INTEGER NOT NULL DEFAULT 0;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE alert_runs "
                "ADD COLUMN IF NOT EXISTS stage_failures JSONB NOT NULL DEFAULT '{}'::jsonb;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE alert_symbol_states "
                "ADD COLUMN IF NOT EXISTS armed_direction VARCHAR(16);"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE alert_symbol_states "
                "ADD COLUMN IF NOT EXISTS armed_at TIMESTAMP WITH TIME ZONE;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE alert_symbol_states "
                "ADD COLUMN IF NOT EXISTS armed_expires_at TIMESTAMP WITH TIME ZONE;"
            )
        )
        conn.execute(
            text("ALTER TABLE alert_symbol_states ADD COLUMN IF NOT EXISTS armed_setup_json JSONB;")
        )
        conn.execute(
            text(
                "ALTER TABLE alert_symbol_states "
                "ADD COLUMN IF NOT EXISTS last_stage_failed VARCHAR(32);"
            )
        )
        conn.execute(
            text("ALTER TABLE alert_symbol_states ADD COLUMN IF NOT EXISTS last_stage_reason TEXT;")
        )
        conn.execute(text("ALTER TABLE llm_interactions ALTER COLUMN snapshot_id DROP NOT NULL;"))
        conn.execute(
            text("ALTER TABLE llm_interactions ADD COLUMN IF NOT EXISTS layer VARCHAR(32);")
        )
        conn.execute(
            text(
                "ALTER TABLE llm_interactions "
                "ADD COLUMN IF NOT EXISTS detected_symbol VARCHAR(128);"
            )
        )
        conn.execute(
            text("ALTER TABLE llm_interactions ADD COLUMN IF NOT EXISTS intent VARCHAR(64);")
        )
        conn.execute(
            text(
                "ALTER TABLE llm_interactions ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE llm_interactions "
                "ADD COLUMN IF NOT EXISTS fallback_reason VARCHAR(128);"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE llm_interactions "
                "ADD COLUMN IF NOT EXISTS guard_violations JSONB NOT NULL DEFAULT '[]'::jsonb;"
            )
        )
        # SC-01 / SC-07: strategy separation and scalp telemetry columns
        conn.execute(
            text(
                "ALTER TABLE trade_setups "
                "ADD COLUMN IF NOT EXISTS strategy VARCHAR(32) NOT NULL DEFAULT 'swing_mtf';"
            )
        )
        conn.execute(text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS mode VARCHAR(32);"))
        conn.execute(
            text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS cost_bps DOUBLE PRECISION;")
        )
        conn.execute(
            text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS cost_pct_r DOUBLE PRECISION;")
        )
        conn.execute(text("ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS features_json JSONB;"))
        conn.execute(
            text(
                "ALTER TABLE alert_runs "
                "ADD COLUMN IF NOT EXISTS strategy VARCHAR(32) NOT NULL DEFAULT 'swing_mtf';"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE alerts "
                "ADD COLUMN IF NOT EXISTS strategy VARCHAR(32) NOT NULL DEFAULT 'swing_mtf';"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE alert_symbol_states "
                "ADD COLUMN IF NOT EXISTS strategy VARCHAR(32) NOT NULL DEFAULT 'swing_mtf';"
            )
        )
        # N-08: allow SR_UNKNOWN trials with null n_obs, explicit status, and flags
        conn.execute(text("ALTER TABLE trials ALTER COLUMN n_obs DROP NOT NULL;"))
        conn.execute(text("ALTER TABLE trials ADD COLUMN IF NOT EXISTS status VARCHAR(32);"))
        conn.execute(
            text(
                "ALTER TABLE trials "
                "ADD COLUMN IF NOT EXISTS flags JSONB NOT NULL DEFAULT '[]'::jsonb;"
            )
        )
