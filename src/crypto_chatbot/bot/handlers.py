"""Personal-mode Telegram bot service, PTB handlers, and secret-redacting log filter (v2.0)."""

from __future__ import annotations

import html
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
)

from crypto_chatbot.alerts.config import load_universe
from crypto_chatbot.analysis.forward_proof import (
    evaluate_forward_proof,
    load_frozen_params,
)
from crypto_chatbot.analysis.service import AnalysisService
from crypto_chatbot.bot.access import AccessController
from crypto_chatbot.bot.commands import CommandParseError, parse_setup_args
from crypto_chatbot.bot.templates import (
    render_compact_snapshot,
    render_help_message,
    render_start_message,
    split_telegram_message,
)
from crypto_chatbot.schemas.market import Timeframe
from crypto_chatbot.storage.repositories import AlertRepository, SetupLogRepository

logger = logging.getLogger(__name__)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs configured secret values from messages and args."""

    def __init__(self, secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s and len(s) >= 4)

    def _redact(self, value: object) -> object:
        if not isinstance(value, str):
            return value
        redacted = value
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        if isinstance(record.msg, str):
            record.msg = str(self._redact(record.msg))
        if isinstance(record.args, tuple):
            record.args = tuple(self._redact(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: self._redact(v) for k, v in record.args.items()}
        return True


class BotReply(BaseModel):
    """Single deterministic Telegram reply."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    parse_mode: str = ParseMode.HTML


class BotService:
    """Deterministic personal-mode Telegram command service (v2.0: no LLM, no multi-user)."""

    def __init__(
        self,
        *,
        access: AccessController,
        analysis_service: AnalysisService,
        alert_repository: AlertRepository | None = None,
        setup_repository: SetupLogRepository | None = None,
    ) -> None:
        self._access = access
        self._analysis_service = analysis_service
        self._alert_repository = alert_repository
        self._setup_repository = setup_repository

    def _check_allowed(self, user_id: int | None) -> BotReply | None:
        decision = self._access.check_access(user_id)
        if not decision.allowed:
            if decision.reason == "rate_limited":
                return BotReply(text="Terlalu banyak permintaan dalam 1 menit. Tunggu sebentar.")
            return BotReply(text="Akses ditolak: bot ini hanya untuk penggunaan pribadi.")
        return None

    async def handle_start(self, user_id: int | None) -> BotReply:
        denied = self._check_allowed(user_id)
        if denied is not None:
            return denied
        return BotReply(text=render_start_message())

    async def handle_help(self, user_id: int | None) -> BotReply:
        denied = self._check_allowed(user_id)
        if denied is not None:
            return denied
        return BotReply(text=render_help_message())

    async def handle_setup(self, user_id: int | None, args: Sequence[str]) -> BotReply:
        denied = self._check_allowed(user_id)
        if denied is not None:
            return denied
        try:
            parsed = parse_setup_args(args)
        except CommandParseError as exc:
            return BotReply(text=str(exc))

        try:
            snapshot = await self._analysis_service.analyze(
                parsed.symbol,
                parsed.timeframe,
                persist=True,
            )
        except Exception as exc:
            logger.exception("Setup evaluation failed for %s %s", parsed.symbol, parsed.timeframe)
            return BotReply(
                text=f"Gagal mengambil data setup untuk {html.escape(parsed.symbol)}: "
                f"{html.escape(type(exc).__name__)}"
            )
        return BotReply(text=render_compact_snapshot(snapshot, html_mode=True))

    async def handle_status(self, user_id: int | None) -> BotReply:
        denied = self._check_allowed(user_id)
        if denied is not None:
            return denied

        universe = load_universe()
        now_utc = datetime.now(UTC)
        wib = now_utc + timedelta(hours=7)
        lines = [
            "<b>crypto-chatbot v2.0 — Status</b>",
            f"Waktu: {now_utc.strftime('%Y-%m-%d %H:%M UTC')} / {wib.strftime('%H:%M WIB')}",
            "Venue: Gate USDT-M Perpetual Futures",
            f"Universe aktif: {len(universe)} simbol",
        ]

        frozen_path = Path("frozen_params.json")
        frozen = load_frozen_params(frozen_path) if frozen_path.is_file() else None
        if frozen is not None:
            lines.append(
                f"Baseline V3 freeze: <code>{html.escape(frozen.params_sha256[:12])}</code> "
                f"(sejak {frozen.frozen_at.strftime('%Y-%m-%d')})"
            )
        else:
            lines.append("Baseline V3 freeze: belum dibekukan (jalankan freeze-params v3)")

        if self._alert_repository is not None:
            try:
                latest_run = self._alert_repository.get_latest_completed_run()
                if latest_run is not None:
                    lines.append(
                        f"Alert run terakhir: {html.escape(latest_run.status)} "
                        f"({latest_run.started_at.strftime('%Y-%m-%d %H:%M UTC')}, "
                        f"alerted={latest_run.alerted_count})"
                    )
                else:
                    lines.append("Alert run terakhir: belum ada")
            except Exception as exc:
                lines.append(f"Alert repo error: {html.escape(type(exc).__name__)}")

        return BotReply(text="\n".join(lines))

    async def handle_track(self, user_id: int | None) -> BotReply:
        denied = self._check_allowed(user_id)
        if denied is not None:
            return denied

        if self._setup_repository is None:
            return BotReply(text="Setup ledger repository belum terhubung.")

        lines = ["<b>Forward Ledger &amp; Proof Tracker (v2.0)</b>"]
        frozen_path = Path("frozen_params.json")
        frozen = load_frozen_params(frozen_path) if frozen_path.is_file() else None
        for tf in (Timeframe.H4, Timeframe.M15):
            try:
                records = self._setup_repository.list_recent_setups(timeframe=tf, limit=500)
                if frozen is not None:
                    from crypto_chatbot.analysis.forward_proof import ForwardLedgerEntry

                    entries = [
                        ForwardLedgerEntry(
                            setup_id=r.snapshot_id,
                            timeframe=r.timeframe,
                            emitted_at=r.as_of,
                            settled_at=r.settled_at,
                            filled=not r.outcome_status.startswith("NO_FILL"),
                            params_sha256=r.params_sha256,
                            net_r_1x=r.realized_r,
                        )
                        for r in records
                    ]
                    ev = evaluate_forward_proof(
                        entries,
                        frozen=frozen,
                        timeframe=tf,
                    )
                    exp_part = (
                        f" | exp={ev.expectancy_r_1x:+.3f}R"
                        if ev.expectancy_r_1x is not None
                        else ""
                    )
                    lines.append(
                        f"- <b>{tf.value}</b>: status={html.escape(ev.status)} | "
                        f"settled={ev.eligible_settled_filled}{exp_part}"
                    )
                else:
                    lines.append(f"- <b>{tf.value}</b>: total tercatat={len(records)} (unfrozen)")
            except Exception as exc:
                lines.append(f"- <b>{tf.value}</b>: error ({html.escape(type(exc).__name__)})")
        return BotReply(text="\n".join(lines))

    async def handle_alert_callback(
        self,
        user_id: int | None,
        callback_data: str,
    ) -> str:
        denied = self._check_allowed(user_id)
        if denied is not None:
            return "Akses ditolak."
        if self._setup_repository is None:
            return "Setup repository tidak tersedia."

        parts = callback_data.split(":", 2)
        if len(parts) != 3 or parts[0] != "alert":
            return "Format callback tidak dikenali."
        action, alert_id = parts[1], parts[2]
        action_map: dict[str, Literal["ambil", "skip"]] = {
            "taken": "ambil",
            "ambil": "ambil",
            "skipped": "skip",
            "skip": "skip",
        }
        mapped = action_map.get(action)
        if mapped is None:
            return "Aksi tidak valid."

        try:
            self._setup_repository.record_user_action(alert_id, action=mapped)
        except Exception as exc:
            logger.warning("Failed to record alert callback %s: %s", alert_id, exc)
            return "Gagal menyimpan aksi alert."
        return f"Alert {alert_id[:8]} ditandai: {mapped.upper()}"


async def _send_reply(update: Update, reply: BotReply) -> None:
    if update.effective_message is None:
        return
    for chunk in split_telegram_message(reply.text):
        await update.effective_message.reply_text(
            chunk,
            parse_mode=reply.parse_mode,
            disable_web_page_preview=True,
        )


def register_handlers(
    application: Application[Any, Any, Any, Any, Any, Any],
    service: BotService,
) -> None:
    """Register personal-mode v2.0 Telegram handlers."""

    async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        uid = update.effective_user.id if update.effective_user else None
        await _send_reply(update, await service.handle_start(uid))

    async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        uid = update.effective_user.id if update.effective_user else None
        await _send_reply(update, await service.handle_help(uid))

    async def setup_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        uid = update.effective_user.id if update.effective_user else None
        await _send_reply(update, await service.handle_setup(uid, context.args or ()))

    async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        uid = update.effective_user.id if update.effective_user else None
        await _send_reply(update, await service.handle_status(uid))

    async def track_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        uid = update.effective_user.id if update.effective_user else None
        await _send_reply(update, await service.handle_track(uid))

    async def alert_cb(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        query = update.callback_query
        if query is None:
            return
        uid = update.effective_user.id if update.effective_user else None
        msg = await service.handle_alert_callback(uid, query.data or "")
        await query.answer(msg)

    application.add_handler(CommandHandler("start", start_cmd))
    application.add_handler(CommandHandler("help", help_cmd))
    application.add_handler(CommandHandler("setup", setup_cmd))
    application.add_handler(CommandHandler("status", status_cmd))
    application.add_handler(CommandHandler("track", track_cmd))
    application.add_handler(CallbackQueryHandler(alert_cb, pattern=r"^alert:(taken|skipped):"))
