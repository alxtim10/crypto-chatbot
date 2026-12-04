#!/usr/bin/env bash
# Generate & install systemd units for crypto-chatbot v2.0 (alert + 24/7 WS recorder mode).
# Usage: sudo deploy/gen-systemd.sh
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_USER="$(stat -c %U "$APP_DIR")"
UNIT_DIR=/etc/systemd/system

mkdir -p "$APP_DIR/data/backups" "$APP_DIR/data/raw/gate/ws"

# name | OnCalendar (UTC) | command (in deploy/bin)
JOBS=(
  "recorder-watchdog|*:00/2:00|cc check-recorder --out-dir data/raw/gate/ws --max-stale-sec 300 --notify-telegram"
  "alerts|00/4:00:30|cc alerts run"
  "digest|*-*-* 00:05:00|cc alerts digest"
  "gate-snapshot|*-*-* 00:10:00|cc gate-snapshot"
  "backup|*-*-* 18:30:00|cc backup-db data/backups/latest.dump"
)

cat > "$UNIT_DIR/cc-recorder.service" <<EOF
[Unit]
Description=crypto-chatbot 24/7 Gate USDT-M WebSocket & contract_stats recorder (R-01)
After=network-online.target postgresql.service
Wants=network-online.target

[Service]
User=$APP_USER
WorkingDirectory=$APP_DIR
EnvironmentFile=$APP_DIR/.env
ExecStart=$APP_DIR/deploy/bin/cc record-gate-ws --top-n 15 --obu-level 20 --flush-interval 30 --deadman-timeout 300 --out-dir data/raw/gate/ws
Restart=always
RestartSec=5
StartLimitIntervalSec=0

[Install]
WantedBy=multi-user.target
EOF

cat > "$UNIT_DIR/cc-bot.service" <<EOF
[Unit]
Description=crypto-chatbot telegram bot (v2.0 alert + query mode)
After=network-online.target postgresql.service
Wants=network-online.target

[Service]
User=$APP_USER
WorkingDirectory=$APP_DIR
EnvironmentFile=$APP_DIR/.env
ExecStart=$APP_DIR/deploy/bin/cc run-bot
Restart=always
RestartSec=5
StartLimitIntervalSec=0

[Install]
WantedBy=multi-user.target
EOF

for job in "${JOBS[@]}"; do
  IFS='|' read -r name cal cmd <<< "$job"
  cat > "$UNIT_DIR/cc-$name.service" <<EOF
[Unit]
Description=crypto-chatbot $name
After=network-online.target postgresql.service
Wants=network-online.target

[Service]
Type=oneshot
User=$APP_USER
WorkingDirectory=$APP_DIR
EnvironmentFile=$APP_DIR/.env
ExecStart=$APP_DIR/deploy/bin/$cmd
Nice=5
TimeoutStartSec=4min
EOF
  cat > "$UNIT_DIR/cc-$name.timer" <<EOF
[Unit]
Description=crypto-chatbot $name timer

[Timer]
OnCalendar=$cal UTC
Persistent=true
AccuracySec=1s

[Install]
WantedBy=timers.target
EOF
done

systemctl daemon-reload
systemctl enable --now cc-recorder.service cc-bot.service
for job in "${JOBS[@]}"; do systemctl enable --now "cc-${job%%|*}.timer"; done
systemctl list-units 'cc-*.service' --no-pager
systemctl list-timers 'cc-*' --no-pager
