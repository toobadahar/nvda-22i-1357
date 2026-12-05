#!/usr/bin/env bash
# Send a real test alert through Alertmanager -> Slack and save redacted delivery evidence.
# Usage: bash scripts/force_alert.sh   (stack must be running: docker compose up -d)
set -euo pipefail
OUT=evidence/alert_delivery
mkdir -p "$OUT"
NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
END=$(date -u -d '+10 minutes' +%Y-%m-%dT%H:%M:%SZ)
ALERT='[{"labels":{"alertname":"NvdaForcedTestAlert","severity":"warning","job":"nvda"},
 "annotations":{"summary":"Forced test alert from scripts/force_alert.sh (Alertmanager -> Slack)"},
 "startsAt":"'"$NOW"'","endsAt":"'"$END"'"}]'
docker compose exec -T alertmanager wget -qO- --header 'Content-Type: application/json' \
  --post-data "$ALERT" http://localhost:9093/api/v2/alerts && echo "alert posted at $NOW"
sleep 25   # group_wait 10s + delivery
redact() { sed -E 's#https://hooks\.slack\.com/[^ "]*#[REDACTED_SLACK_WEBHOOK]#g'; }
docker compose exec -T alertmanager wget -qO- http://localhost:9093/api/v2/alerts | redact > "$OUT/alertmanager_alerts.json"
docker compose logs --no-color alertmanager | redact > "$OUT/alertmanager.log"
docker compose exec -T prometheus wget -qO- http://localhost:9090/api/v1/rules | redact > "$OUT/prometheus_rules.json"
grep -iE "notify|error|slack" "$OUT/alertmanager.log" | tail -5 || true
echo "Evidence saved in $OUT. Add a screenshot of the Slack message (hide the webhook) as $OUT/slack.png"
