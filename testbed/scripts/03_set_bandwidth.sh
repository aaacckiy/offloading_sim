#!/usr/bin/env bash
# Встановлює β_reg (пропускну здатність каналу registry -> вузол) через
# toxiproxy toxic типу "bandwidth" (напрямок downstream = від registry до
# вузла, саме це вимірює модель C_cold у статті 1).
#
# Конвенція одиниць узгоджена з формулою статті 1:
#   β_reg [bytes/s] = 10^6 * β_reg [MB/s]   (десяткові МБ, не MiB)
# Toxiproxy "bandwidth" toxic очікує атрибут rate у КБ/с (десяткові, 1000
# байт) -> rate_kBps = β_MBps * 1000.
#
# Використання: scripts/03_set_bandwidth.sh <β_reg у МБ/с, напр. 10 або 100>
#               scripts/03_set_bandwidth.sh off   (без обмеження — видаляє toxic)
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Використання: $0 <MBps|off>" >&2
  exit 1
fi

TOXIPROXY_API="http://localhost:8474"
PROXY="registry"
TOXIC="bw_limit"

# Видалити попередній toxic (ідемпотентність) — ігноруємо помилку, якщо його не було
curl -fs -X DELETE "${TOXIPROXY_API}/proxies/${PROXY}/toxics/${TOXIC}" >/dev/null 2>&1 || true

if [[ "$1" == "off" ]]; then
  echo "Обмеження пропускної здатності вимкнено (β_reg = необмежено)."
  exit 0
fi

MBPS="$1"
RATE_KBPS=$(python3 -c "print(int(${MBPS} * 1000))")

curl -fs -X POST "${TOXIPROXY_API}/proxies/${PROXY}/toxics" \
  -H 'Content-Type: application/json' \
  -d "{\"name\":\"${TOXIC}\",\"type\":\"bandwidth\",\"stream\":\"downstream\",\"attributes\":{\"rate\":${RATE_KBPS}}}" \
  >/dev/null

echo "β_reg встановлено: ${MBPS} МБ/с (toxiproxy rate=${RATE_KBPS} КБ/с, downstream)."
echo "Перевірка: curl -s ${TOXIPROXY_API}/proxies/${PROXY}/toxics | python3 -m json.tool"
