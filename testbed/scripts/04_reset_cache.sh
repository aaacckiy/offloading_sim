#!/usr/bin/env bash
# Скидає (κ=0) або прогріває (κ=1) кеш образу на конкретному вузлі k3d.
#
# Використання:
#   scripts/04_reset_cache.sh cold agent-0 img_a:1
#   scripts/04_reset_cache.sh warm agent-1 img_b:1
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Використання: $0 <cold|warm> <agent-0|agent-1> <image:tag>" >&2
  exit 1
fi

MODE="$1"
AGENT="$2"
IMAGE_REF="toxiproxy:5050/$3"
CONTAINER="k3d-edgecloud-${AGENT}"

case "$MODE" in
  cold)
    # Ідемпотентно: якщо образу й так немає в кеші, crictl rmi поверне
    # помилку "not found" — не фатально для скидання.
    docker exec "${CONTAINER}" crictl rmi "${IMAGE_REF}" 2>/dev/null || true
    # Перевірка, що образу дійсно немає:
    if docker exec "${CONTAINER}" crictl images -o json 2>/dev/null | grep -q "${IMAGE_REF}"; then
      echo "ПОМИЛКА: ${IMAGE_REF} досі в кеші ${CONTAINER} після rmi" >&2
      exit 1
    fi
    echo "cold: ${IMAGE_REF} видалено з ${CONTAINER}"
    ;;
  warm)
    docker exec "${CONTAINER}" crictl pull "${IMAGE_REF}" >/dev/null
    echo "warm: ${IMAGE_REF} прогріто на ${CONTAINER}"
    ;;
  *)
    echo "Невідомий режим: ${MODE} (очікується cold|warm)" >&2
    exit 1
    ;;
esac
