#!/usr/bin/env bash
# Розгортає k3d-кластер (1 server + 2 agent-вузли), локальний registry і
# toxiproxy для керованого троттлінгу каналу registry -> вузол (β_reg).
#
# Топологія пілоту R0 (п.7 art2_experiment_design.md):
#   agent-0 = клас "Lightweight", agent-1 = клас "Mid-range"
# Обмеження CPU/RAM — пілотна апроксимація, не точне відображення MIPS із
# статті 1 (не критично для R0: мета пілоту — дисперсія й коректність
# збору подій, а не точність обчислювальної моделі).
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=edgecloud
NETWORK="k3d-${CLUSTER}"

if k3d cluster list 2>/dev/null | grep -q "^${CLUSTER}\b"; then
  echo "Кластер ${CLUSTER} вже існує — пропускаю створення. Для перестворення: scripts/99_teardown.sh"
else
  echo "== Створення кластера ${CLUSTER} (1 server + 2 agents) =="
  k3d cluster create "${CLUSTER}" \
    --agents 2 \
    --registry-config registries.yaml \
    --wait
fi

echo "== Застосування ресурсних обмежень на agent-вузлах (апроксимація класів) =="
docker update --cpus 1 --memory 2g --memory-swap 2g "k3d-${CLUSTER}-agent-0" >/dev/null
docker update --cpus 2 --memory 4g --memory-swap 4g "k3d-${CLUSTER}-agent-1" >/dev/null
echo "agent-0 (Lightweight): 1 CPU / 2 GB"
echo "agent-1 (Mid-range):   2 CPU / 4 GB"

if ! docker network inspect "${NETWORK}" >/dev/null 2>&1; then
  echo "ПОМИЛКА: docker-мережа ${NETWORK} не знайдена. k3d мав створити її автоматично." >&2
  exit 1
fi

echo "== Запуск registry =="
# Порт 5001 -- ПРЯМИЙ доступ до registry з хоста, В ОБХІД toxiproxy.
# Потрібен для фіксу вимірювання холодного старту (п. "Чому прямий порт
# 5001" у README): кожен холодний (κ=0) прогін будує й пушить ЗАВЖДИ
# унікальний, щойно згенерований образ (--no-cache), і ця підготовка НЕ
# повинна потрапляти під троттлінг β_reg -- інакше сам push вимірювався б
# як частина "мережевого" часу. Вимірюваний pull усередині кластера й
# надалі йде ТІЛЬКИ через toxiproxy:5050 (registries.yaml), порт 5001
# вузли взагалі не бачать.
# --restart unless-stopped -- щоб контейнер переживав перезапуск/сон VM
# (на відміну від k3d-контейнерів, для яких це вже дефолт; без цього
# прапора registry й toxiproxy лишались Exited після restart VM).
if ! docker ps -a --format '{{.Names}}' | grep -q '^registry$'; then
  docker volume create registry-data >/dev/null
  docker run -d --name registry \
    --network "${NETWORK}" \
    --restart unless-stopped \
    -v registry-data:/var/lib/registry \
    -p 5001:5000 \
    registry:2
else
  docker start registry >/dev/null 2>&1 || true
fi

echo "== Запуск toxiproxy =="
if ! docker ps -a --format '{{.Names}}' | grep -q '^toxiproxy$'; then
  docker run -d --name toxiproxy \
    --network "${NETWORK}" \
    --restart unless-stopped \
    -p 8474:8474 \
    -p 5050:5050 \
    ghcr.io/shopify/toxiproxy:2.9.0
else
  docker start toxiproxy >/dev/null 2>&1 || true
fi

echo "== Очікування готовності toxiproxy API =="
for i in $(seq 1 30); do
  if curl -fs http://localhost:8474/version >/dev/null 2>&1; then break; fi
  sleep 1
  if [[ "$i" -eq 30 ]]; then echo "ПОМИЛКА: toxiproxy API не відповідає" >&2; exit 1; fi
done

echo "== Реєстрація проксі registry (toxiproxy) =="
# Видаляємо попередній проксі, якщо існує (ідемпотентність повторного запуску)
curl -fs -X DELETE "http://localhost:8474/proxies/registry" >/dev/null 2>&1 || true
curl -fs -X POST http://localhost:8474/proxies \
  -H 'Content-Type: application/json' \
  -d '{"name":"registry","listen":"0.0.0.0:5050","upstream":"registry:5000","enabled":true}' \
  >/dev/null
echo "toxiproxy proxy 'registry' слухає :5050 -> registry:5000"

echo
echo "Стенд готовий. Образи: scripts/02_build_push_images.sh"
echo "Вузли:   kubectl get nodes -o wide"
echo "Перевірка проксі: curl -s http://localhost:8474/proxies/registry | python3 -m json.tool"
echo "Прямий (нетроттлений) порт registry для build/push холодних прогонів: localhost:5001"
