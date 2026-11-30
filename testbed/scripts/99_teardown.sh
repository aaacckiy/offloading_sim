#!/usr/bin/env bash
# Повне знесення стенду (кластер + registry + toxiproxy). Дані registry-data
# (volume) лишаються — видалити вручну: docker volume rm registry-data
set -euo pipefail
k3d cluster delete edgecloud || true
docker rm -f registry toxiproxy 2>/dev/null || true
echo "Стенд знесено. Образи в registry-data (docker volume) збережено."
