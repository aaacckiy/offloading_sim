#!/usr/bin/env bash
# Збирає й публікує статичний ("теплий", tag=1) каталог образів серії R1
# (5 розмірів: 100/300/500/700/1000 МБ, art2_experiment_design.md п. 14.3)
# у локальному registry через toxiproxy (localhost:5050) -- так само, як
# 02_build_push_images.sh для R0, лише узагальнено на весь каталог.
#
# Передумова: images/Dockerfile.imgNNN згенеровані --
#   python3 images/generate_dockerfiles.py
#
# Якщо push провалиться з помилкою TLS/http: додати до Docker daemon.json
# ("insecure-registries": ["localhost:5050"]) і перезапустити Docker.
set -euo pipefail
cd "$(dirname "$0")/.."

# Каталог R1. ТРИМАТИ СИНХРОННИМ з SIZES_MB у images/generate_dockerfiles.py
# і harness/r1_driver.py -- це той самий список розмірів у трьох місцях
# навмисно (генератор, driver, цей скрипт), бо кожне має власну мову
# (Python/Python/Bash) і спільний конфіг-файл додав би зайву складність
# для разового (на весь експеримент) каталогу з 5 елементів.
SIZES=(100 300 500 700 1000)

REGISTRY_HOST="localhost:5050"
NODE_REGISTRY_HOST="toxiproxy:5050"

for f in images/Dockerfile.img*; do
  [[ -e "$f" ]] || { echo "ПОМИЛКА: не знайдено жодного images/Dockerfile.img* -- спершу: python3 images/generate_dockerfiles.py" >&2; exit 1; }
  break
done

build_and_push() {
  local size_mb="$1"
  local name="img${size_mb}"
  local dockerfile="Dockerfile.${name}"
  local ref="${REGISTRY_HOST}/${name}:1"
  if [[ ! -f "images/${dockerfile}" ]]; then
    echo "ПОМИЛКА: images/${dockerfile} не знайдено. Запустіть: python3 images/generate_dockerfiles.py" >&2
    exit 1
  fi
  echo "== Збірка ${ref} (${size_mb} МБ) =="
  docker build -f "images/${dockerfile}" -t "${ref}" images/
  echo "== Публікація ${ref} =="
  docker push "${ref}"
  echo "   digest: $(docker inspect --format='{{index .RepoDigests 0}}' "${ref}" 2>/dev/null || echo "н/д (перевірити вручну)")"
}

for size_mb in "${SIZES[@]}"; do
  build_and_push "${size_mb}"
done

echo
echo "== Перевірка наскрізної прохідності: тестовий pull на кожному класі вузла =="
for size_mb in "${SIZES[@]}"; do
  name="img${size_mb}"
  for agent in agent-0 agent-1; do
    docker exec "k3d-edgecloud-${agent}" crictl pull "${NODE_REGISTRY_HOST}/${name}:1" >/dev/null
    docker exec "k3d-edgecloud-${agent}" crictl rmi "${NODE_REGISTRY_HOST}/${name}:1" >/dev/null
  done
  echo "  OK: ${name} тягнеться й видаляється на обох вузлах"
done

echo
echo "Каталог R1 опубліковано (${#SIZES[@]} образів: ${SIZES[*]} МБ)."
echo "Далі: перевірити harness/r1_driver.py (MASTER_SEED, WIPE_EVERY_N_COLD) і запустити:"
echo "  cd harness && caffeinate -s python3 r1_driver.py   # на macOS-хості Multipass VM через ssh -- caffeinate ЗОВНІ ssh-сесії, на самому Mac"
