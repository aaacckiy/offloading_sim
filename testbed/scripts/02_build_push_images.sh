#!/usr/bin/env bash
# Збирає синтетичні образи img_a (~300 МБ) та img_b (~700 МБ) і публікує їх
# у локальному registry через toxiproxy (localhost:5050), оскільки Docker
# за замовчуванням дозволяє HTTP (без TLS) саме для хоста "localhost".
#
# Якщо push провалиться з помилкою TLS/http: додати до Docker daemon.json
# ("insecure-registries": ["localhost:5050"]) і перезапустити Docker.
set -euo pipefail
cd "$(dirname "$0")/.."

# УВАГА: два різні імена того самого слухача toxiproxy (localhost:5050),
# бо резолвляться з різних мережевих просторів імен:
#   - з хоста (docker build/push)      -> localhost:5050 (опублікований порт)
#   - зсередини k3d-вузлів (crictl, k8s Pod image:) -> toxiproxy:5050
#     (DNS-ім'я контейнера toxiproxy в docker-мережі кластера; саме це ім'я
#     задеклароване як insecure-mirror у registries.yaml). Переплутати їх —
#     найчастіша причина "ImagePullBackOff" на цьому стенді.
REGISTRY_HOST="localhost:5050"
NODE_REGISTRY_HOST="toxiproxy:5050"

build_and_push() {
  local name="$1" dockerfile="$2"
  local ref="${REGISTRY_HOST}/${name}:1"
  echo "== Збірка ${ref} =="
  docker build -f "images/${dockerfile}" -t "${ref}" images/
  echo "== Публікація ${ref} =="
  docker push "${ref}"
  echo "   digest: $(docker inspect --format='{{index .RepoDigests 0}}' "${ref}" 2>/dev/null || echo "н/д (перевірити вручну)")"
}

build_and_push img_a Dockerfile.img_a
build_and_push img_b Dockerfile.img_b

echo
echo "== Перевірка наскрізної прохідності: тестовий pull на agent-0 =="
docker exec k3d-edgecloud-agent-0 crictl pull "${NODE_REGISTRY_HOST}/img_a:1"
docker exec k3d-edgecloud-agent-0 crictl rmi "${NODE_REGISTRY_HOST}/img_a:1"
echo "OK: вузол здатен тягнути образ через toxiproxy і видаляти його з кешу."
echo "   Використовуйте '${NODE_REGISTRY_HOST}/<img>:<tag>' у specs подів (НЕ ${REGISTRY_HOST})."
echo
echo "Образи опубліковано. Далі: перевірити scripts/03_set_bandwidth.sh і запустити пілот harness/pilot_driver.py"
