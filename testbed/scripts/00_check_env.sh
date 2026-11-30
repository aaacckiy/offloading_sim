#!/usr/bin/env bash
# Перевірка наявності інструментів перед розгортанням стенду.
# Запускати всередині Linux-VM (Multipass/UTM), НЕ напряму на macOS 12.7.6 —
# Docker Desktop підтримує лише поточну і дві попередні версії macOS, тож
# сумісність із 12.7.6 не гарантована. Деталі — у README.md, розділ 1.
set -euo pipefail

fail=0

check() {
  local name="$1"; shift
  if command -v "$1" >/dev/null 2>&1; then
    echo "[ok]   $name: $("$1" version 2>/dev/null | head -n1 || echo "знайдено")"
  else
    echo "[MISS] $name не знайдено в PATH"
    fail=1
  fi
}

echo "== Перевірка середовища =="
check docker docker
check k3d k3d
check kubectl kubectl
check curl curl
check python3 python3

if [[ "$fail" -eq 1 ]]; then
  cat <<'EOF'

Відсутні залежності. Орієнтовно для Ubuntu всередині VM:
  curl -fsSL https://get.docker.com | sh
  curl -s https://raw.githubusercontent.com/k3d-io/k3d/main/install.sh | bash
  curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl" \
    && chmod +x kubectl && sudo mv kubectl /usr/local/bin/
EOF
  exit 1
fi

echo
echo "== Перевірка вільного диска (потрібно орієнтовно 20+ ГБ) =="
df -h / || true

echo
echo "Середовище готове. Далі: scripts/01_setup_cluster.sh"
