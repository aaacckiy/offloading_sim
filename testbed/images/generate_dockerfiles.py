#!/usr/bin/env python3
"""Генерує Dockerfile.imgNNN для каталогу образів серії R1
(art2_experiment_design.md, п. 14.3: 5 розмірів 100/300/500/700/1000 МБ,
фіксовано 3 шари на образ, щоб ізольовано оцінити залежність r_unpack(k)
від розміру без змішування з ефектом кількості шарів — див. п. 5.3).

Запуск (без аргументів -- генерує весь затверджений каталог R1):
    python3 images/generate_dockerfiles.py

Лише стандартна бібліотека -- узгоджено з рештою harness (без pip install
у свіжій VM).
"""
from __future__ import annotations

import pathlib

IMAGES_DIR = pathlib.Path(__file__).resolve().parent

# Затверджений каталог R1 (п. 14.3). Зберігайте синхронізованим зі списком
# SIZES_MB у harness/r1_driver.py -- це єдине джерело правди для розмірів;
# r1_driver.py використовує image_id за тим самим правилом (f"img{size}").
SIZES_MB = [100, 300, 500, 700, 1000]
N_LAYERS = 3


def image_id_for(size_mb: int) -> str:
    return f"img{size_mb}"


def split_layers(total_mb: int, n_layers: int) -> list[int]:
    """Ділить total_mb на n_layers цілих частин, що в сумі дають рівно
    total_mb (залишок додається до останнього шару)."""
    base = total_mb // n_layers
    parts = [base] * n_layers
    parts[-1] += total_mb - base * n_layers
    return parts


def dockerfile_content(image_id: str, size_mb: int) -> str:
    layers = split_layers(size_mb, N_LAYERS)
    dd_lines = " && \\\n    ".join(
        f"dd if=/dev/urandom of=/blob_{i+1}.bin bs=1M count={mb} 2>/dev/null"
        for i, mb in enumerate(layers)
    )
    return f"""# Синтетичний образ {image_id}: номінальний розмір {size_mb} МБ, {N_LAYERS} шари
# (шари: {", ".join(f"{mb}МБ" for mb in layers)}).
#
# Згенеровано generate_dockerfiles.py -- НЕ редагувати вручну, редагувати
# SIZES_MB у цьому скрипті (і синхронно SIZES_MB у harness/r1_driver.py).
#
# КРИТИЧНО: дані з /dev/urandom, а не з нулів/dd .../dev/zero -- registry
# зберігає й передає шари у СТИСНЕНОМУ (gzip) вигляді, і нульові/розріджені
# файли стискаються в десятки-сотні разів, що зробить пілот безглуздим
# (образ "{size_mb} МБ" прокачається за частки секунди незалежно від
# β_reg). /dev/urandom дає практично нестисливі дані -- як і реальні
# стиснені бінарні шари (ваги моделей, скомпільований код тощо).
FROM busybox:stable

RUN {dd_lines}

LABEL testbed.nominal_size_mb="{size_mb}"
LABEL testbed.image_id="{image_id}"

CMD ["sh", "-c", "echo __START__ $(date -u +%s.%N); sleep ${{SLEEP_SECONDS:-3}}; echo __DONE__ $(date -u +%s.%N)"]
"""


def main() -> None:
    for size_mb in SIZES_MB:
        image_id = image_id_for(size_mb)
        path = IMAGES_DIR / f"Dockerfile.{image_id}"
        content = dockerfile_content(image_id, size_mb)
        path.write_text(content, encoding="utf-8")
        layers = split_layers(size_mb, N_LAYERS)
        print(f"[ok] {path.name}  ({image_id}, {size_mb} МБ, шари={layers})")
    print(f"\nЗгенеровано {len(SIZES_MB)} Dockerfile.* у {IMAGES_DIR}")
    print("Перевірте вручну, потім: scripts/02b_build_push_images_r1.sh")


if __name__ == "__main__":
    main()
