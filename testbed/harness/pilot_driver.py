#!/usr/bin/env python3
"""Оркестратор пілоту R0 (art2_experiment_design.md, розд. 7, рядок R0).

Факторний план:
  cold (κ=0): image {img_a 300МБ, img_b 700МБ} × β_reg {10, 100 МБ/с}
              × node_class {lightweight, midrange} × 10 повторів  = 80 прогонів
  warm (κ=1): image × node_class × 5 повторів (β_reg не впливає — немає
              реального завантаження; беремо β=off)                = 20 прогонів

Рандомізація: блоки за β_reg (так легше діагностувати дрейф каналу під час
довгого прогону), всередині блоку — випадковий порядок за фіксованим
master-seed (відтворюваність).

Запис у CSV інкрементально, з підтримкою продовження після переривання:
вже наявні run_id у CSV пропускаються.
"""
import csv
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common
from run_trial import run_trial

OUT_CSV = pathlib.Path(__file__).parent / "r0_pilot_raw.csv"
MASTER_SEED = 20260919  # дата фіксації дизайну — довільний, але задокументований

IMAGES = [("img_a", 300), ("img_b", 700)]
NODE_CLASSES = ["lightweight", "midrange"]
BETAS_MBPS = [10, 100]
COLD_REPS = 10
WARM_REPS = 5

# Кожен холодний (κ=0) прогін будує+пушить ЩОЙНО СТВОРЕНИЙ унікальний образ
# (common.build_and_push_fresh) -- інакше диск монотонно росте (реально
# стався "no space left on device" на прогоні #50 ПЕРШОГО реального
# пілоту з цим фіксом; причина була в НЕВИДАЛЕНИХ локальних образах на
# хості -- common.py вже виправлено, але інтервал тут теж зменшено як
# запас міцності). Раз на WIPE_EVERY_N_COLD холодних прогонів
# common.periodic_disk_cleanup() повністю перестворює registry й чистить
# buildkit build-кеш.
WIPE_EVERY_N_COLD = 10


def build_trial_list() -> list[dict]:
    trials = []

    cold_blocks = []
    for beta in BETAS_MBPS:
        block = []
        for image_id, size_mb in IMAGES:
            for node_class in NODE_CLASSES:
                for rep in range(COLD_REPS):
                    block.append({
                        "image_id": image_id, "nominal_size_mb": size_mb,
                        "node_class": node_class, "beta_mbps": beta,
                        "kappa": 0, "repetition": rep,
                    })
        cold_blocks.append((beta, block))

    warm_block = []
    for image_id, size_mb in IMAGES:
        for node_class in NODE_CLASSES:
            for rep in range(WARM_REPS):
                warm_block.append({
                    "image_id": image_id, "nominal_size_mb": size_mb,
                    "node_class": node_class, "beta_mbps": None,
                    "kappa": 1, "repetition": rep,
                })

    rng = random.Random(MASTER_SEED)
    cold_trials = []
    for beta, block in cold_blocks:
        rng.shuffle(block)
        cold_trials.extend(block)
    rng.shuffle(warm_block)

    # ТЕПЛІ прогони -- ПЕРШІ, а не останні (на відміну від попередньої
    # версії): вони потребують статичного img_a:1/img_b:1, опублікованого
    # scripts/02_build_push_images.sh ДО старту пілоту. wipe_registry()
    # знищує саме ці статичні теги разом з усім вмістом контейнера, тож
    # усі теплі прогони мають завершитись ДО першого wipe (який трапляється
    # лише в холодній фазі нижче).
    trials.extend(warm_block)
    trials.extend(cold_trials)

    for i, t in enumerate(trials):
        beta_tag = t["beta_mbps"] if t["beta_mbps"] is not None else "off"
        t["run_id"] = f"{t['image_id']}_{t['node_class']}_b{beta_tag}_k{t['kappa']}_r{t['repetition']}_{i:04d}"
        t["seed"] = MASTER_SEED + i

    return trials


def load_completed_run_ids() -> set[str]:
    """"Виконаним" вважається лише run_id БЕЗ помилки в CSV.

    КРИТИЧНО (знайдено на реальному пілоті R0): попередня версія вважала
    "виконаним" будь-який run_id, що вже є в CSV, НАВІТЬ якщо той рядок --
    помилка. Це означає, що відновлення після переривання (Ctrl+C,
    тимчасова помилка registry/мережі тощо) мовчки ПРОПУСКАЛО всі
    провалені прогони назавжди замість повторити їх. Тепер прогін із
    error у CSV НЕ зараховується як виконаний -- при повторному запуску
    pilot_driver.py сам спробує його знову (у CSV з'явиться ще один
    рядок з тим самим run_id; analyze_pilot.py однаково відфільтровує
    рядки з error, тож дубль не впливає на аналіз)."""
    if not OUT_CSV.exists():
        return set()
    with OUT_CSV.open(newline="") as f:
        return {row["run_id"] for row in csv.DictReader(f) if not row.get("error")}


def main():
    trials = build_trial_list()
    done = load_completed_run_ids()
    print(f"Усього прогонів у плані: {len(trials)}; вже виконано: {len(done)}")

    write_header = not OUT_CSV.exists()
    cold_since_wipe = 0
    with OUT_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=common.CSV_FIELDS)
        if write_header:
            writer.writeheader()

        for i, t in enumerate(trials):
            if t["run_id"] in done:
                continue

            # Знесення registry -- ТІЛЬКИ в холодній фазі (κ=0): кожен
            # холодний прогін сам пушить власний свіжий образ одразу після
            # wipe, тож продовжити можна без жодного ручного втручання.
            if t["kappa"] == 0 and cold_since_wipe >= WIPE_EVERY_N_COLD:
                print(f"== Прибирання диска (registry wipe + build-кеш, "
                      f"кожні {WIPE_EVERY_N_COLD} холодних прогонів) ==")
                common.periodic_disk_cleanup()
                cold_since_wipe = 0

            print(f"[{i + 1}/{len(trials)}] {t['run_id']} ...", end=" ", flush=True)
            t0 = time.monotonic()
            result = run_trial(
                image_id=t["image_id"], nominal_size_mb=t["nominal_size_mb"],
                node_class=t["node_class"], beta_mbps=t["beta_mbps"],
                kappa=t["kappa"], run_id=t["run_id"], repetition=t["repetition"],
                seed=t["seed"],
            )
            elapsed = time.monotonic() - t0
            writer.writerow(result.as_row())
            f.flush()
            status = "OK" if not result.error else f"ПОМИЛКА: {result.error}"
            print(f"{elapsed:.1f}s  {status}")
            if t["kappa"] == 0:
                cold_since_wipe += 1

    print(f"\nГотово. Сирі дані: {OUT_CSV}")
    print("Далі: python3 analyze_pilot.py")


if __name__ == "__main__":
    main()
