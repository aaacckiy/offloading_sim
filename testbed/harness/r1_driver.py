#!/usr/bin/env python3
"""Оркестратор серії R1 (art2_experiment_design.md, п. 14.3 -- затверджено
2026-11-24, повний варіант обсягу).

Факторний план:
  cold (κ=0): image {img100,img300,img500,img700,img1000}
              × β_reg {10, 25, 100 МБ/с}
              × node_class {lightweight, midrange} × 20 повторів
              = 5 × 3 × 2 × 20 = 600 прогонів
  warm (κ=1): image × node_class × 8 повторів (β_reg не впливає — немає
              реального завантаження; беремо β=off)
              = 5 × 2 × 8 = 80 прогонів

Відмінності від pilot_driver.py (R0):
  - 5 розмірів образу (100/300/500/700/1000 МБ) замість 2 (300/700);
  - 3 рівні β_reg (додано 25 МБ/с) замість 2 (10/100);
  - R=20 холодних / 8 теплих замість 10/5;
  - WIPE_EVERY_N_COLD=8 замість 10 (більші образи -> швидше заповнення
    диска registry між знесеннями, див. нижче);
  - MASTER_SEED зафіксовано на дату затвердження плану R1 (2026-11-24), а
    НЕ на дату пілоту R0 -- коректно для окремого (хоч і залежного) плану
    рандомізації.

Передумови перед запуском:
  1. python3 images/generate_dockerfiles.py
  2. scripts/02b_build_push_images_r1.sh
  3. Хост (MacBook) не повинен засинати протягом ≈19-20 год: `caffeinate -s`
     або вимкнути сон у Налаштуваннях -> Екран (живлення від мережі).

Рандомізація: блоки за β_reg (легше діагностувати дрейф каналу під час
довгого прогону), всередині блоку — випадковий порядок за фіксованим
master-seed (відтворюваність).

Запис у CSV інкрементально, з підтримкою продовження після переривання:
вже наявні run_id у CSV пропускаються (рядки з error НЕ зараховуються як
виконані — вони будуть повторені, як і в pilot_driver.py).
"""
import csv
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common
from run_trial import run_trial

OUT_CSV = pathlib.Path(__file__).parent / "r1_raw.csv"
MASTER_SEED = 20261124  # дата затвердження плану R1 (п. 14.3) -- довільний, але задокументований

# ТРИМАТИ СИНХРОННИМ з images/generate_dockerfiles.py::SIZES_MB і
# scripts/02b_build_push_images_r1.sh::SIZES.
SIZES_MB = [100, 300, 500, 700, 1000]
IMAGES = [(f"img{size}", size) for size in SIZES_MB]

NODE_CLASSES = ["lightweight", "midrange"]
BETAS_MBPS = [10, 25, 100]
COLD_REPS = 20
WARM_REPS = 8

# Раз на WIPE_EVERY_N_COLD холодних прогонів common.periodic_disk_cleanup()
# повністю перестворює registry й чистить buildkit build-кеш (build-кеш
# додатково чиститься і після КОЖНОГО холодного прогону всередині
# common.build_and_push_fresh -- це лише про об'єм самого тому registry
# між повними перествореннями). Знижено з 10 (R0, середній образ ~500МБ)
# до 8 для R1: середній образ каталогу R1 теж ~520МБ ((100+300+500+700+
# 1000)/5), АЛЕ рандомізація всередині блоку β може випадково зібрати
# кілька прогонів img1000 поспіль (гірший випадок: 8×1000МБ=8ГБ між
# знесеннями замість теоретичних 10×520МБ≈5.2ГБ) -- менший інтервал дає
# більший запас міцності для VM з рекомендованих 60ГБ диска.
WIPE_EVERY_N_COLD = 8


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

    # ТЕПЛІ прогони -- ПЕРШІ (як у pilot_driver.py): вони потребують
    # статичних imgNNN:1, опублікованих scripts/02b_build_push_images_r1.sh
    # ДО старту серії. wipe_registry() знищує ці статичні теги разом з
    # усім вмістом контейнера, тож усі теплі прогони мають завершитись ДО
    # першого wipe (який трапляється лише в холодній фазі нижче).
    trials.extend(warm_block)
    trials.extend(cold_trials)

    for i, t in enumerate(trials):
        beta_tag = t["beta_mbps"] if t["beta_mbps"] is not None else "off"
        t["run_id"] = f"{t['image_id']}_{t['node_class']}_b{beta_tag}_k{t['kappa']}_r{t['repetition']}_{i:04d}"
        t["seed"] = MASTER_SEED + i

    return trials


def load_completed_run_ids() -> set[str]:
    """"Виконаним" вважається лише run_id БЕЗ помилки в CSV -- та сама
    логіка, що й pilot_driver.py (фікс resume знайдено на реальному
    пілоті R0, див. design doc п. 14.1)."""
    if not OUT_CSV.exists():
        return set()
    with OUT_CSV.open(newline="") as f:
        return {row["run_id"] for row in csv.DictReader(f) if not row.get("error")}


def main():
    trials = build_trial_list()
    done = load_completed_run_ids()
    n_cold = sum(1 for t in trials if t["kappa"] == 0)
    n_warm = sum(1 for t in trials if t["kappa"] == 1)
    print(f"R1: {n_cold} холодних + {n_warm} теплих = {len(trials)} прогонів у плані; "
          f"вже виконано: {len(done)}")
    print(f"Каталог: {[s for _, s in IMAGES]} МБ; β_reg: {BETAS_MBPS} МБ/с; "
          f"класи: {NODE_CLASSES}; R_cold={COLD_REPS}, R_warm={WARM_REPS}")

    write_header = not OUT_CSV.exists()
    cold_since_wipe = 0
    with OUT_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=common.CSV_FIELDS)
        if write_header:
            writer.writeheader()

        for i, t in enumerate(trials):
            if t["run_id"] in done:
                continue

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
    print("Далі: python3 analyze_r1.py")


if __name__ == "__main__":
    main()
