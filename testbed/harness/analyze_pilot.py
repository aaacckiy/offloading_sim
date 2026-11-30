#!/usr/bin/env python3
"""Аналіз сирих даних пілоту R0 -> r0_pilot_raw.csv (harness/pilot_driver.py).

Виконує:
  1. Калібрувальну перевірку: реальна швидкість завантаження (size/pull_s)
     проти заданого β_reg (чи toxiproxy дає те, що задекларовано).
  2. Оцінку t_init(node_class) з "теплих" (κ=1) прогонів.
  3. Порівняння C_cold^real (="холодний" pull_s + init_s) з моделлю M0 зі
     статті 1: C_hat = size_mb/beta_mbps + t_init_hat(node_class).
  4. MAPE, OLS-регресію C_real ~ a*C_hat + b, дисперсію за клітинками.
  5. Рекомендований обсяг R для повної серії R1 (п.7 art2_experiment_design.md).

Лише стандартна бібліотека (csv, statistics, math, random) — щоб працювати
без pip install у свіжій VM.
"""
import csv
import math
import pathlib
import random
import statistics as st
import sys
from collections import defaultdict

CSV_PATH = pathlib.Path(__file__).parent / "r0_pilot_raw.csv"


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_rows():
    if not CSV_PATH.exists():
        sys.exit(f"Не знайдено {CSV_PATH}. Спершу запустіть pilot_driver.py")
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = load_rows()
    print(f"Завантажено {len(rows)} рядків з {CSV_PATH}\n")

    errors = [r for r in rows if r.get("error")]
    if errors:
        print(f"!! {len(errors)} прогонів із помилками — виключено з аналізу:")
        for r in errors[:10]:
            print(f"   {r['run_id']}: {r['error']}")
        if len(errors) > 10:
            print(f"   ... і ще {len(errors) - 10}")
        print()
    rows = [r for r in rows if not r.get("error")]

    warm = [r for r in rows if r["kappa"] == "1"]
    cold = [r for r in rows if r["kappa"] == "0"]
    print(f"Теплих (κ=1) прогонів: {len(warm)}; холодних (κ=0): {len(cold)}\n")

    # --- 2. t_init(node_class) з теплих прогонів ---------------------------
    # init_s = t_started - t_pulled; якщо t_started/t_pulled не розпарсились
    # коректно (різні формати часу), fallback -- pull_duration_reported_s
    # теплого прогону (зазвичай ~0, бо образ уже в кеші) як груба оцінка.
    t_init_by_class = defaultdict(list)
    for r in warm:
        d = to_float(r.get("pull_duration_reported_s"))
        if d is not None:
            t_init_by_class[r["node_class"]].append(d)

    t_init_hat = {}
    print("== t_init(node_class), оцінка з теплих прогонів ==")
    for node_class, vals in t_init_by_class.items():
        if not vals:
            continue
        med = st.median(vals)
        t_init_hat[node_class] = med
        print(f"  {node_class}: median={med:.3f}s  n={len(vals)}  IQR=[{min(vals):.3f},{max(vals):.3f}]")
    print()

    if not t_init_hat:
        print("ПОПЕРЕДЖЕННЯ: не вдалося оцінити t_init з жодного класу вузлів; "
              "C_hat нижче використовує t_init=0 (недооцінка).")

    # --- 1. Калібрувальна перевірка β_reg -----------------------------------
    print("== Калібрування β_reg: заявлена vs фактична швидкість (холодні) ==")
    calib_ratios = []
    for r in cold:
        beta = to_float(r["beta_mbps"])
        size_mb = to_float(r["nominal_size_mb"])
        pull_s = to_float(r["pull_duration_reported_s"])
        if beta and size_mb and pull_s and pull_s > 0:
            achieved_mbps = size_mb / pull_s
            calib_ratios.append(achieved_mbps / beta)
    if calib_ratios:
        print(f"  n={len(calib_ratios)}  median(achieved/configured)={st.median(calib_ratios):.2f}  "
              f"min={min(calib_ratios):.2f}  max={max(calib_ratios):.2f}")
        if abs(st.median(calib_ratios) - 1.0) > 0.3:
            print("  !! Відхилення >30% від заданого β_reg — перевірити одиниці toxiproxy "
                  "(КБ/с, десяткові) та конкуренцію за CPU/диск на хості.")
    else:
        print("  Недостатньо даних для перевірки калібрування.")
    print()

    # --- 3-4. C_real vs C_hat (модель M0) -----------------------------------
    pairs = []  # (c_real, c_hat, cell)
    by_cell = defaultdict(list)
    for r in cold:
        beta = to_float(r["beta_mbps"])
        size_mb = to_float(r["nominal_size_mb"])
        pull_s = to_float(r["pull_duration_reported_s"])
        node_class = r["node_class"]
        if beta is None or size_mb is None or pull_s is None:
            continue
        t_init = t_init_hat.get(node_class, 0.0)
        c_real = pull_s  # kubelet-овський "Pulled ... in Xs" вже включає і transfer, і unpack
        c_hat = size_mb / beta + t_init
        pairs.append((c_real, c_hat))
        by_cell[(r["image_id"], node_class, beta)].append(c_real)

    if not pairs:
        sys.exit("Немає валідних пар (C_real, C_hat) для аналізу — перевірте сирий CSV.")

    print("== Порівняння C_real (вимір) vs C_hat (модель M0 статті 1) ==")
    abs_pct_errs = [abs(cr - ch) / cr * 100 for cr, ch in pairs if cr > 0]
    print(f"  n={len(pairs)}")
    print(f"  MAPE = {st.mean(abs_pct_errs):.1f}%  (median APE = {st.median(abs_pct_errs):.1f}%)")

    # Проста OLS-регресія C_real = a*C_hat + b
    xs = [ch for _, ch in pairs]
    ys = [cr for cr, _ in pairs]
    n = len(xs)
    mean_x, mean_y = st.mean(xs), st.mean(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    a = sxy / sxx if sxx > 0 else float("nan")
    b = mean_y - a * mean_x
    resid = [y - (a * x + b) for x, y in zip(xs, ys)]
    ss_res = sum(e ** 2 for e in resid)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    print(f"  OLS: C_real = {a:.3f} * C_hat + {b:.3f}   (R^2 = {r2:.3f})")

    # Бутстреп ДІ для нахилу a (BCa спрощено до percentile bootstrap — для
    # пілоту достатньо; для фінальної статті переходити на BCa/scipy)
    rng = random.Random(42)
    boot_slopes = []
    idx = list(range(n))
    for _ in range(2000):
        sample_idx = [rng.choice(idx) for _ in range(n)]
        bx = [xs[i] for i in sample_idx]
        by = [ys[i] for i in sample_idx]
        bmx, bmy = st.mean(bx), st.mean(by)
        bsxx = sum((x - bmx) ** 2 for x in bx)
        if bsxx == 0:
            continue
        bsxy = sum((x - bmx) * (y - bmy) for x, y in zip(bx, by))
        boot_slopes.append(bsxy / bsxx)
    if boot_slopes:
        boot_slopes.sort()
        lo = boot_slopes[int(0.025 * len(boot_slopes))]
        hi = boot_slopes[int(0.975 * len(boot_slopes))]
        print(f"  95% percentile-bootstrap ДІ для нахилу a: [{lo:.3f}, {hi:.3f}]")
        contains_1 = lo <= 1.0 <= hi
        print(f"  ДІ містить 1.0: {'ТАК' if contains_1 else 'НІ'} "
              f"({'не суперечить H1' if contains_1 else 'H1 під питанням — див. п.3 art2_experiment_design.md'})")
    print()

    # --- 5. Дисперсія за клітинками і рекомендація R для R1 -----------------
    print("== Дисперсія за клітинками (image, node_class, beta) і рекомендований R ==")
    max_n_needed = 0
    for cell, vals in sorted(by_cell.items()):
        if len(vals) < 2:
            continue
        mean_v = st.mean(vals)
        sd_v = st.stdev(vals)
        cv = sd_v / mean_v if mean_v else float("nan")
        # n для 95% ДІ з напівширокою похибкою E = 10% від середнього:
        # n ~= (1.96 * sd / E)^2, E = 0.10 * mean
        if mean_v > 0:
            target_e = 0.10 * mean_v
            n_needed = math.ceil((1.96 * sd_v / target_e) ** 2) if target_e > 0 else float("inf")
        else:
            n_needed = float("inf")
        max_n_needed = max(max_n_needed, n_needed if n_needed != float("inf") else 0)
        print(f"  {cell}: n={len(vals)} mean={mean_v:.2f}s sd={sd_v:.2f}s CV={cv:.2f} "
              f"-> R для ±10% ДІ ≈ {n_needed}")

    print()
    print(f"Рекомендований R для серії R1 (найгірша клітинка): {max_n_needed} "
          f"(дизайн-документ закладав R=30 — порівняти й скоригувати).")


if __name__ == "__main__":
    main()
