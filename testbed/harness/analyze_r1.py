#!/usr/bin/env python3
"""Аналіз сирих даних серії R1 -> r1_raw.csv (harness/r1_driver.py).

Реалізує порівняння моделей M0/M1/M2 (art2_experiment_design.md, п. 4, 8,
14.3):
  1. Оцінку t_init(node_class) з "теплих" (κ=1) прогонів (як у R0).
  2. Калібрувальну перевірку β_reg по КОЖНОМУ з 3 рівнів окремо (на
     відміну від R0, де рівнів було лише 2).
  3. M0 (стаття 1, без вільних параметрів): MAPE, RMSE, AIC.
  4. M1 (калібрована лінійна поправка C_real = a*C_hat0 + b): OLS +
     bootstrap (percentile) ДІ для нахилу a, AIC.
  5. M2 (шарова модель з коефіцієнтом перекриття ϑ, п. 4): нелінійна
     підгонка r_unpack(k) (окремо на клас вузла) і спільного ϑ методом
     координатного спуску з ґрід-пошуком (без scipy — лише stdlib, щоб
     працювати без pip install у свіжій VM); bootstrap ДІ для r_unpack і ϑ.
  6. Leave-one-image-out крос-валідацію (5 образів) для M1 і M2 -- оцінку
     узагальнювальної здатності поза просто in-sample підгонкою.
  7. Підсумкову таблицю порівняння моделей (RMSE, MAPE, AIC, CV-RMSE).

Умовність, успадкована з analyze_pilot.py (R0): C_real = pull_duration_
reported_s (лише транспорт+розпакування за подією kubelet "Pulled"), а
C_hat для КОЖНОЇ моделі додає t_init -- так САМЕ було в R0-скрипті
(порівняння "pull-only real" із "full cold-start hat"); зберігається тут
для прямої порівнянності з результатами R0 (п. 14.2).

Запуск:
    python3 analyze_r1.py
Опційно збільшити/зменшити к-сть bootstrap-ітерацій (за замовчуванням 200
для M2, 2000 для M1 -- M1 лінійна, тому дешевша):
    python3 analyze_r1.py --m2-bootstrap 50   # швидша, грубіша оцінка ДІ
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import random
import statistics as st
import sys
from collections import defaultdict

CSV_PATH = pathlib.Path(__file__).parent / "r1_raw.csv"


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_rows():
    if not CSV_PATH.exists():
        sys.exit(f"Не знайдено {CSV_PATH}. Спершу запустіть r1_driver.py")
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# M0 / M1: лінійні моделі (OLS)
# ---------------------------------------------------------------------------

def ols(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    mean_x, mean_y = st.mean(xs), st.mean(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    a = sxy / sxx if sxx > 0 else float("nan")
    b = mean_y - a * mean_x
    return a, b


def rmse(residuals: list[float]) -> float:
    return math.sqrt(sum(e ** 2 for e in residuals) / len(residuals)) if residuals else float("nan")


def mape(reals: list[float], preds: list[float]) -> float:
    errs = [abs(r - p) / r * 100 for r, p in zip(reals, preds) if r > 0]
    return st.mean(errs) if errs else float("nan")


def aic(rss: float, n: int, k: int) -> float:
    if n == 0 or rss <= 0:
        return float("nan")
    return n * math.log(rss / n) + 2 * k


# ---------------------------------------------------------------------------
# M2: нелінійна шарова модель (grid search + координатний спуск)
# ---------------------------------------------------------------------------

def grid_search_1d(eval_fn, lo: float, hi: float, n: int = 25, refine_passes: int = 2,
                    domain: tuple[float, float] | None = None) -> tuple[float, float]:
    """Мінімізує eval_fn на [lo, hi] грубим ґрід-пошуком з уточненням
    (кожен наступний прохід звужує діапазон навколо поточного найкращого
    значення). Без scipy -- залежність функції від min(x,y) негладка,
    але кусково-лінійна й добре поводиться для такого пошуку.

    `domain`, якщо заданий, -- ТВЕРДІ межі параметра (напр. ϑ∈[0,1]:
    від'ємне перекриття чи ϑ>1 фізично безглузді). БЕЗ цього клампінгу
    уточнення навколо найкращої точки на межі домену (напр. ϑ=0 знайдено
    на краю першого проходу) зсуває [lo,hi] наступного проходу ЗА межу
    (lo = best_x - span < domain_lo) -- знайдений "оптимум" тоді вилазить
    за домен і дає неінтерпретовний результат (від'ємне ϑ). Виявлено на
    реальних даних R1 (аналіз 2026-11-26): точкова оцінка ϑ=-0.083 замість
    коректного ϑ=0 (межа домену) -- якісний висновок (ϑ≈0, без конвеєра)
    не змінився, але число для статті мало бути затиснуте в [0,1]."""
    best_x, best_val = None, float("inf")
    for _ in range(refine_passes):
        step = (hi - lo) / (n - 1) if n > 1 else 0.0
        for i in range(n):
            x = lo + step * i
            v = eval_fn(x)
            if v < best_val:
                best_val, best_x = v, x
        span = max(step * 2, (hi - lo) * 1e-6)
        lo, hi = best_x - span, best_x + span
        if domain is not None:
            lo = max(lo, domain[0])
            hi = min(hi, domain[1])
    return best_x, best_val


def fit_m2(cold_rows: list[dict], n_outer: int = 3, grid_n: int = 25,
           r_unpack_range: tuple[float, float] = (5.0, 300.0)) -> tuple[dict, float, float]:
    """Повертає (r_unpack_by_class, vartheta, sse) для переданих холодних
    рядків. Кожен рядок -- dict з полями 'x' (=size_mb/beta), 'size'
    (=nominal_size_mb), 'real' (=pull_duration_reported_s), 'node_class'.

    Координатний спуск: по черзі (а) фіксуємо ϑ, підбираємо r_unpack
    окремо для кожного класу вузла ґрід-пошуком по u=1/r_unpack; (б)
    фіксуємо r_unpack, підбираємо спільний ϑ∈[0,1] ґрід-пошуком.
    """
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in cold_rows:
        by_class[r["node_class"]].append(r)
    classes = sorted(by_class)

    u_lo, u_hi = 1.0 / r_unpack_range[1], 1.0 / r_unpack_range[0]
    vartheta = 0.0
    r_unpack = {c: (r_unpack_range[0] + r_unpack_range[1]) / 2 for c in classes}

    def sse_class(rows: list[dict], vartheta: float, u: float) -> float:
        total = 0.0
        for r in rows:
            x = r["x"]
            y = r["size"] * u
            pred = x + y - vartheta * min(x, y)
            total += (r["real"] - pred) ** 2
        return total

    def sse_all(vartheta: float, r_unpack: dict) -> float:
        total = 0.0
        for r in cold_rows:
            u = 1.0 / r_unpack[r["node_class"]]
            x = r["x"]
            y = r["size"] * u
            pred = x + y - vartheta * min(x, y)
            total += (r["real"] - pred) ** 2
        return total

    for _ in range(n_outer):
        for c in classes:
            rows_c = by_class[c]
            best_u, _ = grid_search_1d(
                lambda u: sse_class(rows_c, vartheta, u), u_lo, u_hi, n=grid_n,
                domain=(u_lo, u_hi))
            r_unpack[c] = 1.0 / best_u
        best_v, _ = grid_search_1d(
            lambda v: sse_all(v, r_unpack), 0.0, 1.0, n=grid_n, domain=(0.0, 1.0))
        vartheta = best_v

    final_sse = sse_all(vartheta, r_unpack)
    return r_unpack, vartheta, final_sse


def predict_m2(row: dict, r_unpack: dict, vartheta: float) -> float:
    x = row["x"]
    y = row["size"] / r_unpack[row["node_class"]]
    return x + y - vartheta * min(x, y)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1-bootstrap", type=int, default=2000)
    ap.add_argument("--m2-bootstrap", type=int, default=200)
    ap.add_argument("--m2-bootstrap-grid-n", type=int, default=25,
                     help="ґрід для bootstrap-ітерацій M2. БУЛО 15 за замовчуванням "
                          "(швидше), але на реальних даних R1 (2026-11-26) це давало "
                          "вироджений (нульової ширини) ДІ для r_unpack[midrange] -- "
                          "квантування грубого ґріда об'єднувало різні bootstrap-"
                          "вибірки в те саме значення. 25 (= роздільність точкової "
                          "оцінки) усуває це за прийнятну доплату часу (~секунди "
                          "додатково на 600 холодних рядків); менше значення можна "
                          "задати явно для швидкого чорнового прогону.")
    args = ap.parse_args()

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

    # --- t_init(node_class) з теплих прогонів -------------------------------
    t_init_by_class = defaultdict(list)
    for r in warm:
        d = to_float(r.get("pull_duration_reported_s"))
        if d is not None:
            t_init_by_class[r["node_class"]].append(d)

    t_init_hat = {}
    print("== t_init(node_class), оцінка з теплих прогонів ==")
    for node_class, vals in sorted(t_init_by_class.items()):
        if not vals:
            continue
        med = st.median(vals)
        t_init_hat[node_class] = med
        print(f"  {node_class}: median={med:.3f}s  n={len(vals)}  IQR=[{min(vals):.3f},{max(vals):.3f}]")
    print()
    if not t_init_hat:
        print("ПОПЕРЕДЖЕННЯ: не вдалося оцінити t_init з жодного класу вузлів; "
              "C_hat нижче використовує t_init=0 (недооцінка).\n")

    # --- Калібрування β_reg, ПО КОЖНОМУ рівню окремо ------------------------
    print("== Калібрування β_reg: заявлена vs фактична швидкість (холодні), по рівнях ==")
    by_beta_calib = defaultdict(list)
    for r in cold:
        beta = to_float(r["beta_mbps"])
        size_mb = to_float(r["nominal_size_mb"])
        pull_s = to_float(r["pull_duration_reported_s"])
        if beta and size_mb and pull_s and pull_s > 0:
            by_beta_calib[beta].append((size_mb / pull_s) / beta)
    for beta, ratios in sorted(by_beta_calib.items()):
        flag = "  !! >30% відхилення" if abs(st.median(ratios) - 1.0) > 0.3 else ""
        print(f"  β={beta:g} МБ/с: n={len(ratios)}  median(achieved/configured)={st.median(ratios):.2f}  "
              f"[{min(ratios):.2f}, {max(ratios):.2f}]{flag}")
    print()

    # --- Підготовка даних для M0/M1/M2 ---------------------------------------
    data = []  # dicts: image_id, size, beta, node_class, real, x, c_hat0
    for r in cold:
        beta = to_float(r["beta_mbps"])
        size_mb = to_float(r["nominal_size_mb"])
        pull_s = to_float(r["pull_duration_reported_s"])
        node_class = r["node_class"]
        if beta is None or size_mb is None or pull_s is None:
            continue
        t_init = t_init_hat.get(node_class, 0.0)
        data.append({
            "image_id": r["image_id"], "size": size_mb, "beta": beta,
            "node_class": node_class, "real": pull_s,
            "x": size_mb / beta, "t_init": t_init,
            "c_hat0": size_mb / beta + t_init,
        })
    if not data:
        sys.exit("Немає валідних холодних рядків для аналізу — перевірте сирий CSV.")

    image_ids = sorted(set(d["image_id"] for d in data))
    print(f"Образи в даних: {image_ids}\n")

    # --- M0 ------------------------------------------------------------------
    print("== M0 (стаття 1, без вільних параметрів) ==")
    reals0 = [d["real"] for d in data]
    preds0 = [d["c_hat0"] for d in data]
    resid0 = [r - p for r, p in zip(reals0, preds0)]
    rmse0, mape0 = rmse(resid0), mape(reals0, preds0)
    rss0 = sum(e ** 2 for e in resid0)
    aic0 = aic(rss0, len(data), k=0)
    print(f"  n={len(data)}  RMSE={rmse0:.2f}s  MAPE={mape0:.1f}%  AIC={aic0:.1f}\n")

    # --- M1 (OLS) + bootstrap ДІ ----------------------------------------------
    print("== M1 (C_real = a*C_hat0 + b) ==")
    xs0 = preds0
    a1, b1 = ols(xs0, reals0)
    preds1 = [a1 * x + b1 for x in xs0]
    resid1 = [r - p for r, p in zip(reals0, preds1)]
    rmse1, mape1 = rmse(resid1), mape(reals0, preds1)
    rss1 = sum(e ** 2 for e in resid1)
    aic1 = aic(rss1, len(data), k=2)
    print(f"  a={a1:.3f}  b={b1:.3f}  RMSE={rmse1:.2f}s  MAPE={mape1:.1f}%  AIC={aic1:.1f}")

    rng = random.Random(42)
    n = len(data)
    boot_a = []
    for _ in range(args.m1_bootstrap):
        idx = [rng.randrange(n) for _ in range(n)]
        bx = [xs0[i] for i in idx]
        by = [reals0[i] for i in idx]
        ba, _ = ols(bx, by)
        boot_a.append(ba)
    boot_a.sort()
    lo_a = boot_a[int(0.025 * len(boot_a))]
    hi_a = boot_a[int(0.975 * len(boot_a))]
    print(f"  95% percentile-bootstrap ДІ для a (n={args.m1_bootstrap}): [{lo_a:.3f}, {hi_a:.3f}]")
    print(f"  ДІ містить 1.0: {'ТАК' if lo_a <= 1.0 <= hi_a else 'НІ'}\n")

    # --- M2 (шарова, r_unpack + ϑ) --------------------------------------------
    print("== M2 (T_pull = x + y - ϑ*min(x,y); x=size/β, y=size/r_unpack) ==")
    m2_rows = [{"x": d["x"], "size": d["size"], "real": d["real"], "node_class": d["node_class"]} for d in data]
    r_unpack, vartheta, sse2 = fit_m2(m2_rows, n_outer=3, grid_n=25)
    preds2 = [predict_m2(r, r_unpack, vartheta) + d["t_init"] for r, d in zip(m2_rows, data)]
    resid2 = [d["real"] - p for d, p in zip(data, preds2)]
    rmse2, mape2 = rmse(resid2), mape(reals0, preds2)
    rss2 = sum(e ** 2 for e in resid2)
    aic2 = aic(rss2, len(data), k=3)
    print("  Точкові оцінки:")
    for c, ru in sorted(r_unpack.items()):
        print(f"    r_unpack[{c}] = {ru:.1f} МБ/с")
    print(f"    ϑ (перекриття) = {vartheta:.3f}")
    print(f"  RMSE={rmse2:.2f}s  MAPE={mape2:.1f}%  AIC={aic2:.1f}")

    print(f"\n  Bootstrap ДІ для r_unpack і ϑ (n={args.m2_bootstrap}, грубіший grid_n="
          f"{args.m2_bootstrap_grid_n} для швидкості) -- може зайняти десятки секунд...")
    boot_ru = defaultdict(list)
    boot_vt = []
    for it in range(args.m2_bootstrap):
        idx = [rng.randrange(n) for _ in range(n)]
        sample = [m2_rows[i] for i in idx]
        b_ru, b_vt, _ = fit_m2(sample, n_outer=2, grid_n=args.m2_bootstrap_grid_n)
        for c, ru in b_ru.items():
            boot_ru[c].append(ru)
        boot_vt.append(b_vt)
        if args.m2_bootstrap >= 50 and (it + 1) % 50 == 0:
            print(f"    ...{it + 1}/{args.m2_bootstrap}")

    def pct_ci(vals):
        vals = sorted(vals)
        lo = vals[int(0.025 * len(vals))]
        hi = vals[int(0.975 * len(vals))]
        return lo, hi

    for c in sorted(boot_ru):
        lo, hi = pct_ci(boot_ru[c])
        print(f"  95% ДІ r_unpack[{c}]: [{lo:.1f}, {hi:.1f}] МБ/с")
    lo_vt, hi_vt = pct_ci(boot_vt)
    print(f"  95% ДІ ϑ: [{lo_vt:.3f}, {hi_vt:.3f}]")
    print(f"  ДІ ϑ містить 0 (послідовне виконання, без конвеєра): "
          f"{'ТАК' if lo_vt <= 0.0 <= hi_vt else 'НІ'}\n")

    # --- Leave-one-image-out CV для M1 і M2 -----------------------------------
    print("== Leave-one-image-out крос-валідація (5 образів) ==")
    cv_resid_m1, cv_resid_m2 = [], []
    for held_out in image_ids:
        train = [d for d in data if d["image_id"] != held_out]
        test = [d for d in data if d["image_id"] == held_out]
        if not train or not test:
            continue
        # M1: перенавчання a,b на train
        tr_a, tr_b = ols([d["c_hat0"] for d in train], [d["real"] for d in train])
        for d in test:
            pred = tr_a * d["c_hat0"] + tr_b
            cv_resid_m1.append(d["real"] - pred)
        # M2: перенавчання r_unpack/ϑ на train
        train_m2 = [{"x": d["x"], "size": d["size"], "real": d["real"], "node_class": d["node_class"]} for d in train]
        tr_ru, tr_vt, _ = fit_m2(train_m2, n_outer=3, grid_n=20)
        for d in test:
            pred = predict_m2({"x": d["x"], "size": d["size"], "node_class": d["node_class"]}, tr_ru, tr_vt) + d["t_init"]
            cv_resid_m2.append(d["real"] - pred)
        print(f"  held-out={held_out}: n_test={len(test)}")

    cv_rmse_m1 = rmse(cv_resid_m1)
    cv_rmse_m2 = rmse(cv_resid_m2)
    print(f"\n  CV-RMSE M1 (leave-one-image-out) = {cv_rmse_m1:.2f}s")
    print(f"  CV-RMSE M2 (leave-one-image-out) = {cv_rmse_m2:.2f}s")
    print("  (M0 не має підганяних параметрів на холодних даних -- CV не застосовна,"
          " наведено in-sample RMSE вище для порівняння.)\n")

    # --- Підсумкова таблиця ----------------------------------------------------
    print("== Підсумок: порівняння моделей ==")
    print(f"  {'Модель':<6} {'k':>2} {'RMSE':>8} {'MAPE':>7} {'AIC':>9} {'CV-RMSE':>9}")
    print(f"  {'M0':<6} {0:>2} {rmse0:>8.2f} {mape0:>6.1f}% {aic0:>9.1f} {'—':>9}")
    print(f"  {'M1':<6} {2:>2} {rmse1:>8.2f} {mape1:>6.1f}% {aic1:>9.1f} {cv_rmse_m1:>9.2f}")
    print(f"  {'M2':<6} {3:>2} {rmse2:>8.2f} {mape2:>6.1f}% {aic2:>9.1f} {cv_rmse_m2:>9.2f}")
    best_aic_model = min([("M0", aic0), ("M1", aic1), ("M2", aic2)], key=lambda t: t[1])[0]
    print(f"\n  Найкраща модель за AIC: {best_aic_model} "
          "(нижчий AIC = кращий компроміс точність/складність).")
    print("  Для статті: звітувати RMSE/MAPE in-sample ТА CV-RMSE (п. 8 дизайн-документа,"
          " leave-one-image-out), а не лише in-sample -- CV показує, чи модель"
          " узагальнюється на розміри образу поза вибіркою для підгонки.")


if __name__ == "__main__":
    main()
