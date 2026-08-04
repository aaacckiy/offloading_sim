"""
Пілотний прогін (Крок 1, Етап 6 плану практичної частини).

Вимірює РЕАЛЬНИЙ час одного покоління NSGA-III / NSGA-III-CA на кожній з
конфігурацій S/M/L, використовуючи РЕАЛЬНІ параметри статті (pop_size=100,
n_partitions=12 -> H=91, gamma=0.8), але зі ЗМЕНШЕНОЮ кількістю поколінь
(n_gen=5 замість Gmax=500) - щоб пілот завершився за розумний час навіть на
слабшому/старому обладнанні. Час одного покоління екстраполюється лінійно
до Gmax=500 - та сама логіка, що й
offloading_sim.experiment.budget.measure_reference_runtimes(), але тут з
проміжним виводом прогресу (щоб було видно, що скрипт не завис) і окремо
по кожній конфігурації S/M/L, а не лише для найважчої L.

ЗАПУСК:
    pip install -r requirements.txt
    python3 pilot_benchmark.py

Очікуваний час: RR/MLG/MLG-C - миттєво; NSGA-III/-CA - основний час,
залежить від апаратного забезпечення (орієнтовно кілька хвилин на
конфігураціях S/M, довше на L). Якщо виконання на L здається зависанням -
це, ймовірно, просто повільно (5 поколінь x 100 особин x 500 завдань на
одному ядрі); можна перервати (Ctrl+C) і надіслати результати по S/M, які
вже надрукувались - цього досить для першої оцінки бюджету.
"""

import sys
import time

from offloading_sim.experiment.instance import CONFIG_SIZES, ExperimentConfig, build_instance
from offloading_sim.experiment.runner import ALGORITHMS, run_single

# --- Параметри зі статті (Розділ 4.5, "Параметри алгоритму") ---
POP_SIZE = 100        # η
N_PARTITIONS = 12     # p -> H=91 опорних точок
GAMMA = 0.8           # γ (значення за замовчуванням, не з чутливого аналізу E3)
REAL_N_GEN = 500      # Gmax

# --- Зменшено ЛИШЕ для швидкості пілоту - не для реального прогону E1-E4 ---
PILOT_N_GEN = 5

# --- Умовний інстанс для вимірювання (конкретні xi/beta_reg тут не важливі -
# впливають на СКЛАДНІСТЬ пошуку не набагато, головне - розмір N/n) ---
CONFIGS_TO_TEST = ["S", "M", "L"]
SEED = 1
XI = 0.3
BETA_REG_MBPS = 10.0


def main() -> None:
    print("=" * 70)
    print("ПІЛОТНИЙ ПРОГІН (Крок 1, Етап 6) - вимірювання реального часу")
    print("=" * 70)
    print(f"NSGA-III/-CA: pop_size={POP_SIZE}, n_partitions={N_PARTITIONS} (H=91), gamma={GAMMA}")
    print(f"Пілотних поколінь: {PILOT_N_GEN}  (екстраполяція x{REAL_N_GEN}/{PILOT_N_GEN} до Gmax={REAL_N_GEN})")
    print()

    results = {}

    for config_name in CONFIGS_TO_TEST:
        size = CONFIG_SIZES[config_name]
        n_nodes = size.n_edge + size.n_cloud
        print(f"--- Конфігурація {config_name}  (N={size.n_tasks} завдань, {n_nodes} вузлів) ---")

        cfg = ExperimentConfig(size=config_name, xi=XI, beta_reg_mbps=BETA_REG_MBPS, seed=SEED)

        try:
            t0 = time.perf_counter()
            built = build_instance(cfg)
            print(f"  [побудова інстансу: {time.perf_counter() - t0:.2f} с]")
        except Exception as e:
            print(f"  ПОМИЛКА побудови інстансу: {e!r}")
            continue

        for algorithm in ALGORITHMS:
            sys.stdout.write(f"  {algorithm:<15}... ")
            sys.stdout.flush()

            try:
                record = run_single(
                    algorithm, cfg,
                    pop_size=POP_SIZE, n_partitions=N_PARTITIONS,
                    n_gen=PILOT_N_GEN, gamma=GAMMA, built=built,
                )
            except Exception as e:
                print(f"ПОМИЛКА: {e!r}")
                continue

            elapsed = record.runtime_seconds
            if algorithm in ("NSGA-III", "NSGA-III-CA"):
                extrapolated = elapsed * (REAL_N_GEN / PILOT_N_GEN)
                print(f"{elapsed:.3f} с (пілот, {PILOT_N_GEN} пок.) "
                      f"-> ~{extrapolated:.1f} с (екстрапольовано до Gmax={REAL_N_GEN})")
            else:
                extrapolated = elapsed
                print(f"{elapsed:.4f} с (не залежить від n_gen)")

            results[(config_name, algorithm)] = extrapolated

        print()

    print("=" * 70)
    print("ПІДСУМОК: екстрапольований час ОДНОГО прогону при Gmax=500, η=100")
    print("=" * 70)
    header = f"{'Алгоритм':<15}" + "".join(f"{c:>14}" for c in CONFIGS_TO_TEST)
    print(header)
    for algorithm in ALGORITHMS:
        row = f"{algorithm:<15}"
        for config_name in CONFIGS_TO_TEST:
            val = results.get((config_name, algorithm))
            row += f"{val:>12.1f}с " if val is not None else f"{'—':>14}"
        print(row)

    print()


if __name__ == "__main__":
    main()
