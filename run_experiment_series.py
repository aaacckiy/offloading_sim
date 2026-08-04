# ВАЖЛИВО: обмеження потоків BLAS МАЄ бути ДО імпорту numpy/pymoo - інакше
# кожен паралельний процес спробує використати кілька внутрішніх потоків
# одночасно (oversubscription), і замість пришвидшення вийде уповільнення.
#
# Примусово ПЕРЕЗАПИСУЄМО (не setdefault!) - якщо ваш .zshrc/.bash_profile
# або conda-оточення вже експортує ці змінні з іншим значенням, setdefault
# мовчки НЕ спрацював би.
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

print("Перевірка обмеження потоків BLAS (мають бути '1'):")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    print(f"  {_var}={os.environ.get(_var)}")
print()

import time

from offloading_sim.experiment.instance import ExperimentConfig
from offloading_sim.experiment.parallel import run_seeds_in_parallel

# ============================================================
# НАЛАШТУВАННЯ - відредагуйте перед КОЖНИМ запуском
# ============================================================

# Яку серію запускати ЦЬОГО РАЗУ. Рекомендований порядок (план Етапу 6):
# спершу "E1" (найдешевша, перевіряє головну гіпотезу), потім "E3"
# (дешева, лише NSGA-III-CA), потім "E2" (найдорожча; включає й дані для
# E4 - масштабованість, оскільки RunRecord вже містить runtime_seconds
# поряд з DVR/HV/e - окремо E4 НЕ запускається, див. чат).
SERIES = "E2"  # "E1" | "E3" | "E2"

R = 30                  # Розділ 5.4 статті: R=30 запусків на комбінацію
POP_SIZE = 100          # η зі статті
N_PARTITIONS = 12       # p зі статті -> H=91
N_GEN = 500             # Gmax зі статті
N_WORKERS = None        # None -> усі доступні потоки (mp.cpu_count())


def e1_combinations():
    """
    E1 (доведення головної гіпотези): xi в {0.0,0.3,0.7} x beta_reg в
    {10,100} МБ/с = 6 комбінацій, конфігурація M (Крок 0, рішення №3,
    DECISIONS.md), усі 5 алгоритмів.
    """
    for xi in (0.0, 0.3, 0.7):
        for beta_reg in (10.0, 100.0):
            yield dict(size="M", xi=xi, beta_reg_mbps=beta_reg), {}


def e3_combinations():
    """
    E3 (чутливість до gamma): gamma в {0.5,...,0.9} = 5 значень,
    конфігурація M, ЛИШЕ NSGA-III-CA (Крок 0, рішення №3 - інші 4
    алгоритми не мають параметра gamma).
    """
    for gamma in (0.5, 0.6, 0.7, 0.8, 0.9):
        yield (
            dict(size="M", xi=0.3, beta_reg_mbps=10.0),
            dict(gamma=gamma, algorithms=["NSGA-III-CA"]),
        )


def e2_combinations():
    """
    E2 (порівняння 5 алгоритмів на S/M/L) - ОБ'ЄДНАНО з E4 (масштабованість):
    той самий прогін дає і DVR/HV/e (E2), і runtime_seconds (E4) в ОДНОМУ
    RunRecord, тому окремої серії E4 не потрібно.
    """
    for size in ("S", "M", "L"):
        yield dict(size=size, xi=0.3, beta_reg_mbps=10.0), {}


SERIES_FUNCS = {"E1": e1_combinations, "E3": e3_combinations, "E2": e2_combinations}


def main() -> None:
    combos = list(SERIES_FUNCS[SERIES]())
    n_workers = N_WORKERS or os.cpu_count()

    print(f"Серія {SERIES}: {len(combos)} комбінацій параметрів x R={R} seed'ів")
    print(f"Параметри NSGA-III/-CA: pop_size={POP_SIZE}, n_partitions={N_PARTITIONS}, n_gen={N_GEN}")
    print(f"Потоків: {n_workers}")
    for i, (cfg_kwargs, extra_kwargs) in enumerate(combos, start=1):
        print(f"  Комбінація {i}: {cfg_kwargs} {extra_kwargs}")
    print()

    overall_start = time.perf_counter()

    for combo_idx, (cfg_kwargs, extra_kwargs) in enumerate(combos, start=1):
        extra_kwargs = dict(extra_kwargs)  # копія - pop() нижче не має чіпати оригінал у SERIES_FUNCS
        algorithms = extra_kwargs.pop("algorithms", None)
        log_path = f"{SERIES}_combo{combo_idx}_log.csv"

        print(f"=== Комбінація {combo_idx}/{len(combos)}: {cfg_kwargs} {extra_kwargs} ===")
        print(f"Лог: {log_path}")

        configs = [ExperimentConfig(seed=s, **cfg_kwargs) for s in range(R)]
        run_kwargs = dict(pop_size=POP_SIZE, n_partitions=N_PARTITIONS, n_gen=N_GEN, **extra_kwargs)

        combo_start = time.perf_counter()

        def on_progress(done, total, records, _start=combo_start):
            elapsed = time.perf_counter() - _start
            eta = (elapsed / done) * (total - done) if done else 0.0
            print(f"  [{done}/{total}] seed={records[0].seed} завершено "
                  f"(минуло {elapsed / 60:.1f} хв, залишилось ~{eta / 60:.1f} хв цієї комбінації)")

        run_seeds_in_parallel(
            configs, algorithms=algorithms, n_workers=n_workers,
            log_path=log_path, progress_callback=on_progress, **run_kwargs,
        )

        combo_elapsed = time.perf_counter() - combo_start
        print(f"  Комбінація {combo_idx} завершена за {combo_elapsed / 60:.1f} хв")
        print()

    total_elapsed = time.perf_counter() - overall_start
    print(f"Серія {SERIES} ПОВНІСТЮ завершена за {total_elapsed / 3600:.2f} год")
    print(f"Результати - у файлах {SERIES}_combo*_log.csv (по одному на комбінацію параметрів)")


if __name__ == "__main__":
    # Обов'язковий guard для macOS/Windows (start method 'spawn').
    main()
