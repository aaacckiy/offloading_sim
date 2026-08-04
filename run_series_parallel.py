# ВАЖЛИВО: обмеження потоків BLAS МАЄ бути ДО імпорту numpy/pymoo - інакше
# кожен паралельний процес спробує використати кілька внутрішніх потоків
# одночасно (oversubscription), і замість пришвидшення вийде уповільнення.
#
# Примусово ПЕРЕЗАПИСУЄМО (не setdefault!) - якщо ваш .zshrc/.bash_profile
# або conda-оточення вже експортує ці змінні з іншим значенням, setdefault
# мовчки НЕ спрацював би (він лише встановлює значення, якщо змінної ще
# немає), і oversubscription лишився б непоміченим.
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

print("Перевірка обмеження потоків BLAS (мають бути '1'):")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    print(f"  {_var}={os.environ.get(_var)}")
print()

import multiprocessing as mp
import time

from offloading_sim.experiment.instance import ExperimentConfig
from offloading_sim.experiment.logging import append_records
from offloading_sim.experiment.parallel import run_seeds_in_parallel
from offloading_sim.experiment.runner import run_all_algorithms

# ============================================================
# НАЛАШТУВАННЯ - відредагуйте перед запуском
# ============================================================

# QUICK_CHECK=True (за замовчуванням): невеликий прогін, що ЧЕСНО вимірює
# реальне пришвидшення на вашій машині (1 seed послідовно vs усі seed'и
# паралельно) - запустіть це ПЕРШИМ, перш ніж братись за повний план.
QUICK_CHECK = True

if QUICK_CHECK:
    SIZE = "S"
    XI = 0.3
    BETA_REG_MBPS = 10.0
    SEEDS = list(range(8))     # 8 seed'ів - по одному на потік вашого MacBook
    POP_SIZE = 100
    N_PARTITIONS = 12
    N_GEN = 20                 # ЗМЕНШЕНО для швидкої перевірки - НЕ Gmax=500 статті
    GAMMA = 0.8
    N_WORKERS = None           # None -> усі доступні ядра (mp.cpu_count())
    LOG_PATH = "quick_check_log.csv"
else:
    # Приклад: реальна серія E1, перша комбінація (xi=0.0, beta_reg=10 МБ/с),
    # конфігурація M (за DECISIONS.md), R=30, Gmax=500 (значення статті).
    SIZE = "M"
    XI = 0.0
    BETA_REG_MBPS = 10.0
    SEEDS = list(range(30))
    POP_SIZE = 100
    N_PARTITIONS = 12
    N_GEN = 500
    GAMMA = 0.8
    N_WORKERS = None
    LOG_PATH = "e1_xi0.0_betareg10_log.csv"


def main() -> None:
    n_workers = N_WORKERS or mp.cpu_count()
    print(f"Ядер/потоків доступно: {mp.cpu_count()}  (використовується: {n_workers})")
    print(f"Конфігурація: size={SIZE}, xi={XI}, beta_reg={BETA_REG_MBPS} МБ/с, "
          f"n_gen={N_GEN}, pop_size={POP_SIZE}")
    print(f"Seed'ів: {len(SEEDS)}")
    print()

    if QUICK_CHECK:
        # --- Базовий вимір: 1 seed ПОСЛІДОВНО (без паралелізму) ---
        baseline_cfg = ExperimentConfig(size=SIZE, xi=XI, beta_reg_mbps=BETA_REG_MBPS, seed=SEEDS[0])
        print("Базовий вимір: 1 seed послідовно...")
        t0 = time.perf_counter()
        run_all_algorithms(baseline_cfg, pop_size=POP_SIZE, n_partitions=N_PARTITIONS, n_gen=N_GEN, gamma=GAMMA)
        baseline_time = time.perf_counter() - t0
        expected_sequential = baseline_time * len(SEEDS)
        print(f"  1 seed: {baseline_time:.2f} с")
        print(f"  Очікуваний ПОСЛІДОВНИЙ час для {len(SEEDS)} seed'ів: ~{expected_sequential:.1f} с")
        print()

    # --- Паралельний прогін усіх seed'ів ---
    configs = [ExperimentConfig(size=SIZE, xi=XI, beta_reg_mbps=BETA_REG_MBPS, seed=s) for s in SEEDS]
    print(f"Паралельний прогін {len(configs)} seed'ів на {n_workers} процесах...")

    t_start = time.perf_counter()

    def on_progress(done, total, records):
        elapsed = time.perf_counter() - t_start
        seed = records[0].seed
        eta = (elapsed / done) * (total - done) if done > 0 else 0.0
        print(f"  [{done}/{total}] seed={seed} завершено "
              f"(минуло {elapsed:.1f}с, залишилось ~{eta:.1f}с)")

    records = run_seeds_in_parallel(
        configs,
        n_workers=n_workers,
        log_path=LOG_PATH,
        progress_callback=on_progress,
        pop_size=POP_SIZE, n_partitions=N_PARTITIONS, n_gen=N_GEN, gamma=GAMMA,
    )

    parallel_time = time.perf_counter() - t_start
    print()
    print(f"Готово: {len(records)} записів за {parallel_time:.1f} с (~{parallel_time / 60:.1f} хв)")
    print(f"Результати записані в {LOG_PATH}")

    if QUICK_CHECK:
        speedup = expected_sequential / parallel_time if parallel_time > 0 else 0.0
        print()
        print(f"Реальне пришвидшення: {speedup:.2f}x  (ідеальне для {n_workers} потоків: {n_workers:.0f}x)")
        print("Якщо пришвидшення суттєво нижче ідеального - перевірте, чи не")
        print("запущені інші важкі процеси на ноутбуці, і чи не забуто")
        print("obmezhennя потоків BLAS (рядки на початку цього файлу).")


if __name__ == "__main__":
    # Обов'язковий guard для macOS/Windows (start method 'spawn') - без нього
    # кожен дочірній процес спробує заново виконати весь скрипт з нуля.
    main()
