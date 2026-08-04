"""
Паралельний запуск по seed (Крок 1, Етап 6 плану практичної частини).

Кожен seed - НЕЗАЛЕЖНИЙ інстанс (build_instance(config) детерміновано
відтворює (G,T,kappa) з самого лише seed, Етап 5), тому весь
run_all_algorithms(config) для ОДНОГО seed можна виконати в ОКРЕМОМУ
процесі без жодної спільної мутабельної пам'яті між процесами. Це
"embarrassingly parallel" задача - паралелізація відбувається МІЖ seed'ами,
а не всередині одного прогону NSGA-III.

ВАЖЛИВО для macOS/Windows (start method 'spawn', на відміну від Linux
'fork'): робоча функція має бути МОДУЛЬНОГО рівня (не локальна функція чи
лямбда) - інакше pickle впаде. `_worker` нижче задовольняє цю вимогу.

ВАЖЛИВО щодо продуктивності: numpy/pymoo можуть використовувати
багатопотокові BLAS-бекенди (OpenBLAS/MKL) всередині КОЖНОГО процесу. Якщо
не обмежити це до 1 потоку на процес, N паралельних процесів x M внутрішніх
потоків легко перевищить кількість фізичних ядер (oversubscription) і
уповільнить усе замість пришвидшення. Тому bootstrap-скрипт, що імпортує
цей модуль, має встановити OMP_NUM_THREADS=1 (та аналоги) ДО імпорту numpy -
див. run_series_parallel.py.
"""

import functools
import multiprocessing as mp
from typing import Callable, List, Optional, Sequence

from .instance import ExperimentConfig, build_instance
from .logging import append_records
from .runner import ALGORITHMS, RunRecord, run_single


def _worker(
    config: ExperimentConfig, *, algorithms: Optional[Sequence[str]] = None, **run_kwargs
) -> List[RunRecord]:
    """
    Модульного рівня - обов'язково для pickle при start method='spawn'
    (macOS/Windows). Будує ОДИН інстанс для цього seed і запускає на ньому
    ЛИШЕ запитані алгоритми (за замовчуванням - усі 5, як run_all_algorithms;
    algorithms=["NSGA-III-CA"] - для серії E3, де решта 4 алгоритмів не
    мають параметра gamma й не беруть участі в чутливому аналізі).
    """
    algos = list(algorithms) if algorithms is not None else list(ALGORITHMS)
    built = build_instance(config)
    return [run_single(a, config, built=built, **run_kwargs) for a in algos]


def run_seeds_in_parallel(
    configs: List[ExperimentConfig],
    *,
    algorithms: Optional[Sequence[str]] = None,
    n_workers: Optional[int] = None,
    log_path: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, List[RunRecord]], None]] = None,
    **run_kwargs,
) -> List[RunRecord]:
    """
    configs: список ExperimentConfig - як правило, той самий (size, xi,
    beta_reg_mbps) з РІЗНИМИ seed (0..R-1) для однієї комбінації параметрів
    серії. Кожен елемент виконується в ОКРЕМОМУ процесі: запитані алгоритми
    (за замовчуванням - усі 5) на ОДНОМУ інстансі цього seed - результати
    ідентичні послідовному режиму, лише швидше.

    algorithms: підмножина ALGORITHMS для запуску (None = усі 5). Для серії
    E3 (Крок 0, рішення №3 - DECISIONS.md) передавайте
    algorithms=["NSGA-III-CA"], оскільки лише вона має параметр gamma.

    n_workers: кількість процесів (за замовчуванням - усі доступні ядра).
    log_path: якщо задано, результати ДОПИСУЮТЬСЯ в CSV одразу по
    завершенню кожного seed (append_records, Етап 5) - перерваний прогін
    (Ctrl+C, збій живлення) не втрачає вже готові дані.
    progress_callback(done, total, records): викликається після кожного
    завершеного seed з ЙОГО RunRecord-ами - для власного виводу прогресу
    (seed/алгоритм видно з самих records) без прив'язки до print().

    **run_kwargs передаються в run_single() для кожного (seed, алгоритм)
    (pop_size, n_partitions, n_gen, gamma).
    """
    n_workers = n_workers or mp.cpu_count()
    worker = functools.partial(_worker, algorithms=algorithms, **run_kwargs)
    all_records: List[RunRecord] = []
    total = len(configs)

    with mp.Pool(processes=n_workers) as pool:
        for done, records in enumerate(pool.imap_unordered(worker, configs), start=1):
            all_records.extend(records)
            if log_path:
                append_records(records, log_path)
            if progress_callback:
                progress_callback(done, total, records)

    return all_records
