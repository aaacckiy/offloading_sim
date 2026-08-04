"""
Оцінка обчислювального бюджету (Етап 5, крок 5.3 плану): виміряти реальний
час одного прогону й екстраполювати на повний план серій E1-E4.

ЗАМОРОЖЕНЕ РІШЕННЯ (Крок 0, Етап 6, рішення №3 - див. DECISIONS.md):
кардинальність серій (кількість комбінацій параметрів на серію) - МОЯ
ІНТЕРПРЕТАЦІЯ таблиці "Серії експериментів" статті (Розділ 5.4), оскільки
там не вказано явно (а) на якій конфігурації (S/M/L) виконуються E1 і E3,
і (б) чи E3 (чутливість до γ) стосується лише NSGA-III-CA, чи всіх 5
алгоритмів. Прийняті тут значення (E1, E3 -> конфігурація M; E3 -> лише
NSGA-III-CA) зафіксовані в DECISIONS.md з обґрунтуванням і не змінюються
без явного перегляду цього документа.
"""

from dataclasses import dataclass
from typing import Dict, List

# --- Кардинальність серій (Розділ 5.4 статті + МОЇ припущення, див. docstring) ---

E1_XI_VALUES = (0.0, 0.3, 0.7)
E1_BETA_REG_VALUES = (10.0, 100.0)
E1_CONFIG = "M"                      # ПРИПУЩЕННЯ: стаття не вказує конфігурацію для E1
E1_ALGORITHMS = ("RR", "MLG", "MLG-C", "NSGA-III", "NSGA-III-CA")

E2_CONFIGS = ("S", "M", "L")
E2_XI = 0.3
E2_ALGORITHMS = ("RR", "MLG", "MLG-C", "NSGA-III", "NSGA-III-CA")

E3_GAMMA_VALUES = (0.5, 0.6, 0.7, 0.8, 0.9)
E3_CONFIG = "M"                        # ПРИПУЩЕННЯ: те саме, що й для E1
E3_ALGORITHMS = ("NSGA-III-CA",)          # ПРИПУЩЕННЯ: γ стосується лише CA

E4_CONFIGS = ("S", "M", "L")
E4_ALGORITHMS = ("RR", "MLG", "MLG-C", "NSGA-III", "NSGA-III-CA")

R_REPEATS = 30  # Розділ 5.4 статті: R=30 запусків з різними seed на комбінацію


@dataclass(frozen=True)
class SeriesPlan:
    name: str
    n_combinations: int
    n_algorithms: int
    n_repeats: int = R_REPEATS

    @property
    def n_runs(self) -> int:
        return self.n_combinations * self.n_algorithms * self.n_repeats


def full_plan() -> List[SeriesPlan]:
    return [
        SeriesPlan("E1", n_combinations=len(E1_XI_VALUES) * len(E1_BETA_REG_VALUES), n_algorithms=len(E1_ALGORITHMS)),
        SeriesPlan("E2", n_combinations=len(E2_CONFIGS), n_algorithms=len(E2_ALGORITHMS)),
        SeriesPlan("E3", n_combinations=len(E3_GAMMA_VALUES), n_algorithms=len(E3_ALGORITHMS)),
        SeriesPlan("E4", n_combinations=len(E4_CONFIGS), n_algorithms=len(E4_ALGORITHMS)),
    ]


@dataclass(frozen=True)
class BudgetEstimate:
    per_algorithm_seconds: Dict[str, float]  # виміряний середній час одного прогону, по алгоритму
    series: List[SeriesPlan]
    total_runs: int
    total_seconds: float

    def summary(self) -> str:
        lines = [f"Загалом прогонів у повному плані E1-E4: {self.total_runs}"]
        for s in self.series:
            lines.append(
                f"  {s.name}: {s.n_combinations} комбінацій x {s.n_algorithms} алг. "
                f"x R={s.n_repeats} = {s.n_runs} прогонів"
            )
        hours = self.total_seconds / 3600
        lines.append(f"Оцінений сукупний час: {self.total_seconds:.0f} с (~{hours:.2f} год)")
        return "\n".join(lines)


def estimate_full_plan_budget(per_algorithm_seconds: Dict[str, float]) -> BudgetEstimate:
    """
    per_algorithm_seconds: виміряний СЕРЕДНІЙ час одного прогону для кожного
    з 5 алгоритмів (напр., виміряний на конфігурації L як консервативна
    верхня оцінка - див. measure_reference_runtimes()). Значення для
    алгоритму, відсутнього в цьому словнику, беруться як 0 - відповідальність
    за повноту словника лежить на виклику.
    """
    series = full_plan()
    total_runs = 0
    total_seconds = 0.0

    algos_by_series = {
        "E1": E1_ALGORITHMS,
        "E2": E2_ALGORITHMS,
        "E3": E3_ALGORITHMS,
        "E4": E4_ALGORITHMS,
    }

    for s in series:
        algos = algos_by_series[s.name]
        for algo in algos:
            per_run = per_algorithm_seconds.get(algo, 0.0)
            n_runs_for_algo = s.n_combinations * s.n_repeats
            total_runs += n_runs_for_algo
            total_seconds += n_runs_for_algo * per_run

    return BudgetEstimate(
        per_algorithm_seconds=per_algorithm_seconds, series=series,
        total_runs=total_runs, total_seconds=total_seconds,
    )


def measure_reference_runtimes(
    config, *, pop_size: int = 100, n_partitions: int = 12, n_gen: int = 500, gamma: float = 0.8
) -> Dict[str, float]:
    """
    Вимірює РЕАЛЬНИЙ час одного прогону кожного з 5 алгоритмів на ОДНОМУ
    інстансі (config) - типово конфігурація L з η=100, Gmax=500 (значення
    статті) як консервативна (найповільніша) оцінка для екстраполяції.
    """
    # Локальний імпорт - уникає циклічної залежності experiment.runner -> experiment.budget
    from .instance import build_instance
    from .runner import ALGORITHMS, run_single

    built = build_instance(config)
    timings: Dict[str, float] = {}
    for algorithm in ALGORITHMS:
        record = run_single(
            algorithm, config, pop_size=pop_size, n_partitions=n_partitions, n_gen=n_gen, gamma=gamma, built=built,
        )
        timings[algorithm] = record.runtime_seconds
    return timings
