"""
Обгортка pymoo над objectives.py + фабрика "стандартного" NSGA-III
(baseline, Розділ 5.3 статті: "NSGA-III | еволюційний | ні | Стандартний
NSGA-III (γ=0.5)").

"Стандартний" тут означає ДВІ речі одночасно (обидві відповідають рядку
таблиці baseline-алгоритмів статті):
  1. F1 обчислюється з aware_of_cold_start=False (kappa≡1, як у наївних методів);
  2. використовуються ШТАТНІ оператори pymoo (SBX + PM з RoundingRepair для
     цілочислового кодування), а не cache-aware мутація Етапу 4.

Опорні точки Das-Dennis (M=3, p=12) дають H=91 - перевірено емпірично
(get_reference_directions("das-dennis", 3, n_partitions=12).shape == (91, 3)),
що збігається із заявленим у статті значенням.
"""

import math
from typing import List

import numpy as np
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.util.ref_dirs import get_reference_directions

from ..algorithms.common import SystemState, WorkloadItem
from .objectives import constraint_violations, f1_total_delay, f2_total_energy, f3_load_imbalance

# Штучна скінченна межа для F1, коли призначення дає +inf (недоступний канал,
# C5) - pymoo не працює коректно зі справжнім inf у масиві F. Значно більша
# за будь-яку реалістичну затримку (секунди), щоб гарантовано домінуватись
# будь-яким скінченним розв'язком під час недомінованого сортування.
_F1_PENALTY_FOR_UNAVAILABLE_LINK = 1e9


class OffloadingProblem(ElementwiseProblem):
    """
    Цілочислове кодування x = (x_1,...,x_N) in {0,...,n-1}^N (eq. 4.1 статті,
    x_i = k означає t_i -> v_k; тут k - ІНДЕКС вузла в system.node_ids, а не
    сам ідентифікатор).

    n_constr = 3n + N: C1 (по вузлах), C2 (по вузлах), C3 (по вузлах),
    C4 (по завданнях) - у цьому порядку (див. objectives.constraint_violations).
    C5 не має окремого G: недоступний канал проявляється як величезне
    порушення C4 (через _F1_PENALTY_FOR_UNAVAILABLE_LINK -> непройдений дедлайн).
    """

    def __init__(
        self,
        items: List[WorkloadItem],
        system: SystemState,
        *,
        aware_of_cold_start: bool,
    ) -> None:
        self.items = items
        self.system = system
        self.aware_of_cold_start = aware_of_cold_start

        n_tasks = len(items)
        n_nodes = len(system.node_ids)
        n_constr = 3 * n_nodes + n_tasks  # C1, C2, C3 по вузлах + C4 по завданнях

        super().__init__(
            n_var=n_tasks,
            n_obj=3,
            n_constr=n_constr,
            xl=0,
            xu=n_nodes - 1,
            vtype=int,
        )

    def _evaluate(self, x, out, *args, **kwargs) -> None:
        x_int = np.round(np.asarray(x)).astype(int)

        f1 = f1_total_delay(x_int, self.items, self.system, aware_of_cold_start=self.aware_of_cold_start)
        if not math.isfinite(f1):
            f1 = _F1_PENALTY_FOR_UNAVAILABLE_LINK

        f2 = f2_total_energy(x_int, self.items, self.system)
        f3 = f3_load_imbalance(x_int, self.items, self.system)

        g = constraint_violations(
            x_int, self.items, self.system, aware_of_cold_start=self.aware_of_cold_start
        )

        out["F"] = np.array([f1, f2, f3], dtype=float)
        out["G"] = g


def make_reference_directions(n_partitions: int = 12) -> np.ndarray:
    """
    Опорні точки Das-Dennis для M=3 цілей (Розділ 4.4 статті): для p=12
    дає H = C(p+M-1, M-1) = C(14,2) = 91 точку, як заявлено в статті.
    """
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=n_partitions)
    return ref_dirs


def build_standard_nsga3(
    *,
    pop_size: int = 100,
    n_partitions: int = 12,
    crossover_prob: float = 0.9,
    crossover_eta: float = 15.0,
    mutation_eta: float = 20.0,
    n_var: int,
) -> NSGA3:
    """
    "Стандартний" NSGA-III (Розділ 5.3 статті, γ=0.5) на штатних операторах
    pymoo: SBX-схрещування + поліноміальна мутація, обидва з RoundingRepair
    для коректної роботи з цілочисловим кодуванням вузлів (стандартний
    pymoo-патерн для integer-задач).

    pop_size=100 за замовчуванням - параметр η зі статті (Розділ 4.5,
    "Параметри алгоритму": η=100 >= H=91 опорних точок).

    mutation prob = 1/n_var (стаття: "pm | 1/N | одна мутація на особину").
    """
    ref_dirs = make_reference_directions(n_partitions)
    return NSGA3(
        pop_size=pop_size,
        ref_dirs=ref_dirs,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=crossover_prob, eta=crossover_eta, vtype=float, repair=RoundingRepair()),
        mutation=PM(prob=1.0 / n_var, eta=mutation_eta, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )
