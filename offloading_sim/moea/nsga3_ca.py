"""
NSGA-III-CA (Розділ 4 статті) — запропонований метод: те саме цілочислове
кодування й опорні точки Das-Dennis, що й "стандартний" NSGA-III (problem.py,
Етап 3), але:

  1. F1 обчислюється з aware_of_cold_start=True (OffloadingProblem);
  2. двоточкове схрещування (готовий pymoo.operators.crossover.pntx.TwoPointCrossover,
     Розділ 4.3 статті: "Застосовується двоточкове схрещування");
  3. cache-aware мутація (mutation.CacheAwareMutation, параметр gamma);
  4. відновлення feasibility після crossover+mutation (repair.FeasibilityRepair).

pop_size=100, gamma=0.8, n_partitions=12 (H=91) - значення з таблиці
"Параметри алгоритму" (Розділ 4.5 статті).
"""

from typing import List

from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.operators.crossover.pntx import TwoPointCrossover

from ..algorithms.common import SystemState, WorkloadItem
from .mutation import CacheAwareMutation
from .problem import make_reference_directions
from .repair import FeasibilityRepair
from .sampling import GreedyPerturbedSampling


def build_nsga3_ca(
    items: List[WorkloadItem],
    system: SystemState,
    *,
    pop_size: int = 100,
    n_partitions: int = 12,
    gamma: float = 0.8,
    crossover_prob: float = 0.9,
    perturbation_fraction: float = 0.3,
) -> NSGA3:
    """
    NSGA-III-CA: жадібна+збурена ініціалізація (Розділ 4.4 статті, "Повний
    алгоритм", крок 3) + двоточкове схрещування + cache-aware мутація (gamma)
    + repair для C1-C3. n_var виводиться з len(items), а не приймається
    окремим параметром (на відміну від build_standard_nsga3) - тут items уже
    потрібні для конструювання Sampling/Mutation/Repair, тож дублювати n_var
    як окремий аргумент немає сенсу.
    """
    ref_dirs = make_reference_directions(n_partitions)
    sampling = GreedyPerturbedSampling(
        items, system, aware_of_cold_start=True, perturbation_fraction=perturbation_fraction
    )
    mutation = CacheAwareMutation(items, system, gamma=gamma)
    repair = FeasibilityRepair(items, system, aware_of_cold_start=True)

    return NSGA3(
        pop_size=pop_size,
        ref_dirs=ref_dirs,
        sampling=sampling,
        crossover=TwoPointCrossover(prob=crossover_prob),
        mutation=mutation,
        repair=repair,
        eliminate_duplicates=True,
    )
