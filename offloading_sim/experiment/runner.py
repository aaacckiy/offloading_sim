"""
Оркестрація одного прогону: усі 5 алгоритмів (RR, MLG, MLG-C, NSGA-III,
NSGA-III-CA) на ТОМУ САМОМУ інстансі (той самий seed -> той самий (G,T,kappa),
Етап 5, крок 5.1 плану), результат - список RunRecord, готовий до логування
(experiment/logging.py) і статистичної обробки (Етап 7).
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from pymoo.optimize import minimize

from ..algorithms.common import AssignmentResult, NodeState, SystemState, WorkloadItem
from ..algorithms.greedy_latency import min_latency_greedy, min_latency_greedy_cold_aware
from ..algorithms.round_robin import round_robin_schedule
from ..moea.nsga3_ca import build_nsga3_ca
from ..moea.objectives import f1_total_delay, f2_total_energy, f3_load_imbalance
from ..moea.problem import OffloadingProblem, build_standard_nsga3
from .instance import BuiltInstance, ExperimentConfig, build_instance
from .metrics import compute_hypervolume, select_representative, theoretical_worst_case_reference_point

ALGORITHMS = ("RR", "MLG", "MLG-C", "NSGA-III", "NSGA-III-CA")


@dataclass
class RunRecord:
    """
    Один рядок структурованого логу - одна (алгоритм, seed) комбінація.

    ifr_percent (M5) - УНІФІКОВАНО для всіх 5 алгоритмів (Крок 0, Етап 6,
    рішення №1 - див. DECISIONS.md): бінарний індикатор РІВНЯ ІНСТАНСУ
    (0.0 або 100.0) - "чи впорався алгоритм із цим інстансом ПОВНІСТЮ" (усі
    завдання отримали вузол без порушення C1-C3/C5). Саме це значення
    агрегується як IFR% на Етапі 7 (частка провалених із R=30 запусків).

    task_infeasible_rate_percent - ДОДАТКОВИЙ діагностичний показник (НЕ
    частина M1-M5): частка ОКРЕМИХ завдань, що не отримали жодного вузла,
    в межах ОДНОГО прогону. Має сенс лише для online-алгоритмів (RR/MLG/
    MLG-C), де завдання справді може лишитись непризначеним; для NSGA-III/
    -CA завжди None, оскільки batch-кодування присвоює вузол КОЖНОМУ
    завданню за побудовою.
    """

    seed: int
    config_size: str
    xi: float
    beta_reg_mbps: float
    algorithm: str
    gamma: Optional[float]        # лише для NSGA-III-CA; None для решти
    f1_total_delay: float          # F1 РЕАЛЬНОГО (aware=True) розв'язку
    f2_energy: float
    f3_imbalance: float
    hv: Optional[float]              # M3 - лише для еволюційних алгоритмів (фронт з кількох точок)
    dvr_percent: float                # M2
    ifr_percent: float                # M5 - уніфікований, рівень інстансу (Крок 0, рішення №1)
    mean_bias_seconds: float           # M1 (Δτbias)
    mean_energy_per_task: float         # M4
    task_infeasible_rate_percent: Optional[float]  # діагностика online-алгоритмів, поза M1-M5
    n_feasible_tasks: int
    n_total_tasks: int
    runtime_seconds: float


def fresh_system_copy(system: SystemState) -> SystemState:
    """
    Нова копія SystemState з ЧИСТИМ (незавантаженим) NodeState для кожного
    вузла, але тими самими resources/runtime/links/warm_registry/rho_max
    (незмінні впродовж усіх 5 алгоритмів для ОДНОГО seed). Потрібна, бо
    online-алгоритми (algorithms/) МУТУЮТЬ NodeState через .assign() - без
    цієї копії другий запущений алгоритм успадкував би завантаження від
    першого.
    """
    fresh_states = {node_id: NodeState(system.resources[node_id]) for node_id in system.node_ids}
    return SystemState(
        node_ids=system.node_ids,
        resources=system.resources,
        runtime=system.runtime,
        states=fresh_states,
        links_in=system.links_in,
        links_out=system.links_out,
        warm_registry=system.warm_registry,
        mean_complexity=system.mean_complexity,
        cv_c2=system.cv_c2,
        rho_max=system.rho_max,
    )


def _online_metrics(
    result: AssignmentResult, items: List[WorkloadItem], system: SystemState
) -> Dict[str, float]:
    """
    F1/F2/F3 для online-алгоритмів (RR/MLG/MLG-C), пораховані ЧЕРЕЗ ТІ САМІ
    batch-функції objectives.py (Етап 3), але лише по ЗДІЙСНЕННІЙ підмножині
    завдань - забезпечує порівнянність з еволюційними алгоритмами (та сама
    формула F2/F3), попри принципово різний спосіб побудови X.
    """
    feasible_items = []
    x_feasible = []
    for a in result.assignments:
        if a.is_infeasible:
            continue
        item = next(it for it in items if it.task.task_id == a.task_id)
        feasible_items.append(item)
        x_feasible.append(system.node_ids.index(a.node_id))

    n_feasible = len(feasible_items)
    if n_feasible == 0:
        return dict(f1=0.0, f2=0.0, f3=0.0, mean_energy_per_task=0.0)

    x_arr = np.array(x_feasible, dtype=int)
    f1 = f1_total_delay(x_arr, feasible_items, system, aware_of_cold_start=True)
    f2 = f2_total_energy(x_arr, feasible_items, system)
    f3 = f3_load_imbalance(x_arr, feasible_items, system)
    return dict(f1=f1, f2=f2, f3=f3, mean_energy_per_task=f2 / n_feasible)


def _run_online(
    algorithm: str, items: List[WorkloadItem], system: SystemState
) -> AssignmentResult:
    fresh = fresh_system_copy(system)
    if algorithm == "RR":
        return round_robin_schedule(items, fresh)
    if algorithm == "MLG":
        return min_latency_greedy(items, fresh)
    if algorithm == "MLG-C":
        return min_latency_greedy_cold_aware(items, fresh)
    raise ValueError(f"Невідомий online-алгоритм: {algorithm!r}")


def run_single(
    algorithm: str,
    config: ExperimentConfig,
    *,
    pop_size: int = 100,
    n_partitions: int = 12,
    n_gen: int = 500,
    gamma: float = 0.8,
    built: Optional[BuiltInstance] = None,
) -> RunRecord:
    """
    Один прогін ОДНОГО алгоритму. `built`, якщо переданий, дозволяє
    гарантувати, що декілька викликів run_single() у межах run_all_algorithms()
    використовують ОДИН і той самий інстанс (той самий seed -> той самий
    (G,T,kappa)) - інакше build_instance(config) викликався б окремо для
    кожного алгоритму (все одно дало б ідентичний результат через
    детермінізм seed, але явна передача дешевша й унеможливлює розбіжність
    навіть у разі майбутньої недетермінованої зміни build_instance).
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Невідомий алгоритм: {algorithm!r}. Очікується один з {ALGORITHMS}")

    if built is None:
        built = build_instance(config)
    items, system = built.items, built.system
    tasks_by_id = {item.task.task_id: item.task for item in items}

    start = time.perf_counter()

    if algorithm in ("RR", "MLG", "MLG-C"):
        result = _run_online(algorithm, items, system)
        metrics = _online_metrics(result, items, system)
        runtime_s = time.perf_counter() - start

        task_ifr = 100.0 * result.infeasible_rate()  # діагностика (поза M1-M5)
        instance_ifr = 0.0 if task_ifr == 0.0 else 100.0  # M5 - уніфікований рівень інстансу

        return RunRecord(
            seed=config.seed, config_size=config.size, xi=config.xi, beta_reg_mbps=config.beta_reg_mbps,
            algorithm=algorithm, gamma=None,
            f1_total_delay=metrics["f1"], f2_energy=metrics["f2"], f3_imbalance=metrics["f3"],
            hv=None,
            dvr_percent=result.deadline_violation_rate(tasks_by_id),
            ifr_percent=instance_ifr,
            mean_bias_seconds=result.mean_bias(),
            mean_energy_per_task=metrics["mean_energy_per_task"],
            task_infeasible_rate_percent=task_ifr,
            n_feasible_tasks=sum(1 for a in result.assignments if not a.is_infeasible),
            n_total_tasks=len(items),
            runtime_seconds=runtime_s,
        )

    aware = algorithm == "NSGA-III-CA"
    problem = OffloadingProblem(items, system, aware_of_cold_start=aware)
    if algorithm == "NSGA-III":
        algo = build_standard_nsga3(pop_size=pop_size, n_partitions=n_partitions, n_var=problem.n_var)
        record_gamma = None
    else:
        algo = build_nsga3_ca(items, system, pop_size=pop_size, n_partitions=n_partitions, gamma=gamma)
        record_gamma = gamma

    res = minimize(problem, algo, ("n_gen", n_gen), seed=config.seed, verbose=False)
    runtime_s = time.perf_counter() - start

    # КРИТИЧНО (знайдено при реальному прогоні E1): pymoo обнуляє res.X/res.F
    # до None, ЩОЙНО в фінальній популяції немає ЖОДНОГО розв'язку з CV=0 -
    # навіть якщо СКЛАД популяції в іншому чудовий. Якщо хоча б 1 із N завдань
    # структурно нездійсненне (напр., жодного прогрітого вузла при малому xi -
    # це очікувана статистична властивість інстансу, не помилка), CV(X) НІКОЛИ
    # не досягне рівно 0 для ЖОДНОГО X, і res.X=None для КОЖНОГО прогону
    # незалежно від якості алгоритму - весь сигнал (DVR, F1, HV) губиться.
    # Тому тут використовується res.pop (ЗАВЖДИ доступна повна фінальна
    # популяція, незалежно від feasibility) замість res.X/res.F, а вибір
    # репрезентативного розв'язку (select_representative, Крок 0 рішення №2)
    # сам коректно деградує до "мінімальний CV" за відсутності CV=0 варіантів.
    X = res.pop.get("X")
    if X is None or len(X) == 0:
        # Вироджений випадок (популяція порожня) - трапляється хіба що при
        # n_gen=0 чи збої самого pymoo; звітуємо як повністю нездійсненний
        # прогін, а не падаємо винятком.
        return RunRecord(
            seed=config.seed, config_size=config.size, xi=config.xi, beta_reg_mbps=config.beta_reg_mbps,
            algorithm=algorithm, gamma=record_gamma,
            f1_total_delay=float("inf"), f2_energy=0.0, f3_imbalance=0.0, hv=0.0,
            dvr_percent=100.0, ifr_percent=100.0, mean_bias_seconds=0.0, mean_energy_per_task=0.0,
            task_infeasible_rate_percent=None,
            n_feasible_tasks=0, n_total_tasks=len(items), runtime_seconds=runtime_s,
        )

    X = X if X.ndim == 2 else X.reshape(1, -1)
    # x_rep обирається ЗА ВЛАСНИМ ПЕРЕКОНАННЯМ алгоритму (aware=aware) - це
    # той розв'язок, який алгоритм РЕАЛЬНО вивів би/розгорнув би (для
    # "сліпого" NSGA-III це найкращий за ЙОГО ВЛАСНОЮ, а не істинною,
    # оцінкою розв'язок). Це той самий принцип, що й у online-алгоритмів
    # (Етап 2): believed_delay обчислюється на РЕАЛЬНО ОБРАНОМУ вузлі, а не
    # на гіпотетичнокращому "заднім числом". f1_real/dvr нижче тоді
    # показують, як ЦЕЙ САМИЙ вибір алгоритму виглядає в реальності.
    x_rep, cv_rep = select_representative(X, items, system, aware_of_cold_start=aware)
    # А ось HV рахується по ВСІЙ популяції з РЕАЛЬНОЮ (aware=True) оцінкою
    # ЗАВЖДИ, незалежно від `aware` цього алгоритму - інакше "сліпий"
    # NSGA-III оцінював би якість свого фронту за власною ілюзією (яка
    # ігнорує C_cold і тому виглядає кращою, ніж є), і HV був би
    # непорівнянний з NSGA-III-CA (знайдено на реальних даних E2 - HV
    # "сліпого" алгоритму інколи перевищував HV CA, попри на порядок
    # гірший реальний DVR/F1). ФІКСОВАНА референсна точка (не емпіричний
    # 1.1*max_X F(X)) - та сама причина порівнянності (Article_1_2.docx).
    fixed_ref = theoretical_worst_case_reference_point(items, system)
    hv = compute_hypervolume(X, items, system, aware_of_cold_start=True, ref_point=fixed_ref)

    f1_real = f1_total_delay(x_rep, items, system, aware_of_cold_start=True)  # завжди РЕАЛЬНА якість (M1)
    f1_believed = f1_total_delay(x_rep, items, system, aware_of_cold_start=aware)
    f2 = f2_total_energy(x_rep, items, system)
    f3 = f3_load_imbalance(x_rep, items, system)

    real_delays = []
    for i, item in enumerate(items):
        # Реальна (aware=True) затримка для i-того завдання - потрібна для DVR/M1 по кожному завданню
        real_delays.append(
            f1_total_delay(np.array([x_rep[i]]), [item], system, aware_of_cold_start=True)
        )
    n_total = len(items)
    n_violated = sum(1 for i, item in enumerate(items) if real_delays[i] > item.task.tau_req)
    dvr = 100.0 * n_violated / n_total if n_total else 0.0
    mean_bias = (f1_real - f1_believed) / n_total if n_total else 0.0

    return RunRecord(
        seed=config.seed, config_size=config.size, xi=config.xi, beta_reg_mbps=config.beta_reg_mbps,
        algorithm=algorithm, gamma=record_gamma,
        f1_total_delay=f1_real, f2_energy=f2, f3_imbalance=f3, hv=hv,
        dvr_percent=dvr,
        ifr_percent=0.0 if cv_rep == 0.0 else 100.0,  # весь інстанс або здійсненний (репрезентативно), або ні
        mean_bias_seconds=mean_bias,
        mean_energy_per_task=f2 / n_total if n_total else 0.0,
        task_infeasible_rate_percent=None,
        n_feasible_tasks=n_total if cv_rep == 0.0 else 0,
        n_total_tasks=n_total,
        runtime_seconds=runtime_s,
    )


def run_all_algorithms(
    config: ExperimentConfig,
    *,
    pop_size: int = 100,
    n_partitions: int = 12,
    n_gen: int = 500,
    gamma: float = 0.8,
) -> List[RunRecord]:
    """
    Запускає ВСІ 5 алгоритмів на ОДНОМУ інстансі, побудованому ОДИН РАЗ із
    config.seed (парність seed'ів - Етап 5, крок 5.1 плану). Порядок
    виконання не впливає на результат: online-алгоритми отримують
    fresh_system_copy() кожен, а MOEA-алгоритми не мутують NodeState.
    """
    built = build_instance(config)
    return [
        run_single(
            algorithm, config,
            pop_size=pop_size, n_partitions=n_partitions, n_gen=n_gen, gamma=gamma,
            built=built,
        )
        for algorithm in ALGORITHMS
    ]
