"""
Допоміжні метрики для оцінювання результатів (Розділ 5.4 статті, метрика
M3 - Hypervolume) та вибір ОДНОГО репрезентативного розв'язку з фінальної
популяції еволюційного алгоритму для скалярних метрик порівняльної таблиці
(DVR, Δτbias, e - серія E2).

ЗАМОРОЖЕНЕ РІШЕННЯ (Крок 0, Етап 6, рішення №2 - див. DECISIONS.md):
стаття наводить формулу M3 (Hypervolume) як метрику ЯКОСТІ ФРОНТУ загалом,
але не уточнює, як з фронту отримати ОДНЕ число для метрик M1/M2/M4, які
в порівняльній таблиці подаються як один скаляр на комбінацію (алгоритм,
конфігурація). Вирішено: `select_representative()` обирає розв'язок з
мінімальним F1 серед CV=0 (повністю здійсненних) розв'язків фінальної
популяції; якщо жодного CV=0 розв'язку немає - розв'язок з мінімальним
CV(X). Обґрунтування вибору саме такого правила - у DECISIONS.md.

ОНОВЛЕНО за Article_1_2.docx (застереження щодо HV): референсна точка
r=1.1*max_X F(X) обчислюється ЗАНОВО для кожного прогону з фактично
знайдених розв'язків, що ускладнює пряме порівняння HV між алгоритмами й
прогонами. Стаття рекомендує ДОДАТКОВО рахувати HV відносно ФІКСОВАНОЇ
апріорної референсної точки (найгірші теоретично можливі F1,F2,F3 для даної
конфігурації) - `theoretical_worst_case_reference_point()` і
`compute_hypervolume(..., ref_point=...)` нижче.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
from pymoo.indicators.hv import HV

from ..algorithms.common import SystemState, WorkloadItem
from ..delay_model import computation_delay, total_delay
from ..moea.objectives import constraint_violations, cv_total, f1_total_delay, f2_total_energy, f3_load_imbalance


def population_objectives(
    X: np.ndarray, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool
) -> np.ndarray:
    """F(X) для кожного розв'язку популяції -> матриця (n_pop, 3)."""
    rows = []
    for row in X:
        x = np.round(row).astype(int)
        f1 = f1_total_delay(x, items, system, aware_of_cold_start=aware_of_cold_start)
        f2 = f2_total_energy(x, items, system)
        f3 = f3_load_imbalance(x, items, system)
        rows.append([f1, f2, f3])
    return np.array(rows, dtype=float)


def theoretical_worst_case_reference_point(
    items: List[WorkloadItem], system: SystemState
) -> np.ndarray:
    """
    ФІКСОВАНА (не залежна від конкретного прогону/алгоритму) референсна
    точка для HV - Article_1_2.docx, застереження в Розділі 5.4. Оцінка
    навмисно консервативна (гарантовано domінує будь-який реалістичний
    фронт для цієї конфігурації), точність тут не критична - важлива лише
    незмінність між прогонами, щоб HV різних алгоритмів на тому самому
    (S/M/L, ξ, β_reg) інстансі були порівнянні.

    F1_worst: сума по завданнях НАЙГІРШОГО (за κ=0, ρ=ρ_max) tau_total серед
    усіх вузлів для кожного завдання.
    F2_worst: N x max(p_max по вузлах) x найгірший tau_comp - консервативна
    верхня межа енергоспоживання (реальний внесок кожного завдання в F2
    обмежений часткою від p_k(rho), яка не може перевищити p_max).
    F3_worst: дисбаланс при повній концентрації навантаження на 1 вузлі
    (rho=1 на одному, 0 - на решті) - теоретичний максимум дисперсії.
    """
    node_ids = system.node_ids
    n_nodes = len(node_ids)

    worst_f1 = 0.0
    worst_tau_comp = 0.0
    for item in items:
        task = item.task
        worst_for_task = 0.0
        for node_id in node_ids:
            resources = system.resources[node_id]
            runtime = system.runtime[node_id]
            link_in = system.link_in(task.source_node, node_id)
            link_out = system.link_out(node_id, task.source_node)
            delay = total_delay(
                d_in=task.d_in, link_in=link_in,
                kappa_ik=0, phi_i=task.phi_i,  # найгірший випадок - холодний старт
                beta_reg_k=runtime.beta_reg, r_k_disk=resources.r_disk, t_k_init=runtime.t_init,
                c_i=task.c_i, r_k_cpu=resources.r_cpu, rho_k=system.rho_max,  # найгірший дозволений rho
                cv_c2=system.cv_c2, mean_complexity=system.mean_complexity,
                d_out=task.d_out, link_out=link_out,
            )
            if math.isfinite(delay):
                worst_for_task = max(worst_for_task, delay)
        worst_f1 += worst_for_task

        worst_tau_comp_for_task = max(
            computation_delay(
                task.c_i, system.resources[n].r_cpu, system.rho_max, system.cv_c2, system.mean_complexity
            )
            for n in node_ids
        )
        worst_tau_comp = max(worst_tau_comp, worst_tau_comp_for_task)

    max_p_max = max(r.p_max for r in system.resources.values())
    # ВИПРАВЛЕНО (Крок 2, знайдено на реальних даних E2): множник мав бути
    # n_nodes, а НЕ len(items) - реальна формула e_i(k) розподіляє ОДНУ
    # потужність вузла p_k(rho) між співрезидентними завданнями через частку
    # share_i (сума часток по вузлу = 1, а не N), тому енергія обмежена
    # КІЛЬКІСТЮ ВУЗЛІВ, що можуть одночасно споживати p_max, а не кількістю
    # завдань. Стара формула (len(items) * p_max * worst_tau_comp) давала
    # референсну точку в ~900 разів більшу за реалістично досяжний максимум
    # F2, роблячи HV нечутливим до різниці між алгоритмами вздовж цього виміру.
    worst_f2 = n_nodes * max_p_max * worst_tau_comp

    values = [1.0] + [0.0] * (n_nodes - 1)
    mean_rho = sum(values) / n_nodes
    worst_f3 = sum((v - mean_rho) ** 2 for v in values) / n_nodes

    return np.array([worst_f1, worst_f2, worst_f3], dtype=float)


def compute_hypervolume(
    X: np.ndarray,
    items: List[WorkloadItem],
    system: SystemState,
    *,
    aware_of_cold_start: bool,
    ref_point: Optional[np.ndarray] = None,
) -> float:
    """
    M3: HV відносно референсної точки. За замовчуванням (ref_point=None) -
    r = 1.1 * max_X F(X) по НАЙКРАЩЕ ДОСЯЖНИХ (див. нижче) розв'язках цього
    прогону (формула статті, Розділ 5.4) - "прогонозалежна" референсна
    точка, що не гарантує порівнянність HV між алгоритмами (застереження
    Article_1_2.docx).

    Якщо передано ref_point (напр., з theoretical_worst_case_reference_point(),
    ОДНАКОВИЙ для всіх алгоритмів на тій самій конфігурації) - рахує HV
    відносно нього замість емпіричного максимуму; саме цей варіант
    рекомендується для порівняння HV МІЖ алгоритмами/прогонами.

    ЗНАЙДЕНО НА РЕАЛЬНИХ ДАНИХ E1 (Крок 2, Етап 6): вимога ТОЧНОГО CV=0 тут
    (як і раніше в select_representative) означає, що для БУДЬ-ЯКОГО
    інстансу з природно нездійсненними завданнями (немає жодного прогрітого
    вузла при малому ξ - НЕ помилка алгоритму) жоден X ніколи не матиме
    CV=0, і HV=0.0 для ВСІХ алгоритмів однаково - метрика втрачає сенс.
    Тому "здійсненними" тут вважаються розв'язки з CV, що дорівнює
    МІНІМАЛЬНОМУ досягнутому в ЦІЙ популяції (з малим допуском на похибку
    округлення), а не рівно 0 - якщо інстанс дозволяє справжнє CV=0, це
    звужується до попередньої поведінки; якщо ні, порівнюються найкращі
    результати різних алгоритмів на однаковому "поверсі" неминучих
    порушень, а не всі трактуються як однаковий нуль-провал.
    """
    cvs = np.array([
        cv_total(np.round(row).astype(int), items, system, aware_of_cold_start=aware_of_cold_start)
        for row in X
    ])
    if len(cvs) == 0:
        return 0.0

    min_cv = cvs.min()
    tolerance = 1e-6
    feasible_rows = [
        np.round(row).astype(int) for row, cv in zip(X, cvs) if cv <= min_cv + tolerance
    ]

    F = population_objectives(np.array(feasible_rows), items, system, aware_of_cold_start=aware_of_cold_start)
    r = ref_point if ref_point is not None else 1.1 * F.max(axis=0)
    # Якщо весь фронт вироджений в одну точку (усі значення рівні),
    # ref_point == F -> HV=0 коректно (нульовий об'єм).
    hv_indicator = HV(ref_point=r)
    return float(hv_indicator(F))


def select_representative(
    X: np.ndarray, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool
) -> Tuple[np.ndarray, float]:
    """
    Повертає (x, cv) - розв'язок з мінімальним F1 СЕРЕД розв'язків, що
    досягають найкращого (мінімального) CV(X) у ЦІЙ популяції - а не лише
    серед точних CV=0 (див. пояснення в compute_hypervolume вище: точний
    нуль часто фізично недосяжний через природно нездійсненні завдання).
    Якщо інстанс дозволяє справжнє CV=0, це звужується до "мінімальний F1
    серед повністю здійсненних" - попередня поведінка.
    """
    evaluated = [
        (np.round(row).astype(int), cv_total(np.round(row).astype(int), items, system, aware_of_cold_start=aware_of_cold_start))
        for row in X
    ]
    min_cv = min(cv for _, cv in evaluated)
    tolerance = 1e-6
    candidates = [(x, cv) for x, cv in evaluated if cv <= min_cv + tolerance]

    best_x, best_cv = min(
        candidates,
        key=lambda pair: f1_total_delay(pair[0], items, system, aware_of_cold_start=aware_of_cold_start),
    )
    return best_x, best_cv
