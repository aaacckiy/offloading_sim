"""
Цільові функції MOIP-задачі offloading (Розділ 3.2 статті) та міра порушення
обмежень CV(X) (Розділ 3.3, метод обмеженого домінування, Deb et al., 2002).

Ключова відмінність від Етапу 2 (algorithms/): там rho_k(t) зростає
ПОКРОКОВО в міру послідовного призначення завдань онлайн-евристикою. Тут
задача формулюється у ПАКЕТНОМУ (batch) вигляді — X визначає призначення
одразу ВСІХ N завдань, а rho_k(X) = sum_j x_jk u_j^cpu / r_k^cpu (eq. 3.2) —
агрегатне навантаження від ПОВНОГО X. Це відповідає MOIP-постановці
Розділу 3 статті, а не онлайн-евристикам Розділу 4.1 — і саме тому ці два
шари (algorithms/ і moea/) використовують rho по-різному, попри спільні
delay_model/energy_model.

Believed vs real (як і в Етапі 2, algorithms/common.py): F1 і C4
обчислюються з aware_of_cold_start, що дорівнює False для "стандартного"
NSGA-III (baseline, за таблицею статті "не враховує C_cold") і True для
NSGA-III-CA (Етап 4). F2 від цього прапорця НЕ залежить: e_i(k) (eq. 2.6)
використовує лише tau_i^comp(k), яке не містить C_cold.
"""

import math
from typing import Dict, List, Sequence

import numpy as np

from ..algorithms.common import SystemState, WorkloadItem
from ..delay_model import computation_delay, total_delay
from ..energy_model import task_energy

# Верхня межа для rho_k, що подається у формулу М/G/1 під час ПОШУКУ
# (не для фінальної перевірки C3!). Під час евристичного пошуку NSGA-III
# CV(X) допускає тимчасові порушення C3 (rho_k(X) > rho_max, навіть >= 1) -
# формула Поллачека-Хінчіна фізично невизначена при rho>=1 (черга
# розбігається), тому для обчислення *значення цільової функції* (не для
# перевірки обмеження!) rho обмежується цією стелею. Реальне порушення все
# одно фіксується в constraint_violations() через НЕобмежене rho_k(X).
_RHO_CEILING_FOR_QUEUEING = 0.999


def _assigned_node(x: Sequence[int], task_index: int, node_ids: List[str]) -> str:
    return node_ids[int(x[task_index])]


def node_used_cpu(x, items: List[WorkloadItem], system: SystemState) -> Dict[str, float]:
    """sum_i x_ik * u_i^cpu для кожного вузла k."""
    used = {node_id: 0.0 for node_id in system.node_ids}
    for i, item in enumerate(items):
        used[_assigned_node(x, i, system.node_ids)] += item.demand.u_cpu
    return used


def node_used_mem(x, items: List[WorkloadItem], system: SystemState) -> Dict[str, float]:
    """sum_i x_ik * u_i^mem для кожного вузла k."""
    used = {node_id: 0.0 for node_id in system.node_ids}
    for i, item in enumerate(items):
        used[_assigned_node(x, i, system.node_ids)] += item.demand.u_mem
    return used


def aggregate_rho(x, items: List[WorkloadItem], system: SystemState) -> Dict[str, float]:
    """rho_k(X) = sum_j x_jk u_j^cpu / r_k^cpu (eq. 3.2 статті) - БЕЗ обмеження стелею."""
    used_cpu = node_used_cpu(x, items, system)
    return {
        node_id: used_cpu[node_id] / system.resources[node_id].r_cpu
        for node_id in system.node_ids
    }


def per_task_computation_delay(x, items: List[WorkloadItem], system: SystemState) -> List[float]:
    """tau_i^comp(k_i) для кожного завдання (eq. 2.6) - не залежить від aware_of_cold_start."""
    rho = aggregate_rho(x, items, system)
    delays = []
    for i, item in enumerate(items):
        node_id = _assigned_node(x, i, system.node_ids)
        resources = system.resources[node_id]
        rho_k = min(rho[node_id], _RHO_CEILING_FOR_QUEUEING)
        delays.append(
            computation_delay(item.task.c_i, resources.r_cpu, rho_k, system.cv_c2, system.mean_complexity)
        )
    return delays


def per_task_total_delay(
    x, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool
) -> List[float]:
    """tau_i^total(k_i) для кожного завдання (eq. 2.4), рахуючи rho_k(X) агрегатно."""
    rho = aggregate_rho(x, items, system)
    delays = []
    for i, item in enumerate(items):
        node_id = _assigned_node(x, i, system.node_ids)
        resources = system.resources[node_id]
        runtime = system.runtime[node_id]
        task = item.task

        link_in = system.link_in(task.source_node, node_id)
        link_out = system.link_out(node_id, task.source_node)
        kappa_ik = system.kappa(task, node_id) if aware_of_cold_start else 1
        rho_k = min(rho[node_id], _RHO_CEILING_FOR_QUEUEING)

        delays.append(
            total_delay(
                d_in=task.d_in, link_in=link_in,
                kappa_ik=kappa_ik, phi_i=task.phi_i,
                beta_reg_k=runtime.beta_reg, r_k_disk=resources.r_disk, t_k_init=runtime.t_init,
                c_i=task.c_i, r_k_cpu=resources.r_cpu, rho_k=rho_k,
                cv_c2=system.cv_c2, mean_complexity=system.mean_complexity,
                d_out=task.d_out, link_out=link_out,
            )
        )
    return delays


def f1_total_delay(
    x, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool
) -> float:
    """F1(X) = sum_i tau_i^total(k_i) (eq. 3.3)."""
    return float(sum(per_task_total_delay(x, items, system, aware_of_cold_start=aware_of_cold_start)))


def f2_total_energy(x, items: List[WorkloadItem], system: SystemState) -> float:
    """
    F2(X) = sum_i e_i(k_i) (eq. 3.4). Не залежить від aware_of_cold_start:
    e_i(k) використовує лише tau_comp_i(k), яке не включає C_cold.

    rho_k(X), що подається у p_k(rho) (power_at_load), ТАКОЖ обмежується
    стелею _RHO_CEILING_FOR_QUEUEING - під час еволюційного пошуку
    (Етап 3-4) окремі особини можуть тимчасово порушувати C1/C3 (рахунок
    ρk(X)>1), а power_at_load() фізично визначена лише на [0,1]. Це той
    самий принцип "м'якого" оцінювання під час пошуку, що й для М/G/1-черги
    вище - справжнє порушення все одно фіксується в constraint_violations()
    через НЕобмежене rho_k(X).

    (Знайдено й виправлено під час Етапу 5: реальний прогін NSGA-III на
    інстансі з тісною ємністю вузлів викликав ValueError у power_at_load()
    через ρk(X)>1 - жоден юніт-тест Етапів 3-4 цього не виявив, оскільки
    там використовувались навмисно "легкі" інстанси з великим запасом
    ємності.)
    """
    rho = aggregate_rho(x, items, system)
    tau_comp = per_task_computation_delay(x, items, system)
    total = 0.0
    for i, item in enumerate(items):
        node_id = _assigned_node(x, i, system.node_ids)
        resources = system.resources[node_id]
        runtime = system.runtime[node_id]
        rho_k = rho[node_id]
        if rho_k <= 0:
            continue  # вузол без жодного завдання не робить внеску в F2
        rho_k_for_power = min(rho_k, _RHO_CEILING_FOR_QUEUEING)
        total += task_energy(
            item.demand.u_cpu, resources.r_cpu, rho_k_for_power, tau_comp[i],
            resources.p_idle, resources.p_max, runtime.alpha,
        )
    return total


def f3_load_imbalance(x, items: List[WorkloadItem], system: SystemState) -> float:
    """F3(X) = (1/n) * sum_k (rho_k(X) - rho_bar)^2 (eq. 3.5), n = |V|."""
    rho_values = list(aggregate_rho(x, items, system).values())
    n = len(rho_values)
    mean_rho = sum(rho_values) / n
    return sum((v - mean_rho) ** 2 for v in rho_values) / n


def constraint_violations(
    x, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool
) -> np.ndarray:
    """
    "Сирі" значення порушень C1 (CPU, по вузлах), C2 (RAM, по вузлах),
    C3 (queue stability, по вузлах) і C4 (deadline, по завданнях) - позитивне
    значення означає порушення. pymoo підсумовує max(0, G) по всіх
    компонентах як CV(X) для механізму обмеженого домінування (Розділ 3.3
    статті) - без додаткової ручної реалізації.

    C5 (availability) не потребує окремого G: total_delay() повертає +inf
    при недоступному каналі, що вже проявляється як величезне порушення C4
    нижче (замінене на великий штраф, а не буквальний inf, який непридатний
    для числових операцій pymoo).
    """
    used_cpu = node_used_cpu(x, items, system)
    used_mem = node_used_mem(x, items, system)
    rho = aggregate_rho(x, items, system)  # НЕобмежене - справжнє порушення C3
    delays = per_task_total_delay(x, items, system, aware_of_cold_start=aware_of_cold_start)

    g_c1 = [used_cpu[k] - system.resources[k].r_cpu for k in system.node_ids]
    g_c2 = [used_mem[k] - system.resources[k].r_mem for k in system.node_ids]
    g_c3 = [rho[k] - system.rho_max for k in system.node_ids]
    g_c4 = [
        (delays[i] - items[i].task.tau_req) if math.isfinite(delays[i]) else 1e12
        for i in range(len(items))
    ]
    return np.array(g_c1 + g_c2 + g_c3 + g_c4, dtype=float)


def cv_total(
    x, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool
) -> float:
    """CV(X) = sum(max(0, g)) по всіх компонентах (Розділ 3.3 статті) - скалярна міра для звітності/тестів."""
    g = constraint_violations(x, items, system, aware_of_cold_start=aware_of_cold_start)
    return float(np.sum(np.maximum(0.0, g)))
