"""
Відновлення feasibility після схрещування й мутації (Розділ 4.3 статті,
уточнено в Article_1_2.docx):

    "Застосовується двоточкове схрещування. Після схрещування виконується
    перевірка feasibility: для кожного вузла k з порушенням C1-C3 завдання,
    призначені на k, сортуються за спаданням питомого навантаження u_i^cpu,
    і послідовно переносяться на вузол з достатніми залишковими ресурсами і
    МІНІМАЛЬНИМ ПРИРОСТОМ τ_i^total серед придатних кандидатів, доки
    порушення на вузлі k не усунено; якщо жоден вузол-кандидат не
    задовольняє C1-C3, завдання залишається на початковому вузлі з
    ненульовим внеском у CV(X)."

Це ОНОВЛЕННЯ порівняно з першою версією модуля, яка переносила завдання на
ПЕРШИЙ вузол, що просто задовольняв обмеження (без порівняння якості
кандидатів за затримкою) - стаття тепер явно вимагає мінімізацію приросту
tau_total серед придатних кандидатів, а не довільний вибір "першого, хто
підійшов".

Реалізовано як pymoo Repair-оператор, що застосовується автоматично ПІСЛЯ
crossover І mutation (через InfillCriterion.repair - Mating спершу викликає
crossover, потім mutation, потім repair; порядок гарантований самим pymoo,
не потребує ручного виклику в потрібному місці).

Репарація НЕ гарантує повну здійсненність (якщо система глобально
перевантажена, частина порушень може лишитись) - залишкові порушення
все одно штрафуються через CV(X) (objectives.constraint_violations) на
етапі відбору. Це узгоджується з описом статті: repair - евристика
"найкращого зусилля", а не точний solver.
"""

import math
from typing import List

import numpy as np
from pymoo.core.repair import Repair

from ..algorithms.common import SystemState, WorkloadItem
from ..delay_model import total_delay

_EPS = 1e-9


def _node_has_available_link(system: SystemState, source: str, node_id: str) -> bool:
    link_in = system.link_in(source, node_id)
    link_out = system.link_out(node_id, source)
    return link_in.available and link_out.available


def _tau_total_at(
    system: SystemState, item: WorkloadItem, node_id: str, cpu_used_at: float, *, aware_of_cold_start: bool
) -> float:
    """tau_i^total(k), де rho_k рахується від ТЕНТАТИВНОГО cpu_used_at (уже
    призначені раніше в межах цієї ж repair-процедури завдання) - той самий
    принцип "батч, що поступово заповнюється", що й у sampling.greedy_baseline_assignment."""
    task = item.task
    resources = system.resources[node_id]
    runtime = system.runtime[node_id]
    link_in = system.link_in(task.source_node, node_id)
    link_out = system.link_out(node_id, task.source_node)
    kappa_ik = system.kappa(task, node_id) if aware_of_cold_start else 1
    rho_k = min(cpu_used_at / resources.r_cpu, 0.999)
    return total_delay(
        d_in=task.d_in, link_in=link_in,
        kappa_ik=kappa_ik, phi_i=task.phi_i,
        beta_reg_k=runtime.beta_reg, r_k_disk=resources.r_disk, t_k_init=runtime.t_init,
        c_i=task.c_i, r_k_cpu=resources.r_cpu, rho_k=rho_k,
        cv_c2=system.cv_c2, mean_complexity=system.mean_complexity,
        d_out=task.d_out, link_out=link_out,
    )


def _repair_one(
    x_row: np.ndarray, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool = True
) -> np.ndarray:
    x = x_row.copy()
    node_ids = system.node_ids

    cpu_used = {k: 0.0 for k in node_ids}
    mem_used = {k: 0.0 for k in node_ids}
    tasks_at_node = {k: [] for k in node_ids}

    for i, item in enumerate(items):
        node_id = node_ids[int(x[i])]
        cpu_used[node_id] += item.demand.u_cpu
        mem_used[node_id] += item.demand.u_mem
        tasks_at_node[node_id].append(i)

    def is_node_feasible(node_id: str) -> bool:
        r = system.resources[node_id]
        cpu_ok = cpu_used[node_id] <= r.r_cpu + _EPS
        mem_ok = mem_used[node_id] <= r.r_mem + _EPS
        rho_ok = (cpu_used[node_id] / r.r_cpu) <= system.rho_max + _EPS
        return cpu_ok and mem_ok and rho_ok

    def fits(node_id: str, item: WorkloadItem) -> bool:
        r = system.resources[node_id]
        new_cpu = cpu_used[node_id] + item.demand.u_cpu
        new_mem = mem_used[node_id] + item.demand.u_mem
        return (
            new_cpu <= r.r_cpu + _EPS
            and new_mem <= r.r_mem + _EPS
            and (new_cpu / r.r_cpu) <= system.rho_max + _EPS
        )

    for node_id in node_ids:
        # Найбільші за u_cpu завдання переміщуємо першими - швидше усуває
        # порушення C1/C3, ніж переміщення дрібних завдань одне за одним.
        overloaded_tasks = sorted(
            tasks_at_node[node_id], key=lambda i: items[i].demand.u_cpu, reverse=True
        )

        pos = 0
        while pos < len(overloaded_tasks) and not is_node_feasible(node_id):
            i = overloaded_tasks[pos]
            item = items[i]
            source = item.task.source_node

            # Зібрати ВСІХ придатних кандидатів (не перший-ліпший) і обрати
            # того з мінімальним tau_i^total (= мінімальний приріст, оскільки
            # "початкове" значення однакове для всіх кандидатів цього завдання).
            candidates = []
            for other in node_ids:
                if other == node_id:
                    continue
                if not _node_has_available_link(system, source, other):  # C5
                    continue
                if fits(other, item):
                    tentative_cpu = cpu_used[other] + item.demand.u_cpu
                    tau = _tau_total_at(
                        system, item, other, tentative_cpu, aware_of_cold_start=aware_of_cold_start
                    )
                    candidates.append((tau, other))

            if candidates:
                _, best_other = min(candidates, key=lambda pair: pair[0])
                cpu_used[node_id] -= item.demand.u_cpu
                mem_used[node_id] -= item.demand.u_mem
                cpu_used[best_other] += item.demand.u_cpu
                mem_used[best_other] += item.demand.u_mem
                x[i] = node_ids.index(best_other)
                overloaded_tasks.pop(pos)  # переміщене завдання прибираємо зі списку цього вузла
            else:
                pos += 1  # жоден кандидат не підійшов - лишаємо на місці, пробуємо наступне завдання

    return x


class FeasibilityRepair(Repair):
    """
    Repair-оператор pymoo: усуває порушення C1 (CPU), C2 (RAM), C3 (queue
    stability) послідовним переміщенням завдань-"порушників" на вузол із
    достатніми залишковими ресурсами і МІНІМАЛЬНИМ tau_i^total серед
    придатних кандидатів (Розділ 4.3 статті, уточнення Article_1_2.docx).
    C4 (deadline) свідомо НЕ виправляється тут - стаття явно каже, що
    порушення C4 обробляється лише м'яко через CV(X), оскільки для
    дедлайну (на відміну від ресурсних обмежень) немає однозначного
    "найближчого" виправлення.

    aware_of_cold_start=True за замовчуванням - у цьому проєкті repair
    використовується ЛИШЕ в NSGA-III-CA (build_nsga3_ca), де F1 завжди
    рахується з реальним kappa_i(k); параметр залишено явним на випадок
    майбутнього використання repair і для "сліпого" варіанта.
    """

    def __init__(
        self, items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool = True
    ) -> None:
        super().__init__()
        self.items = items
        self.system = system
        self.aware_of_cold_start = aware_of_cold_start

    def _do(self, problem, X, **kwargs):
        X = np.asarray(X, dtype=int).copy()
        for row in range(X.shape[0]):
            X[row] = _repair_one(
                X[row], self.items, self.system, aware_of_cold_start=self.aware_of_cold_start
            )
        return X
