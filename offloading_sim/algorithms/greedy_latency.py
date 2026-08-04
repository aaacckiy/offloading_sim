"""
MLG (Min-Latency Greedy) та MLG-C — жадібні базові алгоритми (таблиця
"Базові алгоритми", Розділ 5.3 статті).

Обидва — це ОДНА й та сама жадібна процедура `_greedy_min_latency`, що
відрізняється лише прапорцем aware_of_cold_start:
  - MLG   (aware_of_cold_start=False) — обирає вузол за believed_delay, де
    kappa_i(k) примусово вважається 1 (як у наївних методах, розділ "Вступ",
    п. 5 статті);
  - MLG-C (aware_of_cold_start=True)  — обирає вузол за believed_delay, де
    kappa_i(k) РЕАЛЬНЕ.

Це навмисне рішення: якщо реалізувати MLG і MLG-C двома незалежними
функціями, легко ненавмисно розсинхронізувати їхню логіку вибору (порядок
обходу вузлів, спосіб перевірки дедлайну тощо), і тоді різниця в
результатах відображатиме не ефект урахування C_cold, а випадкову
відмінність реалізацій. Спільне ядро усуває цей ризик за конструкцією.
"""

import math
from typing import List

from .common import AssignmentResult, SystemState, TaskAssignment, WorkloadItem, estimate_delay, is_feasible


def _greedy_min_latency(
    items: List[WorkloadItem],
    system: SystemState,
    *,
    aware_of_cold_start: bool,
) -> AssignmentResult:
    assignments: List[TaskAssignment] = []

    for item in items:
        candidates = []
        for node_id in system.node_ids:
            if not is_feasible(item, node_id, system):
                continue
            believed = estimate_delay(
                item, node_id, system, aware_of_cold_start=aware_of_cold_start
            )
            if believed > item.task.tau_req:  # C4, за переконанням планувальника
                continue
            candidates.append((believed, node_id))

        if not candidates:
            assignments.append(
                TaskAssignment(item.task.task_id, None, math.inf, math.inf)
            )
            continue

        believed, node_id = min(candidates, key=lambda pair: pair[0])
        real = estimate_delay(item, node_id, system, aware_of_cold_start=True)

        system.states[node_id].assign(item.demand)  # мутація стану для наступних завдань
        assignments.append(TaskAssignment(item.task.task_id, node_id, believed, real))

    return AssignmentResult(assignments)


def min_latency_greedy(items: List[WorkloadItem], system: SystemState) -> AssignmentResult:
    """MLG: обирає вузол з мінімальною believed_delay, ігноруючи C_cold (kappa≡1)."""
    return _greedy_min_latency(items, system, aware_of_cold_start=False)


def min_latency_greedy_cold_aware(
    items: List[WorkloadItem], system: SystemState
) -> AssignmentResult:
    """MLG-C: та сама процедура, але believed_delay враховує реальне kappa_i(k)."""
    return _greedy_min_latency(items, system, aware_of_cold_start=True)
