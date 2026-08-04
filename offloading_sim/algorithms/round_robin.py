"""
RR (Round-Robin) — детермінований базовий алгоритм без урахування C_cold
(таблиця "Базові алгоритми", Розділ 5.3 статті: "RR | детермінований | ні").

На відміну від MLG, RR не обирає вузол за критерієм затримки — він циклічно
перебирає вузли в фіксованому порядку і приймає ПЕРШИЙ, що є ресурсно/
мережево здійсненним (C1, C2, C3, C5) і чия believed_delay (з kappa≡1, як і
для MLG) не порушує дедлайн (C4). Якщо жоден вузол у циклі не підходить —
завдання нездійсненне.
"""

import math
from typing import List

from .common import AssignmentResult, SystemState, TaskAssignment, WorkloadItem, estimate_delay, is_feasible


def round_robin_schedule(items: List[WorkloadItem], system: SystemState) -> AssignmentResult:
    assignments: List[TaskAssignment] = []
    n = len(system.node_ids)
    if n == 0:
        raise ValueError("SystemState не містить жодного вузла")

    idx = 0
    for item in items:
        assigned = False
        for attempt in range(n):
            candidate = system.node_ids[(idx + attempt) % n]
            if not is_feasible(item, candidate, system):
                continue
            believed = estimate_delay(item, candidate, system, aware_of_cold_start=False)
            if believed > item.task.tau_req:  # C4, за переконанням планувальника
                continue

            real = estimate_delay(item, candidate, system, aware_of_cold_start=True)
            system.states[candidate].assign(item.demand)
            assignments.append(TaskAssignment(item.task.task_id, candidate, believed, real))
            idx = (idx + attempt + 1) % n  # наступний цикл починається з наступного вузла
            assigned = True
            break

        if not assigned:
            assignments.append(TaskAssignment(item.task.task_id, None, math.inf, math.inf))
            idx = (idx + 1) % n

    return AssignmentResult(assignments)
