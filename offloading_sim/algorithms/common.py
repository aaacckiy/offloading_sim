"""
Спільна інфраструктура для планувальників (Розділ 3, Розділ 4 статті).

Ключове архітектурне рішення цього модуля — розрізнення "переконання" (belief)
та "реальності" (ground truth) при обчисленні tau_i^total(k):

  - RR та MLG (Розділ 1, п. "5. Research gap" статті) неявно приймають
    kappa_i(k) = 1 при виборі вузла — тобто ПЛАНУЮТЬ так, ніби холодного
    старту не існує;
  - MLG-C і NSGA-III-CA (Етап 4) використовують РЕАЛЬНЕ kappa_i(k) при виборі;
  - але РЕАЛЬНА затримка (те, що фактично станеться при виконанні) завжди
    рахується з істинним kappa_i(k), незалежно від того, що "думав" планувальник.

Ця різниця believed vs real є прямою операціоналізацією метрики M1
(Δτbias = 1/N * sum[tau_real(k*) - tau_believed(k*)], Розділ 5.4 статті) і
буде повторно використана в Етапі 3-4 для "стандартного" NSGA-III (який також,
за таблицею baseline-алгоритмів статті, не враховує C_cold у своїй цільовій
функції) — тому ця логіка винесена сюди, а не в greedy_latency.py.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ..delay_model import LinkParams, total_delay
from ..resource_model import NodeResources, NodeState, TaskDemand
from ..topology import Task


@dataclass(frozen=True)
class WorkloadItem:
    """
    Об'єднує t_i (topology.Task: джерело, d_in, c_i, d_out, tau_req, phi_i)
    з відповідним u_i (resource_model.TaskDemand: u_cpu, u_mem) для того самого
    task_id. У моделі статті це два окремі кортежі (Розділ 2.2 та 2.3), що
    завжди розглядаються разом при плануванні — звідси об'єднувальна обгортка,
    а не злиття двох dataclass-ів в один.
    """

    task: Task
    demand: TaskDemand

    def __post_init__(self) -> None:
        if self.task.task_id != self.demand.task_id:
            raise ValueError(
                f"task.task_id ({self.task.task_id!r}) і demand.task_id "
                f"({self.demand.task_id!r}) мають збігатися"
            )


@dataclass(frozen=True)
class NodeRuntimeProfile:
    """
    Параметри вузла, потрібні для C_cold(i,k), але не для C1-C3:
    beta_reg — пропускна здатність каналу вузол-реєстр (байт/с),
    t_init   — час ініціалізації середовища виконання (с).
    """

    beta_reg: float
    t_init: float
    alpha: float = 0.7  # параметр апаратного профілю p_k(rho) (eq. 2.5); 0.7 - типове значення з підрозділу 5.2 статті (клас Mid-range)

    def __post_init__(self) -> None:
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError("alpha має належати [0, 1]")


@dataclass
class SystemState:
    """
    Знімок стану гібридної системи на момент планування (розділ 2.1 статті):
    топологія + ресурсні профілі + мутабельний стан завантаження вузлів +
    стан реєстру образів (R_k) + параметри моделі черги M/G/1.

    mean_complexity (c_bar) та cv_c2 (CV_c^2) тут — ГЛОБАЛЬНІ константи
    (параметри розподілу складності завдань, відомі планувальнику апріорі —
    відповідає постановці підрозділу 5.2 статті, де всі завдання генеруються
    з одного й того ж U(a,b)). Якщо в майбутньому знадобиться гетерогенний
    потік з різними профілями складності по вузлах — це поле стане
    Dict[str, float], без зміни решти інтерфейсу.
    """

    node_ids: List[str]
    resources: Dict[str, NodeResources]
    runtime: Dict[str, NodeRuntimeProfile]
    states: Dict[str, NodeState]
    links_in: Dict[Tuple[str, str], LinkParams]   # (source, node_id) -> d_in канал
    links_out: Dict[Tuple[str, str], LinkParams]  # (node_id, source) -> d_out канал
    warm_registry: Dict[str, Set[str]]            # node_id -> {task_id, ...} = R_k
    mean_complexity: float
    cv_c2: float
    rho_max: float = 0.85

    def link_in(self, source: str, node_id: str) -> LinkParams:
        return self.links_in[(source, node_id)]

    def link_out(self, node_id: str, source: str) -> LinkParams:
        return self.links_out[(node_id, source)]

    def kappa(self, task: Task, node_id: str) -> int:
        """kappa_i(k) = 1[phi_i in R_k] (розділ 2.3 статті)."""
        return task.kappa_at(self.warm_registry.get(node_id, set()))


@dataclass(frozen=True)
class TaskAssignment:
    """Результат планування одного завдання: обраний вузол (або None -
    завдання нездійсненне) і два значення затримки — believed і real."""

    task_id: str
    node_id: Optional[str]
    believed_delay: float
    real_delay: float

    @property
    def is_infeasible(self) -> bool:
        return self.node_id is None


@dataclass
class AssignmentResult:
    """
    Повне призначення X для пакету завдань + похідні метрики M1, M2, M5
    (Розділ 5.4 статті). F1/F2/F3 (сукупна затримка/енергія/дисбаланс)
    навмисно НЕ рахуються тут — вони потребують фінального X для ВСІХ
    алгоритмів одразу (щоб порахувати rho_k(X) коректно) і належать
    окремому evaluation-модулю Етапу 6 (експериментальний конвеєр).
    """

    assignments: List[TaskAssignment]

    def infeasible_rate(self) -> float:
        """M5: IFR = |{i : X не визначено для i}| / N."""
        n = len(self.assignments)
        if n == 0:
            return 0.0
        infeasible = sum(1 for a in self.assignments if a.is_infeasible)
        return infeasible / n

    def deadline_violation_rate(self, tasks_by_id: Dict[str, Task]) -> float:
        """
        M2: DVR = |{i : tau_real(k*) > tau_req_i}| / N_feasible * 100%.

        Рахується лише по ЗДІЙСНЕННИХ призначеннях: для нездійсненних завдань
        k* не визначено, тому формула статті (Розділ 5.4) до них незастосовна
        безпосередньо. Це — явне рішення щодо межового випадку IFR > 0,
        яке впливає на порівнянність DVR між алгоритмами з різним IFR
        (варте окремого обговорення на Етапі 7 — статистична обробка).
        """
        feasible = [a for a in self.assignments if not a.is_infeasible]
        if not feasible:
            return 0.0
        violated = sum(
            1 for a in feasible if a.real_delay > tasks_by_id[a.task_id].tau_req
        )
        return 100.0 * violated / len(feasible)

    def mean_bias(self) -> float:
        """
        M1: Δτbias = (1/N_feasible) * sum(tau_real(k*) - tau_believed(k*)).

        Та сама примітка щодо N vs N_feasible, що й у deadline_violation_rate.
        Для алгоритмів, обізнаних про C_cold (MLG-C), believed == real за
        побудовою (aware_of_cold_start=True для обох обчислень), тому
        очікуване значення тотожно 0 — це прямий тест коректності реалізації.
        """
        feasible = [a for a in self.assignments if not a.is_infeasible]
        if not feasible:
            return 0.0
        return sum(a.real_delay - a.believed_delay for a in feasible) / len(feasible)


def estimate_delay(
    item: WorkloadItem,
    node_id: str,
    system: SystemState,
    *,
    aware_of_cold_start: bool,
) -> float:
    """
    tau_i^total(k) (eq. 2.4), де kappa_i(k) або РЕАЛЬНЕ (aware=True), або
    примусово 1 (aware=False — планувальник "не бачить" стан кешу, що
    відповідає описаному в статті допущенню kappa_i(k)≡1 у наївних методах).

    rho_k для черги береться як ПОТОЧНИЙ (до додавання цього завдання) стан
    вузла — відповідає примітці статті про тотожність ресурсного rho_k(t) і
    трафік-інтенсивності СМО rho_k у формулі Поллачека-Хінчіна (Розділ 2.4).
    """
    resources = system.resources[node_id]
    runtime = system.runtime[node_id]
    state = system.states[node_id]
    task = item.task

    link_in = system.link_in(task.source_node, node_id)
    link_out = system.link_out(node_id, task.source_node)
    kappa_ik = system.kappa(task, node_id) if aware_of_cold_start else 1
    rho_k = state.rho()

    return total_delay(
        d_in=task.d_in,
        link_in=link_in,
        kappa_ik=kappa_ik,
        phi_i=task.phi_i,
        beta_reg_k=runtime.beta_reg,
        r_k_disk=resources.r_disk,
        t_k_init=runtime.t_init,
        c_i=task.c_i,
        r_k_cpu=resources.r_cpu,
        rho_k=rho_k,
        cv_c2=system.cv_c2,
        mean_complexity=system.mean_complexity,
        d_out=task.d_out,
        link_out=link_out,
    )


def is_feasible(item: WorkloadItem, node_id: str, system: SystemState) -> bool:
    """
    Перевірка C1 (CPU), C2 (RAM), C3 (queue stability) та C5 (availability)
    ПЕРЕД тентативним додаванням завдання на вузол. C4 (deadline) свідомо
    винесено з цієї функції — планувальники (greedy_latency.py,
    round_robin.py) перевіряють дедлайн окремо, оскільки для цього їм
    потрібне значення believed_delay, яке залежить від aware_of_cold_start.
    """
    resources = system.resources[node_id]
    state = system.states[node_id]
    demand = item.demand
    task = item.task

    link_in = system.link_in(task.source_node, node_id)
    link_out = system.link_out(node_id, task.source_node)
    if not (link_in.available and link_out.available):          # C5
        return False
    if state.residual_cpu() < demand.u_cpu - 1e-9:               # C1
        return False
    if state.residual_mem() < demand.u_mem - 1e-9:               # C2
        return False
    tentative_rho = (state.used_cpu() + demand.u_cpu) / resources.r_cpu
    if tentative_rho > system.rho_max + 1e-9:                    # C3
        return False
    return True
