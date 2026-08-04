"""
Ініціалізація популяції (Розділ 4.4 статті, "Повний алгоритм NSGA-III-CA",
крок 3): "Ініціалізувати P0 жадібною евристикою + збурення (|P0|=η)".

ОНОВЛЕНО за уточненою специфікацією (Article_1_2.docx): "завдання
обробляються в довільному порядку, і кожне призначається на вузол з
мінімальним τ_i^total(k) СЕРЕД ВУЗЛІВ, ЩО ЗАДОВОЛЬНЯЮТЬ C1, C2 ТА C5 на
момент призначення (з урахуванням уже розподілених раніше завдань); якщо
жоден вузол не задовольняє ці обмеження, завдання призначається на вузол з
мінімальним CV-порушенням."

Це ЗМІНА порівняно з першою версією цього модуля, яка свідомо ігнорувала
C1/C2/C5 при побудові бази (поклавшись на подальший repair) - стаття тепер
прямо вимагає феासibility-усвідомлену жадібну процедуру вже на етапі
ініціалізації.
"""

import math
from typing import List

import numpy as np
from pymoo.core.sampling import Sampling

from ..algorithms.common import SystemState, WorkloadItem
from ..delay_model import total_delay


def _link_available(system: SystemState, source: str, node_id: str) -> bool:
    link_in = system.link_in(source, node_id)
    link_out = system.link_out(node_id, source)
    return link_in.available and link_out.available


def greedy_baseline_assignment(
    items: List[WorkloadItem], system: SystemState, *, aware_of_cold_start: bool
) -> np.ndarray:
    """
    Жадібна базова лінія (Розділ 4.2 статті, уточнення в Article_1_2.docx):
    для кожного завдання (у порядку items) обирається вузол з мінімальним
    tau_i^total СЕРЕД вузлів, що задовольняють C1 (CPU), C2 (RAM) і C5
    (доступність каналу) з урахуванням уже розподілених раніше в цій самій
    процедурі завдань. Якщо жоден вузол не задовольняє ці обмеження -
    обирається вузол з мінімальним сумарним порушенням C1+C2 (нормованим
    відносно ємності вузла) серед вузлів з доступним каналом (C5 не
    "згладжується" - недоступний канал лишається жорстким фільтром навіть
    у фолбеку, оскільки на відміну від ресурсної тісноти, це не питання
    ступеня, а бінарної досяжності).

    C4 (дедлайн) НЕ перевіряється тут - це лише стартова точка для
    NSGA-III-CA; C4 обробляється м'яко через CV(X) при недомінованому
    сортуванні (як і решта популяції).
    """
    node_ids = system.node_ids
    x = np.zeros(len(items), dtype=int)
    used_cpu = {node_id: 0.0 for node_id in node_ids}
    used_mem = {node_id: 0.0 for node_id in node_ids}

    for i, item in enumerate(items):
        task = item.task
        demand = item.demand

        feasible_candidates = []  # (delay, node_idx)
        for node_idx, node_id in enumerate(node_ids):
            if not _link_available(system, task.source_node, node_id):  # C5
                continue
            resources = system.resources[node_id]
            new_cpu = used_cpu[node_id] + demand.u_cpu
            new_mem = used_mem[node_id] + demand.u_mem
            if new_cpu > resources.r_cpu + 1e-9:  # C1
                continue
            if new_mem > resources.r_mem + 1e-9:  # C2
                continue

            runtime = system.runtime[node_id]
            link_in = system.link_in(task.source_node, node_id)
            link_out = system.link_out(node_id, task.source_node)
            kappa_ik = system.kappa(task, node_id) if aware_of_cold_start else 1
            rho_k = min(used_cpu[node_id] / resources.r_cpu, 0.999)

            delay = total_delay(
                d_in=task.d_in, link_in=link_in,
                kappa_ik=kappa_ik, phi_i=task.phi_i,
                beta_reg_k=runtime.beta_reg, r_k_disk=resources.r_disk, t_k_init=runtime.t_init,
                c_i=task.c_i, r_k_cpu=resources.r_cpu, rho_k=rho_k,
                cv_c2=system.cv_c2, mean_complexity=system.mean_complexity,
                d_out=task.d_out, link_out=link_out,
            )
            feasible_candidates.append((delay, node_idx))

        if feasible_candidates:
            best_node_idx = min(feasible_candidates, key=lambda pair: pair[0])[1]
        else:
            # Фолбек: серед вузлів з доступним каналом (C5) - мінімальне
            # сумарне порушення C1+C2, нормоване відносно ємності вузла
            # (щоб CPU і RAM-порушення були сумірні попри різні одиниці).
            best_node_idx = None
            best_violation = math.inf
            for node_idx, node_id in enumerate(node_ids):
                if not _link_available(system, task.source_node, node_id):
                    continue
                resources = system.resources[node_id]
                new_cpu = used_cpu[node_id] + demand.u_cpu
                new_mem = used_mem[node_id] + demand.u_mem
                cpu_violation = max(0.0, new_cpu - resources.r_cpu) / resources.r_cpu
                mem_violation = max(0.0, new_mem - resources.r_mem) / resources.r_mem
                violation = cpu_violation + mem_violation
                if violation < best_violation:
                    best_violation = violation
                    best_node_idx = node_idx
            if best_node_idx is None:
                # Вироджений випадок: жоден вузол не має доступного каналу
                # до джерела цього завдання - жодного кращого вибору немає.
                best_node_idx = 0

        x[i] = best_node_idx
        chosen = node_ids[best_node_idx]
        used_cpu[chosen] += demand.u_cpu
        used_mem[chosen] += demand.u_mem

    return x


class GreedyPerturbedSampling(Sampling):
    """
    P0 = {жадібна базова лінія зі збуренням floor(perturbation_fraction * N)
    генів} x η, незалежне збурення для кожної особини (Розділ 4.4 статті).

    perturbation_fraction за замовчуванням 0.3, як явно вказано в описі
    кодування розв'язку статті ("наступним випадковим збуренням
    ⌊0.3⋅N⌋ призначень").
    """

    def __init__(
        self,
        items: List[WorkloadItem],
        system: SystemState,
        *,
        aware_of_cold_start: bool,
        perturbation_fraction: float = 0.3,
    ) -> None:
        super().__init__()
        if not (0.0 <= perturbation_fraction <= 1.0):
            raise ValueError("perturbation_fraction має належати [0, 1]")
        self.items = items
        self.system = system
        self.aware_of_cold_start = aware_of_cold_start
        self.perturbation_fraction = perturbation_fraction

    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        rng = random_state if random_state is not None else np.random.default_rng()
        baseline = greedy_baseline_assignment(
            self.items, self.system, aware_of_cold_start=self.aware_of_cold_start
        )
        n_var = len(baseline)
        n_nodes = len(self.system.node_ids)
        n_perturb = math.floor(self.perturbation_fraction * n_var)

        X = np.tile(baseline, (n_samples, 1))
        if n_perturb == 0 or n_nodes <= 1:
            return X

        for row in range(n_samples):
            genes = rng.choice(n_var, size=n_perturb, replace=False)
            X[row, genes] = rng.integers(0, n_nodes, size=n_perturb)

        return X
