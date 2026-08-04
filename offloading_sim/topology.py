"""
Топологічна модель системи та генератор завдань (Розділ 2.1 та підрозділ 5.2
статті).

Гібридна система: G = (V, E, W), V = V_edge ∪ V_cloud ∪ V_iot.
Тут реалізовано мінімальний генератор, достатній для Етапу 1 (верифікація
формул) — повноцінний конфігураційний генератор (S/M/L, класи вузлів
Lightweight/Mid-range/Server-grade) належить Етапу 5 плану (експериментальний
конвеєр) і буде побудований поверх цих примітивів.
"""

from dataclasses import dataclass, field
from enum import Enum
import random
from typing import List

from .resource_model import NodeResources


class NodeKind(Enum):
    IOT = "iot"
    EDGE = "edge"
    CLOUD = "cloud"


@dataclass(frozen=True)
class Task:
    """
    t_i = (v_s(i), d_in, c_i, d_out, tau_req, kappa_i(k), phi_i)  (Розділ 2.3 статті).

    kappa_i(k) навмисно НЕ зберігається тут як єдине значення: у моделі це
    характеристика ПАРИ (завдання, вузол) — kappa_i(k) = 1[phi_i in R_k].
    Тому kappa обчислюється методом kappa_at(), а не зберігається як поле.
    """

    task_id: str
    source_node: str
    d_in: float       # біт
    c_i: float         # інструкцій (складність)
    d_out: float       # біт
    tau_req: float      # с, жорсткий дедлайн
    phi_i: float        # байт, розмір образу контейнера

    def kappa_at(self, warm_registry: set) -> int:
        """kappa_i(k) = 1[phi_i in R_k] — тут R_k представлено множиною
        ідентифікаторів образів, що вважаються "прогрітими" на вузлі k."""
        return 1 if self.task_id in warm_registry else 0


def sample_uniform_tasks(
    n_tasks: int,
    source_nodes: List[str],
    d_in_range=(1e6, 50e6),     # 1-50 МБ у бітах (див. нижче: *8 для біт)
    c_range=(500, 5000),        # MIPS*с (складність) — U(500,5000), стаття §5.2
    d_out_range=(0.1e6, 5e6),
    tau_req_range=(0.5, 5.0),
    phi_range=(200e6, 800e6),   # байт
    seed: int | None = None,
) -> List[Task]:
    """
    Генерує N завдань за розподілами підрозділу 5.2 статті:
        d_in ~ U(1,50) МБ, c_i ~ U(500,5000) MIPS, d_out ~ U(0.1,5) МБ,
        tau_req ~ U(0.5,5) с, phi_i ~ U(200,800) МБ.

    seed фіксує реалізацію інстансу задачі — обов'язково для парного
    дизайну Вілкоксона (Етап 5, крок 5.1 плану): один і той самий seed має
    використовуватись при генерації задачі для ВСІХ алгоритмів, що
    порівнюються в межах одного прогону R.
    """
    rng = random.Random(seed)
    tasks: List[Task] = []
    for i in range(n_tasks):
        tasks.append(
            Task(
                task_id=f"t{i}",
                source_node=rng.choice(source_nodes),
                d_in=rng.uniform(*d_in_range),
                c_i=rng.uniform(*c_range),
                d_out=rng.uniform(*d_out_range),
                tau_req=rng.uniform(*tau_req_range),
                phi_i=rng.uniform(*phi_range),
            )
        )
    return tasks


def empirical_cv_c2(tasks: List[Task]) -> float:
    """
    Емпіричний CV_c^2 = (sigma_c / c_bar)^2 по вибірці c_i завдань —
    використовується для перевірки збіжності до аналітичної формули
    cv_c2_uniform(a, b) при зростанні n_tasks (тест test_topology.py).
    """
    n = len(tasks)
    if n == 0:
        raise ValueError("Порожній список завдань")
    c_values = [t.c_i for t in tasks]
    mean_c = sum(c_values) / n
    if mean_c == 0:
        raise ValueError("Середня складність не може дорівнювати 0")
    variance = sum((c - mean_c) ** 2 for c in c_values) / n
    return variance / (mean_c ** 2)
