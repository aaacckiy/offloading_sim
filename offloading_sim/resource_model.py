"""
Ресурсна модель вузлів гібридної системи (Розділ 2.2 статті).

Формалізує:
  - статичний вектор ресурсів вузла  r_k = (r_cpu, r_mem, r_disk, p_idle, p_max);
  - вектор ресурсоємності завдання   u_i = (u_cpu, u_mem, 0, 0, 0);
  - поточний стан вузла              r_k(t) = r_k - sum_{i in A_k(t)} u_i;
  - коефіцієнт завантаження          rho_k(t) = sum_{i in A_k(t)} u_i^cpu / r_k^cpu.

Примітка щодо еквівалентності зображень (стаття, розділ 2.2):
  rho_k(t) = 1 - r_k^cpu(t) / r_k^cpu
Обидва вирази мають давати однаковий результат — це перевіряється тестом
test_rho_equivalence у tests/test_resource_model.py.
"""

from dataclasses import dataclass
from typing import Dict, Iterable


@dataclass(frozen=True)
class NodeResources:
    """Статичний вектор ресурсів вузла v_k in V_edge (або V_cloud)."""

    node_id: str
    r_cpu: float   # обчислювальна потужність, MIPS
    r_mem: float   # обсяг оперативної пам'яті, байт
    r_disk: float  # швидкість дискового вводу-виводу, байт/с
    p_idle: float  # споживана потужність у режимі простою, Вт
    p_max: float   # споживана потужність при максимальному навантаженні, Вт

    def __post_init__(self) -> None:
        for name in ("r_cpu", "r_mem", "r_disk", "p_max"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} має бути > 0 для вузла {self.node_id!r}")
        if not (0 <= self.p_idle <= self.p_max):
            raise ValueError(
                f"p_idle має належати [0, p_max] для вузла {self.node_id!r}"
            )


@dataclass(frozen=True)
class TaskDemand:
    """Вектор ресурсоємності завдання: u_i = (u_cpu, u_mem, 0, 0, 0)."""

    task_id: str
    u_cpu: float
    u_mem: float

    def __post_init__(self) -> None:
        if self.u_cpu < 0 or self.u_mem < 0:
            raise ValueError(f"u_cpu/u_mem не можуть бути від'ємними ({self.task_id!r})")


class NodeState:
    """
    Динамічний стан вузла в момент часу t: множина A_k(t) завдань, що
    виконуються, і похідні від неї величини r_k(t), rho_k(t) та перевірки
    обмежень C1 (CPU), C2 (RAM), C3 (queue stability).

    Клас навмисно НЕ перевіряє feasibility при assign() — рішення про
    допустимість призначення належить планувальнику (алгоритмам розділу 4
    плану), а не ресурсній моделі; це дозволяє планувальнику тимчасово
    порушувати обмеження під час пошуку (м'яка релаксація через CV(X),
    розділ 3.3 статті) і перевіряти жорсткість лише на фінальному розв'язку.
    """

    def __init__(self, resources: NodeResources) -> None:
        self.resources = resources
        self._running: Dict[str, TaskDemand] = {}

    def assign(self, task: TaskDemand) -> None:
        self._running[task.task_id] = task

    def release(self, task_id: str) -> None:
        self._running.pop(task_id, None)

    def running_tasks(self) -> Iterable[TaskDemand]:
        return self._running.values()

    def used_cpu(self) -> float:
        return sum(t.u_cpu for t in self._running.values())

    def used_mem(self) -> float:
        return sum(t.u_mem for t in self._running.values())

    def residual_cpu(self) -> float:
        """r_k^cpu(t) = r_k^cpu - sum_{i in A_k(t)} u_i^cpu."""
        return self.resources.r_cpu - self.used_cpu()

    def residual_mem(self) -> float:
        """r_k^mem(t) = r_k^mem - sum_{i in A_k(t)} u_i^mem."""
        return self.resources.r_mem - self.used_mem()

    def rho(self) -> float:
        """
        Коефіцієнт завантаження вузла (eq. 2.3):
            rho_k(t) = sum_{i in A_k(t)} u_i^cpu / r_k^cpu.
        """
        return self.used_cpu() / self.resources.r_cpu

    def rho_via_residual(self) -> float:
        """
        Еквівалентне зображення через залишкові ресурси (стаття, розділ 2.2):
            rho_k(t) = 1 - r_k^cpu(t) / r_k^cpu.
        Використовується виключно для перевірки узгодженості з rho(); у
        решті коду слід використовувати rho() як єдине нормоване представлення.
        """
        return 1.0 - self.residual_cpu() / self.resources.r_cpu

    # --- обмеження C1-C3 (Розділ 3.3 статті) ---

    def check_c1(self, eps: float = 1e-9) -> bool:
        """C1 (CPU): sum_i u_i^cpu <= r_k^cpu."""
        return self.residual_cpu() >= -eps

    def check_c2(self, eps: float = 1e-9) -> bool:
        """C2 (RAM): sum_i u_i^mem <= r_k^mem."""
        return self.residual_mem() >= -eps

    def check_c3(self, rho_max: float = 0.85, eps: float = 1e-9) -> bool:
        """C3 (queue stability): rho_k(t) <= rho_max < 1."""
        return self.rho() <= rho_max + eps

    def violation_c1(self) -> float:
        """Складова CV(X) за C1: max(0, sum u_i^cpu - r_k^cpu)."""
        return max(0.0, self.used_cpu() - self.resources.r_cpu)

    def violation_c3(self, rho_max: float = 0.85) -> float:
        """Складова CV(X) за C3: max(0, rho_k - rho_max)."""
        return max(0.0, self.rho() - rho_max)
