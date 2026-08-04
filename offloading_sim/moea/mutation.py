"""
Cache-aware оператор мутації (Розділ 4.3 статті) — центральний внесок
NSGA-III-CA.

    omega_i(k') = kappa_i(k') * gamma + (1 - kappa_i(k')) * (1 - gamma)   (eq. 4.2)
    P(x_i <- k') = omega_i(k') * 1[k' feasible] / sum_k'' (...)            (eq. 4.3)

При gamma=0.5: omega=0.5 для будь-якого kappa -> ваги рівні -> звужується
до стандартної рівноймовірної мутації (стаття, Розділ 4.3: "P(cold|0.5,ξ) =
1-ξ - саме та ймовірність, яку дає рівноймовірний (uniform, γ=0.5) вибір").

Модуль розділений на дві частини, що тестуються НЕЗАЛЕЖНО:
  - чиста математика (p_cold_given_gamma_xi, cache_aware_weights,
    choose_node_cache_aware) - без жодної залежності від pymoo, перевіряється
    Monte-Carlo проти закритої форми з статті;
  - CacheAwareMutation - тонка обгортка pymoo.core.mutation.Mutation навколо
    цієї математики, з "феноменологічним" C5-фільтром кандидатів (недоступний
    канал ніколи не розглядається як ціль мутації).
"""

from typing import List, Sequence

import numpy as np
from pymoo.core.mutation import Mutation

from ..algorithms.common import SystemState, WorkloadItem


def p_cold_given_gamma_xi(gamma: float, xi: float) -> float:
    """
    P(cold | gamma, xi) = (1-xi)(1-gamma) / [xi*gamma + (1-xi)(1-gamma)]  (Розділ 4.3 статті).

    xi - частка "прогрітих" вузлів серед допустимих кандидатів для завдання i.
    Перевірено в тестах: p_cold_given_gamma_xi(0.5, xi) == 1 - xi для будь-якого xi
    (звуження до рівноймовірного вибору).
    """
    if not (0.0 < gamma < 1.0):
        raise ValueError("gamma має належати (0, 1)")
    if not (0.0 <= xi <= 1.0):
        raise ValueError("xi має належати [0, 1]")
    numerator = (1 - xi) * (1 - gamma)
    denominator = xi * gamma + (1 - xi) * (1 - gamma)
    if denominator == 0:
        # xi=1 (усі прогріті) і gamma=1 (вироджений випадок) - холодних кандидатів немає
        return 0.0
    return numerator / denominator


def cache_aware_weights(kappas: Sequence[int], gamma: float) -> np.ndarray:
    """omega_i(k') = kappa*gamma + (1-kappa)*(1-gamma) для кожного кандидата (eq. 4.2)."""
    k = np.asarray(list(kappas), dtype=float)
    if not np.all((k == 0) | (k == 1)):
        raise ValueError("kappas мають бути бінарними (0 або 1)")
    return k * gamma + (1 - k) * (1 - gamma)


def choose_node_cache_aware(
    candidate_node_ids: List[str],
    kappas: Sequence[int],
    gamma: float,
    rng: np.random.Generator,
) -> str:
    """
    Один акт вибору цільового вузла для мутації гена (eq. 4.3, нормалізована
    ймовірність уже серед ФІДЖИБЛ-кандидатів - фільтрація за C5 відбувається
    ДО виклику цієї функції, тут candidate_node_ids вже відфільтровані).
    """
    if len(candidate_node_ids) == 0:
        raise ValueError("Порожній список кандидатів")
    weights = cache_aware_weights(kappas, gamma)
    probs = weights / weights.sum()
    idx = rng.choice(len(candidate_node_ids), p=probs)
    return candidate_node_ids[idx]


class CacheAwareMutation(Mutation):
    """
    Cache-aware мутація (Розділ 4.3 статті) як оператор pymoo.

    prob_var (імовірність мутації ОКРЕМОГО гена) за замовчуванням 1/n_var —
    відповідає "pm = 1/N, одна мутація на особину" з таблиці параметрів
    статті (Розділ 4.5). self.prob (успадковано від Mutation) залишається
    1.0 - оператор завжди "запускається" на кожній особині, а власне рішення
    "мутувати чи ні" приймається ПОГЕННО всередині _do через prob_var.

    Кандидати для нового значення гена обмежені вузлами з доступним каналом
    до джерела завдання (C5) - недоступний вузол ніколи не пропонується як
    ціль мутації, незалежно від gamma.
    """

    def __init__(
        self,
        items: List[WorkloadItem],
        system: SystemState,
        gamma: float = 0.8,
        prob_var: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(prob=1.0, **kwargs)
        if not (0.0 < gamma < 1.0):
            raise ValueError("gamma (γ) має належати (0.5, 1) за постановкою статті (Розділ 4.3)")
        self.items = items
        self.system = system
        self.gamma = gamma
        self._prob_var = prob_var

    def _do(self, problem, X, params=None, *args, random_state=None, **kwargs):
        rng = random_state if random_state is not None else np.random.default_rng()
        X = np.asarray(X, dtype=int).copy()
        n_ind, n_var = X.shape
        prob_var = self._prob_var if self._prob_var is not None else 1.0 / n_var
        node_ids = self.system.node_ids

        for row in range(n_ind):
            for gene in range(n_var):
                if rng.random() > prob_var:
                    continue

                task = self.items[gene].task
                candidates: List[str] = []
                kappas: List[int] = []
                for node_id in node_ids:
                    link_in = self.system.link_in(task.source_node, node_id)
                    link_out = self.system.link_out(node_id, task.source_node)
                    if not (link_in.available and link_out.available):  # C5
                        continue
                    candidates.append(node_id)
                    kappas.append(self.system.kappa(task, node_id))

                if not candidates:
                    continue  # немає жодного досяжного вузла - ген лишається без змін

                chosen = choose_node_cache_aware(candidates, kappas, self.gamma, rng)
                X[row, gene] = node_ids.index(chosen)

        return X
