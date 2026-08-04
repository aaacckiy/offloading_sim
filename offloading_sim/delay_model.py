"""
Модель затримки виконання завдання (Розділ 2.4 статті).

    tau_i^total(k) = tau_i^net(s,k) + C_cold(i,k) + tau_i^comp(k) + tau_i^net(k,s)

Кожен доданок реалізовано окремою функцією, що дозволяє незалежно верифікувати
кожен компонент юніт-тестами (Етап 1, крок 1.2 плану практичної частини)
до того, як формула буде використана планувальником.
"""

import math
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Мережева затримка: tau_i^net(s,k) = d_i^in / beta_sk,  a_sk(t) = 1
#                                     +inf,               a_sk(t) = 0
# ---------------------------------------------------------------------------

def network_delay(data_bits: float, beta: float, available: bool) -> float:
    """
    Затримка передачі даних каналом (u, v) (eq. 2.4а / 2.4г).

    Parameters
    ----------
    data_bits : обсяг даних, біт (d_i^in або d_i^out).
    beta      : пропускна здатність каналу, біт/с.
    available : стан доступності каналу a_uv(t) в момент планування
                (модель приймає бінарний знімок на горизонті ΔT,
                розділ 2.1 статті — не неперервну функцію).
    """
    if not available:
        return math.inf
    if beta <= 0:
        raise ValueError("beta (пропускна здатність) має бути > 0")
    return data_bits / beta


# ---------------------------------------------------------------------------
# Затримка холодного старту:
#   C_cold(i,k) = (1 - kappa_i(k)) * [ phi_i / min(beta_reg,k, r_k^disk) + t_k^init ]
# ---------------------------------------------------------------------------

def cold_start_delay(
    kappa_ik: int,
    phi_i: float,
    beta_reg_k: float,
    r_k_disk: float,
    t_k_init: float,
) -> float:
    """
    Затримка розгортання контейнеризованого середовища виконання (eq. 2.5,
    центральний компонент моделі статті).

    kappa_ik : бінарна ознака "прогрітого" кешу, kappa_i(k) in {0,1}.
    phi_i    : розмір образу контейнера завдання, байт.
    beta_reg_k : пропускна здатність каналу вузол-реєстр, байт/с.
    r_k_disk   : швидкість дискового вводу-виводу вузла, байт/с.
    t_k_init   : час ініціалізації середовища виконання (namespace/cgroup/OverlayFS), с.
    """
    if kappa_ik not in (0, 1):
        raise ValueError("kappa_i(k) — бінарна ознака, допустимі значення лише 0 або 1")
    if kappa_ik == 1:
        return 0.0
    if beta_reg_k <= 0 or r_k_disk <= 0:
        raise ValueError("beta_reg_k та r_k_disk мають бути > 0")
    transfer_time = phi_i / min(beta_reg_k, r_k_disk)
    return transfer_time + t_k_init


# ---------------------------------------------------------------------------
# Час обчислення: модель M/G/1, формула Поллачека-Хінчіна (eq. 2.6)
#   tau_i^comp(k) = c_i / r_k^cpu + W_k
#   W_k = rho_k * (1 + CV_c^2) / (2 * mu_k * (1 - rho_k))
#   mu_k = r_k^cpu / c_bar,  rho_k = lambda_k / mu_k
# ---------------------------------------------------------------------------

def service_intensity(r_k_cpu: float, mean_complexity: float) -> float:
    """mu_k = r_k^cpu / c_bar — інтенсивність обслуговування вузла."""
    if mean_complexity <= 0:
        raise ValueError("mean_complexity (c_bar) має бути > 0")
    return r_k_cpu / mean_complexity


def cv_c2_uniform(a: float, b: float) -> float:
    """
    Квадрат коефіцієнта варіації складності завдань для c_i ~ U(a,b)
    (аналітична формула, розділ 2.4 статті, підрозділ 5.2):
        CV_c^2 = (b - a)^2 / [3 * (a + b)^2]
    """
    if not (0 <= a < b):
        raise ValueError("Потрібно 0 <= a < b для U(a,b)")
    return (b - a) ** 2 / (3 * (a + b) ** 2)


def queueing_delay(rho_k: float, cv_c2: float, mu_k: float) -> float:
    """
    Час очікування в черзі M/G/1, формула Поллачека-Хінчіна (eq. 2.6):
        W_k = rho_k * (1 + CV_c^2) / (2 * mu_k * (1 - rho_k))

    Модель коректна лише при rho_k < 1 (розділ 2.4 статті, умова стійкості
    черги) — при rho_k >= 1 функція навмисно кидає виняток, а не повертає
    +inf, щоб відрізнити "черга нестабільна" (помилка конфігурації
    експерименту) від "канал недоступний" (мережева модель, network_delay).
    """
    if cv_c2 < 0:
        raise ValueError("CV_c^2 не може бути від'ємним")
    if rho_k >= 1:
        raise ValueError(
            f"Модель M/G/1 некоректна при rho_k >= 1 (отримано rho_k={rho_k}); "
            "порушено умову стійкості черги (C3 має це запобігати на рівні планувальника)"
        )
    if rho_k < 0:
        raise ValueError("rho_k не може бути від'ємним")
    return rho_k * (1 + cv_c2) / (2 * mu_k * (1 - rho_k))


def computation_delay(
    c_i: float,
    r_k_cpu: float,
    rho_k: float,
    cv_c2: float,
    mean_complexity: float,
) -> float:
    """
    Повний час обчислення завдання i на вузлі k (eq. 2.6):
        tau_i^comp(k) = c_i / r_k^cpu + W_k
    """
    mu_k = service_intensity(r_k_cpu, mean_complexity)
    w_k = queueing_delay(rho_k, cv_c2, mu_k)
    return c_i / r_k_cpu + w_k


# ---------------------------------------------------------------------------
# Повна затримка виконання завдання (eq. 2.4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinkParams:
    """Параметри одного напрямленого каналу зв'язку (u, v): beta_uv, a_uv(t)."""

    beta: float       # біт/с (для tau_net) або байт/с (для C_cold, беручи beta_reg_k)
    available: bool


def total_delay(
    *,
    d_in: float,
    link_in: LinkParams,
    kappa_ik: int,
    phi_i: float,
    beta_reg_k: float,
    r_k_disk: float,
    t_k_init: float,
    c_i: float,
    r_k_cpu: float,
    rho_k: float,
    cv_c2: float,
    mean_complexity: float,
    d_out: float,
    link_out: LinkParams,
) -> float:
    """
    tau_i^total(k) = tau_i^net(s,k) + C_cold(i,k) + tau_i^comp(k) + tau_i^net(k,s)  (eq. 2.4)

    Повертає +inf, якщо хоча б один із каналів (вхідний або вихідний)
    недоступний — відповідно до a_uv(t) = 0 => tau_net = +inf у моделі статті.
    """
    tau_in = network_delay(d_in, link_in.beta, link_in.available)
    if math.isinf(tau_in):
        return math.inf

    c_cold = cold_start_delay(kappa_ik, phi_i, beta_reg_k, r_k_disk, t_k_init)
    tau_comp = computation_delay(c_i, r_k_cpu, rho_k, cv_c2, mean_complexity)

    tau_out = network_delay(d_out, link_out.beta, link_out.available)
    if math.isinf(tau_out):
        return math.inf

    return tau_in + c_cold + tau_comp + tau_out
