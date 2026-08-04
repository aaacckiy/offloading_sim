"""
Модель енергоспоживання (Розділ 2.5 статті).

    p_k(rho) = p_idle + (p_max - p_idle) * [ alpha_k * rho + (1 - alpha_k) * rho^2 ]   (eq. 2.5)
    e_i(k)   = p_k(rho_k(X)) * (u_i^cpu / r_k^cpu) / rho_k(X) * tau_i^comp(k)          (eq. 2.6)

alpha_k in [0,1] інтерполює між лінійним (alpha_k=1) і квадратичним (alpha_k=0)
режимами залежності потужності від завантаження залежно від апаратного профілю
вузла (Liu та ін. [9], емпірична апроксимація для CPU).
"""


def power_at_load(rho: float, p_idle: float, p_max: float, alpha: float) -> float:
    """
    p_k(rho) = p_idle + (p_max - p_idle) * (alpha*rho + (1-alpha)*rho^2).

    rho in [0,1] — сукупне завантаження вузла (rho_k(X), формула 3.2 статті).
    alpha in [0,1] — параметр апаратного профілю вузла.
    """
    if not (0 <= alpha <= 1):
        raise ValueError("alpha_k має належати [0, 1]")
    if not (0 <= rho <= 1 + 1e-9):
        raise ValueError(f"rho має належати [0, 1] (отримано {rho})")
    return p_idle + (p_max - p_idle) * (alpha * rho + (1 - alpha) * rho ** 2)


def task_energy(
    u_cpu_i: float,
    r_k_cpu: float,
    rho_k_x: float,
    tau_comp_i: float,
    p_idle: float,
    p_max: float,
    alpha: float,
) -> float:
    """
    Енергоспоживання, приписане завданню i на вузлі k (eq. 2.6):
        e_i(k) = p_k(rho_k(X)) * (u_i^cpu / r_k^cpu) / rho_k(X) * tau_i^comp(k)

    Множник (u_i^cpu/r_k^cpu) / rho_k(X) — частка завдання i в сукупному
    навантаженні вузла; формула коректно розподіляє повну потужність вузла
    між співрезидентними завданнями пропорційно до їхньої частки навантаження.

    rho_k_x має бути > 0 (у вузла є хоча б одне активне завдання — інакше
    приписувати енергію нема чому).
    """
    if rho_k_x <= 0:
        raise ValueError("rho_k(X) має бути > 0, щоб приписати енергію завданню")
    p_k = power_at_load(rho_k_x, p_idle, p_max, alpha)
    share = (u_cpu_i / r_k_cpu) / rho_k_x
    return p_k * share * tau_comp_i


def node_aggregate_load(u_cpu_list: list[float], r_k_cpu: float) -> float:
    """
    rho_k(X) = sum_j x_jk * u_j^cpu / r_k^cpu (формула 3.2 статті) —
    сукупне завантаження вузла усіма призначеними йому завданнями X.
    """
    return sum(u_cpu_list) / r_k_cpu
