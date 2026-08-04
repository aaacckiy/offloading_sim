"""
Побудова одного експериментального інстансу (Розділ 5.2 статті, таблиці
"Конфігурація тестового середовища" і "Клас вузла") з ПОВНОЮ seed-парністю:
один seed -> одна детермінована реалізація (топологія, вузли, завдання,
стан кешу kappa_i(k)) - обов'язкова умова для коректного парного критерію
Вілкоксона (Етап 5, крок 5.1 плану; сама вимога зафіксована в
tests/algo_fixtures.py ще на Етапі 1-2, тут вона застосована до РЕАЛЬНИХ
конфігурацій експерименту, а не тестових заглушок).

!!! ТРИ ВІДКРИТІ ПРОГАЛИНИ СПЕЦИФІКАЦІЇ (детально - у README, розділ
"Виявлені прогалини специфікації") !!!

Стаття (у наданому мені вигляді) НЕ задає числових значень для:
  1. Розподілу u_i^cpu, u_i^mem (вектор ресурсоємності завдання, Розділ 2.2) -
     є лише символьне означення, без діапазону значень;
  2. Пропускної здатності/доступності КАНАЛІВ ЗАГАЛЬНИХ ДАНИХ beta_uv, a_uv(t)
     між IoT-джерелами та edge/cloud-вузлами (Розділ 2.1) - вказано лише, що
     "канали edge-cloud стабільні на горизонті ΔT", а "IoT-edge можуть
     деградувати", без конкретних чисел. Задано ЛИШЕ beta_reg (канал до
     реєстру образів, окремий від каналу передачі даних завдання) з
     конкретними значеннями {10, 100} МБ/с для серії E1;
  3. r_k^disk (пропускна здатність локального диска вузла, компонент C_cold,
     Розділ 2.4) - таблиця "Клас вузла" містить лише r_cpu, r_mem, p_idle,
     p_max, БЕЗ r_disk.

Тому нижче ASSUMED_*/NODE_CLASSES.r_disk константи - це МОЇ явно позначені
припущення для заповнення цих прогалин, а НЕ значення з статті. Перед
проведенням реальних серій E1-E4 ці константи мають бути звірені з повним
текстом статті (якщо відповідні розділи існують поза наданим мені
фрагментом) або свідомо затверджені як частина методики експерименту.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from ..algorithms.common import NodeRuntimeProfile, SystemState, WorkloadItem
from ..delay_model import LinkParams, cv_c2_uniform
from ..resource_model import NodeResources, NodeState, TaskDemand
from ..topology import sample_uniform_tasks

# ---------------------------------------------------------------------------
# Таблиця "Клас вузла" (Розділ 5.2 статті) - значення ТОЧНО зі статті.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeClassSpec:
    r_cpu: float   # MIPS
    r_mem: float   # байт
    r_disk: float  # байт/с - ПРИПУЩЕННЯ 3, див. нижче (статті бракує цієї колонки в таблиці класів)
    p_idle: float  # Вт
    p_max: float   # Вт
    alpha: float


# ПРИПУЩЕННЯ 3: пропускна здатність локального диска r_k^disk (Розділ 2.4
# статті, компонент C_cold) НЕ входить у таблицю "Клас вузла" (лише r_cpu,
# r_mem, p_idle, p_max). Значення нижче - типові порядки величини для
# відповідного класу апаратного забезпечення (eMMC/SD для Lightweight,
# SATA SSD для Mid-range, NVMe для Server-grade), А НЕ зі статті.
#
# ЗНАЙДЕНО ПІД ЧАС ЕТАПУ 5: перша версія цього білдера помилково
# використовувала r_disk = r_cpu (тобто значення в MIPS підставлялось як
# байт/с) - для Lightweight це давало r_disk=2000 байт/с (!), тобто
# C_cold(i,k) для будь-якої холодної пари сягав ~200 000 секунд. Це робило
# НЕЗДІЙСНЕННИМИ практично всі холодні призначення й приховано ламало
# результати E1-E4 ще до першого реального прогону. Виявлено емпірично
# (смоук-тест конвеєра на конфігурації S), не тестом на рівні формули -
# нагадування, чому наскрізні прогони важливі навіть після юніт-тестів
# кожного модуля окремо.
NODE_CLASSES: Dict[str, NodeClassSpec] = {
    "lightweight": NodeClassSpec(
        r_cpu=2_000.0, r_mem=4e9, r_disk=100e6, p_idle=3.0, p_max=15.0, alpha=0.6
    ),
    "mid_range": NodeClassSpec(
        r_cpu=8_000.0, r_mem=16e9, r_disk=400e6, p_idle=40.0, p_max=120.0, alpha=0.7
    ),
    "server_grade": NodeClassSpec(
        r_cpu=20_000.0, r_mem=64e9, r_disk=1_500e6, p_idle=80.0, p_max=250.0, alpha=0.8
    ),
}

# ---------------------------------------------------------------------------
# Таблиця "Конфігурація тестового середовища" (Розділ 5.2 статті) - точно.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SizeSpec:
    n_edge: int
    n_cloud: int
    n_iot: int
    n_tasks: int


CONFIG_SIZES: Dict[str, SizeSpec] = {
    "S": SizeSpec(n_edge=5, n_cloud=1, n_iot=10, n_tasks=50),
    "M": SizeSpec(n_edge=10, n_cloud=2, n_iot=25, n_tasks=200),
    "L": SizeSpec(n_edge=20, n_cloud=2, n_iot=50, n_tasks=500),
}

# ---------------------------------------------------------------------------
# ПРИПУЩЕННЯ 1: розподіл ресурсоємності завдання (стаття цього не задає).
# u_cpu - невелика частка типової ємності НАЙСЛАБШОГО класу вузла
# (Lightweight, 2000 MIPS): верхня межа 300 MIPS = 15% ємності Lightweight,
# щоб навіть найслабший вузол міг вмістити кілька завдань одночасно, не
# впираючись у rho_max=0.85 вже на 1-2 завданнях (див. README, розділ
# "Виявлені прогалини специфікації" - перше калібрування, 100-1000 MIPS,
# виявилось патологічним: чергова затримка M/G/1 вибухає біля rho_max,
# тому навіть помірне перевантаження Lightweight-вузлів давало нереалістичні
# затримки в мільйони секунд для RR/MLG).
ASSUMED_U_CPU_RANGE_MIPS: Tuple[float, float] = (50.0, 300.0)
ASSUMED_U_MEM_RANGE_BYTES: Tuple[float, float] = (0.05e9, 0.4e9)

# ---------------------------------------------------------------------------
# ПРИПУЩЕННЯ 2: розподіл смуги пропускання каналів IoT<->edge/cloud
# (загальний канал передачі даних завдання, ВІДМІННИЙ від beta_reg).
#
# ЗНАЙДЕНО ПІД ЧАС РЕАЛЬНОГО ПРОГОНУ E1 (Крок 2, Етап 6): перша версія
# (1-20 Мбіт/с) була занижена на ~2 порядки відносно власних розподілів
# статті. d_in сягає 50 МБ (400 Мбіт), tau_req - лише до 5с: навіть на
# НАЙШВИДШОМУ каналі з діапазону (20 Мбіт/с) сама лише передача займала
# 20с - і це ще без урахування обчислення. Це робило ~10-15% завдань
# ФУНДАМЕНТАЛЬНО нездійсненними (жоден вузол, хоч би який швидкий, не
# встигав) ще до будь-якої оптимізації, через що pymoo не знаходив
# ЖОДНОГО розв'язку з CV=0 у 100% з 360 реальних прогонів NSGA-III/-CA
# серії E1. Перекалібровано до типового діапазону локальної
# WiFi/5G/edge-мережі.
# ---------------------------------------------------------------------------
ASSUMED_TASK_LINK_BANDWIDTH_MBPS: Tuple[float, float] = (50.0, 300.0)
ASSUMED_LINK_ALWAYS_AVAILABLE = True  # a_uv(t)=1 для E1-E4 (жоден з них не варіює доступність)

# ---------------------------------------------------------------------------
# Параметри завдань зі статті (Розділ 5.2) - точно.
# ---------------------------------------------------------------------------
D_IN_RANGE_BYTES = (1e6, 50e6)     # d_in ~ U(1,50) МБ
C_I_RANGE = (500.0, 5000.0)          # c_i ~ U(500,5000) MIPS
D_OUT_RANGE_BYTES = (0.1e6, 5e6)      # d_out ~ U(0.1,5) МБ
TAU_REQ_RANGE = (0.5, 5.0)              # tau_req ~ U(0.5,5) с
PHI_RANGE_BYTES = (200e6, 800e6)          # phi_i ~ U(200,800) МБ
T_INIT_RANGE = (0.5, 2.0)                  # t_k^init ~ U(0.5,2) с (ПЕР ВУЗОЛ)


@dataclass(frozen=True)
class ExperimentConfig:
    """Один інстанс = один рядок логу для однієї (алгоритм, seed) комбінації."""

    size: str          # "S" | "M" | "L"
    xi: float            # ξ - частка "прогрітих" (task,node) пар, {0.0,0.3,0.7}
    beta_reg_mbps: float   # МБ/с, глобально для ВСІХ вузлів (експериментальна змінна E1)
    seed: int
    rho_max: float = 0.85
    edge_lightweight_fraction: float = 0.5  # ПРИПУЩЕННЯ: частка Lightweight серед V_edge


@dataclass
class BuiltInstance:
    items: List[WorkloadItem]
    system: SystemState
    node_class_by_id: Dict[str, str]  # діагностика/логування - який клас отримав який вузол


def build_instance(config: ExperimentConfig) -> BuiltInstance:
    """
    Детермінована побудова інстансу з config.seed. Порядок генерації
    ФІКСОВАНИЙ (вузли -> посилання -> завдання -> кеш), тому той самий seed
    завжди відтворює той самий (G, T, kappa) незалежно від того, який
    алгоритм буде запущено на цьому інстансі надалі.
    """
    rng = np.random.default_rng(config.seed)
    size = CONFIG_SIZES[config.size]

    edge_ids = [f"edge-{i}" for i in range(size.n_edge)]
    cloud_ids = [f"cloud-{i}" for i in range(size.n_cloud)]
    iot_ids = [f"iot-{i}" for i in range(size.n_iot)]
    node_ids = edge_ids + cloud_ids

    # --- Класи вузлів: cloud завжди server_grade; edge - суміш lightweight/mid_range ---
    node_class_by_id: Dict[str, str] = {}
    for node_id in cloud_ids:
        node_class_by_id[node_id] = "server_grade"
    n_lightweight = round(config.edge_lightweight_fraction * size.n_edge)
    edge_classes = ["lightweight"] * n_lightweight + ["mid_range"] * (size.n_edge - n_lightweight)
    rng.shuffle(edge_classes)
    for node_id, cls in zip(edge_ids, edge_classes):
        node_class_by_id[node_id] = cls

    resources: Dict[str, NodeResources] = {}
    runtime: Dict[str, NodeRuntimeProfile] = {}
    states: Dict[str, NodeState] = {}
    beta_reg_bytes = 1e6 * config.beta_reg_mbps  # eq. статті: β[байт/с] = 10^6 * β[МБ/с]

    for node_id in node_ids:
        spec = NODE_CLASSES[node_class_by_id[node_id]]
        resources[node_id] = NodeResources(
            node_id=node_id, r_cpu=spec.r_cpu, r_mem=spec.r_mem,
            r_disk=spec.r_disk,
            p_idle=spec.p_idle, p_max=spec.p_max,
        )
        t_init = rng.uniform(*T_INIT_RANGE)
        runtime[node_id] = NodeRuntimeProfile(beta_reg=beta_reg_bytes, t_init=t_init, alpha=spec.alpha)
        states[node_id] = NodeState(resources[node_id])

    # --- Канали IoT <-> edge/cloud (ПРИПУЩЕННЯ 2 - див. модульний docstring) ---
    links_in: Dict[Tuple[str, str], LinkParams] = {}
    links_out: Dict[Tuple[str, str], LinkParams] = {}
    for source in iot_ids:
        for node_id in node_ids:
            beta_bits = 1e6 * rng.uniform(*ASSUMED_TASK_LINK_BANDWIDTH_MBPS) * 8  # Мбіт/с -> біт/с
            links_in[(source, node_id)] = LinkParams(beta=beta_bits, available=ASSUMED_LINK_ALWAYS_AVAILABLE)
            links_out[(node_id, source)] = LinkParams(beta=beta_bits, available=ASSUMED_LINK_ALWAYS_AVAILABLE)

    # --- Завдання (Розділ 5.2 статті, точні розподіли) ---
    tasks = sample_uniform_tasks(
        n_tasks=size.n_tasks, source_nodes=iot_ids,
        d_in_range=D_IN_RANGE_BYTES, c_range=C_I_RANGE, d_out_range=D_OUT_RANGE_BYTES,
        tau_req_range=TAU_REQ_RANGE, phi_range=PHI_RANGE_BYTES, seed=config.seed,
    )

    # --- Ресурсоємність завдань (ПРИПУЩЕННЯ 1) ---
    items: List[WorkloadItem] = []
    for task in tasks:
        u_cpu = rng.uniform(*ASSUMED_U_CPU_RANGE_MIPS)
        u_mem = rng.uniform(*ASSUMED_U_MEM_RANGE_BYTES)
        demand = TaskDemand(task_id=task.task_id, u_cpu=u_cpu, u_mem=u_mem)
        items.append(WorkloadItem(task=task, demand=demand))

    # --- Стан кешу kappa_i(k): Bernoulli(xi) незалежно для кожної пари (i,k) ---
    warm_registry: Dict[str, set] = {node_id: set() for node_id in node_ids}
    for node_id in node_ids:
        for item in items:
            if rng.random() < config.xi:
                warm_registry[node_id].add(item.task.task_id)

    mean_complexity = sum(C_I_RANGE) / 2
    cv_c2 = cv_c2_uniform(*C_I_RANGE)

    system = SystemState(
        node_ids=node_ids, resources=resources, runtime=runtime, states=states,
        links_in=links_in, links_out=links_out, warm_registry=warm_registry,
        mean_complexity=mean_complexity, cv_c2=cv_c2, rho_max=config.rho_max,
    )

    return BuiltInstance(items=items, system=system, node_class_by_id=node_class_by_id)
