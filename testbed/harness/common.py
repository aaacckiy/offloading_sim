"""
Спільні утиліти для harness пілоту R0 (art2_experiment_design.md, розд. 5-7).

Лише стандартна бібліотека Python 3 — щоб harness запускався без pip install
усередині свіжої Linux-VM. kubectl/docker/crictl викликаються як зовнішні
процеси.
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Optional

TOXIPROXY_API = "http://localhost:8474"
NODE_REGISTRY_HOST = "toxiproxy:5050"  # ім'я, яке бачать containerd/crictl ВСЕРЕДИНІ вузлів
CLUSTER = "edgecloud"

# Прямий (нетроттлений) порт registry з хоста -- В ОБХІД toxiproxy. Потрібен,
# щоб build+push щойно згенерованого вмісту холодного прогону (нижче) не
# потрапляв під вимірюваний β_reg. Вузли кластера цей порт НЕ бачать і НЕ
# використовують -- пул усередині кластера й надалі йде лише через
# NODE_REGISTRY_HOST (toxiproxy:5050, registries.yaml).
DIRECT_REGISTRY_HOST = "localhost:5001"
REGISTRY_CONTAINER = "registry"
REGISTRY_VOLUME = "registry-data"
REGISTRY_NETWORK = f"k3d-{CLUSTER}"

KIT_ROOT = pathlib.Path(__file__).resolve().parent.parent  # .../testbed (offloading_sim repo)
IMAGES_DIR = KIT_ROOT / "images"

NODE_CLASS_TO_CONTAINER = {
    "lightweight": f"k3d-{CLUSTER}-agent-0",
    "midrange": f"k3d-{CLUSTER}-agent-1",
}
NODE_CLASS_TO_K8S_NODE = {
    "lightweight": f"k3d-{CLUSTER}-agent-0",
    "midrange": f"k3d-{CLUSTER}-agent-1",
}


class HarnessError(RuntimeError):
    pass


class _TimedOutResult:
    """Синтетичний "неуспіх" для subprocess.TimeoutExpired при check=False —
    щоб викликач (поллінг-цикл) просто спробував ще раз, як при ненульовому
    коду виходу, а не отримав необроблений виняток, що валить весь процес."""
    returncode = -1
    stdout = ""

    def __init__(self, timeout):
        self.stderr = f"TimeoutExpired after {timeout}s"


def run(cmd: list[str], timeout: Optional[float] = None, check: bool = True, input_str: Optional[str] = None):
    """Обгортка subprocess.run з однорідною обробкою помилок І таймаутів.

    subprocess.run(timeout=...) кидає TimeoutExpired, яке check=False НЕ
    перехоплює (це інший тип винятку, не ненульовий returncode) — тому його
    тут ловимо явно, інакше одна повільна відповідь kubectl/crictl валить
    увесь pilot_driver.py (саме так сталось на реальному прогоні).
    """
    try:
        proc = subprocess.run(
            cmd,
            input=input_str,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        if check:
            raise HarnessError(f"Команда {' '.join(cmd)} не відповіла за {timeout}с (timeout)") from e
        return _TimedOutResult(timeout)

    if check and proc.returncode != 0:
        raise HarnessError(
            f"Команда {' '.join(cmd)} завершилась з кодом {proc.returncode}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return proc


# ---------------------------------------------------------------------------
# toxiproxy (β_reg)
# ---------------------------------------------------------------------------

def set_bandwidth_mbps(mbps: Optional[float]) -> None:
    """Встановлює β_reg. mbps=None знімає обмеження (необмежений канал)."""
    toxic_url = f"{TOXIPROXY_API}/proxies/registry/toxics/bw_limit"
    req = urllib.request.Request(toxic_url, method="DELETE")
    try:
        urllib.request.urlopen(req, timeout=5)
    except urllib.error.HTTPError:
        pass  # toxic не існував — нормально

    if mbps is None:
        return

    rate_kbps = int(mbps * 1000)  # десяткові МБ/с -> КБ/с, узгоджено з формулою статті 1
    payload = json.dumps({
        "name": "bw_limit",
        "type": "bandwidth",
        "stream": "downstream",
        "attributes": {"rate": rate_kbps},
    }).encode()
    req = urllib.request.Request(
        f"{TOXIPROXY_API}/proxies/registry/toxics",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=5)


# ---------------------------------------------------------------------------
# Кеш образів на вузлах (κ)
# ---------------------------------------------------------------------------

def image_ref(image_id: str, tag: str = "1") -> str:
    return f"{NODE_REGISTRY_HOST}/{image_id}:{tag}"


def reset_cache_warm(node_class: str, image_id: str, tag: str = "1") -> None:
    """κ=1: попередньо прогріти кеш статичним образом (img_a:1 / img_b:1,
    опублікованим один раз через scripts/02_build_push_images.sh)."""
    container = NODE_CLASS_TO_CONTAINER[node_class]
    run(["docker", "exec", container, "crictl", "pull", image_ref(image_id, tag)], timeout=120)


# ---------------------------------------------------------------------------
# Унікальний вміст на кожен холодний прогін (фікс race condition кешу)
# ---------------------------------------------------------------------------
#
# ІСТОРІЯ ПРОБЛЕМИ (пілот R0, перші два реальні прогони): попередній підхід
# викликав `crictl rmi` на статичному img_a:1/img_b:1 і ЧЕКАВ підтвердження
# видалення перед вимірюваним pull. Виявилось, що:
#   1. `crictl rmi` інколи повертає "context deadline exceeded", хоча
#      видалення фактично завершується асинхронно за кілька секунд
#      (внутрішній gRPC-таймаут crictl коротший за реальний час на
#      CPU-обмеженому вузлі) -- виправлено першим фіксом (поллінг-цикл
#      замість одноразової перевірки).
#   2. Навіть після цього лишались одиничні аномально швидкі "холодні"
#      прогони (рядки 3,4,8,17,25,34,37 другого прогону): найімовірніша
#      причина -- видалення image-метаданих (що бачить `crictl images`) і
#      фактична прибирання content-блобів у containerd НЕ жорстко зв'язані
#      за часом, тож поллінг САМЕ `crictl images` є недостатнім індикатором
#      реального стану content store в усіх випадках.
#
# РІШЕННЯ: замість очікування коректного видалення СТАРОГО вмісту, кожен
# холодний прогін отримує ЗАВЖДИ НОВИЙ, щойно згенерований образ
# (`docker build --no-cache`, унікальний тег = run_id). Вузол за
# побудовою НЕ МІГ бачити цей конкретний tag/digest раніше -- "холодність"
# гарантована самою конструкцією експерименту, а не крихким очікуванням
# асинхронного видалення. Весь описаний вище race condition стає
# нерелевантним.

def _sanitize_tag(tag: str) -> str:
    """Docker tag: [a-zA-Z0-9_][a-zA-Z0-9._-]{0,127}. run_id зазвичай уже
    відповідає цьому (лише буква/цифра/_/-), але про всяк випадок
    підміняємо недопустимі символи й обрізаємо довжину."""
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", tag)
    if not re.match(r"[a-zA-Z0-9_]", safe[:1] or "_"):
        safe = f"t{safe}"
    return safe[:128]


def _free_disk_gib(path: str = "/") -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def periodic_disk_cleanup() -> None:
    """Планове прибирання диска ХОСТА (не плутати з cleanup_node_image_best_effort,
    що прибирає ВУЗЛИ k3d): перестворення registry + очищення buildkit
    build-кешу. Викликається pilot_driver.py раз на N холодних прогонів, а
    також ensure_disk_headroom нижче як позапланова страховка."""
    wipe_registry()
    run(["docker", "builder", "prune", "-af"], timeout=60, check=False)


def ensure_disk_headroom(min_free_gib: float = 10.0) -> None:
    """Запобіжник проти повторення реальної аварії пілоту R0: прогін
    впав усередині `docker build` на кроці "exporting to image" з
    `no space left on device`. Викликається ПЕРЕД КОЖНИМ build_and_push_fresh
    -- планового wipe_registry() у pilot_driver.py/r1_driver.py (раз на N
    прогонів) може бути не досить, якщо диск заповнюється швидше, ніж
    очікувалось. Поріг піднято з 6 до 10 ГБ для R1 (до 1000МБ образів,
    build-кеш + контекст + фінальний шар можуть транзитно займати помітно
    більше за сам номінальний розмір образу)."""
    if _free_disk_gib() >= min_free_gib:
        return
    periodic_disk_cleanup()
    free = _free_disk_gib()
    if free < min_free_gib:
        raise HarnessError(
            f"Недостатньо диска навіть після periodic_disk_cleanup: "
            f"{free:.1f}ГБ вільно, потрібно щонайменше {min_free_gib:.1f}ГБ. "
            f"Перевірте `df -h` на хості VM вручну -- можливо, причина не в "
            f"registry/build-кеші (напр. застарілі k3d/docker образи)."
        )


def build_and_push_fresh(image_id: str, tag: str, timeout: float = 480.0,
                          settle_seconds: float = 2.0) -> None:
    """Збирає образ `image_id` із гарантовано новими випадковими байтами
    (--no-cache форсує повторне виконання RUN dd ... /dev/urandom незалежно
    від шарів Docker-кешу з попередніх прогонів) і пушить його під
    унікальним тегом напряму в registry через DIRECT_REGISTRY_HOST --
    В ОБХІД toxiproxy, щоб сама підготовка не вимірювалась як частина β_reg.

    КРИТИЧНО (знайдено на реальному пілоті R0, прогін #50): `docker build
    -t ref` залишає ЛОКАЛЬНИЙ тегований образ у Docker-даємоні ХОСТА VM.
    Оскільки тег на кожен холодний прогін унікальний, Docker НІКОЛИ сам не
    прибере цей образ сміттям (він завжди "використовується" своїм власним
    тегом) -- він монотонно накопичувався на диску ХОСТА, ОКРЕМО від тому
    registry-data (який чистить wipe_registry), і саме це забило диск, а
    НЕ зростання самого registry. Тому тут -- ОБОВ'ЯЗКОВЕ `docker rmi`
    локального тегу одразу після push, у finally (прибрати навіть якщо
    push впав).

    `sync` + короткий settle-sleep після push -- щоб відкладений
    write-back диска від самого build+push (dd ~300-700МБ + експорт шару +
    push) встиг розвантажитись ДО початку вимірюваного pull, а не
    "перетікав" у вимірювану тривалість (на реальному пілоті перші
    холодні прогони показали pull у 3-4.5 рази довший за очікуваний з
    β_reg -- імовірна причина саме в цьому, а не лише у вичерпанні диска).

    ДРУГЕ КРИТИЧНЕ ДЖЕРЕЛО РОСТУ ДИСКА (знайдено ПІСЛЯ фіксу `docker
    rmi` вище, на контрольному прогоні): `docker rmi` прибирає лише
    "Images" у `docker system df`, але buildkit окремо веде ВЛАСНИЙ
    build-кеш ("Build Cache"), адресований за вмістом. Оскільки кожен
    build дає ЗАВЖДИ новий дайджест (рандомний вміст), жоден build-кеш
    НІКОЛИ повторно не використовується -- він просто монотонно
    накопичується (на реальному прогоні: +1.47ГБ build-кешу за ОДИН
    прогін img_b, при тому що "Images" зовсім НЕ зросли). Тому -- ще
    одне обов'язкове прибирання в тому ж finally, КОЖЕН холодний прогін
    (не лише раз на N у pilot_driver.py, бо N=10 холодних прогонів ×
    ~1.5ГБ build-кешу -- це вже ~15ГБ, непотрібний ризик).
    """
    ensure_disk_headroom()
    tag = _sanitize_tag(tag)
    dockerfile = IMAGES_DIR / f"Dockerfile.{image_id}"
    if not dockerfile.exists():
        raise HarnessError(f"Не знайдено {dockerfile}")
    ref = f"{DIRECT_REGISTRY_HOST}/{image_id}:{tag}"
    run(["docker", "build", "--no-cache", "-f", str(dockerfile), "-t", ref, str(IMAGES_DIR)], timeout=timeout)
    try:
        run(["docker", "push", ref], timeout=timeout)
    finally:
        run(["docker", "rmi", "-f", ref], timeout=30, check=False)
        run(["docker", "builder", "prune", "-af"], timeout=60, check=False)
    run(["sync"], timeout=30, check=False)
    time.sleep(settle_seconds)


def cleanup_node_image_best_effort(node_class: str, image_id: str, tag: str) -> None:
    """Прибирання диска вузла, НЕ блокуюче й без перевірки результату.

    Безпечно саме тому, що кожен холодний прогін має власний унікальний
    тег: коректність НАСТУПНОГО прогону жодним чином не залежить від того,
    встигло це видалення завершитись чи ні (на відміну від старого підходу
    зі статичним тегом, де це й було джерелом race condition). Викликається
    лише для гігієни диска вузла протягом довгого пілоту (без цього кожен
    вузол накопичив би ~20ГБ унікальних шарів за 40 холодних прогонів)."""
    container = NODE_CLASS_TO_CONTAINER[node_class]
    ref = image_ref(image_id, _sanitize_tag(tag))
    run(["docker", "exec", container, "crictl", "rmi", ref], timeout=10, check=False)


def wipe_registry(settle_seconds: float = 3.0) -> None:
    """Повне знесення й перестворення контейнера+тому registry.

    Потрібне з тієї ж причини, що й cleanup_node_image_best_effort вище:
    унікальний вміст на кожен холодний прогін інакше монотонно накопичує
    диск registry (до ~40ГБ за всі 80 холодних прогонів R0, а на R1 з
    більшим R -- значно більше). Видалення тегу через HTTP DELETE API
    розв'язало б це "правильніше", але вимагає REGISTRY_STORAGE_DELETE_ENABLED
    і `registry garbage-collect` з непевною поведінкою між версіями образу
    registry:2 -- тут обрано грубіший, але повністю детермінований спосіб:
    повне перестворення контейнера під тим самим іменем/мережею (toxiproxy
    резолвить "registry" за іменем контейнера -- переналаштування токсі
    не потрібне).

    ВАЖЛИВО: це знищує й статичні img_a:1/img_b:1, потрібні для "теплих"
    (κ=1) прогонів -- тому pilot_driver.py виконує ВСІ теплі прогони ПЕРЕД
    холодними (а отже, перед першим wipe_registry)."""
    run(["docker", "rm", "-f", REGISTRY_CONTAINER], timeout=30, check=False)
    run(["docker", "volume", "rm", REGISTRY_VOLUME], timeout=30, check=False)
    run(["docker", "volume", "create", REGISTRY_VOLUME], timeout=15)
    run([
        "docker", "run", "-d", "--name", REGISTRY_CONTAINER,
        "--network", REGISTRY_NETWORK,
        "--restart", "unless-stopped",
        "-v", f"{REGISTRY_VOLUME}:/var/lib/registry",
        "-p", "5001:5000",
        "registry:2",
    ], timeout=30)
    time.sleep(settle_seconds)  # дати контейнеру піднятись перед першим push


# ---------------------------------------------------------------------------
# Pod lifecycle
# ---------------------------------------------------------------------------

def build_pod_manifest(pod_name: str, image_id: str, tag: str, node_class: str, sleep_seconds: int = 3) -> dict:
    node_name = NODE_CLASS_TO_K8S_NODE[node_class]
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": pod_name, "labels": {"testbed": "r0-pilot"}},
        "spec": {
            "restartPolicy": "Never",
            "nodeName": node_name,
            # imagePullPolicy=Always — інакше kubelet може мовчки пропустити
            # pull, якщо йому здається, що образ "свіжий", навіть після
            # нашого crictl rmi в межах того самого тегу.
            "containers": [{
                "name": "payload",
                "image": image_ref(image_id, tag),
                "imagePullPolicy": "Always",
                "command": ["sh", "-c",
                            f"echo __START__ $(date -u +%s.%N); sleep {sleep_seconds}; echo __DONE__ $(date -u +%s.%N)"],
                "resources": {
                    "requests": {"cpu": "250m", "memory": "128Mi"},
                    "limits": {"cpu": "500m", "memory": "256Mi"},
                },
            }],
        },
    }


def kubectl_apply(manifest: dict) -> None:
    run(["kubectl", "apply", "-f", "-"], input_str=json.dumps(manifest), timeout=30)


def kubectl_delete_pod(pod_name: str, wait: bool = False) -> None:
    args = ["kubectl", "delete", "pod", pod_name, "--ignore-not-found"]
    if not wait:
        args += ["--wait=false"]
    run(args, timeout=30, check=False)


def wait_pod_terminal(pod_name: str, timeout: float = 120.0, poll_interval: float = 0.5) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        proc = run(["kubectl", "get", "pod", pod_name, "-o", "json"], timeout=15, check=False)
        if proc.returncode == 0:
            pod = json.loads(proc.stdout)
            phase = pod.get("status", {}).get("phase")
            if phase in ("Succeeded", "Failed"):
                return pod
        time.sleep(poll_interval)
    raise HarnessError(f"Таймаут очікування термінального стану pod {pod_name}")


def get_pod_events(pod_name: str) -> list[dict]:
    proc = run(
        ["kubectl", "get", "events",
         "--field-selector", f"involvedObject.name={pod_name}",
         "-o", "json"],
        timeout=15,
    )
    data = json.loads(proc.stdout)
    events = data.get("items", [])
    events.sort(key=lambda e: e.get("lastTimestamp") or e.get("eventTime") or "")
    return events


# Go time.Duration.String() НЕ завжди дає чисті секунди: для >=1 хв формат
# "1m59.123s" (і "1h2m3.4s" для годин), для <1с — "500ms"/"123µs"/"45ns".
# Тому один "компонент" тривалості — це число + одна з цих одиниць, а вся
# тривалість — послідовність компонентів без пробілів.
_DURATION_UNIT = r"(?:ms|µs|us|ns|h|m|s)"  # довші одиниці ПЕРЕД короткими (m проти ms)
_DURATION_TOKEN = rf"[0-9]+(?:\.[0-9]+)?{_DURATION_UNIT}"
_DURATION_GROUP = rf"(?:{_DURATION_TOKEN})+"

_PULL_DURATION_RE = re.compile(rf"in ({_DURATION_GROUP}) \(({_DURATION_GROUP}) including waiting\)")
_PULL_DURATION_RE_SIMPLE = re.compile(rf"in ({_DURATION_GROUP})")

_DURATION_COMPONENT_RE = re.compile(rf"([0-9]+(?:\.[0-9]+)?)({_DURATION_UNIT})")
_UNIT_TO_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9}


def _parse_go_duration(duration_str: str) -> Optional[float]:
    """Парсить рядок у стилі Go time.Duration.String(), напр. '1m59.123s',
    '42.389s', '500ms', '2h3m4s'. Повертає секунди (float) або None."""
    total = 0.0
    matched = False
    for value, unit in _DURATION_COMPONENT_RE.findall(duration_str):
        total += float(value) * _UNIT_TO_SECONDS[unit]
        matched = True
    return total if matched else None


def parse_pulled_duration_s(message: str) -> Optional[float]:
    """Парсить kubelet-повідомлення "Successfully pulled image ... in Xs (Ys including waiting)".

    Повертає Y (включно з очікуванням у черзі на pull), якщо є, інакше X,
    інакше None якщо формат повідомлення не збігся (перевірити версію k3s —
    формат повідомлення змінювався між версіями kubelet).
    """
    m = _PULL_DURATION_RE.search(message)
    if m:
        return _parse_go_duration(m.group(2))
    m = _PULL_DURATION_RE_SIMPLE.search(message)
    if m:
        return _parse_go_duration(m.group(1))
    return None


@dataclass
class TrialResult:
    run_id: str
    image_id: str
    nominal_size_mb: int
    node_class: str
    beta_mbps: Optional[float]
    kappa: int  # 0 = cold, 1 = warm
    repetition: int
    seed: int
    pod_phase: str
    t_scheduled: Optional[str] = None
    t_pulling: Optional[str] = None
    t_pulled: Optional[str] = None
    t_started: Optional[str] = None
    pull_duration_reported_s: Optional[float] = None
    error: Optional[str] = None
    raw_events: list = field(default_factory=list)

    def as_row(self) -> dict:
        d = self.__dict__.copy()
        d.pop("raw_events")
        return d


CSV_FIELDS = [
    "run_id", "image_id", "nominal_size_mb", "node_class", "beta_mbps", "kappa",
    "repetition", "seed", "pod_phase", "t_scheduled", "t_pulling", "t_pulled",
    "t_started", "pull_duration_reported_s", "error",
]
