#!/usr/bin/env python3
"""Один прогін стенду: одна комбінація (image, node_class, beta_mbps, kappa).

Використання для ручної перевірки одного прогону:
    python3 run_trial.py --image img_a --size-mb 300 --node-class lightweight \
        --beta-mbps 10 --kappa 0 --run-id manual_test_1 --rep 0 --seed 1

Для каталогу R1 (images/generate_dockerfiles.py) --image приймає
img100/img300/img500/img700/img1000 замість img_a/img_b.

Основне використання — імпорт run_trial() з pilot_driver.py (R0) або
r1_driver.py (R1).
"""
import argparse
import sys
import time
import uuid

import common


# pod_timeout_s=300с (було 180с для R0): найгірший випадок R1 -- img1000
# на lightweight (1 CPU) при β=10 МБ/с: x=1000/10=100с (transfer) +
# y≈1000/26≈38с (unpack, оцінка r_unpack з R0, п. 14.2) ≈ 140с лише на
# pull, плюс запас на планування/конкуренцію ресурсів VM.
def run_trial(image_id: str, nominal_size_mb: int, node_class: str, beta_mbps,
              kappa: int, run_id: str, repetition: int, seed: int,
              sleep_seconds: int = 3,
              pod_timeout_s: float = 300.0) -> common.TrialResult:
    # Префікс "tb-" (не "r0-") -- ця функція спільна для r0/pilot_driver.py
    # і r1_driver.py; ім'я поду ніде не потрапляє в CSV (лише run_id), тож
    # зміна безпечна й не впливає на вже зібрані дані R0.
    pod_name = f"tb-{run_id}".replace("_", "-").lower()[:63]

    # κ=0 (холодний): УНІКАЛЬНИЙ тег на кожен прогін -- вузол гарантовано
    # (за побудовою, а не завдяки очікуванню видалення) не бачив цей
    # digest раніше. κ=1 (теплий): завжди статичний тег "1", опублікований
    # один раз через scripts/02_build_push_images.sh.
    tag = run_id if kappa == 0 else "1"

    result = common.TrialResult(
        run_id=run_id, image_id=image_id, nominal_size_mb=nominal_size_mb,
        node_class=node_class, beta_mbps=beta_mbps, kappa=kappa,
        repetition=repetition, seed=seed, pod_phase="UNKNOWN",
    )

    try:
        if kappa == 0:
            # Збірка+push свіжого вмісту напряму через DIRECT_REGISTRY_HOST
            # (в обхід toxiproxy) -- НЕ під вимірюваним β_reg.
            common.build_and_push_fresh(image_id, tag)
        else:
            common.reset_cache_warm(node_class, image_id, tag)

        common.set_bandwidth_mbps(beta_mbps)

        manifest = common.build_pod_manifest(pod_name, image_id, tag, node_class, sleep_seconds)
        common.kubectl_apply(manifest)

        pod = common.wait_pod_terminal(pod_name, timeout=pod_timeout_s)
        result.pod_phase = pod.get("status", {}).get("phase", "UNKNOWN")

        events = common.get_pod_events(pod_name)
        result.raw_events = events
        for ev in events:
            reason = ev.get("reason")
            ts = ev.get("lastTimestamp") or ev.get("eventTime")
            if reason == "Scheduled":
                result.t_scheduled = ts
            elif reason == "Pulling":
                result.t_pulling = ts
            elif reason == "Pulled":
                result.t_pulled = ts
                result.pull_duration_reported_s = common.parse_pulled_duration_s(ev.get("message", ""))
            elif reason == "Started":
                result.t_started = ts

        if result.pull_duration_reported_s is None and kappa == 0:
            result.error = (result.error or "") + "; не вдалося розпарсити тривалість pull з events"

    except common.HarnessError as e:
        result.error = str(e)
    finally:
        common.kubectl_delete_pod(pod_name, wait=False)
        if kappa == 0:
            # Best-effort гігієна диска вузла -- НЕ блокує й не впливає на
            # коректність (кожен прогін має власний унікальний тег).
            common.cleanup_node_image_best_effort(node_class, image_id, tag)

    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--size-mb", type=int, required=True)
    p.add_argument("--node-class", required=True, choices=list(common.NODE_CLASS_TO_CONTAINER))
    p.add_argument("--beta-mbps", type=float, default=None)
    p.add_argument("--kappa", type=int, required=True, choices=[0, 1])
    p.add_argument("--run-id", default=None)
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_id = args.run_id or f"manual-{uuid.uuid4().hex[:8]}"
    t0 = time.monotonic()
    result = run_trial(
        image_id=args.image, nominal_size_mb=args.size_mb, node_class=args.node_class,
        beta_mbps=args.beta_mbps, kappa=args.kappa, run_id=run_id,
        repetition=args.rep, seed=args.seed,
    )
    elapsed = time.monotonic() - t0
    print(f"wall-clock: {elapsed:.2f}s")
    for k, v in result.as_row().items():
        print(f"  {k}: {v}")
    if result.error:
        sys.exit(1)


if __name__ == "__main__":
    main()
