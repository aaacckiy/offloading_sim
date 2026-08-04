# offloading_sim — симулятор обчислювального offloading edge/cloud

Верифікаційний симулятор багатокритеріальної моделі прийняття рішень про
обчислювальний offloading у гібридній хмарно-граничній (cloud-edge) системі
з урахуванням вартості холодного старту / міграції контейнерів. Пакет
реалізує 5 алгоритмів планування, конвеєр проведення експериментів (серії
E1–E4) та інструменти для оцінки бюджету часу перед реальним прогоном.

Це пілотний пакет (`pilot_benchmark_package`) для перевірки продуктивності
на конкретній машині перед запуском повних серій — див. [README_PILOT.md](README_PILOT.md)
для покрокової інструкції із запуску.

## Алгоритми

| Алгоритм      | Тип           | Враховує C_cold (холодний старт) |
|---------------|---------------|-----------------------------------|
| RR            | детермінований, циклічний | ні |
| MLG           | жадібний (min latency)    | ні |
| MLG-C         | жадібний (min latency)    | так |
| NSGA-III      | еволюційний (baseline)    | ні |
| NSGA-III-CA   | еволюційний, cache-aware  | так |

Усі 5 алгоритмів запускаються на **тому самому** інстансі (одному й тому ж
seed) для коректного парного порівняння (критерій Вілкоксона).

## Структура

```
offloading_sim/
  resource_model.py     ресурси/стан вузла, черга M/G/1
  delay_model.py         модель затримки (tau_total, C_cold)
  energy_model.py         модель енергоспоживання
  topology.py               генерація завдань/топології
  algorithms/
    common.py                спільна інфраструктура (believed vs real затримка)
    round_robin.py             RR
    greedy_latency.py           MLG / MLG-C
  moea/
    problem.py                 pymoo-обгортка + "стандартний" NSGA-III
    nsga3_ca.py                  cache-aware NSGA-III (NSGA-III-CA)
    objectives.py                  F1 (затримка), F2 (енергія), F3 (дисбаланс), CV
    mutation.py, sampling.py, repair.py   cache-aware оператори
  experiment/
    instance.py               побудова детермінованого інстансу з seed
    runner.py                   оркестрація прогону всіх 5 алгоритмів
    metrics.py                    Hypervolume (M3), вибір репрезентативного розв'язку
    logging.py                     запис RunRecord у CSV
    parallel.py                     паралельний запуск по seed (multiprocessing)
    budget.py                        оцінка часу до реального прогону

pilot_benchmark.py         вимірює реальний час 1 покоління на S/M/L, екстраполює до Gmax=500
run_series_parallel.py     швидка самоперевірка прискорення від паралелізації по seed
run_experiment_series.py   реальні серії E1 → E3 → E2 (E4 вбудовано в E2)
```

## Встановлення

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Потрібен Python 3.9+.

## Запуск

1. **Пілотний прогін** — оцінити реальний час одного покоління NSGA-III/-CA
   на вашому обладнанні й екстраполювати до Gmax=500:
   ```bash
   python3 pilot_benchmark.py
   ```
2. **Перевірка пришвидшення від паралелізації** — переконатись, що
   розподіл по seed'ах на ядра дає реальний виграш (`QUICK_CHECK=True`
   всередині файлу):
   ```bash
   python3 run_series_parallel.py
   ```
3. **Реальні серії E1 → E3 → E2** (E4 вбудовано в E2) — відредагувати
   `SERIES = "E1"` на початку `run_experiment_series.py`, потім:
   ```bash
   python3 run_experiment_series.py
   ```

Детальніша інструкція, очікуваний час та поради щодо переривання/
відновлення прогону — у [README_PILOT.md](README_PILOT.md).

## Результати

Кожна комбінація параметрів дописується в окремий CSV
(`{SERIES}_combo{N}_log.csv`), один рядок на (seed, алгоритм). Запис
відбувається одразу по завершенню кожного seed (`experiment/logging.py`),
тому переривання прогону не втрачає вже готові дані. Файли `E1_combo*`,
`E2_combo*`, `E3_combo*` у корені репозиторію — фактичні результати вже
проведених прогонів серій.

## Відомі припущення / прогалини специфікації
