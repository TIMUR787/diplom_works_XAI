# VKR: XAI в аплифт-моделях (Criteo Uplift v2.1)

Код воспроизведения эксперимента для бакалаврской ВКР МФТИ:  
**«Объяснительный искусственный интеллект (XAI) в аплифт-моделях»**.

## Содержимое

- `run_experiment.py` — полный пайплайн: M1/M2/M3, метрики Qini/AUUC, TreeSHAP, LIME, PD, децили
- `uplift_xai_experiment.ipynb` — ноутбук с тем же экспериментом
- `data/criteo_sample_150k.csv` — стратифицированная выборка (N=149768)
- `results/` — JSON и CSV с численными результатами
- `*.png` — рисунки для диплома и презентации

## Установка

```bash
pip install -r requirements.txt
```

## Запуск

```bash
python run_experiment.py
```

Скрипт использует кэшированную выборку в `data/`. Рисунки сохраняются в `figures/` и дублируются в корень репозитория.

## Модели

| ID | Модель | XAI |
|----|--------|-----|
| M1 | T-Learner (XGBoost) | TreeSHAP, LIME, PD |
| M2 | Class transformation | TreeSHAP |
| M3 | Uplift-дерево | правила листьев |
| — | Response baseline | TreeSHAP (контроль) |

## Источник данных

Полный датасет: [Criteo Uplift v2.1](https://www.kaggle.com/competitions/criteo-uplift-v2-1).  
В репозитории — только сэмпл для воспроизведения.
