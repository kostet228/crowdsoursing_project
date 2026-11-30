# Детекция бабочек

Grounding DINO, OWLv2 и Qwen3-VL предсказывают рамки на одних и тех же фотографиях. Модели сравниваются по precision, recall и F1 при IoU 0,5 и 0,75.

## Данные

Положите в `data/` манифест фотографий `team_images.jsonl` и эталонную разметку `golden_set_400.jsonl`. Для проверки ложных срабатываний добавьте `negative_images.jsonl` и `negative_gold.jsonl`.

## Запуск

Нужны `uv` и Slurm. `setup.sbatch` устанавливает зависимости и скачивает фото и веса моделей. `run.sbatch` запускает модели и считает метрики.

```sh
mkdir -p results
setup=$(sbatch --parsable setup.sbatch)
sbatch --dependency=afterok:"$setup" run.sbatch
```

## Результаты

- `results/leaderboard.csv` — метрики по моделям.
- `results/by_group.csv` — разбивка по размеру рамок и числу бабочек на кадре.
- `results/negatives.csv` — ложные срабатывания на кадрах без бабочек, если добавлен этот набор.
