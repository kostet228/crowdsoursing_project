import argparse
import json
from pathlib import Path

from data_sources import index_rows, read_rows, write_json
from evaluate import export_csv, per_image, summarize, validate_boxes

RESULTS = Path("results/qwen_prompt_search")
BENCHMARK = RESULTS / "benchmark"
CONFIGS = Path("configs/qwen_prompts.json")
GOLD = {
    "team": Path("data/golden_set_400.jsonl"),
    "negative": Path("data/negative_gold.jsonl"),
}


def measure(gold, pred, raw):
    if pred.keys() != gold.keys() or raw.keys() != gold.keys():
        raise ValueError("Predictions do not cover the full reference dataset")
    return summarize(list(per_image(gold, pred, raw)))


def table_row(name, results):
    main, negative = results["team"], results["negative"]
    half = main["0.5"]
    return {
        "prompt": name,
        "team_images": main["photos"],
        "team_f1_iou50": half["f1"],
        "team_f1_iou75": main["0.75"]["f1"],
        "team_precision_iou50": half["precision"],
        "team_recall_iou50": half["recall"],
        "team_tp": half["tp"],
        "team_fp": half["fp"],
        "team_fn": half["fn"],
        "reserve_images": negative["photos"],
        "reserve_frames_with_fp": negative["negatives_with_fp"],
        "reserve_fp_boxes": negative["negative_fp_boxes"],
        "errors": main["processing_errors"] + negative["processing_errors"],
        "seconds": main["seconds"] + negative["seconds"],
    }


def compare(partial=False):
    configs = json.loads(CONFIGS.read_text())
    references = {name: validate_boxes(read_rows(path), references=True) for name, path in GOLD.items()}
    baseline_config = json.loads(Path("results/selected_config.json").read_text())["config"]
    baseline = {}
    for subset, gold in references.items():
        path = Path("results") / subset
        pred = validate_boxes(read_rows(path / "qwen.jsonl"))
        raw = index_rows(read_rows(path / "qwen" / "raw.jsonl"))
        baseline[subset] = measure(gold, pred, raw)

    rows = [table_row("qwen", baseline)]
    for name, config in configs.items():
        if {key for key in baseline_config if baseline_config[key] != config[key]} != {"prompt"}:
            raise ValueError(f"{name} differs from the baseline in more than the prompt")
        predictions = BENCHMARK / f"{name}.jsonl"
        if partial and not predictions.exists():
            continue
        predicted = validate_boxes(read_rows(predictions))
        raw = index_rows(read_rows(BENCHMARK / name / "raw.jsonl"))
        if set(predicted) != set(raw) or set(raw) != set().union(*references.values()):
            raise ValueError(f"{name} does not cover all 430 benchmark IDs")
        metrics = {
            k: measure(gold, {i: predicted[i] for i in gold}, {i: raw[i] for i in gold})
            for k, gold in references.items()
        }
        rows.append(table_row(name, metrics))

    ranked = sorted(rows, key=lambda row: (
        -row["team_f1_iou50"], row["reserve_frames_with_fp"], row["reserve_fp_boxes"],
        row["errors"], -row["team_f1_iou75"], row["seconds"],
    ))
    for row in ranked:
        print(
            f"{row['prompt']:24s} F1@0.50={row['team_f1_iou50']:.6f} "
            f"TP/FP/FN={row['team_tp']}/{row['team_fp']}/{row['team_fn']} "
            f"reserve={row['reserve_frames_with_fp']}/{row['reserve_images']} "
            f"errors={row['errors']} time={row['seconds']:.1f}s",
            flush=True,
        )
    if partial:
        return
    best = ranked[0]
    name = best["prompt"]
    export_csv(RESULTS / "prompt_leaderboard.csv", ranked)
    write_json(RESULTS / "selection.json", {
        "winner": name,
        "config": baseline_config if name == "qwen" else configs[name],
        "metrics": best,
        "new_prompts_tested": len(configs),
        "criterion": "team F1@IoU 0.50; reserve false alarms break ties",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    compare(parser.parse_args().partial)
