import argparse
import json
from pathlib import Path

from data_sources import index_rows, read_rows, write_json, write_jsonl
from evaluate import export_csv, per_image, summarize, validate_boxes
from models import OutputError, parse_qwen

RESULTS = Path("results/qwen_prompt_search")
BENCHMARK = RESULTS / "benchmark"
CONFIGS = Path("configs/qwen_variants.json")
PRESENCE_ROOT = Path("results/contest/prompt_validation")
PRESENCE_CONFIG = Path("configs/qwen_presence.json")
PRESENCE_MODEL = "qwen_presence_prompt"
GATE = "qwen_presence_gate"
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
    mixed_denominator = 2 * half["tp"] + half["fp"] + half["fn"] + negative["negative_fp_boxes"]
    return {
        "config": name,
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
        "combined_f1_iou50": 2 * half["tp"] / mixed_denominator if mixed_denominator else 0.0,
        "errors": main["processing_errors"] + negative["processing_errors"],
        "seconds": main["seconds"] + negative["seconds"],
    }


def apply_presence_gate(detector, verifier):
    if detector.keys() != verifier.keys():
        raise ValueError("The verifier must cover exactly the detector photo IDs")
    return {
        key: {
            **pred,
            "boxes": (
                []
                if pred["error"] is None and verifier[key]["error"] is None and verifier[key]["boxes"] == []
                else pred["boxes"]
            ),
        }
        for key, pred in detector.items()
    }


def replay_presence(rows, token_limit):
    verifier = {}
    for key, row in rows.items():
        payload = row["raw"] or {}
        at_limit = payload.get("new_tokens") == token_limit or "truncated array" in (row["error"] or "")
        try:
            boxes = parse_qwen(payload["text"], at_token_limit=at_limit)
            verifier[key] = {"boxes": boxes, "error": None}
        except (KeyError, OutputError):
            verifier[key] = {"boxes": None, "error": row["error"] or "Unparseable verifier output"}
    return verifier


def compare(partial=False):
    configs = json.loads(CONFIGS.read_text())
    references = {name: validate_boxes(read_rows(path), references=True) for name, path in GOLD.items()}
    baseline_config = json.loads(Path("results/selected_config.json").read_text())["config"]
    verifier_config = json.loads(PRESENCE_CONFIG.read_text())[PRESENCE_MODEL]
    if {key for key in baseline_config if baseline_config[key] != verifier_config[key]} != {"prompt"}:
        raise ValueError("The presence verifier differs in more than its prompt")

    baseline, gated = {}, {}
    for subset, gold in references.items():
        path = Path("results") / subset
        detector = validate_boxes(read_rows(path / "qwen.jsonl"))
        raw = index_rows(read_rows(path / "qwen" / "raw.jsonl"))
        baseline[subset] = measure(gold, detector, raw)
        verification = index_rows(read_rows(PRESENCE_ROOT / subset / PRESENCE_MODEL / "raw.jsonl"))
        verifier = replay_presence(verification, verifier_config["max_new_tokens"])
        preds = apply_presence_gate(detector, verifier)
        timings = {key: {"seconds": item["seconds"] + verification[key]["seconds"]} for key, item in raw.items()}
        gated[subset] = measure(gold, preds, timings)

    rows = [table_row("qwen", baseline), table_row(GATE, gated)]
    for name, config in configs.items():
        if config.keys() != baseline_config.keys():
            raise ValueError(f"{name} has different configuration fields")
        factors = {key for key in baseline_config if baseline_config[key] != config[key]}
        if factors not in ({"prompt"}, {"max_edge"}):
            raise ValueError(f"{name} must change only prompt or image resolution")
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
    configs["qwen"] = baseline_config
    configs[GATE] = {"detector": baseline_config, "verifier": verifier_config}
    for row in ranked:
        print(
            f"{row['config']:24s} F1@0.50={row['team_f1_iou50']:.6f} "
            f"TP/FP/FN={row['team_tp']}/{row['team_fp']}/{row['team_fn']} "
            f"reserve={row['reserve_frames_with_fp']}/{row['reserve_images']} "
            f"mixed={row['combined_f1_iou50']:.6f} "
            f"errors={row['errors']} time={row['seconds']:.1f}s",
            flush=True,
        )
    if partial:
        return
    best, mixed = ranked[0], max(ranked, key=lambda row: row["combined_f1_iou50"])
    name = best["config"]
    export_csv(RESULTS / "config_leaderboard.csv", ranked)
    write_json(RESULTS / "selection.json", {
        "winner": name,
        "config": configs[name],
        "metrics": best,
        "best_mixed": mixed,
        "new_configs_tested": len(configs) - 1,
        "criterion": "team F1@IoU 0.50; reserve false alarms break ties",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--gate-exam", nargs=3, type=Path, metavar=("DETECTOR", "VERIFIER", "OUTPUT"))
    args = parser.parse_args()
    if args.gate_exam:
        detector_path, verifier_path, output = args.gate_exam
        detector = validate_boxes(read_rows(detector_path))
        verifier = validate_boxes(read_rows(verifier_path))
        write_jsonl(output, apply_presence_gate(detector, verifier).values())
    else:
        compare(args.partial)
