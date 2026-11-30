import argparse
import csv
import io
import json
from pathlib import Path

from data_sources import atomic_write, index_rows, read_rows, sha256, write_json, write_jsonl
from geometry import check_box, iou, maximum_matches
from predict import resolve_config

MODELS = ("dino", "owlv2", "qwen", "dino_higher_threshold")
THRESHOLDS = (0.50, 0.75)


def validate_boxes(rows, references=False):
    indexed = index_rows(rows)
    for key, row in indexed.items():
        boxes = row.get("boxes")
        if row.get("error") is not None:
            if references or boxes is not None:
                raise ValueError(f"Invalid failed row for {key}")
        elif not isinstance(boxes, list):
            raise ValueError(f"Missing box list for {key}")
        else:
            for box in boxes:
                check_box(box)
    return indexed


def prediction_rows(directory, name, gold, configs):
    preds = validate_boxes(read_rows(directory / f"{name}.jsonl"))
    source = configs[name].get("inherits", name)
    raw = index_rows(read_rows(directory / source / "raw.jsonl"))
    if preds.keys() != gold.keys() or raw.keys() != gold.keys():
        raise ValueError(f"{name} does not cover exactly the manifest photo IDs")
    if any(preds[key].get("error") != raw[key]["error"] for key in gold):
        raise ValueError(f"Mismatched error rows in {name}")
    return preds, raw


def per_image(gold, preds, raw):
    for key, expected in gold.items():
        error = preds[key].get("error")
        truth = expected["boxes"]
        predicted = preds[key]["boxes"] if error is None else []
        stats = {
            "photo_id": key, "truth_count": len(truth), "predicted_count": len(predicted),
            "seconds": raw[key]["seconds"], "error": error,
            "max_truth_iou": [max((iou(box, candidate) for candidate in predicted), default=0.0) for box in truth],
        }
        for threshold in THRESHOLDS:
            pairs = maximum_matches(truth, predicted, threshold)
            tp = len(pairs)
            stats[str(threshold)] = dict(tp=tp, fp=len(predicted) - tp, fn=len(truth) - tp, matches=pairs)
        yield stats


def summarize(stats):
    negatives = [row for row in stats if row["truth_count"] == 0]
    result = {
        "photos": len(stats), "truth_boxes": sum(row["truth_count"] for row in stats),
        "processing_errors": sum(row["error"] is not None for row in stats),
        "seconds": sum(row["seconds"] for row in stats), "negative_photos": len(negatives),
        "negative_fp_boxes": sum(row["predicted_count"] for row in negatives),
        "negatives_with_fp": sum(row["predicted_count"] > 0 for row in negatives),
        "negative_processing_errors": sum(row["error"] is not None for row in negatives),
    }
    result["seconds_per_photo"] = result["seconds"] / len(stats) if stats else None
    negative_successes = len(negatives) - result["negative_processing_errors"]
    result["negative_fp_photo_rate"] = result["negatives_with_fp"] / negative_successes if negative_successes else None
    for threshold in THRESHOLDS:
        tp, fp, fn = (sum(row[str(threshold)][k] for row in stats) for k in ("tp", "fp", "fn"))
        result[str(threshold)] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
    return result


def export_csv(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue().encode("utf-8-sig"))


def flat(name, group, summary):
    result = {"model": name, "group": group}
    result.update({k: v for k, v in summary.items() if not isinstance(v, dict)})
    for threshold in THRESHOLDS:
        result.update({f"{key}_iou{int(threshold * 100)}": val for key, val in summary[str(threshold)].items()})
    return result


def evaluate(gold_path, directory, output, configs, negative_gold=None, negative_dir=None):
    gold = validate_boxes(read_rows(gold_path), references=True)
    if len(gold) != 400:
        raise ValueError(f"Expected 400 team images, got {len(gold)}")
    output.mkdir(parents=True, exist_ok=True)
    groups = {key: [] for key in ("one_object", "multiple_objects", "contains_box_under_5pct", "all_boxes_at_least_5pct")}
    for key, row in gold.items():
        boxes = row["boxes"]
        if boxes:
            groups["one_object" if len(boxes) == 1 else "multiple_objects"].append(key)
            small = any(box["width"] * box["height"] < 0.05 for box in boxes)
            groups["contains_box_under_5pct" if small else "all_boxes_at_least_5pct"].append(key)
    all_metrics = {}
    breakdown = []
    for name in MODELS:
        preds, raw = prediction_rows(directory, name, gold, configs)
        stats = {row["photo_id"]: row for row in per_image(gold, preds, raw)}
        write_jsonl(output / "per_image" / f"{name}.jsonl", stats.values())
        totals = summarize(stats.values())
        source = configs[name].get("inherits", name)
        attempts = read_rows(directory / source / "attempts.jsonl")
        totals["attempts"] = len(attempts)
        totals["failed_attempts"] = sum(row["error"] is not None for row in attempts)
        totals["attempt_seconds"] = sum(row["seconds"] for row in attempts)
        all_metrics[name] = totals
        for label, keys in groups.items():
            breakdown.append(flat(name, label, summarize([stats[key] for key in keys])))
    ranking = sorted(MODELS, key=lambda name: (-all_metrics[name]["0.5"]["f1"], all_metrics[name]["seconds"]))
    export_csv(output / "leaderboard.csv", [flat(name, "team", all_metrics[name]) for name in ranking])
    export_csv(output / "by_group.csv", breakdown)
    negative_metrics = {}
    if negative_gold:
        negatives = validate_boxes(read_rows(negative_gold), references=True)
        if gold.keys() & negatives.keys() or any(row["boxes"] for row in negatives.values()):
            raise ValueError("Expected disjoint supplementary negative samples")
        for name in MODELS:
            preds, raw = prediction_rows(negative_dir, name, negatives, configs)
            stats = list(per_image(negatives, preds, raw))
            write_jsonl(output / "negative_per_image" / f"{name}.jsonl", stats)
            negative_metrics[name] = summarize(stats)
        export_csv(output / "negatives.csv", [
            {"model": name, **{k: v for k, v in negative_metrics[name].items() if not isinstance(v, dict)}}
            for name in ranking
        ])
    write_json(output / "metrics.json", {
        "gold_sha256": sha256(gold_path.read_bytes()), "ranking": ranking, "team": all_metrics,
        "supplementary_negative_set": negative_metrics, "groups": {label: len(keys) for label, keys in groups.items()},
    })
    winner = ranking[0]
    write_json(output / "selected_config.json", {
        "name": winner, "config": resolve_config(configs, winner),
        "team_f1_iou50": all_metrics[winner]["0.5"]["f1"],
    })


def export_exam(manifest, predictions, output, gold_path, template_path=None):
    ids = index_rows(read_rows(manifest))
    gold = index_rows(read_rows(gold_path))
    preds = validate_boxes(read_rows(predictions))
    if len(ids) != 400 or ids.keys() & gold.keys() or preds.keys() != ids.keys():
        raise ValueError("Expected exactly the 400 separate exam IDs")
    if any(row.get("error") is not None for row in preds.values()):
        raise ValueError("At least one technical error remains")
    template = {key: {"photo_id": key} for key in ids}
    if template_path is not None:
        template = index_rows(read_rows(template_path))
        if template.keys() != ids.keys():
            raise ValueError("The submission template must contain the same exam IDs")
        if any(row.get("photo_url") != ids[key].get("photo_url") for key, row in template.items()):
            raise ValueError("The submission template URLs do not match the exam dataset")
    contents = "".join(
        json.dumps(
            {**row, "photo_id": key, "boxes": preds[key]["boxes"], "error": None},
            separators=(",", ":"), allow_nan=False,
        ) + "\n"
        for key, row in template.items()
    ).encode()
    if len(contents) > 5 * 1024**2:
        raise ValueError("Submission is greater than 5 MiB")
    atomic_write(output, contents)
    print(f"Validated {len(ids)} exam records, {len(contents)} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report")
    report.add_argument("gold", type=Path)
    report.add_argument("runs", type=Path)
    report.add_argument("output", type=Path)
    report.add_argument("--configs", type=Path, default=Path("configs.lock.json"))
    report.add_argument("--negative-gold", type=Path)
    report.add_argument("--negative-runs", type=Path)
    export = commands.add_parser("export-exam")
    for name in ("manifest", "predictions", "output", "gold"):
        export.add_argument(name, type=Path)
    export.add_argument("--template", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        if bool(args.negative_gold) != bool(args.negative_runs):
            parser.error("Both negative inputs must be given together")
        evaluate(args.gold, args.runs, args.output, json.loads(args.configs.read_text()),
                 args.negative_gold, args.negative_runs)
    else:
        export_exam(args.manifest, args.predictions, args.output, args.gold, args.template)
