import argparse
import fcntl
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from data_sources import image_path, index_rows, load_image, read_rows, sha256, write_json, write_jsonl
from geometry import filter_detections


def resolve_config(configs, name):
    config = configs[name]
    if "inherits" in config:
        return resolve_config(configs, config["inherits"]) | {k: v for k, v in config.items() if k != "inherits"}
    return dict(config)


def read_journal(path):
    current = {}
    if path.exists():
        with path.open("rb+") as handle:
            while line := handle.readline():
                if not line.endswith(b"\n"):
                    handle.seek(-len(line), 1)
                    handle.truncate()
                    break
                item = json.loads(line)
                current[item["photo_id"]] = item
    return current


def collect(manifest, images, config, directory, device, retries, limit=None):
    import torch
    from models import Predictor

    directory.mkdir(parents=True, exist_ok=True)
    rows = index_rows(read_rows(manifest))
    items = list(rows.items())[:limit]
    signature = {
        "config": config, "manifest_sha256": sha256(manifest.read_bytes()), "sample_size": len(items),
        "device": device, "hardware": torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "python": platform.python_version(),
        "transformers": importlib.metadata.version("transformers"),
        "pillow": importlib.metadata.version("Pillow"),
    }
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = directory / "run.json"
        if run.exists() and json.loads(run.read_text()) != signature:
            raise ValueError(f"Run signature differs for {directory}")
        write_json(run, signature)
        journal = directory / "attempts.jsonl"
        current = read_journal(journal)
        remaining = [(key, row) for key, row in items if key not in current or current[key]["error"] is not None]
        if remaining:
            start_load = time.perf_counter()
            predictor = Predictor(config, device)
            print(f"Model loaded in {time.perf_counter() - start_load:.2f}s, {len(remaining)} photos pending", flush=True)
            with journal.open("a", encoding="utf-8", buffering=1) as stream:
                for index, (key, row) in enumerate(remaining, 1):
                    previous = current.get(key, {}).get("attempt", 0)
                    for attempt in range(previous + 1, previous + 2 + retries):
                        start = time.perf_counter()
                        try:
                            image = load_image(image_path(images, key, row), row)
                            raw = predictor(image)
                            error = None
                        except Exception as exc:
                            raw = {"text": exc.raw} if hasattr(exc, "raw") else None
                            error = f"{type(exc).__name__}: {exc}"
                        item = {
                            "photo_id": key, "attempt": attempt, "seconds": round(time.perf_counter() - start, 6),
                            "error": error, "raw": raw,
                            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        }
                        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                        current[key] = item
                        if error is None:
                            break
                        print(f"Photo {key}, attempt {attempt}: {error}", flush=True)
                    if index <= 3 or index % 20 == 0 or index == len(remaining):
                        print(f"Processed {index}/{len(remaining)}", flush=True)
        write_jsonl(directory / "raw.jsonl", (current[key] for key, _ in items))


def materialize(raw_path, output, config):
    rows = read_rows(raw_path)
    family = config.get("family") or config["backend"]
    result = []
    for row in rows:
        raw = row["raw"]
        boxes = None
        if row["error"] is None:
            boxes = raw["boxes"] if family == "qwen" else filter_detections(raw["candidates"], config)
        result.append({"photo_id": row["photo_id"], "boxes": boxes, "error": row["error"]})
    write_jsonl(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--configs", type=Path, default=Path("configs.lock.json"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    configs = json.loads(args.configs.read_text())
    source = configs[args.model].get("inherits", args.model)
    run_directory = args.output_dir / source
    collect(args.manifest, args.images, resolve_config(configs, source), run_directory, args.device, args.retries, args.limit)
    for key, value in configs.items():
        if key == source or value.get("inherits") == source:
            materialize(run_directory / "raw.jsonl", args.output_dir / f"{key}.jsonl", resolve_config(configs, key))
