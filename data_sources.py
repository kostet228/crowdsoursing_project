import argparse
import csv
import hashlib
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if path.suffix.lower() == ".csv":
            return list(csv.DictReader(handle))
        if path.suffix.lower() == ".json":
            rows = json.load(handle)
            if isinstance(rows, list):
                return rows
            raise ValueError("JSON manifest must be an array of image records")
        if path.suffix.lower() in (".tsv", ".txt"):
            return list(csv.DictReader(handle, delimiter="\t"))
        return [json.loads(line) for line in handle if line.strip()]


def photo_id(value):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[1-9]\d*", value):
        return int(value)
    raise ValueError(f"Invalid photo_id: {value!r}")


def index_rows(rows):
    indexed = {}
    for row in rows:
        key = photo_id(row["photo_id"])
        if key in indexed:
            raise ValueError(f"Duplicate photo_id {key}")
        indexed[key] = row
    if not indexed:
        raise ValueError("Manifest is empty")
    return indexed


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    atomic_write(path, contents.encode())


def atomic_write(path, data):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


def image_path(images, key, row):
    filename = row.get("file_name") or row.get("filename") or row.get("image_path")
    if filename:
        path = (images / filename).resolve()
        if not path.is_relative_to(images.resolve()):
            raise ValueError(f"Image path escapes image directory: {filename}")
        return path
    return next(
        (path for ext in (".jpg", ".jpeg", ".png", ".webp") if (path := images / f"{key}{ext}").is_file()),
        images / f"{key}.jpg",
    )


def load_image(path, row):
    from PIL import Image, ImageOps

    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    if row.get("width") and row.get("height"):
        expected = int(row["width"]), int(row["height"])
        width, height = image.size
        expected_width, expected_height = expected
        proportional = abs(width * expected_height - height * expected_width) <= max(*expected, *image.size)
        if image.size != expected and not (row.get("sha256") and proportional):
            raise ValueError(f"Image shape {image.size} differs from manifest {expected}")
    return image


def fetch_images(manifest, images, workers):
    rows = index_rows(read_rows(manifest))
    images.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        key, row = item
        path = image_path(images, key, row)
        checksum = row.get("sha256")
        if path.is_file() and (not checksum or sha256(path.read_bytes()) == checksum.lower()):
            load_image(path, row)
            return None
        urls = list(dict.fromkeys(filter(None, (
            row.get("download_url"), row.get("drive_download_url"), row.get("image_url"),
            row.get("url"), row.get("photo_url") if not checksum else None,
        ))))
        if not urls:
            return key, [f"No download URL for {path}"]
        failures = []
        for attempt in range(3):
            for url in urls:
                try:
                    if not url.startswith("https://"):
                        raise ValueError("Image download URL must use HTTPS")
                    request = urllib.request.Request(url, headers={"User-Agent": "butterfly-evaluation/1.0"})
                    with urllib.request.urlopen(request, timeout=20) as response:
                        data = response.read()
                    if checksum and sha256(data) != checksum.lower():
                        raise ValueError("SHA-256 differs from the manifest")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write(path, data)
                    load_image(path, row)
                    return None
                except Exception as error:
                    failures.append(f"attempt={attempt + 1} {url}: {error}")
            time.sleep(attempt + 1)
        return key, failures

    with ThreadPoolExecutor(max_workers=workers) as executor:
        errors = []
        for index, result in enumerate(executor.map(fetch, rows.items()), 1):
            if result:
                errors.append(result)
                print(result, flush=True)
            if index % 50 == 0 or index == len(rows):
                print(f"Images checked: {index}/{len(rows)}", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} images failed verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    fetch_images(args.manifest, args.images, args.workers)
