import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from data_sources import write_json


def prefetch(key, config):
    if not config.get("revision"):
        config["revision"] = HfApi().model_info(config["repo"]).sha
    print(f"Downloading {key} at {config['revision']}", flush=True)
    snapshot_download(
        repo_id=config["repo"], revision=config["revision"],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
        max_workers=4,
    )
    print(f"Cached {key}", flush=True)


if __name__ == "__main__":
    path = Path("configs.json")
    configs = json.loads(path.read_text())
    for key, config in configs.items():
        if "inherits" not in config:
            prefetch(key, config)
    write_json(Path("configs.lock.json"), configs)
