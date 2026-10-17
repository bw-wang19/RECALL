"""Read configuration and resolve paths relative to the repository root."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def project_path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_config(path):
    with project_path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def model_path(name, models_info="configs/models.yaml"):
    entry = load_config(models_info)[name]
    if "huggingface_id" in entry:
        return entry["huggingface_id"]
    return str(project_path(entry["local_path"]))


def dataset_path(name, datasets_info="configs/datasets.yaml", split="train"):
    return project_path(load_config(datasets_info)[name][split])
