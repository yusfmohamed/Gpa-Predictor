"""Read config.yaml and turn relative paths into absolute ones."""
from pathlib import Path

import yaml

# project root = two folders up from this file (src/gpa/config.py -> gpa-predictor/)
ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # "data/raw" -> "/full/path/to/gpa-predictor/data/raw"
    cfg["paths"] = {name: ROOT / p for name, p in cfg["paths"].items()}
    return cfg