"""Load config.yaml and turn its relative paths into absolute ones."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    cfg["paths"]["processed"].mkdir(parents=True, exist_ok=True)
    return cfg
