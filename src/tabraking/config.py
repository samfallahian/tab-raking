"""Load a dataset recipe and resolve paths relative to the recipe file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("data"), dict):
        raise ValueError(f"{config_path} requires a data mapping")

    for key in ("csv_path", "metadata_path"):
        value = config["data"].get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{config_path} requires data.{key}")
        config["data"][key] = (config_path.parent / Path(value).expanduser()).resolve()

    options = config.get("raking", {})
    if not isinstance(options, dict):
        raise ValueError(f"{config_path} requires raking to be a mapping")
    config["raking"] = options
    config["_config_path"] = config_path
    return config
