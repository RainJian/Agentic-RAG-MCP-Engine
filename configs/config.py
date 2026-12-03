from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "settings.yaml"


def load_settings(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML project settings with D-drive paths."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
