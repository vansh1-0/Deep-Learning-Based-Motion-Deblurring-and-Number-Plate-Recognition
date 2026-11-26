from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass
class AppConfig:
    raw: dict[str, Any]
    root: Path

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "AppConfig":
        path = Path(path).resolve()
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(raw=raw, root=path.parent)

    def get(self, *keys: str, default: Any = None) -> Any:
        value: Any = self.raw
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return value

    def path(self, *keys: str) -> Path:
        value = self.get(*keys)
        if value is None:
            raise KeyError("Missing config path: " + ".".join(keys))
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def device(self) -> str:
        import torch
        configured = str(self.get("detector", "device", default="auto"))
        if configured != "auto":
            return configured
        return "0" if torch.cuda.is_available() else "cpu"
