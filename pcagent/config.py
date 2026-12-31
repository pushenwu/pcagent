from __future__ import annotations
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"

DEFAULT = {
    "model_base_url": "",
    "model_name": "",
    "max_steps": 12,
    "max_actions_per_step": 6,
    "max_ocr_items": 120,
    "screenshot_scale": 1.0,
}


class Config:
    def __init__(self, data: dict):
        self.data = {**DEFAULT, **data}

    @classmethod
    def load(cls) -> "Config":
        file_data = {}
        if CONFIG_PATH.exists():
            try:
                file_data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            except Exception:
                file_data = {}
        env = {
            "model_base_url": os.environ.get("ANTHROPIC_BASE_URL", ""),
            "model_name": os.environ.get("ANTHROPIC_MODEL", ""),
        }
        return cls({**file_data, **{k: v for k, v in env.items() if v}})

    @property
    def api_key(self) -> str:
        return os.environ.get("ANTHROPIC_API_KEY", "")

    def get(self, key: str, default=None):
        return self.data.get(key, default)
