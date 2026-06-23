import json
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(SCRIPT_DIR, "config.json")

DEFAULT_SERVER = "127.0.0.1:8188"
DEFAULT_DELAY = 45
DEFAULT_SEED = 1
DEFAULT_COUNT = 10
DEFAULT_PREFIX = "file/image"
DEFAULT_RANGE = {"start": 1, "stop": 50, "enabled": False, "prefix": ""}

NODE_CLASSES = [
    "FluxD0D5Block",
    "FluxD6D12Block",
    "FluxD13D18Block",
    "FluxS0S5Block",
    "FluxS6S12Block",
    "FluxS13S20Block",
    "FluxS21S28Block",
    "FluxS29S37Block",
    "FluxDoubleBlockLoRA",
    "FluxSingleBlockLoRA",
]

PREFIX_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.\\/\-]+")


def load_config(path: str = CONFIG_FILE) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
        except Exception:
            return {}
    return {}


def save_config(data: dict, path: str = CONFIG_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def find_workflows(path: str = SCRIPT_DIR) -> list[str]:
    return sorted([
        f for f in os.listdir(path)
        if f.endswith(".json")
        and not f.endswith("_config.json")
        and f != "config.json"
    ])


def sanitize_prefix(value: str) -> str:
    return PREFIX_SANITIZE_RE.sub("_", value.strip())
