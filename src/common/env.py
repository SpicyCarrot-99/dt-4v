"""Zero-dependency .env loader (never overrides explicit environment variables)."""
from __future__ import annotations

import os
from typing import Dict, Optional


def load_dotenv_file(env_path: Optional[str] = None) -> Dict[str, str]:
    """Load KEY=VALUE pairs from .env into os.environ if not already set."""
    if env_path is None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env_path = os.path.join(root, ".env")
    loaded: Dict[str, str] = {}
    if not os.path.isfile(env_path):
        return loaded

    with open(env_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
                loaded[key] = val
    return loaded
