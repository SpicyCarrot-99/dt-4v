"""Zero-dependency .env loader (never overrides explicit environment variables)."""
from __future__ import annotations

import os
from typing import Dict, Optional


_PLACEHOLDER_API_KEYS = {
    "sk-your-api-key",
    "your-api-key",
    "changeme",
    "placeholder",
    "<api_key>",
}


def is_vlm_env_configured(prefix: str) -> bool:
    """Return True if {prefix}_BASE_URL & {prefix}_MODEL are set and API key is not a placeholder."""
    base_url = os.environ.get(f"{prefix}_BASE_URL", "").strip()
    model = os.environ.get(f"{prefix}_MODEL", "").strip()
    api_key = os.environ.get(f"{prefix}_API_KEY", "").strip()
    if not base_url or not model:
        return False
    if api_key.lower() in _PLACEHOLDER_API_KEYS:
        return False
    return True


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
