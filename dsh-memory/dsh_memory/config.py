"""Defaults and environment handling for the local memory worker."""

from __future__ import annotations

import os
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_HOME = Path(os.environ.get("DSH_MEMORY_HOME", str(Path.home() / ".dsh" / "memory")))
DEFAULT_DB = Path(os.environ.get("DSH_MEMORY_DB", str(DEFAULT_HOME / "memory.db")))
DEFAULT_BACKUP_DIR = Path(os.environ.get("DSH_MEMORY_BACKUP_DIR", str(DEFAULT_HOME / "backups")))
DEFAULT_HF_HOME = Path(
    os.environ.get(
        "DSH_MEMORY_HF_HOME",
        os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")),
    )
)
DEFAULT_PENDING_DIR = Path(os.environ.get("DSH_MEMORY_PENDING_DIR", str(DEFAULT_HOME / "pending")))
DEFAULT_AUDIT_PATH = Path(
    os.environ.get("DSH_MEMORY_AUDIT_PATH", str(DEFAULT_HOME / "logs" / "runtime-audit.jsonl"))
)
DEFAULT_MODEL = os.environ.get("DSH_MEMORY_MODEL", "microsoft/harrier-oss-v1-0.6b")
DEFAULT_DEVICE = os.environ.get("DSH_MEMORY_DEVICE", "cuda")
DIMENSION = 1024

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.0
DEFAULT_BUDGET_CHARS = 2000
MAX_TOP_K = 100
MAX_EMBED_BATCH = 256
MAX_EMBED_CHARS = 1_000_000

# Auto-distillation LLM (OpenAI-compatible chat completions). The API key itself is
# only read from DEEPSEEK_API_KEY or the candidate credential files at call time.
DEFAULT_LLM_MODEL = os.environ.get("DSH_MEMORY_LLM_MODEL", "deepseek-chat")
DEFAULT_LLM_BASE_URL = os.environ.get(
    "DSH_MEMORY_LLM_BASE_URL", "https://api.deepseek.com/chat/completions"
)
DEFAULT_LLM_TIMEOUT = float(os.environ.get("DSH_MEMORY_LLM_TIMEOUT", "60") or 60)
DEFAULT_LLM_MAX_ITEMS = int(os.environ.get("DSH_MEMORY_LLM_MAX_ITEMS", "12") or 12)


def configure_offline_env(hf_home: os.PathLike[str] | str | None = None) -> None:
    """Force the cached model only; never let a worker fall back to network downloads."""
    home = Path(hf_home) if hf_home is not None else DEFAULT_HF_HOME
    os.environ["HF_HOME"] = str(home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
