"""Configuration loader.

WORKING CODE: dataclass settings populated from environment variables with a
minimal .env parser (no external dependency). Every pipeline module receives a
Settings instance instead of reading globals, which keeps tests and the FastAPI
app factory hermetic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines from a .env file. Ignores blanks and # comments,
    strips one layer of matching quotes. Later lines override earlier ones."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


@dataclass(frozen=True)
class Settings:
    # storage
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    index_dir: Path = field(default_factory=lambda: Path("./indexes"))
    # SEC access
    sec_user_agent: str = "ResearchProgram contact@example.com"
    # models
    dense_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_api_key: str = "EMPTY"
    llm_max_tokens: int = 700
    llm_temperature: float = 0.0
    # retrieval
    retrieve_k: int = 100
    rrf_k: int = 60
    rerank_top_n: int = 6
    chunk_max_words: int = 380
    chunk_min_words: int = 220
    # grounding
    faithfulness_threshold: float = 0.6
    # api
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"


_ENV_MAP = {
    "DATA_DIR": ("data_dir", Path),
    "INDEX_DIR": ("index_dir", Path),
    "SEC_USER_AGENT": ("sec_user_agent", str),
    "DENSE_MODEL": ("dense_model", str),
    "RERANK_MODEL": ("rerank_model", str),
    "LLM_BASE_URL": ("llm_base_url", str),
    "LLM_MODEL": ("llm_model", str),
    "LLM_API_KEY": ("llm_api_key", str),
    "LLM_MAX_TOKENS": ("llm_max_tokens", int),
    "LLM_TEMPERATURE": ("llm_temperature", float),
    "RETRIEVE_K": ("retrieve_k", int),
    "RRF_K": ("rrf_k", int),
    "RERANK_TOP_N": ("rerank_top_n", int),
    "CHUNK_MAX_WORDS": ("chunk_max_words", int),
    "CHUNK_MIN_WORDS": ("chunk_min_words", int),
    "FAITHFULNESS_THRESHOLD": ("faithfulness_threshold", float),
    "API_HOST": ("api_host", str),
    "API_PORT": ("api_port", int),
    "LOG_LEVEL": ("log_level", str),
}


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Build Settings from defaults, then .env, then real environment variables
    (in that precedence order; OS env wins). Unknown keys are ignored."""
    defaults = {f.name: getattr(Settings(), f.name) for f in fields(Settings)}
    merged = dict(defaults)
    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(Path(env_file))
    else:
        candidates.append(Path(".env"))
    for source in (parse_env_file(p) for p in candidates):
        merged.update(_coerce(source))
    merged.update(_coerce(dict(os.environ)))
    return Settings(**{k: v for k, v in merged.items() if k in defaults})


def _coerce(raw: dict[str, str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for env_key, (field_name, typ) in _ENV_MAP.items():
        if env_key in raw:
            value = raw[env_key]
            out[field_name] = typ(value)  # type: ignore[misc]
    return out
