"""Configuration: a TOML file in the being's home directory, with sensible defaults.

Home directory resolution: ``--home`` flag > ``EGO_HOME`` env var > ``~/.ego``.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class LLMConfig:
    backend: str = "ollama"  # "ollama" | "anthropic" | "openai"
    model: str = ""  # empty = backend default
    deep_model: str = ""  # used for reflection, consolidation and code; empty = same as model
    base_url: str = ""  # empty = backend default
    api_key_env: str = ""  # name of the env var holding an API key (openai-compatible servers)
    effort: str = "low"  # anthropic: effort for moment-to-moment thought
    deep_effort: str = "medium"  # anthropic: effort for reflection / dreaming / consolidation
    refusal_fallback: bool = True  # anthropic: server-side fallback model on policy refusals
    max_calls_per_hour: int = 90  # hard ceiling; energy also paces thinking well below this
    request_timeout: float = 240.0
    context_tokens: int = 16384  # ollama num_ctx
    use_schema: bool = True  # constrained JSON decoding when the backend supports it

    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return {
            "ollama": "qwen3:8b",
            "anthropic": "claude-opus-5-5",
            "openai": "gpt-4o-mini",
        }.get(self.backend, "")

    def resolved_deep_model(self) -> str:
        return self.deep_model or self.resolved_model()

    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        return {
            "ollama": "http://127.0.0.1:11434",
            "openai": "http://127.0.0.1:8000/v1",
        }.get(self.backend, "")


@dataclass
class EmbeddingConfig:
    backend: str = "hash"  # "hash" (built-in, offline) | "ollama" | "openai"
    model: str = ""  # e.g. "nomic-embed-text" for ollama
    base_url: str = ""


@dataclass
class MindConfig:
    tick_seconds: float = 1.0  # the fast, non-verbal loop
    min_deliberation_gap: float = 6.0  # seconds between verbal thoughts, at minimum
    ignition_threshold: float = 0.5  # how strongly something must win attention to become a thought
    reflection_threshold: float = 5.0  # accumulated importance that makes reflection pressing
    max_unanswered_messages: int = 3  # unsolicited messages allowed before the person replies
    sleep_energy: float = 0.12  # below this energy the being falls asleep
    wake_energy: float = 0.85
    sleep_cycle_seconds: float = 120.0  # one consolidation/dream cycle while asleep
    burst_thoughts: int = 40  # how many thoughts a full energy reserve affords
    sustained_thoughts_per_hour: int = 40  # energy recovery rate expressed in thoughts/hour
    seed: int | None = None  # temperament seed for a new being; None = random


@dataclass
class PermissionConfig:
    network: str = "ask"  # "ask" | "deny"
    allowed_domains: list[str] = field(default_factory=list)  # pre-approved hosts
    outside_read: str = "ask"  # reading files outside sandbox/world/own source: "ask" | "deny"
    outside_write: str = "ask"  # "ask" | "deny"
    self_modify: str = "ask"  # changes to its own source code: "ask" | "deny"
    readable_paths: list[str] = field(default_factory=list)  # extra paths it may read freely


@dataclass
class SandboxConfig:
    timeout_seconds: float = 20.0
    memory_mb: int = 768
    max_output_chars: int = 6000
    isolate_network: bool = True  # use `unshare -rn` on Linux when available


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 7777


@dataclass
class Config:
    home: Path = field(default_factory=lambda: Path.home() / ".ego")
    llm: LLMConfig = field(default_factory=LLMConfig)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    mind: MindConfig = field(default_factory=MindConfig)
    permissions: PermissionConfig = field(default_factory=PermissionConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # --- derived paths -------------------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.home / "mind.db"

    @property
    def sandbox_dir(self) -> Path:
        return self.home / "sandbox"

    @property
    def world_dir(self) -> Path:
        """A shared folder: the person can drop files here for the being to discover."""
        return self.home / "world"

    @property
    def backups_dir(self) -> Path:
        return self.home / "backups"

    @property
    def config_path(self) -> Path:
        return self.home / "config.toml"

    @property
    def source_dir(self) -> Path:
        return Path(__file__).resolve().parent

    def ensure_dirs(self) -> None:
        for p in (self.home, self.sandbox_dir, self.world_dir, self.backups_dir, self.sandbox_dir / "skills"):
            p.mkdir(parents=True, exist_ok=True)
        init = self.sandbox_dir / "skills" / "__init__.py"
        if not init.exists():
            init.write_text('"""Skills I have written for myself."""\n')


def _apply(section: Any, values: dict[str, Any]) -> None:
    known = {f.name: f for f in fields(section)}
    for key, value in values.items():
        if key not in known:
            continue
        current = getattr(section, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        else:
            setattr(section, key, value)


def resolve_home(home: str | os.PathLike | None = None) -> Path:
    if home:
        return Path(home).expanduser().resolve()
    env = os.environ.get("EGO_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".ego").resolve()


def load_config(home: str | os.PathLike | None = None) -> Config:
    cfg = Config(home=resolve_home(home))
    if cfg.config_path.exists():
        with open(cfg.config_path, "rb") as f:
            data = tomllib.load(f)
        for name in ("llm", "embeddings", "mind", "permissions", "sandbox", "server"):
            if isinstance(data.get(name), dict):
                _apply(getattr(cfg, name), data[name])
    return cfg


DEFAULT_CONFIG_TOML = """\
# ego configuration. Every value here is optional; delete a line to use the default.

[llm]
# Where verbal thought comes from.
#   "ollama"    — local models via Ollama (default; nothing leaves your machine)
#   "anthropic" — Claude via the Anthropic API (needs ANTHROPIC_API_KEY or `ant auth login`)
#   "openai"    — any OpenAI-compatible server (llama.cpp, LM Studio, vLLM, OpenAI…)
backend = "ollama"
model = ""            # default: qwen3:8b (ollama) / claude-opus-5-5 (anthropic)
deep_model = ""       # optional separate model for reflection, dreaming and consolidation
base_url = ""         # default: http://127.0.0.1:11434 (ollama) / http://127.0.0.1:8000/v1 (openai)
api_key_env = ""      # env var holding the key for an openai-compatible server
effort = "low"        # anthropic only: effort for ordinary moments of thought
deep_effort = "medium"
max_calls_per_hour = 90

[embeddings]
backend = "hash"      # "hash" works offline with no model; "ollama" + model = "nomic-embed-text" is better
model = ""

[mind]
min_deliberation_gap = 6.0       # seconds between verbal thoughts, at minimum
ignition_threshold = 0.5         # higher = quieter, more selective mind
sustained_thoughts_per_hour = 40 # energy recovery; the main cost/compute dial
burst_thoughts = 40
max_unanswered_messages = 3

[permissions]
network = "ask"                  # "ask" or "deny"
allowed_domains = []             # e.g. ["en.wikipedia.org"] to pre-approve
outside_read = "ask"
outside_write = "ask"
self_modify = "ask"

[sandbox]
timeout_seconds = 20
memory_mb = 768

[server]
host = "127.0.0.1"
port = 7777
"""


def write_default_config(cfg: Config) -> bool:
    cfg.home.mkdir(parents=True, exist_ok=True)
    if cfg.config_path.exists():
        return False
    cfg.config_path.write_text(DEFAULT_CONFIG_TOML)
    return True
