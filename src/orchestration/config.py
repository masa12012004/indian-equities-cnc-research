"""Configuration & secrets loading (Step 0 foundation).

Loads config/*.yaml (settings, screens, costs, universe_overrides) and secrets
from .env. Kept dependency-light on purpose so `doctor` runs on a fresh machine:
stdlib + pyyaml only. Phase 1 migrates this to pydantic-settings once the full
stack is installed (see requirements.txt); the public surface here (get_config,
Secrets, PROJECT_ROOT) is what the rest of the system imports, so that swap
stays local.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# cncZerodhaTrading/  (this file is src/orchestration/config.py -> up 3)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


class ConfigError(RuntimeError):
    """Raised on missing/invalid config or a violated safety invariant."""


# --------------------------------------------------------------------------- #
#  .env loading
# --------------------------------------------------------------------------- #

def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Parse a .env file into a dict (does not mutate os.environ beyond what is
    needed). Real environment variables take priority over .env values."""
    path = path or (PROJECT_ROOT / ".env")
    values: dict[str, str] = {}
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip().strip("'\"")
    # real env vars win
    for key in list(values):
        if key in os.environ:
            values[key] = os.environ[key]
    return values


def _as_bool(v: str | bool | None, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


# --------------------------------------------------------------------------- #
#  Secrets
# --------------------------------------------------------------------------- #

@dataclass
class Secrets:
    """Credential presence + safety flags. Never logs or prints raw values."""
    raw: dict[str, str] = field(default_factory=dict, repr=False)

    # -- presence checks (booleans, safe to print) --
    @property
    def iifl_ready(self) -> bool:
        return all(self.raw.get(k) for k in ("IIFL_APP_KEY", "IIFL_APP_SECRET", "IIFL_REDIRECT_URL"))

    @property
    def kite_ready(self) -> bool:
        return all(self.raw.get(k) for k in ("KITE_API_KEY", "KITE_API_SECRET"))

    # -- safety flags --
    @property
    def live_trading_enabled(self) -> bool:
        return _as_bool(self.raw.get("LIVE_TRADING_ENABLED"), False)

    @property
    def require_approval_token(self) -> bool:
        return _as_bool(self.raw.get("REQUIRE_APPROVAL_TOKEN"), True)

    @property
    def max_order_value_inr(self) -> int:
        return int(self.raw.get("MAX_ORDER_VALUE_INR", "15000") or 15000)

    @property
    def max_daily_orders(self) -> int:
        return int(self.raw.get("MAX_DAILY_ORDERS", "15") or 15)

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.raw.get(key, default)

    def check_safety_invariant(self) -> None:
        """Spec: refuse to run with live trading on AND approval token off."""
        if self.live_trading_enabled and not self.require_approval_token:
            raise ConfigError(
                "UNSAFE: LIVE_TRADING_ENABLED=true with REQUIRE_APPROVAL_TOKEN=false. "
                "The approval gate cannot be disabled while live. Refusing to start.")


# --------------------------------------------------------------------------- #
#  Config (yaml)
# --------------------------------------------------------------------------- #

def _load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.is_file():
        raise ConfigError(f"Missing config file: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config {path} must be a mapping at the top level.")
    return data


@dataclass
class Config:
    settings: dict[str, Any]
    screens: dict[str, Any]
    costs: dict[str, Any]
    universe_overrides: dict[str, Any]
    secrets: Secrets

    # -- convenient accessors --
    def path(self, key: str) -> Path:
        rel = self.settings.get("paths", {}).get(key)
        if rel is None:
            raise ConfigError(f"No path configured for '{key}' in settings.yaml")
        return (PROJECT_ROOT / rel).resolve()

    def validate(self) -> list[str]:
        """Return a list of human-readable problems (empty == all good)."""
        problems: list[str] = []

        # capital budgets must sum to 100
        screens = self.screens.get("screens", {})
        total = sum(s.get("capital_budget_pct", 0) for s in screens.values())
        if screens and total != 100:
            problems.append(f"Screen capital budgets sum to {total}%, expected 100%.")

        # book size sanity
        book = self.settings.get("project", {}).get("book_size", {})
        if book and book.get("min", 0) > book.get("max", 0):
            problems.append("project.book_size.min > book_size.max in settings.yaml.")

        # safety invariant (raises, but surface as a problem here too)
        try:
            self.secrets.check_safety_invariant()
        except ConfigError as exc:
            problems.append(str(exc))

        return problems


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Load and cache the full configuration. Raises ConfigError on any missing
    file or violated safety invariant."""
    secrets = Secrets(raw=load_dotenv())
    secrets.check_safety_invariant()
    return Config(
        settings=_load_yaml("settings.yaml"),
        screens=_load_yaml("screens.yaml"),
        costs=_load_yaml("costs.yaml"),
        universe_overrides=_load_yaml("universe_overrides.yaml"),
        secrets=secrets,
    )
