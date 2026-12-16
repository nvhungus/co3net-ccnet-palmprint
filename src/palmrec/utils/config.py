"""YAML config loading with single-file inheritance (``_base_``) and
``${key}`` substitution of top-level string values."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

_VAR = re.compile(r"\$\{(\w+)\}")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _substitute(node: Any, top: dict) -> Any:
    if isinstance(node, dict):
        return {k: _substitute(v, top) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute(v, top) for v in node]
    if isinstance(node, str):
        return _VAR.sub(lambda m: str(top.get(m.group(1), m.group(0))), node)
    return node


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load ``path``; if it has ``_base_``, load that file first (relative to
    ``path``) and merge this one on top. ``overrides`` is merged last."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_name = cfg.pop("_base_", None)
    if base_name is not None:
        cfg = _deep_merge(load_config(path.parent / base_name), cfg)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return _substitute(cfg, cfg)
