"""Shared identities for training, workers and chart APIs. No model imports."""
from __future__ import annotations

from ai_engine.graph_config import Profile, config as _graph_config

# Series IDs are derived from the graph registry config so that adding a new
# graph only requires editing config/graph_configs.json, not this file.
SERIES: tuple[str, ...] = _graph_config.series
GRAPH_NAMES: tuple[str, ...] = _graph_config.graph_names
SHAD_SERIES = ("SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS")
TREE_MODELS = Profile().tree_models
FOUNDATION_MODELS = Profile().foundation_models
ALL_MODELS = TREE_MODELS + FOUNDATION_MODELS

LEGACY_MODEL_VERSION = 6
DUAL_ENGINE_VERSION = 6
DUAL_MODEL_VERSION = 13
FEATURE_VERSION = 10
FROZEN_SHADOW_SCHEMA = (11, 9)
FOUNDATION_POLICY = 6
FOUNDATION_PREFIX = f"adaptive{FOUNDATION_POLICY}:"
REFERENCE_POLICY = 5
LOG_SCHEMA_VERSION = 9


def model_contract() -> dict:
    """Expected configuration, independent of which artifacts are installed."""
    model, features = FROZEN_SHADOW_SCHEMA
    return {
        "series": SERIES,
        "graph_names": {sid: graph_name_for_series(sid) for sid in SERIES},
        "profiles": {sid: {"tree_models": _graph_config.profile(sid).tree_models,
                           "foundation_models": _graph_config.profile(sid).foundation_models,
                           "feature_names": _graph_config.profile(sid).feature_names}
                     for sid in SERIES},
        "dual": {"models": TREE_MODELS, "engine_version": DUAL_ENGINE_VERSION,
                 "model_version": DUAL_MODEL_VERSION, "feature_version": FEATURE_VERSION},
        "foundation": {"models": FOUNDATION_MODELS, "training_policy": FOUNDATION_POLICY},
        "frozen_shadow": {"model_version": model, "feature_version": features},
        "legacy": {"model_version": LEGACY_MODEL_VERSION},
        "reference_policy": REFERENCE_POLICY,
    }


def series_for_graph(graph_id: str) -> str | None:
    """Map a graph_id (from collector registry) to its series_id."""
    return _graph_config.series_id(graph_id)


def graph_for_series(series_id: str) -> str | None:
    """Map a series_id back to its graph_id."""
    return _graph_config.graph_for_series(series_id)


def graph_name_for_series(series_id: str) -> str | None:
    """Canonical unique graph name for an internal series_id."""
    return _graph_config.graph_name(series_id)


def graph_name_for_graph(graph_id: str) -> str | None:
    return _graph_config.graph_name_for_graph(graph_id)


def series_for_graph_name(graph_name: str) -> str | None:
    return _graph_config.series_for_graph_name(graph_name)


def resolve_series(value: str) -> str | None:
    return _graph_config.resolve_series(value)


__all__ = [
    "SERIES", "GRAPH_NAMES", "TREE_MODELS", "FOUNDATION_MODELS", "ALL_MODELS",
    "LEGACY_MODEL_VERSION", "DUAL_ENGINE_VERSION", "DUAL_MODEL_VERSION",
    "FEATURE_VERSION", "FROZEN_SHADOW_SCHEMA", "FOUNDATION_POLICY",
    "FOUNDATION_PREFIX", "REFERENCE_POLICY", "LOG_SCHEMA_VERSION",
    "model_contract", "series_for_graph", "graph_for_series",
    "graph_name_for_series", "graph_name_for_graph",
    "series_for_graph_name", "resolve_series",
]
