"""Shared identities for training, workers and chart APIs. No model imports."""

SERIES = ("SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS")
TREE_MODELS = ("lightgbm", "catboost")
FOUNDATION_MODELS = ("toto", "chronos")
ALL_MODELS = TREE_MODELS + FOUNDATION_MODELS

LEGACY_MODEL_VERSION = 6
DUAL_ENGINE_VERSION = 6
DUAL_MODEL_VERSION = 13
FEATURE_VERSION = 10
FROZEN_SHADOW_SCHEMA = (11, 9)
FOUNDATION_POLICY = 6
FOUNDATION_PREFIX = f"adaptive{FOUNDATION_POLICY}:"
REFERENCE_POLICY = 4
LOG_SCHEMA_VERSION = 9


def model_contract():
    """Expected configuration, independent of which artifacts are installed."""
    model, features = FROZEN_SHADOW_SCHEMA
    return {
        "series": SERIES,
        "dual": {"models": TREE_MODELS, "engine_version": DUAL_ENGINE_VERSION,
                 "model_version": DUAL_MODEL_VERSION, "feature_version": FEATURE_VERSION},
        "foundation": {"models": FOUNDATION_MODELS, "training_policy": FOUNDATION_POLICY},
        "frozen_shadow": {"model_version": model, "feature_version": features},
        "legacy": {"model_version": LEGACY_MODEL_VERSION},
        "reference_policy": REFERENCE_POLICY,
    }
