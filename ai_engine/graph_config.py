"""Validated AI profiles. Collector V4 owns source identity and timing."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from ai_engine.feature_schema import FEATURE_NAMES, NATIVE_NAMES
from graph_identity import graph_name_for

ROOT = Path(__file__).resolve().parents[1]


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)


@dataclass(frozen=True)
class Profile:
    tree_models: tuple[str, ...] = ("lightgbm", "catboost")
    foundation_models: tuple[str, ...] = ("toto", "chronos")
    feature_names: tuple[str, ...] = FEATURE_NAMES
    min_train_rows: int = 2500
    training_window_days: int = 365
    holdout_slots: int = 2520
    calibration_slots: int = 1440
    online_calibration_samples: int = 60
    max_sample_gap_seconds: int = 0
    lightgbm: tuple = ()
    catboost: tuple = ()

    @property
    def models(self):
        return self.tree_models + self.foundation_models

    @cached_property
    def fingerprint(self):
        settings = asdict(self)
        settings.pop("foundation_models")
        if not self.max_sample_gap_seconds:
            settings.pop("max_sample_gap_seconds")
        else:
            # Native irregular timing uses a different feature definition
            # (as-of lags and tolerant weekly matching). Invalidate older WAN
            # artifacts without touching the regular Shad/Rubika profiles.
            settings["irregular_feature_revision"] = "bounded-native-v2"
        for key in Profile().tree_models:
            if key not in self.tree_models:
                settings.pop(key)
        data = json.dumps(settings, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    def matches(self, metadata):
        # Pre-profile v13 artifacts always used the full canonical layout.
        return (metadata.get("profile_id") == self.fingerprint if "profile_id" in metadata
                else self.fingerprint == Profile(online_calibration_samples=self.online_calibration_samples).fingerprint)


_LIMITS = {
    "min_train_rows": (1000, 262800), "training_window_days": (30, 365),
    "holdout_slots": (500, 65700), "calibration_slots": (300, 32850),
    "online_calibration_samples": (30, 5040),
}
_PARAMS = {
    "lightgbm": {"n_estimators": (1, 2000), "max_depth": (1, 16), "num_leaves": (2, 1024),
                 "min_child_samples": (1, 5000), "learning_rate": (0.0001, 1)},
    "catboost": {"iterations": (1, 2000), "depth": (1, 12), "learning_rate": (0.0001, 1)},
}


def _checked(values, limits, label):
    if not isinstance(values, dict) or values.keys() - limits.keys():
        raise ValueError(f"{label}: unsupported settings")
    for key, value in values.items():
        low, high = limits[key]
        types = (int, float) if key == "learning_rate" else (int,)
        if type(value) not in types or not low <= value <= high:
            raise ValueError(f"{label}.{key} must be in [{low}, {high}]")
    return values


def _profile(gid, defaults, overrides, gap=0):
    available = NATIVE_NAMES if gap else FEATURE_NAMES
    settings = {"feature_names": available, "max_sample_gap_seconds": gap}
    params = {name: {} for name in _PARAMS}
    for layer in (defaults, overrides):
        if not isinstance(layer, dict):
            raise ValueError(f"{gid}: expected an object")
        values = layer.copy()
        for key in ("tree_models", "foundation_models"):
            if key in values:
                selected = values.pop(key)
                allowed = getattr(Profile(), key)
                if (not isinstance(selected, list) or any(m not in allowed for m in selected)
                        or len(selected) != len(set(selected)) or (key == "tree_models" and not selected)):
                    raise ValueError(f"{gid}: invalid {key}")
                settings[key] = tuple(m for m in allowed if m in selected)
        if "feature_names" in values:
            names = values.pop("feature_names")
            if names == "all":
                names = list(available)
            if (not isinstance(names, list) or not names or any(n not in available for n in names)
                    or len(names) != len(set(names))):
                raise ValueError(f"{gid}: feature_names must be 'all' or unique canonical names")
            settings["feature_names"] = tuple(names)
        for key, limits in _PARAMS.items():
            params[key].update(_checked(values.pop(key, {}), limits, f"{gid}.{key}"))
        settings.update(_checked(values, _LIMITS, gid))
    result = Profile(**settings, **{k: tuple(sorted(v.items())) for k, v in params.items()})
    if result.min_train_rows + 800 + 61 > result.training_window_days * 720:
        raise ValueError(f"{gid}: training window cannot contain the minimum partitions")
    return result


class GraphConfig:
    def __init__(self, config_path=ROOT / "config/graph_configs.json",
                 registry_path=ROOT / "collector_v4/registry.json"):
        data = _read(config_path)
        if (not isinstance(data, dict) or set(data) != {"version", "default", "graphs"}
                or type(data["version"]) is not int or data["version"] != 1
                or not isinstance(data["graphs"], dict) or not data["graphs"]):
            raise ValueError("Invalid graph configuration schema")
        self._ids = {}
        self._graphs = {}
        self._profiles = {}
        self._registry = {}
        self._graph_names = {}
        self._series_by_name = {}
        for graph in _read(registry_path)["graphs"]:
            gid, sid = graph["graph_id"], graph["series_id"]
            if gid in self._ids or sid in self._graphs or not re.fullmatch(r"[A-Z0-9_][A-Z0-9_-]*", sid):
                raise ValueError(f"Duplicate or invalid registry identity: {gid}/{sid}")
            name = graph_name_for(graph)
            key = name.casefold()
            if key in self._series_by_name or name in self._ids or any(name == existing for existing in self._graphs.values()):
                raise ValueError(f"Duplicate graph_name in registry: {name}")
            self._ids[gid] = sid
            self._graphs[sid] = gid
            self._graph_names[sid] = name
            self._series_by_name[key] = sid
            self._registry[sid] = graph
        for gid, values in data["graphs"].items():
            if gid not in self._ids:
                raise ValueError(f"Unregistered graph: {gid}")
            sid = self._ids[gid]
            gap = self._registry[sid].get("max_sample_gap_seconds", 0)
            if type(gap) is not int or (gap != 0 and not 120 <= gap <= 3600):
                raise ValueError(f"{gid}: invalid max_sample_gap_seconds")
            self._profiles[sid] = _profile(gid, data["default"], values, gap)
        self.series = tuple(self._profiles)

    def series_id(self, gid):
        return self._ids.get(gid)

    @property
    def graph_names(self):
        return tuple(self._graph_names[sid] for sid in self.series)

    def graph_name(self, sid):
        return self._graph_names.get(sid)

    def graph_name_for_graph(self, gid):
        sid = self._ids.get(gid)
        return self._graph_names.get(sid) if sid else None

    def series_for_graph_name(self, graph_name):
        return self._series_by_name.get(str(graph_name or "").casefold())

    def resolve_series(self, value):
        """Accept legacy series_id, graph_id or canonical graph_name."""
        text = str(value or "")
        if text in self._profiles:
            return text
        sid = self._ids.get(text)
        if sid:
            return sid
        return self._series_by_name.get(text.casefold())

    def dashboard_series(self, dashboard):
        return tuple(sid for sid in self.series if self._registry[sid].get("dashboard") == dashboard)

    def graph_for_series(self, sid):
        return self._graphs.get(sid)

    def profile(self, sid):
        return self._profiles[sid]


config = GraphConfig()
