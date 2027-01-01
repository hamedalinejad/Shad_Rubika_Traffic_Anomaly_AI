from __future__ import annotations

import json
import time
import zipfile

from ai_engine.contracts import LOG_SCHEMA_VERSION
from export_analysis import export


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _archive_fixture(root, *, include_all_quality=True):
    now = int(time.time() * 1000)
    graphs = [
        {"graph_id": "g1", "graph_name": "graph-one", "series_id": "SERIES_ONE"},
        {"graph_id": "g2", "graph_name": "graph-two", "series_id": "SERIES_TWO"},
    ]
    _write(root / "collector_v4" / "registry.json", {"version": 1, "graphs": graphs})
    _write(root / "config" / "graph_configs.json", {
        "version": 1,
        "default": {
            "tree_models": ["lightgbm", "catboost"],
            "foundation_models": ["toto", "chronos"],
        },
        "graphs": {"g1": {}, "g2": {}},
    })
    ai = root / "data" / "ai_engine"
    ai.mkdir(parents=True, exist_ok=True)
    (ai / "ai_diagnostics.jsonl").write_text(
        json.dumps({"v": LOG_SCHEMA_VERSION, "kind": "slot", "timestamp_ms": now}) + "\n",
        encoding="utf-8",
    )
    _write(ai / "dual_training_report.json", {"status": "ready_for_shadow", "trained_at_ms": now})
    _write(ai / "dual_worker_status.json", {"status": "ready", "timestamp_ms": now})
    _write(root / "data" / "logs" / "system.jsonl", {"timestamp_ms": now, "kind": "collector_run"})
    for graph in graphs:
        _write(root / "data" / "logs" / "graphs" / f"{graph['graph_name']}.jsonl",
               {"timestamp_ms": now, "kind": "slot"})
        if graph["graph_id"] == "g1" or include_all_quality:
            for model in ("lightgbm", "catboost", "toto", "chronos"):
                _write(root / "data" / "quality" / graph["series_id"] / model / "quality.json",
                       {"trained_at_ms": now, "horizons": [{"step": 1, "n": 80}]})


def test_export_includes_report_all_quality_and_only_selected_graph(tmp_path):
    _archive_fixture(tmp_path)
    target, status, *_ = export(tmp_path, 72, "g1")

    assert status == "ok"
    with zipfile.ZipFile(target) as archive:
        names = set(archive.namelist())
        assert "worker/dual_training_report.json" in names
        assert "worker/dual_worker_status.json" in names
        assert "graph_logs/graph-one.jsonl" in names
        assert "graph_logs/graph-two.jsonl" not in names
        assert "quality/SERIES_ONE/lightgbm/quality.json" in names
        assert "quality/SERIES_ONE/chronos/quality.json" in names
        assert not any(name.startswith("quality/SERIES_TWO/") for name in names)
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["selected_graphs"] == ["g1"]
        assert manifest["missing_required_sources"] == []


def test_export_is_partial_when_a_required_quality_artifact_is_missing(tmp_path):
    _archive_fixture(tmp_path, include_all_quality=False)
    target, status, *_ = export(tmp_path, 72, "g2")

    assert status == "partial"
    with zipfile.ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert "quality/SERIES_TWO/lightgbm/quality.json" in manifest["missing_required_sources"]


def test_export_rejects_unknown_graph_selection(tmp_path):
    _archive_fixture(tmp_path)
    try:
        export(tmp_path, 72, "not-registered")
    except ValueError as exc:
        assert "Unknown graph selection" in str(exc)
    else:
        raise AssertionError("Unknown graph selection must not silently export a different graph")
