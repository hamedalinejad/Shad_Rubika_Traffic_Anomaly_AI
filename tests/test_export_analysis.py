from __future__ import annotations

import json
import sqlite3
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
        _write(root / "data" / "graphs" / graph["graph_id"] / "metadata.json", {
            "initial_collection": {"status": "success"},
            "last_collection_status": "success",
            "last_collection_attempt_utc": "2027-01-02T00:00:00Z",
            "last_successful_collection_utc": "2027-01-02T00:00:00Z",
            "coverage": {"total_points": 2, "coverage_percent": 100.0},
        })
        hot = root / "data" / "graphs" / graph["graph_id"] / "hot" / f"{graph['graph_id']}_hot.sqlite"
        hot.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(hot) as db:
            db.execute("CREATE TABLE raw_points(timestamp_ms INTEGER PRIMARY KEY,value REAL,grid_status TEXT)")
            db.executemany("INSERT INTO raw_points VALUES(?,?,?)", [
                (now - 120_000, 1.0, "on_grid"), (now, 2.0, "on_grid"),
            ])
            db.execute("CREATE TABLE store_stats(id INTEGER PRIMARY KEY,total_points INTEGER,eligible_points INTEGER,first_timestamp_ms INTEGER,last_timestamp_ms INTEGER)")
            db.execute("INSERT INTO store_stats VALUES(1,2,2,?,?)", (now - 120_000, now))
            db.execute("""CREATE TABLE collection_runs(
                run_id INTEGER PRIMARY KEY,started_at_utc TEXT,finished_at_utc TEXT,mode TEXT,
                requested_from_ms INTEGER,requested_to_ms INTEGER,points_received INTEGER,
                points_inserted INTEGER,status TEXT,error TEXT)""")
            db.execute("INSERT INTO collection_runs VALUES(1,'2027-01-02T00:00:00Z','2027-01-02T00:00:01Z','incremental',?,?,2,2,'success',NULL)",
                       (now - 120_000, now))
            db.execute("""CREATE TABLE collection_chunks(
                start_ms INTEGER,end_ms INTEGER,status TEXT,points_received INTEGER,points_inserted INTEGER,
                missing_points INTEGER,conflicts INTEGER,invalid_points INTEGER,historical_backfill INTEGER)""")
            db.execute("INSERT INTO collection_chunks VALUES(?,?, 'success',2,2,0,0,0,0)",
                       (now - 120_000, now))
            db.execute("CREATE TABLE repair_slots(slot INTEGER,attempts INTEGER,reason TEXT,due INTEGER,last_attempt INTEGER)")
            db.execute("CREATE TABLE repair_scan(id INTEGER PRIMARY KEY,full_ms INTEGER,low INTEGER,high INTEGER)")
            db.execute("CREATE TABLE observed_changes(slot INTEGER,kind TEXT)")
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
