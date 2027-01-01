import json
import time
import zipfile

from ai_engine.diagnostic_log import DiagnosticLog
from export_analysis import export


def records(log):
    return [json.loads(line) for line in log.path.read_bytes().splitlines()]


def test_slot_evidence_and_training_export(tmp_path, monkeypatch):
    out = tmp_path / "data" / "ai_engine"
    log = DiagnosticLog(out)
    sid = "SHAD_RUBIKA_SESSIONS"
    t = 1_800_000_060_000
    info = {"trained": t, "selected": "previous", "fresh_windows": 8, "best_epoch": 2}
    monkeypatch.setattr("ai_engine.durable.read_head", lambda path: {"info":info, "status":"waiting"})
    band = dict(mid=105, published=True, side=0, issued_ms=t-1000, received_ms=t+1000)
    point = dict(value=100,t=t,bands={"toto":band,"chronos":{"published":False,"mid":999}})
    status = {"series":{sid:{"latest_timestamp_ms":t,"live_behavior":{"source_lag_seconds":12}}},
              "episodes":{sid:{"latest":point}},"auto_training":{"status":"not_due"}}
    log.snapshot(status)
    log.snapshot(status)
    slots = [r for r in records(log) if r["kind"]=="slot"]
    assert len(slots)==1
    assert slots[0]["models"]["toto"]["error_pct"]==5
    assert slots[0]["models"]["chronos"] is None
    assert slots[0]["source_lag_seconds"]==12
    point["value"] = 0
    log.snapshot(status)
    assert records(log)[-1]["models"]["toto"]["error_pct"] is None
    assert len([r for r in records(log) if r["kind"]=="head_training"]) == 2
    log.training_completed({"model_generation_id":"g","source_diagnostics":{sid:{
        "valid_rows":120,"time_of_week_2m_profile_log1p":{"profile":["private"]}}},
        "series":[{"series_id":sid,"models":{"catboost":{"metrics":{
        "baseline_comparison":{"weekly":{"n":10,"wape_pct":4.1}}},
        "promotion_comparison":{"fresh_targets":62}}}}]})
    row = records(log)[-1]["series"][0]
    assert row["source"]=={"valid_rows":120}
    assert row["models"]["catboost"]["holdout_metrics"]["baseline_comparison"]["weekly"]["n"]==10
    assert row["models"]["catboost"]["promotion"]["fresh_targets"]==62
    export(tmp_path,72)
    with zipfile.ZipFile(out/"analysis.zip") as z:
        exported = [json.loads(line) for line in z.read("ai_diagnostics.jsonl").splitlines()]
        original = records(log)
        assert len(exported) == len(original)
        assert {(row["kind"], row["timestamp_ms"]) for row in exported} == {
            (row["kind"], row["timestamp_ms"]) for row in original
        }


def test_horizon_and_lock_stats(tmp_path):
    from collector_v4.storage import GraphStore
    store = GraphStore({"graph_id":"sample"},root=tmp_path/"graphs",initialize=False)
    with store.data_snapshot_lock():
        pass
    log = DiagnosticLog(tmp_path/"ai_engine")
    folder = tmp_path/"quality"/"sample"/"toto"
    folder.mkdir(parents=True)
    (folder/"quality.json").write_text(json.dumps({"version":"a","origin":1,
        "horizons":[{"step":i,"n":65,"coverage50":.55} for i in range(1,11)]}))
    log.snapshot({"series":{"sample":{}}})
    snap = records(log)[-1]
    assert snap["worker_snapshot_locks"]["sample"]["attempts"]>=1
    rows = snap["series"]["sample"]["horizons"]["toto"]["rows"]
    assert len(rows)==10 and rows[9][-1]==.55


def test_rotation_preserves_training_context(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_engine.diagnostic_log.MAX_BYTES", 8192)
    log = DiagnosticLog(tmp_path)
    for kind in ("formula_config","training_complete","head_training"):
        log._append(dict(v=7,kind=kind,model="toto",signal="sample"))
    for i in range(75):
        log._append(dict(v=7,kind="slot",slot_ms=i,padding="x"*400))
    data = records(log)
    assert log.path.stat().st_size <= 8192
    assert data[-1]["slot_ms"]==74
    assert {"formula_config","training_complete","head_training"} <= {r["kind"] for r in data}


def test_export_recursively_redacts_absolute_paths_and_credentials(tmp_path):
    from export_analysis import _sanitize_record

    root_name = tmp_path.name
    source = {
        "windows_path": r"C:\\Users\\hamed\\repo\\data\\state.sqlite",
        "unix_path": "/opt/shad/data/ai_state.sqlite",
        "nested": {
            "database_path": "/home/hamed/private/collector.sqlite",
            "api_token": "secret-value-123",
            "authorization": "Bearer very-long-private-token-value",
            "message": "loaded from /mnt/secure/project/config.json",
        },
    }

    safe = _sanitize_record(source, root_name)
    encoded = json.dumps(safe, ensure_ascii=False)

    assert "C:\\\\Users\\\\hamed" not in encoded
    assert "/opt/shad/" not in encoded
    assert "/home/hamed/" not in encoded
    assert "/mnt/secure/" not in encoded
    assert "secret-value-123" not in encoded
    assert "very-long-private-token-value" not in encoded
    assert f"<{root_name}>" in encoded
    assert safe["nested"]["api_token"] == "<redacted>"
    assert safe["nested"]["authorization"] == "<redacted>"


def test_export_sanitizes_ai_diagnostics_jsonl_end_to_end(tmp_path):
    from ai_engine.contracts import LOG_SCHEMA_VERSION

    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    now = int(time.time() * 1000)
    record = {
        "v": LOG_SCHEMA_VERSION,
        "kind": "slot",
        "timestamp_ms": now,
        "details": {
            "path": "/home/hamed/private/model.joblib",
            "token": "secret-token-value",
        },
    }
    (output / "ai_diagnostics.jsonl").write_text(json.dumps(record) + "\\n", encoding="utf-8")

    export(tmp_path, 72)

    with zipfile.ZipFile(output / "analysis.zip") as archive:
        exported = json.loads(archive.read("ai_diagnostics.jsonl").splitlines()[0])
    assert "/home/hamed/" not in json.dumps(exported)
    assert "secret-token-value" not in json.dumps(exported)
    assert exported["details"]["token"] == "<redacted>"
