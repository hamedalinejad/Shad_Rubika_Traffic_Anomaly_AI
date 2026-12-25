import json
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
        assert z.read("ai_diagnostics.jsonl")==log.path.read_bytes()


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
