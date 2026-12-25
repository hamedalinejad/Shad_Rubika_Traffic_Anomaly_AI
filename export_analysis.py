"""Create one bounded, movable archive without the original source databases."""
import argparse
import sqlite3
from contextlib import closing, nullcontext
import json
import time
import zipfile
from pathlib import Path

def export(root, hours):
    log = root/'data/ai_engine/ai_diagnostics.jsonl'
    cutoff = int(time.time()*1000)-hours*3600000
    anchors = {}
    selected = []
    with (log.open('rb') if log.exists() else nullcontext([])) as src:
        for line in src:
            try:
                record = json.loads(line)
            except (ValueError,UnicodeError):
                continue
            if not isinstance(record,dict) or record.get('v') not in (4,5,6,7,8):
                continue
            if record.get('timestamp_ms',0)>=cutoff:
                selected.append(line)
            elif record.get('kind') in ('formula_config','training_complete','head_training'):
                anchors[record['kind'],record.get('signal'),record.get('model')]=line
    log.parent.mkdir(parents=True,exist_ok=True)
    target = log.parent/'analysis.zip'
    tmp = target.with_suffix(f'.{time.time_ns()}.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        z.writestr('ai_diagnostics.jsonl',b''.join([*anchors.values(),*selected]))
        replay = log.parent/'walkforward_replay_report.json'
        if replay.is_file():
            try:
                report = json.loads(replay.read_bytes())
                if isinstance(report, dict) and report.get("status") in ("completed", "partial", "insufficient_history", "source_unavailable"):
                    z.writestr("walkforward_summary.json", json.dumps({
                        "status": report["status"], "event_time": report.get("event_time", False),
                        "receipt_policy": report.get("receipt_policy"),
                        "completed_at_ms": report.get("completed_at_ms"),
                        "model_version": report.get("model_version"),
                        "series": {sid: {k: item[k] for k in ("paired_comparison", "issued_evaluation",
                                   "late_or_unknown_receipts", "evaluation_after_ms", "rejected_receipts",
                                   "source_rows", "rows", "feature_rows", "predicted_points_in_this_run",
                                   "reason", "status") if k in item}
                                   for sid, item in report.get("series", {}).items()}
                    }, allow_nan=False))
            except (ValueError, TypeError, OSError, AttributeError):
                pass
        foundation = []
        for name in ('foundation_events.previous.jsonl','foundation_events.jsonl'):
            file = root/'data/foundation'/name
            try:
                for line in file.read_bytes().splitlines():
                    try:
                        record = json.loads(line)
                        if isinstance(record,dict) and int(record.get('timestamp_ms',0))>=cutoff:
                            foundation.append(line+b'\n')
                    except (TypeError,ValueError):
                        continue
            except FileNotFoundError:
                continue
        if foundation:
            z.writestr('foundation_events.jsonl',b''.join(foundation))
        # This journal survives a model outage. No user queries, credentials
        # or complete source databases are included in the archive.
        repair = {}
        for graph in ('shad_rubika_traffic','shad_rubika_sessions'):
            folder = root/'data/graphs'/graph
            path = folder/'hot'/(graph+'_hot.sqlite')
            detail = repair[graph] = {}
            if not path.is_file():
                detail['status']='not_initialized'
                continue
            try:
                with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=3)) as db:
                    db.row_factory=sqlite3.Row
                    db.execute('BEGIN')
                    names={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if 'repair_slots' in names:
                        detail['outstanding']=dict(db.execute(
                            "SELECT reason,count(*) FROM repair_slots GROUP BY reason"))
                        detail['recent_missing']=[dict(r) for r in db.execute(
                            'SELECT slot,attempts,reason,due,last_attempt FROM repair_slots ORDER BY slot DESC LIMIT 100')]
                        scan=db.execute("SELECT full_ms,low,high FROM repair_scan WHERE id=1").fetchone()
                        detail['scan']=dict(scan) if scan else None
                    if 'observed_changes' in names:
                        with z.open(graph+'_changes.jsonl','w') as stream:
                            for item in db.execute('SELECT * FROM observed_changes WHERE slot>=? ORDER BY slot',(cutoff,)):
                                stream.write((json.dumps(dict(item),separators=(',',':'))+'\n').encode('utf-8'))
            except (OSError,sqlite3.Error) as exc:
                detail['error']=type(exc).__name__
        z.writestr('collector_repair.json',json.dumps(repair,separators=(',',':')))
        z.writestr('range.json',json.dumps(dict(requested_hours=hours,from_ms=cutoff,records=len(selected),
                    note='Earlier configuration/training records are included for context. Windows overlap.')))
    for attempt in range(6):
        try:
            tmp.replace(target)
            break
        except PermissionError:
            if attempt==5:
                target=target.with_name(f'analysis-{time.time_ns()}.zip')
                tmp.replace(target)
                break
            time.sleep(.1*(attempt+1))
    print(target,target.stat().st_size,'bytes')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--hours',type=int,default=72)
    args=parser.parse_args()
    if args.hours<1:
        parser.error('Use positive hours')
    export(Path(__file__).resolve().parent,args.hours)
