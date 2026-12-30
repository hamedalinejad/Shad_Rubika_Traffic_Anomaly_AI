"""Read-only access to shadow predictions. Never import torch into the dashboard."""
from contextlib import closing
import sqlite3
import math
import time
from urllib.parse import parse_qs
from collector_v4.grid import STEP_MS, DAY_MS, is_current
from collector_v4.baseline_source import load_v4_registry
from collector_v4.grid import timing
from ai_engine.contracts import SERIES
from ai_engine.graph_config import config


def curves(root, query):
    params = parse_qs(query)
    sid = params['sid'][0]
    registry = load_v4_registry(root)
    if sid == "*" and params.get("summary") == ["1"]:
        return {key: _curves(root, params, key, timing(registry.get(key, {}))) for key in SERIES}
    if sid not in SERIES:
        raise ValueError('Unknown series')
    return _curves(root, params, sid, timing(registry.get(sid, {})))


def _curves(root, params, sid, clock):
    now = int(time.time()*1000)
    end = min(now+20*STEP_MS, int(params.get('end', [now])[0]))
    start = max(end-100*DAY_MS, int(params.get('start', [end-DAY_MS])[0]))
    result = {}
    for name in config.profile(sid).foundation_models:
        folder = root/'data/foundation'/sid/name
        try:
            from ai_engine.durable import read_head
            data = read_head(folder)
            if not data:
                data = dict(status="Waiting for model status")
            if not isinstance(data,dict) or not isinstance(data.get("status"),str):
                data = dict(status="Invalid model status")
            origin = int(data.get("origin") or 0)
            data["origin"] = origin
            future = data.pop('future', [])
            if not isinstance(future,list) or any(not isinstance(row,list) or len(row)!=5 or
                    not all(isinstance(x,(int,float)) and math.isfinite(x) for x in row) or sorted(row)!=row for row in future):
                future = []
                data["status"] = "Invalid quantiles"
            data['stale'] = not is_current(origin, now, *clock)
            if data['stale'] or data.get('status') != 'ready':
                future = []
                if data['status'] == 'ready':
                    data['status'] = 'Stale'
            data['points'] = []
            if params.get('summary')==['1']:
                result[name] = data
                continue
            dbfile = folder/'history.db' 
            if dbfile.exists():
                with closing(sqlite3.connect(dbfile.as_uri()+'?mode=ro', uri=True)) as db:
                    data['points'] = list(db.execute('SELECT * FROM forecasts WHERE t BETWEEN ? AND ? ORDER BY t',
                                                      (start, min(end, origin or end, now))))
                    if config.profile(sid).max_sample_gap_seconds and db.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='horizons'").fetchone():
                        # Chart only. Keep the original one-step publication when present.
                        # Otherwise show the shortest already-issued horizon at that time.
                        history = {p[0]: p for p in data['points']}
                        stop = min(end, origin or end, now)
                        for point in db.execute("""
                            SELECT target,lo,l,m,u,hi,step FROM horizons
                            WHERE origin BETWEEN ? AND ? AND target BETWEEN ? AND ?
                              AND generated < target AND step BETWEEN 2 AND 10
                            ORDER BY target,step,generated""",
                            (start-10*STEP_MS, stop, start, stop)):
                            history.setdefault(point[0], point)
                        data['points'] = [history[t] for t in sorted(history)]
            if params.get("future",["1"])[0]=="1" and start <= origin <= end+STEP_MS:
                data['points'].extend([[origin+i*STEP_MS, *values] for i, values in enumerate(future[:10], 1)])
            result[name] = data
        except FileNotFoundError:
            result[name] = dict(status='Waiting for run_foundation.py · start launch_all.bat', points=[])
        except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error):
            result[name] = dict(status='Storage unavailable', points=[])
    return result
