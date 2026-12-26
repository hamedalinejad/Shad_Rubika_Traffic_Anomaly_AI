"""Independent read-only historical comparison for both live and fixed chart windows."""
from threading import Lock
from urllib.parse import parse_qs
import time

from ai_engine.band_evidence import revision
from ai_engine.episodes import analyze, DAY, STEP, LOOKBACK, WARM
from collector_v4.baseline_source import load_v4_registry, read_graph_points, read_graph_revision_token
from collector_v4.grid import canonical_rows_by_time, canonical_slot, is_current

_locks = {s:Lock() for s in ('SHAD_RUBIKA_TRAFFIC','SHAD_RUBIKA_SESSIONS')}
_cache = {}


def query(root, raw):
    args = parse_qs(raw)
    sid = args.get('sid',[''])[0]
    if sid not in _locks:
        raise ValueError('Unknown series')
    now = int(time.time()*1000)
    end = canonical_slot(min(now,int(args.get('end',[now])[0])))[0]
    start = canonical_slot(int(args.get('start',[end-12*3600000])[0]))[0]
    if start<=0 or start>end or end-start>101*DAY:
        raise ValueError('Invalid window')
    graph = load_v4_registry(root)[sid]
    with _locks[sid]:
        from collector_v4.grid import timing, live_rows
        rev = read_graph_revision_token(graph,project_root=root,live_now_ms=now)
        key = (str(root),start,end,rev,revision(root,sid))
        previous = _cache.get(sid)
        if rev and previous and previous[0]==key:
            report = previous[1]
        else:
            rows,_ = read_graph_points(graph,project_root=root,
                lower_ms=start-WARM-LOOKBACK*DAY-3*STEP, upper_ms=min(now,end+60000), now_ms=now)
            report = analyze(live_rows(rows,now),start,end,root=root,sid=sid)
            if rev and not report["unavailable"]:
                _cache[sid] = (key,report)
        last = report['points'][-1]['t'] if report['points'] else None
        return dict(report,sid=sid,last=last,stale=not is_current(last,now,*timing(graph)))
