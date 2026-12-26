"""Small, paired one-step diagnostics. No observations or tensors in JSONL."""
from contextlib import closing
import json
import math
import sqlite3

STEP = 120000


def score(rows, actual):
    times = sorted(rows.keys() & actual.keys())
    if not times:
        return {'n':0}
    total = error = bias = width = interval = naive = denom = 0.
    lower = upper = hit50 = 0
    peak = (-1, None)
    for t in times:
        lo,l,m,u,hi = rows[t]
        a = actual[t]
        total += a
        error += abs(m-a)
        bias += m-a
        width += hi-lo
        interval += hi-lo + 10*max(0,lo-a,a-hi)
        lower += a<lo
        upper += a>hi
        hit50 += l<=a<=u
        if abs(m-a)>peak[0]:
            peak = (abs(m-a),t)
        if t-STEP in actual:
            naive += abs(a-actual[t-STEP])
            denom += a
    pct = lambda x,d: round(100*x/d,4) if d else None
    return dict(n=len(times),wape=pct(error,total),bias=pct(bias,total),
                naive=pct(naive,denom),width80=pct(width,total),score80=pct(interval,total),
                below=lower,above=upper,inside50=hit50,peak_ms=peak[1])


def query(path, statement, args):
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=.5)) as db:
        return db.execute(statement,args).fetchall()


def _interval_scores(points, actual, keys):
    # Same score and same issued rows as the dashboard, across generation changes.
    windows = {key: {t:b[key] for t,b in points.items()
                     if t in actual and key in b and "side" in b[key]} for key in keys}
    paired = set.intersection(*(set(rows) for rows in windows.values()))
    def summarize(rows, times):
        n = len(times)
        if not n:
            return dict(n=0)
        amount = error = width = missed = 0.
        above = below = 0
        for t in times:
            b, y = rows[t], actual[t]
            amount += y
            error += abs(b["mid"]-y)
            width += b["upper"]-b["lower"]
            missed += max(0., b["lower"]-y, y-b["upper"])
            above += b["side"] == 1
            below += b["side"] == -1
        def pct(v):
            return round(100*v/amount, 4) if amount else None
        comparisons = {}
        for field in ("persistence", "weekly_expected", "shadow_mid", "residual_shadow"):
            shared = [t for t in times if (rows[t].get("origin_context") or {}).get(field) is not None]
            total = sum(actual[t] for t in shared)
            if total:
                comparisons[field] = dict(n=len(shared),
                    wape=round(100*sum(abs(rows[t]["origin_context"][field]-actual[t]) for t in shared)/total, 4),
                    live_wape=round(100*sum(abs(rows[t]["mid"]-actual[t]) for t in shared)/total, 4))
        return dict(n=n, above=above, below=below, coverage=round(1-(above+below)/n,5),
                    wape=pct(error), width=pct(width), score=pct(width+200*missed), comparisons=comparisons)
    return dict(models={k:summarize(w,w.keys()) for k,w in windows.items()}, paired_n=len(paired),
                paired={k:summarize(w,paired) for k,w in windows.items()} if paired else {})


def recent(output,sid,end):
    from collector_v4.baseline_source import read_graph_points, load_v4_registry
    from collector_v4.grid import canonical_rows_by_time
    root=output.parent.parent
    start=end-30*STEP
    rows,_=read_graph_points(load_v4_registry(root)[sid],project_root=root,
                             lower_ms=start-60000,upper_ms=end+60000)
    observed = canonical_rows_by_time(rows,model_time=True)
    actual={r['timestamp_ms']:float(r['value']) for r in observed
            if start<=r['timestamp_ms']<=end}
    forecasts={key:{} for key in ('lightgbm','catboost','toto','chronos')}
    from ai_engine.generation_state import active_state
    for key,t,*q in query(active_state(output)/'dual_comparison_v5.sqlite',
        '''SELECT model_key,target_timestamp_ms,lower_80_log,lower_50_log,expected_log,
        upper_50_log,upper_80_log FROM candidate_forecasts WHERE series_id=?
        AND target_timestamp_ms>? AND target_timestamp_ms<=?
        AND target_timestamp_ms-forecast_origin_ms=120000''',(sid,start,end)):
        forecasts[key][t]=[max(0,math.expm1(v)) for v in q]
    heads={}
    from ai_engine.contracts import FOUNDATION_MODELS
    for key in FOUNDATION_MODELS:
        folder=root/'data/foundation'/sid/key
        try:
            from ai_engine.durable import read_head
            status=read_head(folder)
            from collector_v4.grid import is_current
            import time
            if status.get('status')=='ready' and not is_current(int(status.get('origin') or 0),int(time.time()*1000),
                    status.get('lag_seconds',300),status.get('grace_seconds',60)):
                status['status']='stale'
            info=status.get('info',{})
            heads[key]=[str(status.get('status','unavailable'))[:90],status.get('origin'),info.get('trained'),info.get('selected'),
                        info.get('candidate_loss'),info.get('previous_loss')]
            forecasts[key]={t:q for t,*q in query(folder/'history.db',
                          'SELECT * FROM forecasts WHERE t>? AND t<=?',(start,end))}
        except (OSError,ValueError,TypeError,AttributeError,sqlite3.Error,KeyError) as exc:
            heads[key]=type(exc).__name__
    from ai_engine.band_evidence import load
    points, failures, _ = load(root, sid, observed, start+STEP, end)
    event_scores = _interval_scores(points, actual, forecasts)
    if failures:
        event_scores['unavailable'] = failures
    common=set(actual).intersection(*forecasts.values())
    return dict(end=end,event99=event_scores,slots=sum(t>start for t in actual),heads=heads,
                scores={k:score(f,actual) for k,f in forecasts.items()},
                paired_n=len(common),paired_wape={k:score({t:f[t] for t in common},actual)['wape']
                                                  for k,f in forecasts.items()} if common else {})
