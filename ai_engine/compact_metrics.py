"""Small, paired one-step diagnostics. No observations or tensors in JSONL."""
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


def _interval_scores(points, actual, keys):
    # Same score and same issued rows as the dashboard, across generation changes.
    issued = {key: {t:b[key] for t,b in points.items()
                    if t in actual and key in b and b[key].get("published")} for key in keys}
    windows = {key: {t:b for t,b in rows.items() if "side" in b} for key,rows in issued.items()}
    shared_forecasts = set.intersection(*(set(rows) for rows in issued.values()))
    # The persistence benchmark belongs to the forecast origin. Do not infer it
    # from a later revision of the observed series or require event bounds.
    baselines = {key: {t:b["origin_context"]["persistence"] for t,b in rows.items()
                       if (b.get("origin_context") or {}).get("persistence") is not None}
                 for key,rows in issued.items()}
    shared_baselines = {t for t in shared_forecasts
                        if all(t in rows for rows in baselines.values())
                        and len({rows[t] for rows in baselines.values()}) == 1}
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
    def summary(key, common):
        forecasts = issued[key]
        times = shared_forecasts if common else forecasts.keys()
        bands = windows[key]
        result = summarize(bands, paired if common else bands.keys())
        total = sum(actual[t] for t in times)
        error = sum(abs(forecasts[t]["mid"]-actual[t]) for t in times)
        result.update(forecast_n=len(times), forecast_wape=round(100*error/total, 4) if total else None)
        baseline = baselines[key]
        matched = shared_baselines if common else baseline.keys()
        amount = sum(actual[t] for t in matched)
        if amount:
            naive_error = sum(abs(baseline[t]-actual[t]) for t in matched)
            model_error = sum(abs(forecasts[t]["mid"]-actual[t]) for t in matched)
            result["persistence_comparison"] = dict(
                n=len(matched), model_wape=round(100*model_error/amount, 4),
                naive_wape=round(100*naive_error/amount, 4),
                improvement_pct=round(100*(naive_error-model_error)/naive_error, 4) if naive_error else None)
        return result
    return dict(models={k:summary(k,False) for k in windows}, paired_n=len(paired),
                paired={k:summary(k,True) for k in windows} if shared_forecasts else {})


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
        except (OSError,ValueError,TypeError,AttributeError,sqlite3.Error,KeyError) as exc:
            heads[key]=type(exc).__name__
    from ai_engine.band_evidence import load
    points, failures, _ = load(root, sid, observed, start+STEP, end)
    # Live accuracy requires a published forecast before receipt. A provisional
    # event reference does not invalidate the actual forecast quantiles.
    for t, models in points.items():
        for key, item in models.items():
            if item.get("published"):
                forecasts[key][t] = [item[k] for k in ("lo","l","mid","u","hi")]
    event_scores = _interval_scores(points, actual, forecasts)
    if failures:
        event_scores['unavailable'] = failures
    common=set(actual).intersection(*forecasts.values())
    return dict(end=end,event99=event_scores,slots=sum(t>start for t in actual),heads=heads,
                scores={k:score(f,actual) for k,f in forecasts.items()},
                paired_n=len(common),paired_wape={k:score({t:f[t] for t in common},actual)['wape']
                                                  for k,f in forecasts.items()} if common else {})
