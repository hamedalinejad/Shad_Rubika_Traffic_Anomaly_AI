"""Direct changes in eligible samples. Independent of model readiness and forecasts."""
from collections import deque
from math import log1p
from statistics import median

from collector_v4.grid import STEP_MS as STEP, DAY_MS, canonical_rows_by_time, source_breaks, SHORT_EVENT_SLOTS


def detect(values, start, end, *, breaks=None):
    """Use only preceding differences. Never treat a multi-slot gap as one step."""
    changes = {}
    steps = deque(maxlen=30)
    active = None
    previous = None
    for t in sorted(k for k in values if start-48*STEP <= k <= end):
        y = values[t]
        if previous is None or (t in breaks if breaks is not None else t-previous != STEP):
            active = None
            steps.clear()
            previous = t
            continue
        adjacent = t-previous == STEP
        before = values[previous]
        previous = t
        step = log1p(y)-log1p(before)
        drift = median(steps) if len(steps)>=8 else 0.
        sigma = max(.002,1.4826*median(abs(x-drift) for x in steps)) if len(steps)>=8 else .002
        score = (step-drift)/sigma
        if active is not None and t-active['t']>SHORT_EVENT_SLOTS*STEP:
            active = None
        if active is not None:
            distance = abs(y-active['before'])
            if distance <= .25*abs(active['value']-active['before']):
                active['returned'] = t
                active = None
                continue
            # Keep the initial anchor through noise and partial reversals.
            if (y-active['before'])*active['side'] > 0:
                continue
        if not adjacent:
            steps.clear()
            continue
        relative = abs(y-before)/max(1.,before)
        # Emergency path for large one-slot moves even during noisy periods
        # or before enough history exists to estimate local volatility.
        if relative >= .15 or (len(steps)>=8 and relative>=.04 and abs(score)>=5):
            active = dict(t=t,before=before,value=y,side=1 if y>before else -1,
                          pct=round(100*(y-before)/before,3) if before>0 else None,
                          score=round(score,2) if len(steps)>=8 else None,returned=None)
            if t>=start:
                changes[t]=active
        else:
            steps.append(step)
    return changes


def refresh(store, graph, start, end):
    from collector_v4.baseline_source import read_graph_points
    rows,_=read_graph_points(graph,project_root=store.root.parents[2],
        lower_ms=start-49*STEP,upper_ms=end+60000)
    samples = canonical_rows_by_time(rows,model_time=True)
    values={p['timestamp_ms']:float(p['value']) for p in samples
            if p['value']>=0}
    gap = graph.get("max_sample_gap_seconds")
    events=detect(values,start,end,breaks=source_breaks(samples,gap) if gap else None)
    with store.ledger_write() as db:
        db.execute('''CREATE TABLE IF NOT EXISTS observed_changes(
            slot INTEGER PRIMARY KEY, before_value REAL, actual REAL, side INTEGER,
            pct REAL, score REAL, returned INTEGER)''')
        # Replace the materialized window atomically, including late corrections.
        db.execute('DELETE FROM observed_changes WHERE slot BETWEEN ? AND ? OR slot<?',
                   (start,end,end-106*DAY_MS))
        db.executemany('INSERT INTO observed_changes VALUES(?,?,?,?,?,?,?)',
                       ((t,e['before'],e['value'],e['side'],e['pct'],e['score'],e['returned'])
                        for t,e in events.items()))
    return len(events)
