"""Durable, deduplicated repair of mature canonical slots. No synthetic samples."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import time

from collector_v4.grid import DAY_MS, STEP_MS, TOLERANCE_MS, canonical_slot, due_slot
from collector_v4.history_sync import _existing_slots, _existing_slots_unlocked, _gaps
from collector_v4.storage import utc_now


def _schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS repair_slots(
        slot INTEGER PRIMARY KEY, due INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
        reason TEXT NOT NULL, last_attempt INTEGER)""")
    db.execute("CREATE INDEX IF NOT EXISTS repair_due ON repair_slots(due,slot)")
    db.execute("""CREATE TABLE IF NOT EXISTS repair_scan(
        id INTEGER PRIMARY KEY, full_ms INTEGER, low INTEGER, high INTEGER)""")


def reconcile(store, cfg, now):
    lag = int(cfg.get('expected_source_lag_seconds',300))+int(cfg.get('arrival_grace_seconds',60))
    high = due_slot(now, lag)
    low = high + STEP_MS - int(cfg.get('initial_history_days',100))*DAY_MS
    with store.ledger_write() as db:
        _schema(db)
        prior = db.execute('SELECT full_ms,low,high FROM repair_scan WHERE id=1').fetchone()
    full = (not prior or now-prior[0]>=1800000 or high<prior[2] or
            high-prior[2]>3600000 or prior[2]-prior[1]!=high-low)
    start = low if full else max(low, min(prior[2],high-3600000))
    have, unusable = _existing_slots(store,start,high+STEP_MS)
    missing = set(range(start,high+STEP_MS,STEP_MS))-have
    with store.ledger_write() as db:
        db.execute('BEGIN IMMEDIATE')
        # Dropping a task outside the rolling audit horizon never removes raw rows.
        db.execute('DELETE FROM repair_slots WHERE slot<?',(low,))
        queued = {r[0] for r in db.execute('SELECT slot FROM repair_slots WHERE slot BETWEEN ? AND ?', (start,high))}
        db.executemany('DELETE FROM repair_slots WHERE slot=?', ((t,) for t in queued-missing))
        db.executemany('INSERT OR IGNORE INTO repair_slots(slot,due,reason) VALUES(?,?,?)',
                       ((t, now, 'unusable' if t in unusable else 'absent') for t in missing-queued))
        # Supersede an old overlapping request only after its entire mature
        # interval is represented by stored observations or durable slot tasks.
        db.execute("""UPDATE collection_chunks SET status='delegated',updated_at_utc=?
            WHERE status IN ('partial','exhausted','failed','in_progress')
              AND start_ms>=? AND end_ms<=?""", (utc_now(),start-59999,high+STEP_MS))
        db.execute('INSERT OR REPLACE INTO repair_scan VALUES(1,?,?,?)',
                   (now if full else prior[0],low,high))
    return low,high,full


def _choose(rows, needed, *, native=False):
    closest, ambiguous = {}, set()
    for ts, raw in rows:
        try:
            ts = int(ts)
            slot, distance = canonical_slot(ts)
            val = Decimal(str(raw))
            if slot not in needed or not val.is_finite() or not 0 <= val <= Decimal('1e30'):
                continue
            if native:
                slot, distance = ts, 0
            if slot not in closest or distance < closest[slot][0]:
                closest[slot] = (distance,ts,val)
                ambiguous.discard(slot)
            elif distance == closest[slot][0] and val != closest[slot][2]:
                ambiguous.add(slot)
        except (InvalidOperation, ValueError, OverflowError, TypeError):
            continue
    return [(ts, str(val)) for t,(_,ts,val) in closest.items() if t not in ambiguous]


def run(store, cfg, graph, client, query_hash, semaphore, now, fetch):
    if graph.get("max_sample_gap_seconds"):
        # Irregular native graphs have no expected 2-minute grid. Auditing
        # missing odd-minute slots would queue thousands of impossible repair
        # tasks and query the source forever. Their coverage is reported by
        # the native gap audit in Collector; there is nothing to repair here.
        lag = int(cfg.get('expected_source_lag_seconds', 300)) + int(cfg.get('arrival_grace_seconds', 60))
        high = due_slot(now, lag)
        low = high + STEP_MS - int(cfg.get('initial_history_days', 100)) * DAY_MS
        with store.ledger_write() as db:
            _schema(db)
            db.execute('DELETE FROM repair_slots')
            db.execute("UPDATE collection_chunks SET status='delegated',updated_at_utc=?\n                WHERE status IN ('partial','exhausted','failed','in_progress')", (utc_now(),))
        expected = (high-low)//STEP_MS+1
        return dict(start=low,end=high,expected=expected,full_scan=False,remaining=0,
                    ready=0,by_reason={},requests_planned=0,recovered=0,errors=[],
                    coverage_pct=None,native_irregular=True)
    low, high, full = reconcile(store,cfg,now)
    budget = max(1,min(4,int(cfg.get('max_recovery_chunks_per_cycle',2))))
    with store._connect(store.hot_path) as db:
        tasks = db.execute("""SELECT slot,attempts,due FROM repair_slots
                            WHERE due<=? AND slot<=? ORDER BY due,slot DESC""",(now,high)).fetchall()
    by_slot = {t:(attempt,due) for t,attempt,due in tasks}
    groups = _gaps(sorted(by_slot),max_slots=90)
    # Recent outages get the first request. A second request stays fair to older gaps.
    groups.sort(key=lambda pair:(by_slot[pair[0]][1],-pair[1]))
    if groups:
        latest = max(groups,key=lambda p:p[1])
        if latest[1]>=high-DAY_MS and (budget>1 or (high//STEP_MS)%2):
            groups.remove(latest)
            groups.insert(0,latest)
    groups = groups[:budget]

    def repair(pair):
        first,last=pair
        slots=set(range(first,last+STEP_MS,STEP_MS))
        already,_=_existing_slots(store,first,last+STEP_MS)
        needed=slots-already
        error=None
        candidates=[]
        if needed:
            # Exact inverse of canonical_slot, including the older +60s tie.
            left,right=min(needed)-TOLERANCE_MS+1,max(needed)+TOLERANCE_MS+1
            native = bool(graph.get("max_sample_gap_seconds"))
            if native:
                left = min(needed)-graph["max_sample_gap_seconds"]*1000-STEP_MS+1
                right = min(high, max(needed)+STEP_MS)+1
            try:
                rows,_,_,errors=fetch(client,graph,left,right,2000,0,request_semaphore=semaphore)
                requested = range(canonical_slot(left)[0], canonical_slot(right-1)[0]+STEP_MS, STEP_MS) if native else needed
                candidates=_choose(rows,requested,native=native)
                if errors:
                    error=str(errors[0].get('message','query failed'))[:180]
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}'[:180]
        with store.data_snapshot_lock(wait_seconds=30):
            have,_=_existing_slots_unlocked(store,first,last+STEP_MS)
            keep=candidates if graph.get("max_sample_gap_seconds") else [
                p for p in candidates if canonical_slot(p[0])[0] not in have]
            if keep:
                store._insert_points_unlocked(keep,query_hash,historical_backfill=True)
            have,unusable=_existing_slots_unlocked(store,first,last+STEP_MS)
            remaining=slots-have
        # Scheduling metadata lives in the ledger, not the pinned raw snapshot;
        # update it after releasing the cross-store lock.
        stamp=int(time.time()*1000)
        with store.ledger_write() as db:
            db.executemany('DELETE FROM repair_slots WHERE slot=?', ((t,) for t in have))
            updates=[]
            for t in remaining:
                count=by_slot[t][0]
                delay=(120,600,3600,21600,86400)[min(count,4)]
                reason='query_error' if error else 'unusable' if t in unusable else 'source_empty'
                updates.append((reason,stamp,stamp+delay*1000,t))
            if updates:
                db.executemany('''UPDATE repair_slots SET attempts=attempts+1,reason=?,last_attempt=?,due=?
                                  WHERE slot=?''',updates)
        return len(needed & have),error

    with ThreadPoolExecutor(max_workers=min(2,budget),thread_name_prefix='repair') as pool:
        results=list(pool.map(repair,groups))
    with store._connect(store.hot_path) as db:
        reasons=dict(db.execute('SELECT reason,count(*) FROM repair_slots GROUP BY reason'))
        due=db.execute('SELECT count(*) FROM repair_slots WHERE due<=?',(now,)).fetchone()[0]
    expected=(high-low)//STEP_MS+1
    missing=sum(reasons.values())
    return dict(start=low,end=high,expected=expected,full_scan=full,remaining=missing,
                ready=due,by_reason=reasons,requests_planned=len(groups),
                recovered=sum(n for n,_ in results),errors=[e for _,e in results if e],
                coverage_pct=round(100*(expected-missing)/expected,5))
