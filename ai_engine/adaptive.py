"""Per-signal, per-family rolling evaluation. No retrospective forecast is scored as live."""
import json
import math
import sqlite3
from ai_engine.durable import publish_json, read_head
import time
from contextlib import closing
import numpy as np

DAY = 86400000
STEP = 120000


def update(folder, origin, version, bands, actual, trained, training, context=None):
    folder.mkdir(parents=True, exist_ok=True)
    now = int(time.time()*1000)
    scores = []
    adjusted = []
    with closing(sqlite3.connect(folder/'quality.sqlite', timeout=2)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        columns = list(db.execute('PRAGMA table_info(history)'))
        migrate = bool(columns) and not any(r[1]=='raw_lo' for r in columns)
        if migrate:
            db.execute('ALTER TABLE history RENAME TO history_v1')
        db.execute("""CREATE TABLE IF NOT EXISTS history(
          origin INTEGER,h INTEGER,target INTEGER,version TEXT,issued INTEGER,
          lo REAL,l REAL,m REAL,u REAL,hi REAL,actual REAL,
          raw_lo REAL,raw_l REAL,raw_m REAL,raw_u REAL,raw_hi REAL,
          PRIMARY KEY(origin,h,version))""")
        if migrate:
            db.execute("""INSERT INTO history(origin,h,target,version,issued,lo,l,m,u,hi,actual)
                          SELECT origin,h,target,version,issued,lo,l,m,u,hi,actual FROM history_v1""")
            db.execute('DROP TABLE history_v1')
        db.execute('CREATE INDEX IF NOT EXISTS pending ON history(target) WHERE actual IS NULL')
        db.execute('DELETE FROM history WHERE origin<?',(origin-14*DAY,))
        pending = db.execute('SELECT DISTINCT target FROM history WHERE actual IS NULL AND target<=?',(origin,)).fetchall()
        db.executemany('UPDATE history SET actual=? WHERE target=? AND actual IS NULL',
                       [(actual[t],t) for t, in pending if t in actual and math.isfinite(actual[t]) and actual[t]>=0])
        adjusted,scores = compute(db,origin,version,bands,actual,context)
        for h,(raw,final) in enumerate(zip(bands,adjusted),1):
            db.execute("INSERT OR IGNORE INTO history VALUES(?,?,?,?,?,?,?,?,?,?,NULL,?,?,?,?,?)",
                       (origin,h,origin+h*STEP,str(version),now,*final,*raw))
    report = dict(origin=origin,updated=now,version=str(version),trained=trained,training=training,
                  horizons=scores,maturity=min(100,round(min((s['n'] for s in scores), default=0)*100/720)))
    try:
        publish_json(folder/'quality.json',report)
    except OSError as exc:
        print("Quality summary delayed",folder.parent.name,folder.name,type(exc).__name__,flush=True)
    return adjusted


def calibrate(root,sid,key,origin,version,bands,actual,trained,training,context=None):
    try:
        return update(root/'data'/'quality'/sid/key,origin,version,bands,actual,trained,training,context)
    except Exception as exc:
        print('Quality unavailable',sid,key,str(exc)[:160],flush=True)
        return bands


def seed(path, X, residual, targets):
    from ai_engine.river_online import _new_model,learn_residual,predict_correction,save_model
    from ai_engine.dual_models import river_feature_dict
    learner = _new_model()
    losses = np.zeros(3)
    count = 0
    for row,error,stamp in zip(X[-1440:],residual[-1440:],targets[-1440:],strict=True):
        if not math.isfinite(error) or abs(error)>.25:
            continue
        features = river_feature_dict({f'f{i}':v for i,v in enumerate(row)})
        if count>=60:
            losses += abs(error-np.array([0,.5,1])*predict_correction(learner,features))
        learn_residual(learner,features,float(error))
        last_learned = int(stamp)
        count += 1
    if count<120 or min(losses[1:])>=.99*losses[0]:
        return 0
    save_model(path,learner,count,last_learned)
    return float([0,.5,1][int(losses.argmin())])


def backfill(worker):
    from collector_v4.history_sync import sync_history
    from ai_engine.train_shadow import SERIES
    status = worker._read_worker_status()
    previous = int(status.get("timestamp_ms") or 0)
    elapsed = time.time()*1000-previous
    # Even a brief restart can cross a slot boundary. Sync skips valid slots.
    days = min(worker.days, max(1,math.ceil((elapsed+STEP)/DAY))) if previous else min(worker.days,28)
    for sid in SERIES:
        graph = worker.registry.get(sid)
        if not graph:
            continue
        try:
            summary = sync_history(graph['graph_id'],days,root=worker.root)
            from collector_v4.storage import write_json_atomic
            write_json_atomic(worker.output/('sync_'+graph['series_id']+'.json'),summary)
        except Exception as exc:
            print("History recovery deferred",str(exc)[:120],flush=True)


def catch_up(worker,sid,rows,impulses,report,*,context=None):
    from ai_engine.dual_models import model_artifact_path, predict_quantiles, river_feature_dict
    from ai_engine.river_online import load_model_state,save_model,learn_residual
    from ai_engine.model import _feature_vector
    ts = np.array([r['timestamp_ms'] for r in rows],dtype=np.int64)
    log = np.log1p([r['value'] for r in rows])
    from ai_engine.normal_context import build_context
    context = context or build_context(ts, (r['value'] for r in rows))
    clean_log = np.log1p(context.clean)
    # Prefer the actually issued feature vector when an interrupted settlement
    # is still in SQLite. Synthetic catch-up must not jump over that queue.
    waiting = worker.dual_state.pending_river_updates(sid)
    for key in ('lightgbm','catboost'):
        try:
            path = worker.online/f'river_{sid.lower()}_{key}_v5.joblib'
            learner,n,water = load_model_state(path)
            floor = max(water,int(report['trained_at_ms'])+STEP)
            stop = min([int(r["target_timestamp_ms"]) for r in waiting if r["model_key"] == key]
                       + list(context.pending) + [int(ts[-1])+STEP])
            indexes = [i for i in range(max(61,len(ts)-5040),len(ts))
                       if floor < ts[i] < stop and not impulses.get(int(ts[i]))
                       and not impulses.get((key,int(ts[i]))) and ts[i]-ts[i-61]==61*STEP]
            if not indexes:
                continue
            from ai_engine.generation_state import verify_candidate
            artifact = model_artifact_path(worker.output,sid,key,report)
            verify_candidate(artifact,report,sid,key)
            payload = worker._batch_payload(artifact)
            X = np.asarray([_feature_vector(ts,clean_log,i-1,None,context.raw,context) for i in indexes],dtype=np.float32)
            median = predict_quantiles(key,payload['models'],X)[.5]
            for i,x,pred in zip(indexes,X,median):
                features = river_feature_dict({f'f{j}':v for j,v in enumerate(x)})
                learn_residual(learner,features,float(log[i]-pred))
                n += 1
            save_model(path,learner,n,int(ts[indexes[-1]]))
        except Exception as exc:
            print("Catch-up unavailable",sid,key,type(exc).__name__,flush=True)


def quality(root):
    from collector_v4.grid import is_current
    now = int(time.time()*1000)
    def read(path):
        try:
            obj=json.loads(path.read_text('utf8'))
            return obj if isinstance(obj,dict) else {}
        except (ValueError,OSError):
            return {}
    worker=read(root/'data/ai_engine/dual_worker_status.json')
    report=read(root/'data/ai_engine/dual_training_report.json')
    for sid in ('SHAD_RUBIKA_SESSIONS','SHAD_RUBIKA_TRAFFIC'):
        for key in ('lightgbm','catboost','toto','chronos'):
            try:
                item = json.loads((root/'data'/'quality'/sid/key/'quality.json').read_text('utf8'))
            except (ValueError,OSError):
                item = {}
            if not isinstance(item,dict) or not isinstance(item.get('origin'),int):
                item = {}
            item.update(model=key,signal=sid.split('_')[-1],stale=bool(item.get('origin') and not is_current(item['origin'],now)))
            if key in ('toto','chronos'):
                state=read_head(root/'data/foundation'/sid/key)
                item['error']=state.get('status') not in ('ready','Stale') or bool(state.get('training_failed'))
                active=state.get('version')
                item['training']=bool(state.get('training'))
            else:
                state=(worker.get('series') or {}).get(sid) or {}
                item['error']=key in (state.get('model_errors') or {}) or state.get('status')=='failed'
                active=report.get('model_generation_id')
                item['training']=(worker.get('auto_training') or {}).get('status')=='running'
            if active and str(active)!=item.get('version'):
                for field in ('horizons','maturity','origin'):
                    item.pop(field,None)
                item['stale']=False
            yield item


def interval(root,sid,key,version):
    try:
        record = json.loads((root/'data'/'quality'/sid/key/'quality.json').read_text('utf8'))
        if str(version)!=record['version'] or time.time()*1000-record['updated']>900000:
            return DAY
        rows = record['horizons']
        if min(r['n'] for r in rows)<180:
            return DAY
        dev = np.mean([abs(r['coverage80']-.8) for r in rows])
        if dev>.12:
            return DAY//2
        if dev<.04:
            return DAY*2
    except (ValueError,TypeError,KeyError,OSError):
        pass
    return DAY


def memory_guard():
    import os
    if os.name!='nt':
        return
    import ctypes
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32),('total',ctypes.c_uint64),
                  ('available',ctypes.c_uint64),('rest',ctypes.c_uint64*5)]
    status=Status()
    status.length=ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        if status.load>=92 or status.available<768*1024*1024:
            raise RuntimeError('Training deferred: low free memory')


def benefit(store,sid,key):
    with store.connect() as db:
        rows=db.execute("""SELECT expected_log, river_correction_log, actual FROM candidate_forecasts
          WHERE series_id=? AND model_key=? AND actual IS NOT NULL AND impulse_excluded=0
          AND river_applied=1 AND target_timestamp_ms-forecast_origin_ms=120000
          ORDER BY target_timestamp_ms DESC LIMIT 360""",(sid,key)).fetchall()
    if len(rows)<60:
        return None
    pred,corr,y=np.asarray([tuple(row) for row in rows]).T
    corrected_error = pred - np.log1p(y)
    baseline_loss = np.sum(abs(corrected_error - corr))
    if baseline_loss <= 1e-10:
        return None
    return float(1 - np.sum(abs(corrected_error)) / baseline_loss)


def retain_compatible(output,previous,online,results):
    if previous.get("river_seed_source") != "calibration":
        return
    from ai_engine.generation_state import active_state
    from ai_engine.dual_state import DualStateStore
    from ai_engine.river_online import load_model_state,save_model
    old=active_state(output,previous)
    if not (old/'dual_comparison_v5.sqlite').exists():
        return
    store=DualStateStore(old/'dual_comparison_v5.sqlite')
    for result in results:
        sid=result['series_id']
        for key,meta in result['models'].items():
            if meta.get('decision')!='retained':
                continue
            gain=benefit(store,sid,key)
            name=f'river_{sid.lower()}_{key}_v5.joblib'
            if gain is None or gain<.01 or not (old/name).exists():
                continue
            learner,count,water=load_model_state(old/name)
            if count and water:
                save_model(online/name,learner,count,water)
                meta['river_transfer']='same_weights_verified_live'


def compute(db,origin,version,bands,actual=None,context=None):
    scores, adjusted = [], []
    recent = db.execute('''SELECT h,target,lo,l,m,u,hi,actual,raw_lo,raw_l,raw_m,raw_u,raw_hi FROM history WHERE origin>=?
        AND target<=? AND version=? ORDER BY origin DESC''',
        (origin-7*DAY,origin,str(version))).fetchall()
    groups = [[] for _ in bands]
    if context is None:
        from ai_engine.normal_context import build_context
        stamps = sorted(t for t in (actual or {}) if t<=origin)
        context = build_context(stamps,(actual[t] for t in stamps))
    excluded = context.blocked
    for h,target,*row in recent:
        if row[5] is None:
            row[5] = (actual or {}).get(target)
            if row[5] is None or not math.isfinite(row[5]) or row[5]<0:
                continue
        if h<=len(groups) and len(groups[h-1])<720:
            # Keep every actual for evaluation, omit guarded targets from the fit.
            if target in excluded and context.label(target, origin) != "EXPECTED_TREND":
                row[6] = None
            groups[h-1].append(row)
    for h,raw in enumerate(bands,1):
        rows = groups[h-1]
        a,b,m,c,d = map(float,raw)
        score = dict(step=h,n=len(rows))
        if rows:
            lo,l,mid,u,hi,y = np.asarray(rows,dtype=float)[:,:6].T
            score.update(mae=float(np.mean(abs(mid-y))),coverage80=float(np.mean((lo<=y)&(y<=hi))),
                         coverage50=float(np.mean((l<=y)&(y<=u))),width=float(np.mean(hi-lo)))
            raw_rows = [r for r in rows if r[6] is not None]
            score['raw_n'] = len(raw_rows)
            if len(raw_rows)>=60:
                lo,l,mid,u,hi = np.asarray(raw_rows,dtype=float)[:,6:].T
                y = np.asarray(raw_rows,dtype=float)[:,5]
                def scale(left,right,target):
                    widths = np.where(y<mid,mid-left,right-mid)
                    floor = np.maximum(1e-6,abs(mid)*1e-5)
                    ratio = abs(y-mid)/np.maximum(widths,floor)
                    valid = ratio[np.isfinite(ratio)]
                    n = len(valid)
                    if n < 60:
                        return 1.
                    rank = min(n,math.ceil((n+1)*target))-1
                    factor = float(np.clip(np.partition(valid,rank)[rank],.72,2.2))
                    return 1.+min(1.,n/360.)*(factor-1.)
                s,t = scale(l,u,.5),scale(lo,hi,.8)
                score.update(scale50=round(s,4),scale80=round(t,4))
                b,c = max(0,m-(m-b)*s),m+(c-m)*s
                a,d = max(0,min(b,m-(m-a)*t)),max(c,m+(d-m)*t)
        scores.append(score)
        adjusted.append([a,b,m,c,d])
    return adjusted,scores


def preview_bands(root,sid,key,origin,version,points,actual):
    file = root/'data'/'quality'/sid/key/'quality.sqlite'
    if not file.is_file() or len(points)!=10:
        return
    fields = ('lower_80','lower_50','expected','upper_50','upper_80')
    bands = [[r[k] for k in fields] for r in points]
    try:
        with closing(sqlite3.connect(file.resolve().as_uri()+'?mode=ro',uri=True,timeout=.5)) as db:
            adjusted,_ = compute(db,origin,version,bands,actual)
        for point,band in zip(points,adjusted):
            point.update(zip(fields,band))
    except sqlite3.Error:
        return


def river_gain(payload,count,store,sid,key):
    gain = payload.get('river_gain')
    if gain is None:
        gain = min(.5,count/400)
    if not gain or not count:
        return 0.
    delta = benefit(store,sid,key)
    if delta is None:
        return float(gain)
    return .15 if delta<-.01 else 1. if delta>.02 else .5
