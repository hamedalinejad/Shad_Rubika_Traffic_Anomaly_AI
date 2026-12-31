# Embedded Python may exclude the script directory and installed packages.
import sys, sysconfig
from pathlib import Path
for directory in (str(Path(__file__).resolve().parent), sysconfig.get_path("purelib")):
    if directory not in sys.path:
        sys.path.insert(0, directory)

# Keep inference from starving the desktop when launched without the batch env.
import os as _os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_key, "2")

"""Local single-signal shadow forecasts and daily head fine-tuning."""
import argparse, os, shutil, uuid, math
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import time
import traceback
from pathlib import Path

from collector_v4.baseline_source import ROOT, load_v4_registry, read_live_rows, read_graph_revision_token
from collector_v4.grid import STEP_MS as STEP, DAY_MS, live_rows, is_current, timing
from ai_engine.generation_lock import generation_lock
from ai_engine.contracts import FOUNDATION_POLICY, FOUNDATION_PREFIX, SERIES
from ai_engine.graph_config import config as graph_config
from ai_engine.foundation import torch, Family, H, CONTEXT
from ai_engine.foundation_native import prepare_native, sampling_revision
from offline import WEIGHTS
from ai_engine.durable import publish_head as publish, replace as durable_replace, head_event
from system_log import log_event


def prepare(rows, now, *, context=None, clock=None, max_gap_seconds=0, breaks=()):
    if context is not None and clock is not None:
        points = rows
    else:
        if max_gap_seconds:
            from collector_v4.grid import interval_end
            rows = [{**r, "max_sample_gap_seconds": max_gap_seconds,
                     "baseline_slot_timestamp_ms": interval_end(r["timestamp_ms"])} for r in rows]
        points = live_rows(rows, now)
    if not points or not is_current(points[-1]['timestamp_ms'], now, *(clock or ())):
        raise ValueError('Waiting for current data')
    t = torch.tensor([p['timestamp_ms'] for p in points])
    y = torch.tensor([float(p['value']) for p in points], dtype=torch.float32)
    valid = torch.isfinite(y) & (y >= 0)
    from ai_engine.normal_context import build_context
    if max_gap_seconds and context is None:
        from collector_v4.grid import source_breaks
        breaks = set(breaks).union(source_breaks(points, max_gap_seconds))
    guard = context or build_context(t.tolist(), (p['value'] for p in points),
                                     breaks=breaks if max_gap_seconds else None, observations=points)
    context = torch.tensor(guard.clean,dtype=y.dtype)
    if max_gap_seconds:
        return prepare_native(t, y, context, guard, max_gap_seconds)
    grid = torch.full((CONTEXT,), float("nan"))
    offsets = (t[-1]-t)//STEP
    ok = valid & (offsets < CONTEXT)
    grid[CONTEXT-1-offsets[ok]] = context[ok]
    if grid.isnan().sum() > 8 or grid[-16:].isnan().any():
        raise ValueError('Waiting for 768 slots (max 8 gaps, last 16 complete)')
    size = CONTEXT+H
    windows = None
    if len(y) >= size:
        good = (t[size-1:]-t[:len(y)-size+1] == STEP*(size-1))
        if not valid.all():
            good &= valid.unfold(0, size, 1).all(1)
        # Reserve chronologically latest, disjoint target intervals for selection.
        # Include the exact upcoming two-minute slot in each available prior week.
        starts = torch.where(good)[0].tolist()
        if starts:
            timestamps = t.tolist()
            by_origin = {timestamps[i+CONTEXT-1]: i for i in starts}
            anchor = int(t[-1])
            weekly = [by_origin[anchor-w*7*DAY_MS] for w in range(1,7)
                      if anchor-w*7*DAY_MS in by_origin]
            nonoverlap = []
            for i in reversed(starts):
                if any(abs(i-w)<H for w in weekly):
                    continue
                if not nonoverlap or nonoverlap[-1]-i >= H:
                    nonoverlap.append(i)
            pool = sorted(nonoverlap + weekly)
            if len(pool) >= 16:
                count = min(160, len(pool), max(16, 3*int(len(pool)**.5)))
                reserve = min(36, max(8, count//4))
                recent = min(count-reserve-len(weekly), max(0, count//5))
                tail = max(reserve, reserve+recent)
                chosen = set(pool[-tail:]).union(weekly)
                candidates = [i for i in pool if i not in chosen]
                remaining = count-len(chosen)
                if remaining > 0:
                    idx = torch.linspace(0,len(candidates)-1,remaining).round().long().tolist()
                    chosen.update(candidates[j] for j in idx)
                indexes = torch.tensor(sorted(chosen), dtype=torch.long)
                samples = y.unfold(0, size, 1)[indexes]
                samples[:, :CONTEXT] = context.unfold(0,size,1)[indexes,:CONTEXT]
                # The cutoff precedes early stopping and the entire reserved block,
                # even if only a subset of the reserve is fresh at fit time.
                fit_count = len(indexes)-reserve
                stop_n = min(16, max(2, fit_count//6))
                cutoff = int(t[indexes[fit_count-stop_n-1]+size-1])
                weights = torch.tensor([[guard.weight(timestamps[i+CONTEXT+j], cutoff)
                                         for j in range(H)] for i in indexes.tolist()])
                windows = (samples, t[indexes+CONTEXT], reserve, weights)
    return int(t[-1]), grid[None], windows


def _sampling(path):
    sid = path.parent.name
    return sampling_revision(graph_config.profile(sid).max_sample_gap_seconds) if sid in SERIES else None


def restore(model, path):
    for filename in ('head.pt', 'head.previous.pt'):
        checkpoint = path / filename
        if not checkpoint.exists():
            continue
        try:
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            info = state['info']
            if not isinstance(info, dict) or not isinstance(info.get('trained'), int):
                raise ValueError('Missing training timestamp')
            if info.get("sampling") != _sampling(path):
                raise ValueError("Incompatible Foundation sampling policy")
            if not all(torch.isfinite(t).all() for t in state['head'].values()):
                raise ValueError('Invalid head weights')
            model.head.load_state_dict(state['head'], strict=True)
            return info, filename
        except Exception as exc:
            print('Checkpoint rejected', checkpoint, str(exc)[:160], flush=True)
    model.head.load_state_dict(model.base)
    return {}, 'base'


def _fresh(windows, info):
    samples, starts, reserve, _ = windows
    fresh = starts[-reserve:] > int(info.get("training_end", 0))
    measured = samples[-reserve:, CONTEXT:].isfinite().any(1)
    return int(fresh.sum()) if (fresh & measured).sum() >= 8 else 0


def fit(model, path, prepared, now):
    origin, x, windows = prepared
    prior, source = restore(model, path)
    samples, _, reserve, protected = windows
    fresh = _fresh(windows, prior)
    if fresh < 8:
        return prior
    started = time.monotonic()
    sampling = _sampling(path)
    if sampling:
        info = model.train_head(samples, reserve, protected, fresh=fresh)
        info["sampling"] = sampling
    else:
        info = model.train_head(samples, fresh, protected)
    info.update(fit_seconds=round(time.monotonic()-started, 3), fresh_windows=info["validation_windows"])
    retained = info["selected"] == "previous" and prior.get("version")
    info.update(trained=now, training_end=origin, policy=FOUNDATION_POLICY,
                version=prior["version"] if retained else uuid.uuid4().hex)
    json.dumps(info, allow_nan=False)
    tmp = path / 'head.tmp'
    torch.save(dict(head=model.snapshot(), info=info), tmp)
    candidate = torch.load(tmp, weights_only=True, map_location='cpu')
    model.head.load_state_dict(candidate['head'], strict=True)
    if not all(torch.isfinite(t).all() for t in candidate['head'].values()):
        raise ValueError('Nonfinite checkpoint')
    with torch.no_grad():
        model.predict(x)
    if source == 'head.pt':
        shutil.copyfile(path/'head.pt', path/'previous.tmp')
        durable_replace(path/'previous.tmp', path/'head.previous.pt')
    durable_replace(tmp, path/'head.pt')
    return info


def fit_private(name, path, prepared, now):
    # The live Family is shared across signals. Never mutate it from this thread.
    with generation_lock(path.parents[2]/"training_queue",wait_seconds=3600):
        from ai_engine.adaptive import memory_guard
        memory_guard()
        return fit(Family(name, WEIGHTS), path, prepared, now)


class TrainingQueue:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.jobs = {}
        self.retry = {}

    def poll(self):
        for path, job in list(self.jobs.items()):
            if job.done():
                del self.jobs[path]
                try:
                    job.result()
                    self.retry.pop(path, None)
                except Exception:
                    traceback.print_exc()
                    head_event(path,'training_failed',{'retry_seconds':900})
                    self.retry[path] = time.monotonic() + 900

    def schedule(self, name, path, prepared, now):
        if path not in self.jobs and time.monotonic() >= self.retry.get(path, 0):
            self.jobs[path] = self.pool.submit(fit_private, name, path, prepared, now)


def _settle_native(db, observations, origin, interruptions):
    """Plot the shortest actually issued horizon before receipt, once per observed bin."""
    from ai_engine.band_evidence import _receipt
    from bisect import bisect_right
    db.execute("""CREATE TABLE IF NOT EXISTS native_settled(
        t INTEGER PRIMARY KEY, lo REAL,l REAL,m REAL,u REAL,hi REAL,
        step INTEGER, generated INTEGER, version TEXT)""")
    # The primary key on horizons starts with origin. Restrict each lookup
    # to ten possible origins, including on late corrections and restarts.
    for row in reversed(observations):
        target = int(row["timestamp_ms"])
        if target < origin - H*STEP:
            break
        received = _receipt(row)
        if received is None or target > origin:
            continue
        boundary = bisect_right(interruptions, target)
        earliest = max(target-H*STEP, interruptions[boundary-1] if boundary else 0)
        db.execute("""INSERT OR IGNORE INTO native_settled
            SELECT target,lo,l,m,u,hi,step,generated,version FROM horizons
            WHERE origin BETWEEN ? AND ? AND target=? AND generated<?
            ORDER BY step ASC, generated ASC LIMIT 1""",
            (earliest, target-STEP, target, received))
    db.execute("DELETE FROM native_settled WHERE t < ?", (origin-100*DAY_MS,))


def archive(path, origin, now, preds, version, observations, *, context=None, shadow=None, residual=None,
            interruption=None):
    if len(preds) != H or any(len(row) != 5 or not all(math.isfinite(v) for v in row)
                               or row != sorted(row) for row in preds):
        raise ValueError('Invalid forecast shape or quantiles')
    with closing(sqlite3.connect(path/'history.db')) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS forecasts(t INTEGER PRIMARY KEY,lo REAL,l REAL,m REAL,u REAL,hi REAL)')
        db.execute('''CREATE TABLE IF NOT EXISTS horizons(
            origin INTEGER, target INTEGER, step INTEGER, version TEXT, generated INTEGER,
            lo REAL,l REAL,m REAL,u REAL,hi REAL, PRIMARY KEY(origin,step,version))''')
        db.executemany('INSERT OR IGNORE INTO horizons VALUES(?,?,?,?,?,?,?,?,?,?)',
                        [(origin, origin+i*STEP, i, version, now, *row)
                         for i, row in enumerate(preds, 1)])
        if context is not None and context.source_times:
            _settle_native(db, observations, origin, context.interruptions)
        if residual is not None:
            db.execute('''CREATE TABLE IF NOT EXISTS residual_shadow(
                origin INTEGER, target INTEGER, step INTEGER, version TEXT, generated INTEGER,
                lo REAL,l REAL,m REAL,u REAL,hi REAL, PRIMARY KEY(origin,step,version))''')
            db.executemany('INSERT OR IGNORE INTO residual_shadow VALUES(?,?,?,?,?,?,?,?,?,?)',
                           [(origin, origin+i*STEP, i, version, now, *row)
                            for i, row in enumerate(residual, 1)])
            db.execute('DELETE FROM residual_shadow WHERE origin < ?', (origin-100*DAY_MS,))
        previous = db.execute('SELECT MAX(t) FROM forecasts').fetchone()[0]
        first=db.execute('INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,?,?)', (origin+STEP,*preds[0])).rowcount
        db.execute('DELETE FROM forecasts WHERE t < ?', (origin-100*DAY_MS,))
        db.execute('DELETE FROM horizons WHERE origin < ?', (origin-100*DAY_MS,))
    gap = None
    if first:
        expected = previous
        if previous is not None and previous < origin and observations and observations[-1].get("max_sample_gap_seconds"):
            # A missing model origin only counts when its source interval had a real sample.
            expected = next((r["timestamp_ms"] for r in observations
                             if previous <= r["timestamp_ms"] < origin), None)
        if expected is not None and expected < origin:
            previous = expected
            from ai_engine.band_evidence import _receipt
            pair = {r["timestamp_ms"]: _receipt(r) for r in observations
                    if r["timestamp_ms"] in (previous, previous+STEP)}
            started, ended = pair.get(previous), pair.get(previous+STEP)
            window = ended-started if started is not None and ended is not None else None
            reason = ("origin_missing_in_snapshot" if previous not in pair else
                      "receipt_unknown" if window is None else
                      "no_receipt_window" if window <= 0 else "origin_not_published")
            gap = {'first_missing_ms': previous + STEP,
                       'last_missing_ms': origin, 'slots': (origin - previous) // STEP,
                       'expected_origin_ms': previous, 'actual_origin_ms': origin,
                       'published_ms': now, 'last_interruption': interruption,
                       'origin_received_ms': started, 'target_received_ms': ended,
                       'receipt_window_ms': window, 'reason': reason}
            head_event(path, 'forecast_gap', gap)
        from ai_engine.band_evidence import record
        record(path.parents[3],path.parent.name,path.name,origin,version,preds[0],observations,
               context=context, shadow=shadow, residual_shadow=residual[0][2] if residual else None,
               following=preds[1:])
    return gap


def weekly_inputs(context, origin):
    """Build once per signal. Each residual uses a prior-issued weekly estimate."""
    from ai_engine.legacy_context import normal_context
    raw = context.raw
    clean = dict(zip(raw, context.clean, strict=True))
    legacy, _ = normal_context(raw, (math.expm1(x) for x in raw.values()))
    legacy = dict(zip(raw, legacy))
    times = range(origin-(CONTEXT-1)*STEP, origin+STEP, STEP)
    old_grid = torch.tensor([[legacy.get(t, math.nan) for t in times]], dtype=torch.float32)
    future = [context.weekly(origin, origin+i*STEP) for i in range(1, H+1)]
    if any(p.matches < 2 or p.confidence < .4 for p in future):
        return old_grid, future, None
    residuals = []
    for t in times:
        p = context.weekly(t-STEP) if t in clean and t-STEP in raw else None
        residuals.append(math.log1p(clean[t])-p.expected if p and p.matches >= 2 else math.nan)
    grid = torch.tensor([residuals], dtype=torch.float32)
    if grid.isnan().sum() > 8 or grid[:, -16:].isnan().any():
        return old_grid, future, None
    return old_grid, future, grid


def _forecast(model, x, inputs, guarded):
    preds = model.predict(x)[0].T
    if inputs is None:
        return preds.tolist(), None, None
    legacy, future, residual = inputs
    # A bounded, horizon-dependent shift preserves quantile order. The
    # experimental signed residual forecast is never fed to the live learner.
    if not guarded:
        for i, p in enumerate(future):
            if p.confidence >= .6 and p.matches >= 2 and p.agreement >= .6:
                center = math.log1p(float(preds[i, 2]))
                limit = .015+.004*i
                shift = .5*p.confidence*max(-limit, min(limit, p.expected-center))
                preds[i] = torch.expm1(torch.log1p(preds[i])+shift).clamp_min(0)
    old_mid = alternative = None
    try:
        old_mid = float(model.predict(legacy)[0, 2, 0])
        if residual is not None:
            z = model.predict(residual, signed=True)[0].T
            expected = torch.tensor([p.expected for p in future])[:, None]
            restored = torch.expm1(z+expected).clamp_min(0)
            if torch.isfinite(restored).all():
                alternative = restored.tolist()
    except (ValueError, RuntimeError, OverflowError) as exc:
        print("Foundation shadow unavailable", model.name, str(exc)[:120], flush=True)
    return preds.tolist(), old_mid, alternative


def process(model, path, prepared, now, force=False, queue=None, actual=None, observations=(),
            *, context=None, inputs=None, interruption=None):
    origin, x, windows = prepared
    info, source = restore(model, path)
    sampling = _sampling(path)
    prefix = FOUNDATION_PREFIX + (sampling + ":" if sampling else "")
    duration = DAY_MS
    if actual is not None:
        from ai_engine.adaptive import interval
        duration = interval(path.parents[3],path.parent.name,model.name,
                            prefix + str(info.get("version") or info.get("trained", "base")))
    due = (windows is not None and (force or info.get("policy") != FOUNDATION_POLICY or now-info.get("trained", 0) >= duration)
           and _fresh(windows, info) >= 8)
    if due and (queue is None or force):
        info = fit(model, path, prepared, now)
        source = 'head.pt'
    with torch.no_grad():
        preds, shadow, residual = _forecast(model, x, inputs, context is not None and origin in context.blocked)
    version = prefix + str(info.get('version') or info.get('trained', 'base'))
    if actual is not None:
        from ai_engine.adaptive import calibrate
        preds = calibrate(path.parents[3],path.parent.name,model.name,origin,version,preds,actual,
                          info.get("trained"),bool(due or (queue and path in queue.jobs)),context=context,
                          observations=observations)
    gap = archive(path, origin, int(time.time()*1000), preds, version, observations,
                  context=context, shadow=shadow, residual=residual, interruption=interruption)
    if due and queue is not None and not force:
        queue.schedule(model.name, path, prepared, now)
    return dict(status='ready', origin=origin, info=info, future=preds, updated=now, last_gap=gap,
                sampling=sampling, observed_bins=int(x.isfinite().sum()), context_bins=CONTEXT,
                training_windows_available=windows is not None,
                checkpoint=source, version=version, residual_shadow=residual, legacy_input_mid=shadow,
                training=bool(queue and path in queue.jobs),
                training_failed=bool(queue and path in queue.retry))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--train', action='store_true', help='Force a single training and prediction pass')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root/'data/foundation'
    torch.set_num_threads(2)
    try:
        if _os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    print("Toto 2.0 + Chronos-3 Mini |", sys.executable, "|", WEIGHTS, flush=True)
    try:
        log_event("foundation_started", source="foundation_runner", root=root,
                  message="Foundation worker started", mode="once" if args.once else "train" if args.train else "service",
                  pid=os.getpid(), python=sys.executable, weights=str(WEIGHTS),
                  graph_names=[graph.get("graph_name") or sid
                               for sid, graph in load_v4_registry(root).items()])
    except Exception:
        pass
    messages = {}
    interruptions = {}
    last_gaps = {}
    models, done = {}, {}
    queue = None if args.train or args.once else TrainingQueue()
    with generation_lock(out):
        while True:
            if queue:
                queue.poll()
            failed = False
            try:
                registry = load_v4_registry(root)
            except Exception as exc:
                print("Registry unavailable", type(exc).__name__,flush=True)
                try:
                    log_event("foundation_registry_unavailable", source="foundation_runner",
                              level="error", root=root, message=f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass
                if args.once or args.train:
                    try:
                        log_event("foundation_stopped", source="foundation_runner",
                                  level="warning", root=root, reason="registry_unavailable")
                    except Exception:
                        pass
                    return 1
                time.sleep(15)
                continue
            for sid, graph in registry.items():
                if sid not in SERIES or not graph_config.profile(sid).foundation_models:
                    continue
                enabled = graph_config.profile(sid).foundation_models
                now = int(time.time()*1000)
                stage = "source"
                try:
                    clock = timing(graph)
                    sig = (read_graph_revision_token(graph, project_root=root, live_now_ms=now), clock)
                    if sig[0] and done.get(sid) == sig:
                        continue
                    observations = [r for r in read_live_rows(graph, root, now)
                                    if math.isfinite(float(r["value"])) and float(r["value"]) >= 0]
                    if not observations or not is_current(observations[-1]['timestamp_ms'], now, *clock):
                        raise ValueError('Waiting for current data')
                    stage = "preparation"
                    from ai_engine.normal_context import build_context
                    from collector_v4.grid import source_breaks
                    gap = graph_config.profile(sid).max_sample_gap_seconds
                    breaks = source_breaks(observations, gap)
                    context = build_context((r["timestamp_ms"] for r in observations),
                                            (r["value"] for r in observations), breaks=breaks if gap else None,
                                            observations=observations)
                    prepared = prepare(observations, now, context=context, clock=clock,
                                       max_gap_seconds=gap, breaks=breaks)
                    # The legacy weekly residual path assumes contiguous observations.
                    # Native weekly origins are sampled in the masked fitting set.
                    inputs = None if gap else weekly_inputs(context, prepared[0])
                    actual = {int(r["timestamp_ms"]):float(r["value"]) for r in observations
                              if r["timestamp_ms"]<=prepared[0]}
                except Exception as exc:
                    # A failed probe overwrites both status files. Retry even
                    # when the next successful snapshot has the old revision.
                    done.pop(sid, None)
                    if messages.get(sid) != str(exc):
                        print(sid, str(exc)[:240], flush=True)
                        for name in enabled:
                            head_event(out/sid/name, stage+'_unavailable', str(exc)[:180])
                        messages[sid] = str(exc)
                    for name in enabled:
                        path = out/sid/name
                        interruptions[path] = dict(stage=stage, at_ms=now, error=str(exc)[:180])
                        publish(path/'status.json', dict(status=stage+'_unavailable', error_stage=stage,
                                                         error=str(exc)[:180], updated=now))
                    failed = True
                    continue
                messages.pop(sid, None)
                success = True
                for name in enabled:
                    path = out/sid/name
                    try:
                        path.mkdir(parents=True, exist_ok=True)
                        if name not in models:
                            models[name] = Family(name, WEIGHTS)
                        status = process(models[name], path, prepared, now, args.train, queue, actual, observations,
                                         context=context, inputs=inputs, interruption=interruptions.get(path))
                        interruptions.pop(path, None)
                        if status.get("last_gap"):
                            last_gaps[path] = status["last_gap"]
                        status["last_gap"] = last_gaps.get(path)
                        status.update(lag_seconds=clock[0], grace_seconds=clock[1])
                        print(sid, name, status['origin'], status['checkpoint'], flush=True)
                    except Exception as exc:
                        traceback.print_exc()
                        try:
                            log_event("foundation_model_failed", source="foundation_runner",
                                      level="error", root=root,
                                      graph_name=graph.get("graph_name") or sid, series_id=sid,
                                      model=name, message=f"{type(exc).__name__}: {exc}"[:500],
                                      error_stage="model_pipeline")
                        except Exception:
                            pass
                        interruptions[path] = dict(stage='model_pipeline', at_ms=now, error=str(exc)[:180])
                        status = dict(status='model_failed', error_stage='model_pipeline',
                                      error=f'{type(exc).__name__}: {exc}'[:180], updated=now)
                        failed, success = True, False
                    if not publish(path/'status.json', status):
                        interruptions[path] = dict(stage='status_publication', at_ms=now)
                        failed, success = True, False
                if success:
                    done[sid] = sig
            if args.once or args.train:
                try:
                    log_event("foundation_stopped", source="foundation_runner",
                              level="info" if not failed else "warning", root=root,
                              reason="once_complete" if not failed else "once_failed")
                except Exception:
                    pass
                return int(failed)
            time.sleep(15)


if __name__ == '__main__':
    raise SystemExit(main())
