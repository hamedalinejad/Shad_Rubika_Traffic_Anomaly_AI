"""Small bounded publication operations, shared by live readers and writers."""
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path


def replace(source, target):
    for delay in (.04, .08, .16, .32, .64, .8, None):
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if delay is None or (not isinstance(exc, PermissionError) and
                                 getattr(exc, 'winerror', None) not in (5, 32, 33)):
                raise
            time.sleep(delay)


def publish_json(path, data):
    path = Path(path)
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile('w', encoding='utf8', delete=False,
                                       dir=path.parent, prefix='.'+path.name+'.', suffix='.tmp')
    try:
        with file:
            file.write(body)
            file.flush()
            os.fsync(file.fileno())
        replace(file.name, path)
    finally:
        try:
            os.unlink(file.name)
        except OSError:
            pass


def read_head(folder):
    """Prefer the newest committed status, including a Windows-lock fallback."""
    candidates = []
    try:
        candidates.append(json.loads((folder/'status.json').read_bytes()))
    except (ValueError, OSError):
        pass
    dbfile = folder/'history.db'
    try:
        if dbfile.is_file():
            with closing(sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro', uri=True, timeout=.35)) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='head_status'").fetchone():
                    row = db.execute('SELECT payload FROM head_status WHERE id=1').fetchone()
                    if row:
                        candidates.append(json.loads(row[0]))
    except (ValueError,OSError,sqlite3.Error):
        pass
    return max((x for x in candidates if isinstance(x,dict) and isinstance(x.get('updated',0),int)),
               key=lambda x:x.get('updated',0), default={})


def head_event(folder, kind, message):
    """Only log transitions. Do not copy model tensors or paths to the journal."""
    try:
        out=folder.parents[1]/'foundation_events.jsonl'
        if out.exists() and out.stat().st_size>256*1024:
            replace(out, out.with_suffix('.previous.jsonl'))
        with out.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(timestamp_ms=int(time.time()*1000),kind=kind,
                signal=folder.parent.name,model=folder.name,detail=message),ensure_ascii=False)+'\n')
    except OSError:
        pass
    try:
        from system_log import log_event
        sid, model = folder.parent.name, folder.name
        severity = "warning" if str(kind) in {"training_failed", "forecast_gap"} or "unavailable" in str(kind) else "info"
        log_root = None
        for ancestor in Path(folder).resolve().parents:
            if ancestor.name.casefold() == "data":
                log_root = ancestor.parent
                break
        log_event(
            f"foundation_{kind}", graph_name=sid, series_id=sid, model=model,
            level=severity, source="foundation", message=f"{kind}: {str(message)[:500]}",
            signal=sid, detail=message, root=log_root,
        )
    except Exception:
        pass


_last = {}


def publish_head(path, data):
    folder=path.parent
    data = dict(data,updated=int(time.time()*1000))
    # The dashboard and logger use read_head(). A transaction on the existing
    # DB avoids repeatedly replacing a file while Windows readers have it open.
    mode = 'sqlite'
    try:
        body = json.dumps(data,allow_nan=False,separators=(',',':'))
        with closing(sqlite3.connect(folder/'history.db',timeout=3)) as db,db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute('CREATE TABLE IF NOT EXISTS head_status(id INTEGER PRIMARY KEY,payload TEXT NOT NULL)')
            db.execute('INSERT OR REPLACE INTO head_status VALUES(1,?)',(body,))
    except (ValueError,TypeError,OSError,sqlite3.Error) as exc:
        mode = 'json'
        data['publication_error'] = f'{type(exc).__name__} {getattr(exc,"winerror",None)}'
        try:
            publish_json(path,data)
        except (ValueError,TypeError,OSError,sqlite3.Error):
            mode='unavailable'
    state=(mode,data.get('status','unknown')[:120],data.get('version'),data.get('training_failed',False),
           data.get('checkpoint'),data.get('error'))
    if state!=_last.get(path):
        head_event(folder,'publication',dict(storage=mode,status=state[1],version=state[2],
                   training_failed=state[3],checkpoint=state[4],error=data.get('publication_error'),
                   error_stage=data.get('error_stage'),pipeline_error=data.get('error')))
        if mode!='sqlite':
            print('Foundation status',folder.parent.name,folder.name,mode,data.get('publication_error'),flush=True)
        _last[path]=state
    return mode!='unavailable'
