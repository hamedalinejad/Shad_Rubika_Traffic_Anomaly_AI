"""The active report is the only commit point for artifacts and online state."""
import json
import shutil
from contextlib import closing


def series_generation(report, sid):
    """A scoped publication can reference an earlier immutable candidate."""
    for item in report.get("series", []):
        if item.get("series_id") == sid:
            return item.get("model_generation_id") or report.get("model_generation_id")
    return None


def carry_series(output, previous, report, items, comparison, selected):
    """Copy untouched online rows while the publication lock excludes writers."""
    if not items:
        return
    old = active_state(output, previous)
    ids = tuple(item["series_id"] for item in items)
    stores = (
        (comparison, ("candidate_forecasts", "candidate_replay", "candidate_state")),
        (selected, ("forecasts", "model_state", "ai_events")),
    )
    for store, tables in stores:
        source = old / store.path.name
        if not source.is_file():
            raise RuntimeError(f"Missing online ledger: {source}")
        with closing(store.connect()) as db, db:
            db.execute("ATTACH DATABASE ? AS prior", (str(source),))
            for table in tables:
                # Schema migrations may have appended fields in a different order.
                previous_columns = {r[1] for r in db.execute(f"PRAGMA prior.table_info({table})")}
                columns = ",".join(f'"{r[1]}"' for r in db.execute(f"PRAGMA main.table_info({table})")
                                   if r[1] in previous_columns)
                db.executemany(f"INSERT INTO main.{table} ({columns}) SELECT {columns} "
                               f"FROM prior.{table} WHERE series_id=?", ((sid,) for sid in ids))
    for item in items:
        sid = item["series_id"]
        item["model_generation_id"] = series_generation(previous, sid)
        for key in item["models"]:
            if key not in ("lightgbm", "catboost"):
                raise ValueError(f"Unknown retained candidate: {key}")
            name = f"river_{sid.lower()}_{key}_v5.joblib"
            destination = comparison.path.parent / name
            destination.unlink(missing_ok=True)
            if (old / name).is_file():
                shutil.copyfile(old / name, destination)
        for field in ("artifact_integrity", "source_diagnostics", "data_load_seconds"):
            if sid in previous.get(field, {}):
                report[field][sid] = previous[field][sid]
        report["series"].append(item)


def active_state(output, report=None):
    if report is None:
        try:
            report = json.loads((output / 'dual_training_report.json').read_text('utf8'))
        except FileNotFoundError:
            return output
    if not report.get('isolated_state'):
        return output
    generation = report['model_generation_id']
    if not generation.isalnum():
        raise ValueError('Unexpected generation ID')
    directory = output / 'generations' / generation / 'online'
    for name in ('dual_comparison_v5.sqlite', 'ai_state_v5.sqlite'):
        if not (directory / name).is_file():
            raise RuntimeError('Incomplete online state for ' + generation)
    return directory


def recover(output):
    """Validate committed files on startup, never activate an uncommitted staging tree."""
    import hashlib
    from ai_engine.generation_lock import generation_lock
    from collector_v4.storage import write_json_atomic
    def valid(report):
        try:
            active_state(output,report)
            if not report.get('series'):
                return False
            for item in report['series']:
                if not item.get("models") or not set(item["models"]) <= {"lightgbm", "catboost"}:
                    return False
                for key in item["models"]:
                    meta = item['models'][key]
                    file = output/meta['model_file']
                    if not file.is_file():
                        return False
                    if meta.get('artifact_sha256'):
                        with file.open('rb') as stream:
                            digest = hashlib.sha256()
                            for block in iter(lambda:stream.read(1048576),b''):
                                digest.update(block)
                        if digest.hexdigest()!=meta['artifact_sha256']:
                            return False
            return True
        except (KeyError,OSError,RuntimeError,ValueError,TypeError):
            return False
    with generation_lock(output,wait_seconds=30):
        pointer = output/'dual_training_report.json'
        if not pointer.exists():
            return
        try:
            current = json.loads(pointer.read_text('utf8'))
        except ValueError:
            current = {}
        if not isinstance(current,dict):
            current = {}
        if valid(current):
            return
        candidates = [output/'last_good.json']
        if str(current.get('model_generation_id','')).isalnum():
            candidates.append(output/'generations'/current['model_generation_id']/'previous_report.json')
        for file in candidates:
            try:
                backup = json.loads(file.read_text('utf8'))
            except (OSError,ValueError):
                continue
            if valid(backup):
                write_json_atomic(pointer,backup)
                print('Recovered model generation',backup['model_generation_id'],flush=True)
                return
        # A damaged model must not make valid siblings unavailable.
        if isinstance(current,dict) and current.get("series"):
            try:
                active_state(output,current)
            except (KeyError,RuntimeError,ValueError):
                pass
            else:
                print("Incomplete generation: isolating invalid artifacts",flush=True)
                return
        pointer.replace(output/'invalid_report.json')

def verify_candidate(file,report,sid,key):
    meta = next((r for r in report.get("series",[]) if r.get("series_id")==sid),{})
    expected = meta.get("models",{}).get(key,{}).get("artifact_sha256")
    if expected:
        stat=file.stat()
        if digest(file,stat.st_size,stat.st_mtime_ns,stat.st_ino)!=expected:
            raise ValueError("Artifact checksum mismatch")


from functools import lru_cache


@lru_cache(maxsize=16)
def digest(file,size,mtime,inode):
    import hashlib
    h=hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576),b""):
            h.update(block)
    return h.hexdigest()
