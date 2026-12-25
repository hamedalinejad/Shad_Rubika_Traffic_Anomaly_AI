"""The active report is the only commit point for artifacts and online state."""
import json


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
            directory = active_state(output,report)
            if not report.get('series'):
                return False
            for item in report['series']:
                for key in ('lightgbm','catboost'):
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
