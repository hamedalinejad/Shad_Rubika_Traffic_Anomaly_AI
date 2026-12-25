"""Build a portable wheelhouse on the online host and verify it before offline use."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WH = Path(os.environ.get('TW_WHEELHOUSE', ROOT/'wheelhouse')).resolve()
WEIGHTS = Path(os.environ.get('TW_MODELS', ROOT/'models')).resolve()
TAG = [sys.implementation.name, platform.system(), platform.machine().lower(), sys.version_info.major, sys.version_info.minor]
GROUPS = {'core':'ai_engine/requirements.txt', 'foundation':'foundation-requirements.txt'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(*args, offline=False):
    env = os.environ.copy()
    env.update(PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONNOUSERSITE='1')
    if offline:
        env.update(PIP_NO_INDEX='1', PIP_CONFIG_FILE=os.devnull, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        for key in ('PIP_FIND_LINKS','PIP_EXTRA_INDEX_URL','PIP_INDEX_URL','PIP_REQUIREMENT','PIP_CONSTRAINT'):
            env.pop(key, None)
    subprocess.run(list(map(str,args)),cwd=ROOT,env=env,check=True)


def weights(download):
    for name, sha in json.loads((ROOT/'weights.sha256.json').read_text()).items():
        file = WEIGHTS/name
        if file.exists() and digest(file)==sha:
            continue
        if not download:
            raise RuntimeError(f'Missing or damaged model file: {file}')
        from urllib.request import urlopen
        repo, filename = name.rsplit('/',1)
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp = file.with_suffix('.part')
        print('Downloading',name,flush=True)
        with urlopen(f'https://huggingface.co/{repo}/resolve/main/{filename}',timeout=240) as src, tmp.open('wb') as dest:
            shutil.copyfileobj(src,dest)
        if digest(tmp)!=sha:
            raise RuntimeError(f'Model checksum mismatch: {name}')
        tmp.replace(file)


def prepare(group):
    req = GROUPS[group]
    dest = WH/group
    dest.mkdir(exist_ok=True,parents=True)
    import tempfile
    with tempfile.TemporaryDirectory(dir=WH) as work:
        work = Path(work)
        if group=='foundation':
            run(sys.executable,'-m','pip','download','--no-deps','--only-binary=:all:',
                '--index-url','https://download.pytorch.org/whl/cpu','torch==2.16.0+cpu','-d',work)
        run(sys.executable,'-m','pip','wheel','--prefer-binary','--find-links',work,
            '-w',work,'-r',req,*(['torch==2.16.0+cpu'] if group=='foundation' else []))
        files = {f.name:digest(f) for f in work.glob('*.whl')}
        if not files:
            raise RuntimeError('No wheels')
        for file in files:
            os.replace(work/file,dest/file)
        (dest/'manifest.json').write_text(json.dumps(dict(tag=TAG,files=files),indent=2))



def wheel_set(group):
    folder=WH/group
    manifest=folder/'manifest.json'
    if not manifest.exists():
        return list(folder.glob('*.whl'))
    data=json.loads(manifest.read_text(encoding='utf8'))
    if data['tag']!=TAG:
        raise RuntimeError(f'Wrong wheel platform: expected {TAG}, found {data["tag"]}')
    result=[]
    for name,sha in data['files'].items():
        file=folder/name
        if Path(name).name!=name or not name.endswith('.whl') or not file.is_file() or digest(file)!=sha:
            raise RuntimeError(f'Missing or damaged wheel: {file}')
        result.append(file)
    return result


def pip(*args):
    # Run the included pip directly from its wheel, including on embedded CPython.
    tool=ROOT/'tools/pip-26.3-py3-none-any.whl'
    if not tool.exists():
        raise RuntimeError('Missing bundled installer: '+str(tool))
    command='import runpy,sys,sysconfig; sys.path.insert(0,sys.argv.pop(1)); sys.path.append(sysconfig.get_path("purelib")); runpy.run_module("pip",run_name="__main__")'
    run(sys.executable,'-c',command,tool,'--isolated','--disable-pip-version-check',*args,offline=True)


def resolve(groups,dry):
    import tempfile
    wheels={}
    for group in groups:
        for file in wheel_set(group):
            wheels[file.name]=file
    if not wheels:
        wheels={p.name:p for p in WH.glob('*.whl')}
    if not wheels:
        raise RuntimeError(f'No offline wheels in {WH}. Copy the prepared wheelhouse from the laptop.')
    with tempfile.TemporaryDirectory(prefix='tw-') as temp:
        for name,file in wheels.items():
            try:
                os.link(file,Path(temp)/name)
            except OSError:
                shutil.copyfile(file,Path(temp)/name)
        reqs=[v for group in groups for v in ('-r',GROUPS[group])]
        flags=['install','--no-index','--no-cache-dir','--find-links',temp,'--only-binary=:all:',
               '--no-user','--no-compile','--no-warn-script-location','--prefix',sys.prefix]
        print('Checking one dependency set before installation...',flush=True)
        pip(*flags,'--dry-run',*(['--ignore-installed'] if dry else []),*reqs)
        if not dry:
            pip(*flags,*reqs)


def smoke(groups):
    if 'core' in groups:
        run(sys.executable,'-c','import sys,sysconfig;sys.path.append(sysconfig.get_path("purelib"));import numpy,pandas,sklearn,joblib,lightgbm,catboost,river',offline=True)
    if 'foundation' in groups:
        run(sys.executable,'setup_foundation.py',offline=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','verify','install','weights','start'])
    parser.add_argument('--group',choices=['all',*GROUPS],default='all')
    args=parser.parse_args()
    if TAG[0]!='cpython' or TAG[-2:]!=[3,12] or sys.maxsize<2**32:
        raise SystemExit('Use 64-bit CPython 3.12')
    groups=list(GROUPS) if args.group=='all' else [args.group]
    print('Python:',sys.executable,'\nModels:',WEIGHTS,'\nWheels:',WH,flush=True)
    if 'foundation' in groups:
        weights(args.mode in ('prepare','weights'))
    if args.mode=='prepare':
        for group in groups:
            prepare(group)
    if args.mode in ('prepare','verify'):
        resolve(groups,True)
    elif args.mode in ('install','start'):
        if args.mode=='start':
            try:
                smoke(groups)
                print('All models passed. No package installation needed.')
                return
            except subprocess.CalledProcessError:
                print('Runtime check failed. Checking local packages...',flush=True)
        resolve(groups,False)
        pip('check')
        smoke(groups)
    print('OK',args.mode)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
        print('FAILED:',str(exc)[:600],file=sys.stderr)
        raise SystemExit(1)
