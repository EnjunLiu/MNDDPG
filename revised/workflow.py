"""Integrity checks and transactional publishing for the sole Chapter 4 result."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from configuration import (
    ACTIVE, STAGE, OUT, C, CONFIG, ROOT, CODE, SIZES, METHODS, js, write, digest, sha,
)
from contextlib import contextmanager

PARENT=ROOT/'output'
PREVIOUS=PARENT/'.chapter4-previous'
MANIFEST='manifest.json'

def reject_link(path):
    if path.is_symlink() or path.is_junction() or path.resolve()!=path:
        raise RuntimeError(f'Unexpected link: {path}')

def guard(path):
    if path not in (ACTIVE,STAGE,PREVIOUS) or path.parent!=PARENT or PARENT.parent!=ROOT:
        raise ValueError(f'Out of bounds: {path}')
    reject_link(PARENT)
    reject_link(path)
    if path.exists() and not path.is_dir():raise NotADirectoryError(path)
    return path

def files(path):
    guard(path)
    if not path.is_dir():raise FileNotFoundError(path)
    for folder,dirs,names in os.walk(path,followlinks=False):
        for name in dirs+names:
            p=Path(folder)/name
            reject_link(p)
            if name in names:
                if not p.is_file():raise RuntimeError(f'Invalid result: {p}')
                yield p

def hashes(path):
    return {p.relative_to(path).as_posix():sha(p) for p in sorted(files(path)) if p!=path/MANIFEST}

def training_id():
    sources=[CODE/'configuration.py',CODE/'training.py']
    sources += [CODE / name for name in ['cuda_sim.py', 'evaluate_reference.py', 'gradients.py', 'happo.py', 'reference_env.py', 'reference_networks.py', 'runner.py', 'tracks.py', 'train_reference.py', 'twin_critics.py']]
    return digest({f.relative_to(CODE).as_posix():sha(f) for f in sources})

def report_id():
    names=['metrics.py','analysis.py','verify.py','plotting/chapter4.py','workflow.py']
    return digest({k:sha(CODE/k) for k in names})

def inputs():
    return dict(config_sha256=digest(C),engine_sha256=training_id())

def record_inputs():
    if digest(js(CONFIG))!=digest(C):raise RuntimeError('Configuration changed during execution')
    write(OUT/'data_signature.json',inputs())

def verify_files(path, *, current=True, require_report=True, allow_report_only=False):
    manifest=js(guard(path)/MANIFEST)
    if current and js(path/'data_signature.json')!=inputs():
        raise RuntimeError('Training settings or engine changed. Run revised/main.py run.')
    if current and require_report and manifest['report_sha256']!=report_id():
        raise RuntimeError('Report scripts changed. Run revised/main.py report.')
    expected=manifest['files']
    if allow_report_only and not (path/'data').exists():
        # A source checkout can contain the published report without local model files.
        # Allow full reconstruction only when the entire data tree is absent.
        expected={k:h for k,h in expected.items() if not k.startswith('data/')}
    actual=hashes(path)
    if expected!=actual:
        wrong=sorted(k for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k))
        raise RuntimeError('Result files changed: '+', '.join(wrong[:6]))
    return manifest

def inspect_pdf():
    import pymupdf as pdf
    names=[f'Fig_{stem}_{n}X{n//2}' for n in SIZES for stem in ('reward','trajectory')]
    names+=['Fig_ablation_'+x for x in ('h','mael_curve','prediction','convergence')]
    assert sorted(p.stem for p in (OUT/'figures').glob('*.pdf'))==sorted(names)
    for name in names:
        with pdf.open(OUT/'figures'/(name+'.pdf')) as doc:
            if len(doc)!=1 or not doc[0].get_drawings() or len(doc[0].get_text())<10:
                raise RuntimeError(f'Incomplete figure {name}')
            if name.startswith('Fig_reward_') and any(m not in doc[0].get_text() for m in METHODS):
                raise RuntimeError(f'Missing comparison method in {name}')

def report():
    from analysis import analyze
    from verify import verify
    from plotting.chapter4 import build
    if js(OUT/'data_signature.json')!=inputs():raise RuntimeError('Mismatched training inputs')
    analyze()
    info=verify()
    build()
    inspect_pdf()
    if js(OUT/'data_signature.json')!=inputs() or digest(js(CONFIG))!=digest(C):
        raise RuntimeError('Inputs changed during evaluation')
    write(OUT/MANIFEST,dict(report_sha256=report_id(),checks=info,files=hashes(OUT)))
    verify_files(OUT)

def check():
    from verify import verify
    if not (OUT/MANIFEST).exists():raise SystemExit("Run python revised/main.py run to generate results first.")
    manifest=verify_files(OUT)
    if manifest['checks']!=verify():raise RuntimeError('Mismatch with recorded statistics')
    inspect_pdf()
    print('OK:',OUT/'figures',flush=True)

def remove_temporary(path):
    """Delete only the two reserved work directories, never the published directory."""
    if path not in (STAGE,PREVIOUS):raise ValueError(str(path))
    guard(path)
    if not path.exists():return
    list(files(path))
    shutil.rmtree(path)

def publish():
    verify_files(STAGE)
    if guard(PREVIOUS).exists():raise RuntimeError('Unfinished replacement, check '+str(PREVIOUS))
    if guard(ACTIVE).exists():
        verify_files(ACTIVE,current=False,allow_report_only=True)
        ACTIVE.rename(PREVIOUS)
    try:
        guard(STAGE).rename(guard(ACTIVE))
        verify_files(ACTIVE)
    except BaseException:
        if ACTIVE.exists() and not STAGE.exists():guard(ACTIVE).rename(guard(STAGE))
        if PREVIOUS.exists() and not ACTIVE.exists():guard(PREVIOUS).rename(guard(ACTIVE))
        raise
    if PREVIOUS.exists():remove_temporary(PREVIOUS)
    print('Published',ACTIVE/'figures',flush=True)

def update(action):
    if OUT!=ACTIVE:raise RuntimeError('Invalid publication context')
    for path in [STAGE,PREVIOUS,ACTIVE]:guard(path)
    if PREVIOUS.exists():
        verify_files(PREVIOUS,current=False,allow_report_only=True)
        if not ACTIVE.exists():PREVIOUS.rename(ACTIVE)
        else:
            verify_files(ACTIVE,current=False)
            remove_temporary(PREVIOUS)
    if STAGE.exists():
        raise FileExistsError('Staging directory already exists. Check before retrying: '+str(STAGE))
    fresh=action=='retrain' or not (ACTIVE/'data').is_dir()
    if ACTIVE.exists():
        manifest=verify_files(ACTIVE,current=False,allow_report_only=True)
        if js(ACTIVE/'data_signature.json')!=inputs():fresh=True
        if not fresh and action=='run' and manifest['report_sha256']==report_id():
            check()
            return
    if action=='report' and fresh:
        raise RuntimeError('Training inputs differ. Run revised/main.py run to rebuild all groups.')
    initial=inputs()
    PARENT.mkdir(exist_ok=True)
    STAGE.mkdir()
    try:
        if not fresh:
            shutil.copytree(ACTIVE/'data',STAGE/'data')
            shutil.copyfile(ACTIVE/'data_signature.json',STAGE/'data_signature.json')
        command='import workflow; workflow.stage('+str(fresh)+')'
        subprocess.run([sys.executable,'-B','-u','-c',command],cwd=CODE,
                       env=dict(os.environ,MNDDPG_STAGE='1'),check=True)
        if inputs()!=initial or digest(js(CONFIG))!=digest(C):
            raise RuntimeError('Inputs changed while working. The active result was left untouched.')
        publish()
    finally:
        if STAGE.exists() and not PREVIOUS.exists():remove_temporary(STAGE)

def stage(fresh):
    if OUT!=STAGE or not guard(STAGE).is_dir():raise RuntimeError('No staging area')
    if fresh:
        from training import train_all
        before=inputs()
        train_all()
        if inputs()!=before:raise RuntimeError('Engine changed during training')
        record_inputs()
    report()

@contextmanager
def lock():
    cache=ROOT/'.cache'
    cache.mkdir(exist_ok=True)
    with (cache/'chapter4.lock').open('a+b') as stream:
        stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:raise RuntimeError('Another project command is running') from exc
        yield
