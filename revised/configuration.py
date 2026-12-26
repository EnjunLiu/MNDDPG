"""One source of experiment inputs. Results and captured runtime metadata are read-only inputs to reporting."""
from pathlib import Path
import hashlib
import json
import os
import sys

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
CONFIG = CODE / 'config.json'
ACTIVE = ROOT / 'output' / 'chapter4'
STAGE = ROOT / 'output' / '.chapter4-stage'
OUT = STAGE if os.getenv('MNDDPG_STAGE') == '1' else ACTIVE
DATA = OUT / 'data'
TAB = OUT / 'tables'

def read(file):
    return file.read_text(encoding='utf-8-sig')

def js(file):
    return json.loads(read(file))

def sha(file):
    h = hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def write(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(file.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(file)

def digest(item):
    return hashlib.sha256(json.dumps(item,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def ids(start,count):
    return list(range(start,start+count))

C = js(CONFIG)
SIZES = tuple(C['sizes'])
SEEDS = ids(C['training_seed_start'], C['training_seed_count'])
CASES = ids(C['evaluation_case_start'], C['evaluation_case_count'])
TRAIN = ids(C['training_layout_start'], C['episodes'])
EP = list(range(C['episodes']+1))
CUT = C['thresholds']
A = C['ablation']
FLEET = A['boats']
XI = A['prediction_gain']
SIGMAS = A['noise_sigmas']
DELAYS = A['delays']
GAINS = A['comparison_gains']+[XI]
METHODS = ('MNDDPG','MADDPG','M3DDPG','MAPPO','MATD3','MASAC','HAPPO')
PPO_METHODS = ('MAPPO','HAPPO')
PRIMARY = tuple((n,m) for n in SIZES for m in METHODS + (('all_off',) if n==FLEET else ()))
SINGLE = ('norm_reward','no_adjustment')
SETTINGS={}
for name in METHODS:
    exploration = {} if name in (*PPO_METHODS,'MASAC') else C['deterministic_exploration']
    unique = C['methods'][name]
    if set(unique) & (set(exploration)|set(C['shared'])):
        raise ValueError('Duplicated shared setting in '+name)
    SETTINGS[name]={**C['shared'], **exploration, **unique}
def settings(name):
    return SETTINGS[name] if name in METHODS else SETTINGS['MNDDPG']
def loc(n, name):
    return DATA / str(n) / name
def validate():
    json.dumps(C,allow_nan=False)
    if not all(type(x) is int and x>=0 for x in SEEDS+CASES+TRAIN+DELAYS):
        raise ValueError('Seed, layout and delay IDs must be nonnegative integers')
    if (SIZES,FLEET,len(SEEDS),len(CASES),len(TRAIN),C['steps'])!=((4,6,8),4,20,40,100,30):
        raise ValueError('Expected the 4/6/8 ASV protocol with 20 seeds, 40 layouts and 100 x 30 training steps.')
    if len(set(SEEDS+CASES+TRAIN))!=len(SEEDS+CASES+TRAIN):
        raise ValueError('Overlapping seed, evaluation or training layout IDs')
    if set(C['methods'])!=set(METHODS) or set(CUT)!=set(map(str,SIZES)):
        raise ValueError('Check algorithms and thresholds')
    if not (SIGMAS[0]==0 and DELAYS[0]==0 and GAINS[0]==0 and A['joint_delay']==5 and 5 in DELAYS):
        raise ValueError('Missing zero control, or mismatched joint delay')
    if not all(x==sorted(set(x)) for x in [SIGMAS,DELAYS,GAINS]):
        raise ValueError('Use ascending distinct ablation coordinates')
    if not 0 < A['early_episodes'] <= C['episodes']:
        raise ValueError('Invalid early window')
    if type(A['startup_window']) is not int or not 1 <= A['startup_window'] <= C['steps']:
        raise ValueError('Invalid window for estimating initial velocities')
    if not (len(SIGMAS)>1 and len(GAINS)>1 and A['early_episodes']>1):
        raise ValueError('Curves need at least two measurements')
    if set(C['shared'])!={'actor_sigmoid','centroid_gain','execution_noise'} or set(C['deterministic_exploration'])!={'exploration_std','exploration_decay'}:
        raise ValueError('Unexpected fields in shared settings')
    mid,width,floor=C['shared']['actor_sigmoid']
    if not (1<mid<C['episodes'] and width>0 and 0<floor<1):
        raise ValueError('Invalid actor schedule')
    if not 0<=C['shared']['centroid_gain']<=1 or C['shared']['execution_noise']<0:
        raise ValueError('Invalid command noise or centroid gain')
    sigma,episode=C['deterministic_exploration']['exploration_decay']
    if min(sigma,C['deterministic_exploration']['exploration_std'])<0 or not (type(episode) is int and 1<episode<=C['episodes']):
        raise ValueError('Invalid exploration schedule')
    for m,v in SETTINGS.items():
        required={'rates','gamma','actor_head_scale','bias','critic_value_init_scale','reward_scale'}
        if m in PPO_METHODS:required.update({'ppo_log_std','ppo_clip'})
        else:required.update({'critic_action_scale','target_tau'})
        required.update({'MNDDPG':['mael_gain'],'M3DDPG':['m3_gain'],
                         'MATD3':['target_noise_std','target_noise_clip','policy_delay'],
                         'MASAC':['sac_temperature']}.get(m,[]))
        if set(C['methods'][m])!=required:raise ValueError(f'Check {m} fields: {set(C["methods"][m])^required}')
        if not (abs(v['bias'])<.1 and v['reward_scale']>0):
            raise ValueError(m+' initial command magnitude or training reward scale')
        if not 0 < v['gamma'] <= 1 or min(v['rates'])<=0 or len(v['rates'])!=2:
            raise ValueError(m+' rates or discount')
        if 'target_tau' in v and not 0<v['target_tau']<=1:raise ValueError(m+' target_tau')
    if type(SETTINGS['MATD3']['policy_delay'])!=int or SETTINGS['MATD3']['policy_delay']<1:raise ValueError('policy_delay')
    if SETTINGS['M3DDPG']['m3_gain']<0:raise ValueError('m3_gain')
    if min(SETTINGS['MATD3']['target_noise_std'],SETTINGS['MATD3']['target_noise_clip'],SETTINGS['MNDDPG']['mael_gain'])<0:
        raise ValueError('Invalid noise or MAEL step size')
    if SETTINGS['MASAC']['sac_temperature']<=0 or any(SETTINGS[m]['ppo_clip']<=0 for m in PPO_METHODS):
        raise ValueError('Invalid SAC temperature or PPO clipping parameter')
validate()
