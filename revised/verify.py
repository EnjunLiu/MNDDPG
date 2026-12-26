"""Independent checks on the runtime inputs, endpoints, point estimates and inference."""
from functools import lru_cache
import math
import csv
import numpy as np
from configuration import (C,TAB,OUT,DATA,PRIMARY,SINGLE,SEEDS,CASES,EP,CUT,FLEET,
                           METHODS,PPO_METHODS,SIZES,A,XI,loc,settings,js,digest,TRAIN)
from analysis import individual, parameter_table
from tracks import generate_tracks

def check_sequence(dst,n,run):
    """Independently replay per-seed orders and check every previous-actor factor."""
    ppo=run['ppo']
    assert ppo['epochs']==5 and ppo['minibatches']==2
    assert ppo['minibatches']*run['batch']==C['steps']
    expected=[]
    for seed in SEEDS:
        rng=np.random.default_rng([seed,91])
        expected.append([rng.permutation(n) for _ in TRAIN])
    with np.load(dst/'sequence.npz') as z:
        assert z['seeds'].tolist()==SEEDS
        np.testing.assert_array_equal(z['order'],np.stack(expected,axis=1))
        assert int(z['steps_per_actor'])==len(TRAIN)*ppo['epochs']*ppo['minibatches']
        prefix,delta=z['log_prefix'],z['log_ratio']
    assert prefix.shape==delta.shape==(len(TRAIN),len(SEEDS),n,C['steps'])
    assert np.isfinite(prefix).all() and np.isfinite(delta).all()
    assert np.all(prefix[:,:,0]==0.) and np.any(prefix[:,:,1:]!=0.)
    # Sum post/pre log ratios along the actual update order, excluding the current agent.
    totals=delta.cumsum(axis=2,dtype=np.float64)
    np.testing.assert_allclose(prefix[:,:,1:],totals[:,:,:-1],rtol=1.e-6,atol=1.e-5)
    with np.errstate(over='raise',invalid='raise',under='raise'):
        assert np.all(np.exp(totals.astype(np.float32))>0.)

def runtime(n,m):
    dst=loc(n,m)
    run=js(dst/'runtime.json')
    init=js(dst/'initial.json')
    cfg=settings(m)
    if n==FLEET and m=='MNDDPG':
        from runner import startup_velocities
        window=A['startup_window']
        with np.load(dst/'startup.npz') as z:
            assert z['episodes'].tolist()==EP[1:] and z['seeds'].tolist()==SEEDS
            samples,valid=z['samples'],z['valid']
            assert samples.shape==(len(TRAIN),len(SEEDS),n,n+n//2-1,2)
            assert valid.dtype==bool and valid.shape==samples.shape[:-1]
            assert np.isfinite(samples).all() and not samples[~valid].any()
            assert np.all(np.linalg.norm(samples,axis=-1)<=np.sqrt(.02)+1.e-9)
        velocity=startup_velocities(dst,SEEDS,window)
        assert not velocity[0].any()
        for e in EP[1:]:
            count=valid[:e].sum(axis=0)
            eq(velocity[e],samples[:e].sum(axis=0)/np.maximum(count[...,None],1))
    elif (dst/'startup.npz').exists():
        raise ValueError(f'Unexpected startup data for {n} {m}')
    assert init['seeds']==SEEDS and init['n']==n and len(init['sha256'])==64
    assert (dst/'actor_100.pt').stat().st_size>0
    with np.load(dst/'learning.npz') as trace:
        assert trace['seeds'].tolist()==SEEDS and trace['reward'].shape==(len(SEEDS),len(TRAIN))
        assert np.isfinite(trace['reward']).all()
    expected=dict(method=m,n=n,training_seeds=SEEDS,episodes=len(TRAIN),steps=C['steps'],targets=n//2,
        interaction_budget_per_seed=C['steps']*len(TRAIN),learning_rate_actor=cfg['rates'][0],
        learning_rate_critic=cfg['rates'][1],gamma=cfg['gamma'],target_tau=cfg.get('target_tau'),
        alpha=0 if m=='all_off' else cfg.get('mael_gain'),m3_gain=cfg.get('m3_gain'),
        noise_std=cfg.get('exploration_std'),actor_sigmoid=cfg['actor_sigmoid'],
        actor_head_scale=cfg['actor_head_scale'],training_reward_scale=cfg['reward_scale'],
        centroid_gain=0 if m in ('all_off','no_adjustment') else cfg['centroid_gain'],
        h='norm' if m in ('all_off','norm_reward') else 'flat')
    if m in ('MADDPG','M3DDPG'):
        expected.update(actor_teammate_source='replay')
    if m=='M3DDPG':
        expected.update(attack_direction='negative normalized gradient per teammate',
                        actor_attack_critic='online',td_attack_critic='target')
    if m in PPO_METHODS:
        assert run['ppo']['ratio_clip']==cfg['ppo_clip'] and run['ppo']['initial_log_std']==cfg['ppo_log_std']
        assert run['ppo']['epochs']==5 and run['batch']==15
        eq([run['ppo']['gae_lambda'],run['ppo']['entropy']],[.95,.01])
    if m=='HAPPO':
        expected.update(critic_model='centralized team state value',team_reward='mean of shaped ASV rewards',
                        actor_update='sequential PPO with prior-agent likelihood ratios',order_stream=91,
                        agent_order='independent permutation per seed and episode')
        check_sequence(dst,n,run)
        if cfg==settings('MAPPO'):
            # The same initialization, training layout, Gaussian draws and
            # disturbance stream must produce the same rollout before learning.
            ref=loc(n,'MAPPO')
            assert init==js(ref/'initial.json')
            with np.load(dst/'learning.npz') as h, np.load(ref/'learning.npz') as p:
                np.testing.assert_allclose(h['reward'][:,0],p['reward'][:,0],rtol=0,atol=1.e-6)
            with np.load(dst/'scores.npz') as h, np.load(ref/'scores.npz') as p:
                np.testing.assert_allclose(h['scores'][0],p['scores'][0],rtol=0,atol=1.e-6)
    if m=='MATD3':
        expected.update({k:cfg[k] for k in ('policy_delay','target_noise_std','target_noise_clip')})
    if m=='MASAC':expected.update(initial_temperature=cfg['sac_temperature']*cfg['reward_scale'])
    for k,val in expected.items():
        if k not in run or run[k]!=val:raise ValueError((n,m,k,run.get(k),val))
    assert run.get('training_execution_noise',{}).get('sigma',0)==cfg['execution_noise']
    if cfg['execution_noise']:assert run['training_execution_noise']['step_probability']==.5
    if 'critic_action_scale' in run:eq(run['critic_action_scale'],cfg['critic_action_scale'])
    eq(run.get('critic_value_head_initial_scale',1.),cfg['critic_value_init_scale'])
    if 'exploration_decay' in cfg:
        t=run['exploration_decay']
        eq([t['final_std'],t['final_episode']],cfg['exploration_decay'])
    else:assert not run.get('exploration_decay')
    midpoint,width,floor=cfg['actor_sigmoid']
    from scipy.special import expit
    x=expit((midpoint-np.arange(1,len(TRAIN)+1))/width)
    predicted=cfg['rates'][0]*(floor+(1.-floor)*(x-x[-1])/(x[0]-x[-1]))
    eq(run['actor_lr_by_episode'],predicted)
    boats,targets=generate_tracks(n,TRAIN)
    d=targets[:,0].mean((0,1))-boats.mean(0)
    bias=cfg['bias']*d/np.linalg.norm(d,axis=1,keepdims=True)
    eq(run.get('initial_command_bias_before_inverse_tanh',np.zeros_like(bias)),bias)
    if m in (*SINGLE,'all_off'):
        assert init['sha256']==js(loc(n,'MNDDPG')/'initial.json')['sha256']
    return run

KEYS=['base_return','nearest_target','lower_tail','paired_win_rate','attainment']
DIRECTION=np.array([1,-1,1,1,1])
endpoint_audit=[]
def rows(name):
    with (TAB/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def eq(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=0,atol=2e-10)
def raw(n,m,lag=0):
    dst=loc(n,m)
    with np.load(dst/('delay5.npz' if lag else 'scores.npz')) as z:
        assert z['seeds'].tolist()==SEEDS and z['cases'].tolist()==CASES and z['epochs'].tolist()==EP
        if lag:
            assert int(z['delay'])==lag and float(z['xi'])==(XI if m=='MNDDPG' else 0.)
        elif 'delay' in z:assert int(z['delay'])==0 and float(z['xi'])==0.
        values=z['scores']
    with np.load(dst/('endpoint5.npz' if lag else 'endpoint.npz')) as z:
        end=z['scores'][0]
        assert z['seeds'].tolist()==SEEDS and z['cases'].tolist()==CASES and z['epochs'].tolist()==[EP[-1]]
        assert int(z['delay'])==lag and float(z['xi'])==(XI if lag and m=='MNDDPG' else 0.)
        assert np.isfinite(end).all()
        if np.abs(values[-1]-end).mean((0,1)).max()>1.e-4:raise ValueError(f'CPU/GPU disagreement {dst}')
    if not lag:
        with np.load(dst/'first.npz') as z:
            assert int(z['seed'])==SEEDS[0] and int(z['layout'])==CASES[0]
            a=z['boats'];b=z['targets']
        rng=np.random.default_rng([n,CASES[0]])
        nominal=[[-1,k] for k in range(n//2)]+[[k,-1] for k in range(n//2)]
        eq(a[0],np.asarray(nominal)+rng.uniform(-.15,.15,(n,2)))
        tg=[[0,i] for i in range(1,n//4+1)]+[[i,0] for i in range(1,n//4+1)]
        if (n//2)%2:tg.append([1,1])
        eq(b[0],np.asarray(tg)+rng.uniform(-.15,.15,(n//2,2)))
        d=np.hypot(*(a[1:,:,None,:]-b[1:,None,:,:]).transpose(3,0,1,2))
        eq(end[0,0,1:],[d.min(-1).mean(),d.min(1).mean()])
    assert values.shape==(101,20,40,3) and np.isfinite(values).all() and end.shape==(20,40,3)
    assert len(set(row.tobytes() for row in values[-1]))==20
    cut=CUT[str(n)]
    r=values[-1,...,0]
    c=end[...,0]
    endpoint_audit.append(dict(boats=n,method=m,delay=lag,case_pairs=int(r.size),
        absolute_return_diff_max=float(abs(r-c).max()),absolute_return_diff_mean=float(abs(r-c).mean()),
        seed_attainment_disagreements=int(np.sum((r.mean(1)>=cut)!=(c.mean(1)>=cut)))))
    return values,end
def values_by_seed(x,others,level):
    # Input omits episode 0. Use sorting and integer win counts for an independent check.
    r=x[...,0]
    assert others.shape[0]==len(METHODS)-1 and others.shape[1:]==r.shape
    lowest=np.sort(r,axis=-1)[...,:8]
    beats=np.count_nonzero(r[None]>others,axis=(0,3))
    ties=np.count_nonzero(r[None]==others,axis=(0,3))
    win=100.*(beats+.5*ties)/(others.shape[0]*r.shape[-1])
    return np.stack((r.sum(-1)/40,x[...,1].sum(-1)/40,lowest.sum(-1)/8,
                     win,100.*(r.sum(-1)/40>=level)),axis=-1)
def sign_theory(d):
    w=int(np.count_nonzero(d>0));l=int(np.count_nonzero(d<0));t=len(d)-w-l
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return w,l,t,p
def correction(raw):
    adjusted={}
    md=0.
    for i,(k,val) in enumerate(sorted(raw.items(),key=lambda kv:kv[1])):
        md=min(1.,max(md,(len(raw)-i)*val))
        adjusted[k]=md
    return adjusted
@lru_cache(maxsize=1)
def bootstrap_weights():
    idx=np.random.default_rng(248500).integers(20,size=(20000,20))
    return np.stack([np.count_nonzero(idx==j,axis=1) for j in range(20)],axis=1)
def tests_check(spec,records,mapper):
    assert len(spec)==len(records)
    ps={key:sign_theory(delta)[3] for key,delta in spec.items()}
    corr=correction(ps)
    for r in records:
        k=mapper(r)
        v=spec[k]
        eq([r[j] for j in ('wins','losses','ties','p')],sign_theory(v))
        eq(r['holm_p'],corr[k]);eq(r['difference'],v.mean())
        # Recreate all 20,000 paired bootstrap means from weighted seed counts.
        sums=(bootstrap_weights()*v).sum(axis=1)
        eq([r['ci_low'],r['ci_high']],np.percentile(sums/20,[2.5,97.5]))
    return sum(p<.05 for p in corr.values())

def verify():
    if not __debug__:raise RuntimeError('Verification requires Python without -O')
    assert js(OUT/'data_signature.json')['config_sha256']==digest(C)
    configured=(*PRIMARY,*[(FLEET,m) for m in SINGLE])
    assert set(x.parent for x in DATA.glob('*/*/runtime.json'))=={loc(n,m) for n,m in configured}
    for n,m in configured:runtime(n,m)
    assert rows('table1')==list(parameter_table())
    endpoint_audit.clear()
    main={}; joints={}; summary=[]
    endpoints=[];lags={};recorded={(int(r['boats']),r['method'],r['metric']):r for r in rows('table2')}
    assert len(recorded)==len(SIZES)*len(METHODS)*len(KEYS)
    byseed={(int(r['boats']),r['method'],int(r['seed'])):r for r in rows('by_seed')}
    episodes={(int(r['boats']),int(r['episode'])):r for r in rows('curves')}
    summary_rows={int(r['boats']):r for r in rows('summary')}
    assert len(byseed)==len(SIZES)*len(METHODS)*len(SEEDS)
    assert len(episodes)==len(SIZES)*len(EP)
    for n in SIZES:
        level=CUT[str(n)]
        mat,ends=map(np.stack,zip(*(raw(n,m) for m in METHODS)))
        if n==4:lags[0]=mat
        mm=mat[:,1:];finals=mat[:,-1,...,0].mean((1,2))
        cpuvals=ends[...,0].mean((1,2))
        endpoints.append((n,int(np.argmax(finals)),int(np.argmax(cpuvals)),float(abs(cpuvals-finals).max())))
        yy=mat[...,0].mean((2,3))
        for j in range(101):
            z=episodes[n,j]
            eq([z[key] for key in METHODS],yy[:,j])
            eq([z[key+'_sd'] for key in METHODS],mat[:,j,...,0].mean(-1).std(1,ddof=1))
            eq(z['margin'],yy[0,j]-yy[1:,j].max())
            eq(z['rank'],1+sum(yy[:,j]>yy[0,j]))
        lead=np.all(yy[0,1:]>yy[1:,1:],axis=0)
        h=np.stack([values_by_seed(mm[i],np.delete(mm[...,0],i,axis=0),level).mean(0) for i in range(len(METHODS))])
        avg=h.mean(1);std=h.std(axis=1,ddof=1);canonical=avg*DIRECTION
        tr=summary_rows[n]
        count=int((canonical[0]>canonical[1:].max(0)).sum())
        eq([tr[k] for k in ('leads','last20_leads','final_rank','firsts','mn_avg','mn_end','margin')],
           [lead.sum(),lead[-20:].sum(),1+(finals>finals[0]).sum(),count,avg[0,0],finals[0],finals[0]-max(finals[1:])])
        rival=1+int(finals[1:].argmax())
        assert tr['best_opponent']==METHODS[rival]
        last=mat[:,-1,...,0].mean(-1)
        diff=last[0]-last[rival]
        eq([tr[k] for k in ('final_seed_wins','final_seed_losses','final_seed_ties')],sign_theory(diff)[:3])
        samples=(bootstrap_weights()*diff).sum(axis=1)/len(SEEDS)
        eq([tr['final_ci_low'],tr['final_ci_high']],np.percentile(samples,[2.5,97.5]))
        summary.append(dict(boats=n,firsts=count,leads=int(lead.sum()),last20=int(lead[-20:].sum()),
            final_rank=1+int((finals>finals[0]).sum()),top_gpu=METHODS[finals.argmax()],top_cpu=METHODS[cpuvals.argmax()],
            max_abs_diff_end_mean=float(abs(cpuvals-finals).max())))
        for j,m in enumerate(METHODS):
            eq([[byseed[n,m,s][k] for k in KEYS] for s in SEEDS],h[j])
            for i,k in enumerate(KEYS):
                r=recorded[n,m,k]
                eq([r['mean'],r['sd'],r['rank']],[avg[j,i],std[j,i],1+(canonical[:,i]>canonical[j,i]).sum()])
            if j:main[n,m]=h[0,:,0]-h[j,:,0]
    n1=tests_check(main,rows('return_tests'),lambda r:(int(r['boats']),r['baseline']))
    jt=rows('joint')
    joint_seeds={(int(r['delay']),r['variant'],int(r['seed'])):r for r in rows('joint_by_seed')}
    lags[5]=np.stack([raw(4,m,5)[0] for m in METHODS])
    for lag in (0,5):
        full=lags[lag][0,1:]
        dis=raw(4,'all_off',lag)[0][1:]
        ref=lags[lag][1:,1:,...,0]
        a,b=[values_by_seed(q,ref,CUT['4']).mean(0) for q in (full,dis)]
        for label,z in (('Enabled',a),('Disabled',b)):
            eq([[joint_seeds[lag,label,s][k] for k in KEYS] for s in SEEDS],z)
        for i,k in enumerate(KEYS):
            z=next(r for r in jt if int(r['delay'])==lag and r['metric']==k)
            eq([z[q] for q in ('enabled','enabled_sd','disabled','disabled_sd')],
               [a[:,i].mean(),a[:,i].std(ddof=1),b[:,i].mean(),b[:,i].std(ddof=1)])
            joints[lag,k]=DIRECTION[i]*(a[:,i]-b[:,i])
    n3=tests_check(joints,jt,lambda r:(int(r['delay']),r['metric']))
    for m in SINGLE:raw(FLEET,m)
    comp=individual()
    rec=rows('individual')
    assert len(comp)==len(rec)
    for truth,row in zip(comp,rec):
        for k in ('component','variant'):assert row[k]==truth[k]
        eq([row[k] for k in ('x','mean','sd')],[truth[k] for k in ('x','mean','sd')])
    audited={(q['boats'],q['method'],q['delay']) for q in endpoint_audit}
    required={(n,m,0) for n,m in configured}|{(n,m,A['joint_delay']) for n,m in PRIMARY if n==FLEET}
    assert len(endpoint_audit)==len(audited) and audited==required
    cpu_stats=dict(case_pairs=sum(q['case_pairs'] for q in endpoint_audit),
        seed_threshold_changes=sum(q['seed_attainment_disagreements'] for q in endpoint_audit),
        largest_single_return_difference=max(q['absolute_return_diff_max'] for q in endpoint_audit),
        largest_mean_absolute_return_difference=max(q['absolute_return_diff_mean'] for q in endpoint_audit),
        same_top_method=all(q['top_cpu']==q['top_gpu'] for q in summary))
    info=dict(training_groups=len(configured),training_seeds=len(SEEDS),evaluation_cases=len(CASES),
              main=summary,cpu_endpoint_check=cpu_stats,table2_cells=len(recorded),
              curves_checked=len(episodes),joint_cells=len(jt),component_points=len(comp),
              significant_return_tests=n1,significant_joint_tests=n3)
    print('Checked',len(configured),'groups,',len(recorded),'Table 2 cells,',len(episodes),'curve points,',
        len(jt),'joint contrasts,',len(comp),'component points,',cpu_stats['case_pairs'],'CPU endpoints.')
    return info
