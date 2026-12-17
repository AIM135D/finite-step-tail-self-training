"""Independent reconstruction from per-step raw scores. No GPU imports or training."""
from pathlib import Path
import sys,json,hashlib,math,statistics
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D.parent/'diagnostics_20261212'))
from geometry import analyze,lse,logit
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def near(a,b,tol=5.e-8):
    if not np.allclose(a,b,rtol=tol,atol=tol):raise ValueError((a,b))
def rel(x,y):
    return None if y==0 else float(x/y)
def cond(z):
    v=z[...,:-1]
    return np.exp(v-lse(v)[...,None])
def logmass(z):return lse(z[...,:-1])-lse(z)
def direction(d,y,weight):
    d=np.broadcast_to(d,y.shape)
    den=(d*d*weight).sum(-1)
    num=(d*y*weight).sum(-1)
    a=num/den
    res=np.sqrt(np.sum((y-a[:,None]*d)**2*weight,axis=1)/den)
    return dict(coef=a.tolist(),residual=[rel(e,abs(v)) for v,e in zip(a,res)],num=num,den=den)
def stats(p,use):
    ids=np.flatnonzero(use)
    if not len(ids):return None
    residuals=[p['residual'][i] for i in ids if p['residual'][i] is not None]
    return dict(n=len(ids),projection=float(p['num'][ids].sum()/p['den'][ids].sum()),
      median_projection=float(np.median(np.array(p['coef'])[ids])),
      relative_residual_median=statistics.median(residuals) if residuals else None,
      defined_relative_residual=len(residuals),positive=sum(p['coef'][i]>0 for i in ids))
def drift_ok(d,reference,which):
    v=np.asarray(d['ce'])-np.array(reference)
    assert len(v)==6 and np.all(np.isfinite(v))
    near(v,d['delta']);near(v.mean(),d['mean']);near(v.max(),d['worst'])
    t=cfg['safety']
    assert -1e-8<d['kl0'] and -1e-8<d['kl_last']
    if which=='shadow':
        return bool(v.mean()<=t['shadow_mean_ce_rise'] and v.max()<=t['shadow_worst_ce_rise'] and d['kl0']<=t['shadow_reference_kl'])
    return bool(v.mean()<=t['guard_mean_ce_rise'] and v.max()<=t['guard_worst_ce_rise'] and d['kl0']<=t['reference_kl'] and d['kl_last']<=t['previous_kl'])
logfile=Path(sys.argv[1]); strict='--final' in sys.argv
script=Path(str(logfile).split('.py')[0]+'.py')
data=[json.loads(b) for b in logfile.read_bytes().splitlines() if b.strip().endswith(b'}')]
assert data[0]['status']=='approved' and data[1]['kind']=='started' and data[1]['script']==sha(script)
frozen=read(Path(str(script)+'.inputs.json'));assert data[1]['inputs']==frozen['inputs']
group=logfile.name.split('_',1)[0]
assert group in ('qa','qb','ms16')
cfg=read(D/(group+'.json'))
import ast
embedded=next(line for line in script.read_text().splitlines() if line.startswith('cfg=json.loads('))
assert json.loads(ast.literal_eval(embedded[len('cfg=json.loads('):-1]))==cfg
groups=[set(x['row'] for x in cfg[g]) for g in ('banks','guard','shadow')]
assert len(set.union(*groups))==18 and not set.union(*groups).intersection(read(D/'freeze.json')['excluded'])
arms=cfg['arms']
initial=next(r for r in data if r.get('kind')=='initialized')
raw0=np.array(initial['raw']);z0=np.array(cfg['a0'])
target=[np.array(cfg['targets'][arm]) for arm in arms]
lq=logmass(target[0]);near(logmass(target[1]),lq,1.e-12)
t=math.log(4)+lq; q=float(np.exp(lq))
d=cond(target[0])-cond(target[1]);r0=cond(z0)
R=read(D.parent/'diagnostics_20261212/distance-results.json')['common']['radius']
out=dict(source=logfile.name,hash=sha(logfile),settings=sha(D/(group+'.json')),q=q,radius=R,
         gradient_checks=[r for r in data if r.get('kind')=='gradient_check'],runs={},observations=[])
assert all(g['relative_error']<3e-4 and g['sum_error']<5e-5 for g in out['gradient_checks'])
rng=np.random.default_rng(261213)
sample=rng.integers(0,6,(5000,6))
summaries={}
for method,n,scale in cfg['models']:
    records=[r for r in data if r.get('method')==method]
    if not records:continue
    summary={'arms':{},'paired':{}};out['runs'][method]=summary
    zarm=[];logs=[];effects={r['step']:r for r in records if r['kind']=='effective_update'}
    for arm in arms:
        a=[r for r in records if r.get('arm')==arm]
        seq=[r for r in a if r['kind']=='step']
        if not seq:continue
        end=next((r for r in a if r['kind']=='arm_end'),None)
        assert [x['step'] for x in seq]==list(range(len(seq))) and len(seq)<=n+1
        raw=np.array([x['raw'] for x in seq]);near(raw[0],raw0,1.e-8)
        z=z0+raw-raw0
        assert np.isfinite(z).all()
        zarm.append(z)
        logs.append(seq)
        path=0.;monitor=[];bl=[];numreject=0;failures=[];stored={};ratios=[]
        for x in a:
            if x['kind']=='reject':
                assert not drift_ok(x['guard'],initial['guard_ce'],'guard')
                numreject+=1
            if x['kind']!='step' or x['step']==0:continue
            cap=cfg['learning_rate']*scale*math.sqrt(initial['parameters'])
            near(x['cap'],cap)
            assert drift_ok(x['guard'],initial['guard_ce'],'guard')
            assert x['step_norm']<=cap*(1+2e-5) and x['factor'] in cfg['safety']['reductions']
            path+=x['step_norm'];near(path,x['path'])
            assert x['net']<=path+5e-6 and x['replay']<2e-4
            monitor.append(x['guard']['mean']);bl.append(x['guard']['kl0'])
            if x['predicted_norm']>1e-8:ratios.append(x['linearization_error']/x['predicted_norm'])
            if x['shadow']:
                s=x['shadow']
                assert drift_ok(s['obs'],initial['shadow_ce'],'shadow')==s['ok']
                if not s['ok']:failures.append(x['step'])
                stored[x['step']]=dict(mean_ce_delta=s['obs']['mean'],ppl_relative=math.expm1(s['obs']['mean']),max_ce_delta=s['obs']['worst'],kl0=s['obs']['kl0'],ok=s['ok'])
        if end:
            assert end['steps']==len(seq)-1 and numreject==end['backtracks']
            assert end['status'] in ('complete','guard_exhausted')
            if end['status']=='complete':assert end['steps']==n
            else:assert numreject>=5
            assert drift_ok(end['final_shadow']['obs'],initial['shadow_ce'],'shadow')==end['final_shadow']['ok']
            assert end['shadow_all_pass']==(len(failures)==0 and end['final_shadow']['ok'])
        lab=logmass(z)
        heights=[np.flatnonzero(col+1e-6<=t) for col in lab.T]
        hits=[int(x[0]) if len(x) else None for x in heights]
        paths=[analyze(z[:,i],lq) for i in range(6)] if len(seq)>1 else []
        if paths:assert hits==[r['hit'] for r in paths]
        summary['arms'][arm]=dict(steps=len(seq)-1,first=hits,paths=paths,median_S=float(np.median(np.exp(lab[-1]))),
            total_length=path,max_guard_mean=max(monitor,default=None),max_guard_KL=max(bl,default=None),
            shadow=stored,shadow_violations=failures,backtracks=numreject,status=end['status'] if end else 'running',
            elapsed=end['seconds'] if end else None,median_linearization_relative=statistics.median(ratios) if ratios else None)
    if len(zarm)!=2:continue
    for step in range(1,min(map(len,zarm))):
        p0,p1=[logmass(z[:step+1]) for z in zarm]
        eq=np.abs(p0[-1]-p1[-1])+2e-6<=math.log(1.1)
        both_near=np.maximum(abs(p0[-1]-lq),abs(p1[-1]-lq))+1e-6<=math.log(1.1)
        both=np.logical_and(np.min(p0,0)+1e-6<=t,np.min(p1,0)+1e-6<=t)
        at=np.logical_and(p0[-1]+1e-6<=t,p1[-1]+1e-6<=t)
        obs=cond(zarm[0][step])-cond(zarm[1][step])
        f=direction(d,obs,1./r0); e=direction(d,obs,np.ones_like(r0))
        full=stats(f,np.ones(6,bool))
        bs=f['num'][sample].sum(1)/f['den'][sample].sum(1)
        summaries[method,step]=bs
        out['observations'].append(dict(method=method,step=step,hits=int(both.sum()),equivalence=int(eq.sum()),near=int(both_near.sum()),
                                          a=full['projection'],residual=full['relative_residual_median'],masses=[float(np.median(np.exp(v[-1]))) for v in (p0,p1)]))
        if step not in cfg['eval_at'] and step!=min(map(len,zarm))-1:continue
        sub=stats(f,eq);rr=full['relative_residual_median']
        shadow_pass=all(all(row['shadow']['ok'] for row in series[1:step+1] if row.get('shadow')) for series in logs)
        enough=bool(both.sum()>=6 and eq.sum()>=5 and full['projection']>=.35 and rr is not None and rr<.25 and shadow_pass)
        summary['paired'][str(step)]=dict(step=step,both_ever=int(both.sum()),both_now=int(at.sum()),equivalent=int(eq.sum()),both_near_Q=int(both_near.sum()),
          medians=[float(np.median(np.exp(v[-1]))) for v in (p0,p1)],full=full,conditional_bootstrap95=np.quantile(bs,[.025,.975]).tolist(),
          eq_subset=sub,euclidean=stats(e,np.ones(6,bool)),eq_mask=eq.tolist(),per_question_fisher=f['coef'],
          residuals=f['residual'],shadow_pass=shadow_pass,screen= enough,weight_geometry=effects.get(step),
          fit_time=[sum(x['seconds'] for x in se[1:step+1]) for se in logs],path=[se[step]['path'] for se in logs])
        if step in (16,64):
            print(method,step,int(both.sum()),int(at.sum()),int(eq.sum()),int(both_near.sum()),round(full['projection'],5),round(rr,4) if rr is not None else None,shadow_pass,effects.get(step,{}).get('cosine'))
out['paired_contrasts']={}
for method,ref,step in [('joint','adam',16),('joint','adam',64),('joint','mass',64),('joint_wide','adam_wide',16),('joint_wide','joint',16)]:
    if (method,step) in summaries and (ref,step) in summaries:
        aa=out['runs'][method]['paired'][str(step)];bb=out['runs'][ref]['paired'][str(step)]
        delta=aa['full']['projection']-bb['full']['projection']
        out['paired_contrasts'][f'{method}-{ref}@{step}']=dict(delta=delta,conditional_interval=np.quantile(summaries[method,step]-summaries[ref,step],[.025,.975]).tolist())
if strict:
    assert data[-1]['kind']=='completed' and len(out['runs'])==len(cfg['models'])
    assert all(len(m['arms'])==2 and all(a['status']!='running' for a in m['arms'].values()) for m in out['runs'].values())
    out['completed_arms']=sum(a['status']=='complete' for m in out['runs'].values() for a in m['arms'].values())
    out['total_accepted_steps']=sum(a['steps'] for m in out['runs'].values() for a in m['arms'].values())
    out['elapsed_s']=data[-1]['elapsed'];out['peak_reserved_gib']=data[-1]['peak_reserved_gib']
    if '.paired17.' in logfile.name:
        assert group=='qb' and read(D/'resume17/overlap.json')['view_hash']==sha(logfile)
        out['elapsed_s']=None
        out['peak_reserved_gib']=max(x.get('peak_reserved_gib',0) for x in data)
        out['provenance']=read(D/'resume17/overlap.json')
    out['status']='verified_complete_log'
    dst=D/(group+'-results.json')
else:dst=D/('live-'+group+'.json')
dst.write_text(json.dumps(out,indent=2,allow_nan=False))
