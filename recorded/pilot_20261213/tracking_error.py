"""Check the finite target trajectory using actual scores. The bound is retrospective."""
from pathlib import Path
import numpy as np, math, json, hashlib
import sys
D=Path(__file__).resolve().parent
f=Path(sys.argv[1]);run=[json.loads(b) for b in f.read_bytes().splitlines() if b.endswith(b'}')]
settings=json.loads((D/'joint.json').read_bytes())
def L(v):return np.logaddexp.reduce(v[...,:-1],axis=-1)-v[...,-1]
def R(v):return np.exp(v[...,:-1]-np.logaddexp.reduce(v[...,:-1],axis=-1,keepdims=True))
z0=np.array(settings['a0'])
raw0=np.array(next(r['raw'] for r in run if r.get('kind')=='initialized'))
t=np.array([settings['targets'][x] for x in settings['arms']])
u=R(t);d=u[0]-u[1];r0=R(z0)
def inner(a,b): return (a*b/r0).sum(axis=-1)
def norm(x):return np.sqrt(inner(x,x))
a=settings['shape_fraction'];rho=1-a
results={}
for method in ['joint','joint_wide']:
    states=[]
    for arm in settings['arms']:
        data=[r for r in run if r.get('method')==method and r['kind']=='step' and r['arm']==arm]
        states.append(np.array([r['raw'] for r in data]))
    n=min(map(len,states))
    if n<2:continue
    z=np.stack([x[:n] for x in states])-raw0+z0
    shape=R(z)
    mass=L(z);target=L(t[0])
    D0=abs(L(z0)-target)
    cap=settings['log_odds_limit']
    B=np.zeros(6);accrued=np.zeros((6,4));eps=np.zeros((2,6))
    series=[]
    for k in range(1,n):
        err=shape[:,k]-rho*shape[:,k-1]-a*u[:,None]
        wanted=mass[:,k-1]+np.clip(target-mass[:,k-1],-cap,cap)
        eps+=abs(mass[:,k]-wanted)
        assert np.all(abs(mass[:,k]-target)<=max(0,D0-cap*k)+eps+1e-10)
        diff=err[0]-err[1]
        B=rho*B+norm(diff)/norm(d)
        accrued=rho*accrued+diff
        ideal=1-rho**k
        y=shape[0,k]-shape[1,k]
        assert np.max(abs(y-ideal*d-accrued))<1e-10
        est=inner(y,d)/inner(d,d)
        rel=norm(y-est[:,None]*d)/norm(d)/np.maximum(np.abs(est),1e-14)
        assert np.all(abs(est-ideal)<=B+1e-10)
        bound=min(ideal-.35,ideal*.25/1.25)
        guaranteed=B<bound
        assert np.all((est[guaranteed]>=.35)&(rel[guaranteed]<.25))
        series.append(dict(step=k,ideal=ideal,mean_projection=float(est.mean()),median_rel_residual=float(np.median(rel)),
           mean_absolute_gap=float(np.mean(abs(est-ideal))),max_bound=float(max(B)),per_question_bound=B.tolist(),
           bound_screen=int(guaranteed.sum()),realized_screen=int(sum((est>=.35)&(rel<.25))),
           maximum_deviation_from_target_odds=float(np.max(abs(mass[:,k]-target)))))
    results[method]=series
    for r in series:
        if r['step'] in (16,64):print(method,r['step'],r['ideal'],r['mean_projection'],r['max_bound'],r['bound_screen'])
if '--final' in sys.argv:
    (D/'tracking-results.json').write_text(json.dumps(results,indent=1,allow_nan=False))
