"""Self-audit using independent scalar operations on the raw JSON stream.
No use of the optimizer's model, intermediate projections or logits."""
import json,math,statistics as S
from pathlib import Path
from collections import Counter,defaultdict
import sys,hashlib
h=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_bytes())
group=sys.argv[1]
assert group in ('qa','qb','ms16')
s=read(h/(group+'.json'))
file=h/(group+'-results.json' if '--final' in sys.argv else 'live-'+group+'.json')
res=read(file)
def rows(log):
    return [json.loads(b) for b in log.read_bytes().splitlines() if b.endswith(b'}')]
def sm(z):
    ex=[math.exp(v-max(z)) for v in z]
    return [v/math.fsum(ex) for v in ex]
def less(a,b):
    return [v-w for v,w in zip(a,b,strict=True)]
def dot(a,b):
    return math.fsum(v*w for v,w in zip(a,b,strict=True))
def norm(x):return math.sqrt(dot(x,x))
def agree(x,y,atol=3e-8):
    assert math.isclose(x,y,abs_tol=atol,rel_tol=1.e-7),(x,y)
def mean_center(x):return [v-S.mean(x) for v in x]
def audit_b():
    rec=rows(h/group/res['source'])
    if '--final' in sys.argv:assert rec[-1]['kind']=='completed'
    t={k:s['targets'][k] for k in s['arms']}
    z0=s['a0']
    r0=sm(z0[:-1]);desired=less(*(sm(t[k][:-1]) for k in s['arms']))
    metric=lambda x,y:math.fsum(i*j/v for i,j,v in zip(x,y,r0,strict=True))
    mass=math.fsum(sm(t[s['arms'][0]])[:-1])
    orig=next(t for t in rec if t.get('kind')=='initialized')
    dataset={}
    for event in rec:
        if event.get('kind')!='step':continue
        k=event['step'];arm=event['arm'];method=event['method']
        assert (method,arm,k) not in dataset
        scores=[]
        for v,w in zip(event['raw'],orig['raw'],strict=True):
            z=[q+u-v0 for q,u,v0 in zip(z0,v,w,strict=True)]
            scores.append((math.fsum(sm(z)[:-1]),sm(z[:-1])))
        dataset[method,arm,k]=scores
    estimates=[]
    for method,results in res['runs'].items():
        for key,e in results['paired'].items():
            k=int(key)
            ans=[dataset[method,a,k] for a in s['arms']]
            proj=[];errors=[];eq=[];observed=0;near=0;both=0
            for i,(x,y) in enumerate(zip(*ans,strict=True)):
                d=less(x[1],y[1]);scale=metric(d,desired)/metric(desired,desired)
                err=less(d,[v*scale for v in desired])
                proj.append(scale);agree(scale,e['per_question_fisher'][i])
                if scale!=0:errors.append(math.sqrt(metric(err,err)/metric(desired,desired))/abs(scale))
                eq.append(max(x[0],y[0])/min(x[0],y[0])<=1.1*math.exp(-2e-6))
                near+=max(x[0]/mass,mass/x[0],y[0]/mass,mass/y[0])<=1.1*math.exp(-1e-6)
                both+=all(min(dataset[method,arm,j][i][0] for j in range(k+1))<=4*mass*math.exp(-1e-6) for arm in s['arms'])
                observed+=max(x[0],y[0])<=4*mass*math.exp(-1e-6)
            agree(S.mean(proj),e['full']['projection'])
            if errors:agree(S.median(errors),e['full']['relative_residual_median'],1e-6)
            assert (both,observed,near,sum(eq))==(e['both_ever'],e['both_now'],e['both_near_Q'],e['equivalent'])
            if any(eq):agree(S.mean(v for v,flag in zip(proj,eq) if flag),e['eq_subset']['projection'])
            estimates.append((method,k))
    return dict(endpoints=estimates,source_sha256=res['hash'])
out=dict(joint=audit_b(),method='Principal self-audit, separate scalar implementation on raw scores. No independent review claim.')
print(group,len(out['joint']['endpoints']))
if '--final' in sys.argv:(h/(group+'-scalar-cross-check.json')).write_text(json.dumps(out,indent=2))
