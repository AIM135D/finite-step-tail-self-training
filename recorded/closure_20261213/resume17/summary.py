"""Block-level validation. Resample the six questions *within* each independently fitted block.
Never impute an endpoint after a rejected proposal. Uses the same resampling indices per method."""
from pathlib import Path
import numpy as np
import json,statistics,sys,csv
D=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def calc(keys,method,K):
    cells=[]
    for k in keys:
        z=raw[k]
        r=z['runs'][method];v=r['paired'].get(str(K))
        if not v:return None
        rows=[]
        for q,arm in r['arms'].items():
            rec=readlines[k][method,q][:K+1]
            assert len(rec)==K+1 and all(t['step']==i for i,t in enumerate(rec))
            rises=[x['shadow']['obs']['mean'] for x in rec if x.get('shadow')]
            rows.append(dict(max_ce=max(rises),max_KL=max(x['shadow']['obs']['kl0'] for x in rec if x.get('shadow')),
                        final_ce=rises[-1],actual_path=rec[-1]['path'],wall=sum(x['seconds'] for x in rec[1:])))
        cells.append(dict(name=k,stats=v,rows=rows))
    full=[c['stats'] for c in cells]
    coef=np.array([q['per_question_fisher'] for q in full])
    eq=np.array([q['eq_mask'] for q in full])
    rr=np.array([q['residuals'] for q in full])
    assert all(np.isfinite(coef.ravel())) and np.all(np.isfinite(rr.astype(float)))
    near=sum(c['both_near_Q'] for c in full)
    hit=sum(c['both_ever'] for c in full)
    now=sum(c['both_now'] for c in full)
    pairs=sum(c['equivalent'] for c in full)
    assert int(eq.sum())==pairs and np.max(abs(coef.mean(1)-[v['full']['projection'] for v in full]))<1e-9
    rng=np.random.default_rng(261213)
    ii=rng.integers(0,6,(5000,len(keys),6))
    values=coef[np.arange(len(keys))[None,:,None],ii].mean((1,2))
    agg=lambda k:[v[k] for c in cells for v in c['rows']]
    return dict(n=coef.size,passed=hit,at_endpoint=now,equivalent=pairs,near=near,projected=float(coef.mean()),positive=int((coef>0).sum()),
       per_question=coef.ravel().tolist(),conditional_CI=np.quantile(values,[.025,.975]).tolist(),median_relative=float(np.median(rr)),
       projected_eq=float(coef[eq].mean()) if pairs else None,residual_eq=float(np.median(rr[eq])) if pairs else None,
       max_ce=max(agg('max_ce')),max_KL=max(agg('max_KL')),avg_final_ce=float(np.mean(agg('final_ce'))),
       shadow=all(v['shadow_pass'] for v in full),seconds=sum(agg('wall')),mean_path=float(np.mean(agg('actual_path'))),
       mean_cosine=float(np.mean([v['weight_geometry']['cosine'] for v in full])) if all(v['weight_geometry'] for v in full) else None,bootstrap=values)
raw={};readlines={}
for key in ['qa','qb','ms16']:
    f=D/(key+'-results.json')
    if key=='qb' and not f.exists():
        f=D/'live-qb.json'
    if not f.exists():continue
    raw[key]=read(f)
    if f.name.startswith('live-'):
        assert key=='qb' and raw[key]['runs']['joint']['paired']['16']['step']==16
        assert '64' not in raw[key]['runs']['joint']['paired']
        raw[key]['partial']=True
    else:assert raw[key]['status']=='verified_complete_log'
    rr=[json.loads(x) for x in (D/key/raw[key]['source']).read_bytes().splitlines()]
    c=read(D/(key+'.json'))
    readlines[key]={(m,a):[e for e in rr if e.get('method')==m and e.get('arm')==a and e.get('kind')=='step'] for a in c['arms'] for m,_,_ in c['models']}
    same=read(D/'qa.json')
    for name in ['targets','a0','steps','rank','seed','betas','learning_rate','safety','log_odds_limit','regularizer','weight_decay','shape_fraction']:
        assert c[name]==same[name],(key,name)
out={}
for tag,ks in [('qa',['qa']),('qb',['qb']),('Qwen',['qa','qb']),('Mistral',['ms16'])]:
    if not all(k in raw for k in ks):continue
    for k in [16,64]:
        if tag=='Mistral' and k==64:continue
        title=tag+'-'+str(k)
        a,b=[calc(ks,t,k) for t in ['adam','joint']]
        if a and b:
            contrast=dict(delta=b['projected']-a['projected'],interval=np.quantile(b['bootstrap']-a['bootstrap'],[.025,.975]).tolist())
            print(title,'delta',round(contrast['delta'],5),'CI',np.round(contrast['interval'],5))
        else:contrast=None
        for t in (a,b):
            if t:t.pop('bootstrap')
        out[title]=dict(adam=a,joint=b,contrast=contrast)
(D/'heldout.json').write_text(json.dumps(out,indent=2,allow_nan=False))
with (D/'heldout.csv').open('w',newline='') as fp:
    w=None
    for key,d in out.items():
        for method in ['adam','joint']:
            z=d.get(method)
            if not z:continue
            row=dict(block=key,method=method,**{k:v for k,v in z.items() if k!='per_question'})
            if w is None:w=csv.DictWriter(fp,fieldnames=list(row.keys()));w.writeheader()
            w.writerow(row)
