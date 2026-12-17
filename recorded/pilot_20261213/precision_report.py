from pathlib import Path
import sys,json,hashlib,statistics
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'diagnostics_20261212'))
from geometry import analyze,lse,logit
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def obj(p):return json.loads(p.read_bytes())
f=Path(sys.argv[1]);file=Path(str(f).split('.py')[0]+'.py')
observed=rows(f)
conf=obj(D/'precision.json')
assert observed[0]['status']=='approved' and observed[1]['script']==hashlib.sha256(file.read_bytes()).hexdigest()
assert observed[1]['inputs']['banks']==obj(Path(str(file)+'.inputs.json'))['inputs']['banks']
assert observed[1]['inputs']['banks']['rows']==[q['row'] for q in conf['banks']]
q0=D.parent.parent/'rsi_rebuild_20261205/evidence/v04_heldout_dose_engineering/run/artifacts/H1/traces.jsonl'
q1=D.parent/'formal/mistral_controlled_holdout_4090/actual/artifacts/sgd/H1/traces.jsonl'
mfile=q1.parents[3]/'artifact-readback.json'
assert hashlib.sha256(q0.read_bytes()).hexdigest()==obj(D/'freeze.json')['previous']
assert any(x['local']==str(q1) and x['sha256']==hashlib.sha256(q1.read_bytes()).hexdigest() for x in obj(mfile)['files'])
arms=conf['arms']
R=obj(D.parent/'diagnostics_20261212/distance-results.json')['common']['radius']
rng=np.random.default_rng(261213)
bootstrap=rng.integers(0,6,size=(5000,6))
def path(z,i,q):
    full=analyze(z,np.log(q))
    z=np.array(z);g=lse(z[:,:-1])-z[:,-1]
    z-=z.mean(1)[:,None]
    dist=np.linalg.norm(z-z[0],axis=1)
    return dict(**full,id=i,efficiency=dist[-1]/full['length'],peak_over_R=dist.max()/R,first_norm=dist[1],
        path_over_R=full['length']/R,reversals=int((np.diff(g)>0).sum()))
def difference(a,b,k):
    x,y=[np.array([t[k] for t in p]) for p in [a,b]]
    return dict(diff=float(np.median(x)-np.median(y)),interval=np.quantile(np.median(x[bootstrap],1)-np.median(y[bootstrap],1),[.025,.975]).tolist(),
                per_question=(x-y).tolist())
out={'scope':'Matched H1 only. Bootstrap resamples question composition conditional on one fitted block; no population inference.',
     'arms':{},'source':str(f),'radius':R}
init=None
for arm in arms:
    points=[x for x in observed if x.get('kind')=='step' and x['arm']==arm]
    if len(points)<17:print('pending',arm,len(points));continue
    assert [x['step'] for x in points]==list(range(17))
    raw=np.array([r['raw'] for r in points]);z=raw-raw[0]+np.array(conf['a0'])
    if init is None:init=raw[0]
    else:assert np.array_equal(init,raw[0])
    assert np.allclose(z,np.array([x['z'] for x in points]),rtol=0,atol=1e-12)
    targets=np.exp(conf['targets'][arm]);q=sum(targets[:-1])
    ce=-(z-lse(z)[:,:,None])@targets
    assert np.allclose(ce.mean(1),[r['loss'] for r in points],rtol=1e-10)
    result={}
    for key,source in [('Qwen-FP32',q0),('Qwen-BF16',None),('Mistral-BF16',q1)]:
        prev=rows(source) if source else []
        measures=[]
        for pos,item in enumerate(conf['banks']):
            i=item['row']
            if source:
                pack=sorted([v for v in prev if v['arm']==arm and v['row']==i],key=lambda v:v['step'])
                assert [v['step'] for v in pack]==list(range(17))
                scores=np.array([v['adjusted_log_scores'] for v in pack])
                assert np.max(abs(scores[0]-np.array(conf['a0'])))<1e-10
            else:scores=z[:,pos,:]
            measures.append(path(scores,i,q))
        stats={k:statistics.median(t[k] for t in measures) for k in ('path_over_R','peak_over_R','efficiency','first_norm','reversals','final_mass')}
        result[key]={'traces':measures,'medians':stats,'hits':sum(t['hit'] is not None for t in measures)}
        print(arm,key,[round(float(v),4) for v in stats.values()],result[key]['hits'])
    for a,b in [('Qwen-BF16','Qwen-FP32'),('Mistral-BF16','Qwen-BF16')]:
        result[a+' minus '+b]=difference(result[a]['traces'],result[b]['traces'],'efficiency')
    out['arms'][arm]=result
if observed[-1].get('kind')=='completed' and len(out['arms'])==2:
    out['elapsed']=observed[-1]['elapsed'];out['peak_reserved_gib']=observed[-1]['peak_reserved_gib']
    out['status']='complete';out['verified_resets']=True;out['source_hash']=hashlib.sha256(f.read_bytes()).hexdigest()
    (D/'precision-results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
