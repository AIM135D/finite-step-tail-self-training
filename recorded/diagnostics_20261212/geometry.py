"""Exact log-odds identities, analytical counterexample, and realised paths. CPU only."""
from pathlib import Path
import json, math, hashlib, statistics
import numpy as np
here=Path(__file__).resolve().parent
audit=json.loads((here/'trajectory-results.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lse(x):return np.logaddexp.reduce(x,axis=-1)
def logit(s):return np.log(s)-np.log1p(-s)
def counter(s,beta=1.,eta=.01):
    # TAD v3 Eq. 3, N=1, K=1. Its Eq. 4 includes an extra CLM term.
    p=np.array([1-s,.9*s,.1*s])
    t=np.array([1-2*s,.2*s,1.8*s])
    assert np.argmax(t)==np.argmax(p)==0
    g=p-t
    g[1:]+=(beta/(2*s)-1)*(p[1:]*2-t[1:])
    assert np.allclose(g,[s,.8*beta-.9*s,-.8*beta-.1*s],atol=1e-13)
    z=np.log(p)
    def loss(v):
        pt=lse(v[1:])-lse(v)
        return -t[0]*(v[0]-lse(v))-2*s*pt-beta*(np.array([.1,.9])@(v[1:]-lse(v[1:])))
    numeric=[(loss(z+e*1e-5)-loss(z-e*1e-5))/2e-5 for e in np.eye(3)]
    assert max(abs(numeric-g))<1e-8
    def val(v):return np.exp(lse(v[1:])-lse(v))
    deriv=s*(1-s)*(1.82*s-.64*beta)
    assert deriv<0 and val(z-eta*g)<s
    assert abs((val(z-1e-5*g)-val(z+1e-5*g))/(2e-5)-deriv)<1e-8
    def change(direction):return float(val(z-eta*direction))
    return dict(s=s,q=2*s,beta=beta,eta=eta,grad=list(g),derivative=deriv,
        div_after=change(g),clm_head_plus_div_after=change(g+p-np.array([1.,0.,0.])),
        sign_after=change(np.sign(g)),adam_first_epsilon_1e8_after=change(g/(abs(g)+1e-8)))
def analyze(scores,logq):
    # No fixed-Jacobian model needed. Centering removes arbitrary score translations.
    z=np.array(scores);g=lse(z[:,:-1])-z[:,-1]
    lr=z[:,:-1]-lse(z[:,:-1])[:,None]
    r0=np.exp(lr[0])
    kl=(lr[0]-lr)@r0
    a=np.r_[-r0,1.]
    centered=z-z.mean(1)[:,None]
    progress=(centered-centered[0])@a
    error=float(np.max(abs((g[0]-g)-(progress-kl))))
    assert error<2e-11 and kl.min()>-1e-11
    path=np.cumsum(np.linalg.norm(np.diff(centered,axis=0),axis=1))
    D=g[0]-logit(4*math.exp(logq))
    needed=D/np.linalg.norm(a)
    assert D>0
    # Pins use epsilon on log S for certain passage. Impossibility uses strict nominal threshold.
    observed=-np.logaddexp(0.,-g)
    hit=np.where(observed+1e-6<=math.log(4)+logq)[0]
    if len(hit):assert path[hit[0]-1]+1e-10>=needed
    ceilings=float(np.max(progress))
    crossing=np.where(progress>=D)[0]
    if not len(hit):
        if path[-1]+1e-9<needed:kind='short_path'
        elif ceilings<D-1e-9:kind='low_projection'
        elif np.max(progress-kl)<D-1e-9:kind='conditional_KL_gap'
        else:kind='tolerance_limit'
    else:kind='passed'
    return dict(hit=int(hit[0]) if len(hit) else None,kind=kind,D=D,minimum_centered_length=needed,
        length=path[-1],length_ratio=path[-1]/needed,peak_linear_reduction=ceilings,
        final_projected=progress[-1],final_kl=kl[-1],final_reduction=g[0]-g[-1],final_mass=math.exp(observed[-1]),
        max_abs_identity_error=error)
if __name__=='__main__':
    out={'scope':'post-hoc realized paths; no natural AUC or causal estimate',
        'tad':[counter(s,b) for b in (1.,2.) for s in (.24,.1,.01,1e-4,1e-6,1e-8)],'models':{}}
    for model,base,blocks in [('Qwen','adamw_heldout/artifacts',4),('Mistral','mistral_controlled_holdout_4090/actual/artifacts/adamw',2)]:
        m={}
        for dose,names in [('low',['Wshape_low','hard_low']),('high',['W','E'])]:
            prior=json.loads((here/f'{model}-{dose}.json').read_bytes())
            byid={r['row']:r for r in prior}
            for pos,arm in enumerate(names):
                records=[]
                for j in range(1,blocks+1):
                    f=here.parent/'formal'/base/f'H{j}'/'traces.jsonl'
                    assert sha(f)==audit['inputs'][str(f.relative_to(here.parent))]
                    tr=[r for r in (json.loads(v) for v in f.read_bytes().splitlines()) if r['arm']==arm]
                    for rid in sorted(set(r['row'] for r in tr)):
                        subset=sorted((r for r in tr if r['row']==rid),key=lambda r:r['step'])
                        assert [r['step'] for r in subset]==list(range(17))
                        row=analyze([r['adjusted_log_scores'] for r in subset],subset[0]['log_q'])
                        assert row['hit']==byid[rid]['first'][pos]
                        records.append(dict(row=rid,block=j,**row))
                assert len(records)==blocks*6
                from collections import Counter
                summary=dict(classes=dict(Counter(r['kind'] for r in records)),
                             max_error=max(r['max_abs_identity_error'] for r in records),
                             medians={k:statistics.median(r[k] for r in records) for k in ('minimum_centered_length','length_ratio','final_projected','final_kl','final_reduction')})
                print(model,arm,summary['classes'],[round(v,4) for v in summary['medians'].values()])
                m[arm]=dict(summary=summary,rows=records)
        out['models'][model]=m
    (here/'geometry-results.json').write_text(json.dumps(out,allow_nan=False,indent=2))
