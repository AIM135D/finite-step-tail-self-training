"""CPU sensitivity on static PRM banks. No fitted language-model labels are inferred."""
import json,sys,math,hashlib,time
import numpy as np
from pathlib import Path
from collections import Counter
start=time.process_time()
D=Path(__file__).resolve().parent
W=D.parent
sys.path.insert(0,str(W/'experiments'))
from analyze_census import decode_scores,score_array,uniform_window,normalized
sys.path.insert(0,str(W))
from bcdf.budget import min_tail_for_fitting
C=W/'formal/census_recovered'
config=json.loads((C/'analysis-all-models.json').read_bytes())
summary=C/'three-model-census-recomputed.json'
assert hashlib.sha256(summary.read_bytes()).hexdigest()==json.loads((W/'pilot_20261213/prior-census-coverage.json').read_bytes())['sha256']
r=json.loads(summary.read_bytes())
assert r['steps']==16 and r['categorical_rate']==1.
banks={v['qid']:v for v in map(json.loads,Path(config['banks']).read_bytes().splitlines())}
prm=decode_scores(Path(config['prm_scores']))
assert len(banks)==1227
def auc(x,y):
    # Mann-Whitney, half credit to score ties.
    x=np.array(x);y=np.array(y,bool)
    if not y.any() or y.all():return None
    a=x[y]; b=np.sort(x[~y])
    wins=np.searchsorted(b,a,side='left')+np.searchsorted(b,a,side='right')
    return float(wins.mean()/(2*len(b)))
def stats(cases):
    labels=[x['failed'] for x in cases]
    return dict(eligible=len(cases),failed=sum(labels),passed=len(cases)-sum(labels),
        estimated_categorical_auc=auc([x['risk'] for x in cases],labels),minus_log_Q_auc=auc([-x['logq'] for x in cases],labels),
        predicted_pass=sum(x['risk']<=0 for x in cases),
        false_positive_certificate=sum(x['risk']<=0 and x['failed'] for x in cases))
out={'scope':'EXPLORATORY / NOVELTY UNVERIFIED. Static PRM hard-maximum reference law on unshifted, globally tempered five-reply banks. Uses a unique PRM head and IID pool size N. Not the eight-rollout empirical-slate test and not a neural model outcome.',
     'K':16,'eta':1.,'label':'categorical failure within 16 frozen-target logit SGD steps','observed_neural_AUC':None,
     'reason':'No K+1 neural observations linked to these frozen forecasts; an independent predictor cannot supply its own outcome labels.',
     'source_sha256':hashlib.sha256(summary.read_bytes()).hexdigest(),'models':{}}
for name,model in r['model_results'].items():
    scores=decode_scores(Path(config['policy_scores'][name]['locked_scores']))
    assert set(banks)==set(t['qid'] for t in model['data'])
    out['models'][name]={}
    for N in r['pool_sizes']:
        counts=Counter(); eligible=[]
        for row in model['data']:
            info=row['variant_outcomes'].get('process_reward',{}).get(str(N))
            if not info or info['status']!='measured':
                counts['no_output' if not info else info['status']]+=1;continue
            item=banks[row['qid']]; reward=score_array(prm,item,'prm_min_step_probability')
            prop=score_array(scores,item,'log_probability')/model['temperature']
            z=normalized(prop)
            assert np.argmax(reward)==info['head'] and np.sum(reward==max(reward))==1
            mask=np.arange(5)!=info['head'];s=float(np.exp(np.logaddexp.reduce(z[mask])))
            assert abs(np.log(s)-info['log_initial_tail'])<1e-10
            if not 0<s<1: counts['noninterior']+=1;continue
            logq=N*math.log(s)
            if math.log(s)<=math.log(4)+logq:counts['already_inside']+=1;continue
            if logq<math.log(1e-300):counts['too_small']+=1;continue
            q=uniform_window(z,reward,N,0.)
            assert abs(float(np.logaddexp.reduce(q[mask]))-logq)<1e-8 and abs(np.exp(q).sum()-1)<1e-8
            risk=min_tail_for_fitting(s,16,1.,'sgd')-math.exp(logq)
            hit=0
            for t in range(1,17):
                z=normalized(z+np.exp(q)-np.exp(z))
                if np.logaddexp.reduce(z[mask])<=math.log(4)+logq:
                    hit=t;break
            eligible.append(dict(qid=row['qid'],initial=s,logq=logq,risk=risk,category_hit=hit,failed=(hit==0)))
        assert len(eligible)+sum(counts.values())==1227
        cond=stats(eligible);assert not cond['false_positive_certificate']
        out['models'][name][str(N)]=dict(**cond,exclusion=counts,
           by_benchmark={key:stats([x for x in eligible if x['qid'].startswith(key+':')]) for key in ['gsm8k','math500']},rows=eligible)
        print(name,N,len(eligible),cond['failed'],cond['estimated_categorical_auc'],cond['minus_log_Q_auc'],dict(counts))
        assert time.process_time()-start<300
out['elapsed_cpu']=time.process_time()-start
(D/'natural-feasibility.json').write_text(json.dumps(out,indent=1,allow_nan=False))
