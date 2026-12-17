
"""Follow-up diagnostic of realized vs predicted contrast steps. Uses only stored scores and actual accepted step telemetry."""
from pathlib import Path
import numpy as np
import json,math,hashlib,sys
D=Path(__file__).resolve().parents[1]
def obj(p):return json.loads(p.read_bytes())
out={'definition':'Sum of Euclidean prediction-error norms divided by sum of predicted step norms through accepted update 16. Uses the factor actually applied. Retrospective. No causality or out-of-sample prediction claim.','records':[]}
for k in ['qa','qb','ms16']:
    if k=='ms16' and '--final' not in sys.argv:r=obj(D/'live-ms16.json')
    else:r=obj(D/(k+'-results.json'))
    raw=(D/k/r['source']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['hash']
    events=[json.loads(l) for l in raw.splitlines()]
    for m in ['adam','joint']:
        for a in ['Wshape_low','hard_low']:
            track=[e for e in events if e.get('method')==m and e.get('arm')==a and e.get('kind')=='step' and e['step']<=16]
            if not track:continue
            n=len(track)-1
            if n<1:continue
            assert [e['step'] for e in track]==list(range(n+1))
            z=np.array([e['raw'] for e in track])
            db=np.diff(z[:,:,:4]-z[:,:,4:],axis=0)
            y=np.linalg.norm(db.reshape(n,24),axis=1)
            pred,meas,err=[np.array([e[key] for e in track[1:]]) for key in ['predicted_norm','measured_norm','linearization_error']]
            np.testing.assert_allclose(y,meas,rtol=2e-7,atol=1e-9)
            assert np.all(err>=abs(y-pred)-1.e-5) and np.all(err<=y+pred+1.e-5)
            rec=dict(block=k,method=m,arm=a,n=n,relative_error=float(err.sum()/pred.sum()),
                initial_error_ratio=float(err[0]/pred[0]),absolute_sum=float(err.sum()),predicted_sum=float(pred.sum()),
                actual_sum=float(y.sum()),max_cap_fraction=max(e['step_norm']/e['cap'] for e in track[1:]),
                min_backtrack=min(e['factor'] for e in track[1:]),first_step_observed=float(y[0]),
                first_step_predicted=float(pred[0]),step_cosines=((pred**2+y**2-err**2)/(2*pred*y)).tolist())
            if m=='joint':
                rec.update(gram_residual_max=max(e['geometry']['linear_residual'] for e in track[1:]),min_gram_eigenvalue=min(e['geometry']['min_eig'] for e in track[1:]))
            print(k,m,a,n,round(rec['relative_error'],6),round(rec['initial_error_ratio'],6),round(rec['max_cap_fraction'],4))
            out['records'].append(rec)
if '--final' in sys.argv:(D/'resume17/linearization.json').write_text(json.dumps(out,indent=2,allow_nan=False))
