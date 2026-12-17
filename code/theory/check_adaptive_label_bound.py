"""Exact rational checks for the common-history label-exposure bound."""

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path


def survival(length, adaptive):
    history = {0: Fraction(1)}
    for i in range(length):
        future = defaultdict(Fraction)
        for b_count, weight in history.items():
            tail = Fraction(1+(i+b_count)%4,80) if adaptive else Fraction(1,20)
            remaining = weight * (1-tail)
            future[b_count] += Fraction(7,10)*remaining
            future[b_count+1] += Fraction(3,10)*remaining
        history = future
    return sum(history.values())


def check():
    values=[]
    for steps in (1, 3, 6, 12, 24, 48, 128):
        lower=Fraction(19,20)**steps/2
        constant=survival(steps,False)/2
        adaptive=survival(steps,True)/2
        assert constant==lower and adaptive>=lower
        values.append({"steps":steps,"risk_lower_bound":float(lower),"disjoint_tail_risk_constant_q":float(constant),
                       "disjoint_tail_risk_adaptive_q":float(adaptive),"verified_using_exact_rationals":True})
    return {"status":"exact_common_history_check","maximum_conditional_tail_probability":.05,"rows":values}


def frozen_sign_paths():
    outcomes=[]
    for size in (3,5,10):
        u=[Fraction(1,size)]*size
        for q in (Fraction(1,200),Fraction(1,5000)):
            a=[q*v for v in u]
            b=a.copy()
            b[0]+=q/(3*size)
            b[1]-=q/(3*size)
            assert max(max(x,y)/v for x,y,v in zip(a,b,u,strict=True)) < 4*q
            trajectories=[]
            for target in (a,b):
                odds=u.copy()
                trace=[]
                while True:
                    total=sum(odds)
                    actual=[x/(1+total) for x in odds]
                    trace.append(actual)
                    if sum(actual) <= 4*q:
                        break
                    # eta = log(2)/2, so equal-sign tail odds are exactly halved.
                    assert all(x>y for x,y in zip(actual,target,strict=True))
                    odds=[v/2 for v in odds]
                trajectories.append(trace)
            assert trajectories[0]==trajectories[1]
            assert sum(abs(x-y) for x,y in zip(a,b,strict=True))>0
            outcomes.append({"tail_categories":size,"Q":float(q),"first_passage_step":len(trajectories[0])-1,
                             "different_target_tail_shapes":True,"training_trajectories_identical":True})
    return outcomes


if __name__=="__main__":
    output=Path(__file__).with_name("adaptive-label-exposure-verification.json")
    evidence=check()
    evidence["frozen_sign_paths_until_first_passage"]=frozen_sign_paths()
    output.write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    print(evidence["status"],len(evidence["rows"]))
