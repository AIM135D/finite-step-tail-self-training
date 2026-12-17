"""CPU-only checks of the actual D2 token inputs and calibrated CE algebra."""
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import ast
import json
import os
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="-1", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1")

import numpy as np

from bank import digest, read_json
from binding import CANDIDATE_SHA, D2_ROWS, load_inputs, validate_config
from objective import (LOG_PSTAR, PSTAR, Q_EXPECTED, adjusted, block_readout, measure, normalize, pair,
                       residual, target_record)


def independent_enumeration():
    ranks=np.arange(5)
    draws=np.indices((5,)*8,dtype=np.int8).reshape(8,-1).T
    weights=np.exp(ranks/4)
    windows=draws.max(axis=1,keepdims=True)-draws<=1
    choose=weights[draws]*windows
    choose/=choose.sum(axis=1,keepdims=True)
    probabilities=PSTAR[draws].prod(axis=1,keepdims=True)
    return np.bincount(draws.ravel(),weights=(probabilities*choose).ravel(),minlength=5)


def algebra(banks):
    rng=np.random.default_rng(7421)
    native=-500.+rng.normal(size=(6,5))*7.
    targets=[target_record(row,z) for row,z in zip(banks,native,strict=True)]
    enumeration=independent_enumeration()
    expected=targets[0]["calibrated"]
    error=float(np.max(np.abs(enumeration-np.exp(expected["log_target_W"]))))
    assert error<=3e-11 and abs(np.exp(expected["log_Q"])-Q_EXPECTED)<=1e-12
    assert len({tuple(r["targets"]["W"]) for r in targets})==len({tuple(r["targets"]["E"]) for r in targets})==1
    assert all(np.array_equal(normalize(adjusted(x,x)),LOG_PSTAR) for x in native)
    assert all(not residual(LOG_PSTAR,np.asarray(t["targets"]["pstar"])).any() for t in targets)
    assert all(r["calibrated"]["conditional_tv"]>=.10 and r["calibrated"]["complete_distribution_tv"]>=.005 for r in targets)

    # Shared linear score features give an independent first-order signed diagnostic.
    Jacobian=rng.normal(size=(6,5,3))
    w,e=[np.asarray([t["targets"][arm] for t in targets],dtype=np.float64) for arm in ("W","E")]
    gradients=[np.einsum("ij,ijk->k",np.exp(LOG_PSTAR)[None,:]-np.exp(q),Jacobian)/6 for q in (w,e)]
    direction=gradients[1]-gradients[0]
    eta=1e-6
    measured=[]
    for i,t in enumerate(targets):
        z=[native[i]-(Jacobian[i]@g)*eta for g in gradients]
        measured.append(pair(t,measure(z[0],t,"W"),measure(z[1],t,"E"),1e-10,1e-10))
    block=block_readout(measured)
    predicted=eta*float(direction@direction)
    relative=abs(block["weighted_block_inner_product"]-predicted)/predicted
    assert block["positive_block_above_replay_error"] and relative<1e-5
    return {"ordered_samples":len(np.indices((5,)*8,dtype=np.int8).reshape(8,-1).T),
            "window_probability_error_from_ordered_enumeration":error,"q":float(np.exp(expected["log_Q"])),
            "matching_log_tail_gap":expected["log_tail_mass_gap"],"matching_log_odds_gap":expected["log_tail_odds_gap"],
            "conditional_tv":expected["conditional_tv"],"full_tv":expected["complete_distribution_tv"],
            "shared_linear_first_step_predicted":predicted,"shared_linear_first_step_observed":block["weighted_block_inner_product"],
            "shared_linear_first_step_relative_error":relative,"structurally_valid_cpu_banks":6}


def torch_checks(banks):
    import torch
    from model import TokenLogLikelihood
    gen=torch.Generator().manual_seed(17)
    tokens=torch.randn(14,31,dtype=torch.float32,generator=gen,requires_grad=True)
    ids=torch.arange(14).reshape(-1,1)
    test=TokenLogLikelihood.apply(tokens,ids)
    g_token,=torch.autograd.grad(test,tokens)
    truth=torch.nn.functional.log_softmax(tokens.double(),dim=-1).gather(-1,ids).sum()
    ref_token,=torch.autograd.grad(truth,tokens)
    token_error=float((g_token-ref_token).abs().max())
    assert token_error<=1e-7 and abs(float((test-truth).detach()))<1e-11

    raw0=torch.arange(-605.,-600.,dtype=torch.float64)
    jac=torch.randn(5,9,dtype=torch.float64,generator=gen)
    theta=torch.randn(9,dtype=torch.float64,generator=gen,requires_grad=True)/10
    z=raw0+jac@theta
    a=(z-raw0)+z.new_tensor(np.log(PSTAR))
    q=torch.tensor(target_record(banks[0],raw0.numpy())["targets"]["W"],dtype=torch.float64)
    loss=-(torch.nn.functional.log_softmax(a,dim=0)*q.exp()).sum()
    held,=torch.autograd.grad(loss,theta,retain_graph=True)
    r=residual(normalize(a.detach().numpy()),q.numpy())
    residual_g,=torch.autograd.grad(z,theta,grad_outputs=z.new_tensor(r))
    relative=float(torch.linalg.vector_norm(held-residual_g)/torch.linalg.vector_norm(held))
    assert relative<=1e-10 and not torch.cuda.is_initialized()
    return {"torch_version":torch.__version__,"model_token_backward_max_absolute_error":token_error,
            "adjusted_retained_graph_relative_error":relative,"cuda_initialized":torch.cuda.is_initialized()}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--synthetic-only",action="store_true")
    args=parser.parse_args()
    directory=Path(__file__).resolve().parent
    settings=read_json(args.config)
    validate_config(settings,directory)
    for file in directory.glob("*.py"):
        ast.parse(file.read_text(encoding="utf-8"),str(file),feature_version=(3,10))
    start=perf_counter()
    if args.synthetic_only:
        banks=[{"row":row,"responses":[{"score":i/4,"weight":float(np.exp(i/4)),
                  "normalized_sha256":str(i)} for i in range(5)]} for row in D2_ROWS]
        inputs=None
    else:
        block,sequences,_,inputs=load_inputs(settings,directory,weights=False)
        banks=block["banks"]
        inputs["reply_ids_by_row"]={str(row["row"]):[x.response_sha for x in seqs]
                                   for row,seqs in zip(banks,sequences,strict=True)}
    output={"status":"cpu_only_verified","config_sha256":digest(args.config),"candidate_sha256":CANDIDATE_SHA,
            "python":sys.version,"numpy":np.__version__,"input_token_audit":inputs,
            "gradient_and_geometry":algebra(banks),"cuda_visible_devices":os.environ["CUDA_VISIBLE_DEVICES"]}
    if not args.synthetic_only:
        output["torch_cpu"]=torch_checks(banks)
        output["transformers"]=version("transformers")
        output["tokenizers"]=version("tokenizers")
    output["wall_seconds"]=perf_counter()-start
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
