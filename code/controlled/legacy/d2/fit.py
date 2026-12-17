"""Approved D2 full-parameter W/E fit with a shared calibrated origin."""
from datetime import datetime, timezone
from importlib.metadata import version
from math import exp, fsum, log, sqrt
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter
import json
import os
import platform
import shutil
import sys

import numpy as np
import torch

from bank import atomic_output, digest, json_bytes, read_json, require
from binding import CANDIDATE_SHA, D2_STEPS, load_inputs
from model import (ModelState, accumulate, check_memory, configure_precision, gradient_comparison,
                   load_qwen, score_block, sequence_score)
from objective import (CHECKPOINTS, ETA_GRID, LOG_PSTAR, PSTAR, adjusted, block_readout, conditional,
                       measure, pair, residual, tail_log_mass, target_record)


class StopRun(Exception):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


class Records:
    def __init__(self, output, key, limits, deadline):
        self.output, self.key, self.limits, self.deadline = output,key,limits,deadline
        self.charges=[row for row in self.read("run-index") if row["event"]=="reservation"]
        self.elapsed=[row["seconds_total"] for row in self.read("timing") if row["operation"]=="main_update"]

    def read(self,name):
        file=self.output/(name+".jsonl")
        return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] if file.is_file() else []

    def emit(self,name,row):
        with (self.output/(name+".jsonl")).open("ab") as out:
            out.write(json_bytes({**self.key,"utc":utc(),**row}))
            out.flush()
            os.fsync(out.fileno())

    def reserve(self,operation,forwards,backwards,units=0,**where):
        if monotonic()+max(self.elapsed[-8:],default=8.)+self.limits["checkpoint_reserve_seconds"]>=self.deadline:
            raise StopRun("wall_time_checkpoint_stop")
        primary=operation=="main_update"
        kind="max_main_updates" if primary else "max_diagnostic_updates"
        previous=sum(x["units"] for x in self.charges if (x["operation"]=="main_update")==primary)
        equivalent=forwards+2*backwards
        if previous+units>self.limits[kind] or sum(x["forward_equivalent_tokens"] for x in self.charges)+equivalent>self.limits["max_forward_equivalent_tokens"]:
            raise StopRun("registered_compute_budget_stop")
        row={"event":"reservation","operation":operation,"forward_tokens":forwards,"backward_tokens":backwards,
             "forward_equivalent_tokens":equivalent,"units":units,**where}
        self.emit("run-index",row)
        self.charges.append(row)

    def score_records(self,arm,step):
        return [x for x in self.read("traces") if x["arm"]==arm and x["step"]==step]

    def last_step(self,arm):
        return max((x["step"] for x in self.read("traces") if x["arm"]==arm),default=-1)


def group_measure(scores,targets,arm):
    return [measure(score,target,arm) for score,target in zip(scores,targets,strict=True)]


def mean_loss(group):
    return fsum(row["loss"] for row in group)/len(group)


def rms_delta(raw_a,raw_b):
    delta=np.asarray(raw_a,dtype=np.float64)-np.asarray(raw_b,dtype=np.float64)
    shift=delta-delta.mean(axis=1,keepdims=True)
    return float(np.abs(shift).max()),float(np.linalg.norm(shift)/sqrt(shift.size))


def from_scores(score_w,score_e,targets,tolerance):
    w,e=[group_measure(scores,targets,arm) for scores,arm in ((score_w,"W"),(score_e,"E"))]
    return [pair(target,left,right,tolerance["epsilon_u"],tolerance["epsilon_logS"])
            for target,left,right in zip(targets,w,e,strict=True)]


def replay_envelope(initial,replayed,targets):
    pairs=[(adjusted(x,t["raw_z0"]),adjusted(y,t["raw_z0"]))
           for x,y,t in zip(initial,replayed,targets,strict=True)]
    return {
        "epsilon_u":max(1e-7,*[float(np.linalg.norm(conditional(x)-conditional(y))) for x,y in pairs]),
        "epsilon_logS":max(1e-6,*[abs(tail_log_mass(x)-tail_log_mass(y)) for x,y in pairs]),
        "max_abs_raw_replay_delta":float(np.abs(np.asarray(initial)-replayed).max()),
    }


def retained_graph_d2(state,sequences,target,arm):
    state.clear_gradients()
    raw=torch.stack([sequence_score(state.model,s) for s in sequences])
    a=(raw-raw.new_tensor(target["raw_z0"]))+raw.new_tensor(np.log(PSTAR))
    relative=a[:-1]-a[-1]
    low_target=a.new_tensor(target["targets"][arm][:-1]).exp()
    reference=torch.logaddexp(a.new_zeros(()),torch.logsumexp(relative,dim=0))-torch.dot(low_target,relative)
    reference.backward()
    state.gradient_norm()
    check_memory()
    return float(reference.detach()),state.gradient_cpu()


def inject_gradients(state,gradient):
    state.clear_gradients()
    for name,param in state.named_trainable.items():
        if name in gradient:
            param.grad=gradient[name].to(device=param.device,copy=True)


@torch.no_grad()
def audit_update(state,eta,paired_master=None,record_master=False):
    """Count actual FP32 movement and compare with the ULP in the intended direction."""
    intended_count=changed=rounded_to_zero=below_half_ulp=0
    ideal_squares,actual_squares,rounding_squares,pair_squares=[],[],[],[]
    saved={}
    for name,param in state.named_trainable.items():
        cpu=param.detach().cpu()
        now=cpu.numpy().reshape(-1)
        base=state.initial[name].numpy().reshape(-1)
        gradient=param.grad.detach().cpu().numpy().reshape(-1)
        for start in range(0,base.size,1<<19):
            sl=slice(start,start+(1<<19))
            before=base[sl]
            desired=-eta*gradient[sl].astype(np.float64)
            actual=now[sl].astype(np.float64)-before
            goes=desired!=0
            endpoint=np.where(desired>=0,np.float32(np.inf),np.float32(-np.inf))
            ulp=np.abs(np.nextafter(before,endpoint).astype(np.float64)-before)
            intended_count+=int(np.count_nonzero(goes))
            changed+=int(np.count_nonzero(actual))
            rounded_to_zero+=int(np.count_nonzero(goes&(actual==0)))
            below_half_ulp+=int(np.count_nonzero(goes&(np.abs(desired)<.5*ulp)))
            error=actual-desired
            ideal_squares.append(float(desired@desired))
            actual_squares.append(float(actual@actual))
            rounding_squares.append(float(error@error))
            if paired_master is not None:
                difference=now[sl].astype(np.float64)-paired_master[name].numpy().reshape(-1)[sl]
                pair_squares.append(float(difference@difference))
        if record_master:
            saved[name]=cpu
    return ({"intended_nonzero_parameters":intended_count,"actual_changed_parameters":changed,
             "intended_updates_below_half_ulp":below_half_ulp,"nonzero_intent_rounded_to_zero":rounded_to_zero,
             "ideal_update_l2":sqrt(fsum(ideal_squares)),"actual_master_update_l2":sqrt(fsum(actual_squares)),
             "rounding_difference_l2":sqrt(fsum(rounding_squares)),
             "paired_master_difference_l2":sqrt(fsum(pair_squares)) if paired_master is not None else None},
            saved)


def calibrate(state,sequences,targets,p0,records,tokens):
    config=records.output/"calibration.json"
    if config.exists():
        saved=read_json(config)
        require(saved["target_sha256"]==records.key["target_hash"],"Resume changed a calibrated target.")
        return saved
    records.reserve("initial_replay",tokens,0)
    repeated,f_seconds=score_block(state,sequences)
    envelope=replay_envelope(p0,repeated,targets)
    records.emit("numerics",{"operation":"initial_replay","forward_seconds":f_seconds,**envelope})
    structural=[]
    for i,target in enumerate(targets):
        curves=target["calibrated"]
        passed=curves["conditional_tv"]>=.10 and curves["complete_distribution_tv"]>=.005
        records.emit("numerics",{"operation":"target_structure","row":target["row"],
            "pass":passed,"q":exp(curves["log_Q"]),"conditional_tv":curves["conditional_tv"],
            "full_tv":curves["complete_distribution_tv"]})
        if passed:
            structural.append(i)
    if len(structural)<4:
        raise StopRun("D2_fewer_than_four_structurally_readable")

    probe=min(structural,key=lambda i:sum(seq.length for seq in sequences[i]))
    one=[sequences[probe]]
    single=sum(seq.length-1 for seq in one[0])
    records.reserve("retained_graph",single,single,units=1)
    true_loss,reference=retained_graph_d2(state,one[0],targets[probe],"W")
    sample=measure(p0[probe],targets[probe],"W")
    records.reserve("retained_graph_two_pass_check",single,single,units=1)
    single_pass=accumulate(state,one,[sample["residual"]],[p0[probe]])
    comparison=gradient_comparison(state,reference)
    del reference
    records.emit("numerics",{"operation":"retained_graph_calibrated_CE","row":targets[probe]["row"],
        "retained_loss":true_loss,"two_pass_loss":sample["loss"],"gradient_stats":single_pass,**comparison})
    require(comparison["relative_l2_error"] is not None and comparison["relative_l2_error"]<=1e-4
            and abs(true_loss-sample["loss"])<=1e-10,"Real retained and two-pass calibrated CE disagree.")

    records.reserve("pstar_no_op",2*tokens,tokens,units=1)
    no_op_group=group_measure(repeated,targets,"pstar")
    stats=accumulate(state,sequences,[entry["residual"] for entry in no_op_group],repeated)
    state.apply(ETA_GRID[-1])
    update=state.master_audit(ETA_GRID[-1],count_update=True)
    after,_=score_block(state,sequences)
    records.emit("numerics",{"operation":"pstar_no_op",**stats,**update,"scores_exactly_same":after==p0})
    require(stats["gradient_l2"]==0. and update["changed_parameters"]==0 and after==p0,
            "The actual q=p* run did not produce a zero gradient and master update.")

    losses={}
    candidates={eta:{} for eta in ETA_GRID}
    gradients={}
    init_backward_seconds=[]
    for arm in ("W","E"):
        state.reset()
        before=group_measure(p0,targets,arm)
        losses[arm]=mean_loss(before)
        records.reserve("initial_arm_gradient",tokens,tokens,units=1,arm=arm)
        stats=accumulate(state,sequences,[row["residual"] for row in before],p0)
        init_backward_seconds.append(stats["seconds"])
        gradients[arm]=state.gradient_cpu()
        records.emit("numerics",{"operation":"initial_arm_gradient","arm":arm,**stats})
        if arm=="W":
            records.reserve("reversed_arm_gradient",tokens,tokens,units=1,arm=arm)
            accumulate(state,sequences,[entry["residual"] for entry in before],p0,reverse=True)
            reversal=gradient_comparison(state,gradients[arm])
            records.emit("numerics",{"operation":"reversed_arm_gradient","arm":arm,**reversal})
            require(reversal["relative_l2_error"] is not None and reversal["relative_l2_error"]<=1e-4,
                    "Reversed gradient accumulation exceeds the accepted tolerance.")
            inject_gradients(state,gradients[arm])
        for eta in ETA_GRID:
            records.reserve("eta_grid_update_and_score",tokens,0,units=1,arm=arm,eta=eta)
            state.reset(preserve_gradients=True)
            state.apply(eta)
            after,seconds=score_block(state,sequences)
            d,rms=rms_delta(after,p0)
            report={"operation":"eta_grid_update","arm":arm,"eta":eta,"initial_loss":losses[arm],
                    "loss":mean_loss(group_measure(after,targets,arm)),"max_centered_logit_delta":d,
                    "rms_centered_logit_delta":rms,"seconds":seconds}
            candidates[eta][arm]=report
            records.emit("numerics",report)
    tolerance=max(1e-8,*[abs(mean_loss(group_measure(repeated,targets,arm))-losses[arm]) for arm in ("W","E")])
    eligibles=[]
    for eta,arms in candidates.items():
        combined=sqrt(fsum(x["rms_centered_logit_delta"]**2 for x in arms.values())/2)
        valid=combined>=1e-4 and all(x["loss"]<=x["initial_loss"]+tolerance and x["max_centered_logit_delta"]<=2.
                                   for x in arms.values())
        records.emit("numerics",{"operation":"eta_decision","eta":eta,"pair_rms_centered_logit_delta":combined,
             "joint_stable":valid,"loss_replay_tolerance":tolerance})
        if valid:
            eligibles.append(eta)
    if not eligibles:
        raise StopRun("D2_no_common_stable_eta")
    eta=max(eligibles)

    paired=[]
    for rate in (eta,eta/2):
        outputs={}
        master_w=None
        for arm in ("W","E"):
            records.reserve("paired_one_step_master_audit",tokens,0,units=1,arm=arm,eta=rate)
            state.reset()
            inject_gradients(state,gradients[arm])
            state.apply(rate)
            audit,snapshot=audit_update(state,rate,paired_master=master_w,record_master=arm=="W")
            master_w=snapshot if arm=="W" else None
            raw,seconds=score_block(state,sequences)
            outputs[arm]=raw
            records.emit("numerics",{"operation":"paired_one_step_master_audit","arm":arm,"eta":rate,
                "raw_scores":raw,"adjusted_scores":[adjusted(z,t["raw_z0"]).tolist() for z,t in zip(raw,targets,strict=True)],
                "seconds":seconds,**audit})
        pairs=from_scores(outputs["W"],outputs["E"],targets,envelope)
        paired.append({"operation":"paired_first_step_readout","eta":rate,"rows":pairs,**block_readout(pairs)})

    state.reset()
    records.reserve("direct_difference_gradient",tokens,tokens,units=1)
    difference_coefficients=[residual(np.asarray(t["targets"]["W"]),np.asarray(t["targets"]["E"])) for t in targets]
    delta_grad=accumulate(state,sequences,difference_coefficients,p0)
    g_diff=gradients.pop("E")
    for name,grad in gradients.pop("W").items():
        g_diff[name].sub_(grad)
    diff_audit=gradient_comparison(state,g_diff)
    del g_diff
    norm_squared=diff_audit["actual_l2"]**2
    records.emit("numerics",{"operation":"direct_difference_gradient","coefficient":"q_W-q_E",
        "gradient_orientation":"g_E-g_W","direct_gradient_squared_norm":norm_squared,**delta_grad,**diff_audit})
    for point in paired:
        predictor=point["eta"]*norm_squared
        point.update(first_order_prediction=predictor,observed_minus_first_order=point["weighted_block_inner_product"]-predictor)
        records.emit("numerics",point)
    if diff_audit["relative_l2_error"] is None or diff_audit["relative_l2_error"]>1e-4:
        raise StopRun("D2_direct_difference_gradient_precision_failure")
    state.reset()
    calibration={"eta":eta,"eta_grid":list(ETA_GRID),"loss_tolerance":tolerance,**envelope,
        "structural_count":len(structural),"target_sha256":records.key["target_hash"],
        "initial_forward_seconds":f_seconds,"initial_gradient_seconds":init_backward_seconds,
        "direct_difference_gradient_squared_norm":norm_squared}
    atomic_output(config,calibration)
    return calibration


def checkpoint(state,records,arm,step,scores,streak):
    target=records.output/"active.pt"
    tmp=target.with_suffix(".tmp")
    require(shutil.disk_usage(target.parent).free>=sum(p.numel()*4 for p in state.params)+(100<<20),
            "Insufficient storage for approved rolling FP32 masters.")
    with tmp.open("wb") as out:
        torch.save({"key":records.key,"arm":arm,"step":step,"raw_scores":scores,"deterioration":streak,
                    "masters":{name:p.detach() for name,p in state.named_trainable.items()}},out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp,target)
    records.emit("run-index",{"event":"checkpoint_committed","arm":arm,"step":step,"bytes":target.stat().st_size})


def log_step(records,arm,step,group):
    for row in group:
        records.emit("traces",{"arm":arm,"step":step,"registered_checkpoint":step in CHECKPOINTS,**row})


def fit_arm(state,sequences,targets,p0,records,tokens,arm,calibration):
    step0=records.last_step(arm)
    rolling=records.output/"active.pt"
    if step0==D2_STEPS:
        require(len(records.score_records(arm,step0))==6,"Missing records in finished trajectory.")
        return
    state.reset()
    streak=0
    if step0<=0:
        require(not rolling.exists(),"Unreconciled rolling checkpoint.")
        records.reserve("arm_reset_score",tokens,0,arm=arm)
        scores,seconds=score_block(state,sequences)
        require(scores==p0,"Both D2 arms must exactly retrace the same FP32 reset.")
        if step0<0:
            log_step(records,arm,0,group_measure(scores,targets,arm))
        records.emit("timing",{"operation":"arm_reset_score","arm":arm,"seconds":seconds})
        step0=0
    else:
        require(rolling.exists(),"Raw steps have no exact recoverable checkpoint.")
        saved=torch.load(rolling,map_location="cpu",weights_only=True)
        require(saved["key"]==records.key and saved["arm"]==arm and saved["step"]==step0
                and saved["raw_scores"]==[x["raw_sequence_log_likelihoods"] for x in records.score_records(arm,step0)],
                "Checkpoint and complete step observations differ.")
        scores,streak=saved["raw_scores"],saved["deterioration"]
        state.restore(saved["masters"])
        del saved
        records.reserve("checkpoint_identity",tokens,0,arm=arm)
        require(score_block(state,sequences)[0]==scores,"Restored FP32 masters did not reproduce the saved scores.")

    start_loss=mean_loss(group_measure(p0,targets,arm))
    now=group_measure(scores,targets,arm)
    eta=calibration["eta"]
    for step in range(step0+1,D2_STEPS+1):
        try:
            records.reserve("main_update",2*tokens,tokens,units=1,arm=arm,step=step)
        except StopRun:
            if step>1:
                checkpoint(state,records,arm,step-1,scores,streak)
            raise
        start=perf_counter()
        stats=accumulate(state,sequences,[entry["residual"] for entry in now],scores)
        u_start=perf_counter()
        state.apply(eta)
        torch.cuda.synchronize()
        u_seconds=perf_counter()-u_start
        state.clear_gradients()
        next_scores,f_seconds=score_block(state,sequences)
        delta,rms=rms_delta(next_scores,scores)
        scores=next_scores
        now=group_measure(scores,targets,arm)
        loss_now=mean_loss(now)
        memory=check_memory()
        streak=streak+1 if loss_now>start_loss+.10+calibration["loss_tolerance"] else 0
        log_step(records,arm,step,now)
        elapsed=perf_counter()-start
        records.emit("timing",{"operation":"main_update","seconds_total":elapsed,"arm":arm,"step":step,"eta":eta,
            "loss":loss_now,"forward_seconds":f_seconds,"update_seconds":u_seconds,
            "maximum_centered_logit_step":delta,"rms_centered_logit_step":rms,**stats,**memory})
        records.elapsed.append(elapsed)
        if delta>20. or streak>=2:
            checkpoint(state,records,arm,step,scores,streak)
            raise StopRun(f"D2_divergence_{arm}_step_{step}")
        if step%records.limits["checkpoint_every"]==0 and step<D2_STEPS:
            checkpoint(state,records,arm,step,scores,streak)
    if rolling.exists():
        records.emit("run-index",{"event":"rolling_checkpoint_released_after_complete_trajectory","arm":arm,
            "path":str(rolling),"bytes":rolling.stat().st_size})
        rolling.unlink()
    records.emit("run-index",{"event":"trajectory_complete","arm":arm,"steps":D2_STEPS})


def summarized(records,targets,status,calibration):
    traces=records.read("traces")
    latest={arm:records.last_step(arm) for arm in ("W","E")}
    through=min(latest.values())
    when=[]
    paired={}
    if calibration is not None:
        epsilon_log=calibration["epsilon_logS"]
        for target in targets:
            for arm in ("W","E"):
                uncertain,certain=[],[]
                for point in traces:
                    if point["row"]==target["row"] and point["arm"]==arm:
                        deadline=point["log_q"]+log(4.)
                        if point["log_s"]+epsilon_log<=deadline:
                            certain.append(point["step"])
                        if point["log_s"]-epsilon_log<=deadline:
                            uncertain.append(point["step"])
                first=min(certain,default=None)
                earliest=min(uncertain,default=None)
                state="missing_execution" if latest[arm]<0 else "right_censored" if earliest is None else (
                    "first_passage_resolved" if earliest==first else "first_passage_uncertain")
                when.append({"row":target["row"],"arm":arm,"observed_through":latest[arm],
                             "first_possible":earliest,"first_certain":first,"state":state})
        for step in CHECKPOINTS:
            if step>through:
                continue
            w,e=[records.score_records(arm,step) for arm in ("W","E")]
            if len(w)==len(e)==6:
                rows=[pair(target,left,right,calibration["epsilon_u"],epsilon_log)
                      for target,left,right in zip(targets,w,e,strict=True)]
                paired[str(step)]={"rows":rows,**block_readout(rows)}
    at16=paired.get("16")
    gate="paired_step_16_unavailable"
    if at16:
        visible=sum(row["fisher"]["above_replay_error"] and not row["nonzero_residuals_below_fp32"] for row in at16["rows"])
        at16["resolvable_fisher_rows"]=visible
        at16["dose_equivalent_rows"]=sum(row["attained_dose_equivalent"] for row in at16["rows"])
        gate="D2_development_gate_supported" if (
            visible>=3 and at16["positive_block_above_replay_error"] and calibration["structural_count"]>=4
        ) else "D2_development_gate_not_supported"
    result={"status":status,"development_gate":gate,"latest_step":latest,"min_common_step":through,
        "paired":paired,"paired_step_16_rows":at16["rows"] if at16 else [],
        "first_passage":when,"target_structure_rows":[{"row":t["row"],
            "conditional_tv":t["calibrated"]["conditional_tv"],"full_tv":t["calibrated"]["complete_distribution_tv"]}
            for t in targets],
        "main_updates_attempted":sum(row["units"] for row in records.charges if row["operation"]=="main_update"),
        "diagnostic_updates_attempted":sum(row["units"] for row in records.charges if row["operation"]!="main_update"),
        "forward_equivalent_tokens_charged":sum(row["forward_equivalent_tokens"] for row in records.charges),
        "steps_p50_seconds":median(records.elapsed) if records.elapsed else None,
        "steps_p90_seconds":float(np.percentile(records.elapsed,90)) if records.elapsed else None}
    atomic_output(records.output/"block-metrics.json",result,replace=True)
    records.emit("run-index",{"event":"worker_summary",**{k:v for k,v in result.items()
        if k not in ("paired","paired_step_16_rows","first_passage","target_structure_rows")}})


def execute(settings,config_path,output,deadline,hardware):
    begin=perf_counter()
    block,sequences,hashes,inputs=load_inputs(settings,Path(__file__).resolve().parent,weights=True)
    tokens=inputs["processed_tokens"]
    configure_precision()
    require(torch.cuda.device_count()==1 and "RTX 4090" in torch.cuda.get_device_name(0),"Expected one CUDA RTX 4090.")
    torch.cuda.reset_peak_memory_stats()
    imported=perf_counter()
    torch.manual_seed(settings["seed"])
    state=ModelState(load_qwen(Path(settings["model"])),"full",None)
    torch.cuda.synchronize()
    key={"block":"D2","split":"development","capacity":"full","seed":settings["seed"],
         "candidate_hash":CANDIDATE_SHA,"split_hash":settings["split_sha256"]}
    lock_file=output/"input-lock.json"
    lock={"config_sha256":digest(config_path),"run_id":settings["run_id"],"hardware":hardware,
          "candidate_sha256":CANDIDATE_SHA,"split_sha256":settings["split_sha256"],
          "protocol_sha256":settings["protocol_sha256"],"resource_plan_sha256":settings["resource_plan_sha256"],
          "design_handoff_sha256":settings["design_handoff_sha256"],"source_hashes":settings["source_hashes"],
          "argv":sys.argv,"python":sys.version,"platform":platform.platform(),
          "dependencies":{name:version(name) for name in ("torch","numpy","transformers","safetensors")},
          "cuda_runtime":torch.version.cuda,"checkpoint":hashes,"data":inputs,"seed":settings["seed"],
          "trainable_params":sum(param.numel() for param in state.params),"checkpoint_verification_and_inputs_seconds":imported-begin,
          "initialization_seconds":perf_counter()-imported,"precision":{"weights":"fp32","tf32":False,
              "adjusted_scores_and_residuals":"fp64","deterministic":True,
              "cublas_workspace":os.environ["CUBLAS_WORKSPACE_CONFIG"]}}
    if lock_file.exists():
        old=read_json(lock_file)
        require(all(old[k]==lock[k] for k in ("config_sha256","source_hashes","data","checkpoint","precision","dependencies","cuda_runtime")),
                "Resume identity differs from the original exact launch.")
    else:
        atomic_output(lock_file,lock)
    check_memory()
    records=Records(output,key,settings,deadline)
    target_file=output/"target-bank.jsonl"
    if target_file.exists():
        targets=[json.loads(row) for row in target_file.read_text(encoding="utf-8").splitlines()]
        p0=[t["raw_z0"] for t in targets]
        require(targets==[target_record(b,z) for b,z in zip(block["banks"],p0,strict=True)],
                "Frozen targets cannot be reproduced.")
    else:
        records.reserve("native_z0_score",tokens,0)
        p0,seconds=score_block(state,sequences)
        targets=[target_record(b,z) for b,z in zip(block["banks"],p0,strict=True)]
        tmp=target_file.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            for target in targets:
                stream.write(json_bytes(target))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,target_file)
        records.emit("timing",{"operation":"native_z0_score","seconds":seconds,**check_memory()})
    key["target_hash"]=digest(target_file)
    calibration=None
    try:
        calibration=calibrate(state,sequences,targets,p0,records,tokens)
        if not records.elapsed:
            estimate=calibration["initial_forward_seconds"]+max(calibration["initial_gradient_seconds"])
            duration=estimate*32*1.15+settings["checkpoint_reserve_seconds"]
            records.emit("timing",{"operation":"D2_pair_forecast","estimated_seconds":duration,
                "remaining_before_wall":deadline-monotonic()})
            if monotonic()+duration>=deadline:
                raise StopRun("D2_pair_forecast_exceeds_remaining_budget")
        for arm in ("W","E"):
            fit_arm(state,sequences,targets,p0,records,tokens,arm,calibration)
        status="D2_trajectories_complete"
    except StopRun as stop:
        status=str(stop)
    except Exception:
        summarized(records,targets,"D2_worker_error",calibration)
        raise
    summarized(records,targets,status,calibration)
    return status
