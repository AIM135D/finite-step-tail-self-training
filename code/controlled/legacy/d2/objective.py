"""D2 frozen proposal geometry, exact sequence residuals, and paired readouts."""
from math import exp, expm1, fsum, log

import numpy as np

from bank import require
from geometry import log_tail, matched_tpo_target, smallest_budget_window, window_target

PSTAR = np.array([.35 * .20, .35 * .24, .35 * .44, .35 * .12, .65], dtype=np.float64)
Q_EXPECTED = .05006914672447595
ETA_GRID = (3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4)
CHECKPOINTS = (0, 1, 2, 4, 8, 16)
MARGINS = (0., .25, .5, .75, 1.)
MATCH_TOLERANCE = 1e-10


def normalize(log_values):
    z = np.asarray(log_values, dtype=np.float64)
    require(z.shape == (5,) and np.isfinite(z).all(), "Expected five finite sequence scores.")
    centered = z - np.max(z)
    return centered - np.logaddexp.reduce(centered)


LOG_PSTAR = normalize(np.log(PSTAR))


def adjusted(raw, raw_0):
    return (np.asarray(raw, dtype=np.float64) - np.asarray(raw_0, dtype=np.float64)) + np.log(PSTAR)


def tail_log_odds(log_values):
    values = np.asarray(log_values, dtype=np.float64)
    return float(np.logaddexp.reduce(values[:-1] - values[-1]))


def tail_log_mass(log_values):
    return -float(np.logaddexp(0., -tail_log_odds(log_values)))


def conditional(log_values):
    low = np.asarray(log_values, dtype=np.float64)[:-1]
    return np.exp(low - np.logaddexp.reduce(low))


def loss(log_p, log_q):
    return fsum(-exp(float(q))*float(p) for p,q in zip(log_p,log_q,strict=True))


def residual(log_p, log_q):
    low = []
    for p, q in zip(log_p[:-1], log_q[:-1], strict=True):
        a,b = float(p),float(q)
        low.append(-exp(a)*expm1(b-a) if a >= b else exp(b)*expm1(a-b))
    r = np.asarray([*low,-fsum(low)], dtype=np.float64)
    require(abs(fsum(r)) <= 1e-12*max(float(np.abs(r).sum()),1e-300), "Conditional CE residual failed closure.")
    return r


def _certify(log_start, ranks, weights):
    result = smallest_budget_window(log_start, ranks, weights, 8, MARGINS, 16, 1., .225)
    target = result.get("target_log_probabilities")
    if target is not None:
        result["target_log_probabilities"] = target.tolist()
    return result


def proposal_geometry(log_start, ranks, weights):
    w = window_target(log_start, ranks, weights, 8, .25)
    certificate = _certify(log_start, ranks, weights)
    try:
        e, temp = matched_tpo_target(log_start, ranks, w)
    except ValueError as error:
        if tail_log_odds(w) <= tail_log_odds(log_start):
            raise
        match = {"status":"positive_tpo_tilt_cannot_increase_tail","reason":str(error)}
    else:
        log_mass_gap = tail_log_mass(w)-tail_log_mass(e)
        log_odds_gap = tail_log_odds(w)-tail_log_odds(e)
        require(max(abs(log_mass_gap),abs(log_odds_gap)) <= MATCH_TOLERANCE, "W/E target dose mismatch.")
        match = {"status":"matched","log_target_E":e.tolist(),"tpo_temperature":temp,
                 "log_tail_mass_gap":log_mass_gap,"log_tail_odds_gap":log_odds_gap,
                 "conditional_tv":float(.5*np.abs(conditional(w)-conditional(e)).sum()),
                 "complete_distribution_tv":float(.5*np.abs(np.exp(w)-np.exp(e)).sum())}
    return {"initial_log_probability":log_start.tolist(), "log_s0":tail_log_mass(log_start),
            "log_odds_s0":tail_log_odds(log_start),
            "log_target_W":w.tolist(),"log_Q":tail_log_mass(w),"log_odds_Q":tail_log_odds(w),
            "certificate":certificate,**match}


def target_record(row, raw):
    ranks = np.array([r["score"] for r in row["responses"]], dtype=np.float64)
    weights = np.array([r["weight"] for r in row["responses"]], dtype=np.float64)
    require(np.array_equal(ranks,np.array(MARGINS)) and np.allclose(weights,np.exp(ranks),rtol=0,atol=1e-14),
            "Frozen D2 numeric ranks or weights differ.")
    raw_native = normalize(raw)
    low = raw_native[:-1] - np.logaddexp.reduce(raw_native[:-1])
    mass_only = normalize([*(low+log(.35)),log(.65)])
    a0 = adjusted(raw,raw)
    require(np.array_equal(normalize(a0), LOG_PSTAR), "Adjusted D2 origin does not reproduce the specified p*.")
    calibrated = proposal_geometry(LOG_PSTAR,ranks,weights)
    require(calibrated["status"]=="matched" and calibrated["certificate"].get("margin")==.25
            and abs(exp(calibrated["log_Q"])-Q_EXPECTED) <= 1e-12, "D2 target does not match the registered certificate.")
    return {"row":row["row"],"pool_size":8,"window":.25,"ranks":ranks.tolist(),"weights":weights.tolist(),
            "response_ids":[r["normalized_sha256"] for r in row["responses"]],
            "raw_z0":list(raw),"fixed_offsets_log_pstar_minus_z0":(np.log(PSTAR)-np.asarray(raw)).tolist(),
            "a0":a0.tolist(),"native":proposal_geometry(raw_native,ranks,weights),
            "tail_mass_only":proposal_geometry(mass_only,ranks,weights),"calibrated":calibrated,
            "targets":{"W":calibrated["log_target_W"],"E":calibrated["log_target_E"],"pstar":LOG_PSTAR.tolist()}}


def measure(raw, target, arm):
    a = adjusted(raw,target["raw_z0"])
    log_p = normalize(a)
    log_q = np.asarray(target["targets"][arm],dtype=np.float64)
    log_s = tail_log_mass(a)
    log_q_tail = tail_log_mass(log_q)
    r = residual(log_p,log_q)
    return {"row":target["row"],"pool_size":8,"raw_sequence_log_likelihoods":list(raw),
            "raw_log_conditional_p":normalize(raw).tolist(),"adjusted_log_scores":a.tolist(),
            "log_p":log_p.tolist(),"log_target":log_q.tolist(),"log_s":log_s,"log_q":log_q_tail,
            "log_tail_odds":tail_log_odds(a),"log_target_tail_odds":tail_log_odds(log_q),
            "tail_conditional":conditional(a).tolist(),"target_tail_conditional":conditional(log_q).tolist(),
            "log_raw_tail_mass":tail_log_mass(raw),"loss":loss(log_p,log_q),"kl_to_target":loss(log_p,log_q)-loss(log_q,log_q),
            "residual":r.tolist(),"residual_sum":fsum(r),"first_passage_at_this_step":log_s <= log(4)+log_q_tail,
            "nonzero_residuals_below_fp32":int(np.count_nonzero((r!=0)&((r/6).astype(np.float32)==0)))}


def _project(d, delta, metric_diagonal, epsilon_u):
    weighted = metric_diagonal*d
    squared = float(d @ weighted)
    inner = float(delta @ weighted)
    coefficient = inner/squared
    orthogonal = delta-coefficient*d
    error_amplitude = 2*epsilon_u*float(np.linalg.norm(weighted))
    return {"inner_product":inner,"target_squared_norm":squared,
            "amplitude":inner/squared**.5,"coefficient":coefficient,
            "orthogonal_residual_norm":float((orthogonal @ (metric_diagonal*orthogonal))**.5),
            "orthogonal_residual":orthogonal.tolist(),
            "coefficient_error_bound":error_amplitude/squared,
            "above_replay_error":abs(inner)>error_amplitude}


def pair(target, w, e, epsilon_u, epsilon_log_s):
    true = target["calibrated"]
    d = conditional(true["log_target_W"])-conditional(true["log_target_E"])
    delta = np.array(w["tail_conditional"])-np.array(e["tail_conditional"])
    weighted = _project(d,delta,1/conditional(LOG_PSTAR),epsilon_u)
    euclidean = _project(d,delta,np.ones(4),epsilon_u)
    sw,se = exp(w["log_s"]),exp(e["log_s"])
    tail_only = (sw-se)*.5*(np.array(w["tail_conditional"])+np.array(e["tail_conditional"]))
    return {"row":target["row"],"direction":d.tolist(),"tail_motion":delta.tolist(),
            "target_log_Q":true["log_Q"],"target_conditional_tv":true["conditional_tv"],
            "target_full_tv":true["complete_distribution_tv"],
            "fisher":weighted,"euclidean":euclidean,
            "actual_log_tail_W":w["log_s"],"actual_log_tail_E":e["log_s"],
            "attained_dose_equivalent":abs(w["log_s"]-e["log_s"])+2*epsilon_log_s<=log(1.10),
            "complete_distribution_low_tail_mass_term":tail_only.tolist(),
            "complete_distribution_low_tail_shape_term":(.5*(sw+se)*delta).tolist(),
            "nonzero_residuals_below_fp32":w["nonzero_residuals_below_fp32"]+e["nonzero_residuals_below_fp32"]}


def block_readout(rows):
    weight = [exp(row["target_log_Q"])/len(rows) for row in rows]
    inner = fsum(w*r["fisher"]["inner_product"] for w,r in zip(weight,rows,strict=True))
    squared = fsum(w*r["fisher"]["target_squared_norm"] for w,r in zip(weight,rows,strict=True))
    err = fsum(w*r["fisher"]["coefficient_error_bound"]*r["fisher"]["target_squared_norm"]
               for w,r in zip(weight,rows,strict=True))
    return {"weighted_block_inner_product":inner,"weighted_block_coefficient":inner/squared,
            "block_inner_product_error_bound":err,"positive_block_above_replay_error":inner>err,
            "euclidean_coefficient_median":float(np.median([r["euclidean"]["coefficient"] for r in rows])),
            "fisher_coefficient_median":float(np.median([r["fisher"]["coefficient"] for r in rows]))}
