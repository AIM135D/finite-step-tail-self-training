"""Calculate the released categorical budget and first-step alignment rules."""

from argparse import ArgumentParser
import json
from math import isfinite

if __package__:
    from .budget import certify_mixed_pool,common_step_size,tail_seen_floor
else:
    from budget import certify_mixed_pool,common_step_size,tail_seen_floor


def certificate(options):
    floor=tail_seen_floor(options.labels,options.miss_probability)
    result=certify_mixed_pool(options.tail_lower,options.tail_upper,options.pool_size,options.steps,
                              options.learning_rate,options.retention,options.update,floor)
    return {"scope":"Fixed categorical dynamics and IID candidate pools",
            "optimizer_rule":options.update,"feasible":result.feasible,
            "minimum_exposure_mass":floor,
            "sufficient_target_mass_range":[result.minimum_target_mass,result.maximum_target_mass],
            "mixed_pool_tail_coin_range":[result.minimum_coin,result.maximum_coin],
            "selected_coin":(result.minimum_coin+result.maximum_coin)/2 if result.feasible else None}


def alignment(options):
    if not isfinite(options.rate) or options.rate<=0:
        raise ValueError("The measured trial rate must be positive")
    factor=common_step_size(options.reference,options.measured,options.lower,options.upper)
    candidate=options.rate*factor if factor is not None else None
    predicted=[x*factor/y for x,y in zip(options.measured,options.reference,strict=True)] if factor is not None else None
    return {"scope":"Local linear displacement from a measured trial rate",
            "feasible":factor is not None,"suggested_multiplier":factor,"suggested_rate":candidate,
            "predicted_arm_ratios":predicted,"requested_ratio_range":[options.lower,options.upper]}


def main():
    cli=ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="command",required=True)
    cert=modes.add_parser("certificate")
    cert.add_argument("--tail-lower",type=float,required=True)
    cert.add_argument("--tail-upper",type=float,required=True)
    cert.add_argument("--pool-size",type=int,required=True)
    cert.add_argument("--steps",type=int,required=True)
    cert.add_argument("--learning-rate",type=float,required=True)
    cert.add_argument("--retention",type=float,required=True)
    cert.add_argument("--labels",type=int,required=True)
    cert.add_argument("--miss-probability",type=float,required=True)
    cert.add_argument("--update",choices=("sgd","signgd"),default="sgd")
    match=modes.add_parser("alignment")
    match.add_argument("--reference",nargs="+",type=float,required=True)
    match.add_argument("--measured",nargs="+",type=float,required=True)
    match.add_argument("--rate",type=float,required=True)
    match.add_argument("--lower",type=float,default=.85)
    match.add_argument("--upper",type=float,default=1.15)
    args=cli.parse_args()
    result=certificate(args) if args.command=="certificate" else alignment(args)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
