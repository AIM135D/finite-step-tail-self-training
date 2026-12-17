"""Recalculate the separate H4 learning-rate sensitivity directly from raw logits."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, fsum, hypot, sqrt
from pathlib import Path
from statistics import mean, median

from recompute_v04_d2 import ARMS, LOG_START, divergence, recompute
from recompute_d1 import read_rows


def shift(raw, before):
    centered = []
    for current, start in zip(raw, before, strict=True):
        difference = [x - y for x, y in zip(current, start, strict=True)]
        avg = mean(difference)
        centered.extend(x - avg for x in difference)
    return centered


def step_vector(trace, before, arm, step):
    records = {row['row']: row['raw_sequence_log_likelihoods'] for row in trace
               if row['arm'] == arm and row['step'] == step}
    if len(records) != len(before):
        return None
    return shift([records[row] for row in before], list(before.values()))


def report_geometry(result, step):
    outcomes = [row[f'step_{step}'] for row in result['rows'] if row[f'step_{step}'] is not None]
    entries = {}
    for key, values in (('all', outcomes), ('same_attained_tail', [x for x in outcomes if x['equal_attained_tail']])):
        entries[key] = {'count': len(values)}
        if not values:
            continue
        entries[key]['median_S'] = {arm: median(exp(row['log_S_by_arm'][arm]) for row in values) for arm in ARMS}
        for norm in ('euclidean', 'fisher'):
            result_key = 'conditional_' + norm
            entries[key][norm + '_median'] = median(x[result_key]['coefficient'] for x in values)
            entries[key][norm + '_residual_median'] = median(x[result_key]['off_direction_norm'] for x in values)
    return entries


def clip_check(probes, full, before, targets):
    grouped = {}
    for row in probes:
        if row['operation'] != 'matched_step_probe':
            continue
        v = shift(row['raw_scores'], list(before.values()))
        rms = hypot(*v) / sqrt(len(v))
        ref = hypot(*full[row['arm']]) / sqrt(len(v))
        ratio = rms / ref
        raw_scores = row['raw_scores']
        changes = []
        for after, target in zip(raw_scores, targets, strict=True):
            q = target['targets'][row['arm']]
            score = [z - old + p0 for z, old, p0 in zip(after, target['raw_z0'], LOG_START, strict=True)]
            changes.append(divergence(q, score) - divergence(q, LOG_START))
        if abs(ratio - row['scale_ratio']) > 1e-10 or abs(max(map(abs, v)) - row['maximum']) > 1e-10:
            raise ValueError('Recorded scale does not agree with raw heldout response scores')
        if abs(mean(changes) - row['loss_delta']) > 1e-10:
            raise ValueError('Recorded loss drift does not agree with raw heldout response scores')
        grouped.setdefault(row['attempt'], {})[row['arm']] = {
            'rms': rms, 'full_reference': ref, 'ratio': ratio, 'centered_maximum': row['maximum'],
            'loss_delta': row['loss_delta'], 'eta': row['eta'],
            'is_stable_match': .8 <= ratio <= 1.25 and row['maximum'] <= 2 and row['loss_delta'] <= 1e-6,
        }
    return grouped


def extract(roots):
    original = (roots['full'] / 'target-bank.jsonl').read_bytes()
    targets = read_rows(roots['full'] / 'target-bank.jsonl')
    before = {row['row']: row['raw_z0'] for row in targets}
    if len(before) != 6 or any((base / 'target-bank.jsonl').read_bytes() != original for base in roots.values()):
        raise ValueError('Compared update trajectories must have the same six H4 targets')
    traces = {name: read_rows(path / 'traces.jsonl') for name, path in roots.items()}
    vectors = {name: {arm: step_vector(trace, before, arm, 1) for arm in ARMS} for name, trace in traces.items()}
    observed = {}
    for name, base in roots.items():
        sample = recompute(base)
        start = {}
        for arm, vec in vectors[name].items():
            if vec is not None:
                baseline = vectors['full'][arm]
                start[arm] = {'rms': hypot(*vec) / sqrt(len(vec)),
                              'cosine_to_full': fsum(x * y for x, y in zip(vec, baseline, strict=True)) /
                                                (hypot(*vec) * hypot(*baseline))}
        observed[name] = {'step_1_displacement': start,
                          'step_1': report_geometry(sample, 1), 'step_16': report_geometry(sample, 16),
                          'first_passage_certain': {arm: sum(row['first_passage'][arm]['certain'] is not None
                                                            for row in sample['rows']) for arm in ARMS},
                          'main_updates': sample['main_updates'], 'rows': sample['rows']}
    probes = clip_check(read_rows(roots['matched'] / 'numerics.jsonl'), vectors['full'], before, targets)
    return {'status': 'raw_scores_recomputed', 'target_sha256': sha256(original).hexdigest(),
            'calibration_attempts': probes, 'comparisons': observed}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('full', 'nominal', 'matched', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    outcome = extract({k: getattr(args, k) for k in ('full', 'nominal', 'matched')})
    args.output.write_text(json.dumps(outcome, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
