"""Compare transferred and locally fitted rejection thresholds on paired lists."""
import csv
from dataclasses import dataclass
from itertools import permutations
import json

import numpy as np

from systematic.analyze import select_threshold
from .artifacts import RESOURCES, json_bytes, new_output, read_gzip, read_json, rows
from .shortlists import routing_counts

TASKS = ('ag_news', 'dbpedia', 'banking77', 'yahoo')
BUDGET = 80
SEED = 20261218


def generator(label):
    return np.random.default_rng([20261217, *label.encode('ascii')])


def balanced_splits(labels, task, draws):
    """Cycle through shuffled classes without replacement for two disjoint fits."""
    rng = generator(f'new-80:{SEED}:{task}')
    labels = np.asarray(labels)
    buckets = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    order = np.stack([rng.permuted(np.tile(b, (draws, 1)), axis=1) for b in buckets], axis=2)
    classes = rng.permuted(np.tile(np.arange(len(buckets)), (draws, 1)), axis=1)
    indices = np.take_along_axis(order, classes[:, None, :], axis=2).reshape(draws, -1)
    return indices[:, :BUDGET], indices[:, BUDGET:2*BUDGET]


def refit(covered, missing):
    """Vectorized select_threshold for equal-size paired bootstrap samples at 5%."""
    # The smallest feasible cutoff maximizes detection. Move up to the last
    # observed score below the first detection to minimize false rejections.
    rank = covered.shape[1] - covered.shape[1] // 20 - 1
    lowest = np.partition(covered, rank, axis=1)[:, rank]
    first = np.where(missing > lowest[:, None], missing, np.inf).min(axis=1)
    scores = np.concatenate((covered, missing), axis=1)
    return np.where(scores < first[:, None], scores, -np.inf).max(axis=1)


@dataclass
class Fit:
    threshold: float
    bootstrap: np.ndarray
    test: np.ndarray
    indices: np.ndarray
    splits: tuple


def fit(group, task, draws, *, core=False):
    fixed = np.asarray(group['fixed'])
    if len(np.unique(fixed)) != BUDGET or fixed.shape != (BUDGET,):
        raise ValueError('Expected 80 distinct calibration pairs')
    n = len(next(iter(group['scores'].values()))['test'][0])
    if core:
        cal = generator('fit:' + task).integers(BUDGET, size=(draws, BUDGET), dtype=np.int32)
        test = generator('test:' + task).integers(n, size=(draws, n), dtype=np.int32)
        splits = ()
    else:
        rng = np.random.default_rng([SEED, 87, TASKS.index(task)])
        cal = rng.integers(BUDGET, size=(draws, BUDGET), dtype=np.int32)
        test = rng.integers(n, size=(draws, n), dtype=np.int32)
        splits = balanced_splits(group['strata'], task, draws)

    result = {}
    for condition, scores in group['scores'].items():
        p, a = np.asarray(scores['calibration'])
        tau = select_threshold(p[fixed], a[fixed])
        indices = fixed[cal]
        result[condition] = Fit(tau, refit(p[indices], a[indices]),
                                np.asarray(scores['test']), test,
                                tuple(refit(p[ix], a[ix]) for ix in splits))
    return result


def core_groups(model, draws):
    """Read the original two-option pairs from the existing confirmation release."""
    root = RESOURCES / 'frozen' / 'core'
    fixed = read_json(RESOURCES / 'subsets.json')['equal_budget_calibration']
    pred = {p['request_id']: p['probabilities']['none']
            for p in rows(read_gzip(root / 'models' / model / 'predictions.jsonl.gz'))
            if 'none' in p['probabilities']}
    values = {}
    for r in rows(read_gzip(root / 'requests.jsonl.gz')):
        if (r['candidate_size'] == 2 and r['name_mode'] == 'natural'
                and r['with_none'] and r['presence'] != 'full'):
            values[r['case_id'], r['presence']] = pred[r['request_id']]
    cases = rows(read_gzip(root / 'case_index.jsonl.gz'))
    for task in ('ag_news', 'dbpedia', 'emotion', 'trec'):
        test = sorted(c['case_id'] for c in cases if c['task'] == task and c['split'] == 'test')
        scores = {split: [[values[i, side] for i in ids] for side in ('present', 'absent')]
                  for split, ids in [('test', test), ('calibration', fixed[task]['case_ids'])]}
        group = {'fixed': list(range(BUDGET)), 'scores': {'natural': scores}}
        yield task, fit(group, task, draws, core=True)['natural']


def rejection_rates(scores, thresholds):
    accepted = np.searchsorted(np.sort(scores), thresholds, side='right')
    return (len(scores) - accepted) / len(scores)


def calibration_rows(task, group, arms):
    for name, arm in arms.items():
        covered, missing = np.asarray(group['scores'][name]['calibration'])
        fixed = group['fixed']
        yield dict(task=task, condition=name, pool=len(covered), tau=arm.threshold,
                   cal_F=(covered[fixed] > arm.threshold).sum(),
                   cal_D=(missing[fixed] > arm.threshold).sum(),
                   fixed_ones=(covered[fixed] == 1).sum(), pool_ones=(covered == 1).sum(),
                   mean_local_F=rejection_rates(arm.test[0], arm.splits[0]).mean(),
                   mean_local_D=rejection_rates(arm.test[1], arm.splits[0]).mean())


def compare(source, target):
    """Both policies see the same target texts, even when the thresholds differ."""
    result = {}
    for metric, scores in zip(('F', 'D'), target.test):
        sample = scores[target.indices]

        def rates(policy):
            return ((scores > policy.threshold).mean(),
                    (sample > policy.threshold).mean(axis=1),
                    (sample > policy.bootstrap[:, None]).mean(axis=1))

        reuse, local = rates(source), rates(target)
        row = dict(reuse=reuse[0], local=local[0], conditional=reuse[1]-local[1],
                   joint=reuse[2]-local[2])
        if target.splits:
            reference = rejection_rates(scores, target.splits[1])
            row['absolute'] = np.abs(rejection_rates(scores, source.splits[0]) - reference)
            row['noise'] = np.abs(rejection_rates(scores, target.splits[0]) - reference)
        result[metric] = row
    return result


def average(cells):
    """Average within draw first: directions sharing a task are dependent."""
    return {metric: {key: np.mean([c[metric][key] for c in cells], axis=0)
                     for key in cells[0][metric]} for metric in ('F', 'D')}


def summary(cell):
    row = {}
    for metric, stats in cell.items():
        row[metric + '_reuse'] = stats['reuse']
        row[metric + '_local'] = stats['local']
        row[metric + '_delta'] = stats['reuse'] - stats['local']
        for mode in ('conditional', 'joint'):
            lo, hi = np.percentile(stats[mode], [2.5, 97.5])
            row[f'{metric}_{mode}_lo'] = lo
            row[f'{metric}_{mode}_hi'] = hi
        for key in ('absolute', 'noise'):
            row[f'{metric}_{key}'] = stats[key].mean() if key in stats else None
    return row


def matrix(groups, panel, condition, tables):
    cells = {}
    for s, t in permutations(groups, 2):
        source, target = groups[s], groups[t]
        cells[s, t] = compare(source, target)
        tables['directions'].append(dict(panel=panel, condition=condition, source=s, target=t,
            n=target.test.shape[1], tau_source=source.threshold, tau_target=target.threshold,
            **summary(cells[s, t])))
    scopes = {'all': list(cells)}
    for task in groups:
        scopes['to_' + task] = [pair for pair in cells if pair[1] == task]
        scopes['from_' + task] = [pair for pair in cells if pair[0] == task]
        scopes['omit_' + task] = [pair for pair in cells if task not in pair]
    for name, pairs in scopes.items():
        tables['panels'].append(dict(panel=panel, condition=condition, scope=name,
            n_directions=len(pairs), **summary(average([cells[pair] for pair in pairs]))))


def context(sources, variants, tables):
    # The title and body arms have identical row order and share both index arrays.
    effects = {}
    for arm, target in variants.items():
        incoming = {s: compare(sources[s]['uniform'], target) for s in TASKS[:-1]}
        effects[arm] = average(list(incoming.values()))
        for source, cell in [*incoming.items(), ('average', effects[arm])]:
            tables['context'].append(dict(input=arm, source=source, tau_local=target.threshold,
                                          **summary(cell)))
    for metric in ('F', 'D'):
        title, body = effects['title'][metric], effects['body'][metric]
        row = dict(metric=metric, body_minus_title=(body['reuse'] - body['local'])
                   - (title['reuse'] - title['local']))
        for key in ('conditional', 'joint'):
            diff = body[key] - title[key]
            row[key + '_lo'], row[key + '_hi'] = np.percentile(diff, [2.5, 97.5])
        tables['context_change'].append(row)


def analyze(model, draws):
    data = json.loads(read_gzip(RESOURCES / 'transfer' / f'{model}.json.gz'))
    tables = {name: [] for name in ('directions', 'panels', 'context', 'context_change', 'list_control')}
    matrix(dict(core_groups(model, draws)), 'core', 'natural', tables)
    groups = {task: fit(data['panel'][task], task, draws) for task in TASKS}
    for name in ('uniform', 'ranked', 'plain'):
        matrix({task: groups[task][name] for task in TASKS}, 'fresh', name, tables)
    for s, t in permutations(('uniform', 'ranked')):
        for task, arms in groups.items():
            tables['list_control'].append(dict(task=task, source=s, target=t,
                                               **summary(compare(arms[s], arms[t]))))
    variants = fit(data['context'], 'yahoo', draws)
    context(groups, variants, tables)
    tables['calibration'] = [row for task in TASKS
                             for row in calibration_rows(task, data['panel'][task], groups[task])]
    tables['calibration'].extend(calibration_rows('context', data['context'], variants))
    tables['routing'] = routing_counts(data['routing'])
    return tables


def run(args):
    output = new_output(args.output_dir)
    models = ('laya', 'jev') if args.model == 'all' else (args.model,)
    output.mkdir(parents=True)
    for model in models:
        tables = analyze(model, args.bootstrap_replicates)
        for name, records in tables.items():
            with (output / f'{model}-{name}.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        for row in tables['panels']:
            if row['condition'] == 'uniform' and row['scope'] in ('all', 'omit_yahoo'):
                print(f"{model} {row['scope']}: delta F {100*row['F_delta']:+.2f} pp, "
                      f"delta D {100*row['D_delta']:+.2f} pp")
    settings = dict(models=models, bootstrap_replicates=args.bootstrap_replicates,
                    calibration_pairs=BUDGET, false_rejection_limit=0.05)
    (output / 'settings.json').write_bytes(json_bytes(settings))
    print(f'{args.bootstrap_replicates} bootstrap draws; tables: {output}')
