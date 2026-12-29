"""Steps 1 and 2 of the investigation. No TimesFM model or GPU needed.

1. Headroom: if the R time were known, how much shape error is left to remove?
2. Timing: can anything predict the next RR interval better than repeating the last one?
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

import qt_context as q

K = 8          # beats averaged by the templates
LAGS = 12      # past intervals used by the fitted RR model


def load(data):
    for path in sorted(data.glob('*.q1c')):
        record = wfdb.rdrecord(str(data / path.stem))
        ann = wfdb.rdann(str(data / path.stem), 'q1c')
        x = record.p_signal[:, 0]
        items = list(q.targets(x, q.beats_from_annotation(ann.sample, ann.symbol)))
        items = [t for t in items if t['skipped'] == 0]
        if items:
            yield path.stem, x, items


def level(v, u, qrs_start):
    """Signal level just before the QRS."""
    before = v[(u >= qrs_start - 5) & (u < qrs_start)]
    return np.median(before) if len(before) else v[0]


def headroom(name, x, items):
    """Shape errors with every template placed on the true R."""
    peaks = [t['origin'] + t['peak'] for t in items]
    rows = []
    for i, t in enumerate(items):
        u = np.arange(t['pon'], t['toff'] + 1) - t['peak']          # samples relative to R
        truth = x[peaks[i] + u]
        qrs = (u >= t['qon'] - t['peak']) & (u <= t['qoff'] - t['peak'])
        past = np.mean([t['past'][np.clip(p + u, 0, len(t['past']) - 1)] for p in t['peaks'][-K:]], axis=0)
        near = [j for j in range(max(0, i - K // 2), min(len(items), i + K // 2 + 1)) if j != i]
        noise_from = peaks[i] - t['peak'] + t['pon']
        step = np.diff(x[max(0, noise_from - 25):noise_from])
        row = dict(record=name, noise_mv=np.median(np.abs(step - np.median(step))) * 1.4826 / np.sqrt(2))
        guesses = {'past': past}
        if near:      # uses beats after the target too: a generous reference, not a forecast
            guesses['neighbours'] = np.mean([x[np.clip(peaks[j] + u, 0, len(x) - 1)] for j in near], axis=0)
        start = t['qon'] - t['peak']
        for label, g in guesses.items():
            error = g - truth
            flat = error - (level(g, u, start) - level(truth, u, start))     # baseline wander removed
            row.update({f'{label}_beat': np.sqrt(np.mean(error ** 2)),
                        f'{label}_qrs': np.sqrt(np.mean(error[qrs] ** 2)),
                        f'{label}_beat_level': np.sqrt(np.mean(flat ** 2)),
                        f'{label}_r': np.corrcoef(g, truth)[0, 1]})
        rows.append(row)
    return rows


def rr_examples(name, items):
    """Past RR intervals and the true next one, for each target."""
    rows = []
    for t in items:
        history = np.diff(t['peaks'][-LAGS - 1:]).astype(float) * 1000 / q.FS
        true = (len(t['past']) + t['peak'] - t['peaks'][-1]) * 1000 / q.FS
        if len(history) == LAGS:
            rows.append((name, history, true))
    return rows


def rr_errors(examples, folds=5, ridge=10., seed=0):
    names = np.array([e[0] for e in examples])
    past = np.stack([e[1] for e in examples])
    true = np.array([e[2] for e in examples])
    centre = past[:, -8:].mean(1)
    pred = {'last': past[:, -1], 'median8': np.median(past[:, -8:], 1), 'mean8': centre}
    # Ridge regression on relative intervals, fitted on other records only.
    features = np.c_[np.ones(len(past)), past / centre[:, None] - 1]
    target = true / centre - 1
    order = np.random.default_rng(seed).permutation(np.unique(names))
    fitted = np.empty(len(past))
    for f in range(folds):
        test = np.isin(names, order[f::folds])
        a, b = features[~test], target[~test]
        weights = np.linalg.solve(a.T @ a + ridge * 1e-3 * np.eye(a.shape[1]), a.T @ b)
        fitted[test] = centre[test] * (1 + features[test] @ weights)
    pred['ridge'] = fitted
    return pd.concat(pd.DataFrame(dict(record=names, method=m, error_ms=np.abs(p - true)))
                     for m, p in pred.items())


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--out', type=Path, default=Path('results_investigate'))
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shape, examples = [], []
    for name, x, items in load(args.data):
        shape += headroom(name, x, items)
        examples += rr_examples(name, items)
    if not shape:
        raise SystemExit(f'no targets in {args.data}')

    records = pd.DataFrame(shape).groupby('record').mean()
    records.to_csv(args.out / 'headroom_records.csv')
    print('Step 1: shape error with the true R time (mean over records, mV)')
    print(records.mean().round(4).to_string())
    print('\nRecords with the least repeatable beats (lowest correlation with past template):')
    print(records.past_r.nsmallest(10).round(3).to_string())

    errors = rr_errors(examples).groupby(['method', 'record']).error_ms.mean().unstack(0)
    errors.to_csv(args.out / 'rr_records.csv')
    rng = np.random.default_rng(0)
    rows = []
    for m in errors.columns:
        d = (errors[m] - errors['last']).to_numpy()
        means = d[rng.integers(len(d), size=(10000, len(d)))].mean(1)
        rows.append(dict(method=m, mean_error_ms=errors[m].mean(), median_error_ms=errors[m].median(),
                         change_vs_last_ms=d.mean(), ci_low=np.quantile(means, .025),
                         ci_high=np.quantile(means, .975)))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / 'rr_summary.csv', index=False)
    print('\nStep 2: next RR interval error (records:', len(errors), ')')
    print(summary.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
