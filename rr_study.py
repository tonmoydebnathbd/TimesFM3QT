"""Does a generic forecaster predict the next RR interval better than simple methods?

A test of the timing result on data that played no part in choosing it: beat annotations only,
by default PhysioNet nsr2db (long-term normal sinus rhythm). Every method sees the same past:
the intervals in the previous 30 s (as in the beat study) or, separately, the previous 300 s.

Methods: the model (timesfm or chronos), last, median, mean8, median8, a ridge autoregression
fitted to the window (ar3, ar8), and `pooled`: a ridge regression on the last 16 intervals trained
on the other half of the records. `pooled` has seen RR data; the foundation model has not been
trained on it as far as we know, so it is the hardest baseline.

Added after the first results, to make the test harder (`last` was the best baseline): the same
autoregressions and pooled ridge on successive differences (dar3, dar8, pooled_diff).

Decided before running: the model passes a context length only if its mean absolute error is
lower than that of every baseline, with the 95 % bootstrap CI of each difference below 0.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

import qt_context as q
from improve import ar_interval, make_forecaster

CONTEXT_SECONDS = [30, 300]
LAGS, MIN_INTERVALS = 16, 10
LIMITS_MS = (300, 2000)             # a target outside this is a gap or a detection error


def download(db, folder):
    names = wfdb.get_record_list(db)
    wfdb.dl_files(db, str(folder), [f'{n}.{ext}' for n in names for ext in ('hea', 'ecg')])


def intervals(path):
    """Beat-to-beat intervals in ms, and whether both beats of each are labelled normal."""
    ann = wfdb.rdann(str(path), 'ecg')
    fs = ann.fs or wfdb.rdheader(str(path)).fs
    beats = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in q.QRS_SYMBOLS]
    at = np.array([s for s, _ in beats]) * 1000 / fs
    normal = np.array([c == 'N' for _, c in beats])
    return np.diff(at), normal[1:] & normal[:-1]


def windows(rr, normal, count):
    """`count` targets spread over the record, the same for both context lengths."""
    end = np.cumsum(rr)
    first = int(np.searchsorted(end, max(CONTEXT_SECONDS) * 1000)) + 1
    ok = np.flatnonzero(normal & (rr >= LIMITS_MS[0]) & (rr <= LIMITS_MS[1]))
    ok = ok[ok >= first]
    ok = [i for i in ok if np.sum(end[:i] > end[i - 1] - min(CONTEXT_SECONDS) * 1000) >= MIN_INTERVALS]
    if len(ok) > count:
        ok = [ok[j] for j in np.linspace(0, len(ok) - 1, count).round().astype(int)]
    return ok


def past_of(rr, i, seconds):
    """The intervals that ended before target i and lie within the last `seconds`."""
    end = np.cumsum(rr[:i])
    return rr[:i][end > end[-1] - seconds * 1000]


def lags(past):
    """Features for the pooled model: the last 16 intervals relative to the window median."""
    d = past - np.median(past)
    return np.r_[np.zeros(max(0, LAGS - len(d))), d[-LAGS:], 1.]


def fit_pooled(x, y, penalty=1e3):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def simple(past):
    return dict(last=past[-1], median=np.median(past), mean8=past[-8:].mean(), median8=np.median(past[-8:]),
                ar3=ar_interval(past, 3), ar8=ar_interval(past, 8),
                dar3=past[-1] + ar_interval(np.diff(past), 3), dar8=past[-1] + ar_interval(np.diff(past), 8))


def run(folder, out, forecast, count):
    names = sorted(p.stem for p in folder.glob('*.ecg'))
    if not names:
        raise SystemExit(f'no .ecg annotation files in {folder}; use --download')
    data = []
    for name in names:
        rr, normal = intervals(folder / name)
        picks = windows(rr, normal, count)
        if picks:
            data.append((name, rr, picks))
    rows = []
    for seconds in CONTEXT_SECONDS:
        pasts = [[past_of(rr, i, seconds) for i in picks] for _, rr, picks in data]
        feats = [np.stack([lags(p) for p in ps]) for ps in pasts]
        change = [np.array([rr[i] - np.median(p) for i, p in zip(picks, ps)])
                  for (_, rr, picks), ps in zip(data, pasts)]
        pooled = {half: fit_pooled(np.concatenate(feats[1 - half::2]), np.concatenate(change[1 - half::2]))
                  for half in (0, 1)}                          # trained on the other half
        dfeats = [np.stack([lags(np.diff(p)) for p in ps]) for ps in pasts]
        step = [np.array([rr[i] - p[-1] for i, p in zip(picks, ps)]) for (_, rr, picks), ps in zip(data, pasts)]
        pooled_diff = {half: fit_pooled(np.concatenate(dfeats[1 - half::2]), np.concatenate(step[1 - half::2]))
                       for half in (0, 1)}
        for n, ((name, rr, picks), ps) in enumerate(zip(data, pasts)):
            cache = out / 'forecasts' / f'{name}_{seconds}s_{count}.npy'
            if cache.exists():
                model = np.load(cache)
            else:
                model = np.array([f[0] for f in forecast(ps, 4)])
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, model)
            assert len(model) == len(picks), cache
            other, stepped = feats[n] @ pooled[n % 2], dfeats[n] @ pooled_diff[n % 2]
            for i, p, m, extra, change_ms in zip(picks, ps, model, other, stepped):
                guesses = dict(simple(p), model=m, pooled=np.median(p) + extra, pooled_diff=p[-1] + change_ms)
                for method, g in guesses.items():
                    error = abs(float(np.clip(g, *LIMITS_MS)) - rr[i])
                    rows.append(dict(record=name, context_s=seconds, method=method, mae_ms=error,
                                     within40=float(error <= 40)))
            print(seconds, name, flush=True)
    return pd.DataFrame(rows)


def report(df, out, tag, boot=10000):
    record = df.groupby(['context_s', 'method', 'record'])[['mae_ms', 'within40']].mean()
    summary = record.groupby(['context_s', 'method']).mean()
    summary.to_csv(out / f'summary{tag}.csv')
    rng, rows = np.random.default_rng(0), []
    for seconds in CONTEXT_SECONDS:
        block = []
        for base in [m for m in record.loc[seconds].index.get_level_values(0).unique() if m != 'model']:
            d = (record.loc[seconds, 'model'].mae_ms - record.loc[seconds, base].mae_ms).to_numpy()
            means = d[rng.integers(len(d), size=(boot, len(d)))].mean(1)
            block.append(dict(context_s=seconds, reference=base, records=len(d), mean_diff=d.mean(),
                              median_diff=np.median(d), ci_low=np.quantile(means, .025),
                              ci_high=np.quantile(means, .975),
                              p=q.wilcoxon(d).pvalue if np.any(d != 0) else 1.))
        for row, adj in zip(block, q.holm([r['p'] for r in block])):
            rows.append({**row, 'p_holm': adj})
    paired = pd.DataFrame(rows)
    paired.to_csv(out / f'paired{tag}.csv', index=False)
    print(summary.round(3).to_string())
    print('\n', paired.round(3).to_string(index=False))
    for seconds, part in paired.groupby('context_s'):
        print(f'{seconds:>4} s context:', 'PASS' if (part.ci_high < 0).all() else 'fail')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--db', default='nsr2db')
    a.add_argument('--download', action='store_true')
    a.add_argument('--backend', choices=['timesfm', 'chronos'], default='timesfm')
    a.add_argument('--targets', type=int, default=100, help='next-interval forecasts per record')
    a.add_argument('--out', type=Path, default=Path('results_rr'))
    a.add_argument('--model')
    a.add_argument('--device', default='cpu')
    a.add_argument('--batch', type=int, default=16)
    args = a.parse_args()
    folder = Path('data') / args.db
    if args.download:
        download(args.db, folder)
    out = args.out / args.db / args.backend
    out.mkdir(parents=True, exist_ok=True)
    df = run(folder, out, make_forecaster(args.backend, args.model, args.device, args.batch), args.targets)
    tag = f'_{args.db}_{args.backend}'
    df.to_csv(out / f'per_target{tag}.csv', index=False)
    report(df, out, tag)


if __name__ == '__main__':
    main()
