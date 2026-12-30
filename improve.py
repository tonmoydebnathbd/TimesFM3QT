"""Can a generic (not ECG-trained) forecaster be used better, without training?

All arms start from the evenly spaced past (see reshape_study.py) and are compared with the
median-beat template. Choose on --split dev; test the chosen arm once on --split confirm.

    regular      evenly spaced past, 12 beats (the current best)
    long         the same with up to 24 past beats
    residual     median template + forecast of what the template misses in the past
    blend        average of regular and the median template (no extra forecasts)
    *_rrfm       next R time forecast by the model from the past RR intervals
    median_rrar  the same from a ridge autoregression on those intervals (simple baseline)
    median_rr8   the same from the mean of the last 8 intervals (simple baseline)
    median_rrlast  the same from the last interval (added after the nsr2db results)
    residual_rrfm  the two dev winners together; the arm to test on confirm

Backends: timesfm (TimesFM-3) or chronos (Chronos-2, `pip install chronos-forecasting`).
Result files carry both names, e.g. results_improve/chronos/dev/paired_chronos_dev.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import qt_context as q
from explain import diagnose_beat, records
from reshape_study import METRICS, expected_r, median_template, place, regularise

K, LONG = 12, 24
SHAPE_ARMS = ['regular', 'long', 'residual', 'blend', 'residual_rrfm']
TIMING_ARMS = ['median_rrfm', 'regular_rrfm', 'residual_rrfm', 'median_rrar', 'median_rr8', 'median_rrlast']
ARMS = list(dict.fromkeys(SHAPE_ARMS + TIMING_ARMS))


def long_past(t):
    peaks = t['peaks']
    k = min(LONG, len(peaks) - 1)
    start = max(0, int(peaks[-k] - .4 * np.median(np.diff(peaks[-k - 1:]))))
    return regularise(t['past'], start, peaks, k, rr=q.median_rr(peaks, K))   # same spacing as regular


def residual_past(t):
    """Evenly spaced past minus the median beat repeated at the same spacing."""
    peaks, rr = t['peaks'], q.median_rr(t['peaks'], K)
    start = t['starts'][K]
    x, first, before = regularise(t['past'], start, peaks, K), peaks[-K] - start, int(.4 * rr)
    u = np.arange(rr) - before
    beat = np.median([t['past'][np.clip(r + u, 0, len(t['past']) - 1)] for r in peaks[-K:]], axis=0)
    out = x - beat[(np.arange(len(x)) - first + before) % rr]
    return out[max(0, first - before):]


def ar_interval(intervals, order=3, ridge=.01):
    """Next RR interval from a ridge autoregression fitted to this past only."""
    middle = np.median(intervals)
    d = intervals - middle
    if len(d) < 2 * order + 2:
        return middle
    x = np.stack([d[i - order:i] for i in range(order, len(d))])
    y = d[order:]
    w = np.linalg.solve(x.T @ x + (ridge * len(y) * d.var() + 1e-9) * np.eye(order), x.T @ y)
    return middle + w @ d[-order:]


def make_forecaster(backend, model, device, batch):
    """Returns f(list of 1-D pasts, horizon) -> list of point forecasts."""
    if backend == 'timesfm':
        from timesfm3 import TimesFM3Forecaster
        net = TimesFM3Forecaster.from_pretrained(model or 'google/timesfm-3.0-pytorch', device=device)

        def one(chunk, h):
            return [np.asarray(r.forecast).reshape(-1)[:h] for r in net.predict_batch(chunk, horizon=h)]
    else:
        import torch
        from chronos import Chronos2Pipeline
        net = Chronos2Pipeline.from_pretrained(model or 'amazon/chronos-2', device_map=device)

        def one(chunk, h):
            _, median = net.predict_quantiles([torch.tensor(c) for c in chunk], prediction_length=h,
                                              quantile_levels=[.5])
            return [m.cpu().numpy().reshape(-1)[:h] for m in median]

    def forecast(contexts, h):
        result = []
        for i in range(0, len(contexts), batch):
            result += one([np.asarray(c, 'float32') for c in contexts[i:i + batch]], h)
        return result
    return forecast


def cached(path, contexts, h, forecast):
    if path.exists():
        values = np.load(path)
        assert len(values) == len(contexts), path
        return values
    values = np.stack(forecast(contexts, h))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values)
    return values


def run(data, out, forecast, split, reuse=None):
    rows = []
    for i, (name, items) in enumerate(records(data)):
        half = 'dev' if i % 2 == 0 else 'confirm'            # same split as reshape_study.py
        if split not in (half, 'all'):
            continue
        store = out / 'forecasts'
        old = reuse / f'{name}_k{K}.npy' if reuse else None
        regular = (np.load(old) if old and old.exists() else
                   cached(store / f'{name}_regular.npy',
                          [regularise(t['past'], t['starts'][K], t['peaks'], K) for t in items], q.H, forecast))
        longer = cached(store / f'{name}_long.npy', [long_past(t) for t in items], q.H, forecast)
        resid = cached(store / f'{name}_residual.npy', [residual_past(t) for t in items], q.H, forecast)
        rr = cached(store / f'{name}_rr.npy', [np.diff(t['peaks']) for t in items], 4, forecast)
        preds = {m: [] for m in ['median'] + ARMS}
        for t, reg, lng, res, next_rr in zip(items, regular, longer, resid, rr):
            assert len(reg) == q.H, 'saved forecasts do not match these targets'
            med, placed, at = median_template(t, K), place(reg, t, K), expected_r(t, K)
            usual = q.median_rr(t['peaks'], K)
            intervals = np.diff(t['peaks']).astype(float)

            def limit(value):
                return int(round(float(np.clip(value, .5 * usual, 1.5 * usual))))

            def shifted(values, interval):              # move a forecast to a new R time
                return values[np.clip(np.arange(q.H) - (interval - usual), 0, q.H - 1)]

            def beat_at(interval):                      # median template at a new R time
                u = len(t['past']) + np.arange(q.H) - (t['peaks'][-1] + interval)
                return np.median([t['past'][np.clip(r + u, 0, len(t['past']) - 1)]
                                  for r in t['peaks'][-K:]], axis=0)

            guess = limit(next_rr[0])
            preds['median'].append(med)
            preds['regular'].append(placed)
            preds['long'].append(place(lng, t, K))
            preds['residual'].append(med + res)
            preds['blend'].append(.5 * (med + placed))
            preds['median_rrfm'].append(beat_at(guess))
            preds['regular_rrfm'].append(shifted(placed, guess))
            preds['residual_rrfm'].append(shifted(med + res, guess))
            preds['median_rrar'].append(beat_at(limit(ar_interval(intervals))))
            preds['median_rr8'].append(beat_at(limit(intervals[-8:].mean())))
            preds['median_rrlast'].append(beat_at(limit(intervals[-1])))
        for method, values in preds.items():
            for t, p in zip(items, values):
                s = diagnose_beat(p, t)
                rows.append(dict(record=name, method=method, good=float(s['failure'] == 'good'),
                                 **{m: s[m] for m in METRICS if m != 'good'}))
        print(name, len(items), flush=True)
    return pd.DataFrame(rows)


def pairs():
    return ([(m, 'median') for m in ARMS] + [(m, 'regular') for m in ['long', 'residual', 'blend']]
            + [('median_rrfm', 'median_rrar'), ('median_rrfm', 'median_rr8'),
               ('median_rrfm', 'median_rrlast')])


def verdict(table):
    """The two gates, read from the paired table. Lower is better for both metrics."""
    for metric, label, arms in [('aligned_beat_rmse', 'shape', SHAPE_ARMS), ('timing_ms', 'timing', TIMING_ARMS)]:
        rows = table[(table.reference == 'median') & (table.metric == metric) & table.new.isin(arms)]
        for r in rows.itertuples():
            print(f'{label:6} {r.new:13} {r.mean_diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]',
                  'PASS' if r.ci_high < 0 else 'fail')
    print('\nModel against simple RR baselines, timing in ms')
    for r in table[(table.new == 'median_rrfm') & (table.metric == 'timing_ms')
                   & (table.reference != 'median')].itertuples():
        print(f'  vs {r.reference:12} {r.mean_diff:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--backend', choices=['timesfm', 'chronos'], default='timesfm')
    a.add_argument('--split', choices=['dev', 'confirm', 'all'], default='dev')
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--reshape', type=Path, default=Path('results_reshape/forecasts'),
                   help='saved evenly spaced TimesFM forecasts, reused if present')
    a.add_argument('--out', type=Path, default=Path('results_improve'))
    a.add_argument('--model')
    a.add_argument('--device', default='cpu')
    a.add_argument('--batch', type=int, default=16)
    args = a.parse_args()
    out = args.out / args.backend
    forecast = make_forecaster(args.backend, args.model, args.device, args.batch)
    df = run(args.data, out, forecast, args.split, args.reshape if args.backend == 'timesfm' else None)
    (out / args.split).mkdir(parents=True, exist_ok=True)
    tag = f'_{args.backend}_{args.split}'
    df.to_csv(out / args.split / f'per_target{tag}.csv', index=False)
    q.analyse(df, out / args.split, suffix=tag, metrics=METRICS, pairs=pairs())
    print('\nAgainst the median template (mean difference, 95% CI)')
    verdict(pd.read_csv(out / args.split / f'paired{tag}.csv'))


if __name__ == '__main__':
    main()
