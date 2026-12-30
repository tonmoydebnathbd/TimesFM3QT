"""Can the QRS flattening of a frozen forecaster be repaired without training?

Every "placed" method predicts the same R time (one median RR after the last R), so they differ
only in shape. Run qt_context.py first: its .npz files supply the raw forecasts and templates.

    median           median of the last k beats (stronger baseline than the mean template)
    raw_placed       saved TimesFM forecast, its R moved to the predicted R time
    regular          TimesFM on a past resampled to a regular rhythm, as forecast
    regular_placed   the same, R moved to the predicted R time
    hybrid           median template around the QRS, regular_placed elsewhere

With --sham, a control is added: the same resampling, but each RR interval takes the length of
the one before it (cyclically), so the rhythm stays irregular. If regularising helps because the
rhythm becomes even, not because samples were resampled, sham forecasts should stay flat.
Outputs for the control go to <out>/sham/, leaving the main tables untouched.

Everything a forecast uses comes from before the forecast origin.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import qt_context as q
from explain import diagnose_beat, records

REGULAR_BEATS = [6, 12]     # with 2 beats there is one interval, so there is nothing to regularise
METRICS = ['timing_ms', 'amp_err_mv', 'amp_ratio', 'beat_rmse', 'aligned_qrs_rmse',
           'aligned_beat_rmse', 'aligned_beat_r', 'good']
QRS_HALF, RAMP = 15, 10     # hybrid: template within 60 ms of R, then a 40 ms crossfade


def regularise(past, start, peaks, k, sham=False, rr=None):
    """past[start:] with every RR between the last k R peaks set to the median RR.

    With sham=True the intervals are instead set to their own lengths rotated by one.

    Only the middle of each interval is resampled. The first half (QRS, T) and the last 30 %
    (P, PR) keep their samples, as does everything before the first and after the last of them.
    """
    ctx, rr = past[start:], rr or q.median_rr(peaks, k)
    marks = peaks[-k:] - start
    out = [ctx[:marks[0]]]
    lengths = np.roll(np.diff(marks), 1) if sham else np.full(len(marks) - 1, rr)
    for a, b, m in zip(marks, marks[1:], lengths):
        n = b - a
        head, tail = int(.5 * min(n, m)), int(.3 * min(n, m))
        middle = ctx[a + head:b - tail]
        stretched = np.interp(np.linspace(0, len(middle) - 1, m - head - tail), np.arange(len(middle)), middle)
        out += [ctx[a:a + head], stretched, ctx[b - tail:b]]
    return np.concatenate(out + [ctx[marks[-1]:]])


def expected_r(t, k):
    """Predicted R position in the forecast, from the past only."""
    return int(np.clip(t['peaks'][-1] + q.median_rr(t['peaks'], k) - len(t['past']), 0, q.H - 1))


def place(p, t, k):
    """Move the forecast's own R (searched near the predicted time) onto the predicted time."""
    at, half = expected_r(t, k), q.median_rr(t['peaks'], k) // 4
    lo, hi = max(0, at - half), min(q.H, at + half + 1)
    found = lo + int(np.argmax(t['sign'] * p[lo:hi]))
    return p[np.clip(np.arange(q.H) + found - at, 0, q.H - 1)]


def median_template(t, k):
    rhat = t['peaks'][-1] + q.median_rr(t['peaks'], k)
    u = len(t['past']) + np.arange(q.H) - rhat
    return np.median([t['past'][np.clip(r + u, 0, len(t['past']) - 1)] for r in t['peaks'][-k:]], axis=0)


def hybrid(template, model, at):
    w = np.clip((QRS_HALF + RAMP - np.abs(np.arange(q.H) - at)) / RAMP, 0, 1)
    return w * template + (1 - w) * model


def run(data, results, out, forecast, sham=False):
    rows = []
    for i, (name, items) in enumerate(records(data)):
        with np.load(results / f'{name}.npz') as z:
            assert np.array_equal(z['origin'], [t['origin'] for t in items]), name
            raw = {m: z[m] for m in z.files if m not in ('truth', 'origin')}
        preds = {'raw_placed_k2': [place(p, t, 2) for t, p in zip(items, raw['timesfm_k2'])]}
        for k in REGULAR_BEATS:
            def reshaped(tag, is_sham):
                cache = out / 'forecasts' / f'{name}_{tag}k{k}.npy'    # lets an interrupted run resume
                if cache.exists():
                    values = np.load(cache)
                    assert len(values) == len(items), cache
                    return values
                values = np.stack(forecast([regularise(t['past'], t['starts'][k], t['peaks'], k, is_sham)
                                            for t in items]))
                cache.parent.mkdir(exist_ok=True)
                np.save(cache, values)
                return values

            regular = reshaped('', False)
            if sham:
                shammed = reshaped('sham_', True)
                preds.update({f'sham_k{k}': shammed,
                              f'sham_placed_k{k}': [place(p, t, k) for t, p in zip(items, shammed)]})
            median = [median_template(t, k) for t in items]
            placed = [place(p, t, k) for t, p in zip(items, regular)]
            preds.update({f'template_medrr_k{k}': raw[f'template_medrr_k{k}'], f'median_k{k}': median,
                          f'raw_k{k}': raw[f'timesfm_k{k}'],
                          f'raw_placed_k{k}': [place(p, t, k) for t, p in zip(items, raw[f'timesfm_k{k}'])],
                          f'regular_k{k}': regular, f'regular_placed_k{k}': placed,
                          f'hybrid_k{k}': [hybrid(m, p, expected_r(t, k))
                                           for t, m, p in zip(items, median, placed)]})
        for method, values in preds.items():
            for t, p in zip(items, values):
                s = diagnose_beat(p, t)
                rows.append(dict(record=name, method=method, split='dev' if i % 2 == 0 else 'confirm',
                                 good=float(s['failure'] == 'good'), **{m: s[m] for m in METRICS if m != 'good'}))
        print(name, len(items), flush=True)
    return pd.DataFrame(rows)


def pairs():
    out = []
    for k in REGULAR_BEATS:
        out += [(f'regular_placed_k{k}', f'raw_placed_k{k}'),      # gate 1: does regularising repair shape?
                (f'regular_placed_k{k}', f'median_k{k}'),          # gate 2: does it beat the template?
                (f'hybrid_k{k}', f'median_k{k}'),
                (f'median_k{k}', f'template_medrr_k{k}')]
    return out


def sham_pairs():
    """A separate Holm family, so adding the control does not change the main comparisons."""
    out = []
    for k in REGULAR_BEATS:
        out += [(f'regular_placed_k{k}', f'sham_placed_k{k}'),     # gate: is evenness what helps?
                (f'sham_placed_k{k}', f'raw_placed_k{k}')]         # what resampling alone does
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--results', type=Path, default=Path('results'))
    a.add_argument('--out', type=Path, default=Path('results_reshape'))
    a.add_argument('--model', default='google/timesfm-3.0-pytorch')
    a.add_argument('--device', default='cpu')
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--sham', action='store_true', help='add the irregular-rhythm resampling control')
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = run(args.data, args.results, args.out, q.timesfm_forecaster(args.model, args.device, args.batch),
             args.sham)
    df.to_csv(args.out / 'per_target.csv', index=False)
    for split, part in df.groupby('split'):
        print(f'\n== {split}: {part.record.nunique()} records')
        (args.out / split).mkdir(exist_ok=True)
        q.analyse(part[~part.method.str.startswith('sham')], args.out / split, metrics=METRICS, pairs=pairs())
        if args.sham:
            (args.out / 'sham' / split).mkdir(parents=True, exist_ok=True)
            q.analyse(part, args.out / 'sham' / split, metrics=METRICS, pairs=sham_pairs())


if __name__ == '__main__':
    main()
