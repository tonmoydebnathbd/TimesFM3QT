"""Why does uneven rhythm flatten the forecast beat? Exploratory: both halves were already seen.

blur       Is the unchanged-input forecast like an average of beats at uncertain times? The past
           median beat is shifted by the patient's own interval deviations and averaged. It should
           be closer to the forecast than the sharp median beat, and closer than the same average
           built from another patient's deviations. Both, or the explanation is dropped.
           Uses saved forecasts of every target; no model.
shap       Exact Shapley value of evening each of the 5 past intervals (6 beats) on the forecast
           R height.
occlusion  Forecast R height after hiding one P, QRS or T of one past beat behind a straight line,
           on the unchanged and on the evenly spaced input.
figure     One example, the sampled target at the 75th percentile of rhythm irregularity.

shap and occlusion use a fixed random sample of targets (one per record first) and need the model.
R height is the forecast's height near the predicted R time, as a fraction of the past median R
height, so none of it uses the truth. Outputs: <out>/<backend>/*_<backend>.*
Run qt_context.py, and for chronos also reshape_study.py --backend chronos, first.
"""
import argparse
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

import qt_context as q
from explain import records
from reshape_study import expected_r, median_template, place, regularise

K, BLUR_K = 6, 12
WINDOW = 30                                   # samples each side of the predicted R (120 ms)
PARTS = ['P', 'QRS', 'T']


def shapley(value, n):
    """Exact Shapley values; value[mask] is the output with the players in the bit mask switched on."""
    phi = np.zeros(n)
    for i in range(n):
        for mask in range(2 ** n):
            if not mask >> i & 1:
                size = bin(mask).count('1')
                weight = factorial(size) * factorial(n - size - 1) / factorial(n)
                phi[i] += weight * (value[mask | 1 << i] - value[mask])
    return phi


def occlude(x, a, b):
    """x with x[a:b] replaced by the straight line between its neighbours."""
    a, b = max(1, a), min(len(x) - 1, b)
    out = x.copy()
    if b > a:
        out[a:b] = np.linspace(x[a - 1], x[b], b - a + 2)[1:-1]
    return out


def blur(beat, offsets):
    """Average of `beat` delayed by each offset (in samples)."""
    i = np.arange(len(beat))
    return np.mean([beat[np.clip(i - d, 0, len(beat) - 1)] for d in offsets], axis=0)


def height(wave, at, past_height, sign):
    """R height near `at`, above the level just before it, relative to the past R height."""
    lo, hi = max(0, at - 10), min(len(wave), at + 11)
    r = lo + int(np.argmax(sign * wave[lo:hi]))
    base = np.median(wave[max(0, r - 30):max(1, r - 10)])
    return sign * (wave[r] - base) / past_height


def past_height(t):
    past = t['past']
    return np.median([t['sign'] * (past[r] - np.median(past[r - 30:r - 10])) for r in t['peaks'][-K:]])


def forecast_height(p, t):
    return height(place(p, t, K), expected_r(t, K), past_height(t), t['sign'])


def evened(t, mask):
    """The past with the intervals in the bit mask set to the median, and the new R positions."""
    marks = t['peaks'][-K:] - t['starts'][K]
    usual = q.median_rr(t['peaks'], K)
    lengths = np.array([usual if mask >> i & 1 else n for i, n in enumerate(np.diff(marks))])
    past = regularise(t['past'], t['starts'][K], t['peaks'], K, lengths=lengths)
    return past, np.r_[marks[0], marks[0] + np.cumsum(lengths)]


def occlusions(t, mask):
    """The input, then one copy per hidden part: beat 0 is the oldest of the K."""
    past, marks = evened(t, mask)
    rr = q.median_rr(t['peaks'], K)
    spans = {'P': (-min(50, int(.3 * rr)), -15), 'QRS': (-15, 16), 'T': (25, min(100, int(.55 * rr)))}
    return [past] + [occlude(past, r + spans[part][0], r + spans[part][1]) for r in marks for part in PARTS]


def sample(targets, n):
    """n (record, index) pairs, spread over the records, the same every run."""
    rng = np.random.default_rng(0)
    order = {name: rng.permutation(len(items)) for name, items in targets.items()}
    picked = []
    for round_ in range(max(len(v) for v in order.values())):
        for name in rng.permutation(list(order)):
            if round_ < len(order[name]) and len(picked) < n:
                picked.append((str(name), int(order[name][round_])))
    return picked


def interval(values):
    """Mean and bootstrap 95 % interval."""
    values = np.asarray(values, float)
    means = values[np.random.default_rng(0).integers(len(values), size=(10000, len(values)))].mean(1)
    return values.mean(), np.quantile(means, .025), np.quantile(means, .975)


def cached(path, contexts, forecast):
    if path.exists():
        values = np.load(path)
        assert len(values) == len(contexts), path
        return values
    values = np.stack(forecast(contexts)).astype('float32')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values)
    return values


def run_blur(targets, args, out):
    rng = np.random.default_rng(0)
    deviations = {name: [np.diff(t['peaks'][-BLUR_K - 1:]) - q.median_rr(t['peaks'], BLUR_K) for t in items]
                  for name, items in targets.items()}
    rows = []
    for name, items in targets.items():
        if args.backend == 'timesfm':
            with np.load(args.results / f'{name}.npz') as z:
                assert np.array_equal(z['origin'], [t['origin'] for t in items]), name
                raw = z[f'timesfm_k{BLUR_K}']
        else:
            raw = np.load(args.reshape / 'chronos' / 'forecasts' / f'{name}_raw_k{BLUR_K}.npy')
        assert len(raw) == len(items), name
        others = [n for n in targets if n != name]
        for i, (t, p) in enumerate(zip(items, raw)):
            other = others[rng.integers(len(others))]
            sharp = median_template(t, BLUR_K)
            refs = {'sharp': sharp,
                    'blurred': blur(sharp, deviations[name][i]),
                    'control': blur(sharp, deviations[other][rng.integers(len(deviations[other]))])}
            at, scale, sign = expected_r(t, BLUR_K), past_height(t), t['sign']
            lo, hi = max(0, at - WINDOW), min(q.H, at + WINDOW + 1)
            level = lambda v: v[lo:hi] - np.median(v[lo:hi])
            placed = place(p, t, BLUR_K)
            row = dict(record=name, origin=t['origin'], spread_ms=np.std(deviations[name][i]) * 1000 / q.FS,
                       height_model=height(placed, at, scale, sign))
            for label, ref in refs.items():
                ref = place(ref, t, BLUR_K)
                row[f'rmse_{label}'] = np.sqrt(np.mean((level(placed) - level(ref)) ** 2))
                row[f'height_{label}'] = height(ref, at, scale, sign)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / f'blur_{args.backend}.csv', index=False)
    record = df.drop(columns='origin').groupby('record').mean()
    summary = []
    for other in ['sharp', 'control']:
        for metric in ['rmse', 'height']:
            if metric == 'rmse':
                diff = record.rmse_blurred - record[f'rmse_{other}']
            else:
                diff = (record.height_blurred - record.height_model).abs() - (
                    record[f'height_{other}'] - record.height_model).abs()
            mean, lo, hi = interval(diff)
            summary.append(dict(comparison=f'blurred minus {other}', metric=metric, mean_diff=mean,
                                ci_low=lo, ci_high=hi))
    table = pd.DataFrame(summary)
    table.to_csv(out / f'blur_summary_{args.backend}.csv', index=False)
    print('\nDistance to the forecast; negative means the blurred beat is closer\n', table.round(4).to_string())


def run_shap(targets, picked, forecast, args, out):
    items = [targets[n][i] for n, i in picked]
    contexts = [evened(t, mask)[0] for t in items for mask in range(2 ** (K - 1))]
    values = cached(out / f'shap_forecasts_{args.backend}.npy', contexts, forecast)
    rows = []
    for j, ((name, i), t) in enumerate(zip(picked, items)):
        v = [forecast_height(p, t) for p in values[j * 2 ** (K - 1):(j + 1) * 2 ** (K - 1)]]
        intervals = np.diff(t['peaks'][-K:])
        usual = q.median_rr(t['peaks'], K)
        for a, phi in enumerate(shapley(v, K - 1)):
            rows.append(dict(record=name, origin=t['origin'], intervals_ago=K - 1 - a, shap=phi,
                             deviation_ms=abs(intervals[a] - usual) * 1000 / q.FS,
                             height_unchanged=v[0], height_even=v[-1]))
    df = pd.DataFrame(rows)
    df.to_csv(out / f'shap_{args.backend}.csv', index=False)
    table = pd.DataFrame([dict(intervals_ago=a, **dict(zip(['shap', 'ci_low', 'ci_high'], interval(g.shap))),
                               deviation_ms=g.deviation_ms.mean()) for a, g in df.groupby('intervals_ago')])
    table.to_csv(out / f'shap_summary_{args.backend}.csv', index=False)
    print('\nGain in forecast R height from evening each interval (1 = the latest)\n', table.round(4).to_string())


def run_occlusion(targets, picked, forecast, args, out):
    items = [targets[n][i] for n, i in picked]
    rows = []
    for label, mask in [('unchanged', 0), ('even', 2 ** (K - 1) - 1)]:
        contexts = [c for t in items for c in occlusions(t, mask)]
        n = 1 + K * len(PARTS)
        values = cached(out / f'occlusion_forecasts_{label}_{args.backend}.npy', contexts, forecast)
        for j, ((name, _), t) in enumerate(zip(picked, items)):
            v = [forecast_height(p, t) for p in values[j * n:(j + 1) * n]]
            for m, drop in enumerate(v[0] - np.array(v[1:])):
                rows.append(dict(record=name, origin=t['origin'], input=label, beats_ago=K - m // len(PARTS),
                                 part=PARTS[m % len(PARTS)], drop=drop))
    df = pd.DataFrame(rows)
    df.to_csv(out / f'occlusion_{args.backend}.csv', index=False)
    table = pd.DataFrame([dict(input=a, part=b, beats_ago=c, **dict(zip(['drop', 'ci_low', 'ci_high'],
                                                                      interval(g['drop']))))
                          for (a, b, c), g in df.groupby(['input', 'part', 'beats_ago'])])
    table.to_csv(out / f'occlusion_summary_{args.backend}.csv', index=False)
    print('\nDrop in forecast R height when a part is hidden (1 = the latest beat)\n', table.round(4).to_string())


def run_figure(targets, picked, args, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    items = [targets[n][i] for n, i in picked]
    spread = [np.std(np.diff(t['peaks'][-K:])) for t in items]
    j = int(np.argsort(spread)[int(.75 * (len(items) - 1))])
    name, t = picked[j][0], items[j]
    full = 2 ** (K - 1)
    forecasts = np.load(out / f'shap_forecasts_{args.backend}.npy')[j * full:(j + 1) * full]
    shap = pd.read_csv(out / f'shap_summary_{args.backend}.csv')
    occl = pd.read_csv(out / f'occlusion_summary_{args.backend}.csv')
    s = lambda v: np.arange(len(v)) / q.FS
    fig, (wave, bars, heat) = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True,
                                           gridspec_kw=dict(width_ratios=[1.5, 1, 1.1]))
    wave.plot(s(t['y']), t['y'], color='0.65', lw=.8, label='recorded')
    for p, colour, label in [(forecasts[0], 'C3', 'unchanged input'), (forecasts[-1], 'C0', 'evenly spaced input')]:
        wave.plot(s(p), place(p, t, K), colour, lw=.8, label=label)
    wave.set_title('(a) Example forecast', fontsize=8)
    wave.set_xlabel('s (forecasts placed at predicted R time)')
    wave.set_ylabel('mV')
    wave.set_ylim(top=wave.get_ylim()[1] + .5 * np.ptp(wave.get_ylim()))        # room for the legend
    wave.legend(fontsize=6, loc='upper center', ncol=2, frameon=False)
    bars.bar(shap.intervals_ago, shap['shap'], yerr=[shap['shap'] - shap.ci_low, shap.ci_high - shap['shap']])
    bars.set_title('(b) SHAP: gain from evening', fontsize=8)
    bars.set_xticks(shap.intervals_ago)
    bars.set_xlabel('intervals before forecast')
    bars.set_ylabel('R height gain')
    part = occl[occl.input == 'unchanged'].pivot(index='part', columns='beats_ago', values='drop').loc[PARTS]
    part = part[part.columns[::-1]]
    limit = np.abs(part.to_numpy()).max() or 1
    image = heat.imshow(part, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    heat.set_xticks(range(K), part.columns)
    heat.set_yticks(range(len(PARTS)), PARTS)
    heat.set_xlabel('beats before forecast')
    heat.set_title('(c) Occlusion: R height drop', fontsize=8)
    fig.colorbar(image, ax=heat)
    for axis in fig.axes:
        axis.tick_params(labelsize=6)
        axis.xaxis.label.set_size(7)
        axis.yaxis.label.set_size(7)
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'figure_{args.backend}.{extension}', dpi=300)
    print(f'\nfigure: record {name}, forecast origin {t["origin"]}')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--results', type=Path, default=Path('results'))
    a.add_argument('--reshape', type=Path, default=Path('results_reshape'))
    a.add_argument('--out', type=Path, default=Path('results_explain'))
    a.add_argument('--backend', choices=['timesfm', 'chronos'], default='timesfm')
    a.add_argument('--model', help='default: TimesFM 3.0 or Chronos-2, matching --backend')
    a.add_argument('--device', default='cpu')
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--targets', type=int, default=100, help='sample size for shap and occlusion')
    a.add_argument('--figure-only', action='store_true', help='redraw from saved outputs; no model needed')
    args = a.parse_args()
    out = args.out / args.backend
    out.mkdir(parents=True, exist_ok=True)
    targets = dict(records(args.data))
    picked = sample(targets, args.targets)
    if args.figure_only:
        run_figure(targets, picked, args, out)
        return
    run_blur(targets, args, out)
    if args.backend == 'chronos':
        from improve import make_forecaster
        model = make_forecaster('chronos', args.model, args.device, args.batch)
        forecast = lambda contexts: model(contexts, q.H)
    else:
        forecast = q.timesfm_forecaster(args.model or 'google/timesfm-3.0-pytorch', args.device, args.batch)
    run_shap(targets, picked, forecast, args, out)
    run_occlusion(targets, picked, forecast, args, out)
    run_figure(targets, picked, args, out)


if __name__ == '__main__':
    main()
