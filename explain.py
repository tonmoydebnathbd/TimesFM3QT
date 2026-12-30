"""Why does a beat forecast fail: timing or shape, and in which part of the beat?

diagnose  splits saved forecasts (results/*.npz) into timing and shape error. No model needed.
probe     feeds TimesFM a real beat repeated with a controlled amount of rhythm jitter. If flat
          forecasts come from timing uncertainty, peaks should be sharp at zero jitter and shrink
          as jitter grows. If they are flat at zero jitter, that explanation is wrong.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

import qt_context as q

TIMING_MS = 40                  # later or earlier than this is a timing failure
SHAPE_R, AMP = .9, (.7, 1.3)    # outside these (after alignment) is a shape failure
JITTER_MS = [0, 10, 20, 40, 80]


def records(data):
    for path in sorted(data.glob('*.q1c')):
        record = wfdb.rdrecord(str(data / path.stem))
        ann = wfdb.rdann(str(data / path.stem), 'q1c')
        items = list(q.targets(record.p_signal[:, 0], q.beats_from_annotation(ann.sample, ann.symbol)))
        if items:
            yield path.stem, items


def diagnose_beat(p, t):
    """Scores for one forecast, with squared error split by beat segment."""
    s = q.score(p, t)
    y = t['y']
    lo, hi = max(0, t['peak'] - 50), min(q.H, t['peak'] + 51)     # R within 200 ms of the truth
    shift = lo + int(np.argmax(t['sign'] * p[lo:hi])) - t['peak']
    moved = p[np.clip(np.arange(q.H) + shift, 0, q.H - 1)]
    for part, a, b in [('P', t['pon'], t['qon']), ('QRS', t['qon'], t['qoff'] + 1),
                       ('ST_T', t['qoff'] + 1, t['toff'] + 1)]:
        s[f'{part}_raw'] = np.mean((p[a:b] - y[a:b]) ** 2)
        s[f'{part}_shape'] = np.mean((moved[a:b] - y[a:b]) ** 2)
    late = s['timing_ms'] > TIMING_MS
    bad = s['aligned_beat_r'] < SHAPE_R or not AMP[0] <= s['amp_ratio'] <= AMP[1]
    s['failure'] = 'both' if late and bad else 'timing' if late else 'shape' if bad else 'good'
    return s


def diagnose(args):
    rows = []
    for name, items in records(args.data):
        with np.load(args.results / f'{name}.npz') as z:
            assert np.array_equal(z['origin'], [t['origin'] for t in items]), name
            for method in (m for m in z.files if m not in ('truth', 'origin')):
                rows += [dict(record=name, origin=t['origin'], method=method, **diagnose_beat(p, t))
                         for t, p in zip(items, z[method])]
    df = pd.DataFrame(rows)
    df.to_csv(args.out / 'beats.csv', index=False)
    share = df.groupby(['method', 'record']).failure.value_counts(normalize=True).unstack(fill_value=0)
    share = share.groupby('method').mean()
    share.to_csv(args.out / 'failure_types.csv')
    parts = [c for c in df if c.endswith(('_raw', '_shape'))]
    segments = np.sqrt(df.groupby(['method', 'record'])[parts].mean().groupby('method').mean())
    segments.to_csv(args.out / 'segments.csv')
    print('Share of beats by failure type (mean over records)\n', share.round(3).to_string())
    print('\nRMSE by segment in mV: raw, and after aligning R (shape)\n', segments.round(4).to_string())


def jittered(beat, r_at, rr, jitter, beats, rng):
    """`beat` repeated at random intervals. Returns the past, the next 2 s and the next R position."""
    steps = np.maximum(rr + rng.normal(0, jitter, beats + 3), .6 * rr).round().astype(int)
    peaks = np.cumsum(steps)
    origin = peaks[beats - 1] + len(beat) - r_at            # end of the last past beat
    x = np.zeros(origin + q.H + len(beat))
    for p in peaks:
        a = p - r_at
        if a < len(x):
            n = min(len(beat), len(x) - a)
            x[a:a + n] = beat[:n]                           # baseline is 0 after centring
    return x[:origin], x[origin:origin + q.H], peaks[beats] - origin


def probe(args):
    from timesfm3 import TimesFM3Forecaster
    model = TimesFM3Forecaster.from_pretrained(args.model, device=args.device)
    rng = np.random.default_rng(0)
    rows = []
    for name, items in records(args.data):
        t = items[len(items) // 2]
        peaks, past = t['peaks'][-9:], t['past']
        rr = int(np.median(np.diff(peaks)))
        r_at = int(.4 * rr)
        cut = [past[p - r_at:p - r_at + rr] for p in peaks[:-1] if p >= r_at and p - r_at + rr <= len(past)]
        if not cut:
            continue
        beat = np.median(cut, axis=0)
        beat = beat - np.median(beat)
        ramp = np.minimum(1, np.minimum(np.arange(len(beat)), np.arange(len(beat))[::-1]) / 10)
        beat = beat * ramp                                  # no step where beats join
        height = t['sign'] * beat[r_at]
        if height <= .1:
            continue
        for ms in JITTER_MS:
            for trial in range(args.trials):
                x, truth, r_next = jittered(beat, r_at, rr, ms * q.FS / 1000, args.beats, rng)
                p = list(model.predict_batch([x.astype('float32')], horizon=q.H))[0].forecast[:q.H]
                lo, hi = max(0, r_next - rr // 2), min(q.H, r_next + rr // 2)
                guess = lo + int(np.argmax(t['sign'] * p[lo:hi]))
                rows.append(dict(record=name, jitter_ms=ms, trial=trial,
                                 amp_ratio=t['sign'] * (p[guess] - np.median(p)) / height,
                                 timing_ms=abs(guess - r_next) * 1000 / q.FS))
        print(name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / 'probe.csv', index=False)
    summary = df.groupby(['jitter_ms', 'record'])[['amp_ratio', 'timing_ms']].mean().groupby('jitter_ms').median()
    summary.to_csv(args.out / 'probe_summary.csv')
    print(summary.round(3).to_string())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('step', choices=['diagnose', 'probe'])
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--results', type=Path, default=Path('results'), help='folder with the .npz forecasts')
    a.add_argument('--out', type=Path, default=Path('results_explain'))
    a.add_argument('--model', default='google/timesfm-3.0-pytorch')
    a.add_argument('--device', default='cpu')
    a.add_argument('--beats', type=int, default=4, help='past beats shown to the model in the probe')
    a.add_argument('--trials', type=int, default=3)
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (diagnose if args.step == 'diagnose' else probe)(args)


if __name__ == '__main__':
    main()
