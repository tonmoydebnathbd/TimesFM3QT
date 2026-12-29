"""Context-length study on the QT Database: frozen TimesFM-3 vs history-only templates.

One forecast target is a whole beat (P onset to T offset) from the cardiologist
annotations (.q1c). The forecast starts at the previous beat's annotated T offset.
Inputs, beat detection, alignment and peak polarity use only samples before it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import wilcoxon

FS = 250
H = 2 * FS                      # 2 s forecast
CONTEXT_BEATS = [2, 4, 6, 12]   # identical targets for every value
ALIGNED = ['aligned_qrs_rmse', 'aligned_beat_rmse', 'aligned_beat_r']
QRS_SYMBOLS = set('NLRBAaJSVrFejnE/fQ?')
METRICS = ['timing_ms', 'amp_err_mv', 'amp_ratio', 'peak_mae_mv', 'qrs_rmse', 'beat_rmse', 'beat_r']


def beats_from_annotation(sample, symbol):
    """Group '(' peak ')' triples into beats with P, QRS and T fiducials."""
    beats, pending = [], {}
    for i, (s, c) in enumerate(zip(sample, symbol)):
        on = int(sample[i - 1]) if i and symbol[i - 1] == '(' else None
        off = int(sample[i + 1]) if i + 1 < len(sample) and symbol[i + 1] == ')' else None
        if c == 'p':
            pending = {'pon': on}
        elif c in QRS_SYMBOLS:
            beats.append({**pending, 'qon': on, 'r': int(s), 'qoff': off})
            pending = {}
        elif c == 't' and beats and off is not None:
            beats[-1]['toff'] = off      # the last T mark wins for biphasic T
    return beats


def detect_r(x):
    """R peaks and dominant polarity, computed from the given (past) samples only."""
    b, a = butter(2, [5, 20], 'bandpass', fs=FS)
    energy = np.convolve(filtfilt(b, a, x) ** 2, np.ones(25) / 25, mode='same')
    rough, _ = find_peaks(energy, distance=int(.25 * FS), height=.25 * np.percentile(energy, 98))
    windows = [(max(0, p - 20), min(len(x), p + 21)) for p in rough]
    if not windows:
        return np.array([], int), 1
    base = [np.median(x[max(0, p - 75):p + 75]) for p in rough]
    up = np.median([x[lo:hi].max() - m for (lo, hi), m in zip(windows, base)])
    down = np.median([m - x[lo:hi].min() for (lo, hi), m in zip(windows, base)])
    sign = 1 if up >= down else -1
    peaks = [lo + int(np.argmax(sign * x[lo:hi])) for lo, hi in windows]
    return np.unique(peaks), sign


def template(past, peaks, k, rr):
    """Mean of the last k beats, aligned on R and placed one RR after the last R."""
    rhat = peaks[-1] + rr
    u = len(past) + np.arange(H) - rhat                 # time relative to predicted R
    stack = [past[np.clip(r + u, 0, len(past) - 1)] for r in peaks[-k:]]
    return np.mean(stack, axis=0)


def true_peak(x, r, sign):
    """R extremum within 40 ms of the annotated sample. For scoring only.

    The annotation can sit a sample off the tip of a narrow QRS, which understates the recorded height.
    """
    lo, hi = max(0, r - int(.04 * FS)), min(len(x), r + int(.04 * FS) + 1)
    return lo + int(np.argmax(sign * x[lo:hi]))


def median_rr(peaks, k):
    """Median of the last k RR intervals."""
    return int(round(float(np.median(np.diff(peaks[-k - 1:])))))


def skipped_beats(x, origin, r):
    """R peaks detected between the forecast origin and the target R (0.2 s guard).

    A diagnostic only: it reads samples after the origin and never feeds a forecast.
    """
    peaks, _ = detect_r(x)
    return int(np.sum((peaks > origin) & (peaks < r - int(.2 * FS))))


def targets(x, beats):
    """Yield eligible targets with everything derived from the past attached."""
    for prev, cur in zip(beats, beats[1:]):
        need = [prev.get('toff'), cur.get('pon'), cur.get('qon'), cur.get('qoff'), cur.get('toff')]
        if any(v is None for v in need):
            continue
        origin, pon, qon, qoff, toff = need
        if not (origin <= pon < qon < qoff < toff <= origin + H and qon >= 5 and origin + H <= len(x)):
            continue
        offset = max(0, origin - 30 * FS)
        past = x[offset:origin]
        if len(past) < 5 * FS or not np.isfinite(x[offset:origin + H]).all():
            continue
        peaks, sign = detect_r(past)
        if len(peaks) < max(CONTEXT_BEATS) + 1:
            continue
        rr = int(peaks[-1] - peaks[-2])
        starts = {k: max(0, int(peaks[-k] - .4 * np.median(np.diff(peaks[-k - 1:])))) for k in CONTEXT_BEATS}
        yield dict(past=past, y=x[origin:origin + H], peaks=peaks, sign=sign, rr=rr, starts=starts,
                   skipped=skipped_beats(x[offset:origin + H], origin - offset, cur['r'] - offset),
                   origin=origin, pon=pon - origin, qon=qon - origin, qoff=qoff - origin,
                   toff=toff - origin, peak=true_peak(x, cur['r'], sign) - origin)


def score(p, t):
    y, beat, qrs = t['y'], slice(t['pon'], t['toff'] + 1), slice(t['qon'], t['qoff'] + 1)
    base = lambda v: np.median((v if t['qon'] >= 5 else np.r_[t['past'][-5:], v])[max(0, t['qon'] - 5):max(5, t['qon'])])
    centre = t['peaks'][-1] + t['rr'] - len(t['past'])
    lo = int(np.clip(centre - t['rr'] // 2, 0, H - 1))
    hi = int(np.clip(centre + t['rr'] // 2 + 1, lo + 1, H))
    guess = lo + int(np.argmax(t['sign'] * p[lo:hi]))
    a_ref, a_pred = y[t['peak']] - base(y), p[guess] - base(p)
    a, b = p[beat], y[beat]
    flat = a.std() < 1e-9 or b.std() < 1e-9
    # Shape only: move the forecast so its R sits on the recorded R. Uses the truth, so it is a
    # diagnostic and not an achievable forecast.
    moved = p[np.clip(np.arange(H) + guess - t['peak'], 0, H - 1)]
    c = moved[beat]
    aligned = dict(aligned_qrs_rmse=np.sqrt(np.mean((moved[qrs] - y[qrs]) ** 2)),
                   aligned_beat_rmse=np.sqrt(np.mean((c - b) ** 2)),
                   aligned_beat_r=0. if c.std() < 1e-9 or b.std() < 1e-9 else np.corrcoef(c, b)[0, 1])
    return dict(timing_ms=abs(guess - t['peak']) * 1000 / FS,
                amp_err_mv=abs(a_pred - a_ref),
                amp_ratio=a_pred / a_ref if abs(a_ref) > .1 else np.nan,
                peak_mae_mv=abs(p[guess] - y[t['peak']]),
                qrs_rmse=np.sqrt(np.mean((p[qrs] - y[qrs]) ** 2)),
                beat_rmse=np.sqrt(np.mean((a - b) ** 2)),
                beat_r=0. if flat else np.corrcoef(a, b)[0, 1], **aligned)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def default_pairs():
    pairs = [(f'timesfm_k{k}', 'timesfm_k2') for k in CONTEXT_BEATS[1:]]
    pairs += [(f'timesfm_k{k}', f'template_k{k}') for k in CONTEXT_BEATS]
    # Added after the first full run. Kept last so the bootstrap draws above do not change.
    pairs += [(f'timesfm_k{k}', f'template_medrr_k{k}') for k in CONTEXT_BEATS]
    pairs += [(f'template_medrr_k{k}', f'template_k{k}') for k in CONTEXT_BEATS]
    return pairs


def analyse(df, out, boot=10000, suffix='', metrics=METRICS, pairs=None):
    record = df.groupby(['method', 'record'])[metrics].mean()
    summary = record.groupby('method').mean()
    if 'amp_ratio' in metrics:
        summary['amp_ratio'] = record.amp_ratio.groupby('method').median()
    summary.to_csv(out / f'summary{suffix}.csv')
    rng = np.random.default_rng(0)
    rows = []
    pairs = pairs or default_pairs()
    for new, ref in pairs:
        block = []
        for m in [m for m in metrics if m != 'amp_ratio']:
            d = (record.loc[new, m] - record.loc[ref, m]).dropna().to_numpy()
            means = d[rng.integers(len(d), size=(boot, len(d)))].mean(1)
            block.append(dict(new=new, reference=ref, metric=m, records=len(d), mean_diff=d.mean(),
                              median_diff=np.median(d), ci_low=np.quantile(means, .025),
                              ci_high=np.quantile(means, .975),
                              p=wilcoxon(d).pvalue if np.any(d != 0) else 1.))
        for row, adj in zip(block, holm([r['p'] for r in block])):
            rows.append({**row, 'p_holm': adj})
    pd.DataFrame(rows).to_csv(out / f'paired{suffix}.csv', index=False)
    print(summary.round(4).to_string())


def timesfm_forecaster(path, device, batch):
    from timesfm3 import TimesFM3Forecaster
    model = TimesFM3Forecaster.from_pretrained(path, device=device)

    def forecast(contexts):
        result = []
        for i in range(0, len(contexts), batch):
            chunk = [c.astype('float32') for c in contexts[i:i + batch]]
            result += [np.asarray(r.forecast).reshape(-1)[:H] for r in model.predict_batch(chunk, horizon=H)]
            print(f'  {len(result)}/{len(contexts)}', flush=True)
        return result
    return forecast


def run(data, out, forecast, limit=None, saved=None):
    """With `saved`, re-score the forecasts in that folder's .npz files instead of forecasting."""
    out.mkdir(parents=True, exist_ok=True)
    rows, log = [], []
    names = sorted(p.stem for p in data.glob('*.q1c'))[:limit]
    if not names:
        raise SystemExit(f'no .q1c files in {data}')
    for name in names:
        record = wfdb.rdrecord(str(data / name))
        assert record.fs == FS, (name, record.fs)
        ann = wfdb.rdann(str(data / name), 'q1c')
        items = list(targets(record.p_signal[:, 0], beats_from_annotation(ann.sample, ann.symbol)))
        log.append(dict(record=name, lead=record.sig_name[0], targets=len(items),
                        targets_with_skips=sum(t['skipped'] > 0 for t in items)))
        if not items:
            continue
        print(name, len(items), flush=True)
        preds = {}
        if saved:
            with np.load(saved / f'{name}.npz') as z:
                assert np.array_equal(z['origin'], [t['origin'] for t in items]), name
                preds = {m: z[m] for m in z.files if m not in ('truth', 'origin')}
        for k in [] if saved else CONTEXT_BEATS:
            preds[f'timesfm_k{k}'] = forecast([t['past'][t['starts'][k]:] for t in items])
            preds[f'template_k{k}'] = [template(t['past'], t['peaks'], k, t['rr']) for t in items]
            preds[f'template_medrr_k{k}'] = [template(t['past'], t['peaks'], k, median_rr(t['peaks'], k))
                                             for t in items]
        if not saved:
            np.savez_compressed(out / f'{name}.npz', truth=np.stack([t['y'] for t in items]),
                            origin=[t['origin'] for t in items], **{m: np.stack(v) for m, v in preds.items()})
        for method, values in preds.items():
            for t, p in zip(items, values):
                assert len(p) == H and np.isfinite(p).all()
                rows.append(dict(record=name, origin=t['origin'], method=method, skipped=t['skipped'],
                                 **score(p, t)))
    pd.DataFrame(log).to_csv(out / 'records.csv', index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'per_target.csv', index=False)
    print('targets', int(sum(r['targets'] for r in log)), 'records', df.record.nunique())
    analyse(df, out)
    # Separate files and a separate Holm family, so the planned comparisons are unaffected.
    analyse(df, out, suffix='_aligned', metrics=ALIGNED)
    clean = df[df.skipped == 0]
    print('targets without skipped beats', len(clean) // df.method.nunique(), 'records', clean.record.nunique())
    if len(clean):
        analyse(clean, out, suffix='_noskip')
        analyse(clean, out, suffix='_aligned_noskip', metrics=ALIGNED)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--out', type=Path, default=Path('results'))
    a.add_argument('--model', default='google/timesfm-3.0-pytorch')
    a.add_argument('--device', default='cpu')
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--limit', type=int, help='first N records, for a trial run')
    a.add_argument('--download', action='store_true')
    a.add_argument('--rescore', type=Path, help='folder with saved .npz forecasts; no model needed')
    args = a.parse_args()
    if args.download:
        wfdb.dl_database('qtdb', str(args.data))
    if args.rescore:
        run(args.data, args.out, None, args.limit, saved=args.rescore)
    else:
        run(args.data, args.out, timesfm_forecaster(args.model, args.device, args.batch), args.limit)


if __name__ == '__main__':
    main()
