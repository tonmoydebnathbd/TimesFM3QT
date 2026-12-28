"""Checks on synthetic ECG. They test the code, not any model."""
import numpy as np

from qt_context import FS, H, CONTEXT_BEATS, beats_from_annotation, score, targets, template


def synthetic(n=40, rr=200):
    x, sample, symbol = np.zeros(n * rr + H), [], []
    t = np.arange(len(x))
    for i in range(n):
        r = 100 + i * rr
        for c, shift, amp, width in [('p', -40, .15, 6), ('N', 0, 1., 3), ('t', 60, .3, 12)]:
            x += amp * np.exp(-.5 * ((t - r - shift) / width) ** 2)
            sample += [r + shift - 3 * width, r + shift, r + shift + 3 * width]
            symbol += ['(', c, ')']
    return x, sample, symbol


def test_periodic_template_is_exact():
    x, sample, symbol = synthetic()
    item = list(targets(x, beats_from_annotation(sample, symbol)))[-5]
    for k in CONTEXT_BEATS:
        s = score(template(item['past'], item['peaks'], k, item['rr']), item)
        assert s['timing_ms'] <= 4 and abs(s['amp_ratio'] - 1) < .05 and s['beat_rmse'] < .02, s


def test_past_does_not_depend_on_future():
    x, sample, symbol = synthetic()
    beats = beats_from_annotation(sample, symbol)
    first = list(targets(x, beats))[0]
    changed = x.copy()
    changed[first['origin']:] += np.random.default_rng(0).normal(0, 1, len(x) - first['origin'])
    second = list(targets(changed, beats))[0]
    assert np.array_equal(first['past'], second['past'])
    assert first['starts'] == second['starts'] and first['sign'] == second['sign']
    assert np.array_equal(first['peaks'], second['peaks'])


if __name__ == '__main__':
    test_periodic_template_is_exact()
    test_past_does_not_depend_on_future()
    print('ok')
