"""Checks on synthetic ECG. They test the code, not any model."""
import numpy as np

from qt_context import FS, H, CONTEXT_BEATS, beats_from_annotation, median_rr, score, targets, template
from improve import residual_past
from explainability import blur, occlude, shapley
from reshape_study import regularise
from rr_study import past_of, windows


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


def test_alignment_removes_a_pure_timing_error():
    x, sample, symbol = synthetic()
    item = list(targets(x, beats_from_annotation(sample, symbol)))[-5]
    s = score(np.roll(item['y'], 10), item)
    assert s['timing_ms'] == 40 and s['beat_rmse'] > .1
    assert s['aligned_beat_rmse'] < 1e-9 and s['aligned_beat_r'] > .999


def test_amplitude_uses_the_true_peak_not_the_annotated_sample():
    x, sample, symbol = synthetic()
    shifted = [s + 1 if c == 'N' else s for s, c in zip(sample, symbol)]
    item = list(targets(x, beats_from_annotation(shifted, symbol)))[-5]
    s = score(item['y'], item)
    assert s['timing_ms'] == 0 and abs(s['amp_ratio'] - 1) < 1e-9


def test_median_rr_ignores_one_odd_interval():
    peaks = np.array([0, 200, 400, 600, 800, 1000, 1130])
    assert median_rr(peaks, 4) == 200 and median_rr(peaks, 6) == 200


def test_skipped_beat_is_counted():
    x, sample, symbol = synthetic()
    beats = beats_from_annotation(sample, symbol)
    assert all(t['skipped'] == 0 for t in targets(x, beats))
    missing = beats[:20] + beats[21:]          # one beat in the signal but not annotated
    assert sorted(t['skipped'] for t in targets(x, missing))[-2:] == [0, 1]


def test_regularise_evens_the_rhythm_and_keeps_the_beats():
    peaks = np.array([100, 300, 520, 690, 900, 1090, 1300])
    past = np.zeros(1400)
    for p in peaks:
        past += np.exp(-.5 * ((np.arange(len(past)) - p) / 3) ** 2)
    out = regularise(past, 50, peaks, 6)
    found = np.flatnonzero((out[1:-1] > out[:-2]) & (out[1:-1] >= out[2:]) & (out[1:-1] > .5)) + 1
    assert np.all(np.diff(found[-6:]) == median_rr(peaks, 6)) and np.allclose(out[found], 1, atol=1e-6)
    assert np.array_equal(out[-100:], past[-100:])

    # The sham resamples the same way but keeps the same set of uneven intervals.
    sham = regularise(past, 50, peaks, 6, sham=True)
    moved = np.flatnonzero((sham[1:-1] > sham[:-2]) & (sham[1:-1] >= sham[2:]) & (sham[1:-1] > .5)) + 1
    assert len(sham) == len(past) - 50
    assert np.array_equal(np.diff(moved[-6:]), np.roll(np.diff(peaks[-6:]), 1))


def test_shapley_values_add_up_and_ignore_a_useless_player():
    value = {m: float(3 * (m & 1) + 2 * (m >> 1 & 1) + (m & 1) * (m >> 1 & 1)) for m in range(8)}
    phi = shapley(value, 3)
    assert np.allclose(phi, [3.5, 2.5, 0]) and np.isclose(phi.sum(), value[7] - value[0])


def test_occlusion_and_blur():
    x = np.zeros(100)
    x[50] = 1
    hidden = occlude(x, 45, 56)
    assert hidden.max() == 0 and len(hidden) == len(x) and x[50] == 1
    spread = blur(x, np.array([-10, 0, 10]))
    assert np.allclose(spread[[40, 50, 60]], 1 / 3)


def test_residual_of_a_periodic_past_is_nearly_zero():
    x, sample, symbol = synthetic()
    item = list(targets(x, beats_from_annotation(sample, symbol)))[-5]
    assert np.abs(residual_past(item)).max() < .02


def test_rr_past_never_includes_the_target():
    rr = np.arange(600, 1100, dtype=float)
    normal = np.ones(len(rr), bool)
    for i in windows(rr, normal, 20):
        past = past_of(rr, i, 30)
        assert past[-1] == rr[i - 1] and past.sum() <= 30_000 + rr[i - 1] and past.max() < rr[i]


if __name__ == '__main__':
    test_periodic_template_is_exact()
    test_shapley_values_add_up_and_ignore_a_useless_player()
    test_occlusion_and_blur()
    test_rr_past_never_includes_the_target()
    test_residual_of_a_periodic_past_is_nearly_zero()
    test_regularise_evens_the_rhythm_and_keeps_the_beats()
    test_past_does_not_depend_on_future()
    test_median_rr_ignores_one_odd_interval()
    test_skipped_beat_is_counted()
    test_alignment_removes_a_pure_timing_error()
    test_amplitude_uses_the_true_peak_not_the_annotated_sample()
    print('ok')
