# TimesFM3QT

Does more past context help frozen TimesFM-3 forecast a whole ECG beat, and does it beat
repeating past beats? Data: QT Database (PhysioNet), first lead of each record, 250 Hz.

- Target: P onset to T offset, from cardiologist annotations (`.q1c`).
- Forecast origin: the previous beat's annotated T offset. Horizon: 2 s.
- Context: 2, 4, 6 or 12 past beats, on identical targets.
- Baseline: mean of the last k beats, aligned on R and placed one RR interval after the last R.
- Extra baseline (added after the first full run, so exploratory): the same template placed with the
  median of the last k RR intervals (`template_medrr_k*`).
- Skipped-beat check: `skipped` counts R peaks detected between the origin and the target beat.
  `summary_noskip.csv` and `paired_noskip.csv` repeat the analysis without those targets.
- Beat detection, alignment and peak polarity use only samples before the origin.
- Shape check (exploratory): `aligned_*` metrics move the forecast so its R sits on the recorded R.
  This uses the truth, so it separates shape from timing and is not an achievable forecast.
  Written to `summary_aligned.csv` and `paired_aligned.csv` (plus `_noskip` versions).
- Statistics: per-record means, record bootstrap CI, Wilcoxon with Holm correction per comparison.

## Run

```bash
pip install -r requirements.txt
python test_qt_context.py
python qt_context.py --download --device cpu
```

Outputs are written to `results/`: `summary.csv`, `paired.csv`, `per_target.csv`, `records.csv`.
The TimesFM-3 weights have their own licence; check it before use.

## Re-score and fine-tune

```bash
python qt_context.py --rescore results --out results_fixed
python finetune.py --methods head lora full
```

R amplitude, timing and aligned scores now use the true R extremum, not the annotated sample.
Add `--run-folds 0 1 2 3 4` to test every record once; one fold tests about a fifth of them.

## Results

**Outdated:** computed before the R-peak scoring fix. Re-score before citing amplitude or timing.

QT Database: 2,920 targets from 97 of 105 records (8 had no eligible target). Means over records;
amplitude ratio is the median (1 is ideal).

| Method | R amp. ratio | R amp. error (mV) | R timing error (ms) | Beat RMSE (mV) | Beat r |
|---|---|---|---|---|---|
| Template, k=2 | 1.14 | 0.381 | 52 | 0.270 | 0.532 |
| Template, median RR, k=2 | 1.12 | 0.378 | 54 | 0.272 | 0.523 |
| TimesFM, k=2 | 0.98 | 0.320 | 54 | 0.256 | 0.548 |
| TimesFM, k=4 | 0.91 | 0.418 | 67 | 0.243 | 0.561 |
| TimesFM, k=6 | 0.92 | 0.439 | 70 | 0.241 | 0.569 |
| TimesFM, k=12 | 0.88 | 0.472 | 71 | 0.241 | 0.566 |

- More context (4-12 beats vs 2): beat RMSE 0.013-0.015 mV lower; R amplitude error and timing
  error higher (all Holm-significant). No clear change in beat correlation.
- TimesFM vs template at 2 beats: lower R amplitude error and RMSE, no significant timing difference.
- TimesFM vs template at 4-12 beats: lower RMSE, later or earlier R peaks (15-20 ms more error),
  no significant amplitude difference.
- The median-RR template did not improve on the last-RR template.
- 46 targets had an R peak detected before the target beat. Without them timing errors are about
  7 ms lower and the comparisons above hold.

The median-RR baseline and skipped-beat check were added after seeing the first results.
The `aligned_*` metrics have not been run on QT yet. First lead only; frozen model; one database.
