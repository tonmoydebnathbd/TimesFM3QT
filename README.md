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

## Results (frozen model)

QT Database: 2,920 targets from 97 of 105 records (8 had no eligible target). Means over records;
amplitude ratio is the median over records (1 is ideal). Aligned scores move each forecast so its R sits
on the recorded R, so they measure shape and are not achievable forecasts.

| Method | R amp. ratio | R amp. error (mV) | R timing error (ms) | Aligned beat RMSE (mV) | Aligned beat r | Beat RMSE (mV) |
|---|---|---|---|---|---|---|
| Template, k=2 | 0.99 | 0.132 | 50 | 0.092 | 0.959 | 0.270 |
| Template, k=12 | 0.99 | 0.128 | 49 | 0.095 | 0.965 | 0.276 |
| TimesFM, k=2 | 0.85 | 0.269 | 53 | 0.127 | 0.908 | 0.256 |
| TimesFM, k=4 | 0.76 | 0.425 | 65 | 0.148 | 0.849 | 0.243 |
| TimesFM, k=6 | 0.74 | 0.453 | 68 | 0.153 | 0.833 | 0.241 |
| TimesFM, k=12 | 0.69 | 0.516 | 70 | 0.158 | 0.822 | 0.241 |

- More context does not help: beyond 2 beats, R amplitude, timing and aligned shape are all
  Holm-significantly worse. Only raw RMSE improves slightly.
- The templates beat TimesFM on R amplitude and aligned shape at every context length. Timing does not
  differ significantly at 2 beats and is worse for TimesFM at 4-12 beats.
- TimesFM has lower raw RMSE. A flattened forecast is penalised less under timing uncertainty, so this
  is not evidence of a better waveform.
- The median-RR template did not improve on the last-RR template.
- Excluding the 46 targets with a detected skipped beat leaves these conclusions unchanged.

The aligned scores, median-RR baseline, skipped-beat check and R-peak scoring fix came after seeing
earlier results. First lead only; one database. Fine-tuning has not been run on QT yet.
