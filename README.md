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
- Statistics: per-record means, record bootstrap CI, Wilcoxon with Holm correction per comparison.

## Run

```bash
pip install -r requirements.txt
python test_qt_context.py
python qt_context.py --download --device cpu
```

Outputs are written to `results/`: `summary.csv`, `paired.csv`, `per_target.csv`, `records.csv`.
The TimesFM-3 weights have their own licence; check it before use.

## Status

Tested on synthetic ECG only. No QT Database results yet.
