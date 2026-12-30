# Research plan (draft, to be finalised after stage 1)

## Question
A frozen time-series foundation model flattens the QRS when the past rhythm is irregular.
Can this be repaired without training, and does the repaired forecast beat a beat template?

## What we already have
- All 97 records: TimesFM has worse QRS shape than the template, and more past beats make it worse.
- Probe: with 12 past beats, R height falls as rhythm jitter rises. With 2 beats it does not.
- Fold 0 only: fine-tuning with pinball loss degraded shape.
These motivate the study. They do not yet make a paper with a positive contribution.

## Candidate contribution
Separate timing from shape: regularise the past rhythm before the model sees it, then place the
forecast beat at a separately predicted R time. No training, past data only.
Whether this works is unknown.

## Stages and gates
Records are split alternately into dev and confirm. All 97 were inspected in earlier work, so
"confirm" is weaker than a truly unseen test set.

| Stage | Work | Pass condition (decided now) |
| --- | --- | --- |
| 1 | `reshape_study.py`: does regularising repair shape? | `regular_placed_k12` lowers `aligned_qrs_rmse` against `raw_placed_k12`, Holm p < .05, on dev and confirm |
| 2 | Same run: does it beat the median-beat template? | `regular_placed` or `hybrid` lowers `aligned_beat_rmse` against `median`, 95 % CI below 0, on dev and confirm |
| 3 | Timing: R-time interval from past RR (conformal), coverage and width | Calibrated on held-out records; no claim of better point timing |
| 4 | Confirm on a database not derived from QTDB's sources; repeat with a second foundation model | Stage 1 and 2 conclusions hold |

Stage 3 and 4 code is written only after stages 1 and 2 are decided.

## Sham control (added after stage 1 and 2 results)
`reshape_study.py --sham` resamples the past the same way but keeps the rhythm irregular.
Pass condition, decided before running it: `regular_placed_k12` has lower `aligned_qrs_rmse` than
`sham_placed_k12`, Holm p < .05, on dev and confirm. If it fails, the recovery cannot be attributed
to even spacing.

## Improvement experiment (`improve.py`)
Arms are compared with the median-beat template on dev. Shape passes if `aligned_beat_rmse` is lower
with the 95 % CI below 0; timing passes if `timing_ms` is. Among passing arms the one with the lowest
error is run once on confirm. Passing on dev only is not a result.

### Frozen before confirm (chosen from dev results, both models)
Arm: `residual_rrfm`. It passes on confirm only if, against `median`, both `aligned_beat_rmse` and
`timing_ms` are lower with the 95 % CI below 0. A claim that the foundation model forecasts timing
better than simple methods also needs `median_rrfm` below `median_rrar` and `median_rr8`.

## Independent timing test (`rr_study.py`)
Run on nsr2db beat annotations, both models. The model passes a context length only if its mean
absolute next-interval error is below every baseline (including a ridge model trained on the other
half of the records), with each 95 % CI below 0. 30 s matches the beat study and is the primary
condition; 300 s is secondary. Settings are not changed after seeing results.

## What each outcome allows
| Stage 1 | Stage 2 | Paper |
| --- | --- | --- |
| pass | pass | Method: training-free rhythm regularisation for beat forecasting |
| pass | fail | Mechanism: why foundation models blur beats, shown by an intervention; templates still win |
| fail | either | The rhythm explanation is incomplete. Do not build the paper on it; revisit the question |

## Before any novelty claim
Search for prior work on: rhythm or period normalisation before forecasting, beat-synchronous ECG
forecasting, phase/amplitude separation (time warping), and shift-tolerant losses.
Time warping of quasi-periodic signals is an established idea, so novelty may lie only in its use
with a foundation model and in the diagnosis.
