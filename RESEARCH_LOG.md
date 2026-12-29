# TimesFM3QT: work so far, findings and plan

## 1. Bottom line

- With 2 to 12 past beats, frozen TimesFM-3 does **not** reproduce an ECG beat's shape or R height as well as a simple template built from past beats.
- TimesFM has slightly **lower raw RMSE**, but that metric rewards flat forecasts when the beat's timing is uncertain.
- More context made TimesFM worse on R height, timing and shape.
- Fine-tuning (one fold) made R height and shape worse, while validation loss improved.
- Simple models could not predict the next RR interval better than repeating the last one.
- These results are **exploratory**: several metrics and baselines were added after seeing earlier results.

## 2. Question and setup

**Question:** does more past context help TimesFM-3 forecast a whole ECG beat, and does it beat repeating past beats?

| Item | Choice |
|---|---|
| Data | QT Database, first lead of each record, 250 Hz |
| Target | P onset to T offset, from cardiologist annotations (`.q1c`) |
| Forecast start | The previous annotated beat's T offset |
| Horizon | 2 s |
| Context | 2, 4, 6, 12 past beats, identical targets |
| Template baseline | Mean of the last k beats, placed one RR interval after the last R |
| Statistics | Per-record means, record bootstrap CI, Wilcoxon with Holm correction within each comparison |
| Size | 2,920 targets from 97 of 105 records |

**Metrics**
- R amplitude ratio and error: forecast R height against the recorded height.
- R timing error.
- Raw beat and QRS RMSE and correlation.
- Aligned RMSE and correlation: the forecast is shifted so its R sits on the recorded R. This measures shape only and uses the truth, so it is not an achievable forecast.

## 3. What was done, in order

| Step | Work | Commit |
|---|---|---|
| 1 | Original study code (already in the repository) | `859f1f8` |
| 2 | Environment set up; tests passed; loading and forecasting path checked with a tiny untrained model. The data and weights could not be downloaded here, so all real runs were on a local computer | none |
| 3 | 3-record trial, then the full frozen run | none |
| 4 | Added a median-RR template and a skipped-beat flag | `af61afd` |
| 5 | Added aligned shape metrics | `52ea4a8` |
| 6 | Fixed R-peak scoring; added re-scoring and `finetune.py` | `f863da4` |
| 7 | Updated the README with re-scored results | `31a40c3` |
| 8 | Fine-tuning pilot (one fold) | run locally |
| 9 | Added `investigate.py` (shape headroom and RR timing) | `7a6387c` |

All commits are on branch `claude/fervent-mayer-huvfc9`.

## 4. Findings

### 4.1 Frozen model, all records (after the scoring fix)

| Method | R amp. ratio | R amp. error (mV) | R timing error (ms) | Aligned beat RMSE (mV) | Aligned r | Raw beat RMSE (mV) |
|---|---|---|---|---|---|---|
| Template, k=2 | 0.99 | 0.132 | 50 | 0.092 | 0.959 | 0.270 |
| Template, k=12 | 0.99 | 0.128 | 49 | 0.095 | 0.965 | 0.276 |
| TimesFM, k=2 | 0.85 | 0.269 | 53 | 0.127 | 0.908 | 0.256 |
| TimesFM, k=4 | 0.76 | 0.425 | 65 | 0.148 | 0.849 | 0.243 |
| TimesFM, k=6 | 0.74 | 0.453 | 68 | 0.153 | 0.833 | 0.241 |
| TimesFM, k=12 | 0.69 | 0.516 | 70 | 0.158 | 0.822 | 0.241 |

- **More context:** beyond 2 beats, R amplitude, timing and aligned shape are all significantly worse.
- **Against templates:** TimesFM is worse on R amplitude and aligned shape at every k. Timing does not differ significantly at 2 beats and is worse at 4 to 12.
- **Median-RR template:** no improvement over the last-RR template.
- **Skipped beats:** 46 targets flagged, mostly in `sel213`, `sel840`, `sel891`. Removing them leaves the conclusions unchanged.

### 4.2 Fine-tuning pilot (fold 0, 20 test records, k=2)

Methods: output layer only, LoRA (rank 8), full fine-tuning. Loss: quantile (pinball) loss over the whole 2 s. Up to 5 epochs. By the split rule in the code, about 65 records train and 12 validate.

| Method | R amp. ratio | R amp. error (mV) | Aligned beat RMSE (mV) | Raw beat RMSE (mV) |
|---|---|---|---|---|
| Template | 0.97 | 0.162 | 0.087 | 0.252 |
| Frozen | 0.84 | 0.296 | 0.112 | 0.239 |
| Output layer only | 0.60 | 0.560 | 0.139 | 0.230 |
| LoRA | 0.39 | 0.774 | 0.186 | 0.227 |
| Full | 0.35 | 0.828 | 0.201 | 0.229 |

- Validation loss fell 7 to 14% while R peaks got flatter.
- R peaks below a quarter of true height: 8% of beats frozen, 36% after full fine-tuning.
- The raw RMSE gain at k=2 is not significant after correction.
- One split, one seed, one learning rate per method. This shows this setup failed, not that fine-tuning cannot work. The DoRA option was not in these results.

### 4.3 Investigation, step 1: shape headroom (R time given)

| Quantity (mean over records) | Value (mV) |
|---|---|
| Sample-to-sample noise estimate | 0.0062 |
| Past-beats template, baseline-corrected RMSE | 0.0664 |
| Neighbouring-beats reference (uses future beats), baseline-corrected | 0.0597 |

- The rule set beforehand ("most records within twice the noise") was met by **0 of 97** records, so it does not rule out headroom.
- That rule was poorly designed: the noise estimate captures only fast jitter.
- Against the neighbouring-beats reference (chosen **after** seeing results), the median record's gap is about 2%, and 12 records have a gap above 20%.

### 4.4 Investigation, step 2: next RR interval

| Method | Mean error (ms) | Change vs "repeat last" (95% CI) |
|---|---|---|
| Repeat last | 45.6 | reference |
| Median of 8 | 43.8 | -1.8 (-9.0 to +4.3) |
| Mean of 8 | 46.8 | +1.2 (-7.4 to +9.8) |
| Ridge model | 46.6 | +1.1 (-7.2 to +8.4) |

The rule was at least 5 ms better with the CI below zero. **Not met.** Only simple models using past intervals were tested.

## 5. Anomalies

| Anomaly | Status |
|---|---|
| Annotated R sample sat 4 ms off the true peak (checked in `sel100`, `sel103`), biasing amplitude scores | Fixed and re-scored |
| RR errors of 278 to 830 ms in `sel104`, `sele0111`, `sel114`, `sele0114` | **Open.** Probably R-detector failures; not verified |
| 8 records have no eligible target | Open; cause not checked |
| Skipped annotated beats | Flagged; no effect on conclusions |
| Forecasts flatten with context and fine-tuning | Likely caused by the loss under timing uncertainty; not proven |

## 6. Corrections to earlier statements

| Earlier statement | Correction |
|---|---|
| The trial showed TimesFM shrinking the R peak to about half | True for those 2 records under the old scoring, not across the database |
| TimesFM beats the templates on every waveform measure | Only raw RMSE and correlation; aligned shape is worse |
| TimesFM with 2 beats gets R amplitude right | A scoring bug; it loses about 15% |
| About 60 training and validation records in the pilot | About 77 (65 train, 12 validation) |

## 7. Weaknesses in the method

1. One forecast target mixes timing and shape.
2. The training and early-stopping loss did not match the evaluation goal.
3. No overfitting sanity check before fine-tuning.
4. No small model trained from scratch, so the value of generic pretraining is unknown.
5. Fine-tuning was barely tuned.
6. Metrics and baselines changed after seeing results.
7. Holm correction applies within each comparison, not across the whole study.
8. First lead only, one database. Whether any subject appears in more than one record was not checked.

## 8. Plan (proposed, not started)

| Order | Action | Decision it informs |
|---|---|---|
| 1 | Plot detected against annotated R peaks for the four records in section 5 | Is the detector faulty? |
| 2 | If so, fix it, rerun the frozen study and `investigate.py` | Do the conclusions hold? |
| 3 | Write up as an evaluation study: templates beat TimesFM on shape, and RMSE hides it | Publishable scope |
| 4 | Only if you want to continue modelling: overfit check on 20 beats with the current and a shift-tolerant loss | Can flattening be avoided? |
| 5 | Only if 4 succeeds: small from-scratch baseline, then fine-tuning on all folds | Does pretraining help? |

The recommendation is to do 1 to 3 and stop fine-tuning for now.

**Novelty:** three web searches found no study fine-tuning TimesFM on ECG. That is not proof none exists. A proper literature review is needed before any claim.

## 9. Questions for checking the direction

1. Is forecasting the exact beat the real goal, or would forecasting beat shape or rhythm separately serve the purpose?
2. What application is this for? It decides whether timing error matters.
3. Should the study focus on records whose beat shape changes (arrhythmia, ST changes)? That would need data chosen for it in advance.
4. Is an honest negative result an acceptable outcome?
5. Do the TimesFM-3 weights' licence terms allow the intended use?

## 10. How to reproduce

```
python test_qt_context.py
python qt_context.py --download
python qt_context.py --rescore results --out results_fixed
python finetune.py --methods head lora full
python investigate.py
```

The README on the branch does not yet include the fine-tuning or investigation results.
