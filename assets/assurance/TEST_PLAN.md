# Model Assurance test plan (written before the test set is opened)

Frozen on 2026-12-03, before any prediction on the 885 reserved test students.
Thresholds are machine-readable in `test_plan.json`; frozen models and their
SHA-256 hashes are in `frozen_models.json`. This file is committed before the
assurance run, so its commit precedes every test result.

## Candidates and data

| Role | Model | Source |
|---|---|---|
| Champion | P4, shallow gradient boosting | `models/P4.joblib` (serving model, same hash) |
| Primary challenger | P2, penalized spline logit | `models/P2.joblib` |
| Secondary challengers | P1 ridge logit, P3 random forest | `models/P1.joblib`, `models/P3.joblib` |
| Naive benchmark | B0, training prevalence 0.3213 | `models/B0.joblib` |
| Sensitivity only | P1B, Brier-fitted logit | reported, not tested |

- **Test data:** the 885 rows in `assets/results/split.json` (`test`), seed 481,
  three-class stratified. Outcome Y = 1 for recorded Dropout, 0 otherwise.
  No dates or group identifiers exist, so an out-of-time or rolling-origin
  backtest is impossible; a reserved random test set is the cross-section design.
- **Disclosure:** the full-sample EDA in `main.ipynb` explored these rows before
  the split was frozen (inputs and outcomes, no model predictions).
- **One opening:** a single run of the assurance script scores the test rows.
  It is deterministic (bootstrap seed 481, B = 2,000 student resamples) so any
  rerun must reproduce the same numbers. No model is refitted, recalibrated or
  reselected after the opening. If a result makes us change a model, it goes
  back to Develop and its test result is no longer an honest number.
- **Owner:** the project author.

## Metrics

- **Primary metric:** mean log loss (Problem Definition). Secondary: Brier score,
  average precision.
- **Decision loss (Q4):** recorded dropouts among the top-k risk scores with
  k = floor(q x 885) for q = 5 %, 10 %, 20 % (44, 88, 177 students); ties broken by
  SHA256("1481:row_id"), as in Develop. The primary capacity is 10 %.
  Lift = identified / (k x test prevalence).

## How the thresholds were set

Each threshold is one of three kinds:

- **Noise:** the sampling noise of the statistic at n = 885, estimated before the
  opening by resampling 885 students 4,000 times from the training out-of-fold
  predictions (`_archive/outputs/part2/oof.csv`, reproduced byte-for-byte by a
  fresh retrain on 2026-12-03).
- **Consistency with Develop:** does the test confirm the cross-validated number,
  given that noise?
- **Judgement:** an acceptable error for the decision. Labelled as such, and
  anchored to the 3 / 6 pp bias example in the assignment, the Q2 effect sizes or
  the review list.

Noise estimates at n = 885 (training OOF only):

| Quantity | Value |
|---|---|
| SE of P4 log loss | 0.0157 |
| P4 skill over B0 | 14.1 %, 95 % range 10.1–17.9 % |
| SD of paired log-loss difference P2 − P4 / P1 − P4 / P3 − P4 | 0.0054 / 0.0067 / 0.0054 |
| Minimum detectable difference (80 % power, about 2.8 SE) | about 0.015 |
| P4 lift at 10 % (88 students) | mean 2.19, lower 2.5 % 1.88 |
| SE of calibration slope / intercept | 0.094 / 0.079 |
| SE of a segment's mean residual, n = 100 | 4.5 pp |

Calibration thresholds translate the 3 / 6 pp error scale into the calibration
scale: on P4's out-of-fold scores, slope 0.8 or 1.2 moves the probability of 90 %
of students by at most 6.2 / 5.7 pp; an intercept of ±0.14 moves it by 2.6 pp
on average. Calibration does not change the ranking, so it affects the displayed
probability, not the Q4 review list.

Directional thresholds come from the frozen P4 on the training rows: age +5 years
lowers the risk for 0.5 % of students (expected: raise), admission grade +10 raises
it for 0.7 % (expected: lower); 24–35 % do not move by 0.5 pp (tree steps).

## Test register

| ID | Question | Statistic | Green | Amber | Red | Kind |
|---|---|---|---|---|---|---|
| T01 | Is P4 better than the naive benchmark? | skill = 1 − LL(P4) / LL(B0), bootstrap 95 % CI | ≥ 10 % | CI above 0, point < 10 % | CI includes 0 | noise |
| T02 | Is the Develop number honest (winner's curse)? | LL(P4, test) − LL(P4, OOF) = 0.5395, in units of the test bootstrap SE | within ±2 SE | test worse by 2–3 SE | test worse by > 3 SE | consistency |
| T03 | Are P4's probabilities calibrated? | logistic recalibration on test: intercept (slope fixed at 1, logit offset) and slope, 95 % CI | CI of intercept contains 0 and CI of slope contains 1 | ideal outside a CI, but slope in 0.8–1.2 and abs(intercept) ≤ 0.14 | slope outside 0.8–1.2 or abs(intercept) > 0.14 | judgement in pp |
| T04 | Is any segment predicted too high or too low? | mean residual y − p per segment, bootstrap test, Benjamini–Hochberg at q = 0.05 | all abs(b) < 3 pp | BH-significant with abs(b) ≤ 6 pp, or abs(b) > 6 pp not significant | BH-significant and abs(b) > 6 pp | judgement (assignment example) |
| T05 | Is a challenger better than P4? | paired per-student log-loss difference (Diebold–Mariano under independence = paired t-test), Holm over P1, P2, P3; paired bootstrap CI | no challenger significantly better | a challenger significantly better by < 0.015 | a challenger significantly better by ≥ 0.015 | noise |
| T06 | Does risk-based review beat random review? | lift of P4 at 10 % capacity, bootstrap 95 % CI | ≥ 1.88 | CI above 1, point < 1.88 | CI includes 1 | consistency / noise |
| T07 | Does P4 respond in the expected direction? | share of test students whose risk moves the wrong way by > 0.5 pp: age +5 years (expected up), admission grade +10 (expected down), each capped at the training maximum | both ≤ 2 % | either 2–5 % | either > 5 % or mean change of wrong sign | consistency with training (0.5 %, 0.7 %) |
| T08 | Does P4 transfer to a programme it has not seen? | leave-one-programme-out on the training rows only, P4 and B0 refitted with frozen hyperparameters; pooled skill over all held-out programmes | ≥ 7.0 % (half the OOF skill of 14.1 %) | 0–7.0 % | ≤ 0 | noise (red) / judgement (half) |

Segments for T04 on the test set, fixed in advance: Gender (2), age band 17–19,
20–22, 23–29, 30+ (4), daytime / evening attendance (2); expected test sizes 99–786.
Programme-level bias (17 programmes, many under 50 test students) is tested on
the training OOF predictions instead, programmes with at least 100 training
students, same thresholds and BH correction.

Multiple testing: Holm within T05 (three comparisons, confirmatory); BH within T04
(screening, so a real problem segment is not missed). T01, T02, T03, T06 each have
one pre-specified primary statistic at 95 %.

What T05 can and cannot show: the cross-validated gap between P4 and P2 is 0.0004,
far below the detectable 0.015. "No significant difference" will not be read as
"equal". The champion stays unless a challenger is shown to be better, because a
switch has a cost (new serving model, manifest and app revalidation).

## Actions

- **Green:** no action.
- **Amber:** record as a known limit with its evidence; add a monitoring trigger or
  a human-review rule in the app documentation.
- **Red:** P4 is not confirmed. It goes back to Develop; the test numbers are
  reported but are no longer an honest estimate for any refitted model.
- **Final decision rule:** red on T01 or T06 sends P4 back to Develop. Red on T05
  makes the better challenger the candidate champion, which goes back to Develop
  for serving and app revalidation. One red on T02, T03, T04, T07 or T08 keeps P4
  only with the limit stated and a mitigation; two or more of these send it back
  to Develop.

## Planned analyses that are not tests (Parts II and III)

- **Uncertainty:** reliability diagram of P4 on the test set; bootstrap 95 % CIs
  of log loss, Brier and lift; disagreement of P4, P2, P1 for the same students
  and the overlap of their top-10 % lists.
- **Stress:** training ranges of the key inputs and P4 versus P2 along age beyond
  70 and admission grade below 95; broken data (grade on a 0–20 scale, missing
  field, unseen programme) through the app's validation; one pessimistic cohort
  scenario (older, evening, lower grades) and its effect on the predicted dropout
  share and the 10 % list; two or three known limits with mitigations.
- **Inference (Q2) and decision (Q4):** agreement of the multinomial and a binary
  logit for the gender and age contrasts; robustness value of a linear-probability
  approximation; a sketch of a randomized review experiment. No placebo outcome
  exists in these data, which is stated instead of running one.
