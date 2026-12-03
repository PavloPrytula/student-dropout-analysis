# Student dropout: description, prediction and review

Course project for 4EK481 *Modelling in Data Science*. The data are 4,424 students
of a Portuguese higher-education institution (UCI dataset 697). Each student has
36 characteristics and one outcome: Dropout (1,421), Graduate (2,209) or Enrolled
(794).

## Questions and answers

| | Question | Method | Answer |
|---|---|---|---|
| **Q1** | How do graduates and dropouts differ at enrolment? (observed sample) | Group means, proportions, associations by programme | Dropouts are older (mean 26.1 vs 21.8 years) and have lower admission grades (125.0 vs 128.8). Among the 15 programmes with at least 20 students in each group, dropout rates range from 18% (Nursing) to 65% (Equinculture). |
| **Q2** | Which enrolment characteristics are associated with dropout in the population of entrants, 2008/09–2018/19? | Three-class multinomial logit, robust SEs | Holding the rest fixed, dropout probability is +11.4 pp for men (SE 1.8) and +20.5 pp at age 25 vs 20 (SE 1.8); 10 more admission-grade points give −2.6 pp (SE 0.6). |
| **Q3** | Will a new student be recorded as Dropout, using only what is known at enrolment? | Baseline, ridge logit, spline logit, random forest, boosting; nested CV | Boosting (P4) and the spline logit (P2) are best and tied: log loss 0.5395 and 0.5399 vs 0.6278 for the baseline. |
| **Q4** | If staff can review only 5/10/20% of students, how many more dropouts does risk-based selection find than random selection? | Top-risk lists from out-of-fold scores vs exact random expectation | At 10% (350 students): 245 dropouts with P4 vs 112.4 at random, about 2.2× as many. |

Q2 and Q4 measure association and selection quality, not causal effects: the data
do not record who received tutoring or advising, so the effect of support cannot be
estimated.

## Model Assurance: the test set, opened once

The candidates, a test plan with eight tests and their green/amber/red thresholds
(`assets/assurance/TEST_PLAN.md`) were committed and tagged `assure-frozen` before
the 885 reserved students were scored once on 2026-12-03.

| Test | Result |
|---|---|
| P4 better than the naive benchmark? | Yes: log loss 0.533 vs 0.628, skill 15.0% (95% CI 11.3–18.9%) |
| Cross-validation number honest? | Yes: test 0.533 vs nested CV 0.540 |
| Better than random review at 10%? | 65 dropouts among 88 reviewed vs 28.2 expected at random (lift 2.30) |
| P4 better than the other models? | Not shown: P1 (0.525) and P2 (0.530) are numerically better, P3 worse; the test cannot separate P1, P2 and P4 |
| Weak spots | Evening and 23–29-year-old students under-predicted by about 7 pp (amber, not significant); 0–20-scale admission grades are accepted with a warning only |

Decision by the pre-registered rule: 7 green, 1 amber, 0 red; P4 stays champion.

## Where to read

| Notebook | Content |
|---|---|
| [`main.ipynb`](main.ipynb) | Data overview and Q1 on the full sample |
| [`part1_candidates.ipynb`](part1_candidates.ipynb) | Modelling plan: candidates and assumptions (Model Development, Part I) |
| [`part2_training.ipynb`](part2_training.ipynb) | Training, tuning and results for Q1–Q4 (Part II) |
| [`part3_production.ipynb`](part3_production.ipynb) | The review app and its checks (Part III) |

## Run

Python 3.14.2. From the repository root:

```sh
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python scripts/check_notebooks.py                    # run all four notebooks (under 10 seconds)
python -m unittest discover -s tests -v              # 24 tests
python scripts/run_assurance.py --verify             # recompute the test results (about 10 s)
python scripts/build_assurance_report.py             # figures and reports/model_assurance.pdf
python -m streamlit run app.py --server.address 127.0.0.1   # the app, http://127.0.0.1:8501
```

The notebooks read saved results from `assets/results/`. To recompute everything
from the raw data (about 6.5 minutes), use a separate copy of the repository, move
the `models/*.joblib` files out of it, and run:

```sh
python scripts/run_part2.py --retrain     # writes outputs/part2/ and models/
```

This was done on 2026-11-28 and again on 2026-12-03 in fresh clones: every file in `assets/results/` and
the model `models/P4.joblib` were reproduced exactly (maximum difference 0).

## Where each reported number comes from

| Result | File | Code |
|---|---|---|
| Split 3,539 / 885, seed 481; nested 5 × 3 folds | `assets/results/split.json`, `folds.json` | `src/student_dropout/data.py`, `training.py` |
| Log loss and Brier score of B0, P1–P4, P1B | `assets/results/metrics.csv` | `training.py`, `prediction.py`, `diagnostics.py` |
| Coefficients, iterations, gradients, trees | `assets/results/summary.json` | `prediction.py` |
| Tuning curve | `assets/results/cv_curve.png` | `diagnostics.py` |
| Q1 on training students (mean age 26.09 vs 21.92) | `assets/results/Q1_training*.csv` | `diagnostics.py` |
| Q2 contrasts and SEs; convergence (7 Newton iterations) | `assets/results/Q2_contrasts.csv`, `Q2_coefficients.csv`, `Q2_diagnostics.json` | `inference.py` |
| Q4: 245/350 vs 112.45, bootstrap SE 8.29 | `assets/results/Q4_summary.csv` | `decision.py` |
| P2 vs P4 lists and subgroups | `assets/results/review_*.csv`, `review_*.png` | `review_diagnostics.py` |
| App example 12.7%; parity on 20 synthetic students (1e-12) | `assets/parity_expected.json`, `examples/` | `production.py`, `tests/test_production.py` |
| Model file check (SHA-256) | `assets/model_manifest.json` | `production.py` |
| Frozen candidates and their hashes | `assets/assurance/frozen_models.json`, `models/*.joblib` | `scripts/run_part2.py --retrain` |
| Test plan and thresholds (written before opening) | `assets/assurance/TEST_PLAN.md`, `test_plan.json` | — |
| Test register, candidates on the test set, segments, calibration | `assets/assurance/results/*.csv`, `summary.json` | `src/student_dropout/assurance.py` |
| Training out-of-fold predictions (noise estimates, programme bias) | `assets/results/oof.csv` | `training.py` |
| Report figures | `assets/assurance/figures/*.png` | `scripts/build_assurance_report.py` |

## Tests

`tests/test_production.py` (12 tests) checks the app: same probabilities as the
model, only enrolment-time inputs, rejection of invalid values, warnings for unseen
categories, deterministic review lists and exports, and the Streamlit form.
`tests/test_methodology.py` (4 tests) checks the gradients of the logistic
objectives, that the test rows never enter the training folds, the random-selection
reference and the input schema. `tests/test_assurance.py` (4 tests) checks that the
frozen models, data and split match their recorded hashes and that the plan covers
every candidate; `tests/test_assurance_stats.py` (4 tests) checks Holm, Benjamini–
Hochberg, the review-list tie-break and the Wilson interval against independent
references. GitHub Actions runs linting and all tests on every
push (`.github/workflows/ci.yml`).

## Design choices and limits

- **Target.** Q3 predicts Dropout (1) against Graduate or Enrolled (0) at the end of
  the normal course duration. An Enrolled student may still drop out later.
- **Inputs.** 18 fields known at enrolment. Semester grades and financial or
  macroeconomic fields are excluded because their timing is not known to precede
  enrolment.
- **Validation.** All tuning uses the training data only (nested cross-validation).
  The data have no dates, so later cohorts cannot be held out. The exploration in
  `main.ipynb` used the full sample before the split was frozen.
- **Test set.** The 885 reserved students were evaluated once, in the Model
  Assurance part (`scripts/run_assurance.py --open` refuses a second opening).

## Repository layout

```
main.ipynb, part1–3_*.ipynb   analysis notebooks
app.py                        Streamlit review app
src/student_dropout/          data, preprocessing, models, training, Q2, Q4, app logic,
                              assurance (test-set evaluation)
scripts/                      run_part2.py (full retraining), run_assurance.py (test
                              set), build_assurance_report.py, check_notebooks.py
tests/                        unit tests run by GitHub Actions
assets/results/               saved results shown in part2_training.ipynb
assets/                       category labels, model manifest, parity fixture;
                              assurance/ test plan, frozen hashes, results, figures
models/                       P4.joblib (used by the app) and the frozen B0, P1, P1B, P2, P3
data/                         raw data and its source (data/README.md)
examples/                     input template and 20 invented students
```

## Data and licence

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
[*Predict Students' Dropout and Academic Success*](https://doi.org/10.24432/C5MC89).
UCI Machine Learning Repository. CC BY 4.0. The CSV is included unchanged; see
`data/README.md`.
