# Wadi Fitness Clubs: Membership Non-Renewal Prediction
 
Which memberships ending next month should Wadi's retention team call, given that it can only call 20% of them.
 
> Status: complete. All results below come from the notebook `wadi_renewal_prediction.ipynb`, run on 2026-12-09 with `SEED = 42`.
 
## 1. Framing
 
- **Decision:** Wadi's retention team decides which expiring memberships receive a retention call. Capacity: calls can cover 20% of memberships ending next month.
- **Target, unit, moment:** target `lapsed` (1 = membership not renewed, 0 = renewed); one row is one member's membership period (`member_id` + `period_end`); the prediction is made about one month before `period_end`, using only information available at that time. The brief states the task as predicting non-renewal of "memberships ending next month"; it gives no more exact moment, so one month before `period_end` is the working definition used here.
- **Data:** `wadi_renewals.csv`, a synthetic dataset supplied with the SDAIA AE-201 capstone brief (option A). The brief states that it contains intentionally planted leakage, which this project looks for independently.
- **Population:** 12,000 rows covering 2,936 members, with `period_end` from 2025-01-01 to 2026-06-24. About 24% of rows are lapses (2,871 lapsed, 9,129 renewed). No rows were excluded: there are no duplicate rows, and all 12,000 rows are used, 10,200 as working rows (training and validation folds) and 1,800 as the reserved test block.
- **Costs:** a retention call costs SAR 25, succeeds in 1 in 4 would-be lapses, and can cover 20% of expiring memberships; a lapse costs SAR 600. Source: dataset description in the AE-201 capstone guide. Expected saving from calling a member with lapse probability `p` is `0.25 x 600 x p - 25 = 150p - 25`, which breaks even at `p` of about 0.17.
- **Columns left out, and why:**
  - `exit_survey_score`: filled in when a member leaves, so it is not available at prediction time (see section 4).
  - `member_lapse_rate`: computed from the member's own outcomes, including later periods (see section 4).
  - `row_id`, `member_id`: identifiers, not behaviour.
- **Timing of the features used:** the brief does not give column-level timing. `visits_last_30d`, `visits_prev_30d` and `complaints_90d` are trailing windows (the last 30 days, the 30 days before that, the last 90 days), so they are treated as known at the prediction moment. `tenure_months`, `age`, `price_sar`, `club`, `plan`, `joined_channel` and `payment_method` are treated as stable attributes known at that moment. This is an assumption and is listed in section 9.
 
## 2. Baseline
 
| Baseline | Ranking score (PR-AUC), mean over 3 folds | Decision score (expected saving per 1,000 expiring memberships), mean over 3 folds |
|---|---|---|
| Act on nobody (majority class: nobody lapses) | 0.233 | SAR 0 |
| Rule: call the 20% of members with the fewest `visits_last_30d` | 0.399 | SAR 8,314 |
 
The rule follows from the idea that falling attendance comes before cancelling. It was chosen for that reason, and its cut-off is taken from training rows only, never from validation rows. On the first single validation block (2,040 rows) the training cut-off was 5.0 visits, which called 22.5% of rows because many members tie at the cut-off; that check gave a ranking score of 0.457 and an expected saving of SAR 21,975. In the fold comparison (sections 5 and 8) the rule is capped at exactly the top 20% by fewest visits, so every method calls the same share.
 
Class balance: about 76% of rows renew and 24% lapse, so a model that always predicts "renews" is right about 76% of the time while helping nobody. Accuracy is therefore not used. For "act on nobody", PR-AUC equals the lapse rate of the period (0.211, 0.221 and 0.267 in the three folds), which is what a model with no signal scores.
 
Scores used in this project:
- **Ranking score:** PR-AUC (average precision). It measures how well the model orders members from most to least likely to lapse.
- **Decision score:** expected saving in SAR when calling the 20% highest-ranked members, using the costs in section 1: `caught lapses x 0.25 x 600 - calls x 25`. It is reported per 1,000 expiring memberships so that periods of different size can be compared.
 
## 3. Pipeline and validation
 
- **Preparation:** `age` has 1,328 missing values (11%), imputed with the median fitted on training rows only. The 6 numeric columns (`tenure_months`, `visits_last_30d`, `visits_prev_30d`, `age`, `price_sar`, `complaints_90d`) are median-imputed and standardised. The 4 categorical columns (`club`, `plan`, `joined_channel`, `payment_method`) are filled with the most frequent value and one-hot encoded with unseen categories ignored, giving 26 model columns from the 10 chosen features. All steps sit in one scikit-learn `ColumnTransformer` inside a `Pipeline`, fitted on each fold's training rows only.
- **Test of the pipeline:** the median age learned by the imputer (36.0) is checked with an `assert` to equal the median age of the training rows, so nothing is learned from validation rows.
- **Leakage test:** each numeric column was scored on its own against `lapsed` with ROC AUC (missing `age` filled with the median). A value near 0.5 means no signal; a value far from 0.5 is suspicious, and one near 1.0 is almost certainly leakage.
 
  | Column | AUC alone |
  |---|---|
  | `exit_survey_score` | 1.000 |
  | `member_lapse_rate` | 0.868 |
  | `visits_last_30d` | 0.288 (inverted: fewer visits, more lapses) |
  | `age` | 0.592 |
  | `visits_prev_30d` | 0.451 |
  | `tenure_months` | 0.435 |
  | `complaints_90d` | 0.488 |
  | `price_sar` | 0.505 |
 
  The first two were investigated and removed (section 4). `visits_last_30d` is strong but plausible, since falling attendance comes before cancelling; it is a trailing 30-day count, treated as known at the prediction moment (section 1).
 
  Missing `age`: the leakage-audit runs in section 4 add a "was missing" flag for `age`. The mean expected saving with the flag was SAR 11,059 per 1,000 and without it also SAR 11,059 (fold-by-fold differences under SAR 60), so the flag does not matter for the model and is not kept in the final pipeline.
- **Validation scheme:** time-ordered. The model is used to score future memberships, so validation must look forward in time. Rows are sorted by `period_end`; the first 85% (10,200 rows, ending 2026-04-03) are the working rows and are split into 3 expanding folds with `TimeSeriesSplit`: each fold trains on everything before its validation period.
 
  | Fold | Training rows | Validation rows | Validation dates | Lapse rate, training / validation |
  |---|---|---|---|---|
  | 1 | 2,550 | 2,550 | 2025-04-25 to 2025-08-20 | 0.213 / 0.211 |
  | 2 | 5,100 | 2,550 | 2025-08-20 to 2025-12-13 | 0.212 / 0.221 |
  | 3 | 7,650 | 2,550 | 2025-12-13 to 2026-04-03 | 0.215 / 0.267 |
 
  A random split would let the model see later periods while predicting earlier ones. A split grouped by member was not used because in real use most expiring members are already known: the time-ordered split keeps that situation (65.6%, 80.6% and 87.8% of validation rows in folds 1 to 3 belong to members also present in training), and a separate slice shows the model does not do worse on new members (section 7). Boundary dates are shared between neighbouring parts because several rows have the same `period_end`; no row is in both parts.
  Two simplifications to note: the call cap is applied to each validation fold as a whole (about four months), not month by month, and there is no gap between the end of a training window and the start of its validation window (in real use, the outcome of memberships ending in the month just before the validation period would not yet be known). Both are listed in section 9.
- **Test block:** the last 15% of rows by date (1,800 rows), after the working rows and up to 2026-06-24. Lapse rate 30.2%. The labels of the test block were not used to choose features, models, settings or the threshold. The early data description (class balance, lapse rate by part) and the single-column leakage screen used all 12,000 rows, so the test block was seen at that level; it was used for model evaluation once, on 2026-12-09, in section 8, and nothing was changed afterwards.
 
## 4. Leakage audit
 
| Leak | How it was found | Score before removal | Score after removal |
|---|---|---|---|
| `exit_survey_score` | AUC of 1.000 on its own. It is 0 in all 9,129 renewed rows and 1 to 5 in all 2,871 lapsed rows, so it records the outcome. | PR-AUC 1.000, saving SAR 25,000 per 1,000 | PR-AUC 0.538, saving SAR 11,059 per 1,000 |
| `member_lapse_rate` | AUC of 0.868 on its own. Correlation of 1.0 with each member's average of `lapsed` over all their rows. The value is identical in every row of a member, for example member M50014 has 4 lapses in 11 periods and 0.364 in all 11 rows, including rows dated before those lapses. | PR-AUC 0.794, saving SAR 17,294 per 1,000 | PR-AUC 0.538, saving SAR 11,059 per 1,000 |
| Both together | | PR-AUC 1.000, saving SAR 25,000 per 1,000 | PR-AUC 0.538, saving SAR 11,059 per 1,000 |
 
Score before and after: the same Logistic Regression pipeline on the same 3 time-ordered folds, calling the top 20% each period, mean over folds, first with the leak column added to the 10 chosen features and then without it. SAR 25,000 per 1,000 is the largest saving possible under the 20% cap (all 200 calls reach members who lapse); a score that reaches it is a warning, not good news. Recall stays at about 0.87 even then, because the cap of 20% is below the share of members who lapse. This run adds a "was missing" flag to numeric columns, which is why its clean row differs from section 5 by under SAR 60 in single folds.
 
Possible replacement feature: a lapse rate built only from a member's earlier rows (`shift` then expanding mean), which would not look at the future. It was not built and is not used.
 
## 5. Models
 
All three are scored on the same 3 folds with the same 20% call cap. Mean and spread (standard deviation) over the folds:
 
| Model | PR-AUC, mean | PR-AUC, spread | Saving per 1,000 (SAR), mean | Saving, spread |
|---|---|---|---|---|
| Act on nobody | 0.233 | 0.030 | 0 | 0 |
| Baseline rule (fewest visits) | 0.399 | 0.053 | 8,314 | 1,518 |
| Regularised linear model (`LogisticRegression`, L2, C = 1) | 0.538 | 0.023 | 11,059 | 1,314 |
| Gradient-boosted trees (`HistGradientBoostingClassifier`) | 0.513 | 0.034 | 10,608 | 1,745 |
 
Precision and recall at the top 20% (mean over folds): baseline rule 0.444 and 0.381, Logistic Regression 0.535 and 0.461, HistGradientBoosting 0.520 and 0.447.
 
The gradient-boosted model uses fixed settings chosen before looking at validation results and not tuned (200 iterations, learning rate 0.05, maximum depth 4, at least 40 rows per leaf). Fold by fold, Logistic Regression saves more than the rule in every fold (by SAR 2,706, 3,059 and 2,471 per 1,000), and HistGradientBoosting saves more than the rule in every fold too, but not more than Logistic Regression in two of the three (gaps to Logistic Regression: -1,235, +176, -294).
 
## 6. Metrics and threshold
 
Metrics: PR-AUC for ranking, and expected saving in SAR at the chosen threshold for the decision. Precision and recall are reported at that threshold. Accuracy is not used because of the 76% / 24% class balance.
 
Plots, from the Logistic Regression on the three validation folds (every prediction is on rows the model was not trained on):
 
![Precision-recall curve by fold](figures/pr_curve.png)
 
![Calibration plot](figures/calibration.png)
 
- **Precision-recall:** in every fold the curve is far above the lapse rate of that fold (0.21 to 0.27), so the model ranks members much better than chance. The dots mark the operating point.
- **Calibration:** predicted probabilities are close to the actual lapse rate, slightly low. For example, members predicted at 20% to 30% lapsed 29.3% of the time (mean prediction 24.6%), and those predicted at 60% or more lapsed 71.0% (mean prediction 70.2%). In fold 3 the model's mean prediction was 21.3% against an actual 26.7%, because lapses became more common after the training period (drift).
 
**Threshold:** the decision is to call the top 20% of members by predicted probability in each period, because the capacity cap is stricter than the cost rule. The cost rule alone (`150p - 25 > 0`) would call everyone above the break-even probability of 0.167, which is about 46% to 49% of members (1,169, 1,210 and 1,237 of 2,550 in the three folds) and would save more (SAR 13,657, 15,255 and 19,343 per 1,000), but exceeds what the team can call. With the cap, the effective probability cut-off is 0.351, 0.350 and 0.361 in the three folds. In use no fixed probability cut-off is needed: each month, rank the members whose memberships end next month and call the top 20%. In this evaluation the 20% is taken over each validation fold as a whole, which is slightly looser than a monthly cap (section 9).
 
Result at that threshold: 510 members called in each validation fold of 2,550 (20% coverage); precision 0.535 and recall 0.461 on average; **expected saving SAR 11,059 per 1,000 expiring memberships (spread 1,314 across folds)**, against SAR 8,314 for the rule.
 
## 7. Errors by slice
 
Slices: `club` (9 values), `plan` (4), `joined_channel` (4), and whether the member also appears in the training rows of that fold (`member_status`). Results pool the three validation folds (7,650 rows), with the real policy of calling the top 20% of each fold. "False alarms" is the share of calls that went to members who would have renewed (1 minus precision). "Lift" is precision divided by the slice's lapse rate: how many times better than calling at random inside that slice.
 
| Slice | n | Lapse rate | Recall | False alarms | Lift | Saving per 1,000 (SAR) |
|---|---|---|---|---|---|---|
| `club` WADI-A | 833 | 0.200 | 0.353 | 0.443 | 2.78 | 7,443 |
| `club` WADI-B | 931 | 0.232 | 0.514 | 0.528 | 2.04 | 11,574 |
| `club` WADI-C | 811 | 0.166 | 0.400 | 0.491 | 3.06 | 6,720 |
| `club` WADI-D | 777 | 0.277 | 0.498 | 0.415 | 2.11 | 14,768 |
| `club` WADI-E | 822 | 0.197 | 0.401 | 0.454 | 2.77 | 8,242 |
| `club` WADI-F | 854 | 0.240 | 0.463 | 0.486 | 2.14 | 11,270 |
| `club` WADI-G | 852 | 0.279 | 0.496 | 0.424 | 2.06 | 14,759 |
| `club` WADI-H | 808 | 0.241 | 0.338 | 0.507 | 2.04 | 8,106 |
| `club` WADI-I | 962 | 0.261 | 0.574 | 0.440 | 2.15 | 15,774 |
| `plan` annual | 1,952 | 0.223 | 0.452 | 0.497 | 2.25 | 10,118 |
| `plan` monthly | 1,938 | 0.198 | 0.219 | 0.417 | 2.95 | 4,644 |
| `plan` quarterly | 1,920 | 0.192 | 0.383 | 0.470 | 2.77 | 7,552 |
| `plan` student | 1,840 | 0.324 | 0.665 | 0.455 | 1.68 | 22,473 |
| `joined_channel` app | 1,910 | 0.254 | 0.455 | 0.475 | 2.06 | 11,846 |
| `joined_channel` corporate | 1,942 | 0.149 | 0.279 | 0.430 | 3.82 | 4,428 |
| `joined_channel` referral | 1,950 | 0.312 | 0.605 | 0.447 | 1.77 | 19,769 |
| `joined_channel` walk_in | 1,848 | 0.216 | 0.372 | 0.505 | 2.29 | 8,022 |
| `member_status` new member | 1,683 | 0.223 | 0.469 | 0.463 | 2.41 | 10,814 |
| `member_status` seen in training | 5,967 | 0.236 | 0.456 | 0.465 | 2.27 | 11,128 |
 
The model does better than random in every slice (lift between 1.68 and 3.82), and it does not do worse on members it has not seen (lift 2.41 against 2.27).
 
**Worst slice:** `plan = student`, with the lowest lift (1.68; `joined_channel = referral` is next at 1.77). Part of this is a ceiling effect: students lapse the most (32.4%), so the best possible lift is 1 / 0.324 = 3.1, and the group already gets the highest saving of all slices (SAR 22,473 per 1,000) because 39.6% of its members are called. It is the weakest slice by lift, not a slice where money is lost.
 
**Change tested:** one new feature, `visits_trend = visits_last_30d / (visits_prev_30d + 1)`, a falling visit count being a natural sign of leaving. Same folds, same preprocessing, same 20% cap, run without and with the feature.
 
**Effect on every slice:** for `student` the lift stays 1.688 and the saving stays SAR 22,514 per 1,000 (no change). Across the other slices the lift moved between -0.055 (`corporate`) and +0.056 (`plan` monthly), and the saving per 1,000 moved between -SAR 208 (`plan` quarterly) and +SAR 130 (`club` WADI-I), in both directions. Overall saving is SAR 11,059 per 1,000 before and after. These changes are within noise, so the feature was not kept. (The numbers in this paragraph come from the pipeline with the "was missing" flag, so they differ from the table above by under 0.03 in lift.)
 
## 8. Comparison
 
Challenger: the regularised linear model (`LogisticRegression`). Reference: the baseline rule. Both are compared on matched rows: the same rows, each row with the call decision of each method under the 20% cap. The measure is the difference in expected saving per 1,000 expiring memberships. The 95% interval comes from a paired bootstrap of 2,000 draws that re-draws whole members (a member appears in several rows, so rows are not independent), with seed 42.
 
**Minimum worthwhile effect (fixed before any model result was seen):** the challenger must save at least SAR 1,500 more per 1,000 expiring memberships than the baseline (about 5 percentage points more precision among the 20% called), because anything smaller does not justify the extra complexity and maintenance of a boosted-tree model.
 
Where the figure comes from: each additional would-be lapse reached by a call is worth 0.25 x 600 = SAR 150, so 10 more among the 200 members called (20% of 1,000) is SAR 1,500, or 10 / 200 = 5 percentage points of precision.
 
Decision rule, set with that figure: adopt the challenger if the whole 95% interval is above SAR 1,500; keep the reference if the whole interval is below it; otherwise undecided. The challenger finally evaluated is the Logistic Regression, and the same minimum applies.
 
**Validation folds** (7,650 matched rows from 2,554 members):
 
| Comparison | Mean gap (SAR per 1,000) | 95% interval | Verdict |
|---|---|---|---|
| Logistic Regression vs rule | 2,745 | 1,940 to 3,474 | adopt |
| HistGradientBoosting vs rule | 2,294 | 1,537 to 3,022 | adopt |
| HistGradientBoosting vs Logistic Regression | -451 | -929 to 49 | keep Logistic Regression |
 
**Reserved test block** (1,800 rows, trained on all 10,200 working rows, evaluated once):
 
| Method | Precision | Recall | PR-AUC | Saving per 1,000 (SAR) |
|---|---|---|---|---|
| Act on nobody | 0 | 0 | 0.302 | 0 |
| Baseline rule | 0.506 | 0.335 | 0.484 | 10,167 |
| Logistic Regression | 0.614 | 0.407 | 0.590 | 13,417 |
 
Gap on the test block: SAR 3,250 per 1,000, 95% interval 1,413 to 5,008. The lower end is just below the minimum of 1,500, so by the rule fixed in advance the test-block verdict is **undecided**.
 
**Verdict:** on the validation folds the Logistic Regression clears the minimum with room to spare (interval 1,940 to 3,474), and on the test block its gap is larger (3,250) and points the same way, but that interval is wide, as the block has only 1,800 rows, and its lower end (1,413) is 87 below the minimum. The evidence therefore favours adopting it over the rule, without meeting the pre-set bar on the final test. Taking the Logistic Regression as the reference model and the gradient-boosted model as the challenger, the gap is -451 (interval -929 to 49), well below the minimum: the challenger is not adopted and the Logistic Regression is kept. Three comparisons were run, each with an unadjusted 95% interval; a stricter correction for several comparisons would make the verdicts more cautious, and the gradient-boosted result against the rule (interval 1,537 to 3,022) is the closest to the minimum. The recommended next step is a limited pilot in which the model's list is used for part of the calls, while the retention team tracks the real call success rate. The minimum effect was not changed after seeing the test result.
 
## 9. Who is harmed, and limits
 
- **A missed case harms:** a member who is about to leave is not contacted, so the club loses the membership (SAR 600) and the member never gets the offer to stay. With a 20% cap and about 0.46 recall, more than half of the members who lapse are not called.
- **A false alarm harms:** a member who would have renewed gets an unnecessary call (SAR 25 for the club) and a call they did not need. About half of the calls (46.5%) reach members who would have renewed.
- **Responsible use:** the scores are only for deciding who receives a retention call. They should not be used to deny a renewal or to change a member's price.
- **Data used:** only columns that help the decision are used. Identifiers (`member_id`, `row_id`) are not model inputs; the dataset has no names or contact details, and `age` is the only personal attribute used. `age` was kept and was not tested for removal; dropping it is the data-minimisation option if its contribution turns out to be small.
- **This validation does not show:**
  - The data is synthetic, so the results show how the method behaves, not how Wadi's real members behave.
  - Results are for one time window (2025-01 to 2026-06). The lapse rate rose over it (21.1%, 22.1%, 26.7% in the validation folds, 30.2% in the test block), and the model under-predicts lapses in the later periods. If the rise continues, scores will drift further and the model needs monitoring and retraining.
  - The 1-in-4 call success rate is taken from the brief and was not measured. Every saving figure scales with it, and the case for calling beyond the 20% cap depends on it too.
  - The 20% call cap is applied to each validation fold as a whole, not to each month, and there is no gap between training and validation windows. A monthly cap and a one-month gap would match real use more closely; the effect of these two choices on the figures was not measured.
  - The labels of the test block were not used for any modelling choice, but the early data description and leakage screen used all rows (section 3).
  - The same members appear in training and validation rows (new members are 34.4%, 19.4% and 12.2% of validation rows in folds 1 to 3), so scores may be slightly better than for entirely unseen members, although the slice check shows no drop for new members.
  - The test block has only 1,800 rows, so its interval is wide, and it is a single later period.
  - The timing of the features is assumed from their names (section 1), because the brief does not specify it.
  - Slices are described by lift, which has a ceiling set by each slice's lapse rate (section 7), and slices of a few hundred rows are noisy, so small differences between them should not be read as findings.
  - The gradient-boosted model was not tuned, so it may do better with tuning.
 
## 10. Reproduce
 
From a clean clone, on a machine with Python 3 (the version used is the first line of `requirements.txt`):
 
```
git clone https://github.com/rvbw/wadi-renewal-prediction.git
cd wadi-renewal-prediction
pip install -r requirements.txt
pip install jupyter
jupyter nbconvert --to notebook --execute wadi_renewal_prediction.ipynb --output wadi_renewal_prediction_executed.ipynb --ExecutePreprocessor.timeout=600
```
 
The data is in `Data/wadi_renewals.csv`. The notebook reads it with a path relative to the repository root, so run the commands from the repository folder. The executed copy `wadi_renewal_prediction_executed.ipynb` is the run log. The figures used in section 6 are written to `figures/`.
 
Developed and run in Google Colab (open the notebook there; its first cell clones this repository and installs `requirements.txt`). Seed: `SEED = 42`, used for the models and for the bootstrap. Environment: `requirements.txt` pins the exact versions of numpy, pandas, scikit-learn and matplotlib, and records the Python version in its first line.

 ## Acknowledgements

Dataset and project brief: SDAIA Academy, AE-201 AI Engineering track, capstone project (Option A, Wadi Fitness Clubs). Thanks to the course trainer for the guidance during the program.
- SDAIA Academy: https://github.com/SDAIAAcademy
- Course Resources: https://github.com/SDAIAAcademy/ae-201
