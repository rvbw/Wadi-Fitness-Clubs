# Wadi Fitness Clubs: Membership Non-Renewal Prediction
 
Which memberships ending next month should Wadi's retention team call, given that it can only call 20% of them.
 
> Status: draft. Items marked `TODO` are filled in as each step of the project is completed. Nothing marked `TODO` is a result yet.
 
## 1. Framing
 
- **Decision:** Wadi's retention team decides which expiring memberships receive a retention call. Capacity: calls can cover 20% of memberships ending next month.
- **Target, unit, moment:** target `lapsed` (1 = membership not renewed, 0 = renewed); one row is one member's membership period (`member_id` + `period_end`); the prediction is made about one month before `period_end`, using only information available at that time. `TODO: confirm the exact moment against the official dataset description.`
- **Data:** `wadi_renewals.csv`, a synthetic dataset supplied with the SDAIA AE-201 capstone brief (option A). The brief states that it contains intentionally planted leakage, which this project looks for independently.
- **Population:** 12,000 rows covering 2,936 members, with `period_end` from 2025-01-01 to 2026-06-24. About 24% of rows are lapses (2,871 lapsed, 9,129 renewed). `TODO: confirm no rows are excluded, or state how many were left out and why.`
- **Costs:** a retention call costs SAR 25, succeeds in 1 in 4 would-be lapses, and can cover 20% of expiring memberships; a lapse costs SAR 600. Source: dataset description in the AE-201 capstone guide. Expected saving from calling a member with lapse probability `p` is `0.25 x 600 x p - 25 = 150p - 25`, which breaks even at `p` of about 0.17.
- **Columns left out, and why:**
  - `exit_survey_score`: filled in when a member leaves, so it is not available at prediction time (see section 4).
  - `member_lapse_rate`: computed from the member's own outcomes, including later periods (see section 4).
  - `row_id`, `member_id`: identifiers, not behaviour.
 
## 2. Baseline
 
| Baseline | Ranking score | Decision score |
|---|---|---|
| Act on nobody (majority class: nobody lapses) | 0.27 | SAR 0 |
| Rule: call the 20% of members with the fewest `visits_last_30d` (cut-off set on training rows only) | 0.457 | SAR 21,975 |
 
The rule follows from the idea that falling attendance comes before cancelling. It was chosen for that reason, and its cut-off is taken from training rows only, never from validation rows.
 
Class balance: about 76% of rows renew and 24% lapse, so a model that always predicts "renews" is right about 76% of the time while helping nobody. Accuracy is therefore not used; the ranking score is PR-AUC (average precision), where a model with no signal scores about the lapse rate (0.24).
 
Scores: the **ranking score** measures how well the model orders members from most to least likely to lapse (PR-AUC). The **decision score** measures the money result of acting on that order: the expected saving in SAR when calling the 20% highest-ranked members, using the costs in section 1. `TODO: confirm these two definitions with the trainer.`
 
## 3. Pipeline and validation
 
- **Preparation:** `age` has 1,328 missing values (11%), imputed with the median fitted on training rows only; categorical columns (`club`, `plan`, `joined_channel`, `payment_method`) one-hot encoded; numeric columns scaled for the linear model. All steps sit inside one scikit-learn `Pipeline` fitted on training rows only. `TODO: confirm once built.`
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
 
  The first two were investigated and removed (section 4). `visits_last_30d` is strong but plausible, since falling attendance comes before cancelling. `TODO: confirm from the dataset description that it is measured before the prediction moment.`
 
  Missing `age`: `TODO: check whether missing age is related to lapsing; add an age-missing indicator if it is.`
- **Validation scheme:** `TODO: confirm.` Planned: time-ordered folds (train on earlier periods, validate on the next). The model is used to score future memberships, so validation must look forward in time. A random split would put the same member's rows on both sides, since each member appears about four times, and would give an optimistic score.
- **Test block:** `TODO: the last 15% of rows by date; opened once, on <date>.`
 
## 4. Leakage audit
 
| Leak | How it was found | Score before | Score after |
|---|---|---|---|
| `exit_survey_score` | AUC of 1.000 on its own. It is 0 in all 9,129 renewed rows and 1 to 5 in all 2,871 lapsed rows, so it records the outcome. | `TODO` | `TODO` |
| `member_lapse_rate` | AUC of 0.868 on its own. Correlation of 1.0 with each member's average of `lapsed` over all their rows. The value is identical in every row of a member, for example member M50014 has 4 lapses in 11 periods and 0.364 in all 11 rows, including rows dated before those lapses. | `TODO` | `TODO` |
 
Score before and after: PR-AUC on validation rows, using a quick gradient-boosted model on the numeric columns, first with all of them and then without the leaks. The split is by time: rows are sorted by `period_end`, the last 15% is set aside as the test block and not touched, and the rest is split 80/20 into training and validation rows. `TODO: fill in the scores and the date ranges of each part.`
 
Possible replacement feature (not used unless added): a lapse rate built only from a member's earlier rows (`shift` then expanding mean), which does not look at the future. `TODO: decide whether to build it; if used, state it here and check that it never sees later rows.`
 
## 5. Models
 
| Model | Mean over folds | Spread over folds |
|---|---|---|
| Baseline | `TODO` | `TODO` |
| Regularised linear model (`LogisticRegression`) | `TODO` | `TODO` |
| Gradient-boosted trees (`HistGradientBoostingClassifier`) | `TODO` | `TODO` |
 
All three are scored on the same folds with the same metric.
 
## 6. Metrics and threshold
 
Metrics: PR-AUC for ranking, and expected saving in SAR at the chosen threshold for the decision. Precision and recall are reported at that threshold. Accuracy is not used because of the 76% / 24% class balance.
 
`TODO: precision-recall curve and calibration plot as images. Chosen threshold, how it follows from the costs (150p - 25, 20% coverage cap), share of cases acted on, and expected saving.`
 
## 7. Errors by slice
 
Planned slices (at least three required): `club`, `plan`, `joined_channel`. `TODO: confirm once the data is explored by slice.`
 
| Slice | n | Rate | Recall | False alarms | Ranking inside the slice |
|---|---|---|---|---|---|
| `TODO` | | | | | |
 
**Worst slice:** `TODO`. **Change tested:** `TODO`. **Effect on every slice:** `TODO`.
 
## 8. Comparison
 
`TODO: challenger against baseline on the same rows: the difference, its 95% interval, the minimum effect, and the verdict (adopt, keep the baseline, or undecided).`
 
**Minimum worthwhile effect (fixed before any model result was seen):** the challenger must save at least SAR 1,500 more per 1,000 expiring memberships than the baseline (about 5 percentage points more precision among the 20% called), because anything smaller does not justify the extra complexity and maintenance of a boosted-tree model.
 
Where the figure comes from: each additional would-be lapse reached by a call is worth 0.25 x 600 = SAR 150, so 10 more among the 200 members called (20% of 1,000) is SAR 1,500, or 10 / 200 = 5 percentage points of precision. `TODO: commit this section before any model is evaluated, so the date proves it was set in advance.`
 
## 9. Who is harmed, and limits
 
- **A missed case harms:** a member who is about to leave is not contacted, so the club loses the membership (SAR 600) and the member never gets the offer to stay.
- **A false alarm harms:** a member who would have renewed gets an unnecessary call (SAR 25 for the club) and a call they did not need.
- **This validation does not show:** `TODO. For example: the data is synthetic; results are for one time window (2025-01 to 2026-06); the 1-in-4 call success rate is taken from the brief, not measured.`
 
## 10. Reproduce
 
```
TODO: commands from a clean clone, with the seed.
Example:
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/Capstone_Wadi.ipynb
```
 
Developed and run in Google Colab. Seed: `SEED = 42`. Environment: `requirements.txt` pins the versions of pandas, numpy, scikit-learn and matplotlib. `TODO: add Python version.`
 
