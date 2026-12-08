# Wadi Fitness Clubs: Membership Non-Renewal Prediction
 
Which memberships ending next month should Wadi's retention team call, given that it can only call 20% of them.
 
> Status: draft. Items marked `TODO` are filled in as each step of the project is completed. Nothing marked `TODO` is a result yet.
 
## 1. Framing
 
- **Decision:** Wadi's retention team decides which expiring memberships receive a retention call. Capacity: calls can cover 20% of memberships ending next month.
- **Target, unit, moment:** target `lapsed` (1 = membership not renewed, 0 = renewed); one row is one member's membership period (`member_id` + `period_end`); the prediction is made about one month before `period_end`, using only information available at that time. `TODO: confirm the exact moment against the official dataset description.`
- **Population:** 12,000 rows covering 2,936 members, with `period_end` from 2025-01-01 to 2026-06-24. About 24% of rows are lapses (2,871 lapsed, 9,129 renewed). `TODO: confirm no rows are excluded, or state how many were left out and why.`
- **Costs:** a retention call costs SAR 25, succeeds in 1 in 4 would-be lapses, and can cover 20% of expiring memberships; a lapse costs SAR 600. Source: dataset description in the AE-201 capstone guide. Expected saving from calling a member with lapse probability `p` is `0.25 x 600 x p - 25 = 150p - 25`, which breaks even at `p` of about 0.17.
- **Columns left out, and why:**
  - `exit_survey_score`: filled in when a member leaves, so it is not available at prediction time (see section 4).
  - `member_lapse_rate`: computed from the member's own outcomes, including later periods (see section 4).
  - `row_id`, `member_id`: identifiers, not behaviour.
 
## 2. Baseline
 
| Baseline | Ranking score | Decision score |
|---|---|---|
| Act on nobody (majority class: nobody lapses) | `TODO` | SAR 0 |
| Rule: call the 20% of members with the fewest `visits_last_30d` (cut-off set on training rows only) | `TODO` | `TODO` |
 
The rule follows from the idea that falling attendance comes before cancelling. It was chosen for that reason, and its cut-off is taken from training rows only, never from validation rows.
 
## 3. Pipeline and validation
 
- **Preparation:** `age` has 1,328 missing values (11%), imputed with the median fitted on training rows only; categorical columns (`club`, `plan`, `joined_channel`, `payment_method`) one-hot encoded; numeric columns scaled for the linear model. All steps sit inside one scikit-learn `Pipeline` fitted on training rows only. `TODO: confirm once built.`
- **Leakage test:** `TODO: which test, and its result.`
- **Validation scheme:** `TODO: confirm.` Planned: time-ordered folds (train on earlier periods, validate on the next). The model is used to score future memberships, so validation must look forward in time. A random split would put the same member's rows on both sides, since each member appears about four times, and would give an optimistic score.
- **Test block:** `TODO: the last 15% of rows by date; opened once, on <date>.`
 
## 4. Leakage audit
 
| Leak | How it was found | Score before | Score after |
|---|---|---|---|
| `exit_survey_score` | AUC of 1.000 on its own. It is 0 in all 9,129 renewed rows and 1 to 5 in all 2,871 lapsed rows, so it records the outcome. | `TODO` | `TODO` |
| `member_lapse_rate` | AUC of 0.868 on its own. Correlation of 1.0 with each member's average of `lapsed` over all their rows. The value is identical in every row of a member, for example member M50014 has 4 lapses in 11 periods and 0.364 in all 11 rows, including rows dated before those lapses. | `TODO` | `TODO` |
 
Score before and after: PR-AUC on validation rows with all numeric columns, then without the leaks. `TODO`
 
## 5. Models
 
| Model | Mean over folds | Spread over folds |
|---|---|---|
| Baseline | `TODO` | `TODO` |
| Regularised linear model (`LogisticRegression`) | `TODO` | `TODO` |
| Gradient-boosted trees (`HistGradientBoostingClassifier`) | `TODO` | `TODO` |
 
All three are scored on the same folds with the same metric.
 
## 6. Metrics and threshold
 
`TODO: precision-recall curve and calibration plot as images. Chosen threshold, how it follows from the costs (150p - 25, 20% coverage cap), share of cases acted on, and expected saving.`
 
## 7. Errors by slice
 
| Slice | n | Rate | Recall | False alarms | Ranking inside the slice |
|---|---|---|---|---|---|
| `TODO` | | | | | |
 
**Worst slice:** `TODO`. **Change tested:** `TODO`. **Effect on every slice:** `TODO`.
 
## 8. Comparison
 
`TODO: challenger against baseline on the same rows: the difference, its 95% interval, the minimum effect, and the verdict (adopt, keep the baseline, or undecided).`
 
Minimum worthwhile effect, to be fixed before any model result is seen: `TODO. Draft: the challenger must save at least SAR 1,500 more per 1,000 expiring memberships than the baseline (about 10 more would-be lapses among the 200 called, each worth 0.25 x 600 = SAR 150), because a smaller gain does not justify the extra complexity.`
 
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
 
Seed: `SEED = 42`. Environment: `requirements.txt` pins the versions of pandas, numpy, scikit-learn and matplotlib. `TODO: add Python version.`
 
