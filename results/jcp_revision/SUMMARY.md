# JCP revision — additional computations (Tasks 1–2)

Code: `src/icsder/jcp_task1.py`, `jcp_task2.py`, `jcp_task2_analyze.py`. Environment: Python 3.13.0, pinned
versions from `requirements_freeze.txt` (scikit-learn 1.9.1, LightGBM 4.7.0, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1).

## Control checks
- Task 1 (saved outputs, seeds 0–2, 95th): all rows of Table 4, Table 7 and the 3-method RSI of Table 12 reproduced
  to three decimals; expected unrounded RSI over precision conventions reproduced exactly:
  IED 0.828 (1/15; 0/5 with AE), ICS −0.067 (8/15; 4/5 with AE); 7 methods 0.878 and 0.143.
- **One discrepancy:** the text (Section 3.6) and the task description name T0815 as the IED target-majority technique,
  but the saved Table 4 values were computed with **T0814**, which is the actual majority (108 of 362 held-out IED attack
  flows: length manipulation 59 + query flooding 49; T0815 = 76). With T0814 the Table 4 row (0.333 / 0.333 / 0.067 /
  0.333) is reproduced exactly; with T0815 it would be 0.167 / 0.167 / 0.100 / 0.167. Main outputs use **T0814**;
  `task1_majorityT0815_*` keeps the alternative. → Correct "T0815 for IED" to "T0814 for IED" in Section 3.6.
- Task 2 (full rerun, condition A, seeds 0–2): all 128,660 held-out alert rows (technique, mitigation lists, random lists)
  identical to the saved exp05c outputs; false alerts and specific false alerts identical for all 6 runs; Tables 4, 6 and 9
  reproduced (IED 3482.3 ± 174.8, 5.88 ± 0.30 %, 21.8 ± 9.6 %, 29.4 ± 1.5 /h; ICS 3039.0 ± 118.1, 12.04 ± 0.47 %,
  56.8 ± 3.5 %, 1828.7 ± 71.1 /h; detected 309 and 8268.3 ± 192.8).

## Do the article's conclusions hold with 10 seeds and at the 99th percentile?
- **IED, reference dependence — holds.** RSI over references (6 methods) = 0.138 in all four conditions
  (6/15 reversed; 4/5 pairs with AE; worst = alternative). AE technique 0.397 ± 0.035 (10 seeds) vs 0.406 (3 seeds).
  At the 99th percentile all 309 detected IED attack flows are still detected, so AE endpoints are unchanged;
  normal-flow FPR falls from 5.91 % to 1.18 % (10 seeds).
- **ICS-Flow, precision-convention reversal — holds for the AE.** 4 of 5 pairs with AE reverse when P@5 replaces P≤5
  in all four conditions (exception: random). RSI (6 methods) moves from −0.067 (3 seeds) to +0.067 (10 seeds) because
  one pair NOT involving the AE stops reversing (7/15 instead of 8/15).
- ICS-Flow reference RSI (6 methods): 0.690 (3 seeds, 2/15) → 0.828 (10 seeds, 1/15); 0/5 pairs with AE in every condition.
- At the 99th percentile on ICS-Flow: detected attack flows 7,722 ± 208 (vs 8,441 ± 280), FPR 3.75 % (vs 12.97 %),
  569 false alerts per span hour (vs 1,970); AE P≤5 / P@5 = 0.379 / 0.195 (10 seeds).
- Lemma 1 condition (Generic P≤5 inside (P@5, P≤5) of the method) agrees with the observed reversal in all 16 checks
  (IED: never inside, no reversal; ICS: inside for AE and classifier, reversal observed).
- ROC AUC here is per held-out capture point with the recommendation feature set (IED 0.897, ICS 0.970); it is not the
  pooled 63-feature benchmark of Table 3.

## Files
task1_extended.csv, task1_extended_with_sd.csv, task1_table11.csv, task1_rsi.csv, task1_per_seed.csv;
task2_reruns.csv (target, condition, seeds, metric, mean, sd), task2_reruns_per_seed.csv, task2_rsi.csv,
task2_lemma1.csv; task2/ per-seed alert and detection files.
