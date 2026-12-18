# Decision-focused learning and causal graph stress tests v3.3

**L2_TEST_PROOF (Offline Research Evaluation)** · development · CPU only

| Hypothesis | Verdict |
|---|---|
| H11 | INSUFFICIENT_EVIDENCE |
| H12 | PASS |
| H13 | FALSIFIED |
| H14 | INSUFFICIENT_EVIDENCE |
| H15 | PASS |

## Locked design

Train [0,42) and calibration [75,89) contain 169243 and 41496 rows. The label maturity delay is 30 days with a three-day embargo. Empty calendar days supply no training rows. The label-free graph consumes earlier messages only, including [137,140). All five arms, slice vocabularies and thresholds freeze before the single canary scoring pass per run. The second run checks reproducibility. No model selection or promotion uses canary outcomes.

Deltas subtract the same-window PFL cost. Negative favors the candidate. Policy v1.1 charges realized USD with BLOCK before REVIEW before APPROVE on ties. The oracle costs zero for either realized class. Intervals use 1000 paired calendar-day bootstrap draws with replacement, seed 42, and 95% percentile bounds unless specified. PR-AUC uses average precision. ECE uses 15 equal-width bins. Bias is summed risk divided by fraud count. Absolute bias is the distance from one. These short windows cannot establish long-run production quality.

### H11 · Tail-local decisions

The unweighted LightGBM backbone uses six one-hop columns, 80 trees and one CPU thread. The backbone fits on [0,42). Both residuals fit out-of-sample predictions on calibration [75,89) rows of at least USD 500. SPO+ (Elmachtoub and Grigas, 2022) retains the best L2-regularized iterate over 256 projected subgradient steps on the unit ball, with step size 1e-4 / sqrt(t + 1). Training and inference clip scores to [0,1]. The tree maximizes realized regret reduction over fixed offsets, with depth 2, at least 100 rows and 10 frauds per child. Body scores and actions must be bit-identical.

Under Policy v1.1, REVIEW hedges uncertainty but never minimizes realized cost for either binary outcome. Skewed Bernoulli tails violate the central symmetry assumption behind the SPO+ Fisher consistency guarantee. Even a correct subgradient solver can favor APPROVE over a cheaper hedge in expectation.

H11 requires a positive control and the same arm to lower tail USD in both windows. Two-sided 97.5% Bonferroni intervals apply the first Holm-Bonferroni threshold to both arms conservatively, without step-down. Each arm passes with both upper bounds below zero and fails with any lower bound above zero. H11 is falsified if both arms fail. Overlap otherwise leaves insufficient evidence. Arm results: {'tail_spo_plus': 'FALSIFIED', 'tail_regret_tree': 'INSUFFICIENT_EVIDENCE'}.

The synthetic amount-only backbone can fit the 2% body rate but pools two USD 600 strata with 4% and 60% fraud. Only the residuals can distinguish them. Repeated identical day compositions explain point intervals.

| Arm | Tail USD | Delta | 95% CI |
|---|---|---|---|
| pfl_1hop | 25500 | 0 | [0, 0] |
| tail_spo_plus | 25500 | 0 | [0, 0] |
| tail_regret_tree | 14820 | -10680 | [-10680, -10680] |

### H12 · Event-time parity

The analytic one-second probe requires error below 1e-12 and byte invariance to batching, peers and future events. This is a deterministic check with no sampling interval. The independent brute-force oracle is in tests/test_streaming_entity_graph.py. Real device_id links remain NOT_VERIFIED. Only email links support the real two-hop replay.

Probe: {'max_error': 0.0, 'invariant': True, 'device_id': 'NOT_VERIFIED'}. Prefix counters before committing the final pending peer group: {'events': 460848, 'saturated_events': 54846, 'capped_fanout_events': 0, 'max_edges': 500, 'last_source_ts': 13151840, 'email_events': 338692, 'with_week_neighbors': 331647}.

### H13 · Worst-environment robustness

Wave 1A uses shallow trees throughout this section, including its one-hop PFL. Each bootstrap draw recomputes each arm's worst environment. H13 requires strictly lower synthetic worst-case USD against both one-hop and vanilla. A positive lower bound against either falsifies it. The mixup-minus-vanilla interval is [-9835.62, -6669.99] USD. Environment proxies do not establish causal identification. Ranking and calibration metrics refer to individual environments only.

| Arm | Environment | USD | Delta | 95% CI | PR-AUC | ECE |
|---|---|---|---|---|---|---|
| pfl_1hop | clean_env | 17421.68 | 0 | [0, 0] | 0.048429147 | 0.0054127776 |
| pfl_1hop | shifted_env | 17421.68 | 0 | [0, 0] | 0.048429147 | 0.0054127776 |
| pfl_1hop | worst | 17421.68 | 0 | [0, 0] | NO_EVIDENCE | NO_EVIDENCE |
| graph_2hop_vanilla | clean_env | 14588.374 | -2833.306 | [-4322.53, -1327.52] | 0.090167081 | 0.0086106418 |
| graph_2hop_vanilla | shifted_env | 29005.432 | 11583.752 | [10127.2, 13010.2] | 0.032488603 | 0.15581108 |
| graph_2hop_vanilla | worst | 29005.432 | 11583.752 | [10127.2, 13010.2] | NO_EVIDENCE | NO_EVIDENCE |
| graph_2hop_hub_capped | clean_env | 14445.258 | -2976.422 | [-4630.36, -1273.47] | 0.092111446 | 0.0071037016 |
| graph_2hop_hub_capped | shifted_env | 23870.732 | 6449.052 | [4946.93, 7910] | 0.043365856 | 0.091270271 |
| graph_2hop_hub_capped | worst | 23870.732 | 6449.052 | [4946.93, 7910] | NO_EVIDENCE | NO_EVIDENCE |
| graph_2hop_causal_mixup | clean_env | 15191.436 | -2230.244 | [-4031.42, -491.734] | 0.087861146 | 0.0077625997 |
| graph_2hop_causal_mixup | shifted_env | 20685.428 | 3263.748 | [1843.63, 4645.93] | 0.046339935 | 0.034571381 |
| graph_2hop_causal_mixup | worst | 20685.428 | 3263.748 | [1843.63, 4645.93] | NO_EVIDENCE | NO_EVIDENCE |

Email-only ablation on evaluation days, using the same Wave 1A trees. The five-arm window tables below use LightGBM as PFL.

| Arm | Environment | USD | Delta | 95% CI | PR-AUC | ECE |
|---|---|---|---|---|---|---|
| pfl_1hop | development | 136704.78 | 0 | [0, 0] | 0.092573792 | 0.0075363385 |
| pfl_1hop | worst | 136704.78 | 0 | [0, 0] | NO_EVIDENCE | NO_EVIDENCE |
| graph_2hop_vanilla | development | 141106.74 | 4401.962 | [855.211, 8994.94] | 0.094240256 | 0.0088750381 |
| graph_2hop_vanilla | worst | 141106.74 | 4401.962 | [855.211, 8994.94] | NO_EVIDENCE | NO_EVIDENCE |
| graph_2hop_hub_capped | development | 140931.02 | 4226.242 | [573.598, 8678.2] | 0.094164509 | 0.0086770492 |
| graph_2hop_hub_capped | worst | 140931.02 | 4226.242 | [573.598, 8678.2] | NO_EVIDENCE | NO_EVIDENCE |
| graph_2hop_causal_mixup | development | 136960.06 | 255.28 | [-465.781, 976.792] | 0.093418606 | 0.0079888644 |
| graph_2hop_causal_mixup | worst | 136960.06 | 255.28 | [-465.781, 976.792] | NO_EVIDENCE | NO_EVIDENCE |

### H14 · Mondrian IVAP

Validation-only IVAP uses p = upper / (1 + upper - lower). Groups require both labels and 10 positives, otherwise they retain PFL with INSUFFICIENT_EVIDENCE. Status by USD band: {'<25': 'FITTED', '[25,100)': 'FITTED', '[100,500)': 'FITTED', '>=500': 'FITTED'}.

Both windows must improve absolute tail bias and keep the upper bound on candidate minus 1.02 times PFL tail USD below zero. A positive lower bound on either contrast falsifies H14. Unresolved contrasts or an unsupported tail abstain. Decision residuals are evaluated as scores, with no calibration guarantee.

### H15 · Detect hidden regressions

Tier 1 enforces overall BLOCK in [0.0001, 0.05], REVIEW at most 0.20 and supported slice bias in [0.5, 2]. Tier 2 bounds candidate minus 1.05 times PFL slice USD. A positive lower bound rejects, an upper bound at most zero clears the margin. Crossing intervals abstain. These pointwise intervals screen slices without a simultaneous coverage claim. Any violation rejects the candidate. EMPTY slices have zero exposure and are excluded from clearance. At least one active slice is required. Sparse active slices return NO_EVIDENCE and prevent clearance, as do unresolved contrasts.

The six-feature pfl_1hop research backbone intentionally excludes ProductCD, and its Tier 1 bias failures on ProductCD:H/R/S in evaluation illustrate sensitivity to missing segment features.

Support requires 100 rows, 10 positives and 5 active days. The top 5 domains and known products come from training. History uses zero, one to two, or at least three prior weekly card events. Graph state prioritizes an unavailable email edge, then a full card or email queue, then normal.

H15 tests the detector. Each intervention repairs two error pairs outside a target and creates one inside it. All three must lower global loss and trigger exactly the targeted relative violation with no absolute violation. Detected 3/3. Individual model clearance is reported separately.

| Target | Global delta | Slice delta | 95% CI | Rejected |
|---|---|---|---|---|
| amount:>=500 | -450 | 5250 | [5250, 5250] | amount:>=500 |
| ProductCD:R | -50 | 2850 | [2850, 2850] | ProductCD:R |
| P_emaildomain:focus.test | -50 | 2850 | [2850, 2850] | P_emaildomain:focus.test |

## Eval [122,137)

43289 transactions across 15 days. Body changes count unequal score bits or actions on 41654 transactions below USD 500.

| Arm | USD | Delta | 95% CI | PR-AUC | ECE | Body changes |
|---|---|---|---|---|---|---|
| pfl_1hop | 139397.72 | 0 | [0, 0] | 0.097299195 | 0.0090453443 | 0 |
| tail_spo_plus | 217614.22 | 78216.506 | [45770.3, 114844] | 0.091259336 | 0.010187845 | 0 |
| tail_regret_tree | 145817.17 | 6419.456 | [-1944.6, 18730.9] | 0.096895242 | 0.0090961641 | 0 |
| mondrian_ivap | 138741.63 | -656.09 | [-6326.3, 4977.35] | 0.090139658 | 0.0031202831 | 41654 |
| graph_2hop_causal_mixup | 136960.06 | -2437.658 | [-6559.41, 1538.85] | 0.093418606 | 0.0079888644 | 41654 |

### Tail and calibration

1635 transactions of at least USD 500, including 120 frauds.

| Arm | Tail USD | Delta | 95% CI | Bias ratio | Absolute bias | ECE | PR-AUC | Recall at 0.10 |
|---|---|---|---|---|---|---|---|---|
| pfl_1hop | 29182.414 | 0 | [0, 0] | 0.41725641 | 0.58274359 | 0.043130864 | 0.13589294 | 0.041666667 |
| tail_spo_plus | 107398.92 | 78216.506 | [45770.3, 114844] | 0.0035222509 | 0.99647775 | 0.073380225 | 0.075941095 | 0 |
| tail_regret_tree | 35601.87 | 6419.456 | [-1944.6, 18730.9] | 0.43334774 | 0.56665226 | 0.044740836 | 0.13218518 | 0.15 |
| mondrian_ivap | 29625.414 | 443 | [75.475, 934.1] | 0.52370035 | 0.47629965 | 0.037308599 | 0.12670848 | 0.025 |
| graph_2hop_causal_mixup | 27669.624 | -1512.79 | [-4070.2, 612.665] | 0.483272 | 0.516728 | 0.04027855 | 0.1013626 | 0 |

| Arm | DFL adjusted CI | Absolute bias delta CI | NI margin CI (USD) |
|---|---|---|---|
| tail_spo_plus | [42971.9, 122066] | [0.309657, 0.632633] | [45354.6, 114101] |
| tail_regret_tree | [-2197.5, 19965.9] | [-0.0395562, -0.00103157] | [-2406.76, 17915.3] |
| mondrian_ivap | - | [-0.165309, -0.0770131] | [-465.9, 231.351] |

### Dual-threshold gate

| Arm | BLOCK | REVIEW | Tier 1 violations | Tier 2 violations | Empty | Unsupported | Gate |
|---|---|---|---|---|---|---|---|
| pfl_1hop | 0.0014553351 | 0.14421678 | amount:>=500, ProductCD:H, ProductCD:R, ProductCD:S | - | 1 | 0 | FALSIFIED |
| tail_spo_plus | 0.00050821225 | 0.10760239 | amount:>=500, ProductCD:H, ProductCD:R, ProductCD:S | amount:>=500, P_emaildomain:gmail.com, P_emaildomain:yahoo.com, P_emaildomain:aol.com, P_emaildomain:OTHER, P_emaildomain:MISSING, ProductCD:W, history:cold-start, history:sparse, history:established, graph:missing-edge, graph:normal | 1 | 0 | FALSIFIED |
| tail_regret_tree | 0.0028875696 | 0.14047449 | amount:>=500, ProductCD:H, ProductCD:R, ProductCD:S | - | 1 | 0 | FALSIFIED |
| mondrian_ivap | 0.0015939384 | 0.22123403 | REVIEW, P_emaildomain:anonymous.com, ProductCD:H | - | 1 | 0 | FALSIFIED |
| graph_2hop_causal_mixup | 0.0020559495 | 0.17464021 | amount:>=500, ProductCD:H, ProductCD:R, ProductCD:S | P_emaildomain:anonymous.com | 1 | 0 | FALSIFIED |

<details>
<summary>All slice contrasts, including unsupported levels</summary>

| Arm | Slice | Rows | Fraud | Days | Bias | Delta | 95% CI | Margin CI | Slice verdict |
|---|---|---|---|---|---|---|---|---|---|
| pfl_1hop | amount:<25 | 3272 | 174 | 15 | 1.0336655 | 0 | [0, 0] | [-174.774, -103.444] | PASS |
| pfl_1hop | amount:[25,100) | 22706 | 744 | 15 | 0.70821141 | 0 | [0, 0] | [-2216.15, -1552.4] | PASS |
| pfl_1hop | amount:[100,500) | 15676 | 486 | 15 | 0.85292979 | 0 | [0, 0] | [-3876.49, -3163.6] | PASS |
| pfl_1hop | amount:>=500 | 1635 | 120 | 15 | 0.41725641 | 0 | [0, 0] | [-1912.26, -1040.99] | FALSIFIED |
| pfl_1hop | P_emaildomain:gmail.com | 17118 | 794 | 15 | 0.5780175 | 0 | [0, 0] | [-3369.71, -2524.07] | PASS |
| pfl_1hop | P_emaildomain:yahoo.com | 7672 | 132 | 15 | 1.151155 | 0 | [0, 0] | [-1082.68, -673.282] | PASS |
| pfl_1hop | P_emaildomain:hotmail.com | 3177 | 127 | 15 | 1.3961537 | 0 | [0, 0] | [-580.265, -253.716] | PASS |
| pfl_1hop | P_emaildomain:anonymous.com | 2366 | 41 | 15 | 1.6437464 | 0 | [0, 0] | [-384.521, -180.774] | PASS |
| pfl_1hop | P_emaildomain:aol.com | 2077 | 61 | 15 | 0.7507184 | 0 | [0, 0] | [-542.455, -308.276] | PASS |
| pfl_1hop | P_emaildomain:OTHER | 4051 | 180 | 15 | 0.68647395 | 0 | [0, 0] | [-1253.91, -812.647] | PASS |
| pfl_1hop | P_emaildomain:MISSING | 6828 | 189 | 15 | 0.77459856 | 0 | [0, 0] | [-1422.51, -807.8] | PASS |
| pfl_1hop | ProductCD:C | 4727 | 605 | 15 | 0.63516709 | 0 | [0, 0] | [-1480.18, -896.309] | PASS |
| pfl_1hop | ProductCD:H | 1176 | 87 | 15 | 0.23590904 | 0 | [0, 0] | [-585.01, -189.758] | FALSIFIED |
| pfl_1hop | ProductCD:R | 1456 | 79 | 15 | 0.45043452 | 0 | [0, 0] | [-619.765, -334.978] | FALSIFIED |
| pfl_1hop | ProductCD:S | 642 | 40 | 15 | 0.37916811 | 0 | [0, 0] | [-135.305, -63.4963] | FALSIFIED |
| pfl_1hop | ProductCD:W | 35288 | 713 | 15 | 1.0039418 | 0 | [0, 0] | [-5597.79, -4202.62] | PASS |
| pfl_1hop | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| pfl_1hop | history:cold-start | 8065 | 206 | 15 | 0.69669251 | 0 | [0, 0] | [-1523.14, -1032.66] | PASS |
| pfl_1hop | history:sparse | 7700 | 210 | 15 | 0.80212558 | 0 | [0, 0] | [-1380.32, -1050.77] | PASS |
| pfl_1hop | history:established | 27524 | 1108 | 15 | 0.7756288 | 0 | [0, 0] | [-5151.06, -3885.33] | PASS |
| pfl_1hop | graph:missing-edge | 11400 | 774 | 15 | 0.67836717 | 0 | [0, 0] | [-2719.12, -1741.62] | PASS |
| pfl_1hop | graph:saturated | 5094 | 127 | 15 | 0.82510219 | 0 | [0, 0] | [-878.528, -513.449] | PASS |
| pfl_1hop | graph:normal | 26795 | 623 | 15 | 0.86920958 | 0 | [0, 0] | [-4679.27, -3508.1] | PASS |
| tail_spo_plus | amount:<25 | 3272 | 174 | 15 | 1.0336655 | 0 | [0, 0] | [-174.774, -103.444] | PASS |
| tail_spo_plus | amount:[25,100) | 22706 | 744 | 15 | 0.70821141 | 0 | [0, 0] | [-2216.15, -1552.4] | PASS |
| tail_spo_plus | amount:[100,500) | 15676 | 486 | 15 | 0.85292979 | 0 | [0, 0] | [-3876.49, -3163.6] | PASS |
| tail_spo_plus | amount:>=500 | 1635 | 120 | 15 | 0.0035222509 | 78216.506 | [45770.3, 114844] | [44724.6, 112987] | FALSIFIED |
| tail_spo_plus | P_emaildomain:gmail.com | 17118 | 794 | 15 | 0.5589382 | 14681.57 | [5064.28, 26135.1] | [2212.89, 23492.5] | FALSIFIED |
| tail_spo_plus | P_emaildomain:yahoo.com | 7672 | 132 | 15 | 1.0844931 | 9483.56 | [2363.49, 18274.2] | [1720.1, 17214.3] | FALSIFIED |
| tail_spo_plus | P_emaildomain:hotmail.com | 3177 | 127 | 15 | 1.3779788 | -430 | [-580.125, -299.875] | [-1040.28, -632.008] | PASS |
| tail_spo_plus | P_emaildomain:anonymous.com | 2366 | 41 | 15 | 1.5541955 | -270.8 | [-865, 738.1] | [-1174.56, 472.044] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | P_emaildomain:aol.com | 2077 | 61 | 15 | 0.68967741 | 6084 | [465.825, 11974.3] | [161.548, 11434.7] | FALSIFIED |
| tail_spo_plus | P_emaildomain:OTHER | 4051 | 180 | 15 | 0.63325134 | 29159 | [15982, 41853.1] | [15262.6, 40714.1] | FALSIFIED |
| tail_spo_plus | P_emaildomain:MISSING | 6828 | 189 | 15 | 0.74064939 | 19509.176 | [2740.1, 41367.9] | [1980.16, 39893.6] | FALSIFIED |
| tail_spo_plus | ProductCD:C | 4727 | 605 | 15 | 0.63516709 | 0 | [0, 0] | [-1480.18, -896.309] | PASS |
| tail_spo_plus | ProductCD:H | 1176 | 87 | 15 | 0.23590904 | 0 | [0, 0] | [-585.01, -189.758] | FALSIFIED |
| tail_spo_plus | ProductCD:R | 1456 | 79 | 15 | 0.43115668 | 2983 | [220.875, 6227.27] | [-224.42, 5766.74] | FALSIFIED |
| tail_spo_plus | ProductCD:S | 642 | 40 | 15 | 0.36555121 | -60 | [-160, 0] | [-271.472, -70.445] | FALSIFIED |
| tail_spo_plus | ProductCD:W | 35288 | 713 | 15 | 0.93720902 | 75293.506 | [43044.2, 110864] | [38619.6, 105528] | FALSIFIED |
| tail_spo_plus | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| tail_spo_plus | history:cold-start | 8065 | 206 | 15 | 0.65375046 | 10152.72 | [3074.45, 17857.7] | [2039.54, 16380.7] | FALSIFIED |
| tail_spo_plus | history:sparse | 7700 | 210 | 15 | 0.76136664 | 16887.12 | [8111.6, 25598.6] | [7089.47, 24228.9] | FALSIFIED |
| tail_spo_plus | history:established | 27524 | 1108 | 15 | 0.74652892 | 51176.666 | [28678.8, 77309.1] | [24371, 72190.4] | FALSIFIED |
| tail_spo_plus | graph:missing-edge | 11400 | 774 | 15 | 0.67004597 | 19504.176 | [2720.6, 41363.1] | [821.485, 38593.3] | FALSIFIED |
| tail_spo_plus | graph:saturated | 5094 | 127 | 15 | 0.77401339 | 2875.25 | [-1235.5, 9557.42] | [-1958.98, 8894.27] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | graph:normal | 26795 | 623 | 15 | 0.81027024 | 55837.08 | [35134.6, 77469.6] | [31293.2, 72597.4] | FALSIFIED |
| tail_regret_tree | amount:<25 | 3272 | 174 | 15 | 1.0336655 | 0 | [0, 0] | [-174.774, -103.444] | PASS |
| tail_regret_tree | amount:[25,100) | 22706 | 744 | 15 | 0.70821141 | 0 | [0, 0] | [-2216.15, -1552.4] | PASS |
| tail_regret_tree | amount:[100,500) | 15676 | 486 | 15 | 0.85292979 | 0 | [0, 0] | [-3876.49, -3163.6] | PASS |
| tail_regret_tree | amount:>=500 | 1635 | 120 | 15 | 0.43334774 | 6419.456 | [-1944.6, 18730.9] | [-3223.85, 16806] | FALSIFIED |
| tail_regret_tree | P_emaildomain:gmail.com | 17118 | 794 | 15 | 0.57823357 | -307.6 | [-953.885, 165] | [-3806.05, -2680.51] | PASS |
| tail_regret_tree | P_emaildomain:yahoo.com | 7672 | 132 | 15 | 1.1532978 | -105.8 | [-482.4, 120] | [-1381.85, -622.743] | PASS |
| tail_regret_tree | P_emaildomain:hotmail.com | 3177 | 127 | 15 | 1.3963112 | 40 | [0, 100] | [-534.769, -222.086] | PASS |
| tail_regret_tree | P_emaildomain:anonymous.com | 2366 | 41 | 15 | 1.6564967 | 50 | [-45, 145.125] | [-391.236, -67.8682] | PASS |
| tail_regret_tree | P_emaildomain:aol.com | 2077 | 61 | 15 | 0.74825938 | -423.6 | [-951.3, -5] | [-1475.64, -329.165] | PASS |
| tail_regret_tree | P_emaildomain:OTHER | 4051 | 180 | 15 | 0.69048272 | -282.4 | [-897.225, 239.005] | [-1862.89, -832.589] | PASS |
| tail_regret_tree | P_emaildomain:MISSING | 6828 | 189 | 15 | 0.776515 | 7448.856 | [-762.575, 20160.2] | [-1691.07, 18798.4] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | ProductCD:C | 4727 | 605 | 15 | 0.63516709 | 0 | [0, 0] | [-1480.18, -896.309] | PASS |
| tail_regret_tree | ProductCD:H | 1176 | 87 | 15 | 0.23590904 | 0 | [0, 0] | [-585.01, -189.758] | FALSIFIED |
| tail_regret_tree | ProductCD:R | 1456 | 79 | 15 | 0.44752313 | 0 | [0, 0] | [-619.765, -334.978] | FALSIFIED |
| tail_regret_tree | ProductCD:S | 642 | 40 | 15 | 0.37741811 | 0 | [0, 0] | [-135.305, -63.4963] | FALSIFIED |
| tail_regret_tree | ProductCD:W | 35288 | 713 | 15 | 1.0070708 | 6419.456 | [-1944.6, 18730.9] | [-6708.69, 13520.3] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| tail_regret_tree | history:cold-start | 8065 | 206 | 15 | 0.69669251 | 0 | [0, 0] | [-1523.14, -1032.66] | PASS |
| tail_regret_tree | history:sparse | 7700 | 210 | 15 | 0.82277271 | 2120.76 | [-692.1, 5734.51] | [-1864.94, 4413.74] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | history:established | 27524 | 1108 | 15 | 0.77345828 | 4298.696 | [-1298, 13009.6] | [-5684.26, 8402.1] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | graph:missing-edge | 11400 | 774 | 15 | 0.67883514 | 7448.856 | [-762.575, 20160.2] | [-2717.63, 17417] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | graph:saturated | 5094 | 127 | 15 | 0.82753236 | 150 | [45, 285] | [-743.457, -329.947] | PASS |
| tail_regret_tree | graph:normal | 26795 | 623 | 15 | 0.87123224 | -1179.4 | [-2087.75, -381.905] | [-6242.36, -4252.19] | PASS |
| mondrian_ivap | amount:<25 | 3272 | 174 | 15 | 1.3183091 | -15 | [-45, 0] | [-195.667, -111.821] | PASS |
| mondrian_ivap | amount:[25,100) | 22706 | 744 | 15 | 0.86845563 | -108.272 | [-1373.04, 699.701] | [-3511.87, -889.334] | PASS |
| mondrian_ivap | amount:[100,500) | 15676 | 486 | 15 | 1.3791895 | -975.818 | [-6138.37, 4083.03] | [-9846.88, 668.465] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | amount:>=500 | 1635 | 120 | 15 | 0.52370035 | 443 | [75.475, 934.1] | [-1435.09, -662.039] | PASS |
| mondrian_ivap | P_emaildomain:gmail.com | 17118 | 794 | 15 | 0.79031398 | -2280.114 | [-5346.69, 166.31] | [-8419.41, -2527.11] | PASS |
| mondrian_ivap | P_emaildomain:yahoo.com | 7672 | 132 | 15 | 1.6790196 | 1691.44 | [521.283, 2789.16] | [-351.329, 1983.69] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:hotmail.com | 3177 | 127 | 15 | 1.6960871 | -243.968 | [-1667.75, 784.068] | [-2245.01, 505.252] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:anonymous.com | 2366 | 41 | 15 | 2.3719685 | 442.4 | [-675.2, 1383.05] | [-1043.49, 1200.51] | FALSIFIED |
| mondrian_ivap | P_emaildomain:aol.com | 2077 | 61 | 15 | 1.1404145 | 200 | [-630.125, 904.205] | [-1139.32, 521.75] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:OTHER | 4051 | 180 | 15 | 0.9428277 | -123.296 | [-1831.46, 1218.51] | [-2979.01, 306.199] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:MISSING | 6828 | 189 | 15 | 1.0983015 | -342.552 | [-1698.95, 1018.22] | [-2848.57, 57.8277] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | ProductCD:C | 4727 | 605 | 15 | 0.74551438 | -521.53 | [-2036.48, 411.99] | [-3478.02, -531.411] | PASS |
| mondrian_ivap | ProductCD:H | 1176 | 87 | 15 | 0.34810034 | -1621 | [-3145.12, -359.625] | [-3668.72, -625.298] | FALSIFIED |
| mondrian_ivap | ProductCD:R | 1456 | 79 | 15 | 0.79261114 | -499 | [-2391.5, 910.025] | [-2975.29, 562.451] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | ProductCD:S | 642 | 40 | 15 | 0.55039181 | -138 | [-366.125, 75] | [-481.7, -27.6338] | PASS |
| mondrian_ivap | ProductCD:W | 35288 | 713 | 15 | 1.4624039 | 2123.44 | [-3389.29, 7487.7] | [-8703.82, 2793.14] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| mondrian_ivap | history:cold-start | 8065 | 206 | 15 | 0.97286108 | -1135.768 | [-2762.66, 300.445] | [-4239.29, -822.978] | PASS |
| mondrian_ivap | history:sparse | 7700 | 210 | 15 | 1.2280579 | 830.488 | [1.694, 1663.82] | [-1213.63, 447.04] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | history:established | 27524 | 1108 | 15 | 1.0382178 | -350.81 | [-5902, 4681.77] | [-10787.4, 285.87] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | graph:missing-edge | 11400 | 774 | 15 | 0.84165494 | -816.21 | [-3418.47, 1331.35] | [-5877.74, -501.482] | PASS |
| mondrian_ivap | graph:saturated | 5094 | 127 | 15 | 1.2244526 | 333.6 | [-788.045, 1340.11] | [-1523.35, 742.068] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | graph:normal | 26795 | 623 | 15 | 1.2868387 | -173.48 | [-4976.9, 4148.73] | [-9464.85, 301.906] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | amount:<25 | 3272 | 174 | 15 | 1.0428991 | -20 | [-55, 0] | [-204.674, -112.656] | PASS |
| graph_2hop_causal_mixup | amount:[25,100) | 22706 | 744 | 15 | 0.70006656 | -654.744 | [-2544.8, 930.383] | [-4665.72, -675.771] | PASS |
| graph_2hop_causal_mixup | amount:[100,500) | 15676 | 486 | 15 | 0.89799937 | -250.124 | [-2639.87, 2074.51] | [-6203.9, -1431.68] | PASS |
| graph_2hop_causal_mixup | amount:>=500 | 1635 | 120 | 15 | 0.483272 | -1512.79 | [-4070.2, 612.665] | [-5651.44, -697.634] | FALSIFIED |
| graph_2hop_causal_mixup | P_emaildomain:gmail.com | 17118 | 794 | 15 | 0.58521151 | -293.212 | [-2789.52, 1904.73] | [-5930.11, -825.828] | PASS |
| graph_2hop_causal_mixup | P_emaildomain:yahoo.com | 7672 | 132 | 15 | 1.137249 | -455.8 | [-2488.79, 1113.2] | [-3543.95, 413.263] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | P_emaildomain:hotmail.com | 3177 | 127 | 15 | 1.4643228 | -561.04 | [-1849.43, 248.444] | [-2405.44, -39.6859] | PASS |
| graph_2hop_causal_mixup | P_emaildomain:anonymous.com | 2366 | 41 | 15 | 1.6185007 | 725.4 | [450, 1091.6] | [164.868, 794.507] | FALSIFIED |
| graph_2hop_causal_mixup | P_emaildomain:aol.com | 2077 | 61 | 15 | 0.69886948 | 175.04 | [-328.931, 580.125] | [-744.587, 140.155] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | P_emaildomain:OTHER | 4051 | 180 | 15 | 0.69544501 | -797.336 | [-2441.91, 527.17] | [-3614.39, -470.627] | PASS |
| graph_2hop_causal_mixup | P_emaildomain:MISSING | 6828 | 189 | 15 | 0.85619477 | -1230.71 | [-3842.46, 667.494] | [-5233.74, -227.138] | PASS |
| graph_2hop_causal_mixup | ProductCD:C | 4727 | 605 | 15 | 0.67542961 | -677.988 | [-2648.26, 902.261] | [-4063.64, -23.9701] | PASS |
| graph_2hop_causal_mixup | ProductCD:H | 1176 | 87 | 15 | 0.23307793 | -358 | [-731, -5] | [-1308.73, -212.697] | FALSIFIED |
| graph_2hop_causal_mixup | ProductCD:R | 1456 | 79 | 15 | 0.43984783 | -1040 | [-3074.03, 581] | [-3655.17, 181.64] | FALSIFIED |
| graph_2hop_causal_mixup | ProductCD:S | 642 | 40 | 15 | 0.39666564 | -143 | [-396.125, 80] | [-514.851, -14.705] | FALSIFIED |
| graph_2hop_causal_mixup | ProductCD:W | 35288 | 713 | 15 | 1.0059004 | -218.67 | [-3488.95, 3156.81] | [-8453.39, -1579.13] | PASS |
| graph_2hop_causal_mixup | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| graph_2hop_causal_mixup | history:cold-start | 8065 | 206 | 15 | 0.70830394 | -958.736 | [-2747.88, 683.052] | [-4183.24, -556.526] | PASS |
| graph_2hop_causal_mixup | history:sparse | 7700 | 210 | 15 | 0.84265595 | 317.952 | [-602.284, 1310.55] | [-1817.61, 84.742] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | history:established | 27524 | 1108 | 15 | 0.78868767 | -1796.874 | [-5864.13, 1384.67] | [-10639.2, -2638.83] | PASS |
| graph_2hop_causal_mixup | graph:missing-edge | 11400 | 774 | 15 | 0.73093616 | -1903.698 | [-6062.67, 1061.18] | [-8781.22, -817.472] | PASS |
| graph_2hop_causal_mixup | graph:saturated | 5094 | 127 | 15 | 0.8523362 | 913.76 | [181.274, 1570.54] | [-656.377, 933.682] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | graph:normal | 26795 | 623 | 15 | 0.83907385 | -1447.72 | [-4404.02, 1391.7] | [-8540.11, -2702.3] | PASS |

</details>

## Canary [140,152)

31837 transactions across 12 days. Body changes count unequal score bits or actions on 30452 transactions below USD 500.

| Arm | USD | Delta | 95% CI | PR-AUC | ECE | Body changes |
|---|---|---|---|---|---|---|
| pfl_1hop | 99401.734 | 0 | [0, 0] | 0.088473923 | 0.0079264187 | 0 |
| tail_spo_plus | 127702.89 | 28301.152 | [12736.4, 47518.7] | 0.087728616 | 0.0090510821 | 0 |
| tail_regret_tree | 99812.334 | 410.6 | [-1450.28, 2546.05] | 0.087313211 | 0.0082426169 | 0 |
| mondrian_ivap | 95306.398 | -4095.336 | [-8808.34, -287.823] | 0.086809223 | 0.0042040059 | 30452 |
| graph_2hop_causal_mixup | 97851.86 | -1549.874 | [-3764.87, 326.53] | 0.089353918 | 0.0065180435 | 30452 |

### Tail and calibration

1385 transactions of at least USD 500, including 51 frauds.

| Arm | Tail USD | Delta | 95% CI | Bias ratio | Absolute bias | ECE | PR-AUC | Recall at 0.10 |
|---|---|---|---|---|---|---|---|---|
| pfl_1hop | 16127.038 | 0 | [0, 0] | 0.83936286 | 0.16063714 | 0.011285923 | 0.052049602 | 0.019607843 |
| tail_spo_plus | 44428.19 | 28301.152 | [12736.4, 47518.7] | 0.012218109 | 0.98778189 | 0.037258839 | 0.036823105 | 0 |
| tail_regret_tree | 16537.638 | 410.6 | [-1450.27, 2546.05] | 0.86578059 | 0.13421941 | 0.018570098 | 0.053753159 | 0.098039216 |
| mondrian_ivap | 16384.478 | 257.44 | [-929.605, 1511.8] | 1.0778533 | 0.077853255 | 0.0090257655 | 0.051552711 | 0 |
| graph_2hop_causal_mixup | 16882.638 | 755.6 | [239.875, 1567.43] | 0.94997315 | 0.050026852 | 0.0035901222 | 0.045269725 | 0 |

| Arm | DFL adjusted CI | Absolute bias delta CI | NI margin CI (USD) |
|---|---|---|---|
| tail_spo_plus | [10369.3, 50979.3] | [0.480271, 0.968944] | [12492.1, 47096.2] |
| tail_regret_tree | [-1596.29, 2878.02] | [-0.0522693, 0.0741234] | [-1784.08, 2206.64] |
| mondrian_ivap | - | [-0.218112, 0.423946] | [-1241.14, 1119.64] |

### Dual-threshold gate

| Arm | BLOCK | REVIEW | Tier 1 violations | Tier 2 violations | Empty | Unsupported | Gate |
|---|---|---|---|---|---|---|---|
| pfl_1hop | 0.0016647297 | 0.1558878 | ProductCD:H, ProductCD:S | - | 1 | 0 | FALSIFIED |
| tail_spo_plus | 0.00043973993 | 0.11382982 | amount:>=500, ProductCD:H, ProductCD:S | amount:>=500, P_emaildomain:gmail.com, P_emaildomain:aol.com, P_emaildomain:OTHER, ProductCD:W, history:established, graph:normal | 1 | 0 | FALSIFIED |
| tail_regret_tree | 0.0032666394 | 0.15186732 | ProductCD:H, ProductCD:S | - | 1 | 0 | FALSIFIED |
| mondrian_ivap | 0.0017589597 | 0.23422433 | REVIEW, P_emaildomain:anonymous.com | - | 1 | 0 | FALSIFIED |
| graph_2hop_causal_mixup | 0.0018217797 | 0.18456513 | ProductCD:H, ProductCD:S | - | 1 | 0 | FALSIFIED |

<details>
<summary>All slice contrasts, including unsupported levels</summary>

| Arm | Slice | Rows | Fraud | Days | Bias | Delta | 95% CI | Margin CI | Slice verdict |
|---|---|---|---|---|---|---|---|---|---|
| pfl_1hop | amount:<25 | 2212 | 134 | 12 | 0.91316816 | 0 | [0, 0] | [-148.814, -55.508] | PASS |
| pfl_1hop | amount:[25,100) | 16691 | 500 | 12 | 0.76425807 | 0 | [0, 0] | [-1383.79, -1157.23] | PASS |
| pfl_1hop | amount:[100,500) | 11549 | 377 | 12 | 0.82337134 | 0 | [0, 0] | [-3029.09, -2519.32] | PASS |
| pfl_1hop | amount:>=500 | 1385 | 51 | 12 | 0.83936286 | 0 | [0, 0] | [-1046.54, -594.525] | PASS |
| pfl_1hop | P_emaildomain:gmail.com | 12460 | 517 | 12 | 0.64716242 | 0 | [0, 0] | [-2493.82, -1906.38] | PASS |
| pfl_1hop | P_emaildomain:yahoo.com | 5618 | 119 | 12 | 0.98423258 | 0 | [0, 0] | [-758.462, -590.429] | PASS |
| pfl_1hop | P_emaildomain:hotmail.com | 2135 | 91 | 12 | 1.2408745 | 0 | [0, 0] | [-375.502, -191.32] | PASS |
| pfl_1hop | P_emaildomain:anonymous.com | 1939 | 36 | 12 | 1.6015581 | 0 | [0, 0] | [-376.604, -230.744] | PASS |
| pfl_1hop | P_emaildomain:aol.com | 1567 | 50 | 12 | 0.69932422 | 0 | [0, 0] | [-440.68, -256.547] | PASS |
| pfl_1hop | P_emaildomain:OTHER | 2934 | 93 | 12 | 0.87473962 | 0 | [0, 0] | [-615.428, -332.421] | PASS |
| pfl_1hop | P_emaildomain:MISSING | 5184 | 156 | 12 | 0.76354331 | 0 | [0, 0] | [-810.666, -593.898] | PASS |
| pfl_1hop | ProductCD:C | 3000 | 385 | 12 | 0.63759245 | 0 | [0, 0] | [-845.006, -633.151] | PASS |
| pfl_1hop | ProductCD:H | 848 | 36 | 12 | 0.40757694 | 0 | [0, 0] | [-266.017, -107.876] | FALSIFIED |
| pfl_1hop | ProductCD:R | 1409 | 46 | 12 | 0.83504739 | 0 | [0, 0] | [-458.676, -257.265] | PASS |
| pfl_1hop | ProductCD:S | 586 | 43 | 12 | 0.36672791 | 0 | [0, 0] | [-124.419, -24.2463] | FALSIFIED |
| pfl_1hop | ProductCD:W | 25994 | 552 | 12 | 0.98439262 | 0 | [0, 0] | [-4096.38, -3195.66] | PASS |
| pfl_1hop | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| pfl_1hop | history:cold-start | 6442 | 132 | 12 | 0.87609999 | 0 | [0, 0] | [-1078.53, -807.889] | PASS |
| pfl_1hop | history:sparse | 6387 | 169 | 12 | 0.81718828 | 0 | [0, 0] | [-1137.94, -805.48] | PASS |
| pfl_1hop | history:established | 19008 | 761 | 12 | 0.79364265 | 0 | [0, 0] | [-3410.3, -2706.72] | PASS |
| pfl_1hop | graph:missing-edge | 8086 | 537 | 12 | 0.67265193 | 0 | [0, 0] | [-1564.48, -1289.47] | PASS |
| pfl_1hop | graph:saturated | 3358 | 93 | 12 | 0.76604064 | 0 | [0, 0] | [-805.721, -463.002] | PASS |
| pfl_1hop | graph:normal | 20393 | 432 | 12 | 0.98438937 | 0 | [0, 0] | [-3246.82, -2606.7] | PASS |
| tail_spo_plus | amount:<25 | 2212 | 134 | 12 | 0.91316816 | 0 | [0, 0] | [-148.814, -55.508] | PASS |
| tail_spo_plus | amount:[25,100) | 16691 | 500 | 12 | 0.76425807 | 0 | [0, 0] | [-1383.79, -1157.23] | PASS |
| tail_spo_plus | amount:[100,500) | 11549 | 377 | 12 | 0.82337134 | 0 | [0, 0] | [-3029.09, -2519.32] | PASS |
| tail_spo_plus | amount:>=500 | 1385 | 51 | 12 | 0.012218109 | 28301.152 | [12736.4, 47518.7] | [12117.1, 46462.4] | FALSIFIED |
| tail_spo_plus | P_emaildomain:gmail.com | 12460 | 517 | 12 | 0.62081019 | 9003.52 | [3004.01, 15434.1] | [824.255, 13313.8] | FALSIFIED |
| tail_spo_plus | P_emaildomain:yahoo.com | 5618 | 119 | 12 | 0.91640503 | -260.8 | [-1579.03, 1603.02] | [-2249.25, 912.711] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | P_emaildomain:hotmail.com | 2135 | 91 | 12 | 1.2131153 | -445 | [-635, -270] | [-980.19, -481.697] | PASS |
| tail_spo_plus | P_emaildomain:anonymous.com | 1939 | 36 | 12 | 1.5172315 | 1275.44 | [-575.125, 4498.52] | [-890.464, 4217.4] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | P_emaildomain:aol.com | 1567 | 50 | 12 | 0.6271896 | 4700.4 | [1018.05, 9835.97] | [747.18, 9412.32] | FALSIFIED |
| tail_spo_plus | P_emaildomain:OTHER | 2934 | 93 | 12 | 0.81140667 | 11070.4 | [1653.07, 22284.9] | [1309.92, 21764] | FALSIFIED |
| tail_spo_plus | P_emaildomain:MISSING | 5184 | 156 | 12 | 0.72873393 | 2957.192 | [-153.988, 6916.16] | [-802.051, 6118.16] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | ProductCD:C | 3000 | 385 | 12 | 0.63759245 | 0 | [0, 0] | [-845.006, -633.151] | PASS |
| tail_spo_plus | ProductCD:H | 848 | 36 | 12 | 0.40661641 | 396 | [0, 1188] | [-243.105, 1021.69] | FALSIFIED |
| tail_spo_plus | ProductCD:R | 1409 | 46 | 12 | 0.81007846 | 2251 | [-135.125, 6156.12] | [-540.505, 5804.46] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | ProductCD:S | 586 | 43 | 12 | 0.36342867 | -20 | [-45, 0] | [-147.715, -34.2463] | FALSIFIED |
| tail_spo_plus | ProductCD:W | 25994 | 552 | 12 | 0.91037203 | 25674.152 | [10248.3, 44076.1] | [6980.95, 40198.5] | FALSIFIED |
| tail_spo_plus | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| tail_spo_plus | history:cold-start | 6442 | 132 | 12 | 0.81906698 | 5812.192 | [838.55, 11803] | [-80.9278, 10878] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | history:sparse | 6387 | 169 | 12 | 0.76765684 | 3663.4 | [335.35, 6879.37] | [-656.393, 5916.77] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | history:established | 19008 | 761 | 12 | 0.75910229 | 18825.56 | [5949.03, 34612.2] | [3052.48, 31258] | FALSIFIED |
| tail_spo_plus | graph:missing-edge | 8086 | 537 | 12 | 0.66250515 | 2947.192 | [-159.3, 6877.16] | [-1504.34, 5328.41] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | graph:saturated | 3358 | 93 | 12 | 0.70254005 | 3333.72 | [-705.25, 7580.93] | [-1197.35, 6865.95] | INSUFFICIENT_EVIDENCE |
| tail_spo_plus | graph:normal | 20393 | 432 | 12 | 0.91302361 | 22020.24 | [8307.26, 38160.2] | [5636.04, 35029.2] | FALSIFIED |
| tail_regret_tree | amount:<25 | 2212 | 134 | 12 | 0.91316816 | 0 | [0, 0] | [-148.814, -55.508] | PASS |
| tail_regret_tree | amount:[25,100) | 16691 | 500 | 12 | 0.76425807 | 0 | [0, 0] | [-1383.79, -1157.23] | PASS |
| tail_regret_tree | amount:[100,500) | 11549 | 377 | 12 | 0.82337134 | 0 | [0, 0] | [-3029.09, -2519.32] | PASS |
| tail_regret_tree | amount:>=500 | 1385 | 51 | 12 | 0.86578059 | 410.6 | [-1450.28, 2546.05] | [-2325.34, 1750.43] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | P_emaildomain:gmail.com | 12460 | 517 | 12 | 0.6475063 | 776.4 | [-529.4, 2583.97] | [-2712.64, 358.158] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | P_emaildomain:yahoo.com | 5618 | 119 | 12 | 0.99407882 | 255 | [99.875, 425] | [-513.062, -315.548] | PASS |
| tail_regret_tree | P_emaildomain:hotmail.com | 2135 | 91 | 12 | 1.2418717 | -15 | [-30, -5] | [-398.682, -200.313] | PASS |
| tail_regret_tree | P_emaildomain:anonymous.com | 1939 | 36 | 12 | 1.6110654 | 45 | [-45, 120] | [-394.425, -122.143] | PASS |
| tail_regret_tree | P_emaildomain:aol.com | 1567 | 50 | 12 | 0.69856196 | -10 | [-55, 45] | [-469.439, -244.762] | PASS |
| tail_regret_tree | P_emaildomain:OTHER | 2934 | 93 | 12 | 0.87197535 | -240.2 | [-810.6, 115.125] | [-1337.64, -297.169] | PASS |
| tail_regret_tree | P_emaildomain:MISSING | 5184 | 156 | 12 | 0.76264588 | -400.6 | [-994.25, 35] | [-1739.86, -615.875] | PASS |
| tail_regret_tree | ProductCD:C | 3000 | 385 | 12 | 0.63759245 | 0 | [0, 0] | [-845.006, -633.151] | PASS |
| tail_regret_tree | ProductCD:H | 848 | 36 | 12 | 0.40757694 | 0 | [0, 0] | [-266.017, -107.876] | FALSIFIED |
| tail_regret_tree | ProductCD:R | 1409 | 46 | 12 | 0.83461261 | 0 | [0, 0] | [-458.676, -257.265] | PASS |
| tail_regret_tree | ProductCD:S | 586 | 43 | 12 | 0.36649535 | 0 | [0, 0] | [-124.419, -24.2463] | FALSIFIED |
| tail_regret_tree | ProductCD:W | 25994 | 552 | 12 | 0.98688774 | 410.6 | [-1450.28, 2546.05] | [-5322.71, -995.296] | PASS |
| tail_regret_tree | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| tail_regret_tree | history:cold-start | 6442 | 132 | 12 | 0.87609999 | 0 | [0, 0] | [-1078.53, -807.889] | PASS |
| tail_regret_tree | history:sparse | 6387 | 169 | 12 | 0.83763207 | 10 | [-770.555, 619.93] | [-1757.63, -367.455] | PASS |
| tail_regret_tree | history:established | 19008 | 761 | 12 | 0.790873 | 400.6 | [-871.2, 2230.8] | [-4109.25, -870.498] | PASS |
| tail_regret_tree | graph:missing-edge | 8086 | 537 | 12 | 0.672375 | -405.6 | [-1009, 35] | [-2476.65, -1302.04] | PASS |
| tail_regret_tree | graph:saturated | 3358 | 93 | 12 | 0.76510519 | 891.2 | [-10, 2553.6] | [-718.488, 1896.29] | INSUFFICIENT_EVIDENCE |
| tail_regret_tree | graph:normal | 20393 | 432 | 12 | 0.98805374 | -75 | [-850.305, 500.125] | [-3809.53, -2342.66] | PASS |
| mondrian_ivap | amount:<25 | 2212 | 134 | 12 | 1.129162 | -20 | [-45, -4.875] | [-175.922, -69.1533] | PASS |
| mondrian_ivap | amount:[25,100) | 16691 | 500 | 12 | 0.94971481 | -723.528 | [-1261.71, -215.63] | [-2532.34, -1494] | PASS |
| mondrian_ivap | amount:[100,500) | 11549 | 377 | 12 | 1.3419039 | -3609.248 | [-7760.71, -171.962] | [-10615, -2865.71] | PASS |
| mondrian_ivap | amount:>=500 | 1385 | 51 | 12 | 1.0778533 | 257.44 | [-929.605, 1511.8] | [-1732.08, 543.208] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:gmail.com | 12460 | 517 | 12 | 0.89466419 | -4624.928 | [-7518.43, -2283.26] | [-9976.38, -4368.46] | PASS |
| mondrian_ivap | P_emaildomain:yahoo.com | 5618 | 119 | 12 | 1.4308571 | 464.88 | [-223.236, 1150.77] | [-884.951, 482.024] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:hotmail.com | 2135 | 91 | 12 | 1.5402405 | 152.408 | [-495.922, 680.562] | [-823.505, 418.82] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:anonymous.com | 1939 | 36 | 12 | 2.3089099 | -581.96 | [-1549.08, 249.874] | [-1894.57, 8.97504] | FALSIFIED |
| mondrian_ivap | P_emaildomain:aol.com | 1567 | 50 | 12 | 1.038709 | -83.8 | [-955.49, 678.2] | [-1372.5, 369.987] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:OTHER | 2934 | 93 | 12 | 1.2161273 | 828.928 | [-219.507, 2133.93] | [-688.696, 1570.34] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | P_emaildomain:MISSING | 5184 | 156 | 12 | 1.0634748 | -250.864 | [-1803.98, 950.4] | [-2562.25, 245.943] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | ProductCD:C | 3000 | 385 | 12 | 0.75610995 | -1525.024 | [-2257.99, -805.702] | [-3045.29, -1477.43] | PASS |
| mondrian_ivap | ProductCD:H | 848 | 36 | 12 | 0.60590597 | -1247 | [-2300.88, -289.95] | [-2564.1, -419.068] | PASS |
| mondrian_ivap | ProductCD:R | 1409 | 46 | 12 | 1.4405011 | -540 | [-1694.33, 645.2] | [-2105.92, 302.884] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | ProductCD:S | 586 | 43 | 12 | 0.50105717 | 90 | [45, 130] | [-28.3075, 74.3062] | INSUFFICIENT_EVIDENCE |
| mondrian_ivap | ProductCD:W | 25994 | 552 | 12 | 1.4244745 | -873.312 | [-5265.95, 2577.97] | [-9274.64, -966.805] | PASS |
| mondrian_ivap | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| mondrian_ivap | history:cold-start | 6442 | 132 | 12 | 1.2301786 | -1443.824 | [-3446.26, 703.188] | [-4437.95, -175.92] | PASS |
| mondrian_ivap | history:sparse | 6387 | 169 | 12 | 1.2549856 | -1143.128 | [-2786.27, 343.536] | [-3918.92, -499.297] | PASS |
| mondrian_ivap | history:established | 19008 | 761 | 12 | 1.0677493 | -1508.384 | [-4956.31, 1494.19] | [-8074.61, -1637.55] | PASS |
| mondrian_ivap | graph:missing-edge | 8086 | 537 | 12 | 0.84221842 | -1721.064 | [-3421.13, -231.455] | [-4946.18, -1536.23] | PASS |
| mondrian_ivap | graph:saturated | 3358 | 93 | 12 | 1.1303149 | -1640.24 | [-3669.54, -311.27] | [-4433.51, -808.807] | PASS |
| mondrian_ivap | graph:normal | 20393 | 432 | 12 | 1.4575065 | -734.032 | [-3445.43, 2474.41] | [-6364.82, -584.717] | PASS |
| graph_2hop_causal_mixup | amount:<25 | 2212 | 134 | 12 | 0.84944241 | -35 | [-55, -15] | [-196.924, -82.2312] | PASS |
| graph_2hop_causal_mixup | amount:[25,100) | 16691 | 500 | 12 | 0.75338923 | -1275.36 | [-2327.16, -294.158] | [-3583.13, -1590.92] | PASS |
| graph_2hop_causal_mixup | amount:[100,500) | 11549 | 377 | 12 | 0.86172122 | -995.114 | [-3291.02, 838.785] | [-6263.39, -1933.8] | PASS |
| graph_2hop_causal_mixup | amount:>=500 | 1385 | 51 | 12 | 0.94997315 | 755.6 | [239.875, 1567.42] | [-487.847, 558.286] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | P_emaildomain:gmail.com | 12460 | 517 | 12 | 0.65419713 | -2005.344 | [-3807.83, -511.024] | [-6161.57, -2558.88] | PASS |
| graph_2hop_causal_mixup | P_emaildomain:yahoo.com | 5618 | 119 | 12 | 0.94638278 | 572.6 | [63.145, 1085.24] | [-598.657, 396.342] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | P_emaildomain:hotmail.com | 2135 | 91 | 12 | 1.2754774 | -59.672 | [-600.836, 293.107] | [-896.536, 73.1476] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | P_emaildomain:anonymous.com | 1939 | 36 | 12 | 1.5307417 | -459.8 | [-979, -26.68] | [-1310.1, -302.349] | PASS |
| graph_2hop_causal_mixup | P_emaildomain:aol.com | 1567 | 50 | 12 | 0.64478457 | -310.2 | [-1035.85, 285.085] | [-1420.38, -6.04375] | PASS |
| graph_2hop_causal_mixup | P_emaildomain:OTHER | 2934 | 93 | 12 | 0.88134253 | 133.672 | [-748.489, 1279.78] | [-1171.81, 751.222] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | P_emaildomain:MISSING | 5184 | 156 | 12 | 0.81806879 | 578.87 | [14.769, 1088.97] | [-712.879, 364.84] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | ProductCD:C | 3000 | 385 | 12 | 0.66647244 | -1679.336 | [-2711, -781.259] | [-3508.93, -1447.13] | PASS |
| graph_2hop_causal_mixup | ProductCD:H | 848 | 36 | 12 | 0.41209495 | 51 | [-382, 444] | [-563.486, 244.654] | FALSIFIED |
| graph_2hop_causal_mixup | ProductCD:R | 1409 | 46 | 12 | 0.76413591 | -898 | [-1778.03, -147.9] | [-2199.04, -444.339] | PASS |
| graph_2hop_causal_mixup | ProductCD:S | 586 | 43 | 12 | 0.38966445 | -13 | [-134, 60] | [-256.581, 23.5525] | FALSIFIED |
| graph_2hop_causal_mixup | ProductCD:W | 25994 | 552 | 12 | 0.97917445 | 989.462 | [-628.313, 2508.16] | [-4492.7, -960.901] | PASS |
| graph_2hop_causal_mixup | ProductCD:UNKNOWN | 0 | 0 | 0 | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | NO_EVIDENCE | EMPTY |
| graph_2hop_causal_mixup | history:cold-start | 6442 | 132 | 12 | 0.88797102 | -317.16 | [-1479.3, 811.125] | [-2491.07, -51.0163] | PASS |
| graph_2hop_causal_mixup | history:sparse | 6387 | 169 | 12 | 0.87232371 | 213.712 | [-1196.66, 1252.58] | [-2287.07, 348.706] | INSUFFICIENT_EVIDENCE |
| graph_2hop_causal_mixup | history:established | 19008 | 761 | 12 | 0.78738837 | -1446.426 | [-3162.77, 182.77] | [-6263.8, -2918.47] | PASS |
| graph_2hop_causal_mixup | graph:missing-edge | 8086 | 537 | 12 | 0.71011498 | -1105.466 | [-2127.45, -102.714] | [-3597.91, -1509.12] | PASS |
| graph_2hop_causal_mixup | graph:saturated | 3358 | 93 | 12 | 0.80759014 | -495.28 | [-1534.05, 376.22] | [-2232.58, -176.557] | PASS |
| graph_2hop_causal_mixup | graph:normal | 20393 | 432 | 12 | 0.9430551 | 50.872 | [-2238.12, 2100.62] | [-5067.87, -971.04] | PASS |

</details>

## Provenance and limits

- ml/data/processed/v20/development.parquet SHA-256: d67f174868b0227af417560cd20ea58373a1d5696f9d23025f8f30095b4ccd9c
- ml/configs/dfl_causal_graph.yaml SHA-256: 37a945c7d4094e46c80a7787c9e9f0f1a77329a9b4e88c4055bd4945794f5e32
- Reproduce with `uv run --frozen --all-groups python -m ml.src.dfl_causal_study --markdown`.
- ML Test Score: {'Model 2': 0.0, 'Model 4': 0.5, 'Model 6': 1.0, 'Overall': 3.0, 'NOT_VERIFIED': 5}. All five production observations remain NOT_VERIFIED.
- torch_imported = false. No holdout or raw CSV input. No online latency, device coverage or production uplift claim.
