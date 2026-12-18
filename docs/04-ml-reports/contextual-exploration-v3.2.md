# Contextual exploration and retraining v3.2

**L2_TEST_PROOF (Offline Contextual Simulation)**

Full offline profile. No serving, promotion or Holdout evaluation.

## Design and decision criteria

Seed 42. Base days [0, 42), three-day embargo, IVAP validation [45, 59), 30-day maturity. Forward windows [92, 106), [106, 120), [120, 134). The separate canary spans [137, 149). All intervals are half-open.

Two-sided 95% percentile intervals use 1000 paired resamples of whole calendar days with replacement. Dollar differences are totals over the original number of days. Intervals condition on fixed fits, ignore between-day dependence and do not adjust for multiple contrasts. A primary USD contrast passes below zero, fails above zero and remains inconclusive when its interval includes zero.

| Study | Criterion | Verdict |
|---|---|---|
| H6 | More information and lower variance at equal budgets, with at least 312 eligible development events | INSUFFICIENT_EVIDENCE |
| H7 | No breaches or double debits, full service and a smaller peak | PASS |
| H8 | Lower development loss for ES-DFM than naive | INSUFFICIENT_EVIDENCE |
| H9 | Lower POEM loss than IPS and lower generation 2 accumulation loss on both canaries | INSUFFICIENT_EVIDENCE |
| H10 | Lower contraction MAE than both baselines at each positive beta and empirical FDR at most 5% for independent BH and all BY scenarios | PASS |

H9 requires all three primary contrasts. Any contrary interval falsifies the joint claim. The H10 criterion applies only to the simulated scenarios.

## H6 · Contextual assignment

A synthetic $50 cohort uses the active cost boundary. Yield is the share of reviews within 0.05 probability above that boundary. Variance is the predictable Horvitz–Thompson mean variance on the common supported prefix. ESS uses inverse observation probabilities.

| Policy | reviews | cents | yield | ess | variance | common |
|---|---|---|---|---|---|---|
| static | 60 | 300000 | 0.033333333 | 60 | 0.0001917841 | 2053 |
| contextual | 60 | 300000 | 0.066666667 | 55.125161 | 0.00014810993 | 2053 |

| Panel | events | eligible | status |
|---|---|---|---|
| development | 133500 | 0 | NO_EVIDENCE |

Eligible events are model BLOCK decisions at or below $150. Structural zeros prevent extrapolation. Eligibility alone cannot establish observed benefit.

## H7 · Defensive review capacity

20,000 offers and one retry per offer. Both arms use 3% assignment. A tumbling hour allows 60 reviews, 300,000 cents and two reviews per card. The queue serves ten per tick. Breaches count checks over a limit, including repeated checks after an uncapped excess.

| Policy | count | cents | entity_max | peak | drain_ticks | final | served | duplicates | breaches |
|---|---|---|---|---|---|---|---|---|---|
| static | 601 | 4355676 | 22 | 401 | 41 | 0 | 601 | 0 | 18714 |
| capped | 38 | 299957 | 2 | 18 | 0 | 0 | 38 | 0 | 0 |

## H8 · Delayed feedback

All five trees use class_weight=None. Synthetic follow-up freezes at 7–14 days until maturity. Development outcomes are real, while delays and standard alerts are simulated on both panels. Dual feedback uses equal mixing and no raw IPS on standard reviews. AP is average precision, ECE uses 15 bins, CP and NCP are daily means at 100 cards. USD uses realized v1.1 costs at zero queue penalty. Differences are relative to naive.

### synthetic · 16913 forward events

| Learner | ap | ece | brier | cp | ncp | usd | delta | 95% CI (USD) |
|---|---|---|---|---|---|---|---|---|
| naive | 0.32049622 | 0.018494397 | 0.10519331 | 0.29857143 | 0.55488364 | 91432.268 | 0 | [0, 0] |
| fnw | 0.32172473 | 0.016986955 | 0.10502427 | 0.29857143 | 0.55488364 | 91393.378 | -38.89 | [-247.1435, 190.1769] |
| fnc | 0.3216405 | 0.017779886 | 0.10500584 | 0.30309524 | 0.56217896 | 92225.918 | 793.65 | [-536.8705, 2365.386] |
| es_dfm | 0.32330509 | 0.016454531 | 0.10490335 | 0.30119048 | 0.55963975 | 91054.066 | -378.202 | [-821.5809, 39.2784] |
| dual_classifier | 0.32088741 | 0.033635756 | 0.106404 | 0.30238095 | 0.56292504 | 93225.08 | 1792.812 | [-610.5333, 4183.541] |

### development · 133500 forward events

| Learner | ap | ece | brier | cp | ncp | usd | delta | 95% CI (USD) |
|---|---|---|---|---|---|---|---|---|
| naive | 0.1433333 | 0.0061139101 | 0.034692649 | 0.2347619 | 0.32767042 | 445445.31 | 0 | [0, 0] |
| fnw | 0.14695165 | 0.0062063295 | 0.034661802 | 0.2347619 | 0.32767042 | 445217.27 | -228.04 | [-541.1986, 93.439] |
| fnc | 0.14636664 | 0.0064058265 | 0.034708903 | 0.23880952 | 0.33276358 | 448264.52 | 2819.208 | [979.5588, 4912.947] |
| es_dfm | 0.14728117 | 0.005985965 | 0.034654921 | 0.2347619 | 0.32767042 | 445196.61 | -248.7 | [-613.3736, 90.35475] |
| dual_classifier | 0.14919768 | 0.002269953 | 0.034662751 | 0.24285714 | 0.33785939 | 446086.6 | 641.292 | [-4597.664, 5861.475] |

ES-DFM minus naive = -248.70 USD, 95% CI [-613.3736, 90.35475]. The interval includes zero. The difference is not distinguishable from zero.

## H9 · Logged policy learning

Synthetic binary APPROVE/REVIEW experiment with 8400 training and 8400 independent evaluation events in 42 equal blocks. The logging policy exposes action costs but only reviews supply classifier labels. No development BLOCK inference is implied.

Signed loss = (USD − 100) / 100. The logistic optimizer uses L-BFGS-B with coefficient bounds of ±6 and a cap derived from training propensities. All arms include signal times scaled amount. The plugin_mar logistic classifier learns from review labels missing at random conditional on X. The objective adds lambda times the sample standard error of weighted losses. Lambda is 2 for POEM and 0 for IPS. Logging-policy CRM = -0.93512847. Realized costs use shared random draws. Pooled NCP@100 ranks by review probability. The reported contrast subtracts IPS.

| Policy | USD | NCP@100 | ESS | Delta | 95% CI |
|---|---|---|---|---|---|
| plugin_mar | 35314.905 | 0.84 | 5767.7583 | -581.54823 | [-1332.805, 153.5379] |
| ips | 35896.453 | 0.83 | 5416.517 | 0 | [0, 0] |
| poem | 35589.502 | 0.83 | 5468.9167 | -306.95146 | [-504.2866, -82.13864] |

The plugin_mar arm has the lowest realized cost. POEM versus IPS receives PASS on the paired USD criterion.

Evaluation uses the target probability of the logged action divided by its logging propensity. M is p90/p10 of supported logging propensities on each split. Only weights above M change. IPS and SNIPS are USD per event. Any unsupported cell withholds the full estimate.

| Policy | M | Above M | Zero | Unsupported | ips | snips | ess | Capped ips | Capped snips | Capped ess |
|---|---|---|---|---|---|---|---|---|---|---|
| plugin_mar | 3.0661921 | 24 | 0.0011904762 | 0 | 4.1955545 | 4.2124891 | 5767.7583 | 4.1937259 | 4.2121998 | 5772.7589 |
| ips | 3.0661921 | 0 | 0 | 0 | 4.2333009 | 4.258299 | 5416.517 | 4.2333009 | 4.258299 | 5416.517 |
| poem | 3.0661921 | 0 | 0 | 0 | 4.2088882 | 4.2360414 | 5468.9167 | 4.2088882 | 4.2360414 | 5468.9167 |

### Rare-tail canary

Train-only cutoffs select amounts at or above p95 and 24-hour card velocity at or below p25. Each expanding fit retains resolved labels and audits their first admission. Replacement starts from the base tree and keeps only the latest 14 days, with verified alerts and Bernoulli pseudo-labels from its previous tree elsewhere. Pseudo-labels never enter the evidence ledger. Recall counts REVIEW or BLOCK among positives. Policy v1.1 lowers the review threshold as exposure rises. At or above p95 all observed positives clear it here, saturating recall at one. High-risk recall requires a score of at least 0.10. All three generations score the same frozen canary. Differences subtract replacement from accumulation. AP and recall omit draws with no positives.

#### synthetic · 150 events, 15 positives

| Generation | History | Rows | recall | high_risk_recall | ap | ece | usd |
|---|---|---|---|---|---|---|---|
| 0 | accumulation | 25177 | 1 | 0.8 | 0.17917242 | 0.021496333 | 1915.23 |
| 0 | replacement | 5638 | 1 | 0.53333333 | 0.17979059 | 0.04794166 | 1841.804 |
| 1 | accumulation | 30898 | 1 | 0.73333333 | 0.22846851 | 0.031167109 | 1625.774 |
| 1 | replacement | 5637 | 1 | 0.6 | 0.12986569 | 0.057850149 | 2081.618 |
| 2 | accumulation | 36453 | 1 | 0.66666667 | 0.2181236 | 0.02848598 | 1748.032 |
| 2 | replacement | 5638 | 1 | 0.86666667 | 0.1512963 | 0.081552118 | 2035.1 |

| Generation | recall 95% CI | high_risk_recall 95% CI | ap 95% CI | ece 95% CI | usd 95% CI | Valid AP draws |
|---|---|---|---|---|---|---|
| 0 | [0, 0] | [0.06240809, 0.5557292] | [-0.1432805, 0.06163588] | [-0.04609662, 0.01586912] | [-158.2471, 375.8458] | 1000 |
| 1 | [0, 0] | [-0.1764706, 0.4545455] | [0.009281127, 0.2467101] | [-0.05974009, 0.03180378] | [-911.2697, 15.4926] | 1000 |
| 2 | [0, 0] | [-0.4545455, 0] | [-0.03004231, 0.2242941] | [-0.07311764, 0.00996755] | [-850.7, 247.6419] | 1000 |

Generation 2 accumulation minus replacement = -287.07 USD (INSUFFICIENT_EVIDENCE). This comparison changes both history size and label quality. It cannot isolate the effect of pseudo-labels.

#### development · 960 events, 40 positives

| Generation | History | Rows | recall | high_risk_recall | ap | ece | usd |
|---|---|---|---|---|---|---|---|
| 0 | accumulation | 243148 | 1 | 0.125 | 0.14491426 | 0.0061841587 | 11322.124 |
| 0 | replacement | 41075 | 1 | 0 | 0.093138298 | 0.01242092 | 11344.124 |
| 1 | accumulation | 289856 | 1 | 0.125 | 0.11407805 | 0.009626592 | 11990.714 |
| 1 | replacement | 49063 | 1 | 0.075 | 0.11394516 | 0.0054486065 | 11342.124 |
| 2 | accumulation | 331394 | 1 | 0.2 | 0.11404762 | 0.0054577306 | 11342.124 |
| 2 | replacement | 42748 | 1 | 0.2 | 0.097333333 | 0.0047971985 | 11724.124 |

| Generation | recall 95% CI | high_risk_recall 95% CI | ap 95% CI | ece 95% CI | usd 95% CI | Valid AP draws |
|---|---|---|---|---|---|---|
| 0 | [0, 0] | [0.02272727, 0.2631579] | [0.002051983, 0.1240562] | [-0.006833985, 0.00992362] | [-424.1, 340] | 1000 |
| 1 | [0, 0] | [0, 0.1290323] | [-0.01087117, 0.02652668] | [-0.00195117, 0.008010105] | [-240, 2265.77] | 1000 |
| 2 | [0, 0] | [0, 0] | [-0.006880153, 0.06411028] | [-0.001199089, 0.001917854] | [-659.125, -139] | 1000 |

Generation 2 accumulation minus replacement = -382.00 USD (PASS). This comparison changes both history size and label quality. It cannot isolate the effect of pseudo-labels.

## H10 · Selective labels and sequential monitoring

Random assignment creates high and low acceptance investigators. X contains two observables. The private Z affects both selection and outcomes. A separate pilot trains X-only predictors. At five equally spaced acceptance rates between the arms, contraction keeps the lowest-risk observed acceptances of the high arm. Failures are divided by all high-arm cases. The oracle instead ranks all high-arm cases by X and uses complete outcomes. This difference in eligible sets can itself bias contraction. The last three columns are MAE against that oracle curve. Blind DR estimates acceptance and outcomes without Z.

### Primary deterministic thresholds

Investigators accept when risk + beta times Z falls below 2.4 or -0.6. Only this curve determines the MAE verdict.

| beta | high | low | contraction | imputation | blind_dr |
|---|---|---|---|---|---|
| 0 | 0.9892224 | 0.28862192 | 0 | 3.9144097e-06 | 1.0330907e-05 |
| 0.5 | 0.97874698 | 0.30540111 | 0.00022159549 | 0.00038710847 | 0.00039532654 |
| 1 | 0.94943594 | 0.34590945 | 0.0023368251 | 0.0036950607 | 0.0035139466 |
| 2 | 0.85747381 | 0.39952343 | 0.026430298 | 0.034141244 | 0.030559654 |

Contraction has lower MAE than both baselines at all positive beta values.

### Stochastic sensitivity

Logistic draws can remove low-risk cases even at zero confounding. X, Z and outcomes remain fixed per beta.

| beta | high | low | contraction | imputation | blind_dr |
|---|---|---|---|---|---|
| 0 | 0.88769138 | 0.38046068 | 0.0076349718 | 0.00057492621 | 0.00055315728 |
| 0.5 | 0.87681305 | 0.38383638 | 0.0051168413 | 0.0028987205 | 0.002749473 |
| 1 | 0.85807816 | 0.39565131 | 0.0035052377 | 0.0089104043 | 0.0081225282 |
| 2 | 0.80237712 | 0.41908261 | 0.025705077 | 0.038091117 | 0.034433502 |

### Sequential monitoring

Each scenario uses 1000 independent repetitions of six fixed mSPRT comparisons over 100 looks. Raw APPROVE versus BLOCK at $25 has zero mean savings at 50% fraud. Mixed families have four nulls and two alternatives at 70%. Correlated families share a uniform transaction draw across hypotheses. Exploration overrides never enter the test.

Each running p-value is the reciprocal of the maximum mixture likelihood ratio so far, capped at one. BH and BY adjust the running minima at 5%. The table gives mean false discovery proportions at the final look and at each method's first rejection by look 100 (zero if none). Both looks enter the FDR criterion. Counts are final rejections. BH is descriptive under dependence. BY uses the harmonic correction. Finite simulations cannot certify FDR control.

| Family | BH | BY | BH_early | BY_early | bh_count | by_count |
|---|---|---|---|---|---|---|
| global_null | 0.01 | 0.001 | 0.01 | 0.001 | 10 | 1 |
| mixed | 0.0063333333 | 0.0023333333 | 0.0046666667 | 0.0015 | 1622 | 1455 |
| correlated | 0.0093333333 | 0.004 | 0.004 | 0.0013333333 | 1684 | 1462 |

## Provenance and limits

- `ml/data/processed/v20/development.parquet` SHA-256 `d67f174868b0227af417560cd20ea58373a1d5696f9d23025f8f30095b4ccd9c`
- `ml/configs/contextual_study.yaml` SHA-256 `675bb871f8a1f548e6e010eb80000333760b200e4024fa6e224a172e1f18771e`

| Model 2 | Model 4 | Overall | production_observation_gap | status |
|---|---|---|---|---|
| 0 | 0.5 | 3 | 5 | NOT_VERIFIED |

All five production gaps remain NOT_VERIFIED. They cover mature chargebacks, 312 audited explorations, long-run cost and workload, distributional impact and continuous operational monitoring.

Reproduce with `uv run --frozen --all-groups python -m ml.src.contextual_study --markdown`. Omit the flag for JSON only.

Method references include [CRM](https://arxiv.org/abs/1502.02362), [contraction](https://dl.acm.org/doi/10.1145/3097983.3098066) and [always-valid inference](https://arxiv.org/abs/1512.04922).
