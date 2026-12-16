# Fraud scoring model card

## v2.2.1 · PR-15 serving status

The application release reached **GO_FINAL_LOCK · 0 P0**. Model selection remains **`HOLD_MODEL_PROMOTION`**. The [authorization hotfix](../../CHANGELOG.md) preserved all 11 runtime artifacts. The [release checks](../03-performance/latency-benchmark-report.md) recorded 172/172 passing tests and a 382,362,299-byte backend. All comparative results below retain their original evaluation versions.

## v2.2.0 · WAVE_12 / PR-14 · `HOLD_MODEL_PROMOTION`

Keep **v1.2.0 DualONNX-1D (60/40)** active. The v2.2.0 candidate passed 7/7 checks but cost USD 7,948.196 more than the incumbent under policy v1.1. It runs in shadow on the same 16-column snapshot. [ADR-007](../02-architecture/adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) describes the verified 12-column projection and [release manifest](../../backend/app/ml/release.json).

### Forward selection before Holdout

The [evaluation pipeline](../../ml/src/evaluate_v2_2.py) used 16 contracted inputs. Each expanding fold trained unweighted LightGBM, XGBoost and a fresh TabResNet-MLP. The neural runs used an isolated Python 3.12 environment on RTX 4070 CUDA device 0. Each adjacent split leaves at least 259,200 seconds between periods. The archived v2.0 neural model only entered a separate 40,380-row late-Validation comparison after selection. Reusing a network trained through the earlier folds would invalidate their scores.

| Fold | Train rows | Calibration rows | Evaluation rows | Last Train / first calibration second | Last calibration / first evaluation second | Selected loss USD |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| F1 | 323511 | 31053 | 39531 | 8016087 / 8275288 | 9130260 / 9389501 | 132,843.590 |
| F2 | 367066 | 29178 | 39531 | 9130260 / 9389501 | 10208809 / 10468027 | 110,137.330 |
| F3 | 404722 | 31338 | 39532 | 10208809 / 10468027 | 11374446 / 11633653 | 107,674.628 |

The grid compared four LightGBM shares (0.4, 0.5, 0.6, 0.7) within the tree blend, with either 0% or 20% neural weight and either 1D or Smooth calibration. Among 16 choices, TriONNX 40/40/20 Smooth minimized mean loss plus 0.5 times the population standard deviation. Mean USD 116,885.183 and SD 11,328.998 gave 122,549.682. DualONNX 60/40 Smooth scored 122,679.802. The margin is small relative to variation across three folds.

Final fitting used 403,214 Train and 80,760 Validation rows. For raw probability blend `p` and amount `A` in USD, the shared L2 logistic fit uses `alpha=1.0`. Its saved Validation center keeps the serving computation scalar and continuous at USD 500.

```text
s = logit(clip(p, 1e-6, 1 - 1e-6))
x = log1p(min(A, 5000)) - 4.3771518176622815
logit(p_cal) = 0.5030385881 + 1.1426106903 * s + 0.0684410817 * x
```

The Validation selection SHA-256 was `ad650f95dea55cbebe7d291c27ccde8a72f5390eb1b760451ed418854133e7bd` before the only v2.2 Holdout pass. The score receipt binds this digest. The cached prediction archive SHA-256 is `cacd7999d4a084c117c1cec4f2e3f9e0f909a7db1f3c3be1f3886cf53cb76b7a`. The replay and cost decomposition below use those saved predictions.

### IEEE-CIS · 88,581 chronological pairs

Costs use observed labels, policy v1.1 and zero queue penalty. CP@100 measures card precision. A/R/B denote APPROVE, REVIEW and BLOCK. Bias is predicted fraud mass divided by observed fraud count for transactions of at least USD 500. The last column gives isolated p95 milliseconds for inference and attribution. v1.2 and v2.2 timings use this release's Validation harness. v2.0 and v2.1 retain the earlier export measurements.

| Version | PR-AUC | CP@100 | Loss USD | Δ vs v1.2 | Bias ≥ 500 | A / R / B % | ECE | Brier | ONNX / attribution |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| v1.2.0 | 0.201642 | 76% | 242,039.768 | 0.000 | 0.795506 | 80.490 / 18.801 / 0.709 | 0.004580 | 0.030527 | 0.546250 / 2.557625 |
| v2.0.0 | 0.207288 | 79% | 243,470.814 | +1,431.046 | 0.805398 | 80.667 / 18.540 / 0.792 | 0.005095 | 0.030647 | 0.390895 / 0.381025 |
| v2.1.0 | 0.195022 | 74% | 245,574.894 | +3,535.126 | 1.119126 | 81.836 / 17.287 / 0.877 | 0.003522 | 0.030667 | 0.044900 / 0.374050 |
| v2.2.0 | 0.196999 | 77% | 249,987.964 | +7,948.196 | 0.970533 | 80.364 / 18.545 / 1.092 | 0.004948 | 0.031032 | 0.739255 / 2.232530 |

All seven checks passed for PR-AUC, comparison to Logistic, comparison to always approving, action limits, ONNX, policy parity and slice guardrails. Promotion also requires loss strictly below USD 242,039.768. A paired 1,000-resample bootstrap gave a 95% PR-AUC interval of [0.183163, 0.210505] for TriONNX and [0.102249, 0.126024] for its difference versus Logistic. This does not establish superiority to the incumbent.

**Separate mSPRT.** For 88,581 pairs the mean saving was −0.089728 USD per transaction, log Λ = −6.527704, pₙ = 1.000000 and lower bound = −0.372419 USD. The verdict was `KEEP_CHAMPION`. The release rule uses the seven checks and absolute loss independently of this retrospective diagnostic.

### Why the improved bias ratio did not lower loss

In the USD 500+ group, 218 of 3,750 transactions were fraudulent (5.8133%). The mean forecast rose from 4.6245% to 5.6420%, taking bias from 0.7955 to 0.9705. A correct total can still put risk on the wrong transactions. Global PR-AUC fell from 0.201642 to 0.196999 even though CP@100 rose one point. The policy also depends on amount and the action boundaries. The change in ranking is consistent with higher loss, but aggregate metrics alone cannot establish its cause.

| Decision | Count v1.2 → v2.2 | Fraud count v1.2 → v2.2 | Loss v1.2 → v2.2 (USD) | Δ USD |
| --- | ---: | ---: | ---: | ---: |
| APPROVE | 71,299 → 71,187 | 1,609 → 1,682 | 91,299.280 → 97,446.490 | +6,147.210 |
| REVIEW | 16,654 → 16,427 | 1,297 → 1,110 | 139,465.488 → 135,641.474 | −3,824.014 |
| BLOCK | 628 → 967 | 177 → 291 | 11,275.000 → 16,900.000 | +5,625.000 |

The additional 73 approved frauds and 225 extra legitimate blocks outweighed review savings. By amount the same USD 7,948.196 splits into −126.318 below 25, +36.454 in [25, 100), +6,182.260 in [100, 500) and +1,855.800 at 500 and above. The largest increase occurred **below** the high-amount slice.

### Stability by elapsed-time window

Bias and ECE pairs show v1.2 then v2.2. The alert uses the active model's high-amount interval [0.85, 1.15].

| Window | Rows | v1.2 loss USD | v2.2 loss USD | Δ USD | Bias ≥ 500 | ECE | Alert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| W1 | 23,725 | 60,466.734 | 61,548.270 | +1,081.536 | 1.133759 / 1.314027 | 0.007255 / 0.006131 | No |
| W2 | 22,358 | 55,162.924 | 56,734.660 | +1,571.736 | 0.889836 / 1.045283 | 0.009229 / 0.008538 | No |
| W3 | 22,604 | 60,056.846 | 65,289.952 | +5,233.106 | 0.815292 / 1.013813 | 0.005408 / 0.011868 | Yes |
| W4 | 19,894 | 66,353.264 | 66,415.082 | +61.818 | 0.571226 / 0.739080 | 0.006503 / 0.009478 | Yes |

TriONNX lost in all four intervals. W3 accounts for USD 5,233.106 of the excess. W4 was close despite underprediction in both models. The [drift report](drift-report.md) separates future-window recalibration from candidate selection.

### Export and explanation scope

Validation maximum absolute native-to-ONNX errors were 3.387e-7 (LightGBM), 8.941e-8 (XGBoost), 7.147e-7 (TabResNet) and 2.514e-7 after calibration. Scalar calibration p95 was 0.004505 ms over 1,000 calls. The projected v1.2 inputs matched exactly and the historical native-to-runtime score difference was at most 1.376e-6. The 12-feature model reproduced USD 242,039.768.

The 16-feature composite uses exact interventional TreeSHAP for the two trees. The neural term averages two opposite feature insertion orders from the background. Both the tree and composite implementation errors against their respective references were 0.0. The neural approximation does not enumerate all Shapley permutations. Contributions are raw model diagnostics, with no claim of exact additivity through nonlinear calibration.

### Adaptive Holdout Reuse Disclosure

Successive releases examined the same chronological Holdout. Earlier outcomes influenced the choice of future experiments. The one-pass receipt prevents repeat scoring within this release, while cross-release adaptation can still bias comparisons and intervals. Loss is simulated on observed labels. Production savings, delayed-label behavior and the relative ranking require a new forward cohort with mature labels.

---

## Historical model card · WAVE_11 / PR-13

## v2.1.0 · `HOLD_MODEL_PROMOTION`

Keep DualONNX-1D v1.2.0 and its matching schema in production. The selected LightGBM increased IEEE-CIS loss by USD 3,535.126 despite passing all seven component checks. The 16-column v2.0 evaluation bundle remains in place. No deployment switch or drift reference replacement occurred.

### Validation selection

The [training program](../../ml/src/evaluate_v2_1.py) fit 12 CPU trees on 403,214 rows. Training weights are 1 + γ log1p(min(amount, 5000)), divided by the training mean. Both tree families keep the existing class imbalance adjustment. Each γ uses the same chronological split. The 80,760 Validation examples have unit weight. Fit on the first 32,231 eligible rows through second 11,328,233 and compare on the last 40,380 starting at second 11,587,434, after the embargo. Holdout starts at second 13,151,880.

Blend LightGBM with XGBoost using LightGBM fractions 0.5, 0.6, 0.7, 0.8 and 1.0. Compare pooled isotonic, inductive Venn-ABERS and two amount slices. The optional neural branch was excluded. The isotonic curve limits slopes to 10 and corrects its intercept to preserve prevalence. The two slices split at USD 500. Their common local fraction is n / (n + 500), where n is the smaller slice count. Venn-ABERS tunes the escalation width on Validation. Select feasible candidates by realized loss, then distance from unit high-amount bias and PR-AUC. Refit calibration on Validation only.

| γ | Best family | LGB weight | Calibration | δ | Loss USD | Bias ≥ 500 | REVIEW % |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | DualONNX | 0.8 | unweighted_venn_abers | 0.0 | 110,905.526 | 0.734366 | 17.095 |
| 0.25 | LightGBM | 1.0 | unweighted_venn_abers | 0.0 | 111,692.342 | 0.742716 | 17.023 |
| 0.5 | DualONNX | 0.7 | unweighted_2slice | — | 111,640.804 | 1.080192 | 15.867 |
| 0.75 | DualONNX | 0.5 | unweighted_venn_abers | 0.0 | 110,922.352 | 0.716494 | 16.875 |
| 1 | DualONNX | 0.8 | unweighted_venn_abers | 1.0 | 111,047.630 | 0.716324 | 16.818 |
| 1.5 | LightGBM | 1.0 | unweighted_2slice | — | 109,788.636 | 1.102042 | 16.194 |

Across 90 candidates the winner used γ = 1.5 and unweighted two-slice calibration. Full Validation mean 0.034695394 matched prevalence 0.034695394. Seal SHA-256 `7e3d85a3f5aa1d658bf15becf14254b78c8cf920fc6d76573e1a6ccc73b9f23c` preceded the single score pass. These rows appeared in earlier releases. Independent forward data are still needed.

### IEEE-CIS Holdout · 88,581 paired transactions

Use policy v1.1 at λ = 0. Intervals are 95% paired bootstrap estimates over 1,000 row resamples. CP@100 ranks card proxies. Logistic ranking uses raw scores. Monetary comparisons use the same label-conditional costs. Positive deltas indicate higher losses.

| Model | PR-AUC [95% CI] | CP@100 | Loss USD | Δ vs v1.2 | A / R / B % | ECE | Brier |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Always-Approve | 0.034804 [0.033517, 0.035978] | 7% | 469,609.220 | +227,569.452 | 100.000 / 0.000 / 0.000 | 0.034804 | 0.034804 |
| Logistic | 0.082349 [0.078323, 0.086597] | 36% | 279,862.016 | +37,822.248 | 81.014 / 18.049 / 0.937 | 0.005890 | 0.032873 |
| v1.2 | 0.201642 [0.188655, 0.216031] | 76% | 242,039.768 | +0.000 | 80.490 / 18.801 / 0.709 | 0.004580 | 0.030527 |
| v2.0 | 0.207288 [0.192396, 0.222052] | 79% | 243,470.814 | +1,431.046 | 80.667 / 18.540 / 0.792 | 0.005095 | 0.030647 |
| v2.1 | 0.195022 [0.181847, 0.209161] | 74% | 245,574.894 | +3,535.126 | 81.836 / 17.287 / 0.877 | 0.003522 | 0.030667 |

| Bias ratio / loss USD | < 25 | [25, 100) | [100, 500) | ≥ 500 |
| --- | ---: | ---: | ---: | ---: |
| Always-Approve | 0.000000 / 8,014.900 | 0.000000 / 69,836.270 | 0.000000 / 194,906.720 | 0.000000 / 196,851.330 |
| Logistic | 0.979432 / 8,014.900 | 1.083550 / 65,049.910 | 1.184962 / 140,992.536 | 1.208925 / 65,804.670 |
| v1.2 | 0.986944 / 7,682.692 | 1.054435 / 58,341.422 | 1.294664 / 124,736.000 | 0.795506 / 51,279.654 |
| v2.0 | 1.004136 / 7,560.300 | 1.048603 / 58,729.062 | 1.336959 / 124,931.786 | 0.805398 / 52,249.666 |
| v2.1 | 0.894698 / 7,663.284 | 0.989389 / 58,860.958 | 1.225289 / 127,002.198 | 1.119126 / 52,048.454 |

Above or at USD 500, the bias ratio crossed 1 and the absolute calibration gap narrowed. Loss still rose by USD 768.800 in this band. The 95% CI for PR-AUC gain over Logistic was [0.101539, 0.124180]. The gate requires all seven checks and strictly lower loss than USD 242,039.768. Paired mSPRT is reported separately. With savings defined as v1.2 less v2.1, mean savings were −0.039908 USD per transaction, p = 1.0, lower bound −0.308507 USD and verdict `KEEP_CHAMPION`.

Validation export on 80,760 rows produced maximum absolute errors of 2.9784e-7 for LightGBM, 8.9407e-8 for XGBoost and 1.8064e-6 after calibration. On 1,000 individual calls inference p95 was 0.0449 ms and scalar calibration p95 was 0.0019 ms. TreeSHAP parity on 100 examples was exact with p95 0.37405 ms and LightGBM weight 1. The [service benchmarks](../03-performance/latency-benchmark-report.md) use the retained v2.0 evaluation model.

## Historical WAVE_10 / PR-12

## v2.0.0 · `HOLD_MODEL_PROMOTION`

On IEEE-CIS, LightGBM-1D improved card precision and high-dollar calibration but increased realized v1.1 loss by USD 1,431.046 against DualONNX-1D. All seven component checks passed. The loss comparison and sequential evidence prevent promotion. Use the isolated v2 bundle for evaluation. The v1.2.0 Champion remains the deployment recommendation.

## Selection and calibration

Selection SHA-256 `4594caf4e2658d9025a82458560e58beca65ea6d3ec92f695217be4428c604e2` was written before the single scoring pass. The lock binds the selected configurations, policy, schema, encoders, tree weights, development Parquet, ONNX files and GPU evidence. No resampling or re-ranking of candidates on Holdout. These cohorts have appeared in earlier releases. This comparison needs independent forward validation.

IEEE-CIS uses 16 columns. Card and device counts, device fanout and the four new graph counts received +1 in the constrained arms. All other signs were zero. Late Validation loss increased from 111,384.068 to 113,004.616 USD for LightGBM and from 113,520.970 to 114,330.312 USD for XGBoost. Both unrestricted fits continued. ULB has 29 tree inputs and a separate 12-column neural view. PCA directions remain unconstrained. Limiting ULB LightGBM leaf updates to 3 before shrinkage prevented float32 cancellation in extreme leaves.

IVAP pools adjacent violators on either side of a hypothetical observation, using distinct tie conventions for each hypothetical label. The lookup retains float64 thresholds and levels. ULB uses a fixed three-decimal input grid to bound its serialized size. Candidate selection minimizes loss subject to the upper REVIEW and BLOCK limits, breaking ties by distance from unit high-dollar bias and then PR-AUC. Fit calibration on early Validation, compare on late Validation after an embargo, and refit the selected mapping on Validation. The same development period informs neural early stopping and calibration. Temporal drift and model selection limit exchangeability assumptions. See [Vovk and Petej](https://arxiv.org/abs/1211.0025).

### ieee-cis

Train 403,214 rows, Validation 80,760. Early end 11,328,233 s, late start 11,587,434 s, late end 12,892,631 s, Holdout start 13,151,880 s. NVIDIA GeForce RTX 4070 Laptop GPU on cuda:0 trained 28 epochs in 9.811 s. Opset 17 graph 146,317 bytes. Maximum absolute logit error 2.62e-06 over 1,000 rows.

| Validation finalist | LGB / XGB / NN | Loss USD | Bias ≥ 500 | REVIEW % | δ | High-dollar loss before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM-1D | 100 / 0 / 0 | 110,848.830 | 0.805936 | 17.499 | — | 19,476.900 → 19,476.900 |
| DualONNX-Venn-Abers | 80 / 20 / 0 | 110,905.526 | 0.734366 | 17.095 | 0.0 | 20,466.100 → 19,802.700 |
| DualONNX-1D | 90 / 10 / 0 | 111,108.446 | 0.806697 | 17.585 | — | 19,556.900 → 19,556.900 |
| LightGBM-Venn-Abers | 100 / 0 / 0 | 111,386.926 | 0.743360 | 17.093 | 0.0 | 19,827.900 → 19,638.700 |
| TriONNX-Venn-Abers | 60 / 20 / 20 | 111,493.130 | 0.742981 | 16.885 | 1.0 | 19,967.100 → 19,967.100 |
| TriONNX-1D | 60 / 20 / 20 | 112,162.590 | 0.820759 | 17.429 | — | 20,108.100 → 20,108.100 |

Locked **LightGBM-1D**. Holdout contains 3,083 positives in 88,581 rows. Both winners use 1D estimates. Intervals are diagnostic and the escalation count is 0. The point prediction can lie outside the separate IVAP interval. The v1.2 comparator is DualONNX-1D on IEEE-CIS and the retained rc1 research reference on ULB. Rank Logistic and ULB rc1 by raw score for continuity. Top 100 uses card proxies on IEEE-CIS and transactions on ULB. PR-AUC confidence intervals use 1,000 paired row bootstrap resamples.

| Holdout | PR-AUC [95% CI] | Top 100 | Loss USD | A / R / B % | ECE | Brier |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Always-Approve | 0.034804 [0.033517, 0.035978] | 7% | 469,609.220 | 100.000 / 0.000 / 0.000 | 0.034804 | 0.034804 |
| Logistic | 0.082349 [0.078323, 0.086597] | 36% | 279,862.016 | 81.014 / 18.049 / 0.937 | 0.005890 | 0.032873 |
| v1.2 | 0.201642 [0.188655, 0.216031] | 76% | 242,039.768 | 80.490 / 18.801 / 0.709 | 0.004580 | 0.030527 |
| v2.0 | 0.207288 [0.192396, 0.222052] | 79% | 243,470.814 | 80.667 / 18.540 / 0.792 | 0.005095 | 0.030647 |

| Bias ratio / loss USD | < 25 | [25, 100) | [100, 500) | ≥ 500 |
| --- | ---: | ---: | ---: | ---: |
| Always-Approve | 0.000000 / 8,014.900 | 0.000000 / 69,836.270 | 0.000000 / 194,906.720 | 0.000000 / 196,851.330 |
| Logistic | 0.979432 / 8,014.900 | 1.083550 / 65,049.910 | 1.184962 / 140,992.536 | 1.208925 / 65,804.670 |
| v1.2 | 0.986944 / 7,682.692 | 1.054435 / 58,341.422 | 1.294664 / 124,736.000 | 0.795506 / 51,279.654 |
| v2.0 | 1.004136 / 7,560.300 | 1.048603 / 58,729.062 | 1.336959 / 124,931.786 | 0.805398 / 52,249.666 |

IVAP table 40,057 bytes. Mean width 0.00081209. Width p50 / p95 / p99 = 0.00031730 / 0.00217034 / 0.00919709. Maximum absolute ONNX probability error 2.89e-07. Single-row inference p95 0.390895 ms over 1,000 rows. Component checks 7/7. The paired mSPRT on 88,581 chronological pairs gave mean savings -0.016155 USD per order, p = 1.000000, lower bound -0.262478 USD and `KEEP_CHAMPION`.

### ulb

Train 191,583 rows, Validation 34,478. Early end 136,949 s, late start 140,550 s, late end 147,727 s, Holdout start 151,328 s. NVIDIA GeForce RTX 4070 Laptop GPU on cuda:0 trained 17 epochs in 2.650 s. Opset 17 graph 144,148 bytes. Maximum absolute logit error 5.72e-06 over 1,000 rows.

| Validation finalist | LGB / XGB / NN | Loss USD | Bias ≥ 500 | REVIEW % | δ | High-dollar loss before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DualONNX-1D | 60 / 40 / 0 | 15.470 | 0.800423 | 0.000 | — | 0.000 → 0.000 |
| LightGBM-1D | 100 / 0 / 0 | 20.420 | 0.959197 | 0.000 | — | 0.000 → 0.000 |
| TriONNX-1D | 60 / 20 / 20 | 20.470 | 0.888336 | 0.006 | — | 0.000 → 0.000 |
| DualONNX-Venn-Abers | 60 / 40 / 0 | 277.420 | 1.162650 | 0.267 | 1.0 | 200.000 → 200.000 |
| LightGBM-Venn-Abers | 100 / 0 / 0 | 278.200 | 1.124368 | 0.267 | 1.0 | 175.000 → 175.000 |
| TriONNX-Venn-Abers | 40 / 40 / 20 | 361.320 | 1.178475 | 0.354 | 1.0 | 260.000 → 260.000 |

Locked **DualONNX-1D**. Holdout contains 52 positives in 42,724 rows. Both winners use 1D estimates. Intervals are diagnostic and the escalation count is 0. The point prediction can lie outside the separate IVAP interval. The v1.2 comparator is DualONNX-1D on IEEE-CIS and the retained rc1 research reference on ULB. Rank Logistic and ULB rc1 by raw score for continuity. Top 100 uses card proxies on IEEE-CIS and transactions on ULB. PR-AUC confidence intervals use 1,000 paired row bootstrap resamples.

| Holdout | PR-AUC [95% CI] | Top 100 | Loss USD | A / R / B % | ECE | Brier |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Always-Approve | 0.001217 [0.000913, 0.001521] | 0% | 6,168.880 | 100.000 / 0.000 / 0.000 | 0.001217 | 0.001217 |
| Logistic | 0.735514 [0.614584, 0.845678] | 40% | 4,136.326 | 99.618 / 0.323 / 0.059 | 0.000823 | 0.000973 |
| v1.2 | 0.034286 [0.021487, 0.047473] | 7% | 4,806.584 | 99.583 / 0.396 / 0.021 | 0.000228 | 0.001177 |
| v2.0 | 0.769196 [0.647496, 0.868056] | 41% | 2,558.930 | 99.906 / 0.049 / 0.044 | 0.000243 | 0.000420 |

| Bias ratio / loss USD | < 25 | [25, 100) | [100, 500) | ≥ 500 |
| --- | ---: | ---: | ---: | ---: |
| Always-Approve | 0.000000 / 91.790 | 0.000000 / 484.730 | 0.000000 / 2,356.140 | 0.000000 / 3,236.220 |
| Logistic | 0.781127 / 91.790 | 0.611801 / 207.970 | 0.741589 / 1,215.276 | 1.436606 / 2,621.290 |
| v1.2 | 0.704023 / 91.790 | 1.058236 / 484.730 | 0.900713 / 1,643.788 | 0.930895 / 2,586.276 |
| v2.0 | 0.901625 / 85.050 | 0.948396 / 42.530 | 0.793397 / 595.060 | 0.698391 / 1,836.290 |

IVAP table 925 bytes. Mean width 0.00030335. Width p50 / p95 / p99 = 0.00002949 / 0.00002949 / 0.00247525. Maximum absolute ONNX probability error 4.37e-07. Single-row inference p95 0.125305 ms over 1,000 rows. Component checks 6/7. The paired mSPRT on 42,724 chronological pairs gave mean savings 0.052609 USD per order, p = 1.000000, lower bound -0.796932 USD and `KEEP_CHAMPION`.

For IEEE-CIS, the active attribution is LightGBM TreeSHAP with weight 1. Runtime and native contributions matched exactly on 100 Validation examples, p95 0.381025 ms. Multi-branch composition also has separate regression tests. ULB has no deployed explainer. The simulation uses λ = 0 without manual overrides. All sequential results are retrospective. Live governance still requires mature, immutable ordered pairs and an independent admin action.

### Interpreting the gates

The paired 95% CI for the PR-AUC gain over Logistic was [0.112460, 0.137453] on IEEE-CIS and [−0.004682, 0.091032] on ULB. This is the component that failed on ULB. ULB saved USD 2,247.654 against its rc1 reference, but high-amount bias moved farther from one. On IEEE-CIS, the USD 970.012 increase in the highest band accounts for most of the USD 1,431.046 total increase. Neither sequential lower bound exceeds zero. The code returns `KEEP_CHAMPION`, corresponding to insufficient evidence for promotion.

The inference timings above are from the sealed scoring pass, including interval lookup. The earlier v1.2.0 report measured p95 0.097615 ms for IEEE-CIS DualONNX and 0.052305 ms for the ULB rc1 reference. Subsequent serving calls use scalar binary search for one row. The HTTP and ASGI measurements are in the [latency report](../03-performance/latency-benchmark-report.md).

## Historical WAVE_09 / PR-11

## v1.3.0 · Closed-loop evaluation

The serving bundle remains the validation-locked DualONNX-1D from v1.2.0. PR-11 changes the decision layer and adds offline feedback analysis. No model was retrained, no Holdout was rescored and no live promotion was performed. The earlier Holdout comparisons use zero queue penalty.

**Queue response.** In a controlled stream of USD 100 orders at fixed probability 0.065, every order would enter REVIEW at zero price. The last 100 of 160 requests had a 19% review rate against a 20% target. Replay matched 160/160 decisions with no overriding rule. This measures controller response on a single input distribution. Track realized loss and queue capacity separately when operating the controller.

**Settlement simulation.** The [feedback tests](../../tests/test_closed_loop_feedback.py) use 60 daily batches of 100 orders, eight frauds per day and delays from one to 30 days. There are 240 frauds among 3,000 mature orders. The weighted mode shares their weight with 119 early confirmations. For each method the estimated prevalence serves as a constant probability on the next 1,000 synthetic USD 100 orders, of which 80 are fraudulent.

| Training labels | Fraud estimate | Action under v1.1 at λ = 0 | Realized loss (USD) |
| --- | ---: | --- | ---: |
| Naive, all missing labels treated as negative | 5.9833% | APPROVE | 8,000 |
| `strict_cohort` | 8% | REVIEW | 6,520 |
| `inverse_maturity_weighted` | 8% | REVIEW | 6,520 |

Both gated cohorts contain zero immature negatives. Preserving mature prevalence depends on the horizon and on passing the weights to the estimator. Validate the delay distribution, fraud rate and calibration on future cohorts before using the samples to fit a new model.

**Sequential evidence.** With seed 20261215, 200 null streams of symmetric ±USD 5 savings and 20 looks per stream (50 to 1,000 pairs), 3/200 streams reached readiness with mSPRT versus 42/200 with a repeated one-sided t-test. Under mean savings of USD 1.50, 200/200 reached readiness with mSPRT. These frequencies describe this simulation. See [assumptions and formulas](../02-architecture/learned-patterns.md). An isolated 64-pair integration test verified that the registry stayed unchanged until the authenticated promotion request.

## WAVE_07.5 / PR-09.1 · Serving model v1.2.0

**Serving winner — DualONNX-1D** (`DualONNX-c0743ae9a25e7975`). The IEEE-CIS model blends 60% LightGBM isotonic and 40% XGBoost sigmoid. Both maps use square-root amount weighting. Compared with rc1, realized policy loss fell by USD 1,347.210 and bias for amounts of USD 500 or more improved from 0.758644 to 0.795506. This slice remains 20.45% below observed fraud. Its loss rose by USD 350.990 to USD 51,279.654. The global gain does not establish an improvement for every amount band.

## Training and selection

A single NVIDIA GeForce RTX 4070 Laptop GPU ran PyTorch 2.14.1+cu130 on cuda:0. The 128-unit residual network used two LayerNorm/SiLU blocks with 0.2 dropout, amount-weighted BCE, AdamW, cosine annealing and seed 42. Signed-log inputs, train-only 0.1% and 99.9% clipping bounds and standardization are in the pure opset 17 graph. The IEEE-CIS graph uses the 12 frozen fields. ULB uses Amount and V3, V4, V7, V10, V11, V12, V14, V16, V17, V18 and V27. Its trees retain the original 29 inputs. ULB is a separate stress experiment.

| Dataset | Train | Early / late Validation | Embargo s | Best / total epochs | Train s | ONNX bytes | PyTorch vs CPU ORT max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IEEE-CIS | 403,214 | 32,231 / 40,380 | 259,200 | 20 / 26 | 10.644844 | 144,205 | 2.38419e-6 |
| ULB | 191,583 | 8,682 / 17,239 | 3,600 | 11 / 17 | 3.235977 | 144,148 | 5.72205e-6 |

Each export check used 1,000 early Validation rows with the trained network in CPU eval mode. Only the early window informed early stopping and initial calibration. For each arm, screen unweighted, log1p and square-root weights on late Validation. Compare sigmoid and isotonic against an L2 logistic map of logit, log1p(amount) and their interaction. Constraining the slope at USD 0 and 1,000,000 keeps it positive throughout. The four-scalar mapping took 0.000302 ms per call in a local microbenchmark.

After selecting branch mappings, evaluate nine interior Dual weights and 36 interior Tri weights per dimension at increments of 0.1. Within each family prefer candidates improving high-amount bias and minimize Validation loss. Refit maps on Validation and lock the finalist ranking, graph hashes, native and prior selection digests before opening Holdout. The selection SHA-256 is `f762c6aaab84b6366a657fd7ea24cdf236b6bf014e5d474ef28c4bc0702cdc67`.

| IEEE-CIS Validation rank | LGBM / XGB / NN | Loss USD | Bias ≥ 500 |
| --- | --- | ---: | ---: |
| rc1 reference | 1 / 0 / 0 | 112,061.504 | 0.690005 |
| 1 · Dual-1D | 0.6 / 0.4 / 0 | 110,689.526 | 0.771166 |
| 2 · Tri-1D | 0.2 / 0.7 / 0.1 | 111,206.414 | 0.803997 |
| 3 · Tri-2D | 0.1 / 0.8 / 0.1 | 111,571.720 | 0.946227 |
| 4 · Dual-2D | 0.1 / 0.9 / 0 | 112,241.386 | 0.926386 |

## Locked comparisons

Accept the first finalist in Validation order that improves both loss and absolute high-amount bias versus rc1. Require all seven checks, covering paired PR-AUC gain over Logistic, lower loss than Logistic and always-approve separately, action limits, ONNX parity and latency together, scalar policy parity and all four calibration slices. ONNX limits are maximum difference below 1e-5 and p95 below 0.5 ms over 1,000 single-row calls.

| Dataset | Candidate | PR-AUC | Top 100 | Loss USD | Bias ≥ 500 | A / R / B % | ONNX p95 ms | Gates |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| ieee-cis | rc1 | 0.200393 | 0.74 | 243,386.978 | 0.758644 | 81.379 / 17.880 / 0.742 | 0.077510 | 7/7 |
| ieee-cis | wave07 | 0.202020 | 0.76 | 243,905.916 | 0.794487 | 80.288 / 19.001 / 0.711 | 0.094000 | 7/7 |
| ieee-cis | DualONNX-1D | 0.201642 | 0.76 | 242,039.768 | 0.795506 | 80.490 / 18.801 / 0.709 | 0.092005 | 7/7 |
| ieee-cis | TriONNX-1D | 0.206364 | 0.81 | 242,392.276 | 0.801734 | 80.557 / 18.758 / 0.685 | 0.150800 | 7/7 |
| ieee-cis | TriONNX-2D | 0.200466 | 0.75 | 245,576.366 | 0.907117 | 80.883 / 18.175 / 0.942 | 0.132305 | 7/7 |
| ieee-cis | DualONNX-2D | 0.198279 | 0.73 | 245,107.898 | 0.895352 | 80.974 / 18.020 / 1.006 | 0.102110 | 7/7 |
| ulb | rc1 | 0.034286 | 0.07 | 4,806.584 | 0.930895 | 99.583 / 0.396 / 0.021 | 0.052305 | 5/7 |
| ulb | wave07 | 0.747297 | 0.40 | 3,334.110 | 0.885567 | 99.663 / 0.314 / 0.023 | 0.091010 | 6/7 |
| ulb | TriONNX-1D | 0.764008 | 0.40 | 2,516.366 | 0.530183 | 99.909 / 0.044 / 0.047 | 0.174505 | 6/7 |
| ulb | TriONNX-2D | 0.765039 | 0.39 | 2,509.060 | 0.542044 | 99.911 / 0.042 / 0.047 | 0.152600 | 6/7 |
| ulb | DualONNX-1D | 0.716054 | 0.40 | 2,615.470 | 0.951693 | 99.881 / 0.061 / 0.059 | 0.092310 | 6/7 |
| ulb | DualONNX-2D | 0.742929 | 0.40 | 3,555.510 | 0.799097 | 99.630 / 0.353 / 0.016 | 0.092800 | 6/7 |

IEEE-CIS has 88,581 transactions. Top 100 counts distinct card proxies. ULB has 42,724 transactions and uses transaction precision. The baseline uses raw rank for continuity and ensembles use blended probabilities. The model-only v1.1 simulation excludes runtime rules and degraded overrides. These cohorts have been used in previous waves, so this single pass is not independent external validation.

Dual-1D achieved ECE 0.004580, Brier 0.030527 and maximum aggregate probability difference 1.376e-6. Its paired 1,000-resample 95% PR-AUC gain interval against Logistic was [0.107910, 0.131791]. Tri-1D had higher CP@100 but ranked second on Validation. Both amount-conditioned contenders increased loss versus rc1. No ULB finalist passed the paired PR-AUC check. The ULB baseline stays as reference only.

## Serving and audit

The runtime packs the two active graphs and both TreeSHAP kernels. For REVIEW and BLOCK the API ranks the absolute weighted sum of the raw contributions. These values do not decompose the post-calibration probability or rule overrides. Maximum difference versus native composition was zero on 32 Validation rows. Local median times were 0.721 ms for composite review and 0.000077 ms for the APPROVE skip. The inactive neural explainer averages two opposite feature-order paths and conserves the logit difference to its training median baseline. It is a two-path estimate, not an exhaustive Shapley calculation.

See [setup and rollout](../../README.md) and [disk-WAL evidence](../03-performance/latency-benchmark-report.md). Preserve the selection and one-shot receipt. Replay uses cached scores from that pass.

## Historical WAVE_07 / PR-09

**Release v1.2 candidate · DualONNX** uses the two resident IEEE-CIS graphs with equal weights. Stage 5 accepts the improvement in high-amount calibration. The loss comparison against rc1 is unfavorable. Production load approval remains open because velocity fell back under concurrency. See the [disk-WAL results](../03-performance/latency-benchmark-report.md).

## Selection and eligibility

The primary v1.1.0-rc1 LightGBM underestimated risk at USD 500 and above. Its mean probability divided by observed fraud was 0.758644. The selected blend raises the ratio to 0.794487, still about 20.55% low. The model increases overall simulated loss by USD 518.938 and high-amount loss by USD 959.990. It saves USD 35,956.100 against Logistic and USD 225,703.304 against approving everything. The 1,000-resample paired PR-AUC gain versus Logistic has 95% interval [0.108330, 0.132382]. This interval does not demonstrate superiority over the previous champion.

The model gate requires the primary comparison with Logistic, both financial baselines, action limits, scalar/vector parity, ONNX parity and an improvement in either high-amount calibration or loss against rc1. We also checked slice bounds and the 0.5 ms inference budget. REVIEW is 19.001% against a 20% ceiling. BLOCK is 0.711% within 0.01–5%. The model-only comparison uses frozen v1.1 action costs. Operational overrides for degraded velocity, bursts and cold starts are evaluated separately in service tests. They can increase actual review volume.

Reused the frozen v1.1 native estimators. For each dataset, fit two calibration families on early Validation with three weighting schemes each (unweighted, log1p amount and square-root amount). Compare all 36 pairs across 11 weights on later Validation after the inner embargo. Recreate the rc1 comparator on early Validation to avoid reusing its later labels. Select minimum loss among candidates improving high-amount bias toward one. Break ties by the smaller absolute bias error. Refit chosen maps on Validation and freeze both datasets before scoring. The experiment reused earlier evaluation periods and needs a later independent cohort.

| Dataset | Early / late rows | Embargo (s) | LightGBM | XGBoost | w | Val bias rc1 → blend | Val loss rc1 → blend |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| ieee-cis | 32,231 / 40,380 | 259,200 | sigmoid/sqrt | isotonic/sqrt | 0.5 | 0.690005 → 0.778238 | 112,061.504 → 110,194.862 |
| ulb | 8,682 / 17,239 | 3,600 | sigmoid/sqrt | isotonic/unweighted | 0.5 | 0.916471 → 0.957721 | 2,399.772 → 1,622.590 |

Selection SHA-256 `843bb4bc8850da5afdf58dc1a8c6cabb39e837ca2e6c09e11804b85002a9d7ba`. The lock also pins the parent models and validation grid.

## Single-pass Holdout

| Dataset | Model | PR-AUC [95% CI] | Top 100 | v1.1 loss | A / R / B (%) | Brier | ECE |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| ieee-cis | rc1 | 0.200393 [0.187151, 0.214534] | 74% | 243,386.978 | 81.379 / 17.880 / 0.742 | 0.030509 | 0.002090 |
| ieee-cis | blend | 0.202020 [0.188686, 0.217214] | 76% | 243,905.916 | 80.288 / 19.001 / 0.711 | 0.030547 | 0.004376 |
| ieee-cis | Logistic | 0.082349 [0.078323, 0.086597] | 36% | 279,862.016 | 81.014 / 18.049 / 0.937 | 0.032873 | 0.005890 |
| ulb | rc1 | 0.034286 [0.021487, 0.047473] | 7% | 4,806.584 | 99.583 / 0.396 / 0.021 | 0.001177 | 0.000228 |
| ulb | blend | 0.747297 [0.618412, 0.849452] | 40% | 3,334.110 | 99.663 / 0.314 / 0.023 | 0.000684 | 0.000813 |
| ulb | Logistic | 0.735514 [0.614584, 0.845678] | 40% | 4,136.326 | 99.618 / 0.323 / 0.059 | 0.000973 | 0.000823 |

IEEE-CIS uses 88,581 rows and Card Precision@100 by maximum score per card_uid proxy, with a hit for any fraud on the card. ULB has 42,724 rows and uses transaction Precision@100 because no card_uid exists. ULB Amount is treated numerically as USD-equivalent without FX conversion. Its high-amount bias moves farther from one and the paired PR-AUC interval against Logistic includes zero. ULB is a separate stress model. rc1 and Logistic use raw ranks for continuity with the earlier benchmark. Blend ranks use combined calibrated probabilities. Intervals use the same transaction-level resamples within each dataset, without clustering by card.

| Dataset | Amount | Rows | Bias rc1 → blend | v1.1 loss rc1 → blend |
| --- | --- | ---: | ---: | ---: |
| ieee-cis | [0,25) | 6,548 | 0.912241 → 0.985095 | 7,674.988 → 7,741.836 |
| ieee-cis | [25,100) | 45,725 | 0.993018 → 1.052959 | 58,904.774 → 58,377.054 |
| ieee-cis | [100,500) | 32,558 | 1.232092 → 1.296000 | 125,878.552 → 125,898.372 |
| ieee-cis | [500,∞) | 3,750 | 0.758644 → 0.794487 | 50,928.664 → 51,888.654 |
| ulb | [0,25) | 24,727 | 0.704023 → 0.746528 | 91.790 → 91.790 |
| ulb | [25,100) | 10,929 | 1.058236 → 0.941916 | 484.730 → 162.970 |
| ulb | [100,500) | 5,972 | 0.900713 → 0.846322 | 1,643.788 → 823.060 |
| ulb | [500,∞) | 1,096 | 0.930895 → 0.885567 | 2,586.276 → 2,256.290 |

## Serving and reproduction

Maximum calibrated blend difference against native over 88,581 rows was 3.760002e-7. Both graphs plus mappings took 0.0798 ms median and 0.097615 ms p95 on 1,000 individual calls. Calibration runs once per component. Metadata binds both graph digests, validation lock, weight, portable mappings and gate checks. The registry uses a distinct DualONNX identity. Retain the previous bundle for rollback. Existing databases require explicit registration of the new identity before routing traffic. The XGBoost shadow still records its standalone score asynchronously. Selective TreeSHAP on REVIEW/BLOCK attributes the LightGBM component only. The policy audit records that scope.

Run once in a fresh experiment with the trusted v1.1 selection, feature data and bundle. Preserve original locks and results. The replay consumes the cached chronological scores. Use the main environment with the ML and drift groups.

```powershell
python -m ml.src.evaluate_v1_2 lock
$digest = (Get-FileHash ml/data/processed/policy_v12.lock.joblib -Algorithm SHA256).Hash.ToLowerInvariant()
python -m ml.src.evaluate_v1_2 score $digest
python -m ml.src.pack_serving
python -m ml.src.drift_monitor --replay
```

See the [chronological drift report](drift-report.md) for all four windows.

---

## Historical baseline · WAVE_06 / PR-08

**Stage 5 — PROMOTE_CHAMPION** for the preassigned IEEE-CIS LightGBM. The independent Stage 6 latency gate remains on hold. No production rollout or model-role swap was performed.

The paired PR-AUC gain over Logistic is positive throughout its 95% interval. Under the same v1.1 assumptions LightGBM saves USD 36,475.038 against Logistic and USD 226,222.242 against approving everything. Review volume is 17.880% and blocking volume is 0.742%. The XGBoost shadow costs USD 904.394 less and has higher card precision on this window. Keep roles fixed and investigate on a later period. ULB LightGBM trails Logistic by 670.258 in simulated cost.

## Population and limits

| Window | Train rows / fraud | Validation rows / fraud | Test rows / fraud | Embargo (s) |
| --- | ---: | ---: | ---: | ---: |
| IEEE-CIS | 403,214 / 14,115 | 80,760 / 2,802 | 88,581 / 3,083 | 259,200 |
| ULB | 191,583 / 376 | 34,478 / 39 | 42,724 / 52 | 3,600 |

These are the existing WAVE_03 chronological partitions. Earlier experiments used the IEEE-CIS test period to rank tree families. WAVE_06 fixed those roles before calibration and scored each test split once. A fresh later cohort is still needed for independent confirmation. Intervals use 1,000 paired transaction resamples with seed 42. They do not account for within-card dependence or family selection.

Use only the 12 contracted IEEE-CIS inputs in serving. ULB is a separate stress experiment with its own models. Its Amount values are treated numerically as USD-equivalent units without FX conversion. Train-only category ranks, card1 plus addr1 proxies and shared DeviceInfo values can group unrelated people. No individual identity or causal interpretation is implied.

## Validation choice

The earlier Validation subwindow fits mappings. The later subwindow ranks them after another embargo. IEEE-CIS uses 32,231 fit and 40,380 comparison rows. ULB uses 8,682 and 17,239. The ranking order is v1.1 loss, Brier, log-loss, ECE and slice warnings. Comparisons use full precision. Bold names mark choices refit on all Validation rows. Bias is mean probability divided by actual fraud rate. Columns follow [0,25), [25,100), [100,500), [500,∞). See [ADR-005](../02-architecture/adr/ADR-005-amount-aware-decision-policy-v1-1.md).

| Data | Model | Mapping | Loss | Brier | Log-loss | ECE | Bias 1 | Bias 2 | Bias 3 | Bias 4 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ieee-cis | Logistic | raw | 452,576.688 | 0.19771148 | 0.596194 | 0.388108 | 11.379 | 13.603 | 12.137 | 11.124 |
| ieee-cis | Logistic | sigmoid | 133,819.842 | 0.03144040 | 0.136339 | 0.005837 | 1.572 | 1.016 | 0.776 | 1.249 |
| ieee-cis | Logistic | **isotonic** | 130,716.618 | 0.03144603 | 0.140047 | 0.004281 | 1.526 | 0.953 | 0.829 | 1.421 |
| ieee-cis | LightGBM | raw | 373,891.232 | 0.14120694 | 0.449007 | 0.293654 | 8.810 | 9.645 | 10.758 | 7.663 |
| ieee-cis | LightGBM | sigmoid | 112,871.350 | 0.02988961 | 0.124275 | 0.006108 | 1.417 | 0.894 | 0.997 | 0.716 |
| ieee-cis | LightGBM | **isotonic** | 112,061.504 | 0.02990849 | 0.125620 | 0.004662 | 1.314 | 0.881 | 0.999 | 0.690 |
| ieee-cis | XGBoost | raw | 372,285.456 | 0.14074600 | 0.449224 | 0.294012 | 8.831 | 9.797 | 10.625 | 7.471 |
| ieee-cis | XGBoost | **sigmoid** | 112,064.454 | 0.02996807 | 0.125016 | 0.005874 | 1.431 | 0.908 | 0.995 | 0.726 |
| ieee-cis | XGBoost | isotonic | 114,589.214 | 0.02991129 | 0.126766 | 0.003982 | 1.328 | 0.883 | 0.994 | 0.706 |
| ulb | Logistic | raw | 25,849.490 | 0.02685349 | 0.115067 | 0.078707 | 51.747 | 334.014 | 61.388 | 62.273 |
| ulb | Logistic | **sigmoid** | 1,302.296 | 0.00095803 | 0.004138 | 0.001112 | 0.750 | 1.932 | 0.767 | 1.939 |
| ulb | Logistic | isotonic | 2,775.020 | 0.00115923 | 0.010724 | 0.001051 | 0.064 | 0.536 | 0.095 | 0.065 |
| ulb | LightGBM | raw | 12,359.520 | 0.02662567 | 0.959687 | 0.026626 | 15.231 | 108.000 | 29.000 | 23.500 |
| ulb | LightGBM | sigmoid | 2,399.772 | 0.00113319 | 0.006582 | 0.000001 | 0.662 | 4.706 | 1.200 | 0.931 |
| ulb | LightGBM | **isotonic** | 2,399.772 | 0.00113307 | 0.006601 | 0.000028 | 0.645 | 4.587 | 1.176 | 0.916 |
| ulb | XGBoost | **raw** | 418.724 | 0.00045104 | 0.002505 | 0.000249 | 1.021 | 1.708 | 1.299 | 0.838 |
| ulb | XGBoost | sigmoid | 1,036.740 | 0.00050934 | 0.003856 | 0.000470 | 0.873 | 1.205 | 1.030 | 0.514 |
| ulb | XGBoost | isotonic | 1,036.740 | 0.00046539 | 0.003064 | 0.000406 | 0.880 | 1.419 | 1.036 | 0.562 |

ULB LightGBM has Validation bias 4.59 in the second slice despite very low global ECE. The small fraud count makes these estimates unstable.

## Holdout evaluation

PR-AUC uses average precision on raw scores. Card Precision@100 ranks the 100 distinct card_uid proxies with highest maximum score and counts a hit for any observed fraud on that card. ULB has no card_uid and uses transaction Precision@100. Stable ties follow sorted proxy IDs or temporal row order. The constant baseline has no meaningful ranking and its top-100 result is tie-dependent.

Loss is the sum of label-conditional costs for the chosen actions. v1.0 reproduces historical validation thresholds and costs. v1.1 includes operations, friction and expected missed fraud. Deltas are model minus baseline under v1.1. Negative values indicate savings. Differences between cost versions combine changed assumptions and actions. These are simulated costs. The action check uses the proposed BLOCK range 0.01–5% and REVIEW ceiling 20%.

### ieee-cis · 88,581 transactions

| Model | PR-AUC [95% CI] | Δ AP vs Logistic [95% CI] | Card Precision@100 | v1.0 | v1.1 | Δ Logistic | Δ Always | A / R / B (%) | Actions | Brier | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| Always-Approve | 0.034804 [0.033517, 0.035978] | [-0.051192, -0.044083] | 7% | 469,609.22 | 469,609.220 | +189,747.204 | +0.000 | 100.000 / 0.000 / 0.000 | FAIL | 0.034804 | 0.034804 |
| Logistic | 0.082349 [0.078323, 0.086597] | [0.000000, 0.000000] | 36% | 230,647.45 | 279,862.016 | +0.000 | -189,747.204 | 81.014 / 18.049 / 0.937 | PASS | 0.032873 | 0.005890 |
| LightGBM | 0.200393 [0.187151, 0.214534] | [0.106725, 0.130185] | 74% | 257,240.95 | 243,386.978 | -36,475.038 | -226,222.242 | 81.379 / 17.880 / 0.742 | PASS | 0.030509 | 0.002090 |
| XGBoost | 0.199781 [0.186695, 0.214885] | [0.106350, 0.130720] | 76% | 270,759.67 | 242,482.584 | -37,379.432 | -227,126.636 | 81.880 / 17.496 / 0.624 | PASS | 0.030651 | 0.003094 |

| Model | Amount | n | Fraud | Mean probability | Bias | v1.1 loss | Bias [0.5, 2] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Always-Approve | [0,25) | 6,548 | 8.3079% | 0.0000% | 0.0000 | 8,014.900 | WARN |
| Always-Approve | [25,100) | 45,725 | 2.8956% | 0.0000% | 0.0000 | 69,836.270 | WARN |
| Always-Approve | [100,500) | 32,558 | 3.0622% | 0.0000% | 0.0000 | 194,906.720 | WARN |
| Always-Approve | [500,∞) | 3,750 | 5.8133% | 0.0000% | 0.0000 | 196,851.330 | WARN |
| Logistic | [0,25) | 6,548 | 8.3079% | 8.1370% | 0.9794 | 8,014.900 | PASS |
| Logistic | [25,100) | 45,725 | 2.8956% | 3.1375% | 1.0835 | 65,049.910 | PASS |
| Logistic | [100,500) | 32,558 | 3.0622% | 3.6286% | 1.1850 | 140,992.536 | PASS |
| Logistic | [500,∞) | 3,750 | 5.8133% | 7.0279% | 1.2089 | 65,804.670 | PASS |
| LightGBM | [0,25) | 6,548 | 8.3079% | 7.5788% | 0.9122 | 7,674.988 | PASS |
| LightGBM | [25,100) | 45,725 | 2.8956% | 2.8754% | 0.9930 | 58,904.774 | PASS |
| LightGBM | [100,500) | 32,558 | 3.0622% | 3.7729% | 1.2321 | 125,878.552 | PASS |
| LightGBM | [500,∞) | 3,750 | 5.8133% | 4.4103% | 0.7586 | 50,928.664 | PASS |
| XGBoost | [0,25) | 6,548 | 8.3079% | 7.7564% | 0.9336 | 7,653.516 | PASS |
| XGBoost | [25,100) | 45,725 | 2.8956% | 2.8790% | 0.9943 | 58,080.086 | PASS |
| XGBoost | [100,500) | 32,558 | 3.0622% | 3.7101% | 1.2116 | 124,385.128 | PASS |
| XGBoost | [500,∞) | 3,750 | 5.8133% | 4.2422% | 0.7297 | 52,363.854 | PASS |

### ulb · 42,724 transactions

| Model | PR-AUC [95% CI] | Δ AP vs Logistic [95% CI] | Transaction Precision@100 | v1.0 | v1.1 | Δ Logistic | Δ Always | A / R / B (%) | Actions | Brier | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| Always-Approve | 0.001217 [0.000913, 0.001521] | [-0.844347, -0.613251] | 0% | 6,168.88 | 6,168.880 | +2,032.554 | +0.000 | 100.000 / 0.000 / 0.000 | FAIL | 0.001217 | 0.001217 |
| Logistic | 0.735514 [0.614584, 0.845678] | [0.000000, 0.000000] | 40% | 3,079.81 | 4,136.326 | +0.000 | -2,032.554 | 99.618 / 0.323 / 0.059 | PASS | 0.000973 | 0.000823 |
| LightGBM | 0.034286 [0.021487, 0.047473] | [-0.805671, -0.583552] | 7% | 6,945.12 | 4,806.584 | +670.258 | -1,362.296 | 99.583 / 0.396 / 0.021 | PASS | 0.001177 | 0.000228 |
| XGBoost | 0.756883 [0.634465, 0.863664] | [-0.018657, 0.075425] | 40% | 2,522.40 | 2,379.720 | -1,756.606 | -3,789.160 | 99.766 / 0.124 / 0.110 | PASS | 0.000453 | 0.000339 |

| Model | Amount | n | Fraud | Mean probability | Bias | v1.1 loss | Bias [0.5, 2] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Always-Approve | [0,25) | 24,727 | 0.1254% | 0.0000% | 0.0000 | 91.790 | WARN |
| Always-Approve | [25,100) | 10,929 | 0.0823% | 0.0000% | 0.0000 | 484.730 | WARN |
| Always-Approve | [100,500) | 5,972 | 0.1507% | 0.0000% | 0.0000 | 2,356.140 | WARN |
| Always-Approve | [500,∞) | 1,096 | 0.2737% | 0.0000% | 0.0000 | 3,236.220 | WARN |
| Logistic | [0,25) | 24,727 | 0.1254% | 0.0979% | 0.7811 | 91.790 | PASS |
| Logistic | [25,100) | 10,929 | 0.0823% | 0.0504% | 0.6118 | 207.970 | PASS |
| Logistic | [100,500) | 5,972 | 0.1507% | 0.1118% | 0.7416 | 1,215.276 | PASS |
| Logistic | [500,∞) | 1,096 | 0.2737% | 0.3932% | 1.4366 | 2,621.290 | PASS |
| LightGBM | [0,25) | 24,727 | 0.1254% | 0.0883% | 0.7040 | 91.790 | PASS |
| LightGBM | [25,100) | 10,929 | 0.0823% | 0.0871% | 1.0582 | 484.730 | PASS |
| LightGBM | [100,500) | 5,972 | 0.1507% | 0.1357% | 0.9007 | 1,643.788 | PASS |
| LightGBM | [500,∞) | 1,096 | 0.2737% | 0.2548% | 0.9309 | 2,586.276 | PASS |
| XGBoost | [0,25) | 24,727 | 0.1254% | 0.1349% | 1.0761 | 129.280 | PASS |
| XGBoost | [25,100) | 10,929 | 0.0823% | 0.0900% | 1.0931 | 42.530 | PASS |
| XGBoost | [100,500) | 5,972 | 0.1507% | 0.1630% | 1.0817 | 680.060 | PASS |
| XGBoost | [500,∞) | 1,096 | 0.2737% | 0.3322% | 1.2137 | 1,527.850 | PASS |

IEEE-CIS LightGBM has global ECE 0.00209 but overestimates risk in [100,500) and underestimates it at 500 and above. Monitor the two slices against delayed labels. ULB LightGBM has a negative PR-AUC difference from Logistic. Its secondary result does not satisfy the primary gate.

## Runtime and reproduction

The frozen feature hash is `fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07`. Pass the float32 [N,12] tensor named `features` to the selected ONNX graph and calibrate column 1 of `probabilities` exactly once. Champion uses slope-limited isotonic. Challenger uses Platt. Both return tensors without ZipMap. Across the first 1,000 IEEE-CIS rows the native-to-ONNX raw/calibrated maxima are 2.32e-7 / 7.69e-7 and 8.94e-8 / 1.30e-8 respectively. The 1,000-pair scalar/vector policy check requires identical actions and absolute loss error at most 1e-12.

TreeSHAP uses eight training backgrounds and returns three signed raw-margin contributions on REVIEW and BLOCK. The legacy threshold fields are historical diagnostics. Use the [drift report](drift-report.md) for the synthetic stream check.

Start a fresh experiment with the authorized WAVE_03 Parquet, native weights, original export, drift manifest and ULB CSV. Reuse the locked environment. Only missing Logistic and ULB fits run on CPU. Keep existing run outputs immutable. The lock digest identifies the local file, so take it from that run. The original selection SHA-256 was `14e93bb01107605000357c06d60c7ca7e0baf5be1d83576857687f19dae6e292`.

```powershell
python -m ml.src.evaluate_policy_v1_1 lock
$digest = (Get-FileHash ml/data/processed/policy_v11.lock.joblib -Algorithm SHA256).Hash.ToLowerInvariant()
python -m ml.src.evaluate_policy_v1_1 score $digest
python -m ml.src.pack_serving
python -m pytest -v tests/ --tb=short
```

The evaluator refuses an existing experiment or a mismatched lock. Keep the trusted model, lock and reports under the local artifact controls. See `ml/data/processed/policy_v11.json` for full-precision aggregate results.
