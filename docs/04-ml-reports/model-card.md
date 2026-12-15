# Fraud scoring model card · WAVE_06 / PR-08

**Stage 5 — PROMOTE_CHAMPION** for the preassigned IEEE-CIS LightGBM. The independent Stage 6 latency gate remains on hold. No production rollout or model-role swap was performed.

The paired PR-AUC gain over Logistic is positive throughout its 95% interval. Under the same v1.1 assumptions LightGBM saves USD 36,475.038 against Logistic and USD 226,222.242 against approving everything. Review volume is 17.880% and blocking volume is 0.742%. The XGBoost shadow costs USD 904.394 less and has higher card precision on this window. Keep roles fixed and investigate on a later period. ULB LightGBM trails Logistic by 670.258 in simulated cost.

## Population and limits

| Window | Train rows / fraud | Validation rows / fraud | Test rows / fraud | Embargo (s) |
|---|---:|---:|---:|---:|
| IEEE-CIS | 403,214 / 14,115 | 80,760 / 2,802 | 88,581 / 3,083 | 259,200 |
| ULB | 191,583 / 376 | 34,478 / 39 | 42,724 / 52 | 3,600 |

These are the existing WAVE_03 chronological partitions. Earlier experiments used the IEEE-CIS test period to rank tree families. WAVE_06 fixed those roles before calibration and scored each test split once. A fresh later cohort is still needed for independent confirmation. Intervals use 1,000 paired transaction resamples with seed 42. They do not account for within-card dependence or family selection.

Use only the 12 contracted IEEE-CIS inputs in serving. ULB is a separate stress experiment with its own models. Its Amount values are treated numerically as USD-equivalent units without FX conversion. Train-only category ranks, card1 plus addr1 proxies and shared DeviceInfo values can group unrelated people. No individual identity or causal interpretation is implied.

## Validation choice

The earlier Validation subwindow fits mappings. The later subwindow ranks them after another embargo. IEEE-CIS uses 32,231 fit and 40,380 comparison rows. ULB uses 8,682 and 17,239. The ranking order is v1.1 loss, Brier, log-loss, ECE and slice warnings. Comparisons use full precision. Bold names mark choices refit on all Validation rows. Bias is mean probability divided by actual fraud rate. Columns follow [0,25), [25,100), [100,500), [500,∞). See [ADR-005](../02-architecture/adr/ADR-005-amount-aware-decision-policy-v1-1.md).

| Data | Model | Mapping | Loss | Brier | Log-loss | ECE | Bias 1 | Bias 2 | Bias 3 | Bias 4 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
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
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Always-Approve | 0.034804 [0.033517, 0.035978] | [-0.051192, -0.044083] | 7% | 469,609.22 | 469,609.220 | +189,747.204 | +0.000 | 100.000 / 0.000 / 0.000 | FAIL | 0.034804 | 0.034804 |
| Logistic | 0.082349 [0.078323, 0.086597] | [0.000000, 0.000000] | 36% | 230,647.45 | 279,862.016 | +0.000 | -189,747.204 | 81.014 / 18.049 / 0.937 | PASS | 0.032873 | 0.005890 |
| LightGBM | 0.200393 [0.187151, 0.214534] | [0.106725, 0.130185] | 74% | 257,240.95 | 243,386.978 | -36,475.038 | -226,222.242 | 81.379 / 17.880 / 0.742 | PASS | 0.030509 | 0.002090 |
| XGBoost | 0.199781 [0.186695, 0.214885] | [0.106350, 0.130720] | 76% | 270,759.67 | 242,482.584 | -37,379.432 | -227,126.636 | 81.880 / 17.496 / 0.624 | PASS | 0.030651 | 0.003094 |

| Model | Amount | n | Fraud | Mean probability | Bias | v1.1 loss | Bias [0.5, 2] |
|---|---|---:|---:|---:|---:|---:|---|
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
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Always-Approve | 0.001217 [0.000913, 0.001521] | [-0.844347, -0.613251] | 0% | 6,168.88 | 6,168.880 | +2,032.554 | +0.000 | 100.000 / 0.000 / 0.000 | FAIL | 0.001217 | 0.001217 |
| Logistic | 0.735514 [0.614584, 0.845678] | [0.000000, 0.000000] | 40% | 3,079.81 | 4,136.326 | +0.000 | -2,032.554 | 99.618 / 0.323 / 0.059 | PASS | 0.000973 | 0.000823 |
| LightGBM | 0.034286 [0.021487, 0.047473] | [-0.805671, -0.583552] | 7% | 6,945.12 | 4,806.584 | +670.258 | -1,362.296 | 99.583 / 0.396 / 0.021 | PASS | 0.001177 | 0.000228 |
| XGBoost | 0.756883 [0.634465, 0.863664] | [-0.018657, 0.075425] | 40% | 2,522.40 | 2,379.720 | -1,756.606 | -3,789.160 | 99.766 / 0.124 / 0.110 | PASS | 0.000453 | 0.000339 |

| Model | Amount | n | Fraud | Mean probability | Bias | v1.1 loss | Bias [0.5, 2] |
|---|---|---:|---:|---:|---:|---:|---|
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
