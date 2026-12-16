# Fraud model ablation study

This historical comparison describes the original training run. For the policy v1.1 loss comparison and the v2.2.1 serving decision, see the [model card](model-card.md).

Run `python -m ml.src.train_benchmark` with the serving, ML, training and dev dependency groups installed. The JSON summary and model snapshots stay under the ignored processed directory. All rows below come from the same completed invocation. Seed 42 fixes sampling. GPU training may vary across executions.

## Chronological holdout

Each time boundary starts at the timestamp of the 70th or 85th row percentile. Equal timestamps stay together. Purge the end of train and validation before the next split. The two gaps are 259,200 seconds for IEEE-CIS and 3,600 for ULB. This is one forward holdout with two purges.

| Dataset | Split | Rows | Fraud | First second | Last second |
| --- | --- | ---: | ---: | ---: | ---: |
| ieee-cis | Train | 403214 | 14115 | 86400 | 10178800 |
| ieee-cis | Validation | 80760 | 2802 | 10438003 | 12892631 |
| ieee-cis | Test | 88581 | 3083 | 13151880 | 15811131 |
| ulb | Train | 191583 | 376 | 0 | 129328 |
| ulb | Validation | 34478 | 39 | 132929 | 147727 |
| ulb | Test | 42724 | 52 | 151328 | 172792 |

## Training design

IEEE-CIS uses all observed transactions as accepted history. DuckDB rounds USD to cents before aggregation (61,933 amounts had fractional cents). Card keys combine card1 with addr1 or missing. SHA-256 of nonempty DeviceInfo is a device proxy shared by identical device descriptions. Missing devices contribute zero. History uses [t-W, t) even across a purge, with labels excluded. Seven-day diagnostics and aliases stay out of the 12 inputs. Train-only sorted category maps encode ProductCD and P_emaildomain. Missing or unseen categories and missing addr1 use -1.

The baseline fits StandardScaler and balanced logistic regression on train. The three weighted tree families use the train ratio of negatives to positives. Each uses 160 trees at learning rate 0.08. LightGBM uses 31 leaves, XGBoost and CatBoost use depth 6.

SMOTE-Tomek uses only the most recent 100,000 training rows and produces 190,904 rows. The autoencoder fits scaling and reconstruction on legitimate train examples only, with six epochs and a four-unit bottleneck. Its extra error column disqualifies the stack from 12-input serving. Process peak working set was 2.189 GB.

## Held-out metrics

PR-AUC is stepwise average precision on raw scores. Recall is the maximum at or below each empirical false positive rate. Brier and 15-bin equal-width ECE use validation-calibrated probabilities. The reference blocks raw scores at or above 0.5. The new policy charges the missed amount for fraud, USD 5 per false review and USD 25 per false block. Savings subtract policy loss from reference loss within each arm.

| Dataset | Arm | Backend | Raw AP | Calibrated AP | R@0.5% | R@1% | Brier | ECE | Loss at 0.5 ($) | Policy loss ($) | Savings ($) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ieee-cis | Logistic | CPU | 0.082349 | 0.082418 | 0.000000 | 0.000000 | 0.032873 | 0.005890 | 620145.59 | 230647.45 | 389498.14 |
| ieee-cis | LightGBM | CPU | 0.200393 | 0.192046 | 0.099254 | 0.159260 | 0.030509 | 0.002090 | 581426.69 | 257240.95 | 324185.74 |
| ieee-cis | XGBoost | cuda:0 | 0.199781 | 0.190662 | 0.099578 | 0.157963 | 0.030571 | 0.001872 | 580378.04 | 270759.67 | 309618.37 |
| ieee-cis | CatBoost | GPU | 0.181881 | 0.175000 | 0.085631 | 0.155693 | 0.030830 | 0.003365 | 624974.49 | 253343.28 | 371631.21 |
| ieee-cis | SMOTE-LightGBM | CPU | 0.136877 | 0.130054 | 0.057736 | 0.096335 | 0.031933 | 0.003176 | 408568.89 | 266385.61 | 142183.28 |
| ieee-cis | AE-LightGBM | AE cuda + CPU | 0.205292 | 0.197216 | 0.101849 | 0.161855 | 0.030375 | 0.001826 | 573525.50 | 249406.90 | 324118.60 |
| ulb | LightGBM | CPU | 0.015405 | 0.015405 | 0.000000 | 0.000000 | 0.001199 | 0.000023 | 56758.49 | 6168.88 | 50589.61 |

## Validation selection and tracking

Fit isotonic and sigmoid on validation alone. Bound the isotonic slope by 10 using the lower envelope of the fitted curve and forward ramps from its knots. This prevents the original interpolation from amplifying float32 rounding near steep jumps. Compare validation Brier first and ECE on ties. The two numbers per calibrator are Brier and ECE. Search all tied-score cuts on validation. Under policy v1, both review and block prevent fraud, so the optimal feasible block cut is the largest binary64 value below 1. The review cut minimizes the sum of missed fraud and false alert costs. Retain full binary64 precision in both comparisons.

| Dataset | Arm | Isotonic | Sigmoid | Selected | Review | Block | MLflow run |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| ieee-cis | Logistic | 0.032209/0.000088 | 0.032293/0.001451 | isotonic | 0.024312896405919666 | 0.9999999999999999 | b26c52add8b8498a9ff1d1855923d3e2 |
| ieee-cis | LightGBM | 0.030339/0.000238 | 0.030509/0.003249 | isotonic | 0.028433194177211355 | 0.9999999999999999 | 34564b3f4e4943d4884ef7bdc276a12b |
| ieee-cis | XGBoost | 0.030449/0.000446 | 0.030637/0.003435 | isotonic | 0.025520483546004034 | 0.9999999999999999 | e8890b413154400b8f5a7715a89a0222 |
| ieee-cis | CatBoost | 0.030804/0.000353 | 0.031023/0.004191 | isotonic | 0.0264591439688716 | 0.9999999999999999 | 70e34d95a82d444c871776210e6817c0 |
| ieee-cis | SMOTE-LightGBM | 0.031124/0.000228 | 0.031444/0.002307 | isotonic | 0.025510204081632657 | 0.9999999999999999 | b07f7894369744aa9349dc537cbc1b43 |
| ieee-cis | AE-LightGBM | 0.030296/0.000293 | 0.030486/0.002993 | isotonic | 0.025668449197860967 | 0.9999999999999999 | cd03808d1e06409facae61f9c65b4758 |
| ulb | LightGBM | 0.001112/0.000000 | 0.001112/0.000079 | isotonic | 0.020382952439777644 | 0.9999999999999999 | 592b75bce08a48f1bee3a1cb55fbf399 |

## Selection limits

Among exportable models, LightGBM ranks first by test AP, with within-arm savings as tie-breaker. XGBoost leads the remaining families. Selection on test makes these estimates exploratory. A later independent time window is needed before promotion.

Paired percentile bootstrap with 1,000 row resamples gives a 95% interval of [0.106725, 0.130185] for champion minus logistic AP and [-45488.36, -8451.24] USD for logistic minus champion policy loss. Champion policy loss minus logistic policy loss is +26593.50 USD. The interval conditions on the selected models and assumes independent transactions. Repeated cards and temporal dependence can narrow it artificially.

ULB uses V1 to V28 and Amount in its own stress model. It has no card or device keys. At 0.5 the model caught 42 frauds with 2195 false alerts. After calibration and policy selection it caught 0 with 0 false alerts. ULB Amount is treated as nominal USD for this simulation.

The ULB policy misses all 52 held-out frauds. Reject it for deployment even though its simulated cost falls. The weighted model has zero recall at 1% FPR. Retain this failure as a stress result. Future comparisons need a fresh period.

## Out-of-time weekly stability

Elapsed week zero starts at the first held-out event. The last bucket can be partial. ULB spans less than one week.

| Dataset | Arm | Week | Rows | Positives | Raw AP | Change from week 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ieee-cis | Logistic | 0 | 21975 | 675 | 0.087680 | +0.000000 |
| ieee-cis | Logistic | 1 | 20656 | 633 | 0.064895 | -0.022785 |
| ieee-cis | Logistic | 2 | 20508 | 720 | 0.065067 | -0.022613 |
| ieee-cis | Logistic | 3 | 17818 | 736 | 0.132423 | +0.044743 |
| ieee-cis | Logistic | 4 | 7624 | 319 | 0.117917 | +0.030236 |
| ieee-cis | LightGBM | 0 | 21975 | 675 | 0.182309 | +0.000000 |
| ieee-cis | LightGBM | 1 | 20656 | 633 | 0.194382 | +0.012072 |
| ieee-cis | LightGBM | 2 | 20508 | 720 | 0.220676 | +0.038366 |
| ieee-cis | LightGBM | 3 | 17818 | 736 | 0.227376 | +0.045066 |
| ieee-cis | LightGBM | 4 | 7624 | 319 | 0.180906 | -0.001403 |
| ieee-cis | XGBoost | 0 | 21975 | 675 | 0.184640 | +0.000000 |
| ieee-cis | XGBoost | 1 | 20656 | 633 | 0.186414 | +0.001774 |
| ieee-cis | XGBoost | 2 | 20508 | 720 | 0.225405 | +0.040765 |
| ieee-cis | XGBoost | 3 | 17818 | 736 | 0.215011 | +0.030372 |
| ieee-cis | XGBoost | 4 | 7624 | 319 | 0.183809 | -0.000831 |
| ieee-cis | CatBoost | 0 | 21975 | 675 | 0.158112 | +0.000000 |
| ieee-cis | CatBoost | 1 | 20656 | 633 | 0.167073 | +0.008961 |
| ieee-cis | CatBoost | 2 | 20508 | 720 | 0.210224 | +0.052112 |
| ieee-cis | CatBoost | 3 | 17818 | 736 | 0.201756 | +0.043644 |
| ieee-cis | CatBoost | 4 | 7624 | 319 | 0.191331 | +0.033219 |
| ieee-cis | SMOTE-LightGBM | 0 | 21975 | 675 | 0.127104 | +0.000000 |
| ieee-cis | SMOTE-LightGBM | 1 | 20656 | 633 | 0.120049 | -0.007055 |
| ieee-cis | SMOTE-LightGBM | 2 | 20508 | 720 | 0.131998 | +0.004894 |
| ieee-cis | SMOTE-LightGBM | 3 | 17818 | 736 | 0.183120 | +0.056016 |
| ieee-cis | SMOTE-LightGBM | 4 | 7624 | 319 | 0.131959 | +0.004855 |
| ieee-cis | AE-LightGBM | 0 | 21975 | 675 | 0.189870 | +0.000000 |
| ieee-cis | AE-LightGBM | 1 | 20656 | 633 | 0.193752 | +0.003882 |
| ieee-cis | AE-LightGBM | 2 | 20508 | 720 | 0.222209 | +0.032339 |
| ieee-cis | AE-LightGBM | 3 | 17818 | 736 | 0.233651 | +0.043781 |
| ieee-cis | AE-LightGBM | 4 | 7624 | 319 | 0.192534 | +0.002665 |
| ulb | LightGBM | 0 | 42724 | 52 | 0.015405 | +0.000000 |
