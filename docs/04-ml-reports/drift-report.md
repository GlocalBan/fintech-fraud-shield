# IEEE-CIS chronological replay · Release v1.2

Primary **DualONNX** · policy_version `1.1` · PROMOTE_CHAMPION · non_gating_while_hold = false.

All 88,581 held-out events, in four equal elapsed-time intervals. Tied timestamps stay together. Observed first and last seconds are shown. The fixed reference is the later Validation subwindow (40,380 rows). The gap before Holdout is 259,249 s.

The replay uses cached scores from the locked pass and manifest-verified USD feature vectors. Reference scores use the corresponding serving bundle. This is offline distribution monitoring. The internal live-stream test uses a separate report.

Frozen 12-column schema `fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07`. Float32 vs float64 amount identity on the full reference file gave PSI = 0.0, KS p = 1.0.

| Window | Event seconds | Rows | Schema | Max missing delta (pp) | Max velocity KS | Max zero-rate delta (pp) | log1p(amount) PSI | Amount KS p | Score KS |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1 | 13151880..13816672 | 23,725 | PASS | 2.8904 | 0.062957 | 4.2110 | 0.001889 | 0.0007195 | 0.009205 |
| W2 | 13816752..14481468 | 22,358 | PASS | 2.3913 | 0.080805 | 7.1547 | 0.004596 | 0.002817 | 0.040432 |
| W3 | 14481550..15145773 | 22,604 | PASS | 4.1579 | 0.063014 | 6.0926 | 0.003867 | 0.003491 | 0.020328 |
| W4 | 15146326..15811131 | 19,894 | PASS | 0.2608 | 0.019126 | 1.9126 | 0.002260 | 0.008789 | 0.020929 |

Missingness includes imputation sentinels. Maxima are absolute. Zero velocity includes legitimate cold starts. Amount PSI uses fixed log1p reference deciles with ties merged and a 1e-6 probability floor. KS is the two-sample statistic except for the Evidently amount p-value. Score KS is informational and cannot establish fraud accuracy.

## Per-feature trajectory

Deltas are current minus reference in percentage points. Each velocity cell shows KS / zero-rate delta.

| Feature | W1 | W2 | W3 | W4 |
|---|---:|---:|---:|---:|
| TransactionAmt | +0.000 | +0.000 | +0.000 | +0.000 |
| ProductCD | +0.000 | +0.000 | +0.000 | +0.000 |
| card1 | +0.000 | +0.000 | +0.000 | +0.000 |
| addr1 | -0.949 | +2.391 | +0.752 | -0.261 |
| P_emaildomain | +2.890 | +1.083 | +4.158 | +0.054 |
| card_tx_count_1h | 0.03544 / -3.544 | 0.04298 / -4.298 | 0.06093 / -6.093 | 0.01913 / -1.913 |
| card_tx_count_24h | 0.05807 / -4.211 | 0.04171 / -2.628 | 0.05585 / -3.543 | 0.00608 / -0.414 |
| card_amount_sum_1h | 0.03663 / -3.544 | 0.04298 / -4.298 | 0.06301 / -6.093 | 0.01913 / -1.913 |
| card_amount_sum_24h | 0.06296 / -4.211 | 0.04179 / -2.628 | 0.06174 / -3.543 | 0.01014 / -0.414 |
| device_tx_count_1h | 0.00420 / +0.088 | 0.06990 / -6.947 | 0.04601 / -4.593 | 0.00924 / -0.924 |
| device_tx_count_24h | 0.01620 / +0.613 | 0.08080 / -7.155 | 0.06288 / -4.515 | 0.01252 / -0.703 |
| device_distinct_cards_24h | 0.01285 / +0.613 | 0.07388 / -7.155 | 0.04939 / -4.515 | 0.01507 / -0.703 |
