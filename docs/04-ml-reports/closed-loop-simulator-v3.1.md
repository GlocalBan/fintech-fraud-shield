# Closed-loop delayed feedback · v3.1

**L2_TEST_PROOF (Offline Closed-Loop Simulation)** applies to every result below. No production impact or promotion is established.
Reproduce with `uv run --frozen --all-groups python -m ml.src.closed_loop_sim --markdown`.
Omit `--markdown` for full-precision JSON on stdout. Seed 42. Tables round for display.

| Input | SHA-256 |
|---|---|
| `ml/data/processed/v22/replay.npz` | `cacd7999d4a084c117c1cec4f2e3f9e0f909a7db1f3c3be1f3886cf53cb76b7a` |
| `ml/data/processed/v20/development.parquet` | `d67f174868b0227af417560cd20ea58373a1d5696f9d23025f8f30095b4ccd9c` |
| `ml/configs/closed_loop_sim.yaml` | `e0cc26d7bc33db29c09503fae2825e95c9d3175515f5e6ed8c876221b5f732d2` |

| ID | Study criterion | Verdict |
|---|---|---|
| H1 | Naive prevalence understates risk. Oracle error <1 pp at all horizons and joint error <1.5 pp from day 30. | PASS |
| H2 | Trust region bounds steps and reduces step variance, price variance and total variation. | PASS |
| H3 | At +0.10 log odds, detection reaches 80% with null family FAR at most 5%. | FALSIFIED |
| H4 | Uncapped exploration exceeds service capacity. The budget holds and lowers peak backlog. | PASS |
| H5 | Proxy rho reaches 0.85 and refits lower mean daily loss across the three nonzero ages. | PASS |

H5 is exploratory. S4b uses an uncalibrated depth-5 research tree with expanding training windows.
The paired 95% USD intervals cross zero at two of three nonzero ages (14 and 42 days).
The average saving does not establish a consistent benefit. Model 4 retains 0.5 credit.

## S1 · Fixed nominal replay and delayed observations

Only S1 reads the sealed prediction archive. Frozen v1.2 probabilities enter policy v1.1 in archive order.
The per-event Lua recurrence uses the final REVIEW indicator. Synthetic replay IDs drive 3% exploration
of eligible model blocks. No historical rules or production assignments are reconstructed.
The review clock releases audited outcomes after one day. Legitimate approvals settle exactly at day 30.
Fraudulent approvals settle at the later of day 30 and an exponential draw with mean 30 days.
Blocks remain structurally censored. Each event enters at most one stream.
Only feedback strictly before the decision time is visible. Counts stop at the last event.
The learner stays frozen. Queue price adapts, labels never feed model selection.
USD uses final benchmark labels with the policy cost matrix and no queue penalty.
Daily CP@100 and NCP@100 average card-level hits divided by available slots and attainable hits respectively.
Each day uses max score and max label per (card1, addr1). Missing denominators yield NO_EVIDENCE.

| n | reviews | explored | usd | early_positive | mature_positive | eligible | early | mature | blocked | pending | price | cp | ncp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 88581 | 15250 | 0 | 242277.58 | 1161 | 36 | 23 | 14711 | 2557 | 689 | 70624 | 1.7050728 | 0.26677419 | 0.44023604 |

### H1 · Synthetic right-censoring control

Independent panel of 100,000 draws, risk 0.1, positive delay exponential with known mean 30 days.
The likelihood uses p times the delay density for observed positives and 1 - p + p times survival otherwise.
The oracle divides observed prevalence by the known delay CDF. The legacy corrected and nll fields
refer to this control. The joint fit minimizes mean negative log likelihood over logit risk and log rate
using only observation flags and elapsed times. Both NLL columns exclude structural censoring.
At day 7, the observed fraction mostly identifies the product of incidence and rate. Limited information
about delay curvature increases sampling variance. Days 30 and 60 reveal more of the delay distribution,
so the joint recovery criterion applies only at those longer horizons.

| days | truth | naive | corrected | nll | oracle_corrected | joint_p | joint_mean_days | joint_nll |
|---|---|---|---|---|---|---|---|---|
| 7 | 0.09916 | 0.02081 | 0.099994986 | 0.14167057 | 0.099994986 | 0.19373289 | 61.600967 | 0.14165816 |
| 14 | 0.09916 | 0.03766 | 0.10098927 | 0.2595246 | 0.10098927 | 0.10634121 | 32.023625 | 0.25952325 |
| 30 | 0.09916 | 0.06225 | 0.09847805 | 0.44187321 | 0.09847805 | 0.093854192 | 27.562063 | 0.441854 |
| 60 | 0.09916 | 0.08541 | 0.098778172 | 0.62850416 | 0.098778172 | 0.098734165 | 29.957285 | 0.62850414 |

### H2 · Synthetic backlog feedback

Ten cycles of four ticks offering 40 requests each followed by six idle ticks. USD 100, risk 0.065 to 0.104.
Service capacity 20 per tick, backlog target 10. After arrivals and service, the remaining backlog
sets the next price with gain 0.25 and bounds [0,15].
The clipped arm also caps each change at 0.05. Variance refers to increments, variation sums absolute changes.
Compare peak backlog and volume served alongside price stability.

| arm | variance | variation | price_variance | max_step | peak | served | final |
|---|---|---|---|---|---|---|---|
| unclipped | 0.032704297 | 14.5375 | 0.1285375 | 0.7 | 66 | 1130 | 0 |
| clipped | 0.0022756875 | 4.8 | 0.064995797 | 0.05 | 80 | 1385 | 0 |

## S2 · H3 conditional drift sensitivity

Fixed 16-column features, scores and decisions on synthetic exploration reviews. Baseline risk 0.30.
Each shift uses 1000 paired-seed repetitions, one reference panel per repetition and
three fresh panels of 400 early audits. Every shift and look checks the full seven-proxy evaluator on the first
draw. Further draws reuse its identical operational Fisher test with only labels changing.
Bonferroni threshold 0.025/3 per look. Power counts any detection, null power is the family FAR.
Delay is the mean first detecting look among detections. Static breaches cover feature, score/action
and disagreement signals. The independent propensity control samples 3% of eligible events.
HT estimates positive mass per eligible event with inverse 0.03 or inverse 0.05 after clipping.
These are unnormalized estimates to expose clipping bias. Hájek normalization cancels constant weights.

| shift | power | far | delay | static_breaches | target | ht_clipped | ht |
|---|---|---|---|---|---|---|---|
| 0 | 0.023 | 0.023 | 2.2173913 | 0 | 0.3 | 0.182 | 0.30333333 |
| 0.05 | 0.027 | NO_EVIDENCE | 2.037037 | 0 | 0.31060383 | 0.1871 | 0.31183333 |
| 0.1 | 0.055 | NO_EVIDENCE | 1.8727273 | 0 | 0.32141037 | 0.19375 | 0.32291667 |
| 0.2 | 0.19 | NO_EVIDENCE | 1.7473684 | 0 | 0.34359872 | 0.20735 | 0.34558333 |
| 0.4 | 0.767 | NO_EVIDENCE | 1.4341591 | 0 | 0.39000342 | 0.236 | 0.39333333 |

## S3 · H4 defensive capacity and queue resilience

30 ticks of 2,000 synthetic model blocks at USD 1–150 per tick, service capacity 20 reviews per tick.
Only the exploration queue is measured. The capped arm stops sampling after 60 reviews.
Drain ticks assume no new demand. A spent budget removes observation support for the remaining blocks.

| arm | explored | peak | served | remaining | drain_ticks |
|---|---|---|---|---|---|
| uncapped | 1823 | 1223 | 600 | 1223 | 62 |
| capped | 60 | 40 | 60 | 0 | 0 |

Action probability and eventual label support are conditional on the pre-draw budget.
Counts aggregate event-level assignments. Zero support excludes a cell from off-policy inference.

| arm | action | explored | p_action | p_observe | count |
|---|---|---|---|---|---|
| uncapped | REVIEW | True | 0.03 | 0.03 | 1823 |
| uncapped | BLOCK | False | 0.97 | 0.03 | 58177 |
| capped | REVIEW | True | 0.03 | 0.03 | 60 |
| capped | BLOCK | False | 0.97 | 0.03 | 1446 |
| capped | BLOCK | False | 1 | 0 | 58494 |

## S4a · H5 business proxy check

6,000 synthetic transactions. Mix weight shifts scores toward a permutation of risk.
The underconfident arm scales risk by 0.1. Both costs use identical simulated outcomes.
Offline decisions have zero penalty. Closed-loop decisions use the Lua price.
Spearman rho = 0.96428571. **mix 0.0** ranks higher by AP yet costs more under queue feedback than **mix 0.1**.

| name | ap | offline_usd | closed_usd |
|---|---|---|---|
| mix 0.0 | 0.27192405 | 41857.298 | 52232.588 |
| mix 0.1 | 0.27087603 | 42354.487 | 51867.058 |
| mix 0.25 | 0.26332763 | 42840.878 | 53140.276 |
| mix 0.5 | 0.20846951 | 44778.857 | 59206.679 |
| mix 0.75 | 0.13856816 | 48437.589 | 68940.314 |
| mix 1.0 | 0.1034616 | 61298.115 | 82614.756 |
| underconfident | 0.27192405 | 85699.672 | 85699.672 |

## S4b · H5 age curve on development only

Both arms use a depth-5 decision tree with minimum leaf size 200, the same seed, amount and 11 history features.
Training uses an expanding prefix strictly before evaluation minus 30 days of assumed maturity and 259,200 s
of embargo. The fixed tree stays at the first fit. Refits occur every 14 days. Age is days since first fit.
No Holdout input enters these fits or evaluations. The comparison measures the schedule including the extra
history available to refits. It cannot isolate drift from training sample size.

| age | start | end | n | days | fixed_end | updated_end |
|---|---|---|---|---|---|---|
| 0 | 6912000 | 8121578 | 47488 | 14 | 4060777 | 4060777 |
| 14 | 8121600 | 9331179 | 43952 | 14 | 4060777 | 5270398 |
| 28 | 9331200 | 10540797 | 42897 | 14 | 4060777 | 6479999 |
| 42 | 10540800 | 11750391 | 41241 | 14 | 4060777 | 7689592 |

Daily means on identical future blocks. AP is average precision (PR-AUC), CP and NCP use k=100,
ECE uses 15 bins and USD is total daily loss under the same zero-penalty policy.
Mean daily USD difference across nonzero ages (updated minus fixed) = -29.108000.

| age | arm | ap | cp | ncp | ece | usd |
|---|---|---|---|---|---|---|
| 0 | fixed | 0.10950753 | 0.23857143 | 0.34188254 | 0.010877346 | 11026.191 |
| 0 | updated | 0.10950753 | 0.23857143 | 0.34188254 | 0.010877346 | 11026.191 |
| 14 | fixed | 0.11698747 | 0.25428571 | 0.36018147 | 0.0095178505 | 10496.621 |
| 14 | updated | 0.12090011 | 0.23428571 | 0.33071607 | 0.0084858568 | 10468.51 |
| 28 | fixed | 0.14214694 | 0.26428571 | 0.3531525 | 0.016372363 | 11925.526 |
| 28 | updated | 0.16766146 | 0.27571429 | 0.36731907 | 0.012901087 | 11673.349 |
| 42 | fixed | 0.12265458 | 0.23785714 | 0.36474503 | 0.01158639 | 9271.4646 |
| 42 | updated | 0.12697902 | 0.215 | 0.33023877 | 0.010914524 | 9464.4283 |

Paired 95% percentile intervals for updated minus fixed, 1,000 resamples of whole days per period.
Intervals are exploratory with 14 blocks per period and no correction for multiple metrics.

| age | ap | cp | ncp | ece | usd |
|---|---|---|---|---|---|
| 0 | [0, 0] | [0, 0] | [0, 0] | [0, 0] | [0, 0] |
| 14 | [-0.00818693, 0.0161409] | [-0.0392857, -0.00355357] | [-0.0555677, -0.00604199] | [-0.00261632, 0.000424212] | [-173.505, 111.991] |
| 28 | [0.0065002, 0.0455789] | [-0.00144643, 0.025] | [-0.00252426, 0.0309079] | [-0.00484417, -0.00202758] | [-471.205, -40.0894] |
| 42 | [-0.0112202, 0.020155] | [-0.04, -0.00428571] | [-0.0589283, -0.00796008] | [-0.00216115, 0.00085674] | [-56.4663, 427.959] |

## Evidence limits

Model 2 remains 0. Model 4 retains the existing 0.5 audit credit. The complete exploration suite requires
Docker-backed services and Compose checks excluded from this offline run. The audit hook remains unchanged.
All five production observation gaps remain NOT_VERIFIED.

- Mature chargebacks and proxy agreement with independent monetary losses
- At least 312 independently audited exploration outcomes
- Long-run review costs, queue demand and financial outcomes
- Population coverage and distributional impact
- Operational upstream, model-age, SLO and skew alerting

No IPS or DR inference extends to structurally blocked actions without support.
