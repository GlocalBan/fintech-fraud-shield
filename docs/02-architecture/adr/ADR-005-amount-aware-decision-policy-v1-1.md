# ADR-005 · Amount-aware decision policy v1.1

**Status** · Accepted for Stage 5. Policy v1.1 remains in effect for v2.2.1. [ADR-007](ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) records the active and shadow models. The [latency report](../../03-performance/latency-benchmark-report.md) covers the separate serving gate.

## Decision

For calibrated fraud probability p and non-negative exposure A in USD, minimize the following conditional expected costs. Hard rules are evaluated in ascending priority and rule ID order. The first match takes precedence. The ML recommendation is retained for audit.

| Action | Legitimate | Fraud | Expected cost |
| --- | ---: | ---: | --- |
| APPROVE | 0 | A | pA |
| REVIEW | 5 | 4 + 0.20A | 4 + (1 − p) + 0.20pA |
| BLOCK | 25 | 0 | 25(1 − p) |

In v1.0 review had zero cost on fraud and cost less than blocking on legitimate transactions. An optimized global block threshold approached 1. Under v1.1 a review costs USD 4 in operations, adds USD 1 friction on a legitimate transaction and misses an assumed 20% of fraud exposure. These are policy assumptions. Validate them against delayed outcomes and review costs before rollout.

The pairwise intersections, in audit order, are `5/(1 + 0.8A)`, `20/(24 + 0.2A)` and `25/(25 + A)`. The second fraction stays strictly between 0 and 1 for positive A. REVIEW has a non-empty optimal interval when `5(24 + 0.2A) < 20(1 + 0.8A)`, or `A > 100/15`. Up through USD 6.66 use the direct APPROVE/BLOCK boundary. At USD 6.67 the REVIEW interval already exists. Equality favors BLOCK, then REVIEW, then APPROVE. The scalar and batch implementations share the same algebra.

## Evaluation protocol

- Reuse IEEE-CIS LightGBM and XGBoost weights. Fit missing Logistic and ULB models on Train using the existing hyperparameters on CPU. Keep WAVE_03 chronology, encoders and embargo. The stored chronological offsets are specific to these datasets.
- Split Validation at its median row timestamp. Purge the inner training tail by the dataset embargo. Compare raw, Platt on raw probability, and slope-limited isotonic on the later validation window. Rank lexicographically by empirical loss, Brier, log-loss, 15-bin ECE and count of out-of-bounds slices. Refit the selected mapping on Validation and freeze both datasets together. Persist the digest before scoring.
- Fit v1.0 reference thresholds separately on Validation under the historical matrix. Compare v1.0 and v1.1 as distinct cost assumptions. Compare models within v1.1 for the financial gate. No rules are enabled in this offline comparison.
- Require a positive lower bound for the paired PR-AUC improvement over Logistic on IEEE-CIS, lower v1.1 loss than both baselines, nonzero BLOCK, action rates inside bounds and both parity checks. XGBoost remains the preassigned shadow. ULB and slice warnings are diagnostic.
- Proposed operational guardrails are BLOCK 0.01%–5%, REVIEW at most 20%, and a calibration ratio warning outside [0.5, 2]. Empty or zero-fraud slices have undefined bias. These limits were set before scoring and need operations sign-off.

## Serving and rollback

Both roles use the request amount before float32 conversion and their own post-ONNX mapping. Legacy thresholds remain readable for compatibility. The primary prediction and `_policy` audit share the existing outbox write. The asynchronous prediction and `_shadow` audit share one separate SQL statement. Retry responses and Kafka records omit the internal audit keys. SHAP describes the tree margin only on final REVIEW or BLOCK.

Deploy the policy, application and paired model bundles together. Roll back the release as a unit to restore the earlier cost semantics. Swapping model roles alone leaves policy v1.1 active. No state machine, database migration, feature hash or public API schema changes are required.

See the [model card](../../04-ml-reports/model-card.md) for results and limitations.
