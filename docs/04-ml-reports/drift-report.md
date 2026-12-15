# Drift monitoring - PROMOTE_CHAMPION

policy_version = `1.1` · promotion_status = `PROMOTE_CHAMPION`

Synthetic live replay drill (4 cards, 2 devices, repeated observations). Descriptive only, not production evidence - 40 consumed events vs 88581 IEEE-CIS holdout rows.
Champion baseline - schema_hash `fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07` - Evidently 0.7.23.

## Schema, missingness and entity velocity

Delta missing is current minus reference in percentage points. Missing includes non-finite values and metadata imputation sentinels. The zero-rate delta counts velocity defaults separately, including legitimate cold starts. KS D uses finite observations.

| Model input | Delta missing (pp) | Delta zero (pp) | Velocity KS D |
|---|---:|---:|---:|
| `TransactionAmt` | +0.00 | n/a | n/a |
| `ProductCD` | +0.00 | n/a | n/a |
| `card1` | +0.00 | n/a | n/a |
| `addr1` | +14.51 | n/a | n/a |
| `P_emaildomain` | -18.10 | n/a | n/a |
| `card_tx_count_1h` | +0.00 | -64.53 | 0.6898 |
| `card_tx_count_24h` | +0.00 | -31.65 | 0.3715 |
| `card_amount_sum_1h` | +0.00 | -64.53 | 0.6485 |
| `card_amount_sum_24h` | +0.00 | -31.65 | 0.3179 |
| `device_tx_count_1h` | +0.00 | -82.16 | 0.8216 |
| `device_tx_count_24h` | +0.00 | -80.27 | 0.8027 |
| `device_distinct_cards_24h` | +0.00 | -80.27 | 0.8027 |

## Monetary drift

The USD reference passed SHA-256, schema, order and dtype checks. Both samples use float64 before log1p.

PSI on log1p(amount) = **1.7040** using reference deciles (ties merged, probability floor 1e-6). Evidently ValueDrift KS p-value = 0.024077.

## Score drift - informational only

Calibrated score KS D = 0.6097. `non_gating_while_hold: false`. No threshold update or promotion. These distribution comparisons do not measure fraud accuracy. Delayed v1.1 labels use observed_label and label_observed_at in the sink.
