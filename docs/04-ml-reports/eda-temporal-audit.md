# Temporal data audit

**NOT_VERIFIED (raw datasets absent in ml/data/raw/)**

| Dataset | Expected file | Data verified |
| --- | --- | --- |
| IEEE-CIS | `train_transaction.csv` | No |
| ULB | `creditcard.csv` | No |

Run `uv run --group ml python -m ml.src.eda_temporal_audit` with the authorized raw files in place. The script reports transaction and fraud counts, fraud rates, and elapsed event-time ranges. Weekly buckets start at each dataset's first observed event and span seven days. The resulting rates describe label imbalance over time. They do not measure model decay or drift.

Use IEEE-CIS to evaluate the contracted features. Use ULB to stress-test class imbalance with its own available inputs. ULB supplies elapsed time and labels, with no equivalent of the contract's card and device keys.
