# IEEE-CIS scoring model card

**Decision for WAVE_03** • Candidate for shadow evaluation. Hold production promotion.

LightGBM (champion) and XGBoost (challenger) rank first and second by raw test average precision among directly exportable tree families. The autoencoder stack scored higher at 0.205292 but requires an extra input that the frozen 12-column serving contract does not supply. The ULB stress model is separate and must never receive live requests.

## Evidence and limits

| IEEE-CIS test metric | LightGBM | XGBoost | Logistic |
|---|---:|---:|---:|
| PR-AUC before calibration | 0.200393 | 0.199781 | 0.082349 |
| Recall at 0.5% FPR | 0.099254 | 0.099578 | 0 |
| Recall at 1% FPR | 0.159260 | 0.157963 | 0 |
| Calibrated Brier | 0.030509 | 0.030571 | 0.032873 |
| Calibrated ECE (15 bins) | 0.002090 | 0.001872 | 0.005890 |
| Policy loss (USD) | 257,240.95 | 270,759.67 | 230,647.45 |

On 88,581 test transactions, LightGBM caught 2,364 of 3,083 frauds and generated 28,811 false alerts. It saves USD 324,185.74 against its own raw 0.5 blocking rule but costs USD 26,593.50 more than calibrated logistic regression. The paired 95% bootstrap estimates an AP gain of 0.10673 to 0.13018 and an excess cost of USD 8,451.24 to 45,488.36. Check review capacity, real costs, segment performance and a later unseen time window before promotion. The ULB policy missed all 52 held-out frauds.

Train-only ordinal dictionaries assign ranks to nominal categories. DeviceInfo hashes can group unrelated users with similar devices. These proxies, the assumption that all historical rows were accepted, and the absence of observed review outcomes limit external validity. Weekly champion AP ranges from 0.180906 to 0.227376. See the [data audit](eda-temporal-audit.md) and [ablation study](imbalance-ablation-study.md) for elapsed splits, costs, model families, run IDs and sampling assumptions.

## Calibration and parity

Fit sigmoid and isotonic on validation only. Compare Brier then ECE. Both exported models use isotonic. The first full parity audit found interpolation errors above 1e-5 on 16 champion and 26 challenger rows even though the 1,000-row sample passed. The final validation fit limits interpolation gain to 10. The same test period informed family selection and this numerical correction, so estimates are exploratory.

Use the exact feature order and dictionaries in metadata. Convert one float32 tensor named `features` with shape [N,12] into `probabilities` with shape [N,2]. Pass column 1 through its role's calibrator once. The champion review threshold is 0.028433194177211355 and the block threshold is 0.9999999999999999. Compare in float64. The v1 cost matrix makes review less costly than blocking a legitimate transaction and treats both as equally effective on fraud. The high block threshold follows directly from this assumption.

| CPU serving check | Champion | Challenger |
|---|---:|---:|
| Maximum raw difference, 1,000 rows | 2.60e-7 | 8.94e-8 |
| Maximum calibrated difference, 1,000 rows | 1.03e-6 | 2.99e-7 |
| Maximum calibrated difference, 88,581 rows | 1.49e-6 | 1.79e-6 |
| Policy changes after conversion | 0 | 0 |

TreeSHAP uses eight train backgrounds and returns the three largest absolute contributions with signed raw-margin values on REVIEW and BLOCK. These describe the tree score before calibration. They do not establish causality.

## Reproduction

Use Python 3.14 and the locked dependency groups. On the Windows training host set UV_CACHE_DIR, TEMP and TMP to directories on the workspace drive under ml/data/processed before installation. Provide the authorized CSVs under ml/data/raw/ieee-cis and ml/data/raw/ulb. Start local MLflow on port 5000. GPU training may vary. The parity suite requires generated artifacts and the local reference predictions.

```powershell
uv sync --all-groups --locked
python -m ml.src.eda_temporal_audit
python -m ml.src.train_benchmark
python -m ml.src.export_onnx
python -m pytest -v tests/
```

Use the synchronized virtual environment for Python commands. Model artifacts and data stay outside Git. Rebuild both roles together and verify metadata against the frozen hash before loading trusted local artifacts.
