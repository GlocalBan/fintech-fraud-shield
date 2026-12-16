# Temporal data audit

The [model card](model-card.md) uses IEEE-CIS as the primary evaluation and ULB as a separate stress test. The totals below precede temporal purging. The [ablation study](imbalance-ablation-study.md) reports the rows retained in each split.

Run `python -m ml.src.eda_temporal_audit` from the project root. Elapsed weeks start at the first event of each dataset. Weekly fraud rates describe the labels, independent of model performance.

| Dataset | Events | Fraud | Rate | First second | Last second |
| --- | ---: | ---: | ---: | ---: | ---: |
| ieee-cis | 590540 | 20663 | 3.499001% | 86400 | 15811131 |
| ulb | 284807 | 492 | 0.172749% | 0 | 172792 |

| Dataset | Elapsed week | Events | Fraud | Rate |
| --- | ---: | ---: | ---: | ---: |
| ieee-cis | 0 | 27596 | 804 | 2.913466% |
| ieee-cis | 1 | 28463 | 717 | 2.519060% |
| ieee-cis | 2 | 35701 | 869 | 2.434105% |
| ieee-cis | 3 | 34906 | 724 | 2.074142% |
| ieee-cis | 4 | 24539 | 889 | 3.622805% |
| ieee-cis | 5 | 20919 | 803 | 3.838616% |
| ieee-cis | 6 | 20564 | 823 | 4.002140% |
| ieee-cis | 7 | 19761 | 862 | 4.362127% |
| ieee-cis | 8 | 21432 | 927 | 4.325308% |
| ieee-cis | 9 | 22534 | 996 | 4.419988% |
| ieee-cis | 10 | 20953 | 880 | 4.199876% |
| ieee-cis | 11 | 20175 | 676 | 3.350682% |
| ieee-cis | 12 | 22391 | 912 | 4.073065% |
| ieee-cis | 13 | 27429 | 884 | 3.222866% |
| ieee-cis | 14 | 21269 | 718 | 3.375805% |
| ieee-cis | 15 | 20891 | 866 | 4.145326% |
| ieee-cis | 16 | 21078 | 1069 | 5.071639% |
| ieee-cis | 17 | 23575 | 833 | 3.533404% |
| ieee-cis | 18 | 19258 | 727 | 3.775055% |
| ieee-cis | 19 | 18572 | 611 | 3.289899% |
| ieee-cis | 20 | 18549 | 639 | 3.444930% |
| ieee-cis | 21 | 21443 | 660 | 3.077928% |
| ieee-cis | 22 | 19811 | 565 | 2.851951% |
| ieee-cis | 23 | 21038 | 729 | 3.465158% |
| ieee-cis | 24 | 19941 | 733 | 3.675844% |
| ieee-cis | 25 | 17752 | 747 | 4.207977% |
| ulb | 0 | 284807 | 492 | 0.172749% |
