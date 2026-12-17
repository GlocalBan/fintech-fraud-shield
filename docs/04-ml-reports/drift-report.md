# IEEE-CIS chronological replay · WAVE_12 · v2.2.0

**Applicability to v2.2.1.** [PR-15](../../CHANGELOG.md) retained the same [model pair](../../backend/app/ml/release.json). The observations below belong to the v2.2.0 replay. The authorization patch did not trigger a new Holdout evaluation.

Active **DualONNX-1D v1.2.0** via 16 → 12 projection · Shadow **TriONNX v2.2.0** · policy_version `1.1` · `HOLD_MODEL_PROMOTION` · non_gating_while_hold = True.

All 88,581 held-out events, in four equal elapsed-time intervals. Tied timestamps stay together. Observed first and last seconds are shown. The fixed reference is the later Validation subwindow (40,380 rows). The gap before Holdout is 259,249 s.

The replay uses cached scores from the locked pass and manifest-verified USD feature vectors. Reference scores use the corresponding serving bundle. This is offline distribution monitoring. The internal live-stream test uses a separate report.

Frozen 16-column schema `0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140`. Float32 vs float64 amount identity on the full reference file gave PSI = 0.0, KS p = 1.0.

| Window | Event seconds | Rows | Schema | Max missing delta (pp) | Max velocity KS | Max zero-rate delta (pp) | log1p(amount) PSI | Amount KS p | Score KS |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 | 13151880..13816672 | 23,725 | PASS | 2.8904 | 0.062957 | 4.2110 | 0.001889 | 0.0007195 | 0.009205 |
| W2 | 13816752..14481468 | 22,358 | PASS | 2.3913 | 0.085835 | 8.5835 | 0.004596 | 0.002817 | 0.040432 |
| W3 | 14481550..15145773 | 22,604 | PASS | 4.1579 | 0.078959 | 7.8959 | 0.003867 | 0.003491 | 0.020328 |
| W4 | 15146326..15811131 | 19,894 | PASS | 0.2608 | 0.019126 | 1.9126 | 0.002260 | 0.008789 | 0.020929 |

Missingness includes imputation sentinels. Maxima are absolute. Zero velocity includes legitimate cold starts. Amount PSI uses fixed log1p reference deciles with ties merged and a 1e-6 probability floor. KS is the two-sample statistic except for the two-sided SciPy amount p-value. Score KS is informational and cannot establish fraud accuracy.

## Fourth leg · realized calibration of the active Champion

The distribution checks above cover input quality and history, amounts and scores. The fourth leg uses final IEEE-CIS labels. ECE measures overall calibration. Bias divides the predicted fraud mass at USD 500 and above by the observed number of frauds there. A ratio outside [0.85, 1.15] triggers a diagnostic alert. A zero denominator is inconclusive.

| Window | Rows ≥ 500 | Frauds ≥ 500 | Realized ECE | Bias ≥ 500 | Alert | Policy v1.1 loss USD |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| W1 | 1,020 | 39 | 0.007255 | 1.133759 | No | 60,466.734 |
| W2 | 868 | 44 | 0.009229 | 0.889836 | No | 55,162.924 |
| W3 | 924 | 53 | 0.005408 | 0.815292 | Yes | 60,056.846 |
| W4 | 938 | 82 | 0.006503 | 0.571226 | Yes | 66,353.264 |

The largest score KS distance was 0.040432 in W2. High-amount underprediction appeared later despite low overall ECE. These diagnostics do not authorize a model switch.

**Positivity / overlap.** `selective_ips` requires a nonzero probability of observing outcomes in every target group.
If a deterministic BLOCK policy censors an entire group, clipping IPS weights cannot recover its outcomes.
Exploration traffic with observed labels would be needed to estimate risk in that group.

## Separate forward response experiment · W3 → W4

IEEE-CIS provides final labels without observation timestamps. The [simulation](../../ml/src/drift_monitor.py) admits a source label only if its assumed availability is strictly before the first event in the next window. It uses the shared [Smooth fit](../../ml/src/evaluate_v2_2.py) on active scores and amounts from that source alone. Target outcomes never select the intervention.

**Availability at window close.** W1 and W2 were inside the interval. W3 triggered a fit on 22,604 rows assumed labeled by second 15,145,773. W4 started at 15,146,326. No W5 exists to evaluate the W4 alert.

| W4 scenario | ECE | Bias ≥ 500 | Loss USD | Δ USD |
| --- | ---: | ---: | ---: | ---: |
| Static v1.2 | 0.006503 | 0.571226 | 66,353.264 | 0 |
| Recalibrated on W3 | 0.007758 | 0.472883 | 66,595.398 | +242.134 |

The intervention increased loss by **USD 242.134** and worsened both calibration measures. It was never applied to serving or the selection process.

**PSMT 30 days.** With `matured_at = event_time + 30 × 86400`, no preceding window had mature labels at the next window's start. The result is an empty set of interventions. There is no estimated operational effect under this clock. The window-close experiment cannot establish a causal benefit.

## Reproduction and numeric compatibility

```powershell
uv run --locked --all-groups python -W error -m ml.src.drift_monitor --v22
```

The command checks the lock, score receipt, replay checksum, release role and row alignment, then writes `ml/data/processed/v22/drift.json`. It reads cached Holdout scores and computes reference scores on late Validation. The amount test now calls SciPy directly on float64 log amounts. The former drift wrapper called the same two-sample KS test. Replay JSON before and after the change had identical SHA-256 `f29c3f339a513966fda600c3e192e16efa904bf10e8de73fac81f4b99bbc88ae`. The [separate live drill](../../tests/test_stream_replay.py) uses synthetic traffic.

## Per-feature trajectory

Deltas are current minus reference in percentage points. Each velocity cell shows KS / zero-rate delta.

| Feature | W1 | W2 | W3 | W4 |
| --- | ---: | ---: | ---: | ---: |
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
| distinct_devices_per_card_7d | 0.01364 / -0.365 | 0.08583 / -8.583 | 0.07896 / -7.896 | 0.01289 / -0.350 |
| distinct_cards_per_email_24h | 0.02366 / +1.138 | 0.03143 / +3.143 | 0.04426 / +4.426 | 0.00962 / -0.057 |
| distinct_cards_per_device_1h | 0.00401 / +0.088 | 0.06947 / -6.947 | 0.04593 / -4.593 | 0.00924 / -0.924 |
| distinct_email_keys_per_card_7d | 0.04638 / -2.934 | 0.02799 / +2.799 | 0.03173 / +3.173 | 0.01307 / -0.310 |

## PR-17 · Phát hiện drift khi nhãn đến trễ

Các bảng trước giữ nguyên số liệu lịch sử. Phần này dùng [fixture tổng hợp](../../tests/test_v3_exploration_and_monitoring.py) và release tạm. [Composite drift](../../ml/src/composite_drift.py) tái sử dụng `amount_metrics` của `drift_monitor.py`. Gọi `evaluate_composite_7proxy_drift(reference, current)` trên hai cửa sổ đã ghép cặp Active và Shadow. Mỗi cửa sổ cần có cùng thứ tự dòng giữa vector, xác suất, hành động, interval, nguồn case và nhãn. Ghi nhãn thiếu bằng NaN. Các ngưỡng dưới đây dùng để chẩn đoán trên fixture.

| Proxy | Đo lường và tín hiệu cần điều tra |
| --- | --- |
| 1. Feature drift | PSI, KS và RBF MMD xấp xỉ trên 128 phân vị cho từng cột trong 16 cột. Gắn cờ khi một thống kê ≥ 0,2. Theo dõi riêng log amount. |
| 2. Score và hành động | Đối chiếu phân phối score, tỷ trọng APPROVE, REVIEW, BLOCK thực phục vụ. Cờ khi score dịch hoặc một tỷ trọng lệch ít nhất 10 điểm phần trăm. |
| 3. Venn-ABERS và residual | So độ rộng p1 − p0. Theo các lát USD <50, [50,100), [100,500), ≥500, đo tỷ lệ dương trừ score trung bình và khoảng cách có dấu tới khoảng xác suất trung bình. Thiếu nhãn trả null. Đây là chẩn đoán theo lát, không bảo đảm coverage của từng nhãn. |
| 4. Bất đồng | So raw_decision với shadow_decision trước exploration. Cờ khi bất đồng tăng ≥10 điểm phần trăm hoặc khoảng cách xác suất tuyệt đối trung bình tăng ≥0,05. |
| 5. Nghiệp vụ | Tách exploration và policy theo độ trễ nhận nhãn <30 ngày. Fisher exact từng nguồn ở mức 0,025 cho hai so sánh trong một lượt. EFW và 3DS là đầu vào tùy chọn. |
| 6. Độ tươi | S(t) = exp(−0,02t), t tính bằng ngày. FRESHNESS_BREACH khi S < 0,80, tức sau khoảng 11,16 ngày. S(30) = 0,548812. NO_EVIDENCE nếu trống. |
| 7. Upstream và điểm mù | Kiểm tra schema hash, feature contract và policy digest. Chỉ đánh dấu giảm điểm mù khi có cả giao dịch exploration và nhãn sớm còn tươi. |

OT dùng tuổi giao dịch có nhãn exploration sớm. Đồng hồ nhãn sớm dùng tuổi của chính nhãn đó. PSMT dùng thời gian từ khi đồng thời đủ 30 ngày kể từ giao dịch và có nhãn. Một mẫu mới chỉ cho biết luồng còn hoạt động. Cần xem cả số lượng, độ đại diện và độ trễ. Không dùng độ tươi của nhãn để kết luận tuổi model còn đạt.

**Kiểm chứng P(Y|X).** Giữ cố định 400 vector, score và hành động. Đổi 200 nhãn exploration từ 0 sang 1, giữ 200 nhãn policy bằng 0. Feature drift không bật cờ, Fisher phát hiện thay đổi riêng ở exploration. Đây là tình huống nhân tạo có tín hiệu mạnh, chưa xác định power đối với drift nhỏ. Những vùng không có overlap vẫn là điểm mù. Các lần kiểm tra lặp lại cần ngân sách lỗi riêng.

**Release tạm.** Bốn cặp dự đoán cho một bất đồng, agreement 0,75, mean absolute score gap 0,07286. Replay 4 × 16 từ outbox có sai số tối đa 0. Một fixture độc lập tiêm 0,001 vào `card_tx_count_1h` trả `CHRONON_SKEW_DETECTED`. Chưa có dữ liệu chargeback 30–60 ngày hay 312 mẫu exploration thật đã kiểm toán. Xem [scorecard](ml-test-score-v3.md) và [ADR-009](../02-architecture/adr/ADR-009-v3-bounded-exploration-7proxy-drift-and-chronon-parity.md).
