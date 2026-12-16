# Fintech Fraud Shield

**WAVE_12 · PR-14 · v2.2.0** · Feature contract `v2.0` · Policy `v1.1` · **HOLD_MODEL_PROMOTION**

API dùng **DualONNX-1D v1.2.0** làm Champion. Mỗi lần scoring tạo một snapshot 16 cột. `FeatureProjectionAdapter` chọn đúng 12 cột cho Champion, còn **TriONNX v2.2.0** chạy shadow bất đồng bộ trên đủ 16 cột. [ADR-007](docs/02-architecture/adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) mô tả cách xác minh artifact, đồng bộ cấu hình và hoàn tác.

Với cùng xác suất gian lận, duyệt một giao dịch 5 USD và một giao dịch 5.000 USD tạo ra mức rủi ro khác nhau. `POST /v1/scoring` tính chi phí kỳ vọng của `APPROVE`, `REVIEW` và `BLOCK`, rồi áp dụng rule và ngưỡng vận hành. PR-AUC đo khả năng xếp hạng. Quyết định triển khai còn phụ thuộc tổn thất, chất lượng hiệu chỉnh và năng lực xử lý hồ sơ.

| IEEE-CIS và vận hành | v1.2.0 | v2.0.0 | v2.1.0 | v2.2.0 |
|---|---:|---:|---:|---:|
| PR-AUC trên 88,581 giao dịch | 0.201642 | 0.207288 | 0.195022 | 0.196999 |
| Card Precision@100 | 76% | 79% | 74% | 77% |
| Loss mô phỏng theo v1.1 (USD) | 242,039.768 | 243,470.814 | 245,574.894 | 249,987.964 |
| Bias Ratio nhóm ≥ 500 USD | 0.795506 | 0.805398 | 1.119126 | 0.970533 |
| Disk-WAL, 25 client, RPS | 93.985 | 69.474 | 264.136 | 267.336 |
| Disk-WAL, 50 client, RPS | 84.377 | 63.011 | 226.466 | 257.496 |
| Kết nối DB cao nhất / trần | 40/40 | 53/72 | 52/72 | 52/72 |

Các hàng ML so sánh từng ứng viên. Các hàng Disk-WAL đo dịch vụ của từng phiên bản. v2.1 dùng LightGBM-1D v2.0 trong môi trường đánh giá. v2.2 dùng đúng cặp Champion và Shadow nêu trên.

Các số tiền là kết quả mô phỏng trên nhãn đã quan sát, chưa phải khoản thu hồi được xác nhận trong vận hành. [Model card](docs/04-ml-reports/model-card.md) và [báo cáo độ trễ](docs/03-performance/latency-benchmark-report.md) mô tả cách đo.

## Kiến trúc từ dữ liệu đến quyết định

```mermaid
flowchart TB
    subgraph Offline["Offline ML và GPU"]
        direction LR
        I["IEEE-CIS"] --> D["DuckDB · lịch sử theo thời điểm"]
        D --> T["Train và Validation có embargo"]
        U["ULB · thử nghiệm riêng"] --> T
        T --> M["LightGBM · XGBoost · TabResNet GPU"]
        M --> V["Hiệu chỉnh và khóa xếp hạng SHA-256"]
        V --> H["Holdout và 7 điều kiện triển khai"]
        H --> B["Hai bundle đã xác minh SHA-256"]
    end
    subgraph API["FastAPI · mục tiêu p95 tuần tự dưới 40 ms"]
        direction LR
        A["POST /v1/scoring"] --> K["Idempotency-Key và card_uid"]
        K --> R["Redis Lua · lease, snapshot 16 cột và token"]
        R --> P["16 → 12 · DualONNX-1D v1.2"]
        P --> F["Policy và Rule Engine"]
        F -->|REVIEW hoặc BLOCK| X["TreeSHAP tổng hợp"]
        F -->|APPROVE| Q["PostgreSQL · COMMIT"]
        X --> Q
        Q --> J["Projection Redis, cập nhật giá và xác nhận SQL"]
        J --> O["Phản hồi API"]
    end
    B --> P
    J -.-> S["TriONNX v2.2 · shadow 16 cột sau commit"]
    R -.-> S
    subgraph Stream["Transactional outbox và streaming"]
        direction LR
        L["Outbox relay"] --> E["Redpanda · transactions.scored"]
        E --> C["Consumer dedup theo event_id"]
        C --> N["PostgreSQL · event sink"]
    end
    Q --> L
    subgraph Drift["Giám sát tách khỏi API"]
        direction LR
        Z["Snapshot feature và tập tham chiếu"] --> W["NumPy và SciPy · PSI, KS, ECE và Bias"]
        W --> Y["Báo cáo drift"]
    end
    N --> Z
    D -.-> Z
    N --> G["OT và nhãn đến trễ"]
    G -.-> U1["Cohort huấn luyện có trọng số"]
    G --> SE["mSPRT · chỉ khuyến nghị"]
    S --> SE
```

- **Giao dịch và retry.** Mỗi task sở hữu một `AsyncSession`. PostgreSQL ràng buộc duy nhất trên `Idempotency-Key` và `external_tx_id`. Cùng key và cùng nội dung trả lại kết quả đã lưu. Xung đột trả `409`. Giao dịch, dự đoán, hồ sơ cần xử lý và outbox commit cùng nhau.
- **Hai trạng thái outbox.** Sau commit, Lua cập nhật lịch sử và SQL ghi `projected`. Relay quản lý `published` sau ACK. Kafka key là `card_uid`, còn `transaction_id` đóng vai trò `event_id` để consumer loại sự kiện trùng.
- **Giải thích và shadow.** Với REVIEW/BLOCK, API lấy ba đóng góp TreeSHAP lớn nhất theo trị tuyệt đối sau khi kết hợp các nhánh theo trọng số. Champion kết hợp LightGBM và XGBoost với trọng số 60/40. Đây là đóng góp trên đầu ra thô. Shadow ghi dự đoán riêng sau commit, không thay đổi quyết định đã trả.
- **Giám sát.** Tiến trình ML riêng ghép event với snapshot lúc scoring. Replay so sánh 88,581 dự đoán đã lưu với 40,380 dòng Validation muộn. Bias của Champion thấp hơn 0.85 ở W3 và W4. Nếu có nhãn ngay khi W3 kết thúc, hiệu chỉnh lại làm loss W4 tăng 242.134 USD. Với PSMT 30 ngày, chưa có nhãn đủ tuổi để fit từ cửa sổ liền trước.

## Bản đồ repository theo 7 giai đoạn ML

```text
fintech-fraud-shield/
├── contracts/             [1] Bài toán, chi phí, schema, OpenAPI và state machines
├── shared/                [1, 3, 5] Feature spec và hàm tính loss dùng chung
├── ml/
│   ├── configs/           [2, 3] Cấu hình dữ liệu, thứ tự feature và embargo
│   └── src/
│       ├── eda_temporal_audit.py   [2] EDA theo tuần và chất lượng nhãn
│       ├── offline_feature_store.py [3] Feature DuckDB theo event time
│       ├── train_benchmark.py       [4] Baseline và so sánh các họ model
│       ├── train_tabresnet_gpu.py   [4] PyTorch CUDA và xuất ONNX
│       ├── graph_data.py            [3] Chuẩn bị dữ liệu trước Holdout
│       ├── venn_abers.py            [5] Hiệu chỉnh khoảng bất định
│       ├── evaluate_v2_2.py         [4, 5] Rolling 3-fold, Smooth và khóa lựa chọn
│       ├── train_rolling_gpu.py     [4] TabResNet theo từng fold
│       ├── evaluate_v2_1.py         [4, 5] Trọng số Train và hiệu chuẩn Validation
│       ├── evaluate_v2_0.py         [5] Calibration, khóa lựa chọn và chấm Holdout
│       ├── pack_serving.py          [5, 6] Đóng gói model và explainer
│       ├── drift_monitor.py         [7] Theo dõi drift và replay
│       ├── label_maturity.py        [7] Cohort theo OT và PSMT
│       └── shadow_msprt.py          [7] So sánh loss tuần tự theo cặp
├── backend/app/
│   ├── feature_store/     [3, 6] Redis Lua và circuit breaker
│   ├── ml/                [6] Registry, ONNX Runtime và attribution
│   ├── services/          [6] Scoring, rule, shadow và vòng đời model
│   └── workers/           [7] Outbox relay và stream consumer
├── infra/                 [6, 7] Dockerfile và Compose
├── scripts/               [3, 6] Static guards, xác minh contract và benchmark
├── tests/                 [1–7] Parity, ACID, race, fault injection và drift
└── docs/                  [1–7] ADR, kết quả thực nghiệm và giới hạn
```

## Dữ liệu, chống rò rỉ và parity

[Temporal audit](docs/04-ml-reports/eda-temporal-audit.md) ghi nhận **875,347 giao dịch**. Hai dataset có schema và tỷ lệ gian lận khác nhau, được chia tập và đánh giá riêng.

| Dataset | Giao dịch | Gian lận | Holdout | Embargo cấu hình |
|---|---:|---:|---:|---:|
| IEEE-CIS · chính | 590,540 | 20,663 (3.499%) | 88,581 | 259,200 s |
| ULB · stress test | 284,807 | 492 (0.173%) | 42,724 | 3,600 s |

Chia theo thời gian tại mốc 70% và 85%, giữ các giao dịch cùng timestamp trong một nhóm. Loại phần cuối Train và Validation để tạo khoảng cách trước tập kế tiếp. Đây là một chronological holdout. Khoảng cách thực đo giữa Validation muộn và Holdout IEEE-CIS là **259,249 s**. Bộ tiền xử lý chỉ fit trên Train. Early stopping và chọn calibrator dùng Validation, có embargo giữa hai cửa sổ.

DuckDB offline và Redis Lua online cùng dùng lịch sử `[t-W, t)`. Event ở biên trái được tính, event cùng thời điểm hoặc đến sau bị loại. [Test temporal leakage](tests/test_temporal_leakage.py) thay đổi dữ liệu tương lai và thêm giao dịch cùng thời điểm. [Test parity](tests/test_online_offline_parity.py) đối chiếu feature với sai số dưới `1e-6`.

[Feature contract v2.0](contracts/feature-contract.json) giữ thứ tự 12 cột cũ, thêm `distinct_devices_per_card_7d`, `distinct_cards_per_email_24h`, `distinct_cards_per_device_1h` và `distinct_email_keys_per_card_7d`. Giữ `device_tx_count_1h`. Tên `distinct_cards_per_device_24h` trỏ đến `device_distinct_cards_24h`. Khóa email ghép domain ASCII đã cắt khoảng trắng và chuyển về chữ thường với `addr1`. Thiếu một trong hai thì bỏ qua liên kết. Mỗi ZSET chứa tối đa 500 giao dịch. Lua trả cờ `cap_hit` khi một ZSET đủ 500 cạnh. Chỉ truy vấn tổng hợp SQL khi có cờ và lịch sử cần được bổ sung. Luồng bình thường vẫn dùng hai lần EVALSHA. Registry từ chối bundle sai schema trước inference và API trả `503`.

```text
0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140
```

## WAVE_12 · Quyết định phát hành

Ba fold theo thời gian có embargo 72 giờ giữa các phần. LightGBM, XGBoost và TabResNet đều được huấn luyện lại trên quá khứ của từng fold. Trong 16 cấu hình, TriONNX 40/40/20 với Smooth 3-Param có `mean(loss) + 0.5 × std(loss)` thấp nhất, đạt 122,549.682 USD. Lựa chọn đã khóa trước lượt chấm Holdout duy nhất của phiên bản này.

Ứng viên đạt 7/7 điều kiện thành phần nhưng loss cao hơn v1.2 ở cả bốn cửa sổ, tổng cộng **7,948.196 USD**. mSPRT báo riêng `KEEP_CHAMPION`. Nhiều phiên bản đã dùng cùng Holdout nên cần thêm một cohort mới để kiểm chứng.

- **Scoring.** Lua đọc feature, giá hàng đợi và `fraud:config:token` cùng lúc. Cache cục bộ có hạn 5 giây. Khi mất token, worker đọc lại PostgreSQL và dùng `SETNX`. Luồng cache hit cần 3 SQL, 2 EVALSHA và 1 advisory lock theo thẻ. Inference và TreeSHAP chạy ngoài transaction.
- **Đồng thời.** 20 request cùng key tạo đúng một giao dịch, dự đoán, hồ sơ, outbox và một lần tăng bộ đếm. Với 20 cập nhật trên cùng version hồ sơ, một lần thành công và 19 lần nhận `409`.
- **Phản hồi nhãn.** `BLOCK` bị loại khỏi cohort. Chế độ `selective_ips` cần xác suất cho phép giao dịch từ nguồn ngoài và nhãn đã quan sát đủ tuổi. Trong thử nghiệm 200 dòng, IPS khôi phục tỷ lệ 25% từ 15% quan sát được. Đây là thử nghiệm tổng hợp.

## WAVE_11 · Kết quả trước đó

Trong 90 cấu hình, LightGBM với γ = 1.5 và `unweighted_2slice` đạt loss Validation thấp nhất. Trọng số theo số tiền chỉ áp dụng cho Train. Hiệu chuẩn dùng Validation không trọng số. Trên Holdout, ứng viên đạt 7/7 gate nhưng loss tăng **3,535.126 USD** so với Champion. mSPRT báo riêng p = 1.0 và cận dưới −0.308507 USD/giao dịch. Giữ `HOLD_MODEL_PROMOTION` và tập tham chiếu drift hiện có.

Scoring dùng ràng buộc duy nhất để phân xử request trùng, `SAVEPOINT` cho nhánh replay và một advisory lock theo thẻ để giữ thứ tự lịch sử. Không còn khóa theo thiết bị hay nhóm email. Khi giao dịch đầu giữ mở, 24/24 thẻ khác cùng thiết bị và gmail.com đã hoàn tất. Ở v2.1, đường thường dùng 4 câu SQL và 2 EVALSHA. Chi tiết có trong [kiểm thử đồng thời](tests/test_hot_path.py).

## WAVE_10 · Kết quả chọn model

Trên Validation IEEE-CIS, ràng buộc đơn điệu làm tăng loss của cả LightGBM và XGBoost. LightGBM-1D đứng đầu sáu ứng viên. TabResNet-MLP huấn luyện trên RTX 4070 Laptop trong 9.811 s, graph ONNX opset 17 chiếm 146,317 byte, sai số logit tối đa 2.62e-6. Sau khi khóa lựa chọn, loss Holdout tăng **1,431.046 USD** so với Champion. Bộ kiểm tra thành phần đạt 7/7 nhưng cận dưới mSPRT là −0.262478 USD/giao dịch, p = 1. ULB dùng 29 biến cho cây và đối chứng rc1 riêng, đạt 6/7. Cả hai đều chưa đủ bằng chứng để promote.

Với Venn-ABERS, policy dùng `p1 / (1 - p0 + p1)`. Khi không có rule ghi đè, giao dịch APPROVE từ 500 USD trở lên chuyển thành REVIEW nếu `p1 - p0 > delta`. Cả hai lựa chọn đã khóa đều dùng 1D nên khoảng chỉ phục vụ giám sát. Xem `X-Fraud-Uncertainty-Width` và các trường `venn_abers_p0`, `venn_abers_p1`, `venn_abers_width` trong dữ liệu giải thích.

## Lịch sử đến v1.2.0 · Từ LightGBM đến DualONNX

| Phiên bản | Model và policy | PR-AUC | CP@100 | ECE | Brier | Loss USD | Kết luận |
|---|---|---:|---:|---:|---:|---:|---|
| v1.0 | LightGBM · chi phí v1.0 | 0.200393 | 74% | 0.002090 | 0.030509 | 257,240.95 | HOLD, cao hơn Logistic 26,593.50 USD |
| v1.1.0-rc1 | LightGBM · expected loss v1.1 | 0.200393 | 74% | 0.002090 | 0.030509 | 243,386.978 | Đạt gate model |
| **v1.2.0** | **DualONNX-1D · v1.1** | **0.201642** | **76%** | 0.004580 | 0.030527 | **242,039.768** | **7/7 gate, chọn serving** |

Policy v1.0 giả định review và block đều ngăn toàn bộ tổn thất gian lận. [ADR-005](docs/02-architecture/adr/ADR-005-amount-aware-decision-policy-v1-1.md) đưa chi phí xử lý và khả năng bỏ sót khi review vào policy v1.1. Chỉ so sánh tiết kiệm giữa các model dưới cùng policy. Với v1.1, Logistic có loss 279,862.016 USD và Always-Approve có loss 469,609.220 USD. v1.2.0 giảm 1,347.21 USD so với rc1 dù ECE và Brier tăng nhẹ.

### Thử nghiệm GPU và hiệu chỉnh theo số tiền

TabResNet-MLP huấn luyện trên NVIDIA GeForce RTX 4070 Laptop GPU, `cuda:0`, PyTorch 2.14.1+cu130. Graph IEEE-CIS opset 17 chứa cả preprocessing, dung lượng **144,205 byte (144.2 KB)**. Sai số tuyệt đối lớn nhất giữa PyTorch eval và ONNX Runtime CPU là **2.38e-6** trên 1,000 dòng Validation.

| Thứ hạng Validation | Ứng viên | Loss Validation USD | Loss Holdout USD | Bias ≥ $500 | CP@100 |
|---:|---|---:|---:|---:|---:|
| 1 | Dual-1D | 110,689.526 | 242,039.768 | 0.7955 | 76% |
| 2 | Tri-1D | 111,206.414 | 242,392.276 | 0.8017 | 81% |
| 3 | Tri-2D | 111,571.720 | 245,576.366 | 0.9071 | 75% |
| 4 | Dual-2D | 112,241.386 | 245,107.898 | 0.8954 | 73% |

Hiệu chỉnh 2D dùng logit, `log1p(amount)` và tương tác giữa hai biến. Cả hai ứng viên 2D kéo bias gần 1 hơn nhưng làm tăng loss so với rc1. Tri-1D có CP@100 cao nhất. Thứ hạng đã khóa bằng SHA-256 trước lượt chấm Holdout nên kết quả đó không thay đổi ưu tiên.

**DualONNX-1D** đứng đầu Validation, vượt đủ bảy điều kiện và cải thiện cả loss lẫn độ lệch bias so với rc1. Phiên bản v1.2.0 kết hợp 60% LightGBM isotonic và 40% XGBoost sigmoid, cả hai fit với trọng số căn bậc hai của số tiền. Paired bootstrap 1,000 lần cho khoảng tin cậy 95% của chênh lệch PR-AUC so với Logistic là `[0.107910, 0.131791]`. Các lần phát triển trước đã dùng cùng Holdout, nên cần kiểm chứng thêm trên dữ liệu mới.

## WAVE_09 · Điều tiết REVIEW và phản hồi nhãn

**Chi phí hàng đợi.** Với xác suất p, số tiền A và giá hàng đợi λ, policy tính `L_review = 4 + λ + (1 − p) + 0.2pA`. Khi λ tăng, khoảng REVIEW thu hẹp ở cả hai đầu. Lua đọc λ cùng feature và sau commit cập nhật EWMA của quyết định cuối cùng trong lần projection hiện có. Mục tiêu là tỷ lệ dài hạn. Rule bắt buộc REVIEW và nhiều request đồng thời vẫn có thể làm tỷ lệ vượt mục tiêu.

| Biến môi trường backend | Mặc định | Tác dụng |
|---|---:|---|
| `FRAUD_QUEUE_CONTROLLER_ENABLED` | `true` | Tắt để dùng λ = 0 |
| `FRAUD_QUEUE_TARGET_REVIEW_RATE` | `0.20` | Mục tiêu theo `max_review_rate_holdout` |
| `FRAUD_QUEUE_LAMBDA_STEP` | `0.25` | Bước điều chỉnh theo chênh lệch giữa EWMA và mục tiêu |
| `FRAUD_QUEUE_LAMBDA_MAX` | `15.0` | Trần λ tính bằng USD |

Migration `0006` ghi `queue_lambda` và `effective_review_ops_cost` vào `fraud_predictions` và `scoring_outbox`. Relay chuyển hai giá trị trong `metadata`. Khi circuit breaker OPEN, λ = 0 và chi phí xử lý là 4 USD. Muốn tái lập quyết định, dùng giá đã lưu cùng xác suất và số tiền, rồi áp dụng lại rule và guard tại thời điểm chấm.

**Tập huấn luyện.** [Bộ tạo cohort](ml/src/label_maturity.py) tính tuổi từ `transactions.tx_timestamp` (OT), dùng snapshot feature gốc và chỉ nhận nhãn đã quan sát ở thời điểm cắt. Với PSMT mặc định 30 ngày, `strict_cohort` chờ đủ tuổi cho cả hai lớp. `inverse_maturity_weighted` nhận thêm ca dương sớm nếu có ca dương trưởng thành để ước lượng CDF độ trễ. Mẫu âm trưởng thành giữ trọng số 1. Tổng trọng số dương được phân bổ lại để tỷ lệ gian lận bằng đúng tỷ lệ của cohort trưởng thành. Khi huấn luyện phải truyền cả trọng số mẫu.

**Đánh giá shadow.** [mSPRT](ml/src/shadow_msprt.py) so sánh loss v1.1 của cùng giao dịch, cố định nhãn tại OT + PSMT. λ chỉ tác động lên hành động được chọn. Mặc định, `PROMOTE_READY` cần ít nhất 50 cặp, p-value < 0.05 và cận dưới 95% của khoản tiết kiệm trung bình > 0 USD. Kết quả chỉ là khuyến nghị. Admin quyết định qua `POST /v1/models/{version}/promote`.

| Kiểm chứng trên dữ liệu mô phỏng | Kết quả |
|---|---|
| 160 giao dịch 100 USD, p = 0.065, không có rule ghi đè | REVIEW từ 100% khi λ = 0 xuống 19% ở 100 giao dịch cuối. Replay khớp 160/160, ở v2.2 mỗi request cache hit dùng 3 SQL và 2 EVALSHA |
| 6,000 giao dịch có nhãn trễ, dùng tỷ lệ ước lượng để ra quyết định trên 1,000 giao dịch tiếp theo | Gán âm ngay cho nhãn thiếu cho tỷ lệ 5.9833% và loss 8,000 USD. Cả hai chế độ đạt 8% và loss 6,520 USD, không có mẫu âm chưa trưởng thành |
| 200 luồng cho mỗi giả thuyết, 20 lần xem mỗi luồng | Khi lợi ích kỳ vọng bằng 0, mSPRT báo sẵn sàng 3/200 lần so với 42/200 của t-test lặp. Với lợi ích 1.50 USD/giao dịch, mSPRT phát hiện 200/200 |

Xem [công thức và điều kiện áp dụng](docs/02-architecture/learned-patterns.md) cùng [thiết kế mô phỏng](docs/04-ml-reports/model-card.md). PR-11 giữ nguyên model v1.2.0 và kết quả Holdout đã khóa.

## SLA, tải đồng thời và độ bền

**Release v2.2** chạy mặc định 3 Uvicorn worker. Mỗi worker có pool 12 và overflow 12. Cấu hình từ chối tổng ngân sách trên 80. Backend chiếm 382,362,281 byte và worker streaming chiếm 432,523,413 byte. Cả hai dùng UID 10001, root filesystem chỉ đọc và không bind-mount.

| Kiểm chứng | Kết quả |
|---|---|
| HTTP trong container và ASGI trên host | 18/18 đạt ngưỡng tuần tự 40 ms. p95 cao nhất lần lượt 17.261 và 38.126 ms |
| PostgreSQL trên volume với fsync và synchronous_commit bật | 0 lỗi và 0 degraded ở từng mức 1, 10, 25, 50 client. 680/680 projection và shadow, không trùng ID hoặc key |
| Redis stop/start | Bốn giao dịch 250 USD đều trả HTTP 200 REVIEW ở chế độ degraded. Sau phục hồi, header về false |
| `GET /metrics` | HTTP 200. MultiProcessCollector gộp ba worker qua `/tmp/fraud-metrics`, khớp 680 mẫu cho mỗi chỉ số trong Disk-WAL và 990 trong Release HTTP |

[Báo cáo benchmark](docs/03-performance/latency-benchmark-report.md) ghi lại từng lần đo. Ở 50 client, p95 giảm từ 298.785 ms ở v2.1 xuống 260.751 ms ở v2.2. Không áp dụng SLA tuần tự cho tải đồng thời.

## Quickstart và tái lập

Chạy PowerShell từ thư mục gốc với Python 3.14.3, `uv`, Docker Engine và Compose hỗ trợ `!reset`, `!override`. Dùng `uv.lock` để lấy đúng phiên bản scikit-learn 1.10. Bộ kiểm thử đầy đủ cần Docker và artifact cục bộ, gồm báo cáo GPU, các graph ONNX, bundle runtime và dữ liệu tham chiếu. Chỉ nạp joblib từ nguồn tin cậy.

### 1. Chuẩn bị môi trường

```powershell
uv sync --locked --all-groups --python 3.14.3
uv lock --check
uv run --locked --all-groups python scripts/verify_contracts.py
uv run --locked --all-groups python scripts/ast_guards.py --self-test
uv run --locked --all-groups python scripts/ast_guards.py
uv run --locked --all-groups python scripts/verify_compose.py
uv run --locked --all-groups ruff check .
uv run --locked --all-groups mypy backend/app ml/src
git diff --check
```

<details>
<summary>Thí nghiệm v2.0 trước đây trên RTX 4070 và bộ đối chứng đã lưu</summary>

Chuẩn bị dữ liệu được phép dùng tại `ml/data/raw/ieee-cis/train_transaction.csv`, `ml/data/raw/ieee-cis/train_identity.csv` và `ml/data/raw/ulb/creditcard.csv`. Cần bộ đối chứng đã xác minh từ v1.2 trong `ml/data/processed/`, gồm `policy_v11.lock.joblib`, `ceiling.lock.json` và `serving_samples.npz`. Git không chứa dữ liệu và trọng số này.

Chỉ dùng các lệnh sau cho thư mục thí nghiệm v2 mới. Giữ nguyên mọi lock, receipt và kết quả đã có. Kiểm tra mã SHA-256 với dòng LOCKED trước khi cho phép một lần chấm Holdout.

```powershell
uv run --locked --all-groups python -m ml.src.graph_data
uv run --locked --all-groups python -m ml.src.evaluate_v2_0 trees
uv run --python 3.12 --no-project --isolated --with torch --with onnx --with onnxruntime --with numpy --index https://download.pytorch.org/whl/cu130 python -m ml.src.train_tabresnet_gpu
uv run --locked --all-groups python -m ml.src.evaluate_v2_0 lock
$digest = (Get-FileHash ml/data/processed/v20/selection.json -Algorithm SHA256).Hash.ToLowerInvariant()
uv run --locked --all-groups python -m ml.src.evaluate_v2_0 score $digest
uv run --locked --all-groups python -m ml.src.drift_monitor --replay
```

Bước `score` gọi `pack_v20`. Kết quả nằm tại `ml/data/processed/v20/`. Bundle v2.0 nằm trong `ml/artifacts/v20/` và chỉ phục vụ đối chiếu lịch sử. Replay dùng lại dự đoán đã lưu. Không xóa `score.started` để chấm lại.

</details>

Bộ test v2.1 cần có bằng chứng Validation đã khóa trong `ml/data/processed/v21/`. Với thí nghiệm mới, chạy lần lượt các bước `train`, `lock`, `validate <SHA256>` của `python -m ml.src.evaluate_v2_1` sau khi có dữ liệu phát triển và bộ đối chứng v2.0. Bước `score <SHA256>` chỉ dành cho một lượt Holdout mới. Giữ nguyên receipt và kết quả đã chấm.

### 2. Chạy bộ test và benchmark

Bản v2.2 cần hai thư mục riêng `ml/artifacts/v12/runtime/` và `ml/artifacts/v22/runtime/`. Khôi phục đúng bundle v1.2 đã lưu và bộ v2.2 khớp từng SHA-256 trong [release.json](backend/app/ml/release.json). `MODEL_ARTIFACTS_DIR` mặc định trỏ tới thư mục runtime v2.2. Registry tự tìm v1.2 theo đường dẫn tương đối. Chuẩn bị thêm bằng chứng đã khóa tại `ml/data/processed/v22/` và các bộ tham chiếu trước đó. Các dữ liệu và model này nằm ngoài Git. Bộ hồi quy WAVE_12 đã qua 170/170 test.

```powershell
uv run --locked --all-groups pytest -W error -v tests/test_stream_replay.py tests/test_drift_monitor.py
uv run --locked --all-groups pytest -v tests/ --tb=short
docker build -f infra/Dockerfile.backend -t fintech-fraud-shield/backend:local .
docker image inspect fintech-fraud-shield/backend:local --format "{{.Size}}"
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40 --outage-drill
uv run --locked --all-groups python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25,50 --requests-per-level 150 --warmup 20
```

Chạy lần lượt để tránh tranh chấp tài nguyên. Mỗi benchmark dùng một stack tạm. Chạy riêng lệnh Disk-WAL với `--profile` để đo từng pha và giữ kết quả throughput của lượt không bật profiling.

### 3. Khởi động Release Compose

Nạp `FRAUD_POSTGRES_PASSWORD`, `FRAUD_DATABASE_URL` và `FRAUD_ADMIN_TOKEN` từ nguồn secret trong hồ sơ người dùng. URL dùng driver `postgresql+asyncpg`, host `postgres:5432`, user và database `fraud`. Token ngẫu nhiên có ít nhất 16 ký tự ASCII in được, không có khoảng trắng. Giữ secret ngoài Git và log.

```powershell
docker build -f infra/Dockerfile.worker -t fintech-fraud-shield/worker:local .
docker compose -p fraud-release -f infra/docker-compose.release.yml up -d --wait postgres redis redpanda
docker compose -p fraud-release -f infra/docker-compose.release.yml run --rm --no-deps backend alembic -c backend/alembic.ini upgrade head
docker compose -p fraud-release -f infra/docker-compose.release.yml up -d --wait backend outbox-relay stream-consumer
docker compose -p fraud-release -f infra/docker-compose.release.yml exec -T backend python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/readyz', timeout=5).read().decode('utf-8'))"
```

Release không mở cổng API ra host. Trạng thái PostgreSQL và Redis trên tmpfs sẽ mất khi dừng container. Khi kết thúc phiên kiểm tra, dọn stack bằng lệnh sau.

```powershell
docker compose -p fraud-release -f infra/docker-compose.release.yml down
```

<details>
<summary>Chạy API local, gửi giao dịch mẫu và kiểm tra replay</summary>

Sau khi đóng gói artifact, nạp `FRAUD_POSTGRES_PASSWORD` và `FRAUD_DATABASE_URL` từ nguồn secret. URL trong mạng Compose dùng driver `postgresql+asyncpg`, user và database `fraud`, host `postgres` và cổng `5432`. Compose truyền URL này vào backend và đặt `FRAUD_REDIS_URL=redis://redis:6379/0`. PostgreSQL và Redis không mở cổng host.

```powershell
docker build -f infra/Dockerfile.backend -t fintech-fraud-shield/backend:local .
docker compose -f infra/docker-compose.yml --profile core up -d --wait postgres redis
docker compose -f infra/docker-compose.yml --profile core run --rm --no-deps backend alembic -c backend/alembic.ini upgrade head
docker compose -f infra/docker-compose.yml --profile core up -d --wait backend
```

Từ terminal khác, kiểm tra readiness và gửi một giao dịch mẫu. Gửi lại nguyên request với cùng key để kiểm tra replay.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/readyz
$body = @{
    external_tx_id = "wave03-001"
    tx_timestamp = "2026-12-01T11:00:00Z"
    amount = 120
    card_uid = "card_2001_addr_110"
    device_id = $null
    features = @{ TransactionAmt = 120; ProductCD = "W"; card1 = 2001; addr1 = 110; P_emaildomain = "gmail.com" }
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/scoring -ContentType "application/json" -Headers @{"Idempotency-Key" = "wave03-demo-001"} -Body $body
```

Các endpoint vận hành gồm `/healthz`, `/readyz`, `/metrics` và `GET /v1/models`. Từ v2.2.1, khi cấu hình `FRAUD_ADMIN_TOKEN`, cả `GET /v1/rules`, `PUT /v1/rules/{rule_id}`, `POST /v1/models/{version}/promote` và `POST /v1/models/{version}/rollback` đều yêu cầu đúng một header `X-Admin-Token`. Thiếu header trả `401`. Header rỗng, sai hoặc lặp trả `403`. Release bắt buộc cấu hình token. Khi chạy local với `admin_token=None`, các endpoint này vẫn dùng được mà không cần header.

Tắt môi trường local bằng `docker compose -f infra/docker-compose.yml --profile core down`.

</details>

### 4. Rollout và giám sát

Startup khóa registry bằng `pg_advisory_xact_lock(406, 1)`. Dùng DB và Redis riêng cho v2.2. Kiểm tra registry và lịch sử trước khi chuyển traffic. Prefix Redis chuyển sang `{fraud:config:token}:`. Các hàng đã `projected` không tự nạp lại lịch sử vào prefix mới. Kiểm tra `GET /v1/models`, `/readyz` và `/metrics` trên stack thử nghiệm. Khi quay lại schema v1, khôi phục đồng bộ ứng dụng, bundle, registry và trạng thái feature tương thích. Đổi vai trò qua API chỉ áp dụng với các artifact đã xác minh trong registry.

Replay offline dùng dự đoán đã lưu từ lượt chấm Holdout. Để đọc sink đang hoạt động, chạy tiến trình drift riêng trong môi trường ML, ngoài image worker streaming, với `FRAUD_DATABASE_URL` trỏ tới DB truy cập được từ môi trường worker. Lệnh thứ hai cần event và snapshot tương ứng trong DB.

```powershell
uv run --locked --all-groups python -W error -m ml.src.drift_monitor --v22
uv run --locked --all-groups python -m ml.src.drift_monitor
```

### 5. Đánh giá một cặp shadow

Chạy trong môi trường ML có quyền đọc PostgreSQL qua `FRAUD_DATABASE_URL`. Chọn trước một cặp version từ `GET /v1/models` và cố định cấu hình kiểm định. Ví dụ sau lấy mốc UTC lúc chạy.

```powershell
$champion = Read-Host "Version Champion"
$challenger = Read-Host "Version Challenger"
$cutoff = [DateTimeOffset]::UtcNow.ToString("o")
uv run --locked --all-groups python -m ml.src.shadow_msprt --champion $champion --challenger $challenger --reference-time $cutoff
```

Lệnh in JSON gồm `n`, `mean_savings`, `log_lambda`, `p_value`, `lower_bound` và `verdict`. Cần giữ nguyên các cặp và nhãn đã tính ở lần xem trước. Trong job huấn luyện bất đồng bộ, gọi `await load_dataset(db, reference_time, mode="inverse_maturity_weighted")` từ `ml.src.label_maturity` với mốc có múi giờ. Mặc định hàm dùng `strict_cohort`.

## Giới hạn và lộ trình đề xuất

| Giới hạn hiện tại | Hướng kiểm chứng tiếp theo |
|---|---|
| Bias Ratio ≥ 500 USD đạt 0.970533 nhưng loss nhóm này tăng 1,855.800 USD so với v1.2 | Kiểm tra trên cohort mới với nhãn trưởng thành |
| ULB chưa qua kiểm định PR-AUC so với Logistic | Duy trì benchmark riêng và tiếp tục thu thập nhãn |
| Đợt đo ngắn dùng thẻ mới và cùng timestamp | Kiểm chứng tải kéo dài với thẻ lặp lại và lịch sử gần hoặc vượt 500 giao dịch |

## Tài liệu và hợp đồng

| Chủ đề | Tài liệu |
|---|---|
| Dữ liệu và mô hình | [Temporal audit](docs/04-ml-reports/eda-temporal-audit.md) · [Imbalance ablation](docs/04-ml-reports/imbalance-ablation-study.md) · [Model card](docs/04-ml-reports/model-card.md) |
| Hiệu năng và giám sát | [Latency và Disk-WAL](docs/03-performance/latency-benchmark-report.md) · [Drift replay](docs/04-ml-reports/drift-report.md) |
| Quyết định kiến trúc | [ADR-007](docs/02-architecture/adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) · [ADR-005](docs/02-architecture/adr/ADR-005-amount-aware-decision-policy-v1-1.md) · [Learned patterns](docs/02-architecture/learned-patterns.md) |
| Giao diện | [OpenAPI](contracts/openapi.yaml) · [Feature contract](contracts/feature-contract.json) · [Decision policy](contracts/decision-policy.json) · [Events và locks](contracts/events-and-locks.md) |
| Phát hành | [CHANGELOG](CHANGELOG.md) |
