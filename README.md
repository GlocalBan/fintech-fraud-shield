# Fintech Fraud Shield

**Quyết định chống gian lận theo chi phí của từng giao dịch** · Model `v1.2.0` · Policy `v1.1` · Closed-loop MLOps `v1.3.0` (PR-11)

Với cùng xác suất gian lận, duyệt một giao dịch 5 USD và một giao dịch 5.000 USD tạo ra mức rủi ro khác nhau. `POST /v1/scoring` ước lượng xác suất, tính chi phí kỳ vọng của `APPROVE`, `REVIEW` và `BLOCK`, rồi áp dụng các rule và ngưỡng bảo vệ vận hành. PR-AUC đo khả năng xếp hạng. Quyết định triển khai còn phụ thuộc tổn thất, chất lượng hiệu chỉnh và năng lực xử lý hồ sơ.

| Kết quả v1.2.0 | Phạm vi đo |
|---|---|
| **$37,822.25** tiết kiệm so với Logistic, **$227,569.45** so với Always-Approve | Loss mô phỏng trên 88,581 giao dịch IEEE-CIS Holdout, cùng policy v1.1 |
| **76% Card Precision@100** | 76 trong 100 nhóm thẻ có điểm rủi ro cao nhất có ít nhất một giao dịch gian lận |
| **17.409 ms** Release HTTP · **39.598 ms** host ASGI | p95 cao nhất trong 18 phép đo tuần tự, mục tiêu dưới 40 ms |
| **0/150 degraded** ở từng mức `c=1, 10, 25` | PostgreSQL ghi WAL trên volume, 510/510 projection và shadow tính cả warmup |
| **380.96 MB** backend | 380,964,433 byte, dưới ngân sách 400,000,000 byte |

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
        H --> B["Bundle IEEE-CIS · DualONNX-1D"]
    end
    subgraph API["FastAPI · mục tiêu p95 tuần tự dưới 40 ms"]
        direction LR
        A["POST /v1/scoring"] --> K["Idempotency-Key và khóa thẻ, thiết bị"]
        K --> R["Redis Lua · feature và giá hàng đợi"]
        R --> P["ONNX Runtime CPU và calibration"]
        P --> F["Policy và Rule Engine"]
        F -->|REVIEW hoặc BLOCK| X["TreeSHAP tổng hợp"]
        F -->|APPROVE| Q["PostgreSQL · COMMIT"]
        X --> Q
        Q --> J["Projection Redis, cập nhật giá và xác nhận SQL"]
        J --> O["Phản hồi API"]
    end
    B --> P
    J -.-> S["XGBoost shadow bất đồng bộ"]
    subgraph Stream["Transactional outbox và streaming"]
        direction LR
        L["Outbox relay"] --> E["Redpanda · transactions.scored"]
        E --> C["Consumer dedup theo event_id"]
        C --> N["PostgreSQL · event sink"]
    end
    Q --> L
    subgraph Drift["Giám sát tách khỏi API"]
        direction LR
        Z["Snapshot feature và tập tham chiếu"] --> W["Evidently · PSI và KS"]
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
- **Giải thích và shadow.** Với REVIEW/BLOCK, API cộng hai vector TreeSHAP theo trọng số model rồi lấy ba đóng góp lớn nhất theo trị tuyệt đối. Đây là đóng góp trên đầu ra thô. Shadow ghi dự đoán riêng sau commit, không thay đổi quyết định đã trả.
- **Giám sát.** Worker Evidently chạy riêng, ghép event với snapshot feature lúc scoring. Replay offline chia 88,581 sự kiện thành bốn cửa sổ theo thời gian, so với 40,380 dòng Validation muộn. Cả bốn cửa sổ khớp schema. Score KS cao nhất là 0.040432 ở W2. Đánh giá độ chính xác cần nhãn đến trễ.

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
│       ├── evaluate_v1_2.py         [5] Calibration, khóa lựa chọn và chấm Holdout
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

[Feature contract v1.0](contracts/feature-contract.json) cố định thứ tự 12 feature. Registry kiểm tra metadata và graph trước inference. Sai `schema_hash` khiến API trả `503`.

```text
fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07
```

## Từ LightGBM đến DualONNX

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

**DualONNX-1D** đứng đầu Validation, vượt đủ bảy điều kiện và cải thiện cả loss lẫn độ lệch bias so với rc1. API kết hợp 60% LightGBM isotonic và 40% XGBoost sigmoid, cả hai fit với trọng số căn bậc hai của số tiền. Paired bootstrap 1,000 lần cho khoảng tin cậy 95% của chênh lệch PR-AUC so với Logistic là `[0.107910, 0.131791]`. Các lần phát triển trước đã dùng cùng Holdout, nên cần kiểm chứng thêm trên dữ liệu mới.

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
| 160 giao dịch 100 USD, p = 0.065, không có rule ghi đè | REVIEW từ 100% khi λ = 0 xuống 19% ở 100 giao dịch cuối. Replay khớp 160/160, mỗi request đã làm nóng dùng 4 SQL và 2 EVALSHA |
| 6,000 giao dịch có nhãn trễ, dùng tỷ lệ ước lượng để ra quyết định trên 1,000 giao dịch tiếp theo | Gán âm ngay cho nhãn thiếu cho tỷ lệ 5.9833% và loss 8,000 USD. Cả hai chế độ đạt 8% và loss 6,520 USD, không có mẫu âm chưa trưởng thành |
| 200 luồng cho mỗi giả thuyết, 20 lần xem mỗi luồng | Khi lợi ích kỳ vọng bằng 0, mSPRT báo sẵn sàng 3/200 lần so với 42/200 của t-test lặp. Với lợi ích 1.50 USD/giao dịch, mSPRT phát hiện 200/200 |

Xem [công thức và điều kiện áp dụng](docs/02-architecture/learned-patterns.md) cùng [thiết kế mô phỏng](docs/04-ml-reports/model-card.md). PR-11 giữ nguyên model v1.2.0 và kết quả Holdout đã khóa.

## SLA, tải đồng thời và độ bền

**v1.3.0 · Release HTTP.** Cả 9 phép đo tuần tự đều đạt ngưỡng 40 ms. p95 cao nhất là **17.699 ms**. Outbox, projection và shadow đều ghi nhận 990/990 giao dịch tính cả warmup. Backend chiếm 380,982,369 byte và worker chiếm 433,142,696 byte. Số liệu ASGI và Disk-WAL dưới đây thuộc đợt đo v1.2.0.

[Benchmark v1.2.0](docs/03-performance/latency-benchmark-report.md) đo thời gian phía client. Mỗi tổ hợp topology và quyết định chạy ba lần, mỗi lần 10 warmup và 100 mẫu. Ngưỡng 40 ms áp dụng cho bài đo tuần tự.

| Kiểm chứng | Kết quả |
|---|---|
| Release HTTP · container cùng Docker network | 9/9 đạt, p95 cao nhất 17.409 ms |
| ASGI · host kết nối DB và Redis qua loopback | 9/9 đạt, p95 cao nhất 39.598 ms, dư 0.402 ms |
| Redis stop/start | 4 × 250 USD → 4 × HTTP 200 REVIEW, `X-Fraud-Degraded-Mode: true`, 4 projection chờ, 0 HTTP 500 |
| Phục hồi | Replay cùng key gây lỗi thứ năm. Sau cooldown, `OPEN → HALF_OPEN → CLOSED`, header về false và 5/5 projection hoàn tất |
| Race 20 request trùng | 20 × HTTP 200, 1 transaction, 1 prediction, 1 case, 1 outbox, 1 shadow, 1 Redis member |
| Optimistic lock và rollback | 20 lần resolve cùng version → 1 × 200, 19 × 409. Fault injection giữa transaction để lại 0 dòng mồ côi |
| Release hardening | Backend và worker dùng UID 10001, `read_only: true`, 0 bind-mount, 0 cổng PostgreSQL/Redis mở ra host |

### PostgreSQL trên volume và Redis đầy đủ feature

Ở từng mức tải, client xác nhận breaker CLOSED rồi gửi 20 warmup và 150 request đo. PostgreSQL dùng volume riêng với `fsync=on` và `synchronous_commit=on`. Bài đo thay cấu hình tmpfs của Release để kiểm tra Disk-WAL.

| Client đồng thời | RPS | p50 ms | p95 ms | p99 ms | HTTP lỗi | Degraded | Đỉnh kết nối / trần pool |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51.879 | 19.088 | 21.759 | 25.171 | 0% | 0/150 | 2/40 |
| 10 | 94.045 | 103.862 | 136.776 | 147.338 | 0% | 0/150 | 11/40 |
| 25 | 99.615 | 243.494 | 316.420 | 374.349 | 0% | 0/150 | 26/40 |

SQL xác nhận 510 giao dịch riêng biệt, 510 outbox, 510 projection và 510 shadow. Không còn projection chờ. Pool API là 20 + 20 mỗi process. Redis có 64 kết nối, vòng lặp I/O riêng, timeout kết nối 25 ms và timeout thao tác 50 ms. Sau 5 lỗi liên tiếp, breaker cho phép một probe sau 5 giây.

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
<summary>Tái tạo artifact trên bản clone mới có GPU CUDA</summary>

Chuẩn bị dữ liệu được phép sử dụng tại `ml/data/raw/ieee-cis/train_transaction.csv`, `ml/data/raw/ieee-cis/train_identity.csv` và `ml/data/raw/ulb/creditcard.csv`. Các lệnh dưới đây dành cho một thí nghiệm mới. Giữ nguyên các lock, receipt và kết quả đã có. Cần lịch sử Git chứa commit PR-09 để tái tạo lựa chọn cũ dùng làm đối chứng. Trước khi gọi Compose, nạp biến môi trường như hướng dẫn ở bước 3.

```powershell
docker compose -f infra/docker-compose.yml --profile mlops up -d mlflow
# Chờ MLflow sẵn sàng tại http://localhost:5000 trước khi train
uv run --locked --all-groups python -m ml.src.eda_temporal_audit
uv run --locked --all-groups python -m ml.src.train_benchmark
uv run --locked --all-groups python -m ml.src.export_onnx
# Chỉ chạy trên bộ artifact WAVE_03 cho thí nghiệm mới. Giữ nguyên kết quả đã khóa.
uv run --locked --all-groups python -m ml.src.evaluate_policy_v1_1 lock
$digest = (Get-FileHash ml/data/processed/policy_v11.lock.joblib -Algorithm SHA256).Hash.ToLowerInvariant()
uv run --locked --all-groups python -m ml.src.evaluate_policy_v1_1 score $digest
# Cần policy_v12.lock.joblib của PR-09 cùng bộ trọng số v1.1.
# Trên clone mới, tái tạo riêng bước lock Validation từ mã PR-09 đã kiểm tra.
if (-not (Test-Path -LiteralPath ml/data/processed/policy_v12.lock.joblib)) {
    git show e103559:ml/src/evaluate_v1_2.py | uv run --locked --all-groups python - lock
}
# Chỉ thực hiện trên thí nghiệm mới có GPU CUDA. Không chạy lại bước score đã ghi nhận.
uv run --locked --all-groups python -m ml.src.train_tabresnet_gpu
uv run --locked --all-groups python -m ml.src.evaluate_v1_2 lock
$digest12 = (Get-FileHash ml/data/processed/ceiling.lock.json -Algorithm SHA256).Hash.ToLowerInvariant()
uv run --locked --all-groups python -m ml.src.evaluate_v1_2 score $digest12
uv run --locked --all-groups python -m ml.src.pack_serving
uv run --locked --all-groups python -m ml.src.drift_monitor --replay
docker compose -f infra/docker-compose.yml --profile mlops stop mlflow
```

Kết quả nghiên cứu nằm trong `ml/data/processed/`. Bundle đóng gói tại `ml/artifacts/runtime/` được dùng để build backend. Kết quả GPU có thể thay đổi giữa các lần train. Không đưa dữ liệu thô hoặc artifact vào Git.

</details>

### 2. Chạy 138 test và benchmark

```powershell
uv run --locked --all-groups pytest -v tests/ --tb=short
docker build -f infra/Dockerfile.backend -t fintech-fraud-shield/backend:local .
docker image inspect fintech-fraud-shield/backend:local --format "{{.Size}}"
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40
uv run --locked --all-groups python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25 --requests-per-level 150 --warmup 20
```

Chạy lần lượt để tránh tranh chấp tài nguyên. Mỗi benchmark dùng một stack tạm. Thêm `--profile` vào lệnh tuần tự để đo từng pha.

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

Các endpoint vận hành gồm `/healthz`, `/readyz`, `/metrics` và `GET /v1/models`. Khi cấu hình `FRAUD_ADMIN_TOKEN`, các lệnh `POST /v1/models/{version}/promote` và `POST /v1/models/{version}/rollback` yêu cầu header `X-Admin-Token`. Thiếu token trả `401`, token sai trả `403`. Giới hạn truy cập mạng cho các thao tác thay đổi model và rule.

Tắt môi trường local bằng `docker compose -f infra/docker-compose.yml --profile core down`.

</details>

### 4. Rollout và giám sát

Startup khóa registry bằng `pg_advisory_xact_lock(406, 1)` và chỉ tự nâng cấp cặp seed rc1 khớp URI, schema và version. Trên DB mới, shadow dùng XGBoost. Khi nâng cấp từ rc1, LightGBM cũ trở thành Challenger với version `rollback-*`. Dùng `GET /v1/models` để lấy version và `POST /v1/models/{version}/rollback` với header `X-Admin-Token` để hoàn tác. Restart giữ quyết định của admin. DB có lịch sử khác cần kiểm tra registry trước khi đổi traffic.

Replay offline dùng dự đoán đã lưu từ lượt chấm Holdout. Để đọc sink đang hoạt động, chạy worker drift riêng với `FRAUD_DATABASE_URL` trỏ tới DB truy cập được từ môi trường worker. Lệnh thứ hai cần event và snapshot tương ứng trong DB.

```powershell
uv run --locked --all-groups python -m ml.src.drift_monitor --replay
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
| Nhóm ≥ $500 có Bias Ratio **0.7955**. Xác suất trung bình thấp hơn tỷ lệ quan sát 20.45%, loss riêng tăng $350.99 so với rc1 | Kiểm tra hiệu chỉnh theo số tiền trên cohort mới và đo tỷ lệ chargeback đến sau 30 ngày |
| ULB **HOLD**. Không ứng viên nào có cận dưới CI 95% của ΔPR-AUC so với Logistic lớn hơn 0 | Giữ ULB là thử nghiệm riêng. Kiểm chứng mSPRT trên luồng shadow IEEE-CIS với nhãn trưởng thành |
| Một Uvicorn worker đạt p95 **316.420 ms** ở 25 client. Bài đo ngắn dùng thẻ mới | Đo multi-worker, tải kéo dài và thẻ lặp, cân đối tổng pool với giới hạn PostgreSQL |
| Feature hiện tại dựa trên lịch sử thẻ và thiết bị | **v2.0.0** · Thử Redis HyperLogLog (HLL) cho graph features, đo sai số và kiểm tra lại parity trước khi đổi contract |

## Tài liệu và hợp đồng

| Chủ đề | Tài liệu |
|---|---|
| Dữ liệu và mô hình | [Temporal audit](docs/04-ml-reports/eda-temporal-audit.md) · [Imbalance ablation](docs/04-ml-reports/imbalance-ablation-study.md) · [Model card](docs/04-ml-reports/model-card.md) |
| Hiệu năng và giám sát | [Latency và Disk-WAL](docs/03-performance/latency-benchmark-report.md) · [Drift replay](docs/04-ml-reports/drift-report.md) |
| Quyết định kiến trúc | [ADR-005](docs/02-architecture/adr/ADR-005-amount-aware-decision-policy-v1-1.md) · [Learned patterns](docs/02-architecture/learned-patterns.md) |
| Giao diện | [OpenAPI](contracts/openapi.yaml) · [Feature contract](contracts/feature-contract.json) · [Decision policy](contracts/decision-policy.json) · [Events và locks](contracts/events-and-locks.md) |
| Phát hành | [CHANGELOG](CHANGELOG.md) |
