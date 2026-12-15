# Fintech Fraud Shield

Fintech Fraud Shield chấm điểm rủi ro gian lận theo thời gian thực. `POST /v1/scoring` nhận giao dịch và `Idempotency-Key`, trả về `APPROVE`, `REVIEW` hoặc `BLOCK` cùng xác suất đã hiệu chỉnh, phiên bản model và độ trễ. Hệ thống giảm thời gian chờ bằng cách chạy Challenger bất đồng bộ và chỉ tính TreeSHAP khi cần giải thích quyết định.

**WAVE_07.5 / PR-09.1 · v1.2.0** dùng DualONNX với 60% LightGBM và 40% XGBoost. Trên Holdout IEEE-CIS, loss mô phỏng giảm 1.347,21 USD so với rc1. Tỷ số dự báo so với tỷ lệ gian lận quan sát được ở nhóm từ 500 USD tăng từ 0,7586 lên 0,7955. Nhóm này vẫn bị đánh giá thấp. Xem [model card](docs/04-ml-reports/model-card.md).

[Benchmark cục bộ](docs/03-performance/latency-benchmark-report.md) đạt 18/18 p95 tuần tự dưới 40 ms. Khi ghi WAL trên volume, cả ba mức tải 1, 10 và 25 đều có 0/150 request degraded. Ở 25 request đồng thời, p95 đạt 316,420 ms. Cần đo thêm với thẻ lặp và tải kéo dài trước khi định cỡ production.

## Kiến trúc và luồng dữ liệu

```text
Offline
IEEE-CIS -> DuckDB -> feature theo thời điểm -> train / validation / test
         -> chọn calibrator trên Validation -> export ONNX -> đóng gói runtime
ULB      -> stress test riêng

Online
FastAPI -> kiểm tra request + idempotency -> PostgreSQL transaction + khóa card/device
        -> Redis Lua (lịch sử đã commit) -> champion.onnx + challenger.onnx -> calibration -> blend -> Rule Engine
        -> TreeSHAP nếu REVIEW/BLOCK -> PostgreSQL COMMIT
                                      |-> Redis projection -> phản hồi scoring
                                      |-> hàng đợi async -> challenger.onnx -> shadow_predictions
                                      |-> scoring_outbox (published = false)
                                                    |
WAVE_05                                             v
            relay -> Redpanda (transactions.scored) -> sink -> worker Evidently AI
```

### Contract-First

[Feature contract](contracts/feature-contract.json), [OpenAPI v1.0](contracts/openapi.yaml), [decision policy](contracts/decision-policy.json) và [quy ước event, lock](contracts/events-and-locks.md) xác định giao diện giữa ML, API và lưu trữ.

Giá trị `EXPECTED_SCHEMA_HASH` của v1.0 được lưu trong mã dưới tên `SCHEMA_HASH` tại [shared/feature_spec.py](shared/feature_spec.py).

```text
fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07
```

- Tính SHA-256 trên JSON UTF-8 đã bỏ `schema_hash`, sắp xếp khóa đệ quy, giữ thứ tự mảng, bật ASCII escapes và bỏ khoảng trắng phân cách. Serving kiểm tra hash và thứ tự feature trước inference. Hash lệch dẫn đến HTTP `503` với `SCHEMA_HASH_MISMATCH`.
- DuckDB offline và Redis Lua online dùng cửa sổ `[t-W, t)`. Sự kiện tại `t-W` được tính, sự kiện tại `t` bị loại. Tensor `features` có kiểu `float32[N,12]`, gồm 5 trường đầu vào và 7 feature velocity trong 1h/24h.
- Mỗi model dùng calibrator riêng. Rule Engine xét rule đang bật theo `priority`, rồi `rule_id`. Nếu không khớp, [policy v1.1](docs/02-architecture/adr/ADR-005-amount-aware-decision-policy-v1-1.md) chọn expected loss nhỏ nhất theo xác suất và số tiền. Hai ngưỡng v1.0 chỉ dùng để đối chiếu. Với `REVIEW` hoặc `BLOCK`, TreeSHAP chọn ba đóng góp lớn nhất theo trị tuyệt đối. Case hiển thị `top_reasons`.

### ACID và xử lý đồng thời

| Tình huống | Cơ chế |
|---|---|
| Retry hoặc race | PostgreSQL áp dụng unique constraint cho `idempotency_key` và `external_tx_id`. `INSERT ... ON CONFLICT DO NOTHING` cho phép trả lại kết quả đã lưu khi request trùng. Xung đột dữ liệu trả `409`. |
| Lỗi giữa giao dịch | `transactions`, `fraud_predictions`, `review_cases` nếu có và `scoring_outbox` cùng commit hoặc rollback. Mỗi task sở hữu AsyncSession riêng. Test constraint dùng `begin_nested()` để rollback về SAVEPOINT trước khi truy vấn tiếp. |
| Hai người xử lý cùng case | Optimistic Locking kiểm tra `expected_version` và tăng version trong cùng câu UPDATE. Version cũ trả `409`. |
| Redis gián đoạn | Transactional Outbox giữ kết quả đã commit. `projected` theo dõi cập nhật Redis và cho phép phục hồi khi retry. `published` dành riêng cho Redpanda. |
| Challenger chậm hoặc lỗi | Async Shadow Mode chạy sau commit qua hàng đợi giới hạn. Kết quả shadow không thay đổi quyết định Champion hoặc lịch sử Redis. |

## Tech stack và giới hạn vận hành

| Thành phần | Công nghệ và phạm vi |
|---|---|
| Môi trường | Python 3.14.3 trên máy kiểm thử, `uv` và [uv.lock](uv.lock). [pyproject.toml](pyproject.toml) khai báo Python `>=3.11`. Image backend dùng Python 3.12 slim. |
| Training | DuckDB, LightGBM, XGBoost, CatBoost, PyTorch, MLflow. Cấu hình máy tham chiếu dùng RTX 4070 Laptop 8 GB VRAM và 16 GB DDR5 RAM. Kết quả GPU có thể thay đổi giữa các lần chạy. |
| Serving | FastAPI, Uvicorn, ONNX Runtime, Redis 7 với Lua, PostgreSQL 17, SQLAlchemy async, asyncpg và Alembic. |
| Streaming và giám sát | Compose có Redpanda, Prometheus và Grafana. Relay và consumer dùng nhóm `stream`. Worker Evidently dùng nhóm `drift` tách khỏi image serving. |

- **Backend image < 400 MB** theo giới hạn 400.000.000 byte. WAVE_07.5 đo được 380.964.433 byte. Worker Kafka riêng có kích thước 433.134.071 byte. [Dockerfile.backend](infra/Dockerfile.backend) chạy non-root với UID/GID `10001:10001`.
- [Compose release](infra/docker-compose.release.yml) chạy độc lập với root filesystem read-only, bỏ Linux capabilities, 0 bind-mount và 0 cổng PostgreSQL/Redis trên host. Dữ liệu trên `tmpfs` mất khi dừng container. Cần thiết kế lưu trữ bền vững trước khi dùng cho production.
- Giữ dữ liệu thô, artifact, secret, trạng thái agent và đường dẫn tuyệt đối của máy cá nhân ngoài Git. Kiểm tra [.gitignore](.gitignore), `git status -s` và `git ls-files` trước khi commit.

## Cấu trúc repository

```text
.
|-- contracts/                 Schema, OpenAPI, policy, sự kiện và khóa
|   `-- state-machines/        Vòng đời model và review case
|-- shared/                    FeatureSpec và kiểm tra schema_hash
|-- ml/
|   |-- configs/               Feature, cost matrix và cấu hình benchmark
|   `-- src/                   EDA, DuckDB, training, calibration, export và pack
|-- backend/
|   |-- alembic/versions/      Migration 0001 đến 0005
|   `-- app/
|       |-- api/               Routes và validation
|       |-- core/              Settings, lỗi, idempotency và metrics
|       |-- db/                ORM và AsyncSession
|       |-- feature_store/     Redis online store và sliding_window.lua
|       |-- ml/                Registry, ONNX và TreeSHAP
|       |-- workers/           Relay outbox và consumer Redpanda
|       `-- services/          Scoring, rules, cases, models và shadow
|-- infra/                     Dockerfile backend và hai cấu hình Compose
|-- scripts/                   AST guards, kiểm tra contract và Compose
|-- tests/                     Unit, parity, migration, concurrency và fault injection
`-- docs/04-ml-reports/        Báo cáo EDA, ablation study và model card
```

## Lộ trình theo Wave

| Mốc | Trạng thái | Kiểm soát kỹ thuật |
|---|---|---|
| PR-00 | Hoàn thành | Đóng băng contract v1.0, AST guards, CI và các profile Compose. |
| WAVE_01 / WAVE_02 | Hoàn thành | Schema PostgreSQL, validation, [EDA theo thời gian](docs/04-ml-reports/eda-temporal-audit.md), kiểm thử temporal leakage và parity DuckDB ↔ Redis Lua với sai số dưới `1e-6`. |
| WAVE_03 | Hoàn thành benchmark | Áp dụng nguyên tắc Purged Embargo CV bằng **một chronological holdout** tại mốc 70% và 85%, chưa chạy CV nhiều fold. Embargo IEEE-CIS 259.200 giây, ULB 3.600 giây. Cost-Sensitive Calibration và chọn ngưỡng trên validation. ONNX parity dưới `1e-5` trên 1.000 mẫu và toàn bộ 88.581 giao dịch test. Xem [ablation study](docs/04-ml-reports/imbalance-ablation-study.md). |
| WAVE_04 / PR-06 | Hoàn thành | Champion LightGBM, Challenger XGBoost, Selective TreeSHAP, Rule Engine, API scoring/cases/rules. Drill 20 request trùng tạo một giao dịch. Race resolve cho 1 × `200` và 19 × `409`. Test rollback giữa transaction và cô lập shadow khi lỗi hoặc chậm 5 giây. |
| WAVE_04.5 / PR-06.1 | Đã xác minh cục bộ | Migration `0003_outbox_publish`, index `ix_scoring_unpublished`, admin token tùy chọn, transaction riêng cho projection và seed ngưỡng từng role. Lần kiểm thử ghi nhận 67 passed, 0 failed, 0 skipped. |
| WAVE_05 / PR-07 | Kiểm thử cục bộ | Relay dùng `SKIP LOCKED`, Kafka key `card_uid` và `event_id = transaction_id`. Hai consumer group đọc 41 bản tin mỗi nhóm, sink lưu 40 giao dịch duy nhất. Xem [báo cáo drift](docs/04-ml-reports/drift-report.md) và [bài học kiến trúc](docs/02-architecture/learned-patterns.md). |
| WAVE_05.5 / PR-07.1 | Remediation | Lease có thời hạn, xác nhận ACK theo token, image worker riêng và drift float64 có manifest. Stage 5 ở trạng thái HOLD tại PR-07.1. |
| WAVE_06 / PR-08 | Stage 5 PASS | Khóa calibrator trên Validation, kiểm tra bias theo số tiền, Card Precision@100 và guardrails. Stage 6 PERF_HOLD tại PR-08. |
| WAVE_06.5 / PR-08.1 | Stage 6 PASS cục bộ | Giảm từ 5 xuống 4 câu SQL khi cache nóng. Giữ đồng bộ WAL cho cả hai transaction. |
| WAVE_07 / PR-09 | Ứng viên v1.2 | DualONNX, Redis circuit breaker, Disk-WAL, 4 kịch bản hành vi và [drift replay](docs/04-ml-reports/drift-report.md). |
| WAVE_07.5 / PR-09.1 | v1.2.0 | So sánh Dual/Tri với TabResNet GPU, hiệu chỉnh 1D/2D, TreeSHAP tổng hợp, nâng cấp registry và phục hồi Redis. Disk-WAL đủ 510 projection và 510 shadow. |

## Cài đặt và kiểm thử

Chạy các lệnh PowerShell từ thư mục gốc với `uv`, Docker Engine và Docker Compose hỗ trợ `!reset`. Các lệnh dùng `--locked` để phát hiện sai lệch lockfile.

### 1. Đồng bộ và kiểm tra tĩnh

```powershell
uv sync --locked --all-groups --python 3.14.3
uv run --locked --all-groups python scripts/ast_guards.py --self-test
uv run --locked --all-groups python scripts/ast_guards.py
uv run --locked --all-groups python scripts/verify_contracts.py
uv run --locked --all-groups python scripts/verify_compose.py
uv run --locked --all-groups ruff check .
uv run --locked --all-groups mypy backend/app ml/src
git diff --check
```

### 2. Tạo artifact cục bộ và chạy test

Trên bản clone mới, chuẩn bị các CSV được phép sử dụng tại `ml/data/raw/ieee-cis/train_transaction.csv`, `ml/data/raw/ieee-cis/train_identity.csv` và `ml/data/raw/ulb/creditcard.csv`. Nếu đã có dữ liệu processed và artifact tương ứng, có thể dùng lại chúng. Chỉ nạp file joblib từ nguồn tin cậy.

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
uv run --locked --all-groups pytest -v tests/ --tb=short
```

Benchmark ghi kết quả vào `ml/data/processed/`. Export tạo `ml/artifacts/metadata.json`, `champion.onnx`, `challenger.onnx` và các artifact đi kèm. Pack tạo `ml/artifacts/runtime/` cho integration test và image backend. Pytest tự tạo các project Compose riêng cho PostgreSQL/Redis, dọn tài nguyên trong `finally` và kiểm tra số container, volume, network còn lại. Docker không khả dụng sẽ làm test thất bại.

### 3. Chạy API cục bộ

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

### 4. Build image và quản lý profile

| Profile | Dịch vụ |
|---|---|
| `core` | PostgreSQL, Redis, backend, frontend |
| `mlops` | MLflow trên cổng 5000 |
| `full` | Redpanda, Prometheus, Grafana |

Các profile hoạt động độc lập. Chạy toàn bộ `core` cần image frontend riêng. Các lệnh dưới đây giả định đã build backend ở bước 3.

```powershell
docker image inspect fintech-fraud-shield/backend:local --format "{{.Size}}"
python scripts/verify_compose.py
docker compose -f infra/docker-compose.yml --profile full up -d redpanda
```

### 5. Chạy release và kiểm tra độ trễ

Cấp `FRAUD_POSTGRES_PASSWORD`, `FRAUD_DATABASE_URL` và `FRAUD_ADMIN_TOKEN` qua môi trường trước khi chạy release. Dùng token ngẫu nhiên gồm ít nhất 16 ký tự ASCII in được, không chứa khoảng trắng. Release lưu trạng thái tạm trên tmpfs. Chạy migration trước khi khởi động API và worker.

```powershell
docker build -f infra/Dockerfile.worker -t fintech-fraud-shield/worker:local .
docker compose -p fraud-release -f infra/docker-compose.release.yml up -d --wait postgres redis redpanda
docker compose -p fraud-release -f infra/docker-compose.release.yml run --rm --no-deps backend alembic -c backend/alembic.ini upgrade head
docker compose -p fraud-release -f infra/docker-compose.release.yml up -d --wait backend outbox-relay stream-consumer
docker compose -p fraud-release -f infra/docker-compose.release.yml down
```

Đo p95 từ phía client với từng stack tách biệt. Chạy lần lượt sau khi build image backend cục bộ.

```powershell
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40
uv run --locked --all-groups python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
```

Đo tải đồng thời trên volume PostgreSQL riêng, không dùng tmpfs cho WAL. Kiểm tra cả tỷ lệ degraded, số projection tồn và số dự đoán shadow.

```powershell
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25 --requests-per-level 150 --warmup 20
```

Thêm `--profile` vào hai lệnh tuần tự để đo median và p95 từng pha. `container` dùng HTTP giữa hai container trên cùng Docker network. `asgi` đo từ host tới PostgreSQL và Redis qua cổng loopback tạm. Mỗi lệnh trả mã 1 nếu bất kỳ p95 nào đạt hoặc vượt ngưỡng. Xem [báo cáo trước và sau tối ưu](docs/03-performance/latency-benchmark-report.md) để phân biệt kết quả cục bộ với kiểm thử tải và độ bền trên ổ đĩa production.

### 6. Chạy worker riêng

Các module dưới đây chạy trong môi trường Python có mã nguồn và kết nối được tới PostgreSQL và Redpanda. Cấp `FRAUD_DATABASE_URL` và `FRAUD_KAFKA_BOOTSTRAP` qua môi trường. Trong mạng Compose, broker là `redpanda:9092`. Chạy từng tiến trình riêng. Hai worker Kafka xử lý liên tục, worker drift chạy một lần sau khi sink có dữ liệu. Release Compose đã có hai worker Kafka. Chỉ chạy các lệnh thủ công sau nếu cần chạy riêng. Worker drift dùng metadata, runtime bundle, `ml/artifacts/serving_samples.npz` và `ml/artifacts/reference_manifest.json` do benchmark tạo. Bản float32 trong `ml/data/processed/` vẫn dành cho ONNX.

```powershell
uv run --locked --no-default-groups --group serving --group stream python -m backend.app.workers.outbox_relay
uv run --locked --no-default-groups --group serving --group stream python -m backend.app.workers.stream_consumer
uv run --locked --no-default-groups --group serving --group drift python -m ml.src.drift_monitor
```

Để tái hiện drill từ host mà không mở cổng của stack chính, chạy lệnh sau. Pytest tạo stack tạm riêng. Đặt `WRITE_DRILL_REPORT=1` nếu muốn ghi đè báo cáo bằng kết quả drill.

```powershell
uv run --locked --all-groups pytest -v tests/test_stream_replay.py --tb=short
# Dừng các service dev đã bật và giữ named volumes
docker compose -f infra/docker-compose.yml --profile core --profile mlops --profile full down
```

Xem [CHANGELOG.md](CHANGELOG.md) để biết thứ tự migration và các thay đổi khi nâng cấp. Migration `0003_outbox_publish` đặt `published = false` cho cả bản ghi cũ đã projected. Xem điều kiện nâng cấp registry bên dưới trước khi đổi image.

## Vận hành v1.2

- DualONNX áp dụng isotonic cho LightGBM và sigmoid cho XGBoost, cùng fit với trọng số căn bậc hai của số tiền. Với REVIEW và BLOCK, hệ thống cộng đóng góp TreeSHAP theo trọng số 0,6 và 0,4 rồi chọn ba feature có trị tuyệt đối lớn nhất. XGBoost shadow vẫn chạy độc lập sau commit trên DB mới.
- Startup khóa registry bằng `pg_advisory_xact_lock(406, 1)`. Chỉ cặp seed rc1 nguyên trạng với đúng URI, schema và version mới được tự động nâng cấp. Khi đó LightGBM cũ trở thành Challenger có version `rollback-*` và được chấm shadow. Dùng version này tại `POST /v1/models/{version}/rollback`. Khởi động lại giữ quyết định của admin. Với DB đã chạy bản DualONNX thử nghiệm PR-09 hoặc lịch sử khác, kiểm tra registry và bundle tương ứng trước khi chuyển traffic. Startup không tự thay thế những identity đó.
- Pool API mặc định `FRAUD_DB_POOL_SIZE=20`, `FRAUD_DB_MAX_OVERFLOW=20` trên mỗi process. Tính tổng ngân sách kết nối của các replica và worker. Redis dùng `FRAUD_REDIS_MAX_CONNECTIONS=64` và vòng lặp I/O riêng.
- `FRAUD_REDIS_CONNECT_TIMEOUT_MS=25`, `FRAUD_REDIS_OP_TIMEOUT_MS=50`, `FRAUD_FAILURE_THRESHOLD=5`, `FRAUD_RECOVERY_TIMEOUT_SEC=5`. Khi mất velocity, API dùng giá trị trung tính, trả `X-Fraud-Degraded-Mode: true` và giữ `projected=false`. Giao dịch từ 200 USD thiếu velocity được xử lý tối thiểu ở mức REVIEW. Nếu chỉ ghi Redis thất bại sau commit, API giữ quyết định gốc. Request cùng thẻ hoặc thiết bị sau phục hồi có thể sửa projection còn thiếu.
- Các ngưỡng phòng vệ bổ sung là giả định vận hành cần kiểm tra với năng lực review. Giao dịch tối đa 6,66 USD có ít nhất 5 giao dịch trước trong giờ và tổng gồm giao dịch hiện tại từ 30 USD, hoặc có ít nhất 10 giao dịch trước trong giờ, được nâng tối thiểu lên REVIEW. Thẻ không có lịch sử 24 giờ với số tiền từ 1.500 USD cũng áp dụng mức sàn này. Rule BLOCK vẫn được giữ.
- `python -m ml.src.drift_monitor --replay` dùng dự đoán đã khóa cho 4 cửa sổ thực. Lệnh không có `--replay` đo dữ liệu sink và ghi `live-drift-report.md` riêng.
