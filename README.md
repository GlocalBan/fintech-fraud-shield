# Fintech Fraud Shield

Fintech Fraud Shield chấm điểm rủi ro gian lận theo thời gian thực. `POST /v1/scoring` nhận giao dịch và `Idempotency-Key`, trả về `APPROVE`, `REVIEW` hoặc `BLOCK` cùng xác suất đã hiệu chỉnh, phiên bản model và độ trễ. Hệ thống giảm thời gian chờ bằng cách chạy Challenger bất đồng bộ và chỉ tính TreeSHAP khi cần giải thích quyết định.

**Trạng thái hiện tại — WAVE_04.5 / PR-06.1.** Backend và hai model đã qua kiểm thử tích hợp cục bộ. **Chưa phê duyệt promotion lên production.** Trên tập test IEEE-CIS, LightGBM có PR-AUC cao hơn Logistic Regression nhưng chi phí theo policy cũng cao hơn 26.593,50 USD. Xem [model card](docs/04-ml-reports/model-card.md) trước khi chọn ngưỡng hoặc triển khai.

## Kiến trúc và luồng dữ liệu

```text
Offline
IEEE-CIS -> DuckDB -> feature theo thời điểm -> train / validation / test
         -> calibration + chọn ngưỡng -> export ONNX -> đóng gói runtime
ULB      -> stress test riêng

Online
FastAPI -> kiểm tra request + idempotency -> PostgreSQL transaction + khóa card/device
        -> Redis Lua (lịch sử đã commit) -> champion.onnx -> calibration -> Rule Engine
        -> TreeSHAP nếu REVIEW/BLOCK -> PostgreSQL COMMIT
                                      |-> Redis projection -> phản hồi scoring
                                      |-> hàng đợi async -> challenger.onnx -> shadow_predictions
                                      |-> scoring_outbox (published = false)
                                                    |
WAVE_05 dự kiến                                     v
            relay -> Redpanda (transactions.scored) -> worker Evidently AI -> drift reports
```

### Contract-First

[Feature contract](contracts/feature-contract.json), [OpenAPI v1.0](contracts/openapi.yaml), [decision policy](contracts/decision-policy.json) và [quy ước event, lock](contracts/events-and-locks.md) xác định giao diện giữa ML, API và lưu trữ.

Giá trị `EXPECTED_SCHEMA_HASH` của v1.0 được lưu trong mã dưới tên `SCHEMA_HASH` tại [shared/feature_spec.py](shared/feature_spec.py).

```text
fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07
```

- Tính SHA-256 trên JSON UTF-8 đã bỏ `schema_hash`, sắp xếp khóa đệ quy, giữ thứ tự mảng, bật ASCII escapes và bỏ khoảng trắng phân cách. Serving kiểm tra hash và thứ tự feature trước inference. Hash lệch dẫn đến HTTP `503` với `SCHEMA_HASH_MISMATCH`.
- DuckDB offline và Redis Lua online dùng cửa sổ `[t-W, t)`. Sự kiện tại `t-W` được tính, sự kiện tại `t` bị loại. Tensor `features` có kiểu `float32[N,12]`, gồm 5 trường đầu vào và 7 feature velocity trong 1h/24h.
- Mỗi model dùng calibrator và ngưỡng riêng. Rule Engine xét rule đang bật theo `priority`, rồi `rule_id`. Nếu không khớp, hệ thống dùng `threshold_review` và `threshold_block`. Với `REVIEW` hoặc `BLOCK`, TreeSHAP chọn ba đóng góp lớn nhất theo trị tuyệt đối. Case hiển thị `top_reasons`.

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
| Streaming và giám sát | Compose có Redpanda, Prometheus và Grafana. WAVE_05 dự kiến tách Evidently AI thành worker riêng để giữ image serving nhỏ. |

- **Backend image < 400 MB** theo giới hạn 400.000.000 byte. WAVE_04.5 đo được 380.893.134 byte. [Dockerfile.backend](infra/Dockerfile.backend) chạy non-root với UID/GID `10001:10001`.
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
|   |-- alembic/versions/      Migration 0001, 0002 và 0003
|   `-- app/
|       |-- api/               Routes và validation
|       |-- core/              Settings, lỗi, idempotency và metrics
|       |-- db/                ORM và AsyncSession
|       |-- feature_store/     Redis online store và sliding_window.lua
|       |-- ml/                Registry, ONNX và TreeSHAP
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
| WAVE_05 | Kế hoạch | Relay đọc outbox chưa publish theo `created_at, transaction_id`, phát `transactions.scored` và tách worker Evidently để theo dõi drift. Hiện mới có contract, broker trong Compose và cursor trong DB. |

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
uv run --locked --all-groups python -m ml.src.pack_serving
docker compose -f infra/docker-compose.yml --profile mlops stop mlflow
uv run --locked --all-groups pytest -v tests/ --tb=short
```

Benchmark ghi kết quả vào `ml/data/processed/`. Export tạo `ml/artifacts/metadata.json`, `champion.onnx`, `challenger.onnx` và các artifact đi kèm. Pack tạo `ml/artifacts/runtime/` cho integration test và image backend. Pytest tự tạo các project Compose riêng cho PostgreSQL/Redis, dọn tài nguyên trong `finally` và kiểm tra số container, volume, network còn lại. Docker không khả dụng sẽ làm test thất bại.

### 3. Chạy API cục bộ

Dùng Compose cho PostgreSQL và Redis, chạy FastAPI trên host. Nạp `FRAUD_POSTGRES_PASSWORD` và `FRAUD_DATABASE_URL` từ nguồn secret vào môi trường PowerShell. URL dùng driver `postgresql+asyncpg`, user và database `fraud`, host `127.0.0.1`, cổng `5432`. Mật khẩu phải khớp với PostgreSQL đã khởi tạo.

```powershell
docker compose -f infra/docker-compose.yml --profile core up -d postgres redis
docker compose -f infra/docker-compose.yml exec postgres pg_isready -U fraud -d fraud
# Chạy migration sau khi PostgreSQL báo accepting connections
$env:FRAUD_REDIS_URL = "redis://127.0.0.1:6379/0"
$env:MODEL_ARTIFACTS_DIR = (Resolve-Path ml/artifacts/runtime).Path
uv run --locked --all-groups alembic -c backend/alembic.ini upgrade head
uv run --locked --all-groups uvicorn backend.app.main:create_app --factory --host 127.0.0.1 --port 8000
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

Các profile hoạt động độc lập. Chạy toàn bộ `core` cần image frontend được cung cấp riêng. Compose hiện chưa truyền URL PostgreSQL và Redis vào service backend. Khi chạy backend trong container, cần cấp các biến kết nối bằng tên service `postgres` và `redis`.

```powershell
docker build -f infra/Dockerfile.backend -t fintech-fraud-shield/backend:local .
docker image inspect fintech-fraud-shield/backend:local --format "{{.Size}}"
docker compose -f infra/docker-compose.release.yml config --quiet
docker compose -f infra/docker-compose.yml --profile full up -d
docker compose -f infra/docker-compose.yml --profile full stop
# Sau khi dừng API, hạ các dịch vụ dev và giữ lại named volumes
docker compose -f infra/dockhttps://github.com/GlocalBan/fintech-fraud-shielder-compose.yml --profile core --profile mlops --profile full down
```

Xem [CHANGELOG.md](CHANGELOG.md) để biết thứ tự migration và các thay đổi khi nâng cấp. Migration `0003_outbox_publish` đặt `published = false` cho cả bản ghi cũ đã projected. Việc seed ngưỡng mới giữ nguyên các hàng model đã tồn tại.
