# Fintech Fraud Shield

## 1. Mục tiêu và trạng thái phát hành

**v2.2.1 · PR-15 · GO_FINAL_LOCK · 0 P0** · **`HOLD_MODEL_PROMOTION`**

`POST /v1/scoring` chọn giữa `APPROVE`, `REVIEW` và `BLOCK` theo tổn thất kỳ vọng bằng USD. Cùng một xác suất gian lận, giao dịch lớn có thể cần kiểm tra dù giao dịch nhỏ được duyệt. [Policy v1.1](contracts/decision-policy.json) tính cả rủi ro bỏ sót khi review và chi phí chặn nhầm khách hàng.

| Chỉ số | Kết quả | Phạm vi |
| --- | --- | --- |
| Disk-WAL | **267.3 / 257.5 RPS** | 25 / 50 client, v2.2.0 |
| Độ trễ tuần tự | **17.26 ms** | p95 cao nhất trong container 3 worker, v2.2.0 |
| Active v1.2.0 | **$242,039.77** | Loss mô phỏng trên 88,581 giao dịch IEEE-CIS, projection `16 -> 12` |
| Hồi quy v2.2.1 | **172/172 PASS** | 0 failed, 0 skipped, 0 warnings |

PR-18 đang kiểm chứng v3.0.0 trên nhánh `feat/v3-systems-platform`. Ba lượt Disk-WAL ghi nhận 56/450 phản hồi `503` ở c=50 và RPS thành công giảm 8,87% ở c=25 so với PR-16. Mục tiêu 313 RPS vẫn mở. Xem [báo cáo thực đo](docs/03-performance/latency-benchmark-report.md).

Bản vá v2.2.1 bổ sung xác thực Rules. [Manifest](backend/app/ml/release.json) giữ DualONNX v1.2.0 làm Champion và TriONNX v2.2.0 làm Shadow.

## 2. Kiến trúc và luồng quyết định

```text
Client -> FastAPI (3 Uvicorn workers)
          +-- Admin (4/4) -> X-Admin-Token -> Rules / promote / rollback
          +-- Scoring -> Redis Lua EVALSHA (lease, queue_lambda, fraud:config:token)
                         -> Snapshot (16 features)
                            +-- 16 -> 12 -> DualONNX v1.2.0 -> Policy + Rules
                            |               -> TreeSHAP (REVIEW / BLOCK)
                            |               -> PostgreSQL TX1 (card_uid lock, outbox) -> COMMIT
                            |               -> Redis EVALSHA -> enqueue_nowait -> Client
                            +-- 16 -> 16 -> Async Shadow TriONNX v2.2.0 (post-commit)
                                            -> Queue 512 -> ThreadPool 1
                                            -> AsyncSession -> shadow_predictions

Queue 4096 -> UNNEST (100 IDs / 50 ms) -> scoring_outbox.projected
Outbox -> Relay -> Redpanda -> Consumer -> PostgreSQL
                                          + observed labels -> Drift / IPS / mSPRT
```

**Zero-Split-Brain.** Hai model nhận cùng một snapshot. Shadow ghi kết quả bằng `AsyncSession` riêng sau commit. Request trùng đi qua `SAVEPOINT` để kiểm tra và trả lại kết quả đã lưu. Relay chỉ đánh dấu `published` sau ACK. Kafka key là `card_uid`, consumer loại trùng bằng `event_id = transaction_id`.

## 3. Vòng đời ML và bản đồ repository

```text
[1] Bài toán -> [2] EDA -> [3] Split và feature -> [4] Train và đánh giá
             -> [5] Calibration và policy -> [6] Serving và ACID -> [7] Giám sát

fintech-fraud-shield/
+-- contracts/  [1]       Bài toán, feature, policy, OpenAPI và state machine
+-- ml/         [2–5, 7]  Dữ liệu và EDA, split, train, calibration, drift
+-- shared/     [1, 3, 5] Định nghĩa feature và hàm tính loss
+-- backend/    [3, 6, 7] Redis Lua, ONNX, FastAPI, Alembic và worker streaming
+-- infra/      [6, 7]    Docker và Compose
+-- scripts/    [3, 6]    Static guards, kiểm tra contract và benchmark
+-- tests/      [1–7]     Parity, ACID, fault injection và hồi quy
+-- docs/       [1–7]     Quyết định kiến trúc và bằng chứng thực nghiệm
```

## 4. Chống rò rỉ và kiểm tra parity

- **Thời gian.** Chia IEEE-CIS theo thứ tự giao dịch, giữ các timestamp trùng nhau trong cùng tập. Purged embargo 72 giờ giữa các tập. Mỗi fold chỉ học từ quá khứ. Khóa SHA-256 lựa chọn trên Validation trước khi tạo receipt cho một lượt chấm Holdout.
- **Feature.** DuckDB offline và Redis Lua online chỉ lấy lịch sử `[t-W, t)`. [Kiểm thử parity](tests/test_online_offline_parity.py) ghi nhận sai số tuyệt đối lớn nhất `4.44e-16`. [Kiểm thử leakage](tests/test_temporal_leakage.py) thay đổi các dòng tương lai.
- **Schema.** [Feature contract v2.0](contracts/feature-contract.json) có 16 cột. `FeatureProjectionAdapter` ánh xạ 12 cột cũ theo tên. Sai số projection bằng 0. Thiếu cột hoặc hash lạ sẽ chặn inference.

```text
schema_hash = 0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140
```

## 5. Kết quả ML và quyết định giữ Champion

Policy chọn hành động theo Expected Loss. Bảng dùng nhãn đã quan sát để tính loss mô phỏng theo cùng policy v1.1, với `λ = 0`. Δ tính so với v1.2.0. CP@100 đo precision theo thẻ. Bias là tổng xác suất dự báo chia cho số vụ gian lận thực tế trong nhóm từ 500 USD.

| Model | PR-AUC | CP@100 | Loss USD | Δ USD | Bias ≥ $500 | Quyết định |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic | 0.082349 | 36% | 279,862.016 | +37,822.248 | 1.208925 | Baseline |
| **DualONNX v1.2.0** | **0.201642** | **76%** | **242,039.768** | 0.000 | 0.795506 | **Active** |
| LightGBM v2.0.0 | 0.207288 | 79% | 243,470.814 | +1,431.046 | 0.805398 | Giữ v1.2.0 |
| LightGBM v2.1.0 | 0.195022 | 74% | 245,574.894 | +3,535.126 | 1.119126 | Giữ v1.2.0 |
| TriONNX v2.2.0 | 0.196999 | 77% | 249,987.964 | +7,948.196 | 0.970533 | Shadow |

**Ba lần `HOLD_MODEL_PROMOTION`.** Cả ba ứng viên đều có loss cao hơn Champion. mSPRT báo riêng `KEEP_CHAMPION`. TriONNX 40/40/20 kết hợp LightGBM, XGBoost và TabResNet, đứng đầu khi tổng hợp ba fold theo tiêu chí `mean + 0.5 × std` và đạt 7/7 gate thành phần. Bias 0.9705 gần 1 hơn nhưng PR-AUC giảm so với Champion. Nhóm giao dịch từ 100 đến dưới 500 USD chiếm 6,182.260 USD trong tổng mức tăng **$7,948.20**. [Model card](docs/04-ml-reports/model-card.md) phân tích theo hành động và giới hạn do nhiều phiên bản dùng lại cùng Holdout.

**Phản hồi nhãn.** Bias của Champion nằm trong ngưỡng [0.85, 1.15] ở W1 và W2, thấp hơn ngưỡng ở W3 và W4. Nếu có nhãn ngay cuối W3, hiệu chỉnh lại làm loss W4 tăng 242.134 USD. Với PSMT 30 ngày, chưa đủ nhãn đủ tuổi để cập nhật từ cửa sổ liền trước. `selective_ips` loại `BLOCK` và dùng trọng số có giới hạn trên giao dịch đã quan sát.

## 6. Hiệu năng, ACID và bảo vệ API

| Bản dịch vụ | c=1 | c=10 | c=25 | c=50 |
| --- | ---: | ---: | ---: | ---: |
| v1.2.0 | 52.448 | 80.476 | 93.985 | 84.377 |
| v2.0.0 | 45.326 | 78.613 | 69.474 | 63.011 |
| v2.1.0 | 55.833 | 122.849 | 264.136 | 226.466 |
| v2.2.0 · mốc tham chiếu v2.2.1 | 57.790 | 219.302 | 267.336 | 257.496 |
| PR-16 (trung vị 3 lượt) | 75.256 | 216.321 | 284.828 | 281.782 |
| PR-18 (trung vị RPS HTTP 200, 3 lượt) | — | — | 259.550 | 291.022 |

[Disk-WAL](docs/03-performance/latency-benchmark-report.md) đo RPS với PostgreSQL trên volume, `fsync=on` và `synchronous_commit=on`. v1.2.0 chạm trần 40/40 tại c=50. v2.1.0 phục vụ bundle đánh giá v2.0.0. v2.2.0 dùng đúng cặp Active/Shadow, đỉnh 52/72 kết nối.

- **ACID.** [20 request cùng `Idempotency-Key`](tests/test_scoring_acid_and_locks.py) tạo một giao dịch, một dự đoán, một case và một outbox. Redis tăng một lần, 19 `SAVEPOINT`, 0 deadlock. Khi 20 request cùng cập nhật một case, một request thành công và 19 request nhận `409`. [24/24 thẻ](tests/test_hot_path.py) chung email và thiết bị hoàn tất khi thẻ đầu còn giữ khóa.
- **Projection.** TX1 ghi outbox cùng giao dịch. Mỗi request sửa tối đa 5 projection tồn trên thẻ. Batcher thử lại sau 25 và 75 ms. Tác vụ nền quét các hàng chưa chiếu quá 5 giây, kể cả khi thẻ không phát sinh giao dịch mới. Theo dõi `fraud_projection_pending_age_seconds` và trạng thái degraded khi replay.
- **Cross-Family Cold Audit.** PR-15 đóng P0 trên Rules. [`_require_admin_token`](backend/app/api/routes.py) dùng `secrets.compare_digest` cho `GET /v1/rules`, `PUT /v1/rules/{rule_id}` và hai POST `/v1/models/{version}/promote`, `/v1/models/{version}/rollback`. Thiếu `X-Admin-Token` trả `401`. Header rỗng, sai hoặc lặp trả `403`. [Test xác thực](tests/test_serving.py) cũng kiểm tra local mode.
- **Đóng gói.** Bản build Compose cuối của PR-18 có Backend **382.411.208 byte** và Worker **119.535.588 byte**, UID 10001, `read_only: true`, 0 bind-mount. Đối chiếu đủ 32 distribution của Backend và 10 của Worker, không tìm thấy module bị cấm.

## 7. Khởi chạy và tái lập

Chạy PowerShell từ thư mục gốc với Python 3.14.3, `uv` và Docker Compose hỗ trợ `!reset` và `!override`. Trước khi build, khôi phục `ml/artifacts/v12/runtime/` và `ml/artifacts/v22/runtime/` từ nguồn tin cậy, đối chiếu 11 SHA-256 trong [release.json](backend/app/ml/release.json). Full suite cần Docker, fixture và kết quả ML đã khóa của các phiên bản trước trong `ml/data/processed/`. Git không chứa các bộ dữ liệu và trọng số này.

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
uv run --locked --all-groups pytest -v tests/ --tb=short
```

<details>
<summary>Khởi động và dừng Release Compose</summary>

Nạp `FRAUD_POSTGRES_PASSWORD`, `FRAUD_DATABASE_URL`, `FRAUD_ADMIN_TOKEN` và `FRAUD_EXPLORATION_SALT` từ nguồn secret trong hồ sơ người dùng. Dùng salt ngẫu nhiên riêng ít nhất 16 ký tự, không có khoảng trắng, giống nhau trên mọi worker. Áp dụng đến migration `0009` trước khi khởi động backend và relay mới. Mỗi worker kiểm tra `SHOW synchronous_commit` lúc khởi động. Release từ chối chạy nếu giá trị là `off`. URL dùng driver `postgresql+asyncpg`, host `postgres:5432`, user và database `fraud`. Token ngẫu nhiên có ít nhất 16 ký tự ASCII in được, không có khoảng trắng. Giữ secret ngoài Git và log.

```powershell
docker build -f infra/Dockerfile.backend -t fintech-fraud-shield/backend:local .
docker image inspect fintech-fraud-shield/backend:local --format "{{.Size}}"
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

</details>

<details>
<summary>Benchmark và kiểm thử drift nghiêm ngặt</summary>

```powershell
uv run --locked --all-groups pytest -W error -v tests/test_v3_exploration_and_monitoring.py tests/test_v3_systems_platform.py
uv run --locked --all-groups python scripts/verify_platform.py
uv run --locked --all-groups python scripts/ml_test_score_audit.py --json
uv run --locked --all-groups pytest -W error -v tests/test_stream_replay.py tests/test_drift_monitor.py
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40 --outage-drill
uv run --locked --all-groups python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25,50 --requests-per-level 150 --warmup 20
```

Chạy lần lượt để tránh tranh chấp tài nguyên. Mỗi benchmark dùng một stack tạm. Chạy riêng lệnh Disk-WAL với `--profile` để đo từng pha và giữ kết quả throughput của lượt không bật profiling.

</details>

<details>
<summary>Chạy API local, gửi giao dịch mẫu và kiểm tra replay</summary>

Sau khi đóng gói artifact, nạp `FRAUD_POSTGRES_PASSWORD`, `FRAUD_DATABASE_URL` và `FRAUD_ADMIN_TOKEN` từ nguồn secret. URL trong mạng Compose dùng driver `postgresql+asyncpg`, user và database `fraud`, host `postgres` và cổng `5432`. Compose truyền URL này vào backend và đặt `FRAUD_REDIS_URL=redis://redis:6379/0`. PostgreSQL và Redis không mở cổng host.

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

Kiểm tra `/healthz`, `/readyz`, `/metrics` và `GET /v1/models`. Mặc định startup yêu cầu `FRAUD_ADMIN_TOKEN` cả ở local. Khi chạy trực tiếp ngoài Compose, chỉ tắt xác thực ở môi trường phát triển riêng bằng `FRAUD_REQUIRE_ADMIN_TOKEN=false` và bỏ biến token.

Tắt môi trường local bằng `docker compose -f infra/docker-compose.yml --profile core down`.

</details>

<details>
<summary>Rollout, giám sát và đánh giá Shadow</summary>

Startup khóa registry bằng `pg_advisory_xact_lock(406, 1)`. Dùng DB và Redis riêng cho v2.2. Kiểm tra registry và lịch sử trước khi chuyển traffic. Prefix Redis chuyển sang `{fraud:config:token}:`. Các hàng đã `projected` không tự nạp lại lịch sử vào prefix mới. Kiểm tra `GET /v1/models`, `/readyz` và `/metrics` trên stack thử nghiệm. Khi quay lại schema v1, khôi phục đồng bộ ứng dụng, bundle, registry và trạng thái feature tương thích. Đổi vai trò qua API chỉ áp dụng với các artifact đã xác minh trong registry.

Replay offline dùng dự đoán đã lưu từ lượt chấm Holdout. Để đọc sink đang hoạt động, chạy tiến trình drift riêng trong môi trường ML, ngoài image worker streaming, với `FRAUD_DATABASE_URL` trỏ tới DB truy cập được từ môi trường worker. Lệnh thứ hai cần event và snapshot tương ứng trong DB.

```powershell
uv run --locked --all-groups python -W error -m ml.src.drift_monitor --v22
uv run --locked --all-groups python -m ml.src.drift_monitor
```

**Đánh giá một cặp Shadow bằng mSPRT**

Chạy trong môi trường ML có quyền đọc PostgreSQL qua `FRAUD_DATABASE_URL`. Chọn trước một cặp version từ `GET /v1/models` và cố định cấu hình kiểm định. Ví dụ sau lấy mốc UTC lúc chạy.

```powershell
$champion = Read-Host "Version Champion"
$challenger = Read-Host "Version Challenger"
$cutoff = [DateTimeOffset]::UtcNow.ToString("o")
uv run --locked --all-groups python -m ml.src.shadow_msprt --champion $champion --challenger $challenger --reference-time $cutoff
```

Từ PR-18, [mSPRT](ml/src/shadow_msprt.py) lấy `fraud_predictions.raw_decision` của Champion trước exploration. Với 2.000 cặp cùng chọn BLOCK, kể cả 60 giao dịch chuyển sang REVIEW, test cho `mean_savings = 0.0` và `KEEP_CHAMPION`.

Lệnh in JSON gồm `n`, `mean_savings`, `log_lambda`, `p_value`, `lower_bound` và `verdict`. Cần giữ nguyên các cặp và nhãn đã tính ở lần xem trước. Trong job huấn luyện bất đồng bộ, gọi `await load_dataset(db, reference_time, mode="inverse_maturity_weighted")` từ `ml.src.label_maturity` với mốc có múi giờ. Mặc định hàm dùng `strict_cohort`.

</details>

<details>
<summary>Tái lập thí nghiệm cũ v2.0 và v2.1 trên môi trường riêng</summary>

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

Bộ test v2.1 cần có bằng chứng Validation đã khóa trong `ml/data/processed/v21/`. Với thí nghiệm mới, chạy lần lượt các bước `train`, `lock`, `validate <SHA256>` của `python -m ml.src.evaluate_v2_1` sau khi có dữ liệu phát triển và bộ đối chứng v2.0. Bước `score <SHA256>` chỉ dành cho một lượt Holdout mới. Giữ nguyên receipt và kết quả đã chấm.

</details>

## 8. Vận hành v3.0 và giới hạn

| Cơ chế | Hệ quả vận hành |
| --- | --- |
| [OpenAPI v1.1.0](contracts/openapi.yaml) và [Settings](backend/app/core/config.py) | Cả bốn thao tác quản trị yêu cầu token mặc định. Release bắt buộc xác thực. |
| Lua CAS lưu `config_epoch` với `EX 30` | Chạy migration 0007 trước khi đổi worker. PostgreSQL kiểm tra epoch trong lượt đọc lịch sử. |
| TX1 và [batcher](backend/app/services/projection_batcher.py) | Dấu `projected` có thể trễ. Theo dõi độ sâu hàng đợi và số lượt bỏ qua. Khi nhận 503, chờ theo `Retry-After` rồi thử lại với cùng khóa. Giới hạn admission có thể giảm tới 16 request đồng thời trên mỗi worker. |
| [Worker](infra/Dockerfile.worker) dùng nhóm `worker` | Mặc định mỗi relay xả tối đa 500 event/s. Consumer ghi `trace_id` sau commit. Xem [ADR-008](docs/02-architecture/adr/ADR-008-v3-single-tx-slim-worker-and-secure-defaults.md). |

### PR-17 và PR-18 · Exploration, giám sát và rollback

Local mặc định tắt exploration. Release dùng `FRAUD_EXPLORATION_RATE=0.03` cho giao dịch tối đa 150 USD bị model chặn. HMAC chọn khoảng 3% để chuyển sang REVIEW. Hard rule luôn được giữ nguyên. Đặt `FRAUD_EXPLORATION_RATE=0.0` và tạo lại backend để tắt trên cả ba worker. Giữ nguyên salt. Bất đồng Shadow dùng quyết định trước exploration.

TX1 lưu propensity của hành động đã phục vụ. [Migration 0009](backend/alembic/versions/0009_outbox_isolated_columns.py) tách `traceparent` và `chronon_snapshot` thành hai cột riêng của `scoring_outbox`. Payload chỉ có trường công khai và hai khóa nội bộ cũ `_policy`, `_shadow`. Bộ lọc v2.2.1 loại được cả hai. Snapshot 16 cột không đi vào HTTP hoặc Kafka. Trace đi qua header.

[ADR-009](docs/02-architecture/adr/ADR-009-v3-bounded-exploration-7proxy-drift-and-chronon-parity.md) mô tả cách vận hành, kết quả benchmark và giới hạn của DR, CUPED, GST. [Scorecard](docs/04-ml-reports/ml-test-score-v3.md) phân biệt kiểm tra tự động với bằng chứng production còn thiếu. Smoke cần hai image local và môi trường có nhóm ML để replay DuckDB. Audit so sánh cần tag local `v2.2.1`.

## 9. Tài liệu

| Câu hỏi | Nguồn |
| --- | --- |
| Dữ liệu và mô hình được đánh giá thế nào? | [Temporal audit](docs/04-ml-reports/eda-temporal-audit.md) · [Ablation](docs/04-ml-reports/imbalance-ablation-study.md) · [Model card](docs/04-ml-reports/model-card.md) |
| Hệ thống xử lý tải và drift ra sao? | [Latency và Disk-WAL](docs/03-performance/latency-benchmark-report.md) · [Drift replay](docs/04-ml-reports/drift-report.md) |
| Vì sao chọn kiến trúc này? | [ADR-005 · Chi phí](docs/02-architecture/adr/ADR-005-amount-aware-decision-policy-v1-1.md) · [ADR-006 · Lịch sử thực thể](docs/02-architecture/adr/ADR-006-v2-entity-graph-venn-abers-multiworker.md) · [ADR-007 · Projection và cache](docs/02-architecture/adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) |
| Điều gì thay đổi qua các bản? | [Kinh nghiệm triển khai](docs/02-architecture/learned-patterns.md) · [Changelog](CHANGELOG.md) · [Events và locks](contracts/events-and-locks.md) |
