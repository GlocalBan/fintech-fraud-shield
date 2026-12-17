"""Inventory repeatable checks and partial evidence for Breck's 28 criteria.

The inventory inspects source, never runs historical code. Execute the named
suites separately. A marker verifies the presence of a check, not its last run.
"""

import argparse
import ast
import json
import subprocess
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "v2.2.1"
NEW = "tests/test_v3_exploration_and_monitoring.py"
FINAL = "tests/test_final_v22.py"
POLICY = "tests/test_policy_evaluation.py"
TRAIN = "tests/test_training_and_calibration.py"
TENSOR = "tests/test_onnx_parity.py"
CARD = "docs/04-ml-reports/model-card.md"
PARITY = "tests/test_online_offline_parity.py"
DRIFT = "ml/src/composite_drift.py"
CONTRACTS = "scripts/verify_contracts.py"
GAPS = (
    "Chargeback sau 30–60 ngày và tương quan giữa proxy với tổn thất thật",
    "Ít nhất 312 mẫu exploration độc lập có kết quả kiểm toán",
    "Hiệu quả tài chính, chi phí REVIEW và tải hàng đợi dài hạn",
    "Độ bao phủ nhóm khách hàng và tác động phân phối",
    "Cảnh báo upstream tới người trực, tuổi model, SLO và skew liên tục",
)


def check(path, marker, function=""):
    return path, function, marker


def test(path, name, marker):
    return check(path, marker, "test_" + name)


# Alternatives are ordered by strength. A zero identifies the nearest
# available control and the missing requirement, never evidence of success.
SLICE_CHECKS = {
    "loss_by_slice": [
        'assert [s["loss"] for s in report["slices"]] == pytest.approx([2, 5, 24, 25])',
        'assert report["slices"][2]["bias"] == pytest.approx(0.1)',
    ],
    "residual_by_slice": [
        'slices = concept["epistemic_uncertainty_and_coverage"]["slices"]',
        (
            'assert {k: v["calibration_residual"] for k, v in slices.items()} == pytest.approx('
            '{"<50": 0.9, "[50,100)": 0.9, "[100,500)": -0.1, ">=500": -0.1})'
        ),
        'assert concept["operational_proxies"]["exploration_shift"]',
    ],
}


def criteria():
    parity = test(PARITY, "live_redis_parity", "max_abs_diff")
    promotion = test(POLICY, "promotion_fails_closed", "HOLD_MODEL_PROMOTION")
    calibration = test(FINAL, "realized_windows", "calibration_leg")
    guard = check(CONTRACTS, "Feature schema hash drift", "main")
    composite = test(NEW, "composite_conditional_drift_and_freshness", "exploration_shift")
    return {
        "Data": [
            (
                "Schema đầu vào",
                [
                    (
                        1,
                        "Kiểm tra giá trị, thứ tự và cột lạ.",
                        test("tests/test_data_validation.py", "invalid_features", "SchemaErrors"),
                        test("tests/test_data_validation.py", "extra_and_reordered_columns", "SchemaErrors"),
                    )
                ],
            ),
            (
                "Lợi ích từng feature",
                [(0, "Chỉ có so sánh mô hình, thiếu ablation từng cột.", check(CARD, "Logistic"))],
            ),
            (
                "Chi phí từng feature",
                [(0.5, "Có ngân sách Lua chung, thiếu phân bổ theo cột.", test(PARITY, "live_redis_parity", "3000"))],
            ),
            (
                "Ràng buộc chọn feature",
                [
                    (
                        1,
                        "Khóa projection 16 cột và loại cột ngoài danh sách.",
                        test(TRAIN, "contract_projection", "card_amt_mean_7d"),
                        guard,
                    )
                ],
            ),
            (
                "Bảo vệ dữ liệu",
                [
                    (
                        0.5,
                        "Đã chặn metadata riêng trên bus. Thiếu kiểm chứng lưu giữ và xóa dữ liệu.",
                        test(NEW, "kafka_strips_private_keys", "_chronon_snapshot"),
                        check("backend/app/workers/outbox_relay.py", "startswith"),
                    ),
                    (
                        0,
                        "Giới hạn log chưa bao phủ vòng đời dữ liệu.",
                        test("tests/test_scoring_acid_and_locks.py", "shadow_isolation", "sensitive-payload"),
                    ),
                ],
            ),
            (
                "Thời gian thêm feature",
                [
                    (
                        0,
                        "Thêm được nhóm graph, chưa đo thời gian từ đề xuất đến phục vụ.",
                        test("tests/test_entity_graph.py", "schema_v2", "GRAPH"),
                    )
                ],
            ),
            (
                "Kiểm thử feature",
                [
                    (
                        1,
                        "Redis so với DuckDB, sự kiện tương lai và sự kiện đồng thời.",
                        parity,
                        test(
                            "tests/test_temporal_leakage.py",
                            "mutating_future_and_adding_simultaneous_sibling_cannot_change_target",
                            "after.loc",
                        ),
                        test(TRAIN, "contract_projection", "float32"),
                    )
                ],
            ),
        ],
        "Model": [
            (
                "Quản lý và review đặc tả",
                [
                    (
                        0.5,
                        "Có cấu hình và khóa phiên bản. Chưa kiểm chứng mọi lượt review.",
                        check("ml/configs/train_config.yaml", "seed:"),
                        check("backend/app/ml/release.json", "selection_sha256"),
                    )
                ],
            ),
            (
                "Proxy so với kết quả kinh doanh",
                [
                    (
                        0,
                        "Loss mô phỏng, thiếu đối chiếu tổn thất thật.",
                        test(POLICY, "slice_boundaries_and_realized_loss", "loss"),
                    )
                ],
            ),
            (
                "Tuning toàn bộ hyperparameter",
                [
                    (
                        0,
                        "Có lựa chọn calibration, thiếu bằng chứng tuning toàn bộ.",
                        test(POLICY, "selection_is_temporal_and_validation_only", "candidates"),
                    )
                ],
            ),
            (
                "Suy giảm theo tuổi model",
                [
                    (
                        0.5,
                        "Có AP theo tuần, chưa tách tác động của lịch retrain.",
                        check("docs/04-ml-reports/imbalance-ablation-study.md", "Change from week 0"),
                    )
                ],
            ),
            (
                "So sánh baseline đơn giản",
                [
                    (
                        1,
                        "Gate với Logistic và Always-Approve.",
                        promotion,
                        test(POLICY, "promotion_fails_closed", "Logistic"),
                    )
                ],
            ),
            (
                "Chất lượng theo lát",
                [
                    (
                        1,
                        "Kiểm tra bias và loss theo lát số tiền.",
                        test(POLICY, "slice_boundaries_and_realized_loss", "loss_by_slice"),
                        test(POLICY, "selection_is_temporal_and_validation_only", "slices"),
                    ),
                    (
                        0.5,
                        "Có kiểm tra lát nhưng thiếu đối chiếu loss từng lát.",
                        test(POLICY, "slice_boundaries_and_realized_loss", "slices"),
                    ),
                ],
            ),
            (
                "Inclusion",
                [
                    (
                        0,
                        "Lát số tiền chưa đo tác động lên nhóm khách hàng.",
                        test(POLICY, "slice_boundaries_and_realized_loss", "slices"),
                    )
                ],
            ),
        ],
        "Infrastructure": [
            (
                "Tái lập huấn luyện",
                [
                    (
                        0.5,
                        "Có seed và quy trình tái lập. Thiếu hai lần huấn luyện đối chứng.",
                        check("ml/configs/train_config.yaml", "seed:"),
                        check(CARD, "reproduction"),
                    )
                ],
            ),
            (
                "Unit test đặc tả model",
                [
                    (
                        1,
                        "Kiểm tra khóa, fold, encoder và runtime.",
                        test("tests/test_rolling_v22.py", "locked_runtime", "neural_parity"),
                        test(TENSOR, "validation_thresholds", "thresholds"),
                    )
                ],
            ),
            (
                "Tích hợp toàn pipeline",
                [
                    (
                        0.5,
                        "Kiểm tra bundle đến serving. Chưa chạy liền mạch từ train tới deploy.",
                        test(FINAL, "release_same_snapshot", "snapshot == row"),
                    )
                ],
            ),
            (
                "Gate trước khi phục vụ",
                [
                    (
                        1,
                        "Từ chối ứng viên không đạt và kiểm tra manifest.",
                        promotion,
                        check("backend/app/ml/serving.py", "promotion_status"),
                    )
                ],
            ),
            (
                "Chẩn đoán dự đoán",
                [(1, "Kiểm tra đóng góp top 3 và tính hữu hạn.", test(TENSOR, "selective_shap", "explain_top3"))],
            ),
            (
                "Canary trước rollout",
                [
                    (
                        0.5,
                        "Có shadow trên cùng vector và kiểm tra cô lập. Chưa có canary chia lưu lượng thật.",
                        test(FINAL, "release_same_snapshot", "challenger"),
                        test("tests/test_scoring_acid_and_locks.py", "shadow_isolation", "shadow_score_failed"),
                    )
                ],
            ),
            (
                "Rollback",
                [
                    (
                        1,
                        "Kiểm tra lại phiên bản và phục vụ sau restart.",
                        test("tests/test_rollout.py", "rollback_restart", "reverted"),
                    )
                ],
            ),
        ],
        "Monitoring": [
            (
                "Thông báo thay đổi upstream",
                [
                    (
                        0.5,
                        "CI bắt sai hash. Chưa xác minh thông báo từ chủ nguồn dữ liệu.",
                        guard,
                        check(".github/workflows/ci.yml", "scripts/verify_contracts.py"),
                    )
                ],
            ),
            (
                "Bất biến train và serve",
                [
                    (
                        1,
                        "Kiểm tra ngoại lệ input và payload phục vụ.",
                        test("tests/test_data_validation.py", "invalid_features", "SchemaErrors"),
                        test("tests/test_scoring_acid_and_locks.py", "scoring_conformance", "Infinity"),
                    )
                ],
            ),
            (
                "Đồng nhất train và serve",
                [
                    (
                        1,
                        "Đọc snapshot đã lưu, replay và bắt skew tiêm vào.",
                        check("ml/src/chronon_consistency.py", "compute_features", "compare_snapshots"),
                        test(NEW, "chronon_point_in_time", "CHRONON_SKEW_DETECTED"),
                        check("scripts/verify_platform.py", "CHRONON_PARITY_PASS", "verify_replay"),
                    ),
                    (0.5, "Có fixture parity, thiếu đối soát vector đã phục vụ.", parity),
                ],
            ),
            (
                "Tuổi model",
                [
                    (
                        0,
                        "Thời điểm nhãn và tuổi model là hai đồng hồ khác nhau. Thiếu cảnh báo tuổi model.",
                        check("backend/app/ml/release.json", "promotion_status"),
                    )
                ],
            ),
            (
                "Ổn định số",
                [
                    (
                        1,
                        "Kiểm tra xác suất hữu hạn và parity native/ONNX.",
                        test(TENSOR, "tensor_parity", "np.isfinite"),
                        test(TENSOR, "tensor_parity", "1e-05"),
                    )
                ],
            ),
            (
                "Hồi quy hiệu năng",
                [
                    (
                        1,
                        "Đo p95 và kiểm tra lỗi, degraded, pool ở tải đĩa.",
                        test("tests/test_benchmark_latency.py", "benchmark_gate", "verdict"),
                        test("tests/test_benchmark_latency.py", "disk_fail_closed", "disk_ok"),
                        check("scripts/benchmark_latency.py", "p95="),
                    )
                ],
            ),
            (
                "Chất lượng dự đoán phục vụ",
                [
                    (
                        1,
                        "Kiểm tra cảnh báo concept drift bằng nhãn sớm và residual trên fixture.",
                        calibration,
                        composite,
                        test(NEW, "composite_conditional_drift_and_freshness", "residual_by_slice"),
                        check(DRIFT, "_operational", "evaluate_composite_7proxy_drift"),
                    ),
                    (0.5, "Cảnh báo calibration offline, thiếu nhãn kiểm toán sớm.", calibration),
                ],
            ),
        ],
    }


def audit(revision=None, *, exclude=()):
    if revision not in (None, BASELINE):
        raise ValueError("Only the working tree and v2.2.1 are supported")

    if revision:
        subprocess.run(
            ["git", "--no-optional-locks", "rev-parse", "--verify", f"refs/tags/{BASELINE}^{{commit}}"],
            cwd=ROOT,
            capture_output=True,
            check=True,
            timeout=15,
        )

    @cache
    def source(path):
        if path in exclude:
            return ""
        if revision is None:
            file = ROOT / path
            return file.read_text(encoding="utf-8") if file.is_file() else ""
        result = subprocess.run(
            ["git", "--no-optional-locks", "show", f"refs/tags/{revision}:{path}"],
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        return result.stdout if not result.returncode else ""

    def contains(path, symbol, marker):
        body = source(path)
        if symbol:
            func = next(
                (
                    n
                    for n in ast.parse(body).body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == symbol
                ),
                None,
            )
            if not func:
                return False
            if marker in SLICE_CHECKS:
                # Require the specific operands and expected values in top-level assertions.
                statements = {ast.dump(node) for node in func.body}
                return all(ast.dump(ast.parse(expr).body[0]) in statements for expr in SLICE_CHECKS[marker])
            body = ast.unparse(func)
            if symbol.startswith("test_") and not ("assert " in body or "pytest.raises(" in body):
                return False
        return marker in body

    rows = []
    scores = {}
    for section, items in criteria().items():
        total = 0.0
        for i, (name, options) in enumerate(items, 1):
            for points, reason, *proof in options:
                if all(contains(*p) for p in proof):
                    break
            else:
                points, reason, proof = 0.0, "Thiếu bằng chứng phù hợp.", []
            evidence = sorted({path + ("::" + symbol if symbol else "") for path, symbol, _ in proof})
            rows.append(
                {
                    "section": section,
                    "id": f"{section} {i}",
                    "name": name,
                    "score": float(points),
                    "verified": points > 0,
                    "reason": reason,
                    "evidence": evidence,
                }
            )
            total += points
        scores[section] = total
    return {
        "revision": revision or "PR-18",
        "tests": rows,
        "section_score": scores,
        "overall_score": min(scores.values()),
        "production_observation_gap": dict.fromkeys(GAPS, "NOT_VERIFIED"),
    }


def render(result, baseline=None):
    lines = [
        "# ML Test Score · " + result["revision"],
        "",
        "## Automated Readiness",
        "",
        "Ánh xạ nội bộ theo [Breck et al. (2017)](https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf). Mỗi mục nhận 1 điểm nếu có kiểm tra tự động cho phạm vi ghi trong bảng, 0,5 nếu mới có bằng chứng một phần hoặc cần kiểm tra thủ công và 0 nếu chưa chứng minh được. Ở hàng 0 điểm, đường dẫn chỉ ra kiểm tra gần nhất còn thiếu điều kiện.",
        "",
        "Chạy `python scripts/ml_test_score_audit.py` tại gốc repo để dựng bảng hoặc thêm `--json` để lấy cả hai bộ 28 hàng. Script đọc cây hiện tại và nội dung tag bằng `git show`, kiểm tra đường dẫn, tên hàm và dấu hiệu kiểm chứng. Phải chạy riêng pytest và smoke release để xác nhận L2 và L1. Cột tag là kiểm kê mã lịch sử, không phải lần chạy lại test cũ.",
        "",
    ]
    results = ([baseline] if baseline else []) + [result]
    lines += ["| Khu vực | " + " | ".join(r["revision"] for r in results) + " |", "| --- |" + " ---: |" * len(results)]
    for section in result["section_score"]:
        lines.append(f"| {section} | " + " | ".join(str(r["section_score"][section]) for r in results) + " |")
    lines.extend(
        [
            "| Overall = min | " + " | ".join(str(r["overall_score"]) for r in results) + " |",
            "",
            "Mốc 4,5 và mục tiêu 6,5 phải kiểm tra riêng cho từng khu vực và điểm thấp nhất. Chỉ gọi mức tổng thể là Exceptional khi điểm thấp nhất vượt 5,0.",
            "",
            "| ID | Tiêu chí | "
            + " | ".join(r["revision"] for r in results)
            + " | Phạm vi và giới hạn | Bằng chứng hiện tại |",
            "| --- | --- |" + " ---: |" * len(results) + " --- | --- |",
        ]
    )
    for i, row in enumerate(result["tests"]):
        cells = [
            row["id"],
            row["name"],
            *(str(r["tests"][i]["score"]) for r in results),
            row["reason"],
            "<br>".join(f"`{p}`" for p in row["evidence"]) or "NOT_VERIFIED",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Production Observation Gap", ""]
    lines.extend(f"- {gap} — `{status}`" for gap, status in result["production_observation_gap"].items())
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    old, new = audit(BASELINE), audit()
    if args.json:
        print(json.dumps({BASELINE: old, "PR-18": new}, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(render(new, old), end="")
