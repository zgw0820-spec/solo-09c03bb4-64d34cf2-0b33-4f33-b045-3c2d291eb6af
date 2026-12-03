"""HTTP 接口与静态页面测试（FastAPI TestClient）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import fixture_factory as ff  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def _check_payload(case: ff.Case) -> dict:
    return {
        "workspace_bytes": str(case.workspace_bytes),
        "offsets": json.dumps(case.offsets),
        "input": json.dumps(case.input),
    }


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_static_page_and_assets(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "工作区布局核对器" in r.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200
    demo = client.get("/demo/demo.onnx")
    assert demo.status_code == 200 and len(demo.content) > 0
    case = client.get("/demo/demo_case.json")
    assert case.status_code == 200
    body = case.json()
    assert body["expected_output"] == [1.0, 2.0, 1.0, 5.0]


def test_inspect_sequential(client: TestClient) -> None:
    data = ff.serialize(ff.sequential_model())
    r = client.post(
        "/api/inspect",
        files={"model": ("seq.onnx", data, "application/octet-stream")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert body["supported"] is True
    ops = [n["op"] for n in body["model"]["nodes"]]
    assert ops == ["Relu", "Add", "Relu"]
    names = {t["name"] for t in body["model"]["tensors"]}
    assert {"x", "r1", "a1", "y", "bias"} <= names
    assert body["suggested"]["workspace_bytes"] == 64
    # 建议排布包含图输入 x：x=0, r1=16, a1=32, y=48
    assert body["suggested"]["offsets"] == {"x": 0, "r1": 16, "a1": 32, "y": 48}


def test_check_happy_path(client: TestClient) -> None:
    case = next(c for c in ff.build_cases() if c.id == "seq_disjoint_ok")
    r = client.post(
        "/api/check",
        files={"model": ("seq.onnx", ff.serialize(case.model), "application/octet-stream")},
        data=_check_payload(case),
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert body["executed_ops"] == 3
    assert body["total_ops"] == 3
    np.testing.assert_allclose(np.array(body["output"]["values"]).ravel(),
                               [1.0, 3.0, 1.0, 5.0], atol=1e-6)
    assert len(body["steps"]) == 3


def test_check_inplace_success_over_http(client: TestClient) -> None:
    case = next(c for c in ff.build_cases() if c.id == "inplace_relu_last_read_ok")
    r = client.post(
        "/api/check",
        files={"model": ("inplace.onnx", ff.serialize(case.model), "application/octet-stream")},
        data=_check_payload(case),
    )
    body = r.json()
    assert body["ok"] is True
    assert body["inplace_writes"][0]["index"] == 1
    np.testing.assert_allclose(np.array(body["output"]["values"]).ravel(),
                               [0.0, 2.0, 5.0, 1.0], atol=1e-6)


def test_check_branch_inplace_violation_envelope(client: TestClient) -> None:
    case = next(c for c in ff.build_cases() if c.id == "branch_inplace_early_overwrite_bad")
    r = client.post(
        "/api/check",
        files={"model": ("late.onnx", ff.serialize(case.model), "application/octet-stream")},
        data=_check_payload(case),
    )
    assert r.status_code == 200  # 布局违规是检查结果，不是协议错误
    body = r.json()
    assert body["ok"] is False
    assert body["executed_ops"] == 1
    assert body["error"]["code"] == "RELU_INPLACE_NOT_LAST_READ"
    assert body["error"]["tensor"] == "t"
    assert "#1 Relu" in body["error"]["operator"]
    assert any("#2 Add" in x for x in body["error"]["details"]["later_readers"])
    assert len(body["steps"]) == 1


def test_check_add_alias_and_oob_codes(client: TestClient) -> None:
    for cid, code, executed in [
        ("add_output_alias_bad", "ADD_OUTPUT_ALIAS", 1),
        ("oob_at_last_op_bad", "OUT_OF_BOUNDS", 2),
        ("unrelated_region_overlap_bad", "REGION_OVERLAP", 2),
        ("relu_partial_alias_bad", "RELU_PARTIAL_ALIAS", 1),
        ("missing_offset_bad", "MISSING_OFFSET", 1),
    ]:
        case = next(c for c in ff.build_cases() if c.id == cid)
        r = client.post(
            "/api/check",
            files={"model": (cid + ".onnx", ff.serialize(case.model), "application/octet-stream")},
            data=_check_payload(case),
        )
        body = r.json()
        assert body["ok"] is False, cid
        assert body["error"]["code"] == code, (cid, body["error"])
        assert body["executed_ops"] == executed, cid


def test_check_model_policy_rejection(client: TestClient) -> None:
    case = next(c for c in ff.build_cases() if c.id == "model_conv_rejected")
    r = client.post(
        "/api/check",
        files={"model": ("conv.onnx", ff.serialize(case.model), "application/octet-stream")},
        data=_check_payload(case),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["stage"] == "model_policy"
    assert body["error"]["code"] == "OP_NOT_ALLOWED"
    assert body["executed_ops"] == 0


def test_check_garbage_model_returns_400_envelope(client: TestClient) -> None:
    r = client.post(
        "/api/check",
        files={"model": ("bad.onnx", b"not an onnx file", "application/octet-stream")},
        data={"workspace_bytes": "64", "offsets": "{}", "input": "[1,2,3,4]"},
    )
    assert r.status_code == 400
    body = r.json()
    assert body["ok"] is False
    assert body["error"]["code"] == "MODEL_PARSE"
    assert body["executed_ops"] == 0


def test_check_bad_input_shape_returns_400(client: TestClient) -> None:
    case = next(c for c in ff.build_cases() if c.id == "seq_disjoint_ok")
    r = client.post(
        "/api/check",
        files={"model": ("seq.onnx", ff.serialize(case.model), "application/octet-stream")},
        data={"workspace_bytes": "64", "offsets": json.dumps(case.offsets), "input": "[1,2,3]"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INPUT_SHAPE_MISMATCH"


def test_inspect_garbage_returns_400(client: TestClient) -> None:
    r = client.post(
        "/api/inspect",
        files={"model": ("bad.onnx", b"not an onnx model", "application/octet-stream")},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MODEL_PARSE"


@pytest.mark.parametrize("field,value,code", [
    ("workspace_bytes", "abc", "WORKSPACE_SIZE_INVALID"),
    ("workspace_bytes", "0", "WORKSPACE_SIZE_INVALID"),
    ("offsets", "{not json", "OFFSETS_JSON"),
    ("offsets", '{"r1": -4}', "OFFSET_INVALID"),
    ("input", "", "INPUT_REQUIRED"),
])
def test_check_request_validation_400(client: TestClient, field: str, value: str, code: str) -> None:
    case = next(c for c in ff.build_cases() if c.id == "seq_disjoint_ok")
    data = {
        "workspace_bytes": str(case.workspace_bytes),
        "offsets": json.dumps(case.offsets),
        "input": json.dumps(case.input),
    }
    data[field] = value
    r = client.post(
        "/api/check",
        files={"model": ("seq.onnx", ff.serialize(case.model), "application/octet-stream")},
        data=data,
    )
    assert r.status_code == 400, (field, r.status_code, r.text)
    assert r.json()["error"]["code"] == code, r.json()


def test_identity_zero_ops_over_http(client: TestClient) -> None:
    case = next(c for c in ff.build_cases() if c.id == "identity_zero_ops_ok")
    r = client.post(
        "/api/check",
        files={"model": ("id.onnx", ff.serialize(case.model), "application/octet-stream")},
        data=_check_payload(case),
    )
    body = r.json()
    assert body["ok"] is True
    assert body["executed_ops"] == 0
    np.testing.assert_allclose(np.array(body["output"]["values"]).ravel(),
                               ff.SEQ_INPUT, atol=1e-6)


def test_demo_asset_case_runs_end_to_end(client: TestClient) -> None:
    onnx_bytes = (REPO / "app" / "static" / "demo" / "demo.onnx").read_bytes()
    demo_case = json.loads((REPO / "app" / "static" / "demo" / "demo_case.json").read_text("utf-8"))
    r = client.post(
        "/api/check",
        files={"model": (demo_case["filename"], onnx_bytes, "application/octet-stream")},
        data={
            "workspace_bytes": str(demo_case["workspace_bytes"]),
            "offsets": json.dumps(demo_case["offsets"]),
            "input": json.dumps(demo_case["input"]),
        },
    )
    body = r.json()
    assert body["ok"] is True
    assert body["executed_ops"] == demo_case["expected_executed_ops"]
    np.testing.assert_allclose(np.array(body["output"]["values"]).ravel(),
                               demo_case["expected_output"], atol=1e-6)
