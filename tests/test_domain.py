"""核心领域逻辑测试：全场景参数化 + 原地写字节级验证 + 输入解析。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import fixture_factory as ff  # noqa: E402
from app.domain import (  # noqa: E402
    LayoutEngine,
    LayoutViolation,
    analyze_model,
    parse_offsets,
    parse_trial_input,
    run_check,
    suggest_layout,
)

CASES = ff.build_cases()


def _model_bytes(case: ff.Case) -> bytes:
    return case.raw if case.raw is not None else ff.serialize(case.model)


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_scenario(case: ff.Case) -> None:
    """每个夹具场景都必须得到预期的 ok / 错误码 / 已执行算子数 / 输出。"""
    try:
        graph = analyze_model(_model_bytes(case), case.id)
    except Exception as exc:  # 解析类错误（垃圾字节）
        assert case.expected_code == "MODEL_PARSE"
        assert "MODEL_PARSE" in str(exc) or getattr(exc, "code", "") == "MODEL_PARSE"
        return

    if graph.error_issues:
        assert case.expect_ok is False
        codes = [i.code for i in graph.error_issues]
        assert case.expected_code in codes, f"{case.id}: 期望 {case.expected_code}，实际 {codes}"
        return

    trial = parse_trial_input(json.dumps(case.input), graph.input_tensor)
    try:
        result = run_check(graph, case.workspace_bytes, dict(case.offsets), trial)
    except LayoutViolation as exc:
        p = exc.payload()
        assert case.expect_ok is False
        assert p["error"]["code"] == case.expected_code, p["error"]
        assert p["executed_ops"] == case.expected_executed, (
            f"{case.id}: executed={p['executed_ops']} 期望 {case.expected_executed}"
        )
        if case.expect_tensor:
            assert case.expect_tensor in (p["error"].get("tensor") or ""), p["error"]
        if case.expect_operator_contains:
            assert case.expect_operator_contains in (p["error"].get("operator") or ""), p["error"]
        # 失败时已完成步骤数必须与计数一致
        assert len(p["steps"]) == p["executed_ops"]
        return

    assert case.expect_ok is True, f"{case.id} 本应失败却成功：{result}"
    assert result["ok"] is True
    assert result["executed_ops"] == case.expected_executed
    assert len(result["steps"]) == case.expected_executed
    if case.expected_output is not None:
        got = np.array(result["output"]["values"], dtype=np.float32).reshape(-1)
        exp = np.array(case.expected_output, dtype=np.float32)
        assert got.shape == exp.shape
        np.testing.assert_allclose(got, exp, atol=1e-6)


def test_inplace_relu_actually_writes_same_segment() -> None:
    """合法原地 Relu：输出视图与输入视图指向同一工作区字节，且字节确实被 Relu 结果覆盖。"""
    graph = analyze_model(ff.serialize(ff.inplace_ok_model()), "inplace_ok")
    trial = parse_trial_input(json.dumps([-5.0, 0.0, 3.0, -1.0]), graph.input_tensor)

    engine = LayoutEngine(graph, 16, {"t": 0, "r": 0}, trial)
    result = engine.run()

    assert result["ok"] is True
    assert result["inplace_writes"] and result["inplace_writes"][0]["index"] == 1
    relu_step = result["steps"][1]
    assert relu_step["inplace"] is True

    # 两个张量名的 float32 视图共享同一内存段
    assert engine.views["t"].ctypes.data == engine.views["r"].ctypes.data
    # 工作区 16 字节现在是 Relu 结果 [0,2,5,1]，而不是 Add 的 [-3,2,5,1]
    ws = np.frombuffer(engine.workspace, dtype=np.float32)
    np.testing.assert_allclose(ws, [0.0, 2.0, 5.0, 1.0], atol=1e-7)
    # 通过输入名拿到的视图也已看到覆盖后的值
    np.testing.assert_allclose(engine.values["t"], [0.0, 2.0, 5.0, 1.0], atol=1e-7)


def test_disjoint_layout_preserves_input_segment() -> None:
    """对照实验：同一模型用不相交布局时，t 段保留 Add 结果，r 段是 Relu 结果，输出一致。"""
    graph = analyze_model(ff.serialize(ff.inplace_ok_model()), "inplace_disjoint")
    trial = parse_trial_input(json.dumps([-5.0, 0.0, 3.0, -1.0]), graph.input_tensor)

    engine = LayoutEngine(graph, 32, {"t": 0, "r": 16}, trial)
    result = engine.run()
    assert result["ok"] is True
    assert result["inplace_writes"] == []

    ws = np.frombuffer(engine.workspace, dtype=np.float32)
    np.testing.assert_allclose(ws[:4], [-3.0, 2.0, 5.0, 1.0], atol=1e-7)   # t 未被覆盖
    np.testing.assert_allclose(ws[4:8], [0.0, 2.0, 5.0, 1.0], atol=1e-7)  # r
    np.testing.assert_allclose(result["output"]["values"], [0.0, 2.0, 5.0, 1.0], atol=1e-7)


def test_branch_reader_prevents_early_overwrite_bytes() -> None:
    """分支仍需读取 t 时，原地 Relu 在执行前被拒，t 段字节保持 Add 结果（未被提前覆盖）。"""
    graph = analyze_model(ff.serialize(ff.inplace_late_reader_model()), "late_reader")
    trial = parse_trial_input(json.dumps([1.0, 2.0, 3.0, 4.0]), graph.input_tensor)

    engine = LayoutEngine(graph, 48, {"t": 0, "u": 0, "v": 16, "y": 32}, trial)
    with pytest.raises(LayoutViolation) as ei:
        engine.run()

    err = ei.value.issue
    assert err.code == "RELU_INPLACE_NOT_LAST_READ"
    assert ei.value.executed_ops == 1  # 仅 Add(t) 完成
    assert err.details["later_reader_indices"] == [2]
    assert any("#2 Add" in label for label in err.details["later_readers"])

    # 关键：被保护的 t 段仍是 Add 结果 [11,12,13,14]，Relu 没有写入
    ws = np.frombuffer(engine.workspace, dtype=np.float32)
    np.testing.assert_allclose(ws[:4], [11.0, 12.0, 13.0, 14.0], atol=1e-7)


def test_branch_diamond_all_reads_survive() -> None:
    """菱形分支中 p 被两个后续 Add 读取；不相交布局下四次算子全部正确。"""
    graph = analyze_model(ff.serialize(ff.branch_diamond_model()), "diamond")
    trial = parse_trial_input(json.dumps(ff.SEQ_INPUT), graph.input_tensor)
    result = run_check(graph, 64, {"p": 0, "q": 16, "r": 32, "y": 48}, trial)
    assert result["ok"] is True
    np.testing.assert_allclose(result["output"]["values"], [3.0, 7.0, 3.0, 11.0], atol=1e-6)
    # p 段在两个分支读取后仍为 Relu(p) 的值
    engine = LayoutEngine(graph, 64, {"p": 0, "q": 16, "r": 32, "y": 48}, trial)
    engine.run()
    np.testing.assert_allclose(np.frombuffer(engine.workspace, dtype=np.float32)[:4],
                               [0.0, 2.0, 0.0, 4.0], atol=1e-7)


def test_graph_input_inplace_relu_byte_write() -> None:
    """对图输入 x 本身的合法原地 Relu：试跑输入被拷入工作区后被 Relu 同段覆盖。"""
    graph = analyze_model(ff.serialize(ff.relu_x_model()), "relu_x")
    trial = parse_trial_input(json.dumps(ff.SEQ_INPUT), graph.input_tensor)
    engine = LayoutEngine(graph, 16, {"x": 0, "y": 0}, trial)
    result = engine.run()
    assert result["ok"] is True
    assert result["steps"][0]["inplace"] is True
    assert engine.views["x"].ctypes.data == engine.views["y"].ctypes.data
    np.testing.assert_allclose(np.frombuffer(engine.workspace, dtype=np.float32),
                               [0.0, 2.0, 0.0, 4.0], atol=1e-7)
    np.testing.assert_allclose(result["output"]["values"], [0.0, 2.0, 0.0, 4.0], atol=1e-7)


def test_graph_input_branch_early_overwrite_blocked() -> None:
    """图输入 x 还被后续 Add 读取时，首步 Relu 原地覆盖在执行前被拒，x 保持试跑原值。"""
    graph = analyze_model(ff.serialize(ff.graph_input_branch_model()), "x_branch")
    trial = parse_trial_input(json.dumps(ff.SEQ_INPUT), graph.input_tensor)
    engine = LayoutEngine(graph, 48, {"x": 0, "r": 0, "z": 16, "y": 32}, trial)
    with pytest.raises(LayoutViolation) as ei:
        engine.run()
    assert ei.value.issue.code == "RELU_INPLACE_NOT_LAST_READ"
    assert ei.value.executed_ops == 0
    assert ei.value.issue.details["later_reader_indices"] == [1]
    # x 段仍是原始试跑输入 [-1,2,-3,4]
    np.testing.assert_allclose(np.frombuffer(engine.workspace, dtype=np.float32)[:4],
                               ff.SEQ_INPUT, atol=1e-7)


def test_suggested_layout_is_always_runnable() -> None:
    """一键紧凑排布给出的布局必须能成功运行且输出与直接 NumPy 参考一致。"""
    graph = analyze_model(ff.serialize(ff.sequential_model()), "seq")
    sug = suggest_layout(graph)
    trial = parse_trial_input(json.dumps(ff.SEQ_INPUT), graph.input_tensor)
    result = run_check(graph, sug["workspace_bytes"], sug["offsets"], trial)
    assert result["ok"] is True
    np.testing.assert_allclose(result["output"]["values"], ff.SEQ_OUTPUT, atol=1e-6)


def test_input_parsing_variants() -> None:
    graph = analyze_model(ff.serialize(ff.sequential_model()), "seq")
    ti = graph.input_tensor
    a = parse_trial_input(json.dumps([-1, 2, -3, 4]), ti)
    b = parse_trial_input("[-1, 2, -3, 4]", ti)
    c = parse_trial_input("-1 2 -3 4", ti)
    d = parse_trial_input("-1,2,-3,4", ti)
    e = parse_trial_input("[[-1],[2],[-3],[4]]", ti)  # 元素数相同但形状不同 -> reshape 失败?
    # 上面嵌套形状 (4,1) 与 (4,) 元素数相同，允许 reshape
    for arr in (a, b, c, d):
        np.testing.assert_allclose(arr, [-1, 2, -3, 4], atol=1e-7)
    assert e.shape == (4,)


def test_input_shape_mismatch_rejected() -> None:
    from app.domain import CheckError
    graph = analyze_model(ff.serialize(ff.sequential_model()), "seq")
    with pytest.raises(CheckError) as ei:
        parse_trial_input("[1,2,3]", graph.input_tensor)
    assert ei.value.code == "INPUT_SHAPE_MISMATCH"


def test_offsets_parsing_and_unknown_warning() -> None:
    assert parse_offsets('{"t": 0, "r": "16"}') == {"t": 0, "r": 16}
    with pytest.raises(Exception):
        parse_offsets('{"t": -1}')
    with pytest.raises(Exception):
        parse_offsets("not json")
    graph = analyze_model(ff.serialize(ff.inplace_ok_model()), "inplace")
    trial = parse_trial_input(json.dumps([-5, 0, 3, -1]), graph.input_tensor)
    result = run_check(graph, 32, {"t": 0, "r": 16, "ghost": 0}, trial)
    assert result["ok"] is True
    assert any("ghost" in w for w in result["warnings"])
