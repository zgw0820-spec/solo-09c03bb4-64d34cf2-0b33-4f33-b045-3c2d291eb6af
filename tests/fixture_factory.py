"""自测夹具：构造覆盖各判定分支的 ONNX 模型与检查场景。

被以下内容复用：
- tests/test_domain.py / tests/test_api.py（pytest）
- scripts/build_fixtures.py（生成 tests/fixtures/*.onnx 与内置示例）
- scripts/selfcheck.py（端到端场景报告）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F = TensorProto.FLOAT
F16 = TensorProto.FLOAT16


# --------------------------------------------------------------------------- #
# 基础构造工具
# --------------------------------------------------------------------------- #
def vi(name: str, shape: list[Any], dtype: int = F) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, dtype, shape)


def const(name: str, values: np.ndarray) -> onnx.TensorProto:
    arr = np.asarray(values, dtype=np.float32)
    return numpy_helper.from_array(arr, name=name)


def graph_model(nodes, inputs, outputs, initializers=(), opset: int = 13) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, "qc_fixture_graph", list(inputs), list(outputs),
        initializer=list(initializers),
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="qc-layout-fixture",
    )
    model.ir_version = 8
    return model


def relu(name: str, x: str, y: str) -> onnx.NodeProto:
    return helper.make_node("Relu", [x], [y], name=name)


def add(name: str, a: str, b: str, y: str) -> onnx.NodeProto:
    return helper.make_node("Add", [a, b], [y], name=name)


def serialize(model: onnx.ModelProto) -> bytes:
    return model.SerializeToString()


# --------------------------------------------------------------------------- #
# 模型族
# --------------------------------------------------------------------------- #
def sequential_model() -> onnx.ModelProto:
    """x[4] -> Relu(relu_1: r1) -> Add(r1, bias=1) (add_1: a1) -> Relu(a1) (y)。"""
    bias = const("bias", [1.0, 1.0, 1.0, 1.0])
    nodes = [
        relu("relu_1", "x", "r1"),
        add("add_1", "r1", "bias", "a1"),
        relu("relu_2", "a1", "y"),
    ]
    return graph_model(nodes, [vi("x", [4])], [vi("y", [4])], [bias])


def inplace_ok_model() -> onnx.ModelProto:
    """x -> Add(x, 2) t -> Relu(t) r；t 仅被该 Relu 读取，r 与 t 同段合法。"""
    bias = const("bias", [2.0, 2.0, 2.0, 2.0])
    nodes = [
        add("add_t", "x", "bias", "t"),
        relu("relu_r", "t", "r"),
    ]
    return graph_model(nodes, [vi("x", [4])], [vi("r", [4])], [bias])


def inplace_late_reader_model() -> onnx.ModelProto:
    """t 被 Relu(u) 与后续 Add(t, bias2) 两个分支读取；Relu 想原地覆盖 t 必须被拒。"""
    bias1 = const("bias1", [10.0, 10.0, 10.0, 10.0])
    bias2 = const("bias2", [1.0, 2.0, 3.0, 4.0])
    nodes = [
        add("add_t", "x", "bias1", "t"),
        relu("relu_u", "t", "u"),
        add("add_v", "t", "bias2", "v"),
        relu("relu_y", "v", "y"),
    ]
    return graph_model(
        nodes, [vi("x", [4])], [vi("y", [4])], [bias1, bias2]
    )


def add_alias_model() -> onnx.ModelProto:
    """Relu(x)->r；Add(r, bias)->a 与 r 同段 —— Add 输出与本步输入重叠必须被拒。"""
    bias = const("bias", [1.0, 1.0, 1.0, 1.0])
    nodes = [
        relu("relu_r", "x", "r"),
        add("add_a", "r", "bias", "a"),
    ]
    return graph_model(nodes, [vi("x", [4])], [vi("a", [4])], [bias])


def branch_diamond_model() -> onnx.ModelProto:
    """x -> Relu p；p 同时被两条分支 Add 读取：q=Add(p,b1)、r=Add(p,b2)；y=Add(q,r)。"""
    b1 = const("bias1", [1.0, 1.0, 1.0, 1.0])
    b2 = const("bias2", [2.0, 2.0, 2.0, 2.0])
    nodes = [
        relu("relu_p", "x", "p"),
        add("add_q", "p", "bias1", "q"),
        add("add_r", "p", "bias2", "r"),
        add("add_y", "q", "r", "y"),
    ]
    return graph_model(
        nodes, [vi("x", [4])], [vi("y", [4])], [b1, b2]
    )


def conv_model() -> onnx.ModelProto:
    w = const("w", np.ones((1, 1, 1, 1), dtype=np.float32))
    node = helper.make_node(
        "Conv", ["x", "w"], ["c"], name="conv_1",
        kernel_shape=[1, 1], strides=[1, 1],
    )
    return graph_model(
        [node], [vi("x", [1, 1, 4, 4])], [vi("c", [1, 1, 4, 4])], [w]
    )


def broadcast_add_model() -> onnx.ModelProto:
    b = const("b", np.ones((2, 4), dtype=np.float32))
    node = add("add_bc", "x", "b", "y")
    return graph_model([node], [vi("x", [4])], [vi("y", [2, 4])], [b])


def two_inputs_model() -> onnx.ModelProto:
    node = add("add2", "x1", "x2", "y")
    return graph_model([node], [vi("x1", [4]), vi("x2", [4])], [vi("y", [4])])


def fp16_model() -> onnx.ModelProto:
    node = relu("relu_h", "x", "y")
    return graph_model(
        [node], [vi("x", [4], F16)], [vi("y", [4], F16)]
    )


def dynamic_model() -> onnx.ModelProto:
    node = relu("relu_d", "x", "y")
    return graph_model(
        [node],
        [vi("x", ["batch", 4])],
        [vi("y", ["batch", 4])],
    )


def external_data_model() -> onnx.ModelProto:
    w = helper.make_tensor("ext_w", F, [4], [1.0, 1.0, 1.0, 1.0])
    w.data_location = TensorProto.EXTERNAL
    entry = w.external_data.add()
    entry.key = "location"
    entry.value = "ext_weights.bin"
    node = add("add_ext", "x", "ext_w", "y")
    return graph_model([node], [vi("x", [4])], [vi("y", [4])], [w])


def identity_model() -> onnx.ModelProto:
    """零算子恒等图：图输出与图输入同名（单输入单输出仍成立）。"""
    return graph_model([], [vi("x", [4])], [vi("x", [4])])


def relu_x_model() -> onnx.ModelProto:
    """单 Relu：x -> y；用于验证对图输入本身的合法原地覆盖。"""
    return graph_model([relu("relu_y", "x", "y")], [vi("x", [4])], [vi("y", [4])])


def graph_input_branch_model() -> onnx.ModelProto:
    """n0 Relu(x)->r 想与 x 同段；n1 Add(x,bias)->z 之后仍读 x（分支保护）。"""
    bias = const("bias", [1.0, 1.0, 1.0, 1.0])
    nodes = [
        relu("relu_r", "x", "r"),
        add("add_z", "x", "bias", "z"),
        relu("relu_y", "z", "y"),
    ]
    return graph_model(nodes, [vi("x", [4])], [vi("y", [4])], [bias])


# --------------------------------------------------------------------------- #
# 场景定义
# --------------------------------------------------------------------------- #
@dataclass
class Case:
    id: str
    title: str
    model: onnx.ModelProto | None = None
    raw: bytes | None = None
    workspace_bytes: int = 64
    offsets: dict[str, int] = field(default_factory=dict)
    input: list[float] = field(default_factory=list)
    expect_ok: bool = True
    expected_code: str | None = None
    expected_executed: int | None = None
    expected_output: list[float] | None = None
    expect_tensor: str | None = None
    expect_operator_contains: str | None = None


SEQ_INPUT = [-1.0, 2.0, -3.0, 4.0]
SEQ_OUTPUT = [1.0, 3.0, 1.0, 5.0]


def build_cases() -> list[Case]:
    cases: list[Case] = []

    cases.append(Case(
        id="seq_disjoint_ok",
        title="顺序三算子、偏移互不相交（图输入走宿主数组）→ 成功，输出正确",
        model=sequential_model(),
        workspace_bytes=64,
        offsets={"r1": 0, "a1": 16, "y": 32},
        input=SEQ_INPUT,
        expect_ok=True, expected_executed=3, expected_output=SEQ_OUTPUT,
    ))

    cases.append(Case(
        id="seq_input_staged_ok",
        title="连图输入也分配工作区偏移并拷入 → 同样成功",
        model=sequential_model(),
        workspace_bytes=64,
        offsets={"x": 0, "r1": 16, "a1": 32, "y": 48},
        input=SEQ_INPUT,
        expect_ok=True, expected_executed=3, expected_output=SEQ_OUTPUT,
    ))

    cases.append(Case(
        id="inplace_relu_last_read_ok",
        title="Relu 输出与唯一输入同段，且本步是最后一次读取 → 合法原地写",
        model=inplace_ok_model(),
        workspace_bytes=16,
        offsets={"t": 0, "r": 0},
        input=[-5.0, 0.0, 3.0, -1.0],
        expect_ok=True, expected_executed=2,
        expected_output=[0.0, 2.0, 5.0, 1.0],
    ))

    cases.append(Case(
        id="branch_inplace_early_overwrite_bad",
        title="分支仍读取 t 时 Relu 同段覆盖 → 拒绝并指出张量 t 与 Relu/后续 Add",
        model=inplace_late_reader_model(),
        workspace_bytes=48,
        offsets={"t": 0, "u": 0, "v": 16, "y": 32},
        input=[1.0, 2.0, 3.0, 4.0],
        expect_ok=False, expected_code="RELU_INPLACE_NOT_LAST_READ",
        expected_executed=1, expect_tensor="t",
        expect_operator_contains="#1 Relu",
    ))

    cases.append(Case(
        id="add_output_alias_bad",
        title="Add 输出与本步输入同段 → 拒绝 ADD_OUTPUT_ALIAS",
        model=add_alias_model(),
        workspace_bytes=16,
        offsets={"r": 0, "a": 0},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="ADD_OUTPUT_ALIAS",
        expected_executed=1, expect_tensor="r",
        expect_operator_contains="#1 Add",
    ))

    cases.append(Case(
        id="oob_at_last_op_bad",
        title="末算子输出偏移越界 → 拒绝 OUT_OF_BOUNDS，已执行 2",
        model=sequential_model(),
        workspace_bytes=64,
        offsets={"r1": 0, "a1": 16, "y": 100},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="OUT_OF_BOUNDS",
        expected_executed=2, expect_tensor="y",
        expect_operator_contains="#2 Relu",
    ))

    cases.append(Case(
        id="oob_at_first_op_bad",
        title="首算子输出段就超出工作区 → 拒绝 OUT_OF_BOUNDS，已执行 0",
        model=sequential_model(),
        workspace_bytes=8,
        offsets={"r1": 0, "a1": 16, "y": 32},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="OUT_OF_BOUNDS",
        expected_executed=0, expect_tensor="r1",
        expect_operator_contains="#0 Relu",
    ))

    cases.append(Case(
        id="unrelated_region_overlap_bad",
        title="末 Relu 输出与更早的无关张量 r1 同段 → 冲突 REGION_OVERLAP",
        model=sequential_model(),
        workspace_bytes=64,
        offsets={"r1": 0, "a1": 16, "y": 0},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="REGION_OVERLAP",
        expected_executed=2, expect_tensor="r1",
        expect_operator_contains="#2 Relu",
    ))

    cases.append(Case(
        id="branch_diamond_disjoint_ok",
        title="菱形分支共享 p，全部段不相交 → 分支读取不被覆盖，输出正确",
        model=branch_diamond_model(),
        workspace_bytes=64,
        offsets={"p": 0, "q": 16, "r": 32, "y": 48},
        input=SEQ_INPUT,
        expect_ok=True, expected_executed=4,
        expected_output=[3.0, 7.0, 3.0, 11.0],
    ))

    cases.append(Case(
        id="relu_partial_alias_bad",
        title="Relu 输出与输入段部分重叠（偏移相差 4）→ RELU_PARTIAL_ALIAS",
        model=inplace_ok_model(),
        workspace_bytes=32,
        offsets={"t": 0, "r": 4},
        input=[-5.0, 0.0, 3.0, -1.0],
        expect_ok=False, expected_code="RELU_PARTIAL_ALIAS",
        expected_executed=1, expect_tensor="t",
        expect_operator_contains="#1 Relu",
    ))

    cases.append(Case(
        id="alignment_bad",
        title="偏移非 4 字节对齐 → ALIGNMENT",
        model=sequential_model(),
        workspace_bytes=64,
        offsets={"r1": 2, "a1": 16, "y": 32},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="ALIGNMENT",
        expected_executed=0,
    ))

    cases.append(Case(
        id="missing_offset_bad",
        title="中间/输出张量漏填偏移 → MISSING_OFFSET（首算子已执行）",
        model=sequential_model(),
        workspace_bytes=64,
        offsets={"r1": 0},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="MISSING_OFFSET",
        expected_executed=1, expect_tensor="a1",
        expect_operator_contains="#1 Add",
    ))

    cases.append(Case(
        id="overlap_staged_graph_input_bad",
        title="末算子输出与已载入工作区的图输入同段、但并非读取该输入 → 冲突指向图输入 x",
        model=sequential_model(),
        workspace_bytes=64,
        offsets={"x": 0, "r1": 16, "a1": 32, "y": 0},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="REGION_OVERLAP",
        expected_executed=2, expect_tensor="x",
        expect_operator_contains="#2 Relu",
    ))

    cases.append(Case(
        id="identity_zero_ops_ok",
        title="零算子恒等图（输入即输出、不填偏移）→ 已执行 0，输出等于试跑输入",
        model=identity_model(),
        workspace_bytes=16,
        offsets={},
        input=SEQ_INPUT,
        expect_ok=True, expected_executed=0, expected_output=SEQ_INPUT,
    ))

    cases.append(Case(
        id="inplace_graph_input_last_read_ok",
        title="单 Relu 对图输入 x 同段原地覆盖，x 仅此一次读取 → 合法",
        model=relu_x_model(),
        workspace_bytes=16,
        offsets={"x": 0, "y": 0},
        input=SEQ_INPUT,
        expect_ok=True, expected_executed=1, expected_output=[0.0, 2.0, 0.0, 4.0],
    ))

    cases.append(Case(
        id="inplace_graph_input_branch_bad",
        title="图输入 x 之后还被 Add 分支读取时，首步 Relu 同段覆盖 x → 拒绝",
        model=graph_input_branch_model(),
        workspace_bytes=48,
        offsets={"x": 0, "r": 0, "z": 16, "y": 32},
        input=SEQ_INPUT,
        expect_ok=False, expected_code="RELU_INPLACE_NOT_LAST_READ",
        expected_executed=0, expect_tensor="x",
        expect_operator_contains="#0 Relu",
    ))

    # ---- 模型策略类（/api/check 在策略阶段拒绝） ----
    cases.append(Case(
        id="model_conv_rejected",
        title="含 Conv 算子 → OP_NOT_ALLOWED",
        model=conv_model(),
        input=[0.0] * 16,
        expect_ok=False, expected_code="OP_NOT_ALLOWED", expected_executed=0,
        expect_operator_contains="#0 Conv",
    ))
    cases.append(Case(
        id="model_broadcast_add_rejected",
        title="Add 输入形状不同（广播）→ BROADCAST_NOT_ALLOWED",
        model=broadcast_add_model(),
        input=[1.0, 2.0, 3.0, 4.0],
        expect_ok=False, expected_code="BROADCAST_NOT_ALLOWED", expected_executed=0,
    ))
    cases.append(Case(
        id="model_two_inputs_rejected",
        title="两个图输入 → MODEL_INPUT_COUNT",
        model=two_inputs_model(),
        input=[1.0, 2.0, 3.0, 4.0],
        expect_ok=False, expected_code="MODEL_INPUT_COUNT", expected_executed=0,
    ))
    cases.append(Case(
        id="model_fp16_rejected",
        title="float16 张量 → MODEL_DTYPE",
        model=fp16_model(),
        input=[1.0, 2.0, 3.0, 4.0],
        expect_ok=False, expected_code="MODEL_DTYPE", expected_executed=0,
    ))
    cases.append(Case(
        id="model_dynamic_rejected",
        title="动态形状维度 → MODEL_DYNAMIC_SHAPE",
        model=dynamic_model(),
        input=[1.0, 2.0, 3.0, 4.0],
        expect_ok=False, expected_code="MODEL_DYNAMIC_SHAPE", expected_executed=0,
    ))
    cases.append(Case(
        id="model_external_data_rejected",
        title="引用外部权重文件 → MODEL_EXTERNAL_DATA",
        model=external_data_model(),
        input=[1.0, 2.0, 3.0, 4.0],
        expect_ok=False, expected_code="MODEL_EXTERNAL_DATA", expected_executed=0,
    ))
    cases.append(Case(
        id="model_garbage_bytes_rejected",
        title="上传非 ONNX 字节 → MODEL_PARSE（HTTP 400 信封）",
        raw=b"this is definitely not an onnx model \x00\x01\x02",
        input=[1.0, 2.0, 3.0, 4.0],
        expect_ok=False, expected_code="MODEL_PARSE", expected_executed=0,
    ))

    return cases


DEMO_CASE = {
    "filename": "quality_box_demo.onnx",
    "title": "质检盒示例：Relu → Add(+1 偏置) → Relu",
    "workspace_bytes": 64,
    "offsets": {"r1": 0, "a1": 16, "y": 32},
    "input": [-2.0, 1.0, -3.0, 4.0],
    "expected_output": [1.0, 2.0, 1.0, 5.0],
    "expected_executed_ops": 3,
}
