"""质检盒固件工作区布局核对器 —— 核心领域逻辑。

职责：
1. 解析并校验“自包含、单输入单输出、静态 float32、仅含不广播 Add / Relu”的 ONNX；
2. 按模型中算子的顺序，在工程师填写的字节工作区布局上用 NumPy 实际运行；
3. 实施布局规则：
   - 任何张量段不得越出工作区，冲突区间必须指出张量与算子；
   - Add 的输出段必须与本步输入段分开；
   - Relu 仅当其输入在本步之后不再被任何算子读取（本步是最后一次读取）时，
     才允许输出与输入同段（原地覆盖整段）；
   - 供后续分支读取的张量不能被提前覆盖。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

FLOAT32_ELEM_TYPE = TensorProto.FLOAT
FLOAT32_BYTES = 4

DTYPE_NAME: dict[int, str] = {
    TensorProto.FLOAT: "float32",
    TensorProto.FLOAT16: "float16",
    TensorProto.DOUBLE: "float64",
    TensorProto.INT8: "int8",
    TensorProto.UINT8: "uint8",
    TensorProto.INT16: "int16",
    TensorProto.UINT16: "uint16",
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int64",
    TensorProto.BOOL: "bool",
}

ALLOWED_OPS = ("Add", "Relu")


# --------------------------------------------------------------------------- #
# 错误类型
# --------------------------------------------------------------------------- #
class CheckError(Exception):
    """请求级错误（无法构成一次检查），对应 HTTP 400。"""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ModelParseError(CheckError):
    """上传内容不是可解析的 ONNX / 模型文件为空。"""


@dataclass
class Issue:
    code: str
    message: str
    tensor: str | None = None
    operator: str | None = None
    severity: str = "error"
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"code": self.code, "message": self.message, "severity": self.severity}
        if self.tensor is not None:
            d["tensor"] = self.tensor
        if self.operator is not None:
            d["operator"] = self.operator
        if self.details:
            d["details"] = self.details
        return d


class LayoutViolation(Exception):
    """布局/执行阶段发现的违规；携带已成功执行的算子数与已完成步骤。"""

    def __init__(self, issue: Issue, executed_ops: int = 0, total_ops: int = 0, steps: list[dict] | None = None):
        super().__init__(issue.message)
        self.issue = issue
        self.executed_ops = executed_ops
        self.total_ops = total_ops
        self.steps = steps or []

    def payload(self) -> dict[str, Any]:
        return {
            "ok": False,
            "executed_ops": self.executed_ops,
            "total_ops": self.total_ops,
            "error": self.issue.to_dict(),
            "steps": self.steps,
        }


# --------------------------------------------------------------------------- #
# 模型数据结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TensorInfo:
    name: str
    #: 静态形状；含动态维/未知维时为含 None 的元组，完全未知时为 None
    shape: tuple[int | None, ...] | None
    dtype: str

    @property
    def is_static(self) -> bool:
        return self.shape is not None and all(isinstance(d, int) and d > 0 for d in self.shape)

    @property
    def count(self) -> int | None:
        if not self.is_static or self.shape is None:
            return None
        n = 1
        for d in self.shape:  # type: ignore[union-attr]
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int | None:
        n = self.count
        if n is None:
            return None
        return n * int(np.dtype(self.dtype).itemsize)


@dataclass
class NodeInfo:
    index: int
    name: str
    op: str
    inputs: list[str]
    outputs: list[str]

    @property
    def label(self) -> str:
        text = f"#{self.index} {self.op}"
        if self.name:
            text += f"（{self.name}）"
        return text


@dataclass
class ModelGraph:
    filename: str
    ir_version: int | None
    opset: str
    input_name: str | None
    output_name: str | None
    tensors: dict[str, TensorInfo]
    initializers: dict[str, np.ndarray]
    nodes: list[NodeInfo]
    issues: list[Issue]
    #: 张量名 -> 产出它的算子下标（图输入/常量不在其中）
    producer: dict[str, int] = field(default_factory=dict)
    #: 张量名 -> 读取它的算子下标列表（按模型顺序）
    readers: dict[str, list[int]] = field(default_factory=dict)

    @property
    def error_issues(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def input_tensor(self) -> TensorInfo:
        assert self.input_name is not None
        return self.tensors[self.input_name]

    def role_of(self, name: str) -> str:
        if name in self.initializers:
            return "initializer"
        is_in = name == self.input_name
        is_out = name == self.output_name
        if is_in and is_out:
            return "input_output"
        if is_in:
            return "graph_input"
        if is_out:
            return "graph_output"
        return "intermediate"


# --------------------------------------------------------------------------- #
# ONNX 解析与策略校验
# --------------------------------------------------------------------------- #
def _shape_from_value_info(vi: Any) -> tuple[int | None, ...] | None:
    tt = vi.type.tensor_type
    if tt is None or not tt.HasField("elem_type"):
        return None
    dims: list[int | None] = []
    for dim in tt.shape.dim:
        if dim.HasField("dim_param") and dim.dim_param:
            dims.append(None)
        elif dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    return tuple(dims)


def analyze_model(data: bytes | bytearray, filename: str = "model.onnx") -> ModelGraph:
    """解析 ONNX 字节并做全部静态策略校验；策略问题放在 ``graph.issues`` 中。"""
    if not data:
        raise ModelParseError("MODEL_EMPTY", "上传的模型文件为空。")
    if not isinstance(data, (bytes, bytearray)):
        raise ModelParseError("MODEL_PARSE", "模型数据不是字节流。")

    try:
        model = onnx.load_from_string(bytes(data))
    except Exception as exc:  # noqa: BLE001 - 任何 protobuf/ONNX 解析失败都转成可读错误
        raise ModelParseError(
            "MODEL_PARSE", f"无法把上传内容解析为 ONNX 模型：{type(exc).__name__}: {exc}"
        ) from exc

    graph_proto = model.graph
    issues: list[Issue] = []

    # 自包含检查：初始张量不得引用外部数据文件
    external = [
        init.name
        for init in graph_proto.initializer
        if init.data_location == TensorProto.EXTERNAL or len(init.external_data) > 0
    ]
    if external:
        issues.append(
            Issue(
                "MODEL_EXTERNAL_DATA",
                "模型引用了外部数据文件（" + "、".join(external) + "），不是自包含模型；"
                "请把权重内嵌保存为单个 .onnx 后再上传。",
                tensor="、".join(external),
            )
        )

    # 形状推断（失败不致命，下面对 Add/Relu 做最小手工推断）
    inferred = model
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except Exception:  # noqa: BLE001
        inferred = model
    g = inferred.graph

    tensors: dict[str, TensorInfo] = {}

    def register(name: str, elem_type: int | None, shape: tuple[int | None, ...] | None) -> None:
        if elem_type is None:
            dtype = "unknown"
        else:
            dtype = DTYPE_NAME.get(elem_type, f"type{elem_type}")
        # 已有的更完整信息不覆盖
        if name not in tensors or (tensors[name].shape is None and shape is not None):
            tensors[name] = TensorInfo(name=name, shape=shape, dtype=dtype)

    for vi in list(g.input) + list(g.output) + list(g.value_info):
        tt = vi.type.tensor_type
        elem = tt.elem_type if tt is not None and tt.HasField("elem_type") else None
        register(vi.name, elem, _shape_from_value_info(vi))

    # 内嵌初始常量
    initializers: dict[str, np.ndarray] = {}
    for init in graph_proto.initializer:
        try:
            arr = numpy_helper.to_array(init)
        except Exception as exc:  # noqa: BLE001
            issues.append(
                Issue("INITIALIZER_READ", f"无法读取内嵌初始张量「{init.name}」：{exc}", tensor=init.name)
            )
            continue
        initializers[init.name] = arr
        if init.name not in tensors:
            register(init.name, init.data_type, tuple(int(d) for d in arr.shape))
        else:
            ti = tensors[init.name]
            tensors[init.name] = TensorInfo(init.name, tuple(int(d) for d in arr.shape), str(arr.dtype))

    input_name = g.input[0].name if len(g.input) == 1 else (g.input[0].name if g.input else None)
    output_name = g.output[0].name if len(g.output) == 1 else (g.output[0].name if g.output else None)

    if len(g.input) != 1:
        issues.append(
            Issue(
                "MODEL_INPUT_COUNT",
                f"要求单输入模型，实际图输入数量为 {len(g.input)}"
                f"（{[v.name for v in g.input]}）。",
            )
        )
    if len(g.output) != 1:
        issues.append(
            Issue(
                "MODEL_OUTPUT_COUNT",
                f"要求单输出模型，实际图输出数量为 {len(g.output)}"
                f"（{[v.name for v in g.output]}）。",
            )
        )

    nodes = [
        NodeInfo(index=i, name=node.name or "", op=node.op_type,
                 inputs=list(node.input), outputs=list(node.output))
        for i, node in enumerate(g.node)
    ]

    # 算子白名单与元数
    for nd in nodes:
        if nd.op not in ALLOWED_OPS:
            issues.append(
                Issue(
                    "OP_NOT_ALLOWED",
                    f"算子 {nd.label} 的类型是 {nd.op}，本工具只允许不广播的 Add 与 Relu。",
                    operator=nd.label,
                )
            )
            continue
        if nd.op == "Add" and (len(nd.inputs) != 2 or len(nd.outputs) != 1):
            issues.append(
                Issue("OP_ARITY",
                      f"Add 算子 {nd.label} 应有 2 个输入、1 个输出，实际为 "
                      f"{len(nd.inputs)} 个输入、{len(nd.outputs)} 个输出。",
                      operator=nd.label)
            )
        if nd.op == "Relu" and (len(nd.inputs) != 1 or len(nd.outputs) != 1):
            issues.append(
                Issue("OP_ARITY",
                      f"Relu 算子 {nd.label} 应有 1 个输入、1 个输出，实际为 "
                      f"{len(nd.inputs)} 个输入、{len(nd.outputs)} 个输出。",
                      operator=nd.label)
            )

    # 按算子顺序补全缺失的输出形状（Add/Relu 均保持输入形状）
    producer: dict[str, int] = {}
    for nd in nodes:
        for out_name in nd.outputs:
            if out_name in producer:
                issues.append(
                    Issue("DUPLICATE_PRODUCER",
                          f"张量「{out_name}」被多个算子输出，存在重复生产者。",
                          tensor=out_name, operator=nd.label)
                )
            producer[out_name] = nd.index
        if nd.op in ALLOWED_OPS and nd.outputs:
            out_name = nd.outputs[0]
            if out_name not in tensors:
                known = [tensors.get(n) for n in nd.inputs if n]
                if known and all(t is not None for t in known):
                    base = known[0]
                    assert base is not None
                    tensors[out_name] = TensorInfo(out_name, base.shape, base.dtype)

    # 所有相关张量必须是静态 float32
    def check_tensor_basic(name: str | None, where: str) -> None:
        if not name:
            return
        ti = tensors.get(name)
        if ti is None:
            issues.append(Issue("TENSOR_UNKNOWN", f"{where}引用了未知张量「{name}」，且无法推断其形状。", tensor=name))
            return
        if ti.dtype != "float32":
            issues.append(
                Issue("MODEL_DTYPE",
                      f"张量「{name}」的数据类型为 {ti.dtype}，本工具只支持静态 float32 模型。",
                      tensor=name)
            )
        if not ti.is_static:
            issues.append(
                Issue("MODEL_DYNAMIC_SHAPE",
                      f"张量「{name}」的形状 {list(ti.shape) if ti.shape else '未知'} 含动态维或非正维度，"
                      "要求完全静态的形状。",
                      tensor=name)
            )

    check_tensor_basic(input_name, "图输入")
    check_tensor_basic(output_name, "图输出")
    for nd in nodes:
        for n in nd.inputs:
            check_tensor_basic(n, f"算子 {nd.label} 的输入")
        for n in nd.outputs:
            check_tensor_basic(n, f"算子 {nd.label} 的输出")

    # 名称解析与“按模型顺序”的依赖方向
    for nd in nodes:
        for iname in nd.inputs:
            if not iname or iname in initializers or iname == input_name:
                continue
            p = producer.get(iname)
            if p is None:
                issues.append(
                    Issue("TENSOR_UNRESOLVED",
                          f"算子 {nd.label} 的输入「{iname}」既不是图输入或内嵌常量，"
                          "也没有任何算子产出它。",
                          tensor=iname, operator=nd.label)
                )
            elif p >= nd.index:
                issues.append(
                    Issue("USE_BEFORE_PRODUCED",
                          f"按模型中的算子顺序，{nd.label} 读取「{iname}」时，"
                          f"该张量要到更靠后的算子 #{p} 才产出；请确认/调整算子顺序。",
                          tensor=iname, operator=nd.label)
                )

    # Add 不广播：两个输入形状必须逐维相同
    for nd in nodes:
        if nd.op != "Add" or len(nd.inputs) != 2:
            continue
        a, b = nd.inputs[0], nd.inputs[1]
        ta, tb = tensors.get(a), tensors.get(b)
        if ta is not None and tb is not None and ta.shape != tb.shape and ta.is_static and tb.is_static:
            issues.append(
                Issue("BROADCAST_NOT_ALLOWED",
                      f"Add 算子 {nd.label} 的两个输入形状不同：「{a}」={list(ta.shape)}，"
                      f"「{b}」={list(tb.shape)}。本工具只接受形状完全相同、不发生广播的 Add。",
                      tensor=f"{a} / {b}", operator=nd.label)
            )

    readers: dict[str, list[int]] = {}
    for nd in nodes:
        for n in nd.inputs:
            if n:
                readers.setdefault(n, []).append(nd.index)

    opset = "; ".join(
        f"{op.domain or 'ai.onnx'}:{op.version}" for op in model.opset_import
    ) or "unknown"

    return ModelGraph(
        filename=filename,
        ir_version=int(model.ir_version) if model.ir_version else None,
        opset=opset,
        input_name=input_name,
        output_name=output_name,
        tensors=tensors,
        initializers=initializers,
        nodes=nodes,
        issues=issues,
        producer=producer,
        readers=readers,
    )


# --------------------------------------------------------------------------- #
# 请求参数解析
# --------------------------------------------------------------------------- #
def parse_workspace_bytes(raw: str | int) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        w = raw
    else:
        text = str(raw).strip()
        try:
            w = int(text)
        except ValueError as exc:
            raise CheckError("WORKSPACE_SIZE_INVALID", "工作区字节数必须是整数（单位：字节）。") from exc
    if w <= 0:
        raise CheckError("WORKSPACE_SIZE_INVALID", "工作区字节数必须大于 0。")
    return w


def parse_offsets(raw: str | dict[str, int] | None) -> dict[str, int]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        obj = raw
    else:
        text = raw.strip()
        if not text:
            return {}
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CheckError("OFFSETS_JSON", f"张量偏移配置不是合法 JSON：{exc}") from exc
    if not isinstance(obj, dict):
        raise CheckError("OFFSETS_JSON", "偏移配置必须是“张量名 → 字节偏移”的 JSON 对象。")
    offsets: dict[str, int] = {}
    for name, value in obj.items():
        if isinstance(value, bool):
            raise CheckError("OFFSET_INVALID", f"张量「{name}」的偏移必须是非负整数，收到布尔值 {value!r}。")
        if isinstance(value, int):
            off = value
        elif isinstance(value, str) and value.strip().lstrip("+").isdigit():
            off = int(value.strip())
        else:
            raise CheckError("OFFSET_INVALID", f"张量「{name}」的偏移必须是非负整数，收到 {value!r}。")
        if off < 0:
            raise CheckError("OFFSET_INVALID", f"张量「{name}」的字节偏移不能为负数（{off}）。")
        offsets[str(name)] = off
    return offsets


def parse_trial_input(raw: str, tensor: TensorInfo) -> np.ndarray:
    text = (raw or "").strip()
    if not text:
        raise CheckError("INPUT_REQUIRED", "请填写试跑输入数值（JSON 数组或空格/逗号分隔的数字）。")
    data: Any = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        tokens = text.replace(",", " ").split()
        try:
            data = [float(t) for t in tokens]
        except ValueError as exc:
            raise CheckError(
                "INPUT_PARSE",
                "试跑输入无法解析：请提供 JSON 数组（例如 [-1, 2, 3, 4]），或用空格/逗号分隔的数值。",
            ) from exc

    try:
        arr = np.asarray(data, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise CheckError("INPUT_PARSE", f"试跑输入包含无法转为 float32 的内容：{exc}") from exc

    if not tensor.is_static or tensor.shape is None:
        raise CheckError("MODEL_DYNAMIC_SHAPE", "模型输入形状不是完全静态的，无法核对试跑输入。")
    target_shape = tuple(int(d) for d in tensor.shape)  # type: ignore[arg-type]

    if arr.shape != target_shape:
        expected_n = int(np.prod(target_shape)) if target_shape else 1
        if arr.size == expected_n:
            arr = arr.reshape(target_shape)
        else:
            raise CheckError(
                "INPUT_SHAPE_MISMATCH",
                f"试跑输入形状 {list(arr.shape)}（{arr.size} 个元素）与模型输入「{tensor.name}」"
                f"要求的形状 {list(target_shape)}（{expected_n} 个元素）不一致。",
                details={"expected_shape": list(target_shape), "received_shape": list(arr.shape),
                         "expected_elements": expected_n, "received_elements": int(arr.size)},
            )
    return np.array(arr, dtype=np.float32, copy=True)


# --------------------------------------------------------------------------- #
# 布局建议（顺序紧凑排布，仅用于“一键自动排布”，本身永远满足不相交）
# --------------------------------------------------------------------------- #
def suggest_layout(graph: ModelGraph) -> dict[str, Any]:
    names: list[str] = []
    if graph.input_name:
        names.append(graph.input_name)
    for nd in graph.nodes:
        for out in nd.outputs:
            if out not in names:
                names.append(out)
    if graph.output_name and graph.output_name not in names:
        names.append(graph.output_name)

    offsets: dict[str, int] = {}
    cursor = 0
    for name in names:
        ti = graph.tensors.get(name)
        if ti is None or name in graph.initializers or ti.nbytes is None:
            continue
        offsets[name] = cursor
        cursor += ti.nbytes
    return {"offsets": offsets, "workspace_bytes": cursor}


def graph_inspect_payload(graph: ModelGraph) -> dict[str, Any]:
    ordered: list[str] = []
    if graph.input_name:
        ordered.append(graph.input_name)
    for nd in graph.nodes:
        for out in nd.outputs:
            if out not in ordered:
                ordered.append(out)
    if graph.output_name and graph.output_name not in ordered:
        ordered.append(graph.output_name)
    for name in graph.tensors:
        if name not in ordered:
            ordered.append(name)

    def tensor_row(name: str) -> dict[str, Any]:
        ti = graph.tensors[name]
        return {
            "name": name,
            "shape": list(ti.shape) if ti.shape is not None else None,
            "dtype": ti.dtype,
            "bytes": ti.nbytes,
            "role": graph.role_of(name),
            "producer_index": graph.producer.get(name),
            "readers": graph.readers.get(name, []),
        }

    return {
        "supported": not graph.error_issues,
        "issues": [i.to_dict() for i in graph.issues],
        "suggested": suggest_layout(graph),
        "model": {
            "filename": graph.filename,
            "ir_version": graph.ir_version,
            "opset": graph.opset,
            "input": tensor_row(graph.input_name) if graph.input_name else None,
            "output": tensor_row(graph.output_name) if graph.output_name else None,
            "nodes": [
                {"index": nd.index, "label": nd.label, "name": nd.name, "op": nd.op,
                 "inputs": list(nd.inputs), "outputs": list(nd.outputs)}
                for nd in graph.nodes
            ],
            "tensors": [tensor_row(n) for n in ordered],
            "initializers": [
                {"name": n, "shape": list(a.shape), "dtype": str(a.dtype), "bytes": int(a.nbytes)}
                for n, a in graph.initializers.items()
            ],
        },
    }


# --------------------------------------------------------------------------- #
# 工作区执行引擎
# --------------------------------------------------------------------------- #
def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


class LayoutEngine:
    """在一块 bytearray 工作区上，按算子顺序做布局规则校验 + NumPy 实际执行。

    ``buffer`` 可选：传入时直接复用调用方（缓冲池）借来的 bytearray，引擎
    不再自行分配；此时 ``workspace_bytes`` 仍是本轮**申请/填写**的逻辑工作区
    大小，越界裁决一律以它为准——即使缓冲的实际容量更大，也不会因为“物理
    上放得下”而放行越界段。
    """

    def __init__(self, graph: ModelGraph, workspace_bytes: int,
                 offsets: dict[str, int], trial_input: np.ndarray,
                 buffer: bytearray | None = None):
        self.g = graph
        self.workspace_size = workspace_bytes
        self.offsets = dict(offsets)
        self.trial_input = trial_input

        if buffer is not None:
            if not isinstance(buffer, bytearray):
                raise TypeError("复用的工作区缓冲必须是 bytearray。")
            if len(buffer) < workspace_bytes:
                raise ValueError(
                    f"复用缓冲实际容量 {len(buffer)} 字节，小于本轮申请的 "
                    f"{workspace_bytes} 字节。"
                )
            self.workspace = buffer
            self.buffer_external = True
        else:
            self.workspace = bytearray(workspace_bytes)
            self.buffer_external = False
        self._memoryview = memoryview(self.workspace)
        self.views: dict[str, np.ndarray] = {}
        self.values: dict[str, np.ndarray] = {}
        self.placements: dict[str, tuple[int, int]] = {}
        self.warnings: list[str] = []
        self.steps: list[dict[str, Any]] = []
        self.executed = 0
        self._build_placements()

    # -- 布局 --------------------------------------------------------------- #
    def _build_placements(self) -> None:
        for name, off in self.offsets.items():
            ti = self.g.tensors.get(name)
            if ti is None or name in self.g.initializers:
                self.warnings.append(
                    f"偏移表中的「{name}」不是工作区激活张量（可能是内嵌常量或名称拼写错误），已忽略。"
                )
                continue
            if ti.nbytes is None:
                raise LayoutViolation(
                    Issue("MODEL_DYNAMIC_SHAPE",
                          f"张量「{name}」形状动态或未知，无法计算工作区段。", tensor=name),
                    0, len(self.g.nodes), []
                )
            if off % FLOAT32_BYTES != 0:
                raise LayoutViolation(
                    Issue("ALIGNMENT",
                          f"张量「{name}」的字节偏移 {off} 不是 {FLOAT32_BYTES} 的倍数；"
                          "float32 工作区段要求 4 字节对齐。",
                          tensor=name),
                    0, len(self.g.nodes), []
                )
            self.placements[name] = (off, off + ti.nbytes)

    def _view(self, name: str) -> np.ndarray:
        cached = self.views.get(name)
        if cached is not None:
            return cached
        off, end = self.placements[name]
        ti = self.g.tensors[name]
        assert ti.shape is not None and ti.is_static
        segment = self._memoryview[off:end]
        arr = np.frombuffer(segment, dtype=np.float32).reshape(tuple(int(d) for d in ti.shape))
        self.views[name] = arr
        return arr

    def _violation(self, issue: Issue) -> LayoutViolation:
        return LayoutViolation(issue, self.executed, len(self.g.nodes), list(self.steps))

    def _check_bounds(self, name: str, operator_label: str) -> None:
        off, end = self.placements[name]
        if off < 0 or end > self.workspace_size:
            overflow = max(0, end - self.workspace_size)
            raise self._violation(
                Issue("OUT_OF_BOUNDS",
                      f"张量「{name}」的工作区段为 [{off}, {end})，共 {end - off} 字节，"
                      f"超出工作区 [0, {self.workspace_size})（越界 {overflow} 字节）。"
                      f"该段由 {operator_label} 写入/载入。",
                      tensor=name, operator=operator_label,
                      details={"offset": off, "end": end, "bytes": end - off,
                               "workspace_bytes": self.workspace_size, "overflow": overflow})
            )

    # -- 主流程 ------------------------------------------------------------- #
    def run(self) -> dict[str, Any]:
        g = self.g
        iname = g.input_name

        # 图输入：填了偏移就把试跑输入拷入工作区；否则作为宿主数组参与运算
        if iname is not None and iname in self.placements:
            self._check_bounds(iname, f"图输入「{iname}」载入工作区")
            view = self._view(iname)
            view[...] = self.trial_input
            self.values[iname] = view
        elif iname is not None:
            self.values[iname] = self.trial_input
            self.warnings.append(
                f"图输入「{iname}」未填写偏移：试跑输入以宿主 NumPy 数组直接参与运算、不进入字节工作区；"
                "此情况下无法表达“对图输入本身的原地 Relu”，原地规则仍适用于中间张量。"
            )

        for name, arr in g.initializers.items():
            self.values[name] = arr

        for i, node in enumerate(g.nodes):
            self._run_node(i, node)

        return self._build_result()

    def _run_node(self, i: int, node: NodeInfo) -> None:
        g = self.g
        out_name = node.outputs[0]
        total = len(g.nodes)

        # 输出段必须存在且不越界
        if out_name not in self.placements:
            raise self._violation(
                Issue("MISSING_OFFSET",
                      f"算子 {node.label} 的输出张量「{out_name}」未填写字节偏移，"
                      "无法在工作区布局中放置其输出。",
                      tensor=out_name, operator=node.label)
            )
        self._check_bounds(out_name, node.label)
        ro = self.placements[out_name]

        # 只与“此刻已经存在”的段比对：图输入已在循环前载入；其余张量由更早的算子产出。
        # 与未来算子输出段的重叠会在那个未来算子步骤（较晚写入者）被裁决，
        # 这样 Relu 同段别名 / Add 别名等规则才能在正确的算子上触发并给出正确的已执行数。
        def established(name: str) -> bool:
            if name == g.input_name:
                return True
            pidx = g.producer.get(name)
            return pidx is not None and pidx < i

        overlaps = [
            (other, rr) for other, rr in self.placements.items()
            if other != out_name and established(other) and _ranges_overlap(ro, rr)
        ]

        inplace = False

        if node.op == "Add":
            # 规则：Add 的输出须与本步输入分开（任何重叠都不允许）
            for tin in node.inputs:
                ri = self.placements.get(tin)
                if ri is not None and _ranges_overlap(ro, ri):
                    raise self._violation(
                        Issue("ADD_OUTPUT_ALIAS",
                              f"Add 算子 {node.label} 的输出「{out_name}」段 [{ro[0]}, {ro[1]}) "
                              f"与本步输入「{tin}」段 [{ri[0]}, {ri[1]}) 重叠。"
                              "按布局规则，Add 的输出必须与本步输入分开，不得共用或覆盖输入段。",
                              tensor=tin, operator=node.label,
                              details={"output": out_name, "output_range": list(ro),
                                       "input": tin, "input_range": list(ri)})
                    )

        elif node.op == "Relu":
            tin = node.inputs[0]
            ri = self.placements.get(tin)
            if ri is not None and _ranges_overlap(ro, ri):
                if ri != ro:
                    raise self._violation(
                        Issue("RELU_PARTIAL_ALIAS",
                              f"Relu 算子 {node.label} 的输出「{out_name}」段 [{ro[0]}, {ro[1]}) "
                              f"与输入「{tin}」段 [{ri[0]}, {ri[1]}) 仅部分重叠。"
                              "原地覆盖要求输出与输入指向完全相同的整段（偏移与长度一致）。",
                              tensor=tin, operator=node.label,
                              details={"output_range": list(ro), "input_range": list(ri)})
                    )
                later = [j for j in g.readers.get(tin, []) if j > i]
                if later:
                    later_labels = [g.nodes[j].label for j in later]
                    raise self._violation(
                        Issue("RELU_INPLACE_NOT_LAST_READ",
                              f"Relu 算子 {node.label} 拟在输入「{tin}」的同一整段 [{ro[0]}, {ro[1]}) "
                              "上原地覆盖，但该张量在本步之后仍被 "
                              f"{len(later)} 个算子读取：{'、'.join(later_labels)}。"
                              "供后续分支读取的张量不能被提前覆盖；只有当本步是该输入的最后一次读取时，"
                              "才允许 Relu 原地覆盖整段。",
                              tensor=tin, operator=node.label,
                              details={"later_reader_indices": later,
                                       "later_readers": later_labels})
                    )
                inplace = True

        # 其余任何跨张量区间重叠都是冲突（Relu 经上面批准的同段自别名除外）
        sanctioned_input = node.inputs[0] if inplace and node.op == "Relu" else None
        for other, rr in overlaps:
            if other == sanctioned_input:
                continue
            pidx = g.producer.get(other)
            if pidx is not None and 0 <= pidx < len(g.nodes):
                producer_label = g.nodes[pidx].label
            elif other == g.input_name:
                producer_label = f"图输入「{other}」载入"
            elif other in g.initializers:
                producer_label = f"内嵌常量「{other}」"
            else:
                producer_label = "布局中已分配的张量"
            raise self._violation(
                Issue("REGION_OVERLAP",
                      f"工作区区间冲突：算子 {node.label} 写入的「{out_name}」段 [{ro[0]}, {ro[1]}) "
                      f"与张量「{other}」段 [{rr[0]}, {rr[1]}) 重叠（「{other}」由 {producer_label} 产生）。"
                      "请调整偏移使各张量段互不相交；唯一允许的重叠是“Relu 在其输入最后一次读取时同段原地覆盖”。",
                      tensor=other, operator=node.label,
                      details={"output": out_name, "output_range": list(ro),
                               "other": other, "other_range": list(rr)})
            )

        # -- 用 NumPy 在布局中实际执行本算子 -- #
        try:
            input_arrays = [self.values[n] for n in node.inputs]
        except KeyError as exc:
            raise self._violation(
                Issue("OPERAND_MISSING",
                      f"算子 {node.label} 的输入「{exc.args[0]}」在执行时不可用。",
                      tensor=str(exc.args[0]), operator=node.label)
            ) from exc

        out_view = self._view(out_name)
        if node.op == "Relu":
            np.maximum(input_arrays[0], np.float32(0.0), out=out_view)
        else:
            np.add(input_arrays[0], input_arrays[1], out=out_view)

        self.values[out_name] = out_view
        self.executed += 1
        self.steps.append({
            "index": i,
            "operator": node.label,
            "op": node.op,
            "name": node.name,
            "inputs": list(node.inputs),
            "output": out_name,
            "inplace": inplace,
            "status": "ok",
            "writes": [{
                "tensor": out_name, "offset": ro[0], "end": ro[1], "bytes": ro[1] - ro[0],
            }],
            "note": ("Relu 与输入同段原地覆盖（本步确为该输入的最后一次读取）" if inplace else ""),
        })

    def _build_result(self) -> dict[str, Any]:
        g = self.g
        out_name = g.output_name
        if out_name is None or out_name not in self.values:
            raise LayoutViolation(
                Issue("OUTPUT_MISSING", "模型输出张量在执行结束后不可用。", tensor=out_name),
                self.executed, len(g.nodes), list(self.steps)
            )

        if out_name in self.views:
            result_arr = self.views[out_name].copy()
        else:
            result_arr = np.asarray(self.values[out_name], dtype=np.float32).copy()

        layout_rows: list[dict[str, Any]] = []
        for name in g.tensors:
            ti = g.tensors[name]
            if name in g.initializers:
                continue
            row: dict[str, Any] = {
                "name": name,
                "shape": list(ti.shape) if ti.shape is not None else None,
                "dtype": ti.dtype,
                "bytes": ti.nbytes,
                "role": g.role_of(name),
                "placed": name in self.placements,
            }
            if name in self.placements:
                off, end = self.placements[name]
                row.update({"offset": off, "end": end})
            else:
                row.update({"offset": None, "end": None})
            layout_rows.append(row)

        return {
            "ok": True,
            "executed_ops": self.executed,
            "total_ops": len(g.nodes),
            "output": {
                "name": out_name,
                "shape": [int(d) for d in result_arr.shape],
                "values": result_arr.tolist(),
            },
            "workspace_bytes": self.workspace_size,
            "steps": self.steps,
            "layout": layout_rows,
            "warnings": self.warnings,
            "inplace_writes": [s for s in self.steps if s["inplace"]],
        }


def run_check(graph: ModelGraph, workspace_bytes: int,
              offsets: dict[str, int], trial_input: np.ndarray,
              buffer: bytearray | None = None) -> dict[str, Any]:
    """完整执行一次布局核对并返回可 JSON 序列化的结果字典。

    传入 ``buffer`` 时复用该 bytearray 作为工作区（缓冲池场景）；越界仍按
    ``workspace_bytes``（本轮申请字节数）裁决，与缓冲实际容量无关。
    """
    engine = LayoutEngine(graph, workspace_bytes, offsets, trial_input, buffer=buffer)
    return engine.run()
