"""FastAPI 入口：模型解析、布局核对、静态页面。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .domain import (
    CheckError,
    LayoutViolation,
    analyze_model,
    graph_inspect_payload,
    parse_offsets,
    parse_trial_input,
    parse_workspace_bytes,
    run_check,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="质检盒固件工作区布局核对器",
    description="上传仅含不广播 Add/Relu 的静态 float32 单输入单输出 ONNX，"
    "填写工作区字节数、张量偏移与试跑输入，按算子顺序用 NumPy 实际核对布局。",
    version="1.0.0",
)


@app.get("/api/health", tags=["meta"])
def health() -> dict[str, object]:
    return {"ok": True, "service": "qc-workspace-layout-checker", "version": app.version}


@app.post("/api/inspect", tags=["check"])
async def inspect_model(model: UploadFile = File(...)):
    """解析上传的 ONNX，返回算子顺序、张量清单、策略问题与建议排布。"""
    data = await model.read()
    try:
        graph = analyze_model(data, filename=model.filename or "model.onnx")
    except CheckError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": exc.to_dict()})
    return {"ok": True, **graph_inspect_payload(graph)}


@app.post("/api/check", tags=["check"])
async def check_layout(
    model: UploadFile = File(...),
    workspace_bytes: str = Form(...),
    offsets: str = Form("{}"),
    input_spec: str = Form("", alias="input"),
):
    """按所填布局实际运行并核对；布局违规以 HTTP 200 + ok:false 返回（含已执行算子数）。"""
    data = await model.read()
    try:
        graph = analyze_model(data, filename=model.filename or "model.onnx")
    except CheckError as exc:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "executed_ops": 0, "total_ops": 0,
                     "error": exc.to_dict(), "steps": []},
        )

    if graph.error_issues:
        first = graph.error_issues[0]
        return {
            "ok": False,
            "stage": "model_policy",
            "executed_ops": 0,
            "total_ops": len(graph.nodes),
            "error": first.to_dict(),
            "issues": [i.to_dict() for i in graph.error_issues],
            "steps": [],
        }

    try:
        size = parse_workspace_bytes(workspace_bytes)
        offset_map = parse_offsets(offsets)
        trial = parse_trial_input(input_spec, graph.input_tensor)
    except CheckError as exc:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "executed_ops": 0, "total_ops": len(graph.nodes),
                     "error": exc.to_dict(), "steps": []},
        )

    try:
        return run_check(graph, size, offset_map, trial)
    except LayoutViolation as exc:
        return exc.payload()


# 静态网页（必须在 API 路由之后挂载，"/" 兜底提供 index.html）
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="web")
