"""FastAPI 入口：模型解析、布局核对、工作区缓冲池观测、静态页面。"""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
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
from .workspace import (
    DEFAULT_POOL_CAPACITY,
    POOL_CAPACITY_ENV,
    WorkspacePool,
    WorkspacePoolError,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

#: 阻塞式 NumPy 执行放到线程池：容量允许时多轮试跑可真正并行，
#: 且浏览器断开后工作线程仍会把本轮读写跑完并在 finally 中归还缓冲。
_RUN_THREADS = int(os.environ.get("QC_WORKSPACE_RUN_THREADS", "16"))


def _load_pool_capacity() -> int:
    """从环境变量读取单进程工作区总上限（字节）；非法配置直接启动失败。"""
    raw = os.environ.get(POOL_CAPACITY_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_POOL_CAPACITY
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"环境变量 {POOL_CAPACITY_ENV}={raw!r} 不是合法正整数（字节），无法启动。"
        ) from exc
    if value <= 0:
        raise RuntimeError(f"环境变量 {POOL_CAPACITY_ENV} 必须为正整数，实际为 {value}。")
    return value


pool = WorkspacePool(_load_pool_capacity())
run_executor = ThreadPoolExecutor(
    max_workers=_RUN_THREADS, thread_name_prefix="qc-trial-run"
)

app = FastAPI(
    title="质检盒固件工作区布局核对器",
    description="上传仅含不广播 Add/Relu 的静态 float32 单输入单输出 ONNX，"
    "填写工作区字节数、张量偏移与试跑输入，按算子顺序用 NumPy 实际核对布局；"
    "试跑工作区缓冲按进程内缓冲池复用。",
    version="1.1.0",
)


@app.get("/api/health", tags=["meta"])
def health() -> dict[str, object]:
    return {"ok": True, "service": "qc-workspace-layout-checker", "version": app.version}


@app.get("/api/workspace", tags=["workspace"])
def workspace_stats() -> dict[str, object]:
    """缓冲池记账快照：在用与空闲缓冲都按实际容量计入 used_bytes。"""
    return {"ok": True, **pool.stats()}


@app.post("/api/inspect", tags=["check"])
async def inspect_model(model: UploadFile = File(...)):
    """解析上传的 ONNX，返回算子顺序、张量清单、策略问题与建议排布。"""
    data = await model.read()
    try:
        graph = analyze_model(data, filename=model.filename or "model.onnx")
    except CheckError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": exc.to_dict()})
    return {"ok": True, **graph_inspect_payload(graph)}


def _buffer_info(lease) -> dict[str, object]:
    return {
        "lease_id": lease.id,
        "reused": lease.reused,
        "reused_lease_id": lease.reused_id,
        "requested_bytes": lease.requested_bytes,
        "capacity_bytes": lease.capacity_bytes,
        "borrowed_larger": lease.borrowed_larger,
    }


def _run_with_lease(graph, size: int, offset_map: dict[str, int], trial, lease) -> dict:
    """在线程池中执行：引擎在借来的缓冲上实跑，结果与缓冲分离后返回。"""
    try:
        result = run_check(graph, size, offset_map, trial, buffer=lease.buffer)
    except LayoutViolation as exc:
        payload = exc.payload()
        payload["buffer"] = _buffer_info(lease)
        return payload
    result["buffer"] = _buffer_info(lease)
    return result


def _release_lease_when_done(future, lease) -> None:
    """浏览器断开（请求协程被取消）时的归还回调：由工作线程在读写结束后触发。

    挂在底层 ``concurrent.futures.Future`` 上而非 asyncio future：它在执行
    线程里被调用，不依赖请求事件循环是否仍存活（循环可能已随 ``asyncio.run``
    关闭）。先消费异常再归还，保证“实际读写结束、结果与缓冲分离后才归还”。
    """
    if not future.cancelled():
        future.result()  # 让工作线程里的异常冒到日志，不被静默吞掉
    pool.release(lease)


@app.post("/api/check", tags=["check"])
async def check_layout(
    model: UploadFile = File(...),
    workspace_bytes: str = Form(...),
    offsets: str = Form("{}"),
    input_spec: str = Form("", alias="input"),
):
    """按所填布局实际运行并核对；布局违规以 HTTP 200 + ok:false 返回（含已执行算子数）。

    工作区缓冲来自进程内缓冲池：同尺寸空闲缓冲直接复用，容量允许时多轮并行；
    单轮申请超过总上限返回 400 ``WORKSPACE_EXCEEDS_CAP``，其它试跑暂时占满
    返回 503 ``WORKSPACE_TEMP_FULL``。
    """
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

    # 缓冲池裁决：区分“单轮超过上限”（400）与“暂时被其它试跑占满”（503）
    try:
        lease = pool.acquire(size)
    except WorkspacePoolError as exc:
        status = 400 if exc.code == "WORKSPACE_EXCEEDS_CAP" else 503
        return JSONResponse(
            status_code=status,
            content={"ok": False, "executed_ops": 0, "total_ops": len(graph.nodes),
                     "error": exc.to_dict(), "steps": [],
                     "workspace": pool.stats()},
        )

    # 每轮独占缓冲；即使浏览器断开（请求协程被取消），工作线程也会跑完实际
    # 读写。归还回调挂在底层 concurrent future 上，由执行线程在读写结束、结果
    # 与缓冲分离后触发，不依赖请求事件循环是否还存活。
    raw_future = run_executor.submit(
        _run_with_lease, graph, size, offset_map, trial, lease
    )
    raw_future.add_done_callback(lambda f: _release_lease_when_done(f, lease))
    try:
        return await asyncio.wrap_future(raw_future)
    finally:
        if raw_future.done():
            # 正常完成：回调可能已在工作线程归还；release 按租约令牌幂等。
            pool.release(lease)
        # 未完成（协程被取消/浏览器断开）：不在这里释放，等工作线程的
        # done_callback 在实际读写结束后归还，避免提前放出仍在写的缓冲。


# 静态网页（必须在 API 路由之后挂载，"/" 兜底提供 index.html）
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="web")
