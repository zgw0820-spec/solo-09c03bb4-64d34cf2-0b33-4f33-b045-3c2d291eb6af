"""缓冲池接入 HTTP 层的测试：复用标记、容量错误区分、并行、断开归还。"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import fixture_factory as ff  # noqa: E402
from app import main as m  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_pool():
    m.pool.reset()
    yield
    m.pool.reset()


def _case(cid: str) -> ff.Case:
    return next(c for c in ff.build_cases() if c.id == cid)


def _payload(case: ff.Case) -> dict:
    return {
        "workspace_bytes": str(case.workspace_bytes),
        "offsets": json.dumps(case.offsets),
        "input": json.dumps(case.input),
    }


def _files(case: ff.Case):
    return {"model": (f"{case.id}.onnx", ff.serialize(case.model), "application/octet-stream")}


def test_pool_capacity_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import POOL_CAPACITY_ENV, _load_pool_capacity
    from app.workspace import DEFAULT_POOL_CAPACITY

    monkeypatch.delenv(POOL_CAPACITY_ENV, raising=False)
    assert _load_pool_capacity() == DEFAULT_POOL_CAPACITY
    monkeypatch.setenv(POOL_CAPACITY_ENV, "  ")
    assert _load_pool_capacity() == DEFAULT_POOL_CAPACITY
    monkeypatch.setenv(POOL_CAPACITY_ENV, "1024")
    assert _load_pool_capacity() == 1024
    monkeypatch.setenv(POOL_CAPACITY_ENV, "not-an-int")
    with pytest.raises(RuntimeError):
        _load_pool_capacity()
    monkeypatch.setenv(POOL_CAPACITY_ENV, "0")
    with pytest.raises(RuntimeError):
        _load_pool_capacity()


def test_release_callback_returns_buffer_after_background_finish() -> None:
    """直接驱动断开回调：future 完成后回调负责幂等归还。"""
    lease = m.pool.acquire(64)
    assert m.pool.stats()["in_use_buffer_count"] == 1

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(m.run_executor, lambda: "done")
        # 模拟请求协程在 future 完成前进入 finally 并挂回调
        future.add_done_callback(lambda f: m._release_lease_when_done(f, lease))
        await future

    asyncio.run(scenario())
    stats = m.pool.stats()
    assert stats["in_use_buffer_count"] == 0
    assert stats["idle_buffer_sizes"] == [64]


def test_workspace_stats_endpoint() -> None:
    with TestClient(m.app) as client:
        r = client.get("/api/workspace")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["capacity_bytes"] == m.pool.capacity
        assert body["used_bytes"] == 0
        assert body["in_use_buffer_count"] == 0 and body["idle_buffer_count"] == 0


def test_second_run_reuses_same_size_buffer_over_http() -> None:
    case = _case("seq_disjoint_ok")
    with TestClient(m.app) as client:
        r1 = client.post("/api/check", files=_files(case), data=_payload(case))
        b1 = r1.json()
        assert b1["ok"] is True and b1["buffer"]["reused"] is False
        lease_id = b1["buffer"]["lease_id"]

        stats = client.get("/api/workspace").json()
        assert stats["idle_buffer_count"] == 1
        assert stats["idle_buffer_sizes"] == [case.workspace_bytes]

        # 改输入再跑一轮（同一模型、同样大小工作区）：直接复用同一块
        payload2 = _payload(case)
        payload2["input"] = json.dumps([4.0, -1.0, 0.0, -2.0])
        r2 = client.post("/api/check", files=_files(case), data=payload2)
        b2 = r2.json()
        assert b2["ok"] is True
        assert b2["buffer"]["reused"] is True
        assert b2["buffer"]["reused_lease_id"] == lease_id
        assert b2["buffer"]["capacity_bytes"] == case.workspace_bytes


def test_borrowed_larger_buffer_marks_reuse_and_oob_uses_requested_bytes() -> None:
    case = _case("seq_disjoint_ok")
    with TestClient(m.app) as client:
        # 先跑 64 B 的一轮，池中留下 64 B 空闲块
        r1 = client.post("/api/check", files=_files(case), data=_payload(case))
        assert r1.json()["ok"] is True

        # 本轮只申请 16 B：借到 64 B 的大块，但越界按 16 B 裁决
        small = dict(_payload(case))
        small["workspace_bytes"] = "16"
        r2 = client.post("/api/check", files=_files(case), data=small)
        body = r2.json()
        assert r2.status_code == 200 and body["ok"] is False
        assert body["error"]["code"] == "OUT_OF_BOUNDS"
        assert body["error"]["details"]["workspace_bytes"] == 16
        assert body["buffer"]["reused"] is True
        assert body["buffer"]["borrowed_larger"] is True
        assert body["buffer"]["requested_bytes"] == 16
        assert body["buffer"]["capacity_bytes"] == 64

        # 失败轮也要归还：池中仍是那一块 64 B 空闲缓冲
        stats = client.get("/api/workspace").json()
        assert stats["in_use_buffer_count"] == 0
        assert stats["idle_buffer_sizes"] == [64]


def test_single_run_over_capacity_returns_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m.pool, "capacity", 32)
    case = _case("seq_disjoint_ok")  # 申请 64 B > 池上限 32 B
    with TestClient(m.app) as client:
        r = client.post("/api/check", files=_files(case), data=_payload(case))
        assert r.status_code == 400
        body = r.json()
        assert body["ok"] is False
        assert body["error"]["code"] == "WORKSPACE_EXCEEDS_CAP"
        assert body["error"]["details"]["requested_bytes"] == 64
        assert body["error"]["details"]["pool_capacity_bytes"] == 32
        # 单轮超限不会分配任何缓冲
        assert client.get("/api/workspace").json()["used_bytes"] == 0


def test_temporary_full_returns_503_and_distinct_from_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m.pool, "capacity", 80)
    case = _case("seq_disjoint_ok")  # 每轮 64 B：两块需要 128 B > 80 B
    held = m.pool.acquire(64)  # 模拟另一轮试跑正在占用
    try:
        with TestClient(m.app) as client:
            r = client.post("/api/check", files=_files(case), data=_payload(case))
            assert r.status_code == 503
            body = r.json()
            assert body["ok"] is False
            assert body["error"]["code"] == "WORKSPACE_TEMP_FULL"
            assert body["error"]["details"]["in_use_buffers"] == 1
            assert body["workspace"]["used_bytes"] == 64
    finally:
        m.pool.release(held)

    # 占用结束后同样的请求立刻可以成功（证明是“暂时”占满而非单轮超限）
    with TestClient(m.app) as client:
        r = client.post("/api/check", files=_files(case), data=_payload(case))
        assert r.status_code == 200 and r.json()["ok"] is True


def test_layout_failure_then_rerun_reuses_buffer() -> None:
    bad = _case("oob_at_last_op_bad")
    good = _case("seq_input_staged_ok")
    with TestClient(m.app) as client:
        r1 = client.post("/api/check", files=_files(bad), data=_payload(bad))
        body1 = r1.json()
        assert r1.status_code == 200 and body1["ok"] is False
        assert body1["error"]["code"] == "OUT_OF_BOUNDS"
        assert body1["buffer"]["lease_id"]
        failed_id = body1["buffer"]["lease_id"]
        stats = client.get("/api/workspace").json()
        assert stats["in_use_buffer_count"] == 0 and stats["idle_buffer_count"] == 1

        r2 = client.post("/api/check", files=_files(good), data=_payload(good))
        body2 = r2.json()
        assert r2.status_code == 200 and body2["ok"] is True
        assert body2["buffer"]["reused"] is True
        assert body2["buffer"]["reused_lease_id"] == failed_id
        np.testing.assert_allclose(
            np.array(body2["output"]["values"]).ravel(), ff.SEQ_OUTPUT, atol=1e-6
        )


def test_parallel_runs_when_capacity_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _case("seq_disjoint_ok")
    n = 4
    entered = threading.Event()
    release = threading.Event()
    inside = {"count": 0, "max": 0}
    lock = threading.Lock()
    real_run_check = m.run_check

    def slow_run_check(graph, size, offsets, trial, buffer=None):
        with lock:
            inside["count"] += 1
            inside["max"] = max(inside["max"], inside["count"])
            if inside["count"] == n:
                entered.set()
        release.wait(timeout=10)
        try:
            return real_run_check(graph, size, offsets, trial, buffer=buffer)
        finally:
            with lock:
                inside["count"] -= 1

    monkeypatch.setattr(m, "run_check", slow_run_check)

    outcomes: list[dict] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            with TestClient(m.app) as client:
                r = client.post("/api/check", files=_files(case), data=_payload(case))
                outcomes.append(r.json())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=10), "多轮试跑未能同时进入执行阶段"
    # 容量足够时 n 轮真正并行，各自独占一块缓冲
    assert inside["max"] == n
    stats = m.pool.stats()
    assert stats["in_use_buffer_count"] == n
    assert stats["idle_buffer_count"] == 0
    release.set()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors
    assert len(outcomes) == n and all(o["ok"] for o in outcomes)
    lease_ids = {o["buffer"]["lease_id"] for o in outcomes}
    assert len(lease_ids) == n  # 每轮独占，不共享缓冲
    after = m.pool.stats()
    assert after["in_use_buffer_count"] == 0 and after["idle_buffer_count"] == n


def test_client_disconnect_still_finishes_io_and_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    """浏览器断开（请求被取消）后，后台线程仍跑完实际读写并在结束时归还缓冲。"""
    monkeypatch.setattr(m.pool, "capacity", 256)
    case = _case("seq_disjoint_ok")
    finished = threading.Event()
    real_run_check = m.run_check

    def slow_run_check(graph, size, offsets, trial, buffer=None):
        try:
            time.sleep(0.8)  # 模拟本轮读写尚未结束
            return real_run_check(graph, size, offsets, trial, buffer=buffer)
        finally:
            finished.set()

    monkeypatch.setattr(m, "run_check", slow_run_check)

    async def disconnecting_call() -> None:
        transport = httpx.ASGITransport(app=m.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            task = asyncio.ensure_future(
                client.post("/api/check", files=_files(case), data=_payload(case))
            )
            # 等本轮试跑已在后台线程中占住缓冲，再模拟浏览器断开（请求协程被取消）
            while m.pool.stats()["in_use_buffer_count"] == 0:
                await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(disconnecting_call())

    # 实际读写在后台线程里跑完
    assert finished.wait(timeout=10)
    # 轮询等待 finally 中的归还回调落盘（不依赖时序）
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        stats = m.pool.stats()
        if stats["in_use_buffer_count"] == 0:
            break
        time.sleep(0.05)
    stats = m.pool.stats()
    assert stats["in_use_buffer_count"] == 0, "断开后缓冲未归还"
    assert stats["idle_buffer_count"] == 1
    assert stats["idle_buffer_sizes"] == [case.workspace_bytes]

    # 归还后的缓冲可被下一轮正常复用
    with TestClient(m.app) as client:
        r = client.post("/api/check", files=_files(case), data=_payload(case))
        body = r.json()
        assert r.status_code == 200 and body["ok"] is True
        assert body["buffer"]["reused"] is True


def test_endpoint_cancellation_uses_done_callback_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    """直接驱动端点协程：future 未完成时取消协程，必须走 add_done_callback 归还分支。"""
    from fastapi import UploadFile

    monkeypatch.setattr(m.pool, "capacity", 256)
    case = _case("seq_disjoint_ok")
    real_run_check = m.run_check

    def slow_run_check(graph, size, offsets, trial, buffer=None):
        time.sleep(0.6)  # 让端点协程被取消时 run_in_executor 的 future 仍未完成
        return real_run_check(graph, size, offsets, trial, buffer=buffer)

    monkeypatch.setattr(m, "run_check", slow_run_check)

    upload = UploadFile(filename="seq.onnx", file=io.BytesIO(ff.serialize(case.model)))

    async def scenario() -> None:
        task = asyncio.ensure_future(
            m.check_layout(
                model=upload,
                workspace_bytes=str(case.workspace_bytes),
                offsets=json.dumps(case.offsets),
                input_spec=json.dumps(case.input),
            )
        )
        # 轮询直到缓冲已被本轮独占（说明 executor future 已在途）
        for _ in range(200):
            if m.pool.stats()["in_use_buffer_count"] == 1:
                break
            await asyncio.sleep(0.02)
        assert m.pool.stats()["in_use_buffer_count"] == 1
        assert not task.done(), "本轮试跑应仍在后台线程中，future 尚未完成"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    # 后台读写结束后，由 done_callback（而非同步 finally）归还
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and m.pool.stats()["in_use_buffer_count"]:
        time.sleep(0.05)
    stats = m.pool.stats()
    assert stats["in_use_buffer_count"] == 0
    assert stats["idle_buffer_sizes"] == [case.workspace_bytes]
