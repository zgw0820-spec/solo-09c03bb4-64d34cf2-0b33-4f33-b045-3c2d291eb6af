"""工作区缓冲池与“外部缓冲复用”单元测试。

覆盖需求点：
- 同尺寸空闲缓冲直接复用；借到更大缓冲时越界仍按本轮申请字节数裁决；
- 总上限可配置，在用与空闲缓冲都按实际容量记账；
- 空闲缓冲可回收为新一轮腾空间；
- 区分“单轮超过上限”与“其它试跑暂时占满”；
- 每轮独占、归还幂等；多线程并发争用下记账永不越界、不重发同一缓冲；
- 引擎在外部缓冲上实跑，结果与缓冲分离后缓冲可被下一轮复用。
"""

from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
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
    parse_trial_input,
    run_check,
)
from app.workspace import WorkspacePool, WorkspacePoolError  # noqa: E402


# --------------------------------------------------------------------------- #
# 基础申请 / 复用 / 记账
# --------------------------------------------------------------------------- #
def test_acquire_fresh_then_reuse_same_size() -> None:
    pool = WorkspacePool(capacity=1024)
    lease = pool.acquire(64)
    assert lease.reused is False
    assert lease.capacity_bytes == 64 and lease.requested_bytes == 64
    assert isinstance(lease.buffer, bytearray) and len(lease.buffer) == 64

    stats = pool.stats()
    assert stats["in_use_buffer_count"] == 1
    assert stats["idle_buffer_count"] == 0
    assert stats["used_bytes"] == 64  # 在用按实际容量计

    pool.release(lease)
    stats = pool.stats()
    assert stats["in_use_buffer_count"] == 0
    assert stats["idle_buffer_count"] == 1
    assert stats["idle_buffer_sizes"] == [64]
    assert stats["used_bytes"] == 64  # 空闲缓冲同样按实际容量计

    again = pool.acquire(64)
    assert again.reused is True
    assert again.id == lease.id and again.buffer is lease.buffer  # 同一块直接复用
    assert pool.stats()["idle_buffer_count"] == 0


def test_borrow_larger_idle_buffer() -> None:
    pool = WorkspacePool(capacity=1024)
    big = pool.acquire(64)
    pool.release(big)

    small = pool.acquire(16)
    assert small.reused is True
    assert small.id == big.id
    assert small.capacity_bytes == 64
    assert small.requested_bytes == 16
    assert small.borrowed_larger is True
    # 记账按实际容量，不按申请量
    assert pool.stats()["used_bytes"] == 64


def test_reclaim_smaller_idle_buffers_to_make_room() -> None:
    pool = WorkspacePool(capacity=64)
    a = pool.acquire(16)
    b = pool.acquire(32)  # 16+32=48 <= 64，直接新建
    pool.release(a)
    assert pool.stats()["idle_buffer_sizes"] == [16]
    assert pool.stats()["in_use_buffer_count"] == 1

    # 再申请 32：没有同尺寸/更大的空闲块（仅 16 B 空闲），已记账 48+32>64，
    # 必须先回收 16 B 空闲缓冲，腾出后新建两块各 32 B 在用。
    c = pool.acquire(32)
    assert c.reused is False
    stats = pool.stats()
    assert stats["idle_buffer_count"] == 0
    assert stats["in_use_buffer_count"] == 2
    assert stats["used_bytes"] == 64
    pool.release(b)
    pool.release(c)

    # 释放后存在 32 B 空闲块；申请更小的 16 B 时直接借更大的块，不回收、不新建
    d = pool.acquire(16)
    assert d.reused is True and d.capacity_bytes == 32 and d.borrowed_larger is True


def test_exceeds_cap_distinct_from_temporary_full() -> None:
    pool = WorkspacePool(capacity=64)

    # 池全空也放不下：单轮超过上限
    with pytest.raises(WorkspacePoolError) as ei:
        pool.acquire(128)
    assert ei.value.code == "WORKSPACE_EXCEEDS_CAP"
    assert ei.value.details["requested_bytes"] == 128
    assert ei.value.details["pool_capacity_bytes"] == 64

    # 单轮本身不超限，但被其它试跑占满：暂时占满
    held = pool.acquire(48)
    with pytest.raises(WorkspacePoolError) as ei2:
        pool.acquire(32)  # 48+32=80 > 64，且无空闲可回收
    assert ei2.value.code == "WORKSPACE_TEMP_FULL"
    assert ei2.value.details["in_use_buffers"] == 1

    # 在用缓冲归还后同一申请即可满足：借到刚归还的 48 B 空闲块
    pool.release(held)
    lease = pool.acquire(32)
    assert lease.reused is True
    assert lease.requested_bytes == 32 and lease.capacity_bytes == 48
    pool.release(lease)


def test_idle_reclaim_then_retry_succeeds() -> None:
    pool = WorkspacePool(capacity=64)
    held = pool.acquire(48)
    # 另一轮申请 16：总占用 48+16=64，允许并行
    side = pool.acquire(16)
    assert held.id != side.id
    pool.release(side)
    # side 回收到空闲池；再申请 16 直接复用同一块
    side2 = pool.acquire(16)
    assert side2.reused is True and side2.id == side.id
    pool.release(held)
    pool.release(side2)
    stats = pool.stats()
    assert stats["used_bytes"] == 64 and stats["idle_buffer_count"] == 2


def test_release_is_idempotent_and_reset_clears() -> None:
    pool = WorkspacePool(capacity=64)
    lease = pool.acquire(16)
    pool.release(lease)
    pool.release(lease)  # 重复归还不得破坏记账
    assert pool.stats()["idle_buffer_count"] == 1
    pool.reset()
    assert pool.stats() == {
        "capacity_bytes": 64, "used_bytes": 0, "available_bytes": 64,
        "idle_bytes": 0, "in_use_bytes": 0, "idle_buffer_sizes": [],
        "idle_buffer_count": 0, "in_use_buffer_count": 0, "in_use_buffers": [],
    }


def test_stale_lease_token_does_not_release_reborrowed_buffer() -> None:
    """旧租约的延迟回调不得在缓冲已被新一轮借走后把它误放回空闲池。"""
    pool = WorkspacePool(capacity=64)
    first = pool.acquire(16)
    pool.release(first)  # 第一轮正常归还

    second = pool.acquire(16)  # 同一块被重新借出，令牌已更换
    assert second.id == first.id and second.token != first.token
    assert pool.stats()["in_use_buffer_count"] == 1

    # 模拟第一轮的“陈旧回调”此刻才触发
    pool.release(first)
    stats = pool.stats()
    assert stats["in_use_buffer_count"] == 1, "陈旧令牌不得释放新一轮在用缓冲"
    assert stats["idle_buffer_count"] == 0
    # 第二轮自己的租约仍能正常归还
    pool.release(second)
    assert pool.stats()["idle_buffer_count"] == 1


def test_invalid_arguments() -> None:
    pool = WorkspacePool(capacity=64)
    with pytest.raises(ValueError):
        WorkspacePool(capacity=0)
    with pytest.raises(ValueError):
        pool.acquire(0)
    with pytest.raises(ValueError):
        pool.acquire(-1)


def test_pool_error_to_dict() -> None:
    pool = WorkspacePool(capacity=64)
    with pytest.raises(WorkspacePoolError) as ei:
        pool.acquire(128)
    d = ei.value.to_dict()
    assert d["code"] == "WORKSPACE_EXCEEDS_CAP"
    assert "message" in d and d["details"]["requested_bytes"] == 128


def test_reclaim_idle_then_still_insufficient_raises_temp_full() -> None:
    """回收全部空闲缓冲后仍放不下：走暂时占满（不是单轮超限）。"""
    pool = WorkspacePool(capacity=64)
    small = pool.acquire(16)
    pool.release(small)                 # 16 B 空闲，已记账 16
    held = pool.acquire(48)             # 再借 48 B 在用 -> 记账 64（满）
    # 此刻无空闲；申请 32 B：32 <= 64（非单轮超限），但池已满 -> 503
    with pytest.raises(WorkspacePoolError) as ei:
        pool.acquire(32)
    assert ei.value.code == "WORKSPACE_TEMP_FULL"
    pool.release(held)


# --------------------------------------------------------------------------- #
# 并发争用
# --------------------------------------------------------------------------- #
def test_concurrent_acquire_never_double_books_or_overshoots() -> None:
    capacity = 64 * 8
    pool = WorkspacePool(capacity=capacity)
    seen_in_use: dict[int, int] = {}
    guard = threading.Lock()

    def worker(_idx: int) -> str:
        lease = pool.acquire(64)
        with guard:
            assert lease.id not in seen_in_use, f"缓冲 {lease.id} 被并发发给两个试跑"
            seen_in_use[lease.id] = 1
            assert pool.stats()["used_bytes"] <= capacity
        lease.buffer[0:4] = b"work"  # 模拟独占读写
        # 持有一小段时间，制造真实争用
        barrier_wait = barrier.wait()
        del barrier_wait
        with guard:
            del seen_in_use[lease.id]
        pool.release(lease)
        return "ok"

    barrier = threading.Barrier(8)
    with ThreadPoolExecutor(max_workers=8) as ex:
        outcomes = list(ex.map(worker, range(8)))
    assert outcomes == ["ok"] * 8
    stats = pool.stats()
    assert stats["in_use_buffer_count"] == 0
    assert stats["idle_buffer_count"] == 8
    assert stats["used_bytes"] == capacity  # 全部空闲、仍按实际容量记账


def test_concurrent_oversubscription_returns_temp_full_without_leak() -> None:
    pool = WorkspacePool(capacity=64 * 2)  # 最多两块同时在用
    two_holding = threading.Event()       # 已有两个试跑占住池
    release_gate = threading.Event()       # 占住的试跑收到放行信号前不归还
    held_count = {"n": 0}
    count_lock = threading.Lock()

    def worker(_idx: int) -> str:
        try:
            lease = pool.acquire(64)
        except WorkspacePoolError as exc:
            return exc.code
        with count_lock:
            held_count["n"] += 1
            if held_count["n"] == 2:
                two_holding.set()
        release_gate.wait(timeout=10)  # 占住缓冲，直到主线程确认拒绝路径后放行
        pool.release(lease)
        return "ok"

    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(worker, i) for i in range(6)]
        assert two_holding.wait(timeout=10), "应有两个试跑成功占住缓冲池"
        # 池此刻被占满，再追加的并发申请必须全部走“暂时占满”
        more = [ex.submit(worker, i) for i in range(6, 10)]
        extra = [f.result(timeout=10) for f in more]
        assert extra == ["WORKSPACE_TEMP_FULL"] * 4
        stats = pool.stats()
        assert stats["in_use_buffer_count"] == 2 and stats["idle_buffer_count"] == 0
        assert stats["used_bytes"] == 128
        release_gate.set()
        outcomes = [f.result(timeout=10) for f in futures]

    assert outcomes.count("ok") == 2
    assert outcomes.count("WORKSPACE_TEMP_FULL") == 4
    assert "WORKSPACE_EXCEEDS_CAP" not in outcomes
    stats = pool.stats()
    assert stats["in_use_buffer_count"] == 0  # 失败/成功路径都没有泄漏
    assert stats["idle_buffer_count"] == 2
    assert stats["used_bytes"] == 128


# --------------------------------------------------------------------------- #
# 引擎与外部缓冲的集成
# --------------------------------------------------------------------------- #
def _seq_graph_and_input():
    graph = analyze_model(ff.serialize(ff.sequential_model()), "seq")
    trial = parse_trial_input(json.dumps(ff.SEQ_INPUT), graph.input_tensor)
    return graph, trial


def test_engine_runs_on_external_buffer() -> None:
    graph, trial = _seq_graph_and_input()
    external = bytearray(64)
    engine = LayoutEngine(
        graph, 64, {"r1": 0, "a1": 16, "y": 32}, trial, buffer=external
    )
    assert engine.workspace is external
    result = engine.run()
    assert result["ok"] is True
    # 写入确实落在外部缓冲上（不是引擎另起的 bytearray）
    ws = np.frombuffer(external, dtype=np.float32)
    np.testing.assert_allclose(ws[8:12], ff.SEQ_OUTPUT, atol=1e-7)
    # 结果是拷贝，与缓冲分离
    assert result["output"]["values"] is not external


def test_engine_rejects_undersized_or_wrong_type_buffer() -> None:
    graph, trial = _seq_graph_and_input()
    with pytest.raises(ValueError):
        LayoutEngine(graph, 64, {"r1": 0}, trial, buffer=bytearray(32))
    with pytest.raises(TypeError):
        LayoutEngine(graph, 64, {"r1": 0}, trial, buffer=memoryview(bytearray(64)))


def test_borrowed_larger_buffer_still_judges_oob_by_requested_bytes() -> None:
    """借到 64 字节缓冲但本轮只申请 16 字节：越界裁决按 16 字节，不放水。"""
    graph, trial = _seq_graph_and_input()
    pool = WorkspacePool(capacity=1024)
    big = pool.acquire(64)
    pool.release(big)

    lease = pool.acquire(16)
    assert lease.borrowed_larger is True
    assert len(lease.buffer) == 64

    # r1 段 [0,16) 恰好等于申请大小；a1 从 16 开始必然越出申请的 16 字节
    with pytest.raises(LayoutViolation) as ei:
        run_check(graph, 16, {"r1": 0, "a1": 16, "y": 32}, trial, buffer=lease.buffer)
    assert ei.value.issue.code == "OUT_OF_BOUNDS"
    details = ei.value.issue.details
    assert details["workspace_bytes"] == 16  # 按本轮申请字节数裁决
    assert details["end"] == 32


def test_buffer_reused_across_two_runs_and_results_independent() -> None:
    graph, trial = _seq_graph_and_input()
    pool = WorkspacePool(capacity=1024)
    offsets = {"r1": 0, "a1": 16, "y": 32}

    first = pool.acquire(64)
    result1 = run_check(graph, 64, offsets, trial, buffer=first.buffer)
    out1 = np.array(result1["output"]["values"], dtype=np.float32).copy()
    pool.release(first)

    second = pool.acquire(64)
    assert second.reused is True and second.buffer is first.buffer
    other_trial = parse_trial_input(json.dumps([4.0, -1.0, 0.0, -2.0]), graph.input_tensor)
    result2 = run_check(graph, 64, offsets, other_trial, buffer=second.buffer)
    out2 = np.array(result2["output"]["values"], dtype=np.float32)
    pool.release(second)

    # 第一轮结果已与缓冲分离，不受第二轮覆写影响
    np.testing.assert_allclose(out1.reshape(-1), ff.SEQ_OUTPUT, atol=1e-7)
    np.testing.assert_allclose(
        out2.reshape(-1),
        np.maximum(np.maximum(other_trial, 0) + 1, 0),
        atol=1e-7,
    )
    assert not np.allclose(out1.reshape(-1), out2.reshape(-1))
