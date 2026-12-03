"""试跑工作区缓冲池（进程内、线程安全）。

工程师对同一个质检盒 ONNX 模型会反复试跑（只改输入或偏移），每次都重新
``bytearray(n)`` 会造成无谓的分配与内存抖动。本模块提供一个按“实际容量”
记账的缓冲池：

* ``acquire(size)`` 优先复用空闲缓冲（先找同尺寸，再借更大的空闲缓冲）；
* 单进程总上限 ``capacity`` 可配置；**正在使用与空闲缓冲都按实际容量计入**；
* 容量足够时允许多轮并行（每次试跑独占一块缓冲）；空间不够时会先回收
  空闲缓冲为新一轮腾地方，回收后仍放不下才报“暂时占满”；
* 单轮申请本身超过总上限时，无论池内多空都直接判“单轮超限”，与暂时
  占满区分开（调用方分别映射为 HTTP 400 / 503）。

缓冲的实际字节缓冲由 :class:`~app.domain.LayoutEngine` 在执行结束后归还；
无论成功、布局违规还是其它异常，调用方都必须在 ``finally`` 中
:meth:`WorkspacePool.release`，从而保证“实际读写结束后才归还”。
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from typing import Any

#: 单进程工作区缓冲池总容量默认值（字节），可由环境变量覆盖（见 app.main）
DEFAULT_POOL_CAPACITY = 16 * 1024 * 1024  # 16 MiB

#: 容量配置环境变量名
POOL_CAPACITY_ENV = "QC_WORKSPACE_POOL_BYTES"


class WorkspacePoolError(Exception):
    """缓冲池无法满足一次申请。``code`` 与网页/接口的错误码一一对应。"""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class Lease:
    """一次试跑对一块工作区缓冲的独占租约（归还前任何其它申请拿不到它）。"""

    id: int
    token: int
    requested_bytes: int
    capacity_bytes: int
    reused: bool
    reused_id: int | None
    buffer: bytearray

    @property
    def borrowed_larger(self) -> bool:
        """是否借到了比本轮申请更大的缓冲（越界仍按申请字节数裁决）。"""
        return self.capacity_bytes > self.requested_bytes


class WorkspacePool:
    """按实际容量记账的工作区缓冲池；所有方法可被多线程并发调用。"""

    def __init__(self, capacity: int = DEFAULT_POOL_CAPACITY):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError("工作区缓冲池总容量必须是正整数（字节）。")
        self.capacity = capacity
        self._lock = threading.RLock()
        self._id_counter = itertools.count(1)
        self._token_counter = itertools.count(1)
        #: 缓冲 id -> 实际缓冲（空闲池）
        self._idle: dict[int, bytearray] = {}
        #: 缓冲 id -> (本轮申请字节数, 实际容量, 本次租约令牌)
        self._in_use: dict[int, tuple[int, int, int]] = {}
        #: 当前在用缓冲的租约令牌集合；归还即移除。
        #: 让释放操作一次性、幂等：请求结束后才触发的陈旧回调若拿着旧令牌，
        #: 不会把已重新借出（已换新令牌）的缓冲再次放回空闲池。
        self._live_tokens: set[int] = set()

    # ------------------------------------------------------------------ #
    # 记账（调用方持锁）
    # ------------------------------------------------------------------ #
    def _used_bytes_locked(self) -> int:
        idle = sum(len(buf) for buf in self._idle.values())
        busy = sum(cap for _, cap, _ in self._in_use.values())
        return idle + busy

    def _oversize_locked(self, size: int) -> WorkspacePoolError:
        used = self._used_bytes_locked()
        return WorkspacePoolError(
            "WORKSPACE_EXCEEDS_CAP",
            f"本轮申请的工作区为 {size} 字节，超过单进程工作区总上限 "
            f"{self.capacity} 字节；即使整个缓冲池空闲也无法容纳，请调小工作区"
            "或调大服务端缓冲池上限配置。",
            details={
                "requested_bytes": size,
                "pool_capacity_bytes": self.capacity,
                "currently_used_bytes": used,
            },
        )

    def _exhausted_locked(self, size: int, reclaimable: int) -> WorkspacePoolError:
        used = self._used_bytes_locked()
        return WorkspacePoolError(
            "WORKSPACE_TEMP_FULL",
            f"工作区缓冲池暂时被其它试跑占满：本轮需要 {size} 字节，池总上限 "
            f"{self.capacity} 字节，当前已记账 {used} 字节（含 {len(self._idle)} 块空闲缓冲、"
            f"{len(self._in_use)} 块在用缓冲）；可回收的空闲容量为 {reclaimable} 字节，"
            "回收后仍不足。请等待其它试跑结束后重试。",
            details={
                "requested_bytes": size,
                "pool_capacity_bytes": self.capacity,
                "currently_used_bytes": used,
                "reclaimable_idle_bytes": reclaimable,
                "idle_buffers": len(self._idle),
                "in_use_buffers": len(self._in_use),
            },
        )

    # ------------------------------------------------------------------ #
    # 申请 / 归还
    # ------------------------------------------------------------------ #
    def acquire(self, size: int) -> Lease:
        """为一次试跑申请 ``size`` 字节的独占工作区缓冲。

        顺序：同尺寸空闲复用 → 借更大的空闲缓冲 → 回收更小的空闲缓冲后
        新建 → 直接新建；任一路径都不得让记账总量超过 ``capacity``。
        """
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError("申请的工作区字节数必须是正整数。")

        with self._lock:
            # 单轮超过总上限：与池内当前占用无关，直接拒绝
            if size > self.capacity:
                raise self._oversize_locked(size)

            # 1) 优先复用同尺寸空闲缓冲（“有同样大小的空闲缓冲就直接用”）
            for buf_id, buf in self._idle.items():
                if len(buf) == size:
                    del self._idle[buf_id]
                    return self._checkout_locked(buf_id, buf, size, reused=True)

            # 2) 借一块更大的空闲缓冲（不新建、不改变记账总量）
            larger = [
                (buf_id, buf) for buf_id, buf in self._idle.items() if len(buf) >= size
            ]
            if larger:
                larger.sort(key=lambda item: (len(item[1]), item[0]))
                buf_id, buf = larger[0]
                del self._idle[buf_id]
                return self._checkout_locked(buf_id, buf, size, reused=True)

            used = self._used_bytes_locked()
            reclaimable = sum(
                len(buf) for buf in self._idle.values() if len(buf) < size
            )

            # 3) 先尝试新建（不回收也放得下时不动现有空闲缓冲）
            if used + size <= self.capacity:
                return self._allocate_locked(size)

            # 4) 回收更小的空闲缓冲为新一轮腾空间（更大的上面已经考虑过）
            if self._idle:
                for buf_id in list(self._idle.keys()):
                    del self._idle[buf_id]
                used_after_reclaim = self._used_bytes_locked()
                if used_after_reclaim + size <= self.capacity:
                    return self._allocate_locked(size)

            # 5) 其它试跑暂时占满（单轮本身并未超过总上限）
            raise self._exhausted_locked(size, reclaimable)

    def _checkout_locked(self, buf_id: int, buf: bytearray, size: int, reused: bool) -> Lease:
        """把一块缓冲登记为在用，并签发本次独占租约令牌。"""
        token = next(self._token_counter)
        self._in_use[buf_id] = (size, len(buf), token)
        self._live_tokens.add(token)
        return Lease(
            id=buf_id, token=token, requested_bytes=size, capacity_bytes=len(buf),
            reused=reused, reused_id=buf_id if reused else None, buffer=buf,
        )

    def _allocate_locked(self, size: int) -> Lease:
        buf_id = next(self._id_counter)
        buf = bytearray(size)
        return self._checkout_locked(buf_id, buf, size, reused=False)

    def release(self, lease: Lease) -> None:
        """归还租约对应的缓冲；实际读写结束、结果与缓冲分离后才能调用。

        按租约令牌一次性、幂等归还：同一 ``Lease`` 重复调用安全；若该缓冲
        已被新一轮申请重新借出（令牌已更换），持旧令牌的陈旧回调不会误放。
        """
        with self._lock:
            if lease.token not in self._live_tokens:
                return
            self._live_tokens.discard(lease.token)
            busy = self._in_use.pop(lease.id, None)
            if busy is None:
                return
            self._idle[lease.id] = lease.buffer

    # ------------------------------------------------------------------ #
    # 观测 / 测试辅助
    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, Any]:
        """返回缓冲池当前记账快照（在用与空闲都按实际容量统计）。"""
        with self._lock:
            idle_sizes = sorted(len(b) for b in self._idle.values())
            busy = [
                {"id": buf_id, "requested_bytes": req, "capacity_bytes": cap}
                for buf_id, (req, cap, _token) in sorted(self._in_use.items())
            ]
            idle_bytes = sum(idle_sizes)
            busy_bytes = sum(item["capacity_bytes"] for item in busy)
            return {
                "capacity_bytes": self.capacity,
                "used_bytes": idle_bytes + busy_bytes,
                "available_bytes": self.capacity - idle_bytes - busy_bytes,
                "idle_bytes": idle_bytes,
                "in_use_bytes": busy_bytes,
                "idle_buffer_sizes": idle_sizes,
                "idle_buffer_count": len(idle_sizes),
                "in_use_buffer_count": len(busy),
                "in_use_buffers": busy,
            }

    def reset(self) -> None:
        """清空全部缓冲（主要供测试隔离使用）。"""
        with self._lock:
            self._idle.clear()
            self._in_use.clear()
            self._live_tokens.clear()
