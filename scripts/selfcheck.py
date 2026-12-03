#!/usr/bin/env python3
"""端到端自测脚本：通过 HTTP 对网页服务跑全部布局/模型场景，并核对内置示例。

两种运行方式：
  1) 先启动服务（本地 uvicorn 或 docker compose），然后：
       python3 scripts/selfcheck.py
       BASE_URL=http://127.0.0.1:8000 python3 scripts/selfcheck.py
  2) 不依赖外部服务，进程内直接走 FastAPI ASGI：
       python3 scripts/selfcheck.py --inprocess

退出码 0 表示全部断言通过。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import fixture_factory as ff  # noqa: E402


class Runner:
    def __init__(self, base_url: str, inprocess: bool):
        self.inprocess = inprocess
        if inprocess:
            from fastapi.testclient import TestClient
            from app.main import app
            self._client = TestClient(app)
            self.base_url = "inprocess"
        else:
            import httpx
            self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=30)
            self.base_url = base_url.rstrip("/")

    def close(self) -> None:
        self._client.close()

    def get(self, path: str):
        return self._client.get(path)

    def check(self, case: ff.Case):
        data = case.raw if case.raw is not None else ff.serialize(case.model)
        files = {"model": (f"{case.id}.onnx", data, "application/octet-stream")}
        form = {
            "workspace_bytes": str(case.workspace_bytes),
            "offsets": json.dumps(case.offsets),
            "input": json.dumps(case.input),
        }
        return self._client.post("/api/check", files=files, data=form)


def evaluate(case: ff.Case, resp) -> tuple[bool, str]:
    """返回 (是否符合预期, 详情)。"""
    try:
        body = resp.json()
    except Exception:
        return False, f"HTTP {resp.status_code} 非 JSON：{resp.text[:200]}"

    # 垃圾字节：接口约定 400 + MODEL_PARSE
    if case.raw is not None and case.expected_code == "MODEL_PARSE":
        if resp.status_code != 400:
            return False, f"期望 HTTP 400，实际 {resp.status_code}"
        code = body.get("error", {}).get("code")
        return (code == case.expected_code), f"HTTP400 code={code}"

    if not case.expect_ok:
        if body.get("ok") is not False:
            return False, f"期望 ok=false，实际 ok={body.get('ok')}"
        err = body.get("error") or {}
        problems = []
        if case.expected_code and err.get("code") != case.expected_code:
            problems.append(f"code={err.get('code')} 期望 {case.expected_code}")
        if case.expected_executed is not None and body.get("executed_ops") != case.expected_executed:
            problems.append(f"exec={body.get('executed_ops')} 期望 {case.expected_executed}")
        if case.expect_tensor and case.expect_tensor not in (err.get("tensor") or ""):
            problems.append(f"tensor={err.get('tensor')} 期望含 {case.expect_tensor}")
        if case.expect_operator_contains and case.expect_operator_contains not in (err.get("operator") or ""):
            problems.append(f"operator={err.get('operator')} 期望含 {case.expect_operator_contains}")
        return (not problems), "；".join(problems) or (
            f"{err.get('code')} exec={body.get('executed_ops')} tensor={err.get('tensor')} op={err.get('operator')}"
        )

    if body.get("ok") is not True:
        return False, f"期望成功，实际失败：{body.get('error')}"
    problems = []
    if body.get("executed_ops") != case.expected_executed:
        problems.append(f"exec={body.get('executed_ops')} 期望 {case.expected_executed}")
    if case.expected_output is not None:
        got = np.array(body["output"]["values"], dtype=np.float32).ravel()
        exp = np.array(case.expected_output, dtype=np.float32)
        if got.shape != exp.shape or not np.allclose(got, exp, atol=1e-6):
            problems.append(f"output={got.tolist()} 期望 {exp.tolist()}")
    return (not problems), "；".join(problems) or (
        f"exec={body.get('executed_ops')} output={np.array(body['output']['values']).ravel().tolist()}"
    )


def main(argv: list[str]) -> int:
    inprocess = "--inprocess" in argv
    base_url = next((a.split("=", 1)[1] for a in argv if a.startswith("--base-url=")),
                     __import__("os").environ.get("BASE_URL", "http://127.0.0.1:8000"))

    runner = Runner(base_url, inprocess)
    try:
        # 健康检查与首页
        try:
            h = runner.get("/api/health")
            page = runner.get("/")
            demo_case_resp = runner.get("/demo/demo_case.json")
        except Exception as exc:
            print(f"[FATAL] 无法连接服务 {runner.base_url}：{type(exc).__name__}: {exc}")
            print("        请先启动：docker compose up --build  或  python3 -m uvicorn app.main:app --port 8000")
            return 2
        print(f"健康检查 /api/health -> {h.status_code} {h.json().get('ok') if h.status_code==200 else h.text[:120]}")
        print(f"首页 / -> {page.status_code}（含标题：{'工作区布局核对器' in page.text}）")
        demo_case = demo_case_resp.json() if demo_case_resp.status_code == 200 else None
        if demo_case is None:
            print("[WARN] /demo/demo_case.json 不可用，跳过内置示例核对")

        cases = ff.build_cases()
        passed = 0
        failed = []
        print("\n== 场景核对 ==")
        for case in cases:
            resp = runner.check(case)
            ok, detail = evaluate(case, resp)
            passed += ok
            if not ok:
                failed.append(case.id)
            print(f"{'✓ PASS' if ok else '✗ FAIL'}  {case.id:38} {detail}")

        # 内置示例资源 + 用示例载荷走一次真实 /api/check
        if demo_case is not None:
            onnx_resp = runner.get("/demo/demo.onnx")
            files = {"model": (demo_case["filename"], onnx_resp.content, "application/octet-stream")}
            form = {
                "workspace_bytes": str(demo_case["workspace_bytes"]),
                "offsets": json.dumps(demo_case["offsets"]),
                "input": json.dumps(demo_case["input"]),
            }
            resp = runner._client.post("/api/check", files=files, data=form)
            ok, detail = evaluate(ff.Case(
                id="builtin_demo", title="内置示例",
                workspace_bytes=demo_case["workspace_bytes"],
                offsets=demo_case["offsets"], input=demo_case["input"],
                expect_ok=True, expected_executed=demo_case["expected_executed_ops"],
                expected_output=demo_case["expected_output"],
            ), resp)
            passed += ok
            if not ok:
                failed.append("builtin_demo")
            print(f"{'✓ PASS' if ok else '✗ FAIL'}  {'builtin_demo':38} {detail}")

        total = len(cases) + (1 if demo_case else 0)
        print(f"\n结果：{passed}/{total} 通过")
        if failed:
            print("失败场景：" + ", ".join(failed))
            return 1
        print("全部自测通过：分支规则（越界/冲突/Add 分离/Relu 最后读取原地/分支保护）与原地写均符合预期。")
        return 0
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
