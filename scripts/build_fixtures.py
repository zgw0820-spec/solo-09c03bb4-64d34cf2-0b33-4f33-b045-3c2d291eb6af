#!/usr/bin/env python3
"""生成自测夹具 ONNX、cases.json 以及网页内置示例资源。

用法：python3 scripts/build_fixtures.py
输出：
  tests/fixtures/<case-id>.onnx
  tests/fixtures/cases.json
  app/static/demo/demo.onnx
  app/static/demo/demo_case.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

import fixture_factory as ff  # noqa: E402


def main() -> int:
    fixtures_dir = REPO / "tests" / "fixtures"
    demo_dir = REPO / "app" / "static" / "demo"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    cases = ff.build_cases()
    index = []
    for case in cases:
        if case.model is not None:
            path = fixtures_dir / f"{case.id}.onnx"
            path.write_bytes(ff.serialize(case.model))
            model_file = path.name
        else:
            model_file = None
            (fixtures_dir / f"{case.id}.bin").write_bytes(case.raw or b"")
        index.append({
            "id": case.id,
            "title": case.title,
            "model_file": model_file,
            "raw_file": None if case.model is not None else f"{case.id}.bin",
            "workspace_bytes": case.workspace_bytes,
            "offsets": case.offsets,
            "input": case.input,
            "expect_ok": case.expect_ok,
            "expected_code": case.expected_code,
            "expected_executed": case.expected_executed,
            "expected_output": case.expected_output,
            "expect_tensor": case.expect_tensor,
            "expect_operator_contains": case.expect_operator_contains,
        })

    (fixtures_dir / "cases.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    demo_bytes = ff.serialize(ff.sequential_model())
    (demo_dir / "demo.onnx").write_bytes(demo_bytes)
    (demo_dir / "demo_case.json").write_text(
        json.dumps(ff.DEMO_CASE, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"生成 {len(cases)} 个场景夹具 -> {fixtures_dir}")
    print(f"内置示例 -> {demo_dir / 'demo.onnx'} ({len(demo_bytes)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
