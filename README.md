# 质检盒固件 · 工作区布局核对器

模型升级时，部署工程师需要核对固件里的**工作区张量布局还能不能用**。本项目提供一个 FastAPI 网页：

1. 上传**自包含、单输入单输出、静态形状、float32** 的 ONNX 模型；
2. 模型算子限定为**不广播的 `Add` 与 `Relu`**（其余算子、广播 Add、动态形状、非 float32、多输入输出、外部数据均会被指出并拒绝）；
3. 填写**工作区字节数**、模型中各张量的**字节偏移**和**试跑输入**；
4. 后端严格按模型图中**算子出现的顺序**，在一块字节工作区上用 **NumPy 真实执行**；
5. 布局越界 / 区间冲突 / 违反原地规则时，明确指出**张量与算子**，页面显示**已执行算子数**与逐步时间线；只有全部通过才展示**模型输出**。

## 判定规则（与需求一一对应）

- 每个 float32 张量段为 `[offset, offset + 元素数 × 4)`，偏移需 4 字节对齐，整段必须落在 `[0, workspace_bytes)` 内，否则 `OUT_OF_BOUNDS`（指出张量、写入它的算子、越界字节数）。
- 不同张量的已分配区间不得重叠；冲突报 `REGION_OVERLAP`，同时给出两个张量及其产出算子、当前写入算子。
- **Add 的输出段必须与本步两个输入段完全分开**；任何重叠一律 `ADD_OUTPUT_ALIAS`（即使该输入之后不再使用）。
- **Relu 原地覆盖**仅在“输出与输入指向完全相同的整段”且**本步是该输入张量的最后一次读取**（`readers[input]` 中没有更大的算子下标）时允许；否则：
  - 只部分重叠 → `RELU_PARTIAL_ALIAS`；
  - 之后仍有算子/分支读取该张量 → `RELU_INPLACE_NOT_LAST_READ`，错误中列出所有后续读取算子。
- “供后续分支读取的张量不能被提前覆盖”由上述最后读取分析 + 区间冲突检查共同保证；引擎在每个算子**写入前**完成裁决，违规算子不会执行，因此被保护的字节不会被改动。
- 重叠裁决按“较晚产出该段的算子步骤”进行，所以合法的“Relu 在其输入末读时同段复用”不会在更早的算子处被误报；失败时 `executed_ops` 恰为已完整执行的算子数。

图输入的偏移可选：填写后试跑输入会被拷入工作区（可测试对图输入本身的原地 Relu）；留空则试跑输入以宿主 NumPy 数组参与运算（页面与接口均支持）。所有算子输出张量必须有偏移。

## 目录结构

```
.
├── app/
│   ├── main.py            # FastAPI 路由：/api/inspect、/api/check、/api/health、静态页
│   ├── domain.py          # ONNX 解析/策略校验、布局规则、NumPy 工作区执行引擎
│   └── static/            # 原生 HTML/CSS/JS 页面（无 CDN 依赖，容器内离线可用）
│       ├── index.html
│       ├── styles.css
│       ├── app.js
│       └── demo/          # 内置示例模型 + 示例布局/输入（“加载内置示例”按钮）
├── tests/
│   ├── fixture_factory.py # 21 个场景的 ONNX 夹具工厂（成功/违规/策略拒绝）
│   ├── test_domain.py     # 核心规则 + 字节级原地写验证
│   ├── test_api.py        # HTTP/静态资源/参数校验测试
│   └── fixtures/          # 生成的 .onnx 夹具与 cases.json
├── scripts/
│   ├── build_fixtures.py  # 重新生成 tests/fixtures 与 app/static/demo
│   └── selfcheck.py       # 端到端自测（打真实 HTTP 服务或 --inprocess）
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 用 Docker Compose 启动（推荐）

```bash
# 在仓库根目录
docker compose up --build -d

# 查看启动日志 / 健康状态
docker compose logs -f
docker compose ps

# 打开网页
open http://localhost:8000        # Linux: xdg-open http://localhost:8000
```

- 服务监听容器内 `8000`，compose 映射到宿主机 `8000`；
- 内置健康检查 `GET /api/health`；
- 停止：`docker compose down`；
- 若 8000 端口被占用，改 `docker-compose.yml` 中的 `"8000:8000"` 左侧宿主机端口即可。

## 本地直接运行（无 Docker 时）

需要 Python 3.11+：

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

浏览器访问 <http://localhost:8000>。

## 网页使用流程

1. 打开页面，可直接点 **“加载内置示例”**（自动载入 `quality_box_demo.onnx`、布局与试跑输入），或上传自己的 `.onnx`；
2. 解析后页面列出：算子顺序（Add/Relu 徽标与张量流向）、策略检查结果、全部张量的形状/字节数/角色/读取算子，并为每个张量生成偏移输入框；
3. 填写工作区字节数与各张量偏移（或点 **“一键紧凑排布”** 得到一份互不相交的建议布局；**“填充示例数值”** 生成确定性输入）；
4. 点 **“▶ 按算子顺序用 NumPy 运行”**：
   - 成功：绿色横幅、`已执行算子 N/N`、逐步时间线（合法原地步带 `⇄` 标记）、模型输出数值；
   - 失败：红色错误卡含错误码、中文原因、**张量名**、**算子标签**、已执行算子数与结构化 details，张量表中高亮冲突张量，时间线定位到中止算子。

## HTTP API

### `POST /api/inspect`（multipart）

- 表单字段：`model`（`.onnx` 文件）
- 返回：`model.nodes`（按顺序）、`model.tensors`（形状/字节/角色/生产者/读取者）、`issues`、`supported`、`suggested.offsets` / `suggested.workspace_bytes`。
- 非 ONNX 内容返回 HTTP 400 `{ok:false, error:{code:"MODEL_PARSE",...}}`。

### `POST /api/check`（multipart）

| 字段 | 说明 |
| --- | --- |
| `model` | ONNX 文件 |
| `workspace_bytes` | 工作区字节数（正整数） |
| `offsets` | JSON 对象：`{张量名: 字节偏移}`，例如 `{"r1":0,"a1":16,"y":32}` |
| `input` | 试跑输入：JSON 数组（扁平或同形嵌套），或空格/逗号分隔数字；需与模型输入形状元素数一致 |

成功响应（节选）：

```json
{
  "ok": true,
  "executed_ops": 3,
  "total_ops": 3,
  "output": {"name": "y", "shape": [4], "values": [[1.0, 2.0, 1.0, 5.0]]},
  "steps": [{"index": 0, "op": "Relu", "output": "r1", "inplace": false, "...": "..."}],
  "inplace_writes": [],
  "layout": [{"name": "r1", "offset": 0, "end": 16, "bytes": 16, "role": "intermediate", "...": "..."}],
  "warnings": []
}
```

布局/规则违规返回 **HTTP 200** 与 `ok:false`（这是一次“检查结论”），例如分支提前覆盖：

```json
{
  "ok": false,
  "executed_ops": 1,
  "total_ops": 4,
  "error": {
    "code": "RELU_INPLACE_NOT_LAST_READ",
    "message": "Relu 算子 #1 Relu（relu_u）拟在输入「t」的同一整段 [0, 16) 上原地覆盖，但该张量在本步之后仍被 1 个算子读取：#2 Add（add_v）。……",
    "tensor": "t",
    "operator": "#1 Relu（relu_u）",
    "details": {"later_reader_indices": [2], "later_readers": ["#2 Add（add_v）"]}
  },
  "steps": [ {"index": 0, "op": "Add", "output": "t", "...": "..."} ]
}
```

请求级错误（坏 JSON、形状不符、非法偏移等）返回 HTTP 400 同构信封。交互式文档见 `/docs`（Swagger）。

curl 示例：

```bash
curl -X POST http://localhost:8000/api/check \
  -F "model=@app/static/demo/demo.onnx" \
  -F "workspace_bytes=64" \
  -F 'offsets={"r1":0,"a1":16,"y":32}' \
  -F 'input=[-2,1,-3,4]'
```

## 自测

```bash
# 1) 单元/接口测试 + 分支覆盖率（开发依赖：pytest pytest-cov httpx）
python3 -m pytest tests/ -q --cov=app --cov-branch --cov-report=term-missing

# 2) 重新生成夹具与内置示例（可选，仓库已附带生成结果）
python3 scripts/build_fixtures.py

# 3) 端到端自测：先启动服务（uvicorn 或 docker compose），再：
python3 scripts/selfcheck.py                 # 默认打 http://127.0.0.1:8000
python3 scripts/selfcheck.py --inprocess      # 不起服务，进程内走 FastAPI
```

覆盖的 23 个夹具场景包括：顺序不相交成功（图输入宿主/入工作区两种）、合法 Relu 末读原地（中间张量与**图输入本身**各一例）、分支未读尽时原地被拒（中间张量 t 与图输入 x 各一例）、Add 同段别名、末算子/首算子越界、无关区间冲突、图输入段冲突、菱形分支全不相交、Relu 部分重叠、对齐、漏偏移、零算子恒等图，以及 Conv / 广播 Add / 双输入 / float16 / 动态形状 / 外部数据 / 垃圾字节等模型拒绝路径。

## 本次实测结果（在交付沙箱中）

- 环境：Debian 12、Python 3.11.2、NumPy 2.4.6、ONNX 1.23.2、FastAPI 0.165.0、Uvicorn 0.55.0。
- `python3 -m pytest tests/`：**51 passed**；`app/domain.py` + `app/main.py` 分支覆盖率约 **88%**（未覆盖行均为防御性/罕见错误分支）。
- `scripts/selfcheck.py --inprocess`：**24/24 通过**；对真实 `uvicorn app.main:app --port 8000` 的 HTTP 自测：**24/24 通过**，服务日志无 Traceback / 500。
- `requirements.txt` 已在空目标目录做过干净安装解析验证，`app.main` 可仅凭锁定依赖导入（与 Docker 构建同路径）。
- 字节级原地写验证（`tests/test_domain.py`）：
  - 中间张量合法原地：`t` 与 `r` 的 NumPy 视图 `ctypes.data` 相同，16 字节工作区最终为 Relu 结果 `[0,2,5,1]`（Add 中间值 `[-3,2,5,1]` 被覆盖）；不相交对照布局中 `t` 段保持 Add 结果、`r` 段为 Relu 结果，输出一致。
  - 图输入合法原地：`Relu(x)->y` 且 `x/y` 同段时，工作区字节由试跑输入 `[-1,2,-3,4]` 变为 `[0,2,0,4]`。
  - 分支保护字节验证：违规 Relu 在执行前被拒（中间张量场景 `executed_ops=1`、图输入场景 `executed_ops=0`），被保护段仍保持原 Add 结果 / 原始试跑输入，未被提前覆盖。
- curl 实测内置示例返回输出 `[1,2,1,5]`、已执行 3/3；分支违规场景返回 `RELU_INPLACE_NOT_LAST_READ`、已执行 1/4 并列出后续 `#2 Add（add_v）`。
- 前端 `node --check app/static/app.js` 语法通过；首页、`app.js`、`styles.css`、`/demo/demo.onnx`、`/demo/demo_case.json`、`/docs` 均 HTTP 200。
- Docker 资产（`Dockerfile`、`docker-compose.yml`）已按 Python 3.11-slim + 锁定版本编写并通过 YAML 解析校验；**本交付沙箱内没有 docker/podman 守护进程与二进制，无法在此实际执行 `docker compose build/up`**；容器内启动命令与本地实测通过的 uvicorn 命令完全一致，依赖版本即本地实测版本。

## 设计说明与边界

- 执行引擎把工作区实现为一块 `bytearray`，张量段通过 `memoryview` + `np.frombuffer(..., dtype=float32).reshape(shape)` 得到**可写视图**，算子用 `np.maximum(..., out=view)` / `np.add(..., out=view)` 直接写入所填布局；因此“在布局中实际运行”不是另起一套抽象数组，而是真实落在所填字节偏移上。
- 布局策略采用题目明确授予的唯一重叠例外（Relu 末读同段）；不做通用的生命周期内存复用，避免放行题目未授权的别名——这对固件核对是保守且可解释的。
- 模型解析使用 `onnx` + 形状推断，并对 Add/Relu 做最小形状补全；不执行 ONNX 运行时，所有数值计算由 NumPy 完成（与限定算子语义一致）。

## 待完成 / 可选后续

- 在装有 Docker 的目标机器上执行 `docker compose up --build` 做一次镜像构建与浏览器人工走查（本沙箱无容器运行时，未能代跑）。
- 如需对接真实固件：可增加导出“布局报告（JSON/HTML）”、偏移 CSV 导入、工作区十六进制转储对比，以及对更多算子（仍需逐条定义原地规则）的支持。
- 可补充浏览器端到端测试（Playwright）覆盖拖拽上传与结果渲染；当前前端逻辑经语法检查与接口联调，但未在真实浏览器中点击验证。
- 若固件要求严格对齐（如 16/32 字节）或工作区带堆管理头，可把 4 字节对齐校验升级为可配置对齐参数。
