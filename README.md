# 质检盒固件 · 工作区布局核对器

模型升级时，部署工程师需要核对固件里的**工作区张量布局还能不能用**。本项目提供一个 FastAPI 网页：

1. 上传**自包含、单输入单输出、静态形状、float32** 的 ONNX 模型；
2. 模型算子限定为**不广播的 `Add` 与 `Relu`**（其余算子、广播 Add、动态形状、非 float32、多输入输出、外部数据均会被指出并拒绝）；
3. 填写**工作区字节数**、模型中各张量的**字节偏移**和**试跑输入**；
4. 后端严格按模型图中**算子出现的顺序**，在一块字节工作区上用 **NumPy 真实执行**；
5. 布局越界 / 区间冲突 / 违反原地规则时，明确指出**张量与算子**，页面显示**已执行算子数**与逐步时间线；只有全部通过才展示**模型输出**。

工程师常对同一个模型反复试跑（只改输入或偏移）。后端因此维护一个**进程内工作区缓冲池**：同样大小的空闲缓冲直接复用，容量允许时多轮试跑并行，单轮超上限与暂时占满在网页上分别提示。

## 试跑工作区缓冲池（本次新增）

- **复用优先**：每轮试跑从缓冲池借一块 `bytearray`。优先复用**同尺寸**空闲缓冲；没有同尺寸时可**借更大的**空闲缓冲（越界仍按本轮**申请/填写**的字节数裁决，不因为物理上放得下而放水）。
- **总上限可配置**：单进程缓冲池总容量由环境变量 `QC_WORKSPACE_POOL_BYTES`（默认 16 MiB）控制；**正在使用与空闲的缓冲都按实际容量计入** `used_bytes`（`GET /api/workspace` 可查）。
- **并行与回收**：容量足够时多轮试跑并行，每轮独占一块缓冲；空间不够时先**回收空闲缓冲**为新一轮腾地方，回收后仍放不下才拒绝。
- **两类容量错误分开**：
  - 单轮申请本身超过总上限（池全空也放不下）→ HTTP **400** `WORKSPACE_EXCEEDS_CAP`，提示调小工作区或调大服务端上限；
  - 单轮未超限、但被其它试跑暂时占满 → HTTP **503** `WORKSPACE_TEMP_FULL`，等其它试跑归还后重试即可。网页用不同横幅区分这两者。
- **生命周期**：每轮独占缓冲，等实际读写结束、**结果与缓冲分离**（输出已 `.copy()` 成独立数组）后才归还；试跑报错（布局违规）或**浏览器断开**（请求协程被取消）也会在后台线程跑完读写后再归还，不泄漏。归还回调挂在底层 `concurrent.futures` 上，不依赖请求事件循环是否存活；每次申请签发唯一租约令牌，旧回调不会误放已被新一轮借走的缓冲。
- 响应里新增 `buffer` 字段：`reused`（本轮是否复用）、`lease_id`、`requested_bytes` / `capacity_bytes`、`borrowed_larger`；网页成功/失败横幅都会标出本轮是“♻ 复用”还是“🆕 新分配”。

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
│   ├── main.py            # FastAPI 路由：/api/inspect、/api/check、/api/workspace、/api/health、静态页
│   ├── domain.py          # ONNX 解析/策略校验、布局规则、NumPy 工作区执行引擎（可复用外部缓冲）
│   ├── workspace.py       # 进程内工作区缓冲池：复用/回收/容量记账/租约令牌/两类容量错误
│   └── static/            # 原生 HTML/CSS/JS 页面（无 CDN 依赖，容器内离线可用）
│       ├── index.html
│       ├── styles.css
│       ├── app.js
│       └── demo/          # 内置示例模型 + 示例布局/输入（“加载内置示例”按钮）
├── tests/
│   ├── fixture_factory.py # 21 个场景的 ONNX 夹具工厂（成功/违规/策略拒绝）
│   ├── test_domain.py     # 核心规则 + 字节级原地写验证
│   ├── test_workspace.py  # 缓冲池：复用/借大块/回收/记账/并发争用/陈旧令牌/外部缓冲
│   ├── test_workspace_api.py # HTTP：复用标记、400 vs 503、并行、报错后再跑、断开归还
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
- 缓冲池通过 compose 的环境变量配置：`QC_WORKSPACE_POOL_BYTES`（总上限，默认 16 MiB）、`QC_WORKSPACE_RUN_THREADS`（并行试跑线程数，默认 16）；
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
5. 页面顶部的 **试跑工作区缓冲池**卡片实时显示总上限、已记账（含空闲与在用）、剩余可申请与各块容量；每次结果横幅标出本轮是 **♻ 复用空闲缓冲**（含缓冲编号、申请/实际字节数，借大块时额外提示越界仍按申请字节裁决）还是 **🆕 新分配**；遇到容量问题时，**503 暂时占满**（橙色“⏳”，等会重试）与 **400 单轮超上限**（红色“✕”，需改配置）分横幅显示。

## HTTP API

### `POST /api/inspect`（multipart）

- 表单字段：`model`（`.onnx` 文件）
- 返回：`model.nodes`（按顺序）、`model.tensors`（形状/字节/角色/生产者/读取者）、`issues`、`supported`、`suggested.offsets` / `suggested.workspace_bytes`。
- 非 ONNX 内容返回 HTTP 400 `{ok:false, error:{code:"MODEL_PARSE",...}}`。

### `GET /api/workspace`

缓冲池记账快照。**在用与空闲缓冲都按实际容量计入** `used_bytes`：

```json
{
  "ok": true,
  "capacity_bytes": 16777216,
  "used_bytes": 64,
  "available_bytes": 16777152,
  "idle_bytes": 64,
  "in_use_bytes": 0,
  "idle_buffer_sizes": [64],
  "idle_buffer_count": 1,
  "in_use_buffer_count": 0,
  "in_use_buffers": []
}
```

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
  "warnings": [],
  "buffer": {
    "lease_id": 1,
    "reused": true,
    "reused_lease_id": 1,
    "requested_bytes": 64,
    "capacity_bytes": 64,
    "borrowed_larger": false
  }
}
```

工作区缓冲池的两类容量错误（与布局违规不同，属于容量裁决）：

| HTTP | error.code | 含义 |
| --- | --- | --- |
| 400 | `WORKSPACE_EXCEEDS_CAP` | 单轮申请字节数超过缓冲池总上限；即使池全空也放不下，需调小工作区或调大 `QC_WORKSPACE_POOL_BYTES` |
| 503 | `WORKSPACE_TEMP_FULL` | 单轮未超限，但其它试跑暂时占满（含空闲回收后仍不足）；等其它试跑归还后重试 |

两者响应都带 `workspace`（当前缓冲池快照）；网页对 503 显示“⏳ 工作区暂时占满”，对 400 显示“✕ 单轮工作区超过总上限”。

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
- `python3 -m pytest tests/`：**78 passed**（原 51 + 缓冲池 27）；分支覆盖率 **90%**，其中新增 `app/workspace.py` **98%**、`app/main.py` **99%**；`app/domain.py` 保持 88%（未覆盖行均为防御性/罕见错误分支）。
- `scripts/selfcheck.py` 对真实 `uvicorn app.main:app --port 8000` 的 HTTP 自测：**24/24 通过**，原有布局检查与试跑结果无回归，服务日志无 Traceback / 500。
- 缓冲池专项实测（pytest + 真实 HTTP）：
  - **连续复用**：同一模型连续两轮（只改输入），第二轮 `buffer.reused=true`、`reused_lease_id` 与首轮相同；池里始终只有一块同尺寸空闲缓冲。
  - **借大块 + 越界按申请判**：池里有 64 B 空闲块时申请 16 B，返回 `borrowed_larger=true`、`capacity_bytes=64`；越界错误的 `details.workspace_bytes=16`，仍按本轮申请的 16 B 裁决。
  - **并发争用**：带屏障的多线程测试证明容量足够时 n 轮真正并行（同时在执行数峰值为 n）、各拿独立租约；超额订阅时恰好 2 块成功、其余得到 `WORKSPACE_TEMP_FULL`，成功与失败路径都不泄漏缓冲。
  - **400 vs 503**：申请 1 MiB（>256 KiB 池上限）在空池上也返回 400 `WORKSPACE_EXCEEDS_CAP`；占用后再申请返回 503 `WORKSPACE_TEMP_FULL`，占用释放后同一请求立即成功。
  - **报错后再跑**：先跑一个 `OUT_OF_BOUNDS` 失败轮，缓冲仍归还；下一轮成功并复用同一块（`reused=true`）。
  - **浏览器断开**：注入延迟后取消请求协程，后台线程仍跑完实际读写并由 `concurrent` 回调归还（`in_use` 最终归零、缓冲进入空闲池），下一轮可复用；旧租约令牌在缓冲被重新借出后不会误放（专门的陈旧令牌测试）。
- 字节级原地写验证（`tests/test_domain.py`，保持不变并全部通过）：
  - 中间张量合法原地：`t` 与 `r` 的 NumPy 视图 `ctypes.data` 相同，16 字节工作区最终为 Relu 结果 `[0,2,5,1]`（Add 中间值 `[-3,2,5,1]` 被覆盖）；不相交对照布局中 `t` 段保持 Add 结果、`r` 段为 Relu 结果，输出一致。
  - 图输入合法原地：`Relu(x)->y` 且 `x/y` 同段时，工作区字节由试跑输入 `[-1,2,-3,4]` 变为 `[0,2,0,4]`。
  - 分支保护字节验证：违规 Relu 在执行前被拒（中间张量场景 `executed_ops=1`、图输入场景 `executed_ops=0`），被保护段仍保持原 Add 结果 / 原始试跑输入，未被提前覆盖。
- curl 实测内置示例返回输出 `[1,2,1,5]`、已执行 3/3；分支违规场景返回 `RELU_INPLACE_NOT_LAST_READ`、已执行 1/4 并列出后续 `#2 Add（add_v）`。
- 前端 `node --check app/static/app.js` 语法通过；首页、`app.js`、`styles.css`、`/api/workspace`、`/demo/demo.onnx`、`/demo/demo_case.json`、`/docs` 均 HTTP 200，页面含缓冲池状态卡与“♻ 复用 / 🆕 新分配”标记。
- Docker 资产（`Dockerfile`、`docker-compose.yml`）已按 Python 3.11-slim + 锁定版本编写，compose 增加 `QC_WORKSPACE_POOL_BYTES` / `QC_WORKSPACE_RUN_THREADS` 配置并通过 YAML 解析校验；**本交付沙箱内没有 docker/podman 守护进程与二进制，无法在此实际执行 `docker compose build/up`**；容器内启动命令与本地实测通过的 uvicorn 命令完全一致，依赖版本即本地实测版本。

## 设计说明与边界

- 执行引擎把工作区实现为一块 `bytearray`，张量段通过 `memoryview` + `np.frombuffer(..., dtype=float32).reshape(shape)` 得到**可写视图**，算子用 `np.maximum(..., out=view)` / `np.add(..., out=view)` 直接写入所填布局；因此“在布局中实际运行”不是另起一套抽象数组，而是真实落在所填字节偏移上。引擎新增可选 `buffer` 入参：传入缓冲池借来的 `bytearray` 时直接复用，越界仍以本轮逻辑工作区大小裁决。
- 缓冲池只负责**字节缓冲的复用与容量记账**，不改变任何布局规则；模型输出在归还前 `.copy()` 与缓冲分离，因此复用同一块缓冲不会让上一轮结果被下一轮覆写。
- 阻塞式 NumPy 执行放入有界 `ThreadPoolExecutor`，配合缓冲池实现“容量允许时并行、不足时 503”；并行度受 `QC_WORKSPACE_RUN_THREADS` 与池容量共同约束。
- 布局策略采用题目明确授予的唯一重叠例外（Relu 末读同段）；不做通用的生命周期内存复用，避免放行题目未授权的别名——这对固件核对是保守且可解释的。
- 模型解析使用 `onnx` + 形状推断，并对 Add/Relu 做最小形状补全；不执行 ONNX 运行时，所有数值计算由 NumPy 完成（与限定算子语义一致）。

## 待完成 / 可选后续

- 在装有 Docker 的目标机器上执行 `docker compose up --build` 做一次镜像构建与浏览器人工走查（本沙箱无容器运行时，未能代跑）；并在真实浏览器点击验证缓冲池状态卡与复用标记的渲染（当前已通过接口联调与 `node --check`，但未做浏览器端到端点击测试）。
- 真实 NumPy 试跑在毫秒级完成，真实网络下难以稳定在“读写中途”断开；断开-归还语义目前由注入延迟的单元测试保证，可在更慢的大模型/人为限速环境补一次真实中断演练。
- 如需对接真实固件：可增加导出“布局报告（JSON/HTML）”、偏移 CSV 导入、工作区十六进制转储对比，以及对更多算子（仍需逐条定义原地规则）的支持。
- 可补充浏览器端到端测试（Playwright）覆盖拖拽上传、结果渲染与 503/400 横幅；当前前端逻辑经语法检查与接口联调，但未在真实浏览器中点击验证。
- 若固件要求严格对齐（如 16/32 字节）或工作区带堆管理头，可把 4 字节对齐校验升级为可配置对齐参数。
