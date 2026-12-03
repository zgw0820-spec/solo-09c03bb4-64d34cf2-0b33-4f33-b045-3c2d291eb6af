/* 质检盒固件工作区布局核对器 —— 前端逻辑（原生 JS，无外部依赖） */
"use strict";

const state = {
  file: null,
  inspect: null,
  lastResult: null,
};

const $ = (id) => document.getElementById(id);

const els = {
  dropzone: $("dropzone"),
  modelFile: $("modelFile"),
  fileName: $("fileName"),
  inspectStatus: $("inspectStatus"),
  modelPanel: $("modelPanel"),
  modelMeta: $("modelMeta"),
  nodeList: $("nodeList"),
  issueList: $("issueList"),
  layoutCard: $("layoutCard"),
  runCard: $("runCard"),
  workspaceBytes: $("workspaceBytes"),
  trialInput: $("trialInput"),
  inputNameHint: $("inputNameHint"),
  inputShapeHint: $("inputShapeHint"),
  tensorRows: $("tensorRows"),
  autoLayoutBtn: $("autoLayoutBtn"),
  fillInputBtn: $("fillInputBtn"),
  demoBtn: $("demoBtn"),
  runBtn: $("runBtn"),
  runProgress: $("runProgress"),
  execCount: $("execCount"),
  runVerdict: $("runVerdict"),
  progressFill: $("progressFill"),
  stepTimeline: $("stepTimeline"),
  resultPanel: $("resultPanel"),
  poolRefreshBtn: $("poolRefreshBtn"),
  poolCapacity: $("poolCapacity"),
  poolUsed: $("poolUsed"),
  poolAvailable: $("poolAvailable"),
  poolInUse: $("poolInUse"),
  poolIdle: $("poolIdle"),
  poolFill: $("poolFill"),
  poolDetail: $("poolDetail"),
};

// ---------------------------------------------------------------------------
// 工具
// ---------------------------------------------------------------------------
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function shapeText(shape) {
  if (!shape) return "未知";
  return "[" + shape.map((d) => (d === null ? "?" : d)).join(", ") + "]";
}

function opBadge(op) {
  const cls = ["Add", "Relu"].includes(op) ? `op-${op}` : "op-OTHER";
  return `<span class="op-badge ${cls}">${escapeHtml(op)}</span>`;
}

function setStatus(kind, html) {
  els.inspectStatus.hidden = false;
  els.inspectStatus.className = "inline-status " + kind;
  els.inspectStatus.innerHTML = html;
}

async function postForm(url, form) {
  const resp = await fetch(url, { method: "POST", body: form });
  let data = null;
  const text = await resp.text();
  try { data = text ? JSON.parse(text) : null; } catch { data = { ok: false, error: { message: "服务端返回了非 JSON 内容：" + text.slice(0, 300) } }; }
  return { httpStatus: resp.status, data };
}

// ---------------------------------------------------------------------------
// 工作区缓冲池状态
// ---------------------------------------------------------------------------
function formatBytes(n) {
  if (n == null) return "—";
  if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(2) + " MiB";
  if (n >= 1024) return (n / 1024).toFixed(1) + " KiB";
  return n + " B";
}

async function refreshPoolStats() {
  try {
    const resp = await fetch("/api/workspace");
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const s = await resp.json();
    els.poolCapacity.textContent = formatBytes(s.capacity_bytes);
    els.poolUsed.textContent = formatBytes(s.used_bytes);
    els.poolAvailable.textContent = formatBytes(s.available_bytes);
    els.poolInUse.textContent = String(s.in_use_buffer_count);
    els.poolIdle.textContent = String(s.idle_buffer_count);
    const pct = s.capacity_bytes ? Math.min(100, (s.used_bytes / s.capacity_bytes) * 100) : 0;
    els.poolFill.style.width = pct.toFixed(1) + "%";
    els.poolFill.classList.toggle("full", pct >= 95);
    const idleText = s.idle_buffer_sizes.length
      ? "空闲块容量 " + s.idle_buffer_sizes.map((b) => b + " B").join("、")
      : "无空闲块";
    const busyText = s.in_use_buffers.length
      ? "在用 " + s.in_use_buffers.map((b) => `#${b.id}（申请 ${b.requested_bytes} B / 实际 ${b.capacity_bytes} B）`).join("、")
      : "无在用块";
    els.poolDetail.textContent = `${idleText}；${busyText}。空闲与在用均按实际容量记账。`;
    return s;
  } catch (err) {
    els.poolDetail.textContent = "缓冲池状态获取失败：" + err.message;
    return null;
  }
}

els.poolRefreshBtn.addEventListener("click", refreshPoolStats);
document.addEventListener("DOMContentLoaded", refreshPoolStats);

// ---------------------------------------------------------------------------
// 上传 / 解析
// ---------------------------------------------------------------------------
function setFile(file) {
  state.file = file || null;
  els.fileName.textContent = file ? `${file.name}（${(file.size / 1024).toFixed(1)} KB）` : "尚未选择文件";
}

els.dropzone.addEventListener("click", () => els.modelFile.click());
els.dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.modelFile.click(); } });
els.modelFile.addEventListener("change", () => {
  if (els.modelFile.files && els.modelFile.files[0]) {
    setFile(els.modelFile.files[0]);
    inspectModel();
  }
});
["dragover", "dragenter"].forEach((ev) => els.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); els.dropzone.classList.add("drag");
}));
["dragleave", "drop"].forEach((ev) => els.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); els.dropzone.classList.remove("drag");
}));
els.dropzone.addEventListener("drop", (e) => {
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) {
    setFile(f);
    inspectModel();
  }
});

async function inspectModel() {
  if (!state.file) { setStatus("error", "请先选择 .onnx 模型文件。"); return; }
  setStatus("info", '<span class="spinner"></span> 正在解析 ONNX 并检查算子/形状策略…');
  els.modelPanel.hidden = true;
  els.layoutCard.hidden = true;
  els.runCard.hidden = true;
  els.resultPanel.innerHTML = "";
  els.runProgress.hidden = true;

  const form = new FormData();
  form.append("model", state.file);
  let out;
  try {
    out = await postForm("/api/inspect", form);
  } catch (err) {
    setStatus("error", "请求解析接口失败：" + escapeHtml(err.message));
    return;
  }
  const data = out.data;
  if (!data || data.ok === false) {
    setStatus("error", "模型解析失败：" + escapeHtml(data?.error?.message || "未知错误"));
    return;
  }
  state.inspect = data;
  renderInspect(data);
  if (data.supported) {
    setStatus("ok", `模型解析通过：${data.model.nodes.length} 个算子，${data.model.tensors.length} 个张量。请填写布局后运行。`);
  } else {
    setStatus("error", "模型不符合上传约束（见右侧策略检查），无法进入布局核对。");
  }
}

function renderInspect(data) {
  const m = data.model;
  els.modelPanel.hidden = false;
  els.layoutCard.hidden = false;
  els.runCard.hidden = false;

  els.modelMeta.innerHTML = [
    `<span class="meta-chip">文件 <b>${escapeHtml(m.filename)}</b></span>`,
    `<span class="meta-chip">IR <b>${escapeHtml(m.ir_version ?? "?")}</b></span>`,
    `<span class="meta-chip">Opset <b>${escapeHtml(m.opset)}</b></span>`,
    m.input ? `<span class="meta-chip">输入 <b>${escapeHtml(m.input.name)}</b> ${escapeHtml(shapeText(m.input.shape))} · ${escapeHtml(m.input.dtype)}</span>` : "",
    m.output ? `<span class="meta-chip">输出 <b>${escapeHtml(m.output.name)}</b> ${escapeHtml(shapeText(m.output.shape))} · ${escapeHtml(m.output.dtype)}</span>` : "",
  ].join("");

  els.nodeList.innerHTML = m.nodes.length
    ? m.nodes.map((n) => `
      <li class="node-item">
        <span class="node-idx">${String(n.index).padStart(2, "0")}</span>
        ${opBadge(n.op)}
        <span class="node-name">${escapeHtml(n.name || "(未命名)")}</span>
        <span class="node-io">${escapeHtml(n.inputs.join(", "))} → ${escapeHtml(n.outputs.join(", "))}</span>
      </li>`).join("")
    : '<li class="issue-empty">模型中没有算子（恒等图）。</li>';

  const errors = (data.issues || []).filter((i) => i.severity !== "warn");
  const warns = (data.issues || []).filter((i) => i.severity === "warn");
  els.issueList.innerHTML = (data.issues || []).length
    ? data.issues.map((i) => `
      <div class="issue-item ${i.severity === "warn" ? "warn" : "error"}">
        <span class="issue-code">${escapeHtml(i.code)}</span>
        ${escapeHtml(i.message)}
        ${i.tensor ? `<div class="muted small">张量：<code>${escapeHtml(i.tensor)}</code></div>` : ""}
        ${i.operator ? `<div class="muted small">算子：<code>${escapeHtml(i.operator)}</code></div>` : ""}
      </div>`).join("")
    : `<div class="issue-empty">✓ 策略检查通过：单输入单输出、静态 float32、算子均为不广播 Add/Relu、无外部数据。</div>`;

  if (m.input) {
    els.inputNameHint.textContent = m.input.name;
    els.inputShapeHint.textContent = `形状 ${shapeText(m.input.shape)}，${m.input.bytes / 4} 个 float32 元素；可填扁平数组或同形嵌套数组。`;
  }

  renderTensorRows(m, data.suggested);
  // 默认用建议布局预填工作区字节数（偏移留给用户按需调整；这里直接预填建议偏移，方便立即运行）
  if (data.suggested && data.suggested.workspace_bytes) {
    if (!els.workspaceBytes.value) els.workspaceBytes.value = data.suggested.workspace_bytes;
    applyOffsets(data.suggested.offsets, /*onlyEmpty*/ true);
  }
  fillSampleInput();
}

function renderTensorRows(m, suggested) {
  const sug = suggested?.offsets || {};
  els.tensorRows.innerHTML = m.tensors.map((t) => {
    const isConst = t.role === "initializer";
    const readers = (t.readers || []).map((i) => `#${i}`).join(", ") || (t.role === "graph_output" ? "图输出" : "—");
    return `
      <tr data-tensor="${escapeHtml(t.name)}">
        <td class="name-cell">${escapeHtml(t.name)}</td>
        <td><span class="role-pill role-${t.role}">${roleLabel(t.role)}</span></td>
        <td class="mono">${escapeHtml(shapeText(t.shape))}</td>
        <td class="mono">${t.bytes == null ? "?" : t.bytes + " B"}</td>
        <td>${isConst
          ? '<span class="muted">内嵌常量，不占工作区</span>'
          : `<input class="tensor-offset" type="number" min="0" step="4" data-name="${escapeHtml(t.name)}"
               placeholder="留空" value="" inputmode="numeric" />`}</td>
        <td class="suggest-cell">${sug[t.name] != null ? sug[t.name] : "—"}</td>
        <td class="reader-list">${escapeHtml(readers)}</td>
      </tr>`;
  }).join("");
}

function roleLabel(role) {
  return {
    graph_input: "模型输入",
    graph_output: "模型输出",
    intermediate: "中间张量",
    initializer: "内嵌常量",
    input_output: "输入=输出",
  }[role] || role;
}

function applyOffsets(map, onlyEmpty) {
  document.querySelectorAll(".tensor-offset").forEach((inp) => {
    const name = inp.dataset.name;
    if (map[name] == null) return;
    if (onlyEmpty && inp.value !== "") return;
    inp.value = map[name];
    inp.classList.remove("invalid");
  });
}

function collectOffsets() {
  const offsets = {};
  const bad = [];
  document.querySelectorAll(".tensor-offset").forEach((inp) => {
    const raw = inp.value.trim();
    inp.classList.remove("invalid");
    if (raw === "") return;
    const v = Number(raw);
    if (!Number.isInteger(v) || v < 0) {
      inp.classList.add("invalid");
      bad.push(inp.dataset.name);
      return;
    }
    offsets[inp.dataset.name] = v;
  });
  return { offsets, bad };
}

function fillSampleInput() {
  const m = state.inspect?.model;
  if (!m?.input?.shape) return;
  const n = m.input.shape.reduce((a, d) => a * (d || 0), 1);
  // 确定性的小整数序列，便于人工核对
  const vals = Array.from({ length: n }, (_, i) => ((i * 3) % 7) - 3);
  els.trialInput.value = JSON.stringify(vals);
}

els.autoLayoutBtn.addEventListener("click", () => {
  if (!state.inspect) return;
  const sug = state.inspect.suggested;
  applyOffsets(sug.offsets, false);
  els.workspaceBytes.value = sug.workspace_bytes;
  clearConflictRows();
});
els.fillInputBtn.addEventListener("click", fillSampleInput);

// ---------------------------------------------------------------------------
// 内置示例
// ---------------------------------------------------------------------------
els.demoBtn.addEventListener("click", async () => {
  try {
    const [onnxResp, caseResp] = await Promise.all([
      fetch("/demo/demo.onnx"),
      fetch("/demo/demo_case.json"),
    ]);
    if (!onnxResp.ok || !caseResp.ok) throw new Error("示例资源缺失（HTTP " + onnxResp.status + "/" + caseResp.status + "）");
    const blob = await onnxResp.blob();
    const demoCase = await caseResp.json();
    state.file = new File([blob], demoCase.filename || "quality_box_demo.onnx", { type: "application/octet-stream" });
    setFile(state.file);
    await inspectModel();
    if (state.inspect?.supported) {
      els.workspaceBytes.value = demoCase.workspace_bytes;
      applyOffsets(demoCase.offsets, false);
      els.trialInput.value = JSON.stringify(demoCase.input);
      setStatus("ok", "已载入内置示例（含 3 个算子与一份已知布局），点击“按算子顺序用 NumPy 运行”即可看到成功输出。");
      els.runCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  } catch (err) {
    setStatus("error", "加载内置示例失败：" + escapeHtml(err.message));
  }
});

// ---------------------------------------------------------------------------
// 运行核对
// ---------------------------------------------------------------------------
els.runBtn.addEventListener("click", runCheck);

async function runCheck() {
  if (!state.file) { alert("请先上传 ONNX 模型。"); return; }
  if (!state.inspect?.supported) { alert("模型未通过策略检查，请先处理页面列出的问题。"); return; }

  const wsRaw = els.workspaceBytes.value.trim();
  const ws = Number(wsRaw);
  if (!Number.isInteger(ws) || ws <= 0) { alert("请填写大于 0 的工作区字节数。"); els.workspaceBytes.focus(); return; }

  const { offsets, bad } = collectOffsets();
  if (bad.length) { alert("以下张量偏移不是非负整数：" + bad.join("、")); return; }
  const inputText = els.trialInput.value.trim();
  if (!inputText) { alert("请填写试跑输入。"); els.trialInput.focus(); return; }

  els.runBtn.disabled = true;
  els.runBtn.classList.add("running");
  els.runBtn.innerHTML = '<span class="spinner"></span> 正在运行…';
  els.resultPanel.innerHTML = "";
  els.runProgress.hidden = false;
  els.runVerdict.textContent = "运行中…";
  els.runVerdict.className = "verdict";
  renderTimeline(null, 0, 0, "running");

  const form = new FormData();
  form.append("model", state.file);
  form.append("workspace_bytes", String(ws));
  form.append("offsets", JSON.stringify(offsets));
  form.append("input", inputText);

  let out;
  try {
    out = await postForm("/api/check", form);
  } catch (err) {
    els.runBtn.disabled = false;
    els.runBtn.classList.remove("running");
    els.runBtn.innerHTML = "▶ 按算子顺序用 NumPy 运行";
    els.execCount.textContent = "已执行算子 0 / " + state.inspect.model.nodes.length;
    els.runVerdict.textContent = "请求失败";
    els.runVerdict.className = "verdict fail";
    els.resultPanel.innerHTML = `<div class="result-banner fail"><div class="result-title">✕ 无法完成请求</div>
      <p class="result-msg">${escapeHtml(err.message)}</p></div>`;
    return;
  }

  const data = out.data || { ok: false, error: { message: "无响应" } };
  state.lastResult = data;
  els.runBtn.disabled = false;
  els.runBtn.classList.remove("running");
  els.runBtn.innerHTML = "▶ 按算子顺序用 NumPy 运行";

  // 缓冲池两类容量错误：单轮超上限（400）与暂时被其它试跑占满（503）分开提示
  const errCode = data.error?.code;
  if (out.httpStatus === 503 && errCode === "WORKSPACE_TEMP_FULL") {
    els.execCount.textContent = `已执行算子 0 / ${state.inspect.model.nodes.length}`;
    els.progressFill.style.width = "0%";
    els.runVerdict.textContent = "⏳ 工作区暂时占满";
    els.runVerdict.className = "verdict fail";
    renderTimeline([], state.inspect.model.nodes.length, 0, "pending");
    renderPoolExhausted(data);
    refreshPoolStats();
    return;
  }
  if (out.httpStatus === 400 && errCode === "WORKSPACE_EXCEEDS_CAP") {
    els.execCount.textContent = `已执行算子 0 / ${state.inspect.model.nodes.length}`;
    els.progressFill.style.width = "0%";
    els.runVerdict.textContent = "✕ 单轮工作区超过总上限";
    els.runVerdict.className = "verdict fail";
    renderTimeline([], state.inspect.model.nodes.length, 0, "pending");
    renderFailure(data, "单轮申请超过工作区总上限（不是暂时占用，调小工作区或调大服务端上限后再试）");
    refreshPoolStats();
    return;
  }

  const total = data.total_ops ?? state.inspect.model.nodes.length;
  const executed = data.executed_ops ?? 0;
  const requestError = out.httpStatus === 400;
  els.execCount.textContent = `已执行算子 ${executed} / ${total}`;
  els.progressFill.style.width = (total ? Math.round((executed / total) * 100) : 100) + "%";

  if (data.ok) {
    els.runVerdict.textContent = "✓ 布局可用，运行成功";
    els.runVerdict.className = "verdict ok";
    renderTimeline(data.steps || [], total, total, "ok");
    renderSuccess(data);
  } else {
    els.runVerdict.textContent = requestError ? "✕ 请求参数有误" : "✕ 布局核对未通过";
    els.runVerdict.className = "verdict fail";
    renderTimeline(data.steps || [], total, executed, requestError ? "pending" : "fail", data.error);
    renderFailure(data);
    if (!requestError) highlightConflictRows(data.error);
  }
  refreshPoolStats();
}

function renderBufferBadge(data) {
  const b = data.buffer;
  if (!b) return "";
  if (b.reused) {
    const larger = b.borrowed_larger
      ? `（缓冲实际容量 ${b.capacity_bytes} B 大于本轮申请 ${b.requested_bytes} B，越界仍按 ${b.requested_bytes} B 裁决）`
      : "";
    return `<div class="reuse-badge reused">♻ 本轮复用空闲工作区缓冲
      <code>#${b.reused_lease_id ?? b.lease_id}</code>（申请 ${b.requested_bytes} B / 实际 ${b.capacity_bytes} B）${escapeHtml(larger)}</div>`;
  }
  return `<div class="reuse-badge fresh">🆕 本轮新分配工作区缓冲
    <code>#${b.lease_id}</code>（${b.capacity_bytes} B），结束后回收到缓冲池供后续试跑复用</div>`;
}

function renderPoolExhausted(data) {
  const e = data.error || {};
  const d = e.details || {};
  const chips = [];
  chips.push(`<span class="error-chip error-code-chip">${escapeHtml(e.code || "WORKSPACE_TEMP_FULL")}</span>`);
  if (d.requested_bytes != null) chips.push(`<span class="error-chip">本轮申请 <b>${d.requested_bytes}</b> B</span>`);
  if (d.pool_capacity_bytes != null) chips.push(`<span class="error-chip">池总上限 <b>${d.pool_capacity_bytes}</b> B</span>`);
  if (d.currently_used_bytes != null) chips.push(`<span class="error-chip">当前已记账 <b>${d.currently_used_bytes}</b> B</span>`);
  if (d.in_use_buffers != null) chips.push(`<span class="error-chip">在用 <b>${d.in_use_buffers}</b> 块 / 空闲 <b>${d.idle_buffers ?? 0}</b> 块</span>`);
  els.resultPanel.innerHTML = `
    <div class="result-banner fail pool-exhausted">
      <div class="result-title">⏳ 工作区缓冲池暂时被其它试跑占满（HTTP 503）</div>
      <p class="result-msg">${escapeHtml(e.message || "容量暂时不足。")}</p>
      <p class="result-msg muted small">这不是“单轮超过上限”：本轮申请 ${escapeHtml(String(d.requested_bytes ?? "?"))} B
        没有超过池总上限 ${escapeHtml(String(d.pool_capacity_bytes ?? "?"))} B，等其它试跑归还缓冲后重试即可。</p>
      <div class="error-meta">${chips.join("")}</div>
    </div>`;
}

function renderTimeline(steps, total, executed, mode, error) {
  const nodes = state.inspect?.model?.nodes || [];
  const stepByIndex = new Map((steps || []).map((s) => [s.index, s]));
  const failIndex = mode === "fail" && error?.operator ? findNodeIndexByLabel(error.operator) : -1;

  els.stepTimeline.innerHTML = nodes.map((n) => {
    const done = stepByIndex.has(n.index);
    let cls = "pending", tick = String(n.index);
    if (done) { cls = "done"; tick = "✓"; }
    if (mode === "fail" && n.index === (failIndex >= 0 ? failIndex : executed)) { cls = "failed"; tick = "✕"; }
    const rec = stepByIndex.get(n.index);
    const note = rec?.inplace ? '<span class="tl-note">⇄ Relu 同段原地覆盖（最后一次读取）</span>' : "";
    return `<li class="timeline-item ${cls}">
      <span class="tick">${tick}</span>
      ${opBadge(n.op)}
      <span class="tl-op">${escapeHtml(n.label)}</span>
      <span class="muted small">${escapeHtml(n.inputs.join(", "))} → ${escapeHtml(n.outputs.join(", "))}</span>
      ${note}
    </li>`;
  }).join("");
}

function findNodeIndexByLabel(label) {
  const nodes = state.inspect?.model?.nodes || [];
  const m = /^#(\d+)\s/.exec(label || "");
  if (m) return Number(m[1]);
  return nodes.findIndex((n) => n.label === label);
}

function renderSuccess(data) {
  clearConflictRows();
  const out = data.output;
  const valuesHtml = renderValues(out.values, out.shape);
  const inplace = data.inplace_writes || [];
  els.resultPanel.innerHTML = `
    <div class="result-banner ok">
      <div class="result-title">✓ 布局核对通过：所有算子已按顺序在填写的工作区中由 NumPy 实际执行</div>
      ${renderBufferBadge(data)}
      <p class="result-msg">共执行 <b>${data.executed_ops}</b> 个算子；工作区大小 ${data.workspace_bytes} 字节；
        模型输出张量 <code>${escapeHtml(out.name)}</code> 形状 ${escapeHtml(shapeText(out.shape))}。
        ${inplace.length ? `其中 <b>${inplace.length}</b> 次 Relu 满足“最后一次读取”并安全原地覆盖整段。` : "本次布局未使用原地覆盖。"}
      </p>
      <div class="error-meta">
        <span class="error-chip error-code-chip">OK</span>
        <span class="error-chip">已执行算子 <b>${data.executed_ops}/${data.total_ops}</b></span>
      </div>
    </div>
    <div class="output-panel">
      <div class="output-head">模型输出 <code>${escapeHtml(out.name)}</code>
        <span class="muted" style="color:#166534">shape=${escapeHtml(shapeText(out.shape))} · float32</span>
      </div>
      <div class="output-body">${valuesHtml}</div>
    </div>
    ${renderWarnings(data.warnings)}
    ${renderLayoutResult(data.layout)}
  `;
}

function renderFailure(data, bannerNote) {
  const e = data.error || {};
  const chips = [];
  chips.push(`<span class="error-chip error-code-chip">${escapeHtml(e.code || "ERROR")}</span>`);
  if (e.tensor) chips.push(`<span class="error-chip">张量：<b>${escapeHtml(e.tensor)}</b></span>`);
  if (e.operator) chips.push(`<span class="error-chip">算子：<b>${escapeHtml(e.operator)}</b></span>`);
  chips.push(`<span class="error-chip">已执行算子 <b>${data.executed_ops ?? 0}/${data.total_ops ?? 0}</b></span>`);
  let detailHtml = "";
  if (e.details && Object.keys(e.details).length) {
    detailHtml = `<pre class="value-pre" style="margin-top:12px">${escapeHtml(JSON.stringify(e.details, null, 2))}</pre>`;
  }
  const issuesHtml = (data.issues && data.issues.length)
    ? `<div class="warn-box" style="background:var(--err-soft);border-color:#f0b8b8;color:#7f1d1d">
         <b>模型策略问题：</b>
         <ul>${data.issues.map((i) => `<li><code>${escapeHtml(i.code)}</code> ${escapeHtml(i.message)}</li>`).join("")}</ul>
       </div>` : "";
  const noteHtml = bannerNote ? `<p class="result-msg muted small">${escapeHtml(bannerNote)}</p>` : "";
  els.resultPanel.innerHTML = `
    <div class="result-banner fail">
      <div class="result-title">✕ 布局不可用：检查在第 ${(data.executed_ops ?? 0) + 1} 个算子附近中止</div>
      ${renderBufferBadge(data)}
      <p class="result-msg">${escapeHtml(e.message || "未知布局错误")}</p>
      ${noteHtml}
      <div class="error-meta">${chips.join("")}</div>
      ${detailHtml}
    </div>
    ${issuesHtml}
    ${renderWarnings(data.warnings)}
    ${data.layout ? renderLayoutResult(data.layout) : ""}
  `;
}

function renderWarnings(warnings) {
  if (!warnings || !warnings.length) return "";
  return `<div class="warn-box"><b>提示：</b><ul>${warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul></div>`;
}

function renderLayoutResult(layout) {
  if (!layout || !layout.length) return "";
  const rows = layout.map((t) => `
    <tr>
      <td class="name-cell">${escapeHtml(t.name)}</td>
      <td><span class="role-pill role-${t.role}">${roleLabel(t.role)}</span></td>
      <td class="mono">${escapeHtml(shapeText(t.shape))}</td>
      <td class="mono">${t.bytes == null ? "?" : t.bytes + " B"}</td>
      <td class="mono">${t.offset == null ? "未放置（宿主数组）" : t.offset}</td>
      <td class="mono">${t.end == null ? "—" : t.end}</td>
    </tr>`).join("");
  return `<div class="layout-result">
    <h3>本次实际布局区间</h3>
    <div class="table-wrap"><table class="tensor-table">
      <thead><tr><th>张量名</th><th>角色</th><th>形状</th><th>字节数</th><th>起始偏移</th><th>结束（不含）</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
  </div>`;
}

function highlightConflictRows(error) {
  clearConflictRows();
  if (!error?.tensor) return;
  const names = String(error.tensor).split(/\s*\/\s*|、|，|,/).map((s) => s.trim()).filter(Boolean);
  document.querySelectorAll("#tensorRows tr").forEach((tr) => {
    if (names.includes(tr.dataset.tensor)) tr.classList.add("row-conflict");
  });
}
function clearConflictRows() {
  document.querySelectorAll("#tensorRows tr.row-conflict").forEach((tr) => tr.classList.remove("row-conflict"));
}

// ---------------------------------------------------------------------------
// 数值渲染
// ---------------------------------------------------------------------------
function formatNum(x) {
  if (Number.isInteger(x)) return String(x);
  const s = Number(x).toPrecision(7);
  return s.replace(/\.?0+$/, "");
}

function renderValues(values, shape) {
  const dims = shape || inferDims(values);
  if (dims.length <= 1) {
    const flat = Array.isArray(values) ? values.flat(Infinity) : [values];
    return `<div class="value-grid">${flat.map((v, i) =>
      `<div class="value-cell"><span class="idx">[${i}]</span>${escapeHtml(formatNum(v))}</div>`).join("")}</div>`;
  }
  if (dims.length === 2) {
    const rows = values.map((row) => `<tr>${row.map((v) => `<td>${escapeHtml(formatNum(v))}</td>`).join("")}</tr>`).join("");
    return `<table class="value-table">${rows}</table>`;
  }
  return `<pre class="value-pre">${escapeHtml(JSON.stringify(values, null, 2))}</pre>`;
}

function inferDims(values) {
  const dims = [];
  let cur = values;
  while (Array.isArray(cur)) { dims.push(cur.length); cur = cur[0]; }
  return dims;
}
