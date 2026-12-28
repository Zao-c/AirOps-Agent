const routes = {
  standard: ["常规", "good"],
  robust: ["高缺失鲁棒", "fair"],
  sensor_cleaned: ["故障清洗", "moderate"],
};

const classifications = {
  none: "未归因",
  external_event: "外部事件候选",
  sensor_fault: "观测异常候选",
  drift: "持续漂移候选",
};

const scenarioTones = {
  standard: "good",
  "high-missing": "fair",
  "external-event": "light",
  "sensor-fault": "moderate",
  "out-of-scope": "heavy",
};

const warningTones = { 黄色: "fair", 橙色: "light", 红色: "moderate", 未达到: "good" };
const colors = { history: "#e0ecff", baseline: "#55dce9", corrected: "#fbbf77", limit: "#fb717a" };
const mono = '"JetBrains Mono", Consolas, monospace';
const find = id => document.getElementById(id);
const chart = echarts.init(find("chart"));
const scenarioList = find("scenarios");
const form = find("query-form");
const traceForm = find("trace-form");
let activeRequest = null;
let currentResult = null;
let cityRanges = {};
let initialized = false;
const REQUEST_TIMEOUT_MS = 180000;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function setText(id, value, tone = "") {
  const node = find(id);
  node.textContent = value;
  node.dataset.tone = tone;
}

function formatTime(timestamp, short = false) {
  return timestamp ? timestamp.slice(short ? 5 : 0, 16).replace("T", " ") : "—";
}

function appendReadings(node, text) {
  const reading = /(\b(?:MAE|PM2\.5)\b|\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\d+(?:\.\d+)?(?:\s*µg\/m³|%|\s*ms)|\d+\.\d+)/g;
  text.split(reading).forEach((part, index) => {
    node.append(index % 2 ? element("span", part, "mono") : document.createTextNode(part));
  });
}

async function request(path, options) {
  const response = await fetch(path, options);
  let payload;
  try {
    payload = await response.json();
  } catch (error) {
    throw new Error(`服务返回异常响应（HTTP ${response.status}），请重试。`);
  }
  if (!response.ok) {
    throw new Error(typeof payload?.detail === "string" ? payload.detail :
      response.status === 422 ? "请检查研判参数后重试。" : `请求失败（HTTP ${response.status}），请重试。`);
  }
  return payload;
}

function updateSituation(result) {
  const ok = result.status === "ok";
  const forecast = ok ? (result.corrected || result.prediction) : null;
  const last = ok ? result.history.values.findLastIndex(value => value != null) : -1;
  const latestTime = result.history?.timestamps[last];
  const flagged = result.health?.faulty_timestamps?.includes(latestTime);
  const peak = forecast ? Math.max(...forecast.values) : null;
  const [route, tone] = routes[result.route] || ["—", ""];
  const warning = result.policies?.warning_level;
  const screening = result.policies?.pm25_iaqi_screening || [];

  setText("city", result.city || "—");
  setText("issued", ok ? `起报 ${formatTime(result.timestamp)}` : "—");
  setText("observed", last >= 0 ? result.history.values[last].toFixed(1) : "—", flagged ? "moderate" : "");
  setText("observed-time", last >= 0 ? `${formatTime(latestTime)}${flagged ? " · 故障" : ""}` : "—");
  setText("peak-label", `${result.hours || 48}h 预测峰值`);
  setText("peak", peak?.toFixed(1) ?? "—");
  setText("peak-time", forecast ? formatTime(forecast.timestamps[forecast.values.indexOf(peak)]) : "—");
  setText("route", route, tone);
  find("missing").replaceChildren(...(ok ? [
    "近窗缺失率 ", element("span", `${(result.health.missing_rate * 100).toFixed(1)}%`, "mono"),
  ] : ["—"]));
  setText("warning", warning ? (warning === "未达到" ? warning : `${warning}预警`)
    : ok ? "待分级" : "—", warningTones[warning]);
  const index = screening.length ? Math.max(...screening) : null;
  const level = [50, 100, 150, 200, 300, Infinity].findIndex(limit => index <= limit);
  find("screening").replaceChildren(...(index == null ? ["—"] : [
    "PM2.5 单项筛查 ", element("span", `IAQI ${index}`, `mono screening-index level-${level}`),
  ]));
}

function updateChart(result) {
  const history = result?.history;
  const baseline = result?.prediction;
  const corrected = result?.corrected;
  const faults = new Set(result?.health?.faulty_timestamps);
  const times = [...(history?.timestamps || []), ...(baseline?.timestamps || [])];
  const series = [];
  const faultValues = new Map();

  if (baseline) {
    const padding = history.timestamps.map(() => null);
    const measurements = history.values.map((value, index) => faults.has(history.timestamps[index]) ? null : value);
    const bounds = corrected || baseline;
    const spread = bounds.upper.map((upper, index) => upper - bounds.lower[index]);
    const largest = Math.max(result.threshold, ...measurements, ...bounds.upper, ...baseline.values);
    const cap = Math.ceil(largest / 25) * 25;
    const faultPoints = [];
    history.values.forEach((value, index) => {
      if (!faults.has(history.timestamps[index]) || value == null) return;
      faultValues.set(index, value);
      faultPoints.push([index, Math.min(value, cap)]);
    });

    const band = (name, values) => ({
      name, type: "line", data: [...padding, ...values], stack: "prediction-range",
      silent: true, symbol: "none", lineStyle: { opacity: 0 }, z: 1,
    });
    const line = (name, values, color, width, type = "solid", z = 3) => ({
      name, type: "line", data: values, symbol: "none", connectNulls: false, z,
      lineStyle: { color, width, type }, itemStyle: { color },
    });
    series.push(
      band("区间下界", bounds.lower),
      { ...band("区间宽度", spread), areaStyle: { color: corrected ? "#fbbf77" : colors.baseline, opacity: .16 } },
      line("历史实测", measurements, colors.history, 1.8),
    );
    const limit = line("二级日均参考", times.map(() => result.threshold), colors.limit, 1.5, "dashed", 2);
    series.push({
      ...limit, silent: true,
      lineStyle: { ...limit.lineStyle, shadowBlur: 8, shadowColor: "#ef4444" },
    });
    series.push({
      ...line("基线预测", [...padding, ...baseline.values], colors.baseline, 2, corrected ? "dashed" : "solid"),
      markArea: {
        silent: true, itemStyle: { color: "rgba(87,165,207,.06)" },
        label: { show: false },
        data: [[{ xAxis: padding.length }, { xAxis: times.length - 1 }]],
      },
    });
    if (corrected) {
      series.push(line("校准预测", [...padding, ...corrected.values], colors.corrected, 2.5, "solid", 4));
    }
    if (faultPoints.length) {
      series.push({
        name: "故障观测", type: "scatter", data: faultPoints, symbol: "circle", symbolSize: 15, z: 6,
        itemStyle: { color: "#341d2b", borderColor: colors.limit, borderWidth: 2.5, opacity: 1 },
        label: { show: true, color: "#ffaab0", position: "top", fontFamily: mono, fontSize: 11,
          formatter: ({ value: [index, plotted] }) => {
            const value = faultValues.get(index);
            return `${value.toFixed(1)}${value > plotted ? " ↑" : ""}`;
          } },
      });
    }
  }

  const hasClippedFault = series.some(item => item.type === "scatter"
    && item.data.some(([index, value]) => faultValues.get(index) > value));
  find("chart-legend").hidden = !baseline;
  find("corrected-key").hidden = !corrected;
  find("fault-key").hidden = !faultValues.size;
  const note = find("chart-note");
  note.replaceChildren();
  appendReadings(note, "红虚线为 GB 3095—2012 二级日均限值 75 µg/m³，小时曲线用于趋势对照。"
    + (hasClippedFault ? " 超出图示范围的故障点以 ↑ 标示，旁注为原始读数。" : ""));

  const axisLabel = { color: "#9aacc3", fontFamily: mono, fontSize: 11 };
  chart.setOption({
    animation: false,
    textStyle: { fontFamily: '"Microsoft YaHei", sans-serif' },
    grid: { top: 35, left: 52, right: 22, bottom: 55 },
    xAxis: {
      type: "category", data: times, boundaryGap: false,
      axisLabel: { ...axisLabel, formatter: value => formatTime(value, true), hideOverlap: true, alignMinLabel: "left", alignMaxLabel: "right" },
      axisLine: { lineStyle: { color: "#34465e" } }, axisTick: { show: false },
    },
    yAxis: {
      type: "value", min: 0, name: baseline ? "µg/m³" : "", nameGap: 13,
      nameTextStyle: axisLabel, axisLabel, splitLine: { lineStyle: { color: "#25344a", type: "dashed" } },
    },
    tooltip: {
      trigger: "axis", renderMode: "richText", confine: true, backgroundColor: "#111c2d",
      borderColor: "#415674", textStyle: { color: "#e0ecff", fontFamily: mono },
      axisPointer: { lineStyle: { color: "#7692a9", type: "dashed" } },
      formatter: points => {
        const index = points[0]?.dataIndex ?? -1;
        const names = ["历史实测", "基线预测", "校准预测"];
        const rows = points.filter(point => names.includes(point.seriesName) && point.value != null)
          .map(point => `${point.seriesName}  ${point.value.toFixed(1)} µg/m³`);
        const fault = faultValues.get(index);
        if (fault != null) rows.push(`故障观测  ${fault.toFixed(1)} µg/m³`);
        if (baseline && index >= history.timestamps.length) {
          const offset = index - history.timestamps.length;
          const { lower, upper } = corrected || baseline;
          rows.push(`预测区间  ${lower[offset].toFixed(1)}–${upper[offset].toFixed(1)} µg/m³`);
        }
        return rows.length ? [formatTime(times[index]), ...rows].join("\n") : "";
      },
    },
    dataZoom: baseline ? [
      { type: "inside", zoomOnMouseWheel: "ctrl", moveOnMouseWheel: false },
      { type: "slider", left: 52, right: 22, bottom: 12, height: 17, brushSelect: false,
        borderColor: "#334760", backgroundColor: "#0b1424", fillerColor: "rgba(74,152,181,.25)",
        handleStyle: { color: "#6cb3c5", borderColor: "#284a65" }, textStyle: axisLabel },
    ] : [],
    graphic: baseline ? [] : [{
      type: "text", left: "center", top: "middle", style: { text: "暂无预测曲线", fill: "#9aacc3", fontSize: 13 },
    }],
    series,
  }, { notMerge: true });
}

function safeSource(value) {
  try {
    const url = new URL(value);
    return ["https:", "http:"].includes(url.protocol) ? url.href : null;
  } catch {
    return null;
  }
}

function appendMarkup(node, text, sources) {
  const tokens = text.split(/(\*\*[^*]+\*\*|\[(?:GB3095|HJ633|河南预案)-§[^\]]+\])/g);
  for (const token of tokens) {
    if (token.startsWith("**")) {
      const strong = element("strong");
      appendReadings(strong, token.slice(2, -2));
      node.append(strong);
    } else if (token.startsWith("[") && token.includes("§")) {
      const source = sources.get(token);
      const href = safeSource(source?.source);
      const citation = element(href ? "a" : "span", token.slice(1, -1), "citation");
      const ranks = source?.retrieval;
      const labels = [source?.title || token, source?.match_type === "required" ? "业务必需条款" : "相关检索",
        ranks?.faiss_rank ? "FAISS #" + ranks.faiss_rank : "", ranks?.bm25_rank ? "BM25 #" + ranks.bm25_rank : "",
        source?.source_file ? source.source_file + ":" + source.source_line : ""].filter(Boolean);
      citation.title = labels.join(" · ");
      if (href) {
        citation.href = href;
        citation.target = "_blank";
        citation.rel = "noopener noreferrer";
      }
      node.append(citation);
    } else {
      appendReadings(node, token);
    }
  }
}

function updateBriefing(result, sources) {
  const container = find("briefing");
  container.replaceChildren();
  let section = container;
  let list = null;
  for (const line of result.briefing.split("\n")) {
    if (line.startsWith("- ")) {
      if (!list) {
        list = element("ul");
        section.append(list);
      }
      const item = element("li");
      appendMarkup(item, line.slice(2), sources);
      list.append(item);
    } else {
      list = null;
      if (line === "### 预案与法规依据" || line === "### Agent 补充法规证据") {
        section = element("details", undefined, "policy-detail");
        section.append(element("summary", line.slice(4)));
        container.append(section);
      } else if (line) {
        const heading = line.startsWith("#");
        if (heading) section = container;
        const block = element(heading ? "h3" : "p");
        appendMarkup(block, line.replace(/^#+\s*/, ""), sources);
        section.append(block);
      }
    }
  }
}

function updateTrace(result) {
  const timeline = find("timeline");
  setText("time-total", `${result.duration_ms.toFixed(0)} ms · ${result.tokens} token`);
  const summary = find("trace-summary");
  summary.hidden = false;
  const totalTools = result.trace.reduce((total, node) => total + node.tools.length, 0);
  summary.replaceChildren(element("span", result.trace.length + " 个已记录节点"),
    element("span", totalTools + " 次实际工具执行"),
    element("span", result.agent_evidence ? "Function Calling" : "确定性工作流"));
  timeline.replaceChildren();
  find("trace-empty").hidden = result.trace.length > 0;
  const onlyTools = find("tools-only");
  onlyTools.checked = false;
  onlyTools.disabled = totalTools === 0;
  onlyTools.onchange = () => {
    Array.from(timeline.children).forEach((step,index) => {
      step.hidden = onlyTools.checked && !result.trace[index].tools.length;
    });
  };
  const maxDuration = Math.max(1, ...result.trace.map(node => node.duration_ms));
  for (const node of result.trace) {
    const step = element("li");
    const card = element("article", undefined, "step-card");
    card.style.setProperty("--elapsed", (100 * node.duration_ms / maxDuration) + "%");
    const head = element("div", undefined, "step-head");
    const detail = node.detail;
    if (detail.decision) step.dataset.tone = "fair";
    head.append(element("h3", node.label), element("span", `${node.duration_ms.toFixed(1)} ms`, "mono duration"));
    card.append(head);

    const context = [
      detail.city,
      routes[detail.route]?.[0],
      detail.model ? detail.model.family + " · " + detail.model.version.slice(0, 8) : "",
      classifications[detail.classification],
      reviewLabels[detail.review?.decision],
      node.node === "synthesize" ? (detail.warning_level || (detail.covered ? "预案已匹配" : "预案未覆盖")) : "",
      node.node === "agent_evidence" ? ["模型 " + detail.model_turns + " 轮", "工具请求 " + detail.requested_calls + " 次", detail.status].join(" · ") : "",
      detail.decision === "refused" ? "超出覆盖" : detail.decision === "clarify" ? "需要澄清" : "",
    ].filter(Boolean);
    if (context.length || detail.timestamp) {
      const tags = element("div", undefined, "step-context");
      tags.append(...context.map(label => element("span", label, "tag")));
      if (detail.timestamp) tags.append(element("time", formatTime(detail.timestamp), "tag mono"));
      card.append(tags);
    }
    const calls = detail.calls || [];
    if (node.node === "agent_evidence" && calls.length) {
      const list = element("ul", undefined, "call-list");
      for (const call of calls) {
        const labels = { executed: "已执行", reused: "复用证据", rejected: "拒绝" };
        list.append(element("li", [call.name || "调用批次", labels[call.status] || call.status, call.reason].filter(Boolean).join(" · ")));
      }
      card.append(list);
    }
    if (detail.reason) {
      const reason = element("p", undefined, "step-reason");
      appendReadings(reason, Array.isArray(detail.reason) ? detail.reason.join(" · ") : detail.reason);
      card.append(reason);
    }

    const raw = element("details");
    const toolCount = node.tools.length ? ` · ${node.tools.length} 项工具` : "";
    raw.append(element("summary", `原始数据${toolCount}`));
    raw.addEventListener("toggle", () => {
      if (!raw.open || raw.children.length > 1) return;
      raw.append(element("pre", JSON.stringify({ ...detail, tokens: node.tokens }, null, 2)));
      for (const call of node.tools) {
        const tool = element("details", undefined, "tool");
        tool.append(
          element("summary", call.name, "mono"),
          element("pre", JSON.stringify({ 输入: call.arguments, 输出: call.result, 耗时毫秒: call.duration_ms }, null, 2))
        );
        raw.append(tool);
      }
    });
    card.append(raw);
    step.append(card);
    timeline.append(step);
  }
}

const reviewLabels = {
  retain_baseline: "保留基线", retain_cleaned_forecast: "采用清洗后预测",
  apply_guarded_calibration: "采用验证后校准", apply_legacy_calibration: "旧版校准实验",
  apply_legacy_event_adjustment: "旧版事件调整实验",
};
const reviewReasons = {
  residual_gate_not_triggered: "残差处于常规范围", health_gate_priority: "观测体检优先",
  retrospective_event_candidate: "事后事件目录仅作候选解释", insufficient_diagnostic_evidence: "诊断证据待补充",
  validated_leads: "历史校准验证通过", lead_evidence_verified: "历史版本复核通过",
  explicit_experimental_mode: "显式实验策略",
  legacy_validation_gate_passed: "旧版历史验证门槛通过",
};

function evidenceSection(title, values) {
  const section = element("section", undefined, "evidence-section");
  section.append(element("h3", title));
  const list = element("dl", undefined, "evidence-grid");
  for (const [key, value] of values) {
    list.append(element("dt", key), element("dd", String(value ?? "—")));
  }
  section.append(list);
  return section;
}

function updateEvidence(result, sources) {
  const container = find("evidence");
  container.replaceChildren();
  find("evidence-count").textContent = "";
  if (result.status !== "ok") {
    container.append(element("p", "任务在范围校验阶段结束；可按提示修改请求。", "hint"));
    return;
  }
  const model = result.forecast_model;
  if (model) {
    container.append(evidenceSection("预测模型", [
      ["调度槽位", model.key], ["模型家族", model.family], ["版本", model.version.slice(0, 12)],
      ["回放边界", formatTime(model.available_from)], ["区间水平", (100 * model.interval_level).toFixed(0) + "%（经验区间）"],
    ]));
  }
  const reflection = result.reflection;
  const review = reflection.review;
  container.append(evidenceSection("诊断与校准依据", [
    ["诊断", classifications[reflection.classification] || reflection.classification],
    ["决策", reviewLabels[review?.decision] || review?.decision || "历史记录"],
    ["理由", reviewReasons[review?.reason] || review?.reason || reflection.reason],
    ["校准验证通过提前量", review?.accepted_leads?.length ?? "—"],
    ["24h 提前量残差中位数", reflection.median_residual == null ? "—" : reflection.median_residual + " µg/m³"],
  ]));
  const transport = result.agent_evidence?.transport || reflection.transport;
  if (transport) {
    const section = evidenceSection("输送线索", [["加权浓度梯度", transport.weighted_gradient ?? "—"],
      ["同期风向", transport.wind_direction == null ? "—" : transport.wind_direction + "°"],
      ["依据", transport.basis]]);
    const list = element("ul", undefined, "call-list");
    for (const peer of transport.upstream || []) {
      list.append(element("li", peer.city + " · " + peer.distance_km + " km · " + peer.pm25 + " µg/m³"));
    }
    section.append(list);
    container.append(section);
  }
  find("evidence-count").textContent = sources.size + " 条法规证据";
  const section = element("section", undefined, "evidence-section");
  section.append(element("h3", "法规与检索证据"));
  if (sources.size) {
    const input = element("input");
    input.type = "search";
    input.placeholder = "搜索条款编号、标题或正文";
    input.setAttribute("aria-label", "搜索法规证据");
    const status = element("p", "", "hint");
    status.setAttribute("role","status");
    input.oninput = () => {
      const term = input.value.trim().toLowerCase();
      let count = 0;
      for (const card of section.querySelectorAll(".evidence-card")) {
        card.hidden = !card.textContent.toLowerCase().includes(term);
        if (!card.hidden) count++;
      }
      status.textContent = !term ? "" : count ? "匹配 " + count + " 条" : "本次证据中无匹配条款，请更换关键词。";
    };
    section.append(input,status);
  }
  for (const item of sources.values()) {
    const card = element("details", undefined, "evidence-card");
    const meta = item.retrieval || {};
    card.append(element("summary", item.clause + " " + item.title));
    const tags = [item.match_type === "required" ? "业务必需" : item.match_type === "exact_reference" ? "精确编号" : "相关检索",
      meta.faiss_rank ? "FAISS #" + meta.faiss_rank : "", meta.bm25_rank ? "BM25 #" + meta.bm25_rank : "",
      meta.rank ? "融合 #" + meta.rank : ""].filter(Boolean);
    card.append(element("p", tags.join(" · "), "hint"),
      element("pre", item.summary || item.text || item.excerpt || "", "evidence-text"));
    if (item.source_file) card.append(element("p", item.source_file + ":" + item.source_line, "mono hint"));
    const href = safeSource(item.source);
    if (href) {
      const link = element("a", "查看条款来源", "source-link");
      link.href = href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      card.append(link);
    }
    section.append(card);
  }
  if (!sources.size) section.append(element("p", "当前检索覆盖待补充。", "hint"));
  container.append(section);
}

function updateForecastData(result) {
  const holder = find("forecast-table");
  holder.replaceChildren();
  find("forecast-data").hidden = result.status !== "ok";
  if (result.status !== "ok") return;
  const table = element("table");
  const header = element("thead"), row = element("tr");
  const labels = ["北京时间", "基线", ...(result.corrected ? ["校准"] : []), "下界", "上界"];
  for (const label of labels) row.append(element("th", label));
  header.append(row);
  table.append(header);
  const body = element("tbody"), bounds = result.corrected || result.prediction;
  result.prediction.timestamps.forEach((stamp, i) => {
    const tr = element("tr");
    const values = [formatTime(stamp), result.prediction.values[i].toFixed(1),
      ...(result.corrected ? [result.corrected.values[i].toFixed(1)] : []),
      bounds.lower[i].toFixed(1), bounds.upper[i].toFixed(1)];
    for (const value of values) tr.append(element("td", value));
    body.append(tr);
  });
  table.append(body);
  holder.append(table);
}

// Keep only trace locators in memory. Restoring always goes back to the server.
const recent = new Map();
function rememberTrace(result, scenarioName) {
  const id = result.trace_id;
  if (!id) return;
  const label = recent.get(id) || [scenarioName || "自选研判", result.city,
    formatTime(result.timestamp, true), id.slice(0,8)].filter(Boolean).join(" · ");
  recent.delete(id);
  recent.set(id, label);
  if (recent.size > 6) recent.delete(recent.keys().next().value);
  find("recent").hidden = false;
  find("recent-list").replaceChildren();
  for (const [key,label] of [...recent].reverse()) {
    const button = element("button", label);
    button.type = "button";
    button.title = key;
    button.setAttribute("aria-current", String(key === id));
    button.onclick = () => {
      if (activeRequest) return;
      find("trace-id").value = key;
      traceForm.requestSubmit();
    };
    find("recent-list").append(button);
  }
}

function render(result, scenarioName) {
  document.querySelector(".situation").hidden=false;
  find("intro").hidden=true;
  document.body.classList.add("has-result");
  const ok = result.status === "ok";
  find("data-mode").textContent = result.data_mode === "synthetic" ? "合成数据演示 · 非真实观测" : "2024 年历史回放";
  find("forecast-title").replaceChildren(...(ok ? [result.city + " · "] : []),
    element("span", "PM2.5", "mono"), "浓度趋势");
  find("forecast-subtitle").replaceChildren("逐小时观测", ...(ok ? [
    " / ", element("span", result.hours + "h", "mono"), " 预测",
  ] : ["与预测"]));
  setText("status", ok ? "研判完成" : result.status === "refused" ? "超出覆盖" : "需要澄清", ok ? "good" : "fair");
  updateSituation(result);
  updateChart(result);
  const sources = new Map([...(result.policies?.matches || []),
    ...(result.policies?.supplemental_matches || [])].map(item => [item.clause, item]));
  updateBriefing(result, sources);
  updateTrace(result);
  updateEvidence(result, sources);
  updateForecastData(result);
  currentResult = result;
  rememberTrace(result, scenarioName);
  find("export-result").disabled = false;
  find("result-identity").hidden = false;
  setText("result-identity", "Trace · " + result.trace_id);
  find("trace-id").value = result.trace_id;
}

function setBusy(busy) {
  for (const item of find("recent-list").children) item.disabled = busy;
  find("quick-start").disabled = busy || !scenarioList.firstElementChild;
  if(initialized && scenarioList.firstElementChild) {
    find("quick-start").textContent = busy ? "正在研判…" : "运行"+scenarioList.querySelector("strong").textContent+" →";
  }
  for (const button of [...scenarioList.querySelectorAll("button"), form.querySelector("[type=submit]"), traceForm.querySelector("button")]) {
    button.disabled = busy || !initialized;
  }
  find("cancel-run").hidden = !busy;
  find("export-result").disabled = busy || !currentResult;
  find("query-form").setAttribute("aria-busy", String(busy));
}

function labelPrevious(message, tone = "fair") {
  setText("status", currentResult ? "上次结果" : "等待运行", tone);
  setText("request-note", message + (currentResult ? " 页面保留上次完成的结果。" : ""));
}

function cancelRequest(message) {
  if (!activeRequest) return;
  const session = activeRequest;
  activeRequest = null;
  clearTimeout(session.timer);
  session.controller.abort();
  setBusy(false);
  labelPrevious(message);
}

async function run(path, body, button, method = "POST") {
  if (activeRequest || !initialized) return;
  const session = { controller: new AbortController(), timer: null };
  activeRequest = session;
  setBusy(true);
  setText("status", currentResult ? "等待新结果 · 上次结果" : "等待响应", "fair");
  setText("request-note", "等待服务响应；完成后展示实际执行轨迹。停止等待仅取消浏览器请求。");
  session.timer = setTimeout(() => {
    if (activeRequest === session) cancelRequest("等待超时，可重新发起研判。");
  }, REQUEST_TIMEOUT_MS);
  try {
    const result = await request(path, {
      method, signal: session.controller.signal,
      ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    });
    if (activeRequest !== session) return;
    render(result, method === "GET" ? "历史研判" : button?.querySelector("strong")?.textContent);
    if (method === "GET") find("report").scrollIntoView({block:"start"});
    else if (matchMedia("(max-width: 720px)").matches) document.querySelector(".situation").scrollIntoView({block:"start"});
    scenarioList.querySelectorAll(".scenario").forEach(item => {
      item.setAttribute("aria-pressed", String(item === button));
    });
    setText("request-note", method === "GET" ? "已恢复所选历史轨迹。" : "本次研判已返回，可查看证据及执行轨迹。");
  } catch (error) {
    if (activeRequest === session) labelPrevious(error.message || "连接异常，请重试。", "moderate");
  } finally {
    clearTimeout(session.timer);
    if (activeRequest === session) {
      activeRequest = null;
      setBusy(false);
    }
  }
}

function updateCityRange() {
  const range = cityRanges[find("target-city").value];
  const time = find("target-time");
  time.min = range?.min?.slice(0, 16) || "";
  time.max = range?.max?.slice(0, 16) || "";
  find("city-range").textContent = range ? formatTime(range.min) + " 至 " + formatTime(range.max) : "起报范围随目标城市确定。";
}

async function initialize() {
  setBusy(false);
  try {
    const signal = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
    const [scenarios, health] = await Promise.all([request("/api/scenarios", { signal }), request("/api/health", { signal })]);
    const synthetic = health.data_mode === "synthetic";
    find("forecast-link").hidden = synthetic;
    if (health.model_available_from) {
      find("replay-range").textContent = "最早起报：" + formatTime(health.model_available_from) + "（北京时间）";
    }
    cityRanges = health.city_ranges || {};
    for (const city of Object.keys(cityRanges)) {
      const option = element("option", city);
      option.value = city;
      find("target-city").append(option);
    }
    updateCityRange();
    find("data-mode").textContent = synthetic ? "合成数据演示 · 非真实观测" : "2024 年历史回放 / " + Object.keys(cityRanges).length + " 城";
    setText("service-status", synthetic ? "合成演示" : health.offline_mock ? "离线回放" : "在线 Agent", "good");
    for (const scenario of scenarios) {
      const button = element("button", undefined, "scenario");
      button.type = "button";
      button.dataset.scenario = scenario.id;
      button.dataset.tone = scenarioTones[scenario.id] || "";
      button.setAttribute("aria-pressed", "false");
      const description = element("span");
      appendReadings(description, scenario.description);
      button.append(element("strong", scenario.title), description);
      button.addEventListener("click", () => run("/api/scenarios/" + encodeURIComponent(scenario.id), null, button));
      scenarioList.append(button);
    }
    const first = scenarioList.querySelector(".scenario");
    find("quick-start").textContent = first ? "运行"+first.querySelector("strong").textContent+" →" : "暂无预设";
    find("quick-start").onclick = () => first?.click();
    initialized = true;
    setText("request-note", "服务就绪，选择预设或提交自由研判。");
  } catch (error) {
    labelPrevious(error.message || "初始化异常，请刷新页面。", "moderate");
    setText("service-status", "连接异常 · 可刷新重试", "moderate");
    find("quick-start").textContent = "连接异常，请刷新重试";
  } finally {
    setBusy(false);
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  const query = find("query");
  if (!query.value.trim()) {
    query.setCustomValidity("请输入研判指令。");
    query.reportValidity();
    return;
  }
  const body = { query: query.value.trim() };
  for (const [id, field] of [["target-city", "city"], ["target-time", "timestamp"], ["target-hours", "hours"], ["target-fault", "fault"]]) {
    const value = find(id).value;
    if (value) body[field] = field === "hours" ? Number(value) : value;
  }
  run("/api/analyze", body);
});
find("query").addEventListener("input", event => event.target.setCustomValidity(""));
find("target-city").addEventListener("change", updateCityRange);
find("cancel-run").addEventListener("click", () => cancelRequest("已停止等待；服务端可能仍在完成任务。"));
traceForm.addEventListener("submit", event => {
  event.preventDefault();
  const id = find("trace-id").value.trim();
  if (id) run("/api/traces/" + encodeURIComponent(id), null, null, "GET");
});
find("export-result").addEventListener("click", () => {
  if (!currentResult || activeRequest) return;
  const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = element("a");
  link.href = url;
  link.download = "airops-" + currentResult.trace_id + ".json";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
new ResizeObserver(() => chart.resize()).observe(find("chart"));
updateChart(null);
initialize();
