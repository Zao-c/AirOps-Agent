const routes = {
  standard: ["常规", "good"],
  robust: ["高缺失鲁棒", "fair"],
  sensor_cleaned: ["故障清洗", "moderate"],
};

const classifications = {
  none: "未归因",
  external_event: "突发外部事件",
  sensor_fault: "传感器故障",
  drift: "持续漂移",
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
  const flagged = result.health?.faulty_timestamps.includes(latestTime);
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
  const fullTimes = [...(history?.timestamps || []), ...(baseline?.timestamps || [])];
  const times = fullTimes.map(value => formatTime(value, true));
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
      axisLabel: { ...axisLabel, hideOverlap: true, alignMinLabel: "left", alignMaxLabel: "right" },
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
        const index = times.indexOf(points[0]?.axisValue);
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
        return rows.length ? [formatTime(fullTimes[index]), ...rows].join("\n") : "";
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

function appendMarkup(node, text, sources) {
  const tokens = text.split(/(\*\*[^*]+\*\*|\[(?:GB3095|HJ633|河南预案)-§[^\]]+\])/g);
  for (const token of tokens) {
    if (token.startsWith("**")) {
      const strong = element("strong");
      appendReadings(strong, token.slice(2, -2));
      node.append(strong);
    } else if (token.startsWith("[") && token.includes("§")) {
      const source = sources.get(token);
      const citation = element(source?.source ? "a" : "span", token.slice(1, -1), "citation");
      const ranks = source?.retrieval;
      const labels = [source?.title || token, source?.match_type === "required" ? "业务必需条款" : "相关检索",
        ranks?.faiss_rank ? "FAISS #" + ranks.faiss_rank : "", ranks?.bm25_rank ? "BM25 #" + ranks.bm25_rank : "",
        source?.source_file ? source.source_file + ":" + source.source_line : ""].filter(Boolean);
      citation.title = labels.join(" · ");
      if (source?.source) {
        citation.href = source.source;
        citation.target = "_blank";
        citation.rel = "noopener noreferrer";
      }
      node.append(citation);
    } else {
      appendReadings(node, token);
    }
  }
}

function updateBriefing(result) {
  const container = find("briefing");
  const sources = new Map([...(result.policies?.matches || []), ...(result.policies?.supplemental_matches || [])].map(match => [match.clause, match]));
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
  timeline.replaceChildren();
  find("trace-empty").hidden = result.trace.length > 0;
  for (const node of result.trace) {
    const step = element("li");
    const card = element("article", undefined, "step-card");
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
      detail.review ? ({
        retain_baseline: "保留基线", retain_cleaned_forecast: "采用清洗后预测",
        apply_guarded_calibration: "校准复核通过", apply_legacy_calibration: "旧版校准实验",
        apply_legacy_event_adjustment: "旧版事件调整实验",
      })[detail.review.decision] : "",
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

function render(result) {
  const ok = result.status === "ok";
  if (result.data_mode === "synthetic") {
    find("data-mode").textContent = "合成数据演示 · 非真实观测";
  }
  find("forecast-title").replaceChildren(...(ok ? [`${result.city} · `] : []),
    element("span", "PM2.5", "mono"), "浓度趋势");
  find("forecast-subtitle").replaceChildren("逐小时观测", ...(ok ? [
    " / ", element("span", `${result.hours}h`, "mono"), " 预测",
  ] : ["与预测"]));
  setText("status", ok ? "研判完成" : result.status === "refused" ? "超出覆盖" : "需要澄清", ok ? "good" : "fair");
  updateSituation(result);
  updateChart(result);
  updateBriefing(result);
  updateTrace(result);
}

async function run(path, body, button) {
  const buttons = [...scenarioList.querySelectorAll("button"), form.querySelector("button")];
  buttons.forEach(item => item.disabled = true);
  setText("status", "研判中", "fair");
  try {
    const result = await request(path, {
      method: "POST",
      ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    });
    render(result);
    scenarioList.querySelectorAll(".scenario").forEach(item => {
      item.setAttribute("aria-pressed", String(item === button));
    });
  } catch (error) {
    setText("status", error.message, "moderate");
  } finally {
    buttons.forEach(item => item.disabled = false);
  }
}

async function initialize() {
  const submit = form.querySelector("button");
  submit.disabled = true;
  try {
    const [scenarios, health] = await Promise.all([request("/api/scenarios"), request("/api/health")]);
    const synthetic = health.data_mode === "synthetic";
    if (health.model_available_from) {
      find("replay-range").textContent = `最早起报：${formatTime(health.model_available_from)}（北京时间）`;
    }
    find("data-mode").textContent = synthetic ? "合成数据演示 · 非真实观测" : "2024 年历史回放 / 18 城";
    setText("service-status", synthetic ? "合成演示" : health.offline_mock ? "离线回放" : "服务在线", "good");
    for (const scenario of scenarios) {
      const button = element("button", undefined, "scenario");
      button.type = "button";
      button.dataset.tone = scenarioTones[scenario.id] || "";
      button.setAttribute("aria-pressed", "false");
      const description = element("span");
      appendReadings(description, scenario.description);
      button.append(element("strong", scenario.title), description);
      button.addEventListener("click", () => run(`/api/scenarios/${scenario.id}`, null, button));
      scenarioList.append(button);
    }
    if (scenarios.length) await run(`/api/scenarios/${scenarios[0].id}`, null, scenarioList.firstElementChild);
  } catch (error) {
    setText("status", error.message, "moderate");
    setText("service-status", "连接异常", "moderate");
  } finally {
    submit.disabled = false;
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
  run("/api/analyze", { query: query.value.trim() });
});
find("query").addEventListener("input", event => event.target.setCustomValidity(""));
new ResizeObserver(() => chart.resize()).observe(find("chart"));
updateChart(null);
initialize();
