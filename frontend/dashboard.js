const labels = {
  standard: "常规模型",
  robust: "高缺失鲁棒模型",
  sensor_cleaned: "隔离后走鲁棒模型",
  none: "未归因",
  external_event: "突发外部事件",
  sensor_fault: "传感器故障",
  drift: "持续漂移",
};

const colors = {
  history: "#2a647c",
  baseline: "#2c9d82",
  corrected: "#824b9b",
  limit: "#ba3e44",
};

const chart = echarts.init(document.querySelector("#chart"));
const scenarioList = document.querySelector("#scenarios");
const form = document.querySelector("#query-form");
const status = document.querySelector("#status");
const service = document.querySelector("#service-status");

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(typeof payload.detail === "string" ? payload.detail : "请求参数有误。");
  }
  return payload;
}

function setStatus(message, kind = "normal") {
  status.textContent = message;
  status.dataset.kind = kind;
}

function updateChart(result) {
  const history = result?.history;
  const baseline = result?.prediction;
  const corrected = result?.corrected;
  const times = [...(history?.timestamps || []), ...(baseline?.timestamps || [])];
  const displayTimes = times.map(value => value.slice(5, 16).replace("T", " "));
  const emptyHistory = (history?.timestamps || []).map(() => null);
  const chartSeries = [];
  const tooltips = data => {
    const visible = data.filter(point => point.value != null && point.seriesName);
    return visible.length ? [
      visible[0].axisValue,
      ...visible.map(point => `${point.marker}${point.seriesName}：${Number(point.value).toFixed(1)} µg/m³`)
    ].join("<br>") : "";
  };
  if (baseline) {
    const bounds = corrected || baseline;
    const spread = bounds.upper.map((upper, index) => upper - bounds.lower[index]);
    chartSeries.push(
      { type: "line", data: [...emptyHistory, ...bounds.lower], stack: "interval", silent: true,
        symbol: "none", lineStyle: { opacity: 0 }, tooltip: { show: false } },
      { type: "line", data: [...emptyHistory, ...spread], stack: "interval", silent: true,
        symbol: "none", lineStyle: { opacity: 0 }, areaStyle: { color: "#bee7da", opacity: 0.34 },
        tooltip: { show: false } }
    );
    const line = (name, data, color, dash = "solid") => ({
      name, type: "line", data, symbol: "none", connectNulls: false,
      lineStyle: { width: 2.2, color, type: dash }, itemStyle: { color }
    });
    chartSeries.push(
      line("历史实测", history.values, colors.history),
      line("基线预测", [...emptyHistory, ...baseline.values], colors.baseline),
    );
    if (corrected) {
      chartSeries.push(line("反思校准 / 修正", [...emptyHistory, ...corrected.values], colors.corrected));
    }
    chartSeries.push(line("二级 24 小时限值", times.map(() => result.threshold), colors.limit, "dashed"));
  }
  chart.setOption({
    textStyle: { fontFamily: '"Microsoft YaHei", "PingFang SC", sans-serif' },
    legend: { data: chartSeries.map(series => series.name).filter(Boolean), top: 8, textStyle: { fontSize: 11 } },
    grid: { top: 50, left: 52, right: 18, bottom: 49 },
    xAxis: { type: "category", data: displayTimes, boundaryGap: false, axisLabel: { color: "#516674" } },
    yAxis: { type: "value", min: 0, axisLabel: { color: "#516674" }, splitLine: { lineStyle: { color: "#e0e9eb" } } },
    tooltip: { trigger: "axis", formatter: tooltips, confine: true },
    dataZoom: baseline ? [{ type: "inside" }, { type: "slider", bottom: 8, height: 16, brushSelect: false }] : [],
    graphic: baseline ? [] : [{
      type: "text", left: "center", top: "middle", style: { text: "等待预测数据", fill: "#516674", fontSize: 13 }
    }],
    series: chartSeries,
  }, { notMerge: true });
}

function appendMarkup(node, text, sources) {
  const tokens = text.split(/(\*\*[^*]+\*\*|\[(?:GB3095|HJ633|河南预案)-§[^\]]+\])/g);
  for (const token of tokens) {
    if (token.startsWith("**")) {
      node.append(element("strong", token.slice(2, -2)));
    } else if (token.startsWith("[") && token.includes("§")) {
      const url = sources.get(token);
      const citation = element(url ? "a" : "span", token, "citation");
      if (url) {
        citation.href = url;
        citation.target = "_blank";
        citation.rel = "noopener noreferrer";
      }
      node.append(citation);
    } else {
      node.append(document.createTextNode(token));
    }
  }
}

function updateBriefing(result) {
  const container = document.querySelector("#briefing");
  const sources = new Map((result.policies?.matches || []).map(match => [match.clause, match.source]));
  container.replaceChildren();
  let list = null;
  for (const line of result.briefing.split("\n")) {
    if (line.startsWith("- ")) {
      if (!list) {
        list = element("ul");
        container.append(list);
      }
      const item = element("li");
      appendMarkup(item, line.slice(2), sources);
      list.append(item);
    } else {
      list = null;
      if (line.startsWith("#")) container.append(element("h3", line.replace(/^#+\s*/, "")));
      else if (line) container.append(element("p", line));
    }
  }
}

function updateTrace(result) {
  const timeline = document.querySelector("#timeline");
  document.querySelector("#time-total").textContent = `${result.duration_ms.toFixed(0)} ms · ${result.tokens} token`;
  timeline.replaceChildren();
  for (const node of result.trace) {
    const step = element("details");
    const context = node.detail.route || node.detail.classification;
    step.append(
      element("summary", context ? `${node.label} · ${labels[context]}` : node.label),
      element("div", `${node.duration_ms.toFixed(1)} ms · ${node.tokens} token`, "trace-time"),
      element("pre", JSON.stringify(node.detail, null, 2))
    );
    for (const call of node.tools) {
      const tool = element("details", undefined, "tool");
      tool.append(
        element("summary", call.name),
        element("pre", JSON.stringify({ 输入: call.arguments, 输出: call.result, 耗时毫秒: call.duration_ms }, null, 2))
      );
      step.append(tool);
    }
    timeline.append(step);
  }
}

function render(result) {
  const ok = result.status === "ok";
  const summary = document.querySelector("#summary");
  const heading = document.querySelector("#forecast-title");
  const subtitle = document.querySelector("#forecast-subtitle");
  summary.hidden = !ok;
  heading.textContent = ok ? `${result.city} · PM2.5 预测曲线` : "PM2.5 预测曲线";
  subtitle.textContent = ok
    ? `起报 ${result.timestamp.replace("T", " ")} · ${result.hours} 小时 · µg/m³`
    : "历史实测与逐小时预测 · µg/m³";
  if (ok) {
    const values = (result.corrected || result.prediction).values;
    const metrics = [
      ["预测小时峰值", `${Math.max(...values).toFixed(1)} µg/m³`],
      ["近期缺失率", `${(result.health.missing_rate * 100).toFixed(1)}%`],
      ["模型路线", labels[result.route]],
    ];
    summary.replaceChildren(...metrics.map(([key, value]) => {
      const item = element("div", undefined, "metric");
      item.append(element("span", key), element("strong", value));
      return item;
    }));
  }
  setStatus(ok ? "已完成" : result.status === "refused" ? "超出覆盖" : "需要澄清");
  updateChart(result);
  updateBriefing(result);
  updateTrace(result);
}

async function run(path, body, button) {
  const buttons = document.querySelectorAll("button");
  buttons.forEach(item => item.disabled = true);
  scenarioList.querySelectorAll(".scenario").forEach(item => {
    item.setAttribute("aria-pressed", String(item === button));
  });
  setStatus("研判中");
  try {
    render(await request(path, {
      method: "POST",
      ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    }));
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    buttons.forEach(item => item.disabled = false);
  }
}

async function initialize() {
  try {
    const [scenarios, health] = await Promise.all([request("/api/scenarios"), request("/api/health")]);
    service.textContent = health.offline_mock ? "离线文本模式" : "在线文本模式";
    for (const scenario of scenarios) {
      const button = element("button", undefined, "scenario");
      button.type = "button";
      button.setAttribute("aria-pressed", "false");
      button.append(element("strong", scenario.title), element("span", scenario.description));
      button.addEventListener("click", () => run(`/api/scenarios/${scenario.id}`, null, button));
      scenarioList.append(button);
    }
    if (scenarios.length) await run(`/api/scenarios/${scenarios[0].id}`, null, scenarioList.firstElementChild);
  } catch (error) {
    setStatus(error.message, "error");
    service.textContent = "连接异常";
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  run("/api/analyze", { query: document.querySelector("#query").value.trim() });
});
new ResizeObserver(() => chart.resize()).observe(document.querySelector("#chart"));
updateChart(null);
initialize();
