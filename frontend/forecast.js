"use strict";
const $ = id => document.getElementById(id);
const labels = { LightGBM: "LightGBM", "ST-NHA": "ST-NHA", Blend: "分时段组合" };
const palette = { LightGBM: "#63dbec", "ST-NHA": "#b49cff", Blend: "#ffc266", 实测: "#edf4ff" };
const fmt = n => n == null ? "—" : n.toFixed(2);
const stamp = s => s.slice(5,16).replace("T"," ");
const node = (tag, value) => {
  const el = document.createElement(tag);
  if (value != null) el.textContent = value;
  return el;
};
for (const city of "安阳 平顶山 鹤壁 濮阳 焦作 三门峡 开封 商丘 洛阳 新乡 漯河 信阳 南阳 许昌 周口 郑州 驻马店".split(" ")) {
  $("location").add(new Option(city,city));
}
let chart, requestId = 0, lastRun;
const form = $("config");
function settings(open){
  $("settings").setAttribute("aria-expanded",String(open));
  $("settings").textContent=open?"收起参数 ↑":"调整城市、时间与模型 ↓";
}
$("settings").onclick=()=>settings($("settings").getAttribute("aria-expanded")!=="true");
settings(false);
let view="results";
function showView(next) {
  if ($(next==="results"?"comparison":"warning").disabled) next=next==="results"?"risk":"results";
  view=next;
  $("views").hidden=$("comparison").disabled && $("warning").disabled;
  for(const id of ["comparison","warning"]) {
    const button=$(id), panel=$(button.getAttribute("aria-controls"));
    panel.hidden=button.disabled || panel.id!==view;
    button.setAttribute("aria-pressed",String(!panel.hidden));
  }
  if(!$("results").hidden) chart?.resize();
}
$("comparison").onclick=()=>showView("results");
$("warning").onclick=()=>showView("risk");
const detailViewport=$("detail").parentElement;
function updatePanHint() {
  const {scrollWidth, clientWidth, scrollLeft}=detailViewport;
  $("pan-hint").hidden=scrollWidth<=clientWidth+1;
  $("pan-hint").textContent=scrollLeft<2?"左右滑动查看更多模型 →":"← 左右滑动查看各模型";
}
detailViewport.addEventListener("scroll", updatePanHint, {passive:true});
new ResizeObserver(updatePanHint).observe(detailViewport);
new ResizeObserver(updatePanHint).observe($("detail"));
function bindTimeline(rows,names,initial){
  const slider=$("tick");
  slider.max=String(rows.length-1);
  const update=index=>{
    const row=rows[index];
    if(!row) return;
    slider.value=String(index);
    slider.setAttribute("aria-valuetext",stamp(row.time));
    $("detail").querySelector("[aria-current]")?.removeAttribute("aria-current");
    $("detail").tBodies[0].rows[index].setAttribute("aria-current","time");
    $("back-tick").disabled=index===0;
    $("next-tick").disabled=index===rows.length-1;
    const panel=$("instant");
    panel.replaceChildren(node("time",stamp(row.time)+"  ·  北京时间"),
      node("span","实测 PM2.5"),node("strong",fmt(row.actual)),node("small","µg/m³"));
    for(const name of names){
      const line=node("div");
      line.style.color=palette[name];
      line.append(node("span",labels[name]),node("b",fmt(row.predictions[name])));
      panel.append(line);
    }
    chart.setOption({series:[{markLine:{silent:true,symbol:"none",animation:false,
      label:{show:false},lineStyle:{type:"dotted",width:2,color:"#a8edf5"},
      data:[{xAxis:index}]}}]});
  };
  slider.oninput=()=>update(slider.valueAsNumber);
  $("back-tick").onclick=()=>update(slider.valueAsNumber-1);
  $("next-tick").onclick=()=>update(slider.valueAsNumber+1);
  update(initial);
}
function draw(d, requested) {
  const names = requested.filter(k => d.models[k]);
  $("comparison").disabled=!names.length;
  if (!names.length) return;
  $("results").hidden = false;
  $("title").textContent = d.city + " · " + d.start + " 00:00 起报 · " + d.horizon + " 小时";
  $("cutoff").textContent = "观测截至 " + stamp(d.as_of) + " · 北京时间";
  const ranked=names.filter(k=>d.models[k].mae!=null).sort((a,b)=>d.models[a].mae-d.models[b].mae);
  const gap=ranked.length>1 ? d.models[ranked[1]].mae-d.models[ranked[0]].mae : 0;
  $("insight").textContent=gap>=0.005
    ? labels[ranked[0]]+" 在本窗口的平均绝对误差最低，比 "+labels[ranked[1]]+" 约低 "+fmt(gap)+" µg/m³。"
    : !ranked.length?"暂无有效实测，无法比较误差。":ranked.length===1?"当前仅展示一个模型，可增加模型进行比较。":"领先模型的平均绝对误差接近。";
  $("metrics").replaceChildren();
  for (const name of names) {
    const m = d.models[name], box = node("div");
    box.className = "metric";
    box.style.setProperty("--hue",palette[name]);
    const heading=node("strong",labels[name]);
    if(name===ranked[0] && gap>=0.005) heading.append(node("em","最低"));
    box.append(heading,node("b",fmt(m.mae)),node("span",fmt(m.rmse)),node("span",m.n+"/"+d.horizon));
    box.title = m.version;
    $("metrics").append(box);
  }
  // Compare only paired observations. The diagnostic shortcut is retrospective.
  const worst = d.rows.reduce((previous,row)=>{
    if(row.actual==null) return previous;
    for(const name of names){
      const value=row.predictions[name];
      if(value==null) continue;
      const error=Math.abs(value-row.actual);
      if(!previous || error>previous.error) previous={name,row,error};
    }
    return previous;
  },null);
  const link=$("review-error");
  link.hidden=true;
  link.onclick=null;
  $("error-summary").textContent=worst
    ? "最大绝对误差  "+fmt(worst.error)+" µg/m³  ·  "+stamp(worst.row.time)+"  "+labels[worst.name]+" 预测 "+fmt(worst.row.predictions[worst.name])+"，实测 "+fmt(worst.row.actual)
    : "缺少可核对的实测值";
  if(worst){
    const prior=new Date(Date.parse(worst.row.time+"Z")-3*3600000).toISOString().slice(0,19);
    if(!$("warning").disabled && Array.from($("asof").options).some(o=>o.value===prior)){
      link.hidden=false;
      link.textContent="复核 "+stamp(prior)+" 的 3 小时预警";
      link.onclick=()=>{
        showView("risk");
        $("asof").value=prior;
        $("asof").onchange();
        $("asof").focus({preventScroll:true});
        $("views").scrollIntoView({block:"start"});
      };
    }
  }
  const head = node("tr");
  for (const title of ["时间","实测",...names.flatMap(k=>[labels[k],labels[k]+"\n误差"])]) head.append(node("th",title));
  const body=node("tbody"), top=node("thead");
  top.append(head);
  for (const [index,row] of d.rows.entries()) {
    const tr=node("tr");
    const cell=node("td"), seek=node("button",stamp(row.time));
    seek.onclick=()=>{
      $("tick").value=String(index);
      $("tick").oninput();
      $("tick").focus({preventScroll:true});
      $("instant").scrollIntoView({block:"start"});
    };
    cell.append(seek);
    tr.append(cell,node("td",fmt(row.actual)));
    for(const k of names) tr.append(node("td",fmt(row.predictions[k])),node("td",fmt(row.errors[k])));
    body.append(tr);
  }
  $("detail").replaceChildren(top,body);
  $("find-hour").onclick=()=>{
    const row=body.querySelector("[aria-current]");
    row?.scrollIntoView({block:"center",inline:"nearest"});
    row?.querySelector("button").focus({preventScroll:true});
  };
  chart ||= echarts.init($("plot"));
  chart.resize();
  chart.setOption({
    animation:false,tooltip:{trigger:"axis",valueFormatter:fmt,confine:true},
    legend:{textStyle:{color:"#c7d6ee",fontSize:11},top:4,itemWidth:13,itemGap:8,selectedMode:false},
    grid:{left:37,right:28,top:51,bottom:38},
    xAxis:{type:"category",boundaryGap:false,data:d.rows.map(r=>stamp(r.time)),axisLabel:{color:"#9aacc3",hideOverlap:true}},
    yAxis:{type:"value",axisLabel:{color:"#9aacc3"},splitLine:{lineStyle:{color:"#243449"}}},
    series:[...names,"实测"].map(k=>({
      name:labels[k]||k,type:"line",showSymbol:false,color:palette[k],
      lineStyle:{type:k==="实测"?"dashed":"solid",width:2},
      areaStyle:k==="实测"?{color:new echarts.graphic.LinearGradient(0,0,0,1,[{offset:0,color:"#4bbdff4a"},{offset:1,color:"#4bbdff00"}])}:undefined,
      data:d.rows.map(r=>k==="实测"?r.actual:r.predictions[k])
    }))
  },true);
  const previous=$("tick").dataset.window;
  const key=[d.city,d.start,d.horizon].join("/");
  const index=previous===key ? $("tick").valueAsNumber : worst ? d.rows.indexOf(worst.row) : 0;
  $("tick").dataset.window=key;
  bindTimeline(d.rows,names,index);
}
// Mirror backend.models.surge.labels on the visible historical window only.
function verdict(r,d,observations) {
  if(r.state==="already_high") return "已在高位";
  if(r.state==="insufficient") return "历史不足";
  if(!observations.size) return "缺测";
  if(!observations.has(r.target)) return "未覆盖";
  let crossed=false, fell=false;
  for(let i=1;i<=r.lead;i++){
    const time=new Date(Date.parse(r.as_of+"Z")+i*3600000).toISOString().slice(0,19);
    if(!observations.has(time)) return "未覆盖";
    const value=observations.get(time);
    if(value==null) return "缺测";
    if(value>=d.level) crossed=true;
    else if(crossed) fell=true;
  }
  const event=!fell && observations.get(r.target)>=d.level && observations.get(r.target)-r.current>=d.rise;
  return r.state==="alert" ? (event?"命中":"误报") : (event?"漏报":"未突升");
}
function risk(d,scope,focus,observations) {
  $("warning").disabled=false;
  $("risk-place").textContent=d.city+" · "+scope.start+" 起 · "+scope.horizon+" 小时";
  const select=$("asof"), rows=d.rows.map(r=>({...r,outcome:verdict(r,d,observations)}));
  const events=rows.filter(r=>r.state==="alert" || r.outcome==="漏报").sort((a,b)=>a.as_of.localeCompare(b.as_of));
  const count=rows.filter(r=>r.state==="alert").length;
  $("count").textContent=count+" 条";
  $("rule").textContent="目标 PM2.5 ≥ "+d.level+" 且增幅 ≥ "+d.rise+" µg/m³，达标后跌回高值线以下不算同一次突升。期间缺测或目标超窗时无法判定。";
  select.replaceChildren();
  for(const time of new Set(rows.map(r=>r.as_of))) select.add(new Option(stamp(time),time));
  const states={alert:"触发预警",clear:"未触发",insufficient:"历史不足",already_high:"已在高位"};
  select.onchange=()=>{
    $("prev").disabled=select.selectedIndex<=0;
    $("next").disabled=select.selectedIndex>=select.length-1;
    $("scores").replaceChildren();
    for(const r of rows.filter(r=>r.as_of===select.value)){
      $("current").textContent="当前 PM2.5   "+fmt(r.current)+" µg/m³";
      const box=node("div"),title=node("b","未来 "+r.lead+" 小时 · "+states[r.state]);
      if(r.state==="alert") title.className="alarm";
      const badge=node("em",["未覆盖","缺测"].includes(r.outcome)?"无法判定 · "+r.outcome:
        r.score==null?"暂停判断":"事后"+r.outcome);
      badge.dataset.outcome=r.outcome;
      box.append(title,badge);
      if(r.score!=null){
        const scale=node("span"),fill=node("i");
        scale.className="scale";
        const max=Math.max(r.score,r.threshold)*1.12;
        scale.style.setProperty("--cut",r.threshold/max*100+"%");
        fill.style.width=r.score/max*100+"%";
        scale.append(fill);
        box.append(node("p","风险分数 "+r.score.toFixed(4)+"  /  触发阈值 "+r.threshold.toFixed(4)),scale);
      }else box.append(node("p","本时刻暂停判断，不计算预警分数。"));
      const actual=observations.get(r.target);
      const delta=actual==null || r.current==null ? "" : "  ·  变化 "+(actual>=r.current?"+":"")+fmt(actual-r.current);
      box.append(node("p",stamp(r.target)+" 实测 "+fmt(actual)+delta+" µg/m³"));
      $("scores").append(box);
    }
    for(const b of $("alarms").children) b.setAttribute("aria-pressed",String(b.dataset.at===select.value));
  };
  $("prev").onclick=()=>{select.selectedIndex--;select.onchange();};
  $("next").onclick=()=>{select.selectedIndex++;select.onchange();};
  $("alarms").replaceChildren();
  $("event-filter").replaceChildren();
  for (const outcome of ["全部", "漏报", "误报", "命中","无法判定"]) {
    const matches=r=>outcome==="全部" || (outcome==="无法判定"
      ? ["缺测","未覆盖"].includes(r.outcome) : r.outcome===outcome);
    const total=events.filter(matches).length;
    if(!total) continue;
    const button=node("button",outcome+" "+total);
    button.setAttribute("aria-pressed",String(outcome==="全部"));
    button.onclick=()=>{
      for (const item of $("event-filter").children) item.setAttribute("aria-pressed",String(item===button));
      Array.from($("alarms").children).forEach((item,i)=>{item.hidden=!matches(events[i]);});
    };
    $("event-filter").append(button);
  }
  $("risk-note").textContent="预警 "+count+" 条 · 窗口内可核验漏报 "+events.filter(r=>r.outcome==="漏报").length+" 条 · 同一事件可能重复触发";
  for(const r of events){
    const b=node("button",stamp(r.as_of)+" · +"+r.lead+"h · "+r.outcome);
    b.dataset.outcome=r.outcome;
    b.dataset.at=r.as_of;
    b.onclick=()=>{select.value=r.as_of;select.onchange();$("risk").scrollIntoView({block:"start"});};
    $("alarms").append(b);
  }
  if(focus) select.value=scope.start+"T"+focus+":00:00";
  else if(events.length) select.value=events[0].as_of;
  select.onchange();
}
async function post(path,body) {
  const r=await fetch("/api/forecast/"+path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const obj=await r.json();
  if(!r.ok) throw Error(typeof obj.detail==="string"?obj.detail:"请检查城市、日期及模型选择。");
  return obj;
}
async function run(focus) {
  const id=++requestId;
  const scope={city:$("location").value,start:$("date").value,horizon:Number($("span").value)};
  const models=new FormData(form).getAll("model");
  lastRun=null;
  $("views").hidden=$("results").hidden=$("risk").hidden=true;
  $("warning").disabled=$("comparison").disabled=true;
  $("count").textContent="";
  $("run").disabled=false;
  if(!models.length){$("feedback").textContent="请至少选择一种模型。";return;}
  $("feedback").textContent="正在读取历史观测并运行模型，首次加载可能需要一些时间…";
  $("run").disabled=true;
  const [p,s]=await Promise.allSettled([post("compare",{...scope,models}),post("surge",scope)]);
  if(id!==requestId) return;
  $("run").disabled=false;
  const notes=[];
  if(p.status==="fulfilled"){
    lastRun=p.value;
    for(const [k,v] of Object.entries(p.value.unavailable)) notes.push(labels[k]+" "+v);

  }else notes.push(p.reason.message);
  if(s.status==="fulfilled") risk(s.value,scope,focus,new Map((p.value?.rows||[]).map(r=>[r.time,r.actual])));
  else notes.push("专项预警不可用。"+s.reason.message);
  if(lastRun) draw(lastRun,models);
  showView(view);
  settings(!!notes.length);
  $("feedback").textContent=notes.join(" ");
}
form.onsubmit=e=>{e.preventDefault();run();};
form.onchange=event=>{
  requestId++;
  $("date").max=$("span").value==="24"?"2024-12-31":"2024-12-25";
  $("run").disabled=false;
  if(event.target.name==="model" && lastRun && lastRun.start===$("date").value &&
     lastRun.city===$("location").value && lastRun.horizon===Number($("span").value) && !$("warning").disabled){
    const names=new FormData(form).getAll("model");
    if(names.length && names.every(k=>lastRun.models[k])){
      draw(lastRun,names);
      showView("results");
      $("feedback").textContent="";
      return;
    }
  }
  $("views").hidden=$("results").hidden=$("risk").hidden=true;
  $("feedback").textContent=form.querySelector("input[name=model]:checked")?"参数已变更，请运行预测。":"请至少选择一种模型。";
};
function example(city,date,hour){
  view="risk";
  $("location").value=city;$("date").value=date;$("span").value="24";$("date").max="2024-12-31";
  for(const b of form.querySelectorAll("input[name=model]")) b.checked=true;
  run(hour);
}
$("hit").onclick=()=>example("安阳","2024-02-09","20");
$("miss").onclick=()=>example("洛阳","2024-02-09","18");
$("peak-case").onclick=()=>example("濮阳","2024-02-24","20");
window.addEventListener("resize",()=>{if(!$("results").hidden) chart?.resize();});
run("20");
