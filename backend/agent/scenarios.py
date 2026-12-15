from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EVENT_PATH = ROOT / "data/events/henan_events.json"
FAULTS = ("high_missing", "sensor_fault", "drift")


def load_events():
    return json.loads(EVENT_PATH.read_text(encoding="utf-8"))


def presets(events):
    entries = [
        {"id": "standard", "title": "常规冬季预测", "description": "郑州 · 48 小时与预案匹配",
         "query": "预测郑州 2024-12-16 08:00 未来48小时 PM2.5 并匹配应急预案",
         "city": "郑州", "timestamp": "2024-12-16T08:00:00", "hours": 48},
        {"id": "high-missing", "title": "高缺失观测", "description": "随机遮蔽 45% · 路由鲁棒模型",
         "query": "预测郑州未来24小时 PM2.5", "city": "郑州",
         "timestamp": "2024-12-16T08:00:00", "hours": 24, "fault": "high_missing"},
        {"id": "sensor-fault", "title": "单站传感器故障", "description": "隔离异常值 · 邻城计算",
         "query": "预测郑州未来24小时 PM2.5，检查传感器", "city": "郑州",
         "timestamp": "2024-12-16T08:00:00", "hours": 24, "fault": "sensor_fault"},
        {"id": "out-of-scope", "title": "服务范围校验", "description": "超出 18 城 · 拒绝预测",
         "query": "预测北京市未来24小时 PM2.5"}
    ]
    if events:
        event = next((item for item in events if pd.Timestamp(item["peak_time"]).month == 12), events[0])
        event_city = event.get("peak_city") or event["cities"][0]
        entries.insert(2, {
            "id": "external-event", "title": "突发污染事件", "description": f"{event_city} · 实测污染突增",
            "query": f"预测{event_city}未来24小时 PM2.5，核查近期突增",
            "city": event_city, "timestamp": event["peak_time"], "hours": 24,
        })
    return entries


def inject_fault(frame, city, as_of, fault, seed=2024):
    """Return observation overrides for a replay without mutating the source."""
    end = pd.Timestamp(as_of)
    start = end - pd.Timedelta(hours=47)
    mask = frame["timestamp"].between(start, end) & frame["pm25"].notna()
    if fault != "high_missing":
        mask &= frame["city"].eq(city)
    rows = pd.DataFrame({column: frame[column][mask] for column in ("city", "timestamp", "pm25")})
    if fault == "high_missing":
        # Select 45% of available city-hour measurements over two complete days.
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(rows), size=round(0.45 * len(rows)), replace=False)
        rows = rows.iloc[indices].assign(pm25=None)
    elif fault == "sensor_fault":
        rows = rows.tail(1).assign(pm25=999.0)
    elif fault == "drift":
        # Ramp onset, then a sustained calibration bias in the target channel.
        elapsed = (rows["timestamp"] - start).dt.total_seconds() / 3600
        rows["pm25"] += 60 * np.minimum(1.0, elapsed / 8.0)
    else:
        raise ValueError(f"未知故障注入类型 {fault}")
    rows = rows.assign(timestamp=rows["timestamp"].map(pd.Timestamp.isoformat))
    return rows.to_dict("records")
