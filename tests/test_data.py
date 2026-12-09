import pandas as pd

from backend.agent.scenarios import inject_fault, load_events


def test_calendar_panel_and_events(air_tools):
    frame = air_tools.frame
    assert len(frame) == 18 * 8784
    assert not frame.duplicated(["city", "timestamp"]).any()
    assert frame["timestamp"].min() == pd.Timestamp("2024-01-01")
    assert frame["timestamp"].max() == pd.Timestamp("2024-12-31 23:00")
    assert frame.loc[frame["timestamp"].dt.month.eq(12), "pm25"].notna().sum() > 10000
    assert all(frame.groupby("city")["pm25"].count() > 0)
    observed = frame.set_index(["city", "timestamp"])["pm25"]
    events = load_events()
    assert 10 <= len(events) <= 15
    for event in events:
        peak = pd.Timestamp(event["peak_time"])
        city = event.get("peak_city") or event["cities"][0]
        assert observed.loc[city, peak] > 0


def test_fault_overlays_are_repeatable_and_preserve_source(air_tools):
    frame = air_tools.frame
    timestamp = "2024-12-16T08:00:00"
    city = "郑州"
    source = frame["pm25"].copy()
    observed_window = frame["timestamp"].between(pd.Timestamp(timestamp) - pd.Timedelta(hours=47),
                                                  pd.Timestamp(timestamp)) & source.notna()
    masked = inject_fault(frame, city, timestamp, "high_missing")
    assert len(masked) == round(0.45 * observed_window.sum())
    assert masked == inject_fault(frame, city, timestamp, "high_missing")
    assert all(row["pm25"] is None and row["timestamp"] <= timestamp for row in masked)
    sensor = inject_fault(frame, city, timestamp, "sensor_fault")
    assert len(sensor) == 1 and sensor[0]["pm25"] == 999
    pd.testing.assert_series_equal(source, frame["pm25"])
