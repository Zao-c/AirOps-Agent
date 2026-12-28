import math

import pytest

from eval.prepare_upstream import CITIES, hourly


def make_day(*rows, cities=None):
    first = "date,hour,type," + ",".join(cities or reversed(CITIES))
    return ("\n".join([first, *rows]) + "\n").encode("utf-8-sig")


def test_hourly_excludes_rolling_and_keeps_missing():
    raw = make_day("20190101,2,PM2.5_24h,8,8,8,8,8,8",
                   "20190101,2,PM2.5,0,-8,,nan,8,9",
                   "20190101,2,PM10,1,2,3,4,5,6")
    rows = list(hourly(raw, "20190101"))
    assert len(rows) == 12
    assert rows[0] == ("2019010102", "Zhangjiakou_PM25", 9)
    assert rows[5][-1] == 0 and rows[6][-1] == 6
    assert all(math.isnan(rows[i][-1]) for i in (2, 3, 4))


@pytest.mark.parametrize("raw", [
    make_day("20190101,24,PM10,1,2,3,4,5,6"),
    make_day("20190102,0,PM10,1,2,3,4,5,6"),
    make_day("20190101,0,PM10,1,2,3,4,5"),
    make_day(cities=[*CITIES, "天津"]),
])
def test_reject_bad_day_or_columns(raw):
    with pytest.raises(ValueError):
        list(hourly(raw, "20190101"))
