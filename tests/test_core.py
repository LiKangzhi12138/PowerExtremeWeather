from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from daily_processing import calculate_rolling_3h_precipitation, validate_hourly_weather
from events import identify_convective_proxy_extremes, identify_heat_extremes
from geocoding import select_geocoding_candidate
from reporting import build_monthly_summary, match_news_events
from thresholds import calculate_daily_percentile_thresholds
from windows import build_line_endpoint_impact, merge_consecutive_events


class PipelineCoreTests(unittest.TestCase):
    def test_geocoding_does_not_choose_first_and_rejects_ambiguity(self):
        results = [
            {"id": 1, "name": "南阳", "admin1": "福建省", "country_code": "CN", "feature_code": "PPLA2"},
            {"id": 2, "name": "南阳市", "admin1": "河南省", "country_code": "CN", "feature_code": "PPLA2"},
        ]
        selected, status, _ = select_geocoding_candidate(results, "河南省", ["南阳"], "南阳市")
        self.assertEqual(selected["id"], 2)
        self.assertEqual(status, "唯一匹配")
        ambiguous = results + [{"id": 3, "name": "南阳市", "admin1": "河南省", "country_code": "CN", "feature_code": "PPLA2"}]
        selected, status, _ = select_geocoding_candidate(ambiguous, "河南省", ["南阳"], "南阳市")
        self.assertIsNone(selected)
        self.assertEqual(status, "多候选")

    def test_hourly_validation_and_three_hour_window(self):
        times = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00", "2020-01-01 04:00"])
        frame = pd.DataFrame({
            "time": times, "temperature_2m": [1, 2, 3, 4], "apparent_temperature": [1, 2, 3, 4],
            "relative_humidity_2m": [80] * 4, "dew_point_2m": [0] * 4,
            "precipitation": [1, 2, 3, -1], "rain": [1, 2, 3, 0], "weather_code": [0] * 4,
            "wind_speed_10m": [1] * 4, "wind_gusts_10m": [2] * 4,
        })
        valid, qc = validate_hourly_weather(frame, "测试市")
        self.assertTrue(pd.isna(valid.loc[valid["time"] == times[-1], "precipitation"]).all())
        self.assertEqual(calculate_rolling_3h_precipitation(valid), 6.0)
        self.assertGreater(int(qc.iloc[0]["缺失时间数"]), 0)

    def test_threshold_sample_rule_and_feb29_interpolation(self):
        dates = pd.date_range("1991-01-01", "2020-12-31", freq="D")
        phase = np.sin(2 * np.pi * dates.dayofyear / 365.25)
        daily = pd.DataFrame({
            "城市": "测试市", "省份": "河南省", "日期": dates, "日历日": dates.strftime("%m-%d"),
            "数据完整状态": "完整", "日最高气温_C": 25 + 10 * phase, "日最低气温_C": 15 + 8 * phase,
            "日最大1小时降水_mm": np.where(dates.day % 3 == 0, 2.0, 0.0),
            "日最大连续3小时降水_mm": np.where(dates.day % 3 == 0, 4.0, 0.0),
            "日累计降水_mm": np.where(dates.day % 3 == 0, 6.0, 0.0),
            "日最大10米阵风_ms": 8 + phase, "日最大10米风速_ms": 4 + phase,
        })
        thresholds, quality = calculate_daily_percentile_thresholds(daily, "1991-01-01", "2020-12-31", "主阈值_1991-2020")
        jan15 = thresholds[(thresholds["变量名称"] == "日最高气温_C") & (thresholds["日历日"] == "01-15")].iloc[0]
        self.assertEqual(int(jan15["有效样本数"]), 150)
        self.assertTrue(bool(jan15["是否达到最小样本要求"]))
        subset = thresholds[(thresholds["变量名称"] == "日最高气温_C") & thresholds["日历日"].isin(["02-28", "02-29", "03-01"])].set_index("日历日")
        self.assertAlmostEqual(subset.loc["02-29", "Q95"], (subset.loc["02-28", "Q95"] + subset.loc["03-01", "Q95"]) / 2)
        wet = thresholds[(thresholds["变量名称"] == "日累计降水_mm") & (thresholds["样本口径"] == "湿日条件")]
        self.assertTrue(wet["Q95"].isna().any())

    def test_extreme_subset_window_month_line_and_news(self):
        dates = pd.date_range("2021-01-28", periods=4, freq="D")
        daily = pd.DataFrame({
            "城市": "南阳市", "省份": "河南省", "日期": dates, "日历日": dates.strftime("%m-%d"),
            "数据完整状态": "完整", "数据模型": "era5_land", "日最高气温_C": [10, 10, 0, 10],
            "日最低气温_C": [0] * 4, "日最大1小时降水_mm": [6, 0, 0, 0],
            "日最大连续3小时降水_mm": [7, 0, 0, 0], "日累计降水_mm": [8, 0, 0, 0],
            "日最大10米阵风_ms": [6, 0, 0, 0], "日最大10米风速_ms": [6, 0, 0, 0],
            "日是否出现雷暴天气代码": [True, False, False, False],
        })
        variables = ["日最高气温_C", "日最低气温_C", "日最大1小时降水_mm", "日最大连续3小时降水_mm", "日累计降水_mm", "日最大10米阵风_ms", "日最大10米风速_ms"]
        threshold_rows = []
        for day in dates.strftime("%m-%d"):
            for var in variables:
                threshold_rows.append({"城市": "南阳市", "日历日": day, "变量名称": var, "基准期标签": "主阈值_1991-2020", "样本口径": "全样本", "Q01": -9, "Q05": -5, "Q95": 5, "Q99": 9, "是否达到最小样本要求": True})
        thresholds = pd.DataFrame(threshold_rows)
        p95 = identify_heat_extremes(daily, thresholds, "P95")
        p99 = identify_heat_extremes(daily, thresholds, "P99")
        self.assertTrue(set(p99.loc[p99["是否超过阈值"], "日期"]).issubset(set(p95.loc[p95["是否超过阈值"], "日期"])))
        events, updated = merge_consecutive_events(p95, "P95")
        self.assertEqual(len(events), 2)
        self.assertEqual(sorted(events["持续天数"].tolist()), [1, 2])
        monthly = build_monthly_summary(updated, events, "P95")
        self.assertEqual(int(monthly.iloc[0]["极端天气日数"]), 3)
        convective = identify_convective_proxy_extremes(daily, thresholds, "P95")
        composite = convective[(convective["事件子类型"] == "复合强对流代理事件") & convective["是否超过阈值"]]
        self.assertEqual(len(composite), 1)
        line = build_line_endpoint_impact(pd.concat([updated, convective], ignore_index=True), "P95")
        self.assertIn("线路端点城市代理口径", line["备注"].iloc[0])
        news = pd.DataFrame([{"新闻事件ID": "N1", "城市": "南阳", "天气类型": "高温", "事件开始日期": dates[0], "事件结束日期": dates[1]}])
        matched = match_news_events(news, events, events[events["事件等级"] == "P99级"])
        self.assertTrue(bool(matched.iloc[0]["是否命中P95事件"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
