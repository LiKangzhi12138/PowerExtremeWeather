from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from strong_convection_pipeline import (
    City,
    RunOptions,
    _new_task,
    _split_task_for_cost,
    build_download_plan,
    classify_cds_error,
    _daily_from_hourly,
    _deaccumulate_precipitation,
    _event_windows,
    load_sc_config,
    task_to_request,
)


class StrongConvectionPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_sc_config()
        self.city = City("测试市", "测试省", 30.0, 114.0, "", "")

    def _hourly(self) -> pd.DataFrame:
        local = pd.date_range("2020-06-01 00:00", periods=48, freq="h", tz="Asia/Shanghai")
        return pd.DataFrame({
            "time_utc": local.tz_convert("UTC"),
            "time_local": local,
            "precipitation_mm": np.r_[np.ones(24), np.ones(24) * 2],
            "u10_ms": 3.0,
            "v10_ms": 4.0,
            "gust_ms": 8.0,
            "era5_grid_latitude": 30.0,
            "era5_grid_longitude": 114.0,
            "data_source": "synthetic-era5",
            "method_version": "test",
        })

    def test_missing_one_core_hour_makes_whole_local_day_unusable(self):
        hourly = self._hourly()
        hourly.loc[hourly["time_local"] == pd.Timestamp("2020-06-02 12:00", tz="Asia/Shanghai"), "gust_ms"] = np.nan
        daily, _, _, _ = _daily_from_hourly(hourly, self.city, self.cfg)
        first, second = daily.sort_values("date").iloc[0], daily.sort_values("date").iloc[1]
        self.assertTrue(first["strong_convection_usable"])
        self.assertEqual(first["daily_precip_mm"], 24.0)
        self.assertEqual(first["max_3h_precip_mm"], 3.0)
        self.assertFalse(second["strong_convection_usable"])
        self.assertTrue(pd.isna(second["daily_precip_mm"]))
        self.assertTrue(pd.isna(second["max_wind_gust_10m_ms"]))

    def test_precipitation_deaccumulation_uses_forecast_steps_only_when_present(self):
        times = pd.date_range("2020-06-01 00:00", periods=3, freq="h", tz="UTC")
        frame = pd.DataFrame({
            "time_utc": times,
            "forecast_reference_time": [times[0]] * 3,
            "step_hours": [0.0, 1.0, 2.0],
            "precipitation_mm": [0.0, 0.001, 0.003],
        })
        converted, method = _deaccumulate_precipitation(frame, 1e-6, "m")
        self.assertIn("差分", method)
        self.assertTrue(pd.isna(converted.loc[0, "precipitation_mm"]))
        self.assertEqual(converted.loc[1, "precipitation_mm"], 1.0)
        self.assertEqual(converted.loc[2, "precipitation_mm"], 2.0)

    def test_event_window_keeps_consecutive_event_days_and_p99_level(self):
        rows = []
        for offset in range(2):
            rows.append({
                "city": "测试市", "province": "测试省", "date": pd.Timestamp("2020-06-01") + pd.Timedelta(days=offset),
                "event_p95_flag": True, "event_p99_flag": offset == 1,
                "event_type": "短时强降水型", "strict_compound": False, "same_day_compound": False,
                "max_1h_precip_mm": 10.0 + offset, "max_1h_precip_time": pd.Timestamp("2020-06-01 12:00") + pd.Timedelta(days=offset),
                "max_3h_precip_mm": 15.0 + offset, "max_3h_precip_end_time": pd.Timestamp("2020-06-01 13:00") + pd.Timedelta(days=offset),
                "daily_precip_mm": 20.0 + offset, "max_wind_speed_10m_ms": 8.0, "max_wind_speed_10m_time": pd.Timestamp("2020-06-01 14:00") + pd.Timedelta(days=offset),
                "max_wind_gust_10m_ms": 10.0, "max_wind_gust_time": pd.Timestamp("2020-06-01 14:00") + pd.Timedelta(days=offset),
                "max_1h_precip_mm_q95": 8.0, "max_1h_precip_mm_q99": 10.0,
                "max_3h_precip_mm_q95": 12.0, "max_3h_precip_mm_q99": 15.0,
                "max_wind_speed_10m_ms_q95": 7.0, "max_wind_speed_10m_ms_q99": 9.0,
                "max_wind_gust_10m_ms_q95": 8.0, "max_wind_gust_10m_ms_q99": 11.0,
                "data_source": "synthetic-era5",
            })
        events = _event_windows(pd.DataFrame(rows), "P95", self.cfg)
        self.assertEqual(len(events), 1)
        self.assertEqual(events.iloc[0]["duration_days"], 2)
        self.assertEqual(events.iloc[0]["event_level"], "P99级")

    def test_zero_event_result_keeps_auditable_window_schema(self):
        detail = pd.DataFrame([{
            "city": "测试市", "province": "测试省", "date": pd.Timestamp("2020-06-01"),
            "event_p95_flag": False, "event_p99_flag": False,
        }])
        events = _event_windows(detail, "P95", self.cfg)
        self.assertTrue(events.empty)
        self.assertIn("event_id", events.columns)
        self.assertIn("event_level", events.columns)

    def test_probe_plan_uses_only_wuhan_small_area_and_not_baseline(self):
        tasks = build_download_plan(RunOptions(), probe=True, probe_stage=2)
        self.assertTrue(tasks)
        self.assertTrue(all(task.scope == "probe" for task in tasks))
        self.assertTrue(all(task.city_names == ("武汉市",) for task in tasks))
        self.assertTrue(all(task.start.year == 2020 and task.end.year == 2020 for task in tasks))
        north, west, south, east = tasks[0].area
        self.assertGreater(north, south)
        self.assertGreater(east, west)
        self.assertLessEqual(north - south, 1.0)
        self.assertLessEqual(east - west, 1.0)

    def test_monthly_plan_has_one_year_month_and_real_february_dates(self):
        options = RunOptions(start_date=pd.Timestamp("2020-02-01"), end_date=pd.Timestamp("2020-02-29"), research_only=True)
        tasks = build_download_plan(options)
        self.assertEqual(len(tasks), 3)
        for task in tasks:
            request = task_to_request(task)
            self.assertEqual(request["year"], ["2020"])
            self.assertEqual(request["month"], ["02"])
            self.assertEqual(request["day"][0], "01")
            self.assertEqual(request["day"][-1], "29")
            self.assertEqual(len(request["time"]), 24)

    def test_non_leap_february_has_28_dates(self):
        options = RunOptions(start_date=pd.Timestamp("2019-02-01"), end_date=pd.Timestamp("2019-02-28"), research_only=True)
        tasks = build_download_plan(options)
        self.assertEqual(task_to_request(tasks[0])["day"][-1], "28")

    def test_variable_groups_are_separate_and_wind_can_split(self):
        task = _new_task("2020-06-01 00:00 UTC", "2020-06-30 23:00 UTC", (31, 113, 30, 114), "wind", ["10m_u_component_of_wind", "10m_v_component_of_wind"], self.cfg)
        children = _split_task_for_cost(task, self.cfg)
        self.assertEqual({child.variables[0] for child in children}, {"10m_u_component_of_wind", "10m_v_component_of_wind"})
        self.assertTrue(all(len(child.variables) == 1 for child in children))
        self.assertTrue(all(child.parent_request_id == task.request_id for child in children))

    def test_cost_limit_error_is_classified_without_retry_category(self):
        self.assertEqual(classify_cds_error(RuntimeError("403 Client Error: cost limits exceeded; reduce your selection")), "request_too_large")
        self.assertEqual(classify_cds_error(RuntimeError("HTTP 401 authentication failed")), "authentication_error")
        self.assertEqual(classify_cds_error(RuntimeError("licence not accepted")), "licence_error")
        self.assertEqual(classify_cds_error(RuntimeError("HTTP 503 temporarily unavailable")), "transient_server_error")
        self.assertEqual(classify_cds_error(RuntimeError("HTTP 429 too many requests")), "rate_limit")

    def test_cost_limit_splits_month_to_configured_time_chunks(self):
        task = _new_task("2020-06-01 00:00 UTC", "2020-06-30 23:00 UTC", (31, 113, 30, 114), "precipitation", ["total_precipitation"], self.cfg)
        children = _split_task_for_cost(task, self.cfg)
        self.assertEqual(len(children), 2)
        self.assertLessEqual((children[0].end.normalize() - children[0].start.normalize()).days + 1, 15)
        self.assertEqual(children[0].parent_request_id, task.request_id)
        self.assertNotEqual(children[0].cache_key, task.cache_key)

    def test_deaccumulation_keeps_first_positive_forecast_step(self):
        times = pd.date_range("2020-06-01 01:00", periods=2, freq="h", tz="UTC")
        frame = pd.DataFrame({
            "time_utc": times, "forecast_reference_time": [pd.Timestamp("2020-06-01", tz="UTC")] * 2,
            "step_hours": [1.0, 2.0], "precipitation_mm": [0.001, 0.003],
        })
        converted, _ = _deaccumulate_precipitation(frame, 1e-6, "m")
        self.assertEqual(converted.loc[0, "precipitation_mm"], 1.0)
        self.assertEqual(converted.loc[1, "precipitation_mm"], 2.0)

    def test_precipitation_stops_when_metadata_cannot_establish_time_semantics(self):
        frame = pd.DataFrame({
            "time_utc": pd.date_range("2020-06-01", periods=2, freq="h", tz="UTC"),
            "forecast_reference_time": [pd.NaT, pd.NaT], "step_hours": [np.nan, np.nan],
            "precipitation_mm": [0.001, 0.002],
        })
        with self.assertRaises(ValueError):
            _deaccumulate_precipitation(frame, 1e-6, "m", {"step_type": "", "data_type": "fc"})

    def test_cross_midnight_three_hour_window_is_assigned_to_end_day(self):
        local = pd.date_range("2020-06-01 22:00", periods=26, freq="h", tz="Asia/Shanghai")
        hourly = pd.DataFrame({
            "time_utc": local.tz_convert("UTC"), "time_local": local, "precipitation_mm": 1.0,
            "u10_ms": 3.0, "v10_ms": 4.0, "gust_ms": 8.0,
            "era5_grid_latitude": 30.0, "era5_grid_longitude": 114.0, "data_source": "synthetic", "method_version": "test",
        })
        daily, _, _, _ = _daily_from_hourly(hourly, self.city, self.cfg)
        # June 2 is still incomplete here (only 24? Actually 00:00--23:00 is present), and its 00:00 roll uses Jun 1 22/23.
        june2 = daily.loc[daily["date"] == pd.Timestamp("2020-06-02")].iloc[0]
        self.assertTrue(june2["strong_convection_usable"])
        self.assertEqual(june2["max_3h_precip_mm"], 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
