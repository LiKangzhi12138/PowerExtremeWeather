from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import requests
from tenacity import wait_none

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from project_utils import load_config
from weather_io import (
    DEFAULT_429_WAIT_SECONDS,
    DownloadRunStats,
    MAX_429_RETRIES,
    MIN_RETRY_AFTER_WAIT_SECONDS,
    RateLimitAPIError,
    _build_retry_plan,
    _date_chunks,
    _parse_retry_after,
    _request_with_retry,
    _sleep_after_success,
    download_weather_chunk,
)


class FakeResponse:
    def __init__(self, status_code: int, payload=None, headers=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=response)


SUCCESS_PAYLOAD = {
    "latitude": 30.0,
    "longitude": 114.0,
    "timezone": "Asia/Shanghai",
    "hourly": {"time": ["2020-01-01T00:00"], "temperature_2m": [10.0]},
    "daily": {"time": ["2020-01-01"], "temperature_2m_max": [10.0]},
}


class WeatherRateLimitTests(unittest.TestCase):
    def request(self, responses, stats=None):
        waits = []
        stats = stats or DownloadRunStats()
        with (
            patch("weather_io.requests.get", side_effect=responses),
            patch("weather_io.append_records"),
            patch("weather_io.setup_logging", return_value=MagicMock()),
        ):
            payload, meta = _request_with_retry(
                {"start_date": "2020-01-01", "end_date": "2024-12-31"},
                {"city": "测试市", "start_date": "2020-01-01", "end_date": "2024-12-31"},
                stats=stats,
                sleep_func=waits.append,
                ordinary_wait_strategy=wait_none(),
            )
        return payload, meta, stats, waits

    def test_retry_after_below_65_waits_65_then_retries_same_chunk(self):
        payload, meta, stats, waits = self.request([
            FakeResponse(429, headers={"Retry-After": "30"}, text="Minutely API request limit exceeded"),
            FakeResponse(200, SUCCESS_PAYLOAD),
        ])
        self.assertEqual(payload, SUCCESS_PAYLOAD)
        self.assertEqual(waits, [MIN_RETRY_AFTER_WAIT_SECONDS])
        self.assertEqual(stats.request_total, 2)
        self.assertEqual(stats.http_429_count, 1)
        self.assertEqual(stats.total_wait_seconds, MIN_RETRY_AFTER_WAIT_SECONDS)
        self.assertEqual(meta["rate_limit_retries"], 1)

    def test_missing_or_invalid_retry_after_defaults_to_70_seconds(self):
        self.assertEqual(_parse_retry_after(None), DEFAULT_429_WAIT_SECONDS)
        self.assertEqual(_parse_retry_after("not-seconds"), DEFAULT_429_WAIT_SECONDS)
        self.assertEqual(_parse_retry_after("120"), 120.0)
        _, _, stats, waits = self.request([
            FakeResponse(429, headers={}, text="limited"),
            FakeResponse(200, SUCCESS_PAYLOAD),
        ])
        self.assertEqual(waits, [DEFAULT_429_WAIT_SECONDS])
        self.assertEqual(stats.total_wait_seconds, DEFAULT_429_WAIT_SECONDS)

    def test_429_retries_at_most_eight_times(self):
        responses = [FakeResponse(429, headers={}, text="limited") for _ in range(MAX_429_RETRIES + 1)]
        waits = []
        stats = DownloadRunStats()
        with (
            patch("weather_io.requests.get", side_effect=responses),
            patch("weather_io.append_records"),
            patch("weather_io.setup_logging", return_value=MagicMock()),
        ):
            with self.assertRaises(RateLimitAPIError):
                _request_with_retry(
                    {"start_date": "2020-01-01", "end_date": "2024-12-31"},
                    {"city": "测试市"}, stats=stats, sleep_func=waits.append,
                    ordinary_wait_strategy=wait_none(),
                )
        self.assertEqual(len(waits), MAX_429_RETRIES)
        self.assertTrue(all(wait == DEFAULT_429_WAIT_SECONDS for wait in waits))
        self.assertEqual(stats.request_total, MAX_429_RETRIES + 1)
        self.assertEqual(stats.http_429_count, MAX_429_RETRIES + 1)

    def test_success_throttle_uses_configured_15_seconds(self):
        waits = []
        stats = DownloadRunStats()
        with patch("weather_io.setup_logging", return_value=MagicMock()):
            _sleep_after_success(stats, waits.append)
        self.assertEqual(waits, [15.0])
        self.assertEqual(stats.total_wait_seconds, 15.0)

    def test_complete_chunk_skips_without_api_request(self):
        city = pd.Series({"城市标准名称": "测试市", "省份": "河南省", "latitude": 1.0, "longitude": 2.0})
        stats = DownloadRunStats()
        with (
            patch("weather_io._chunk_is_complete", return_value=True),
            patch("weather_io._request_with_retry") as request_mock,
            patch("weather_io.setup_logging", return_value=MagicMock()),
        ):
            result = download_weather_chunk(city, "2020-01-01", "2024-12-31", stats=stats, sleep_func=lambda _: None)
        request_mock.assert_not_called()
        self.assertEqual(result["状态"], "已完整存在，跳过")
        self.assertEqual(stats.cached_skips, 1)

    def test_empty_hourly_response_never_writes_success_cache_or_parquet(self):
        city = pd.Series({"城市标准名称": "测试市", "省份": "河南省", "latitude": 1.0, "longitude": 2.0})
        with (
            patch("weather_io._chunk_is_complete", return_value=False),
            patch("weather_io._request_with_retry", return_value=({"hourly": {}, "daily": {}}, {"requested_at": "now", "rate_limit_retries": 0})),
            patch("weather_io.write_json") as write_mock,
            patch.object(pd.DataFrame, "to_parquet") as parquet_mock,
            patch("weather_io.setup_logging", return_value=MagicMock()),
        ):
            with self.assertRaisesRegex(RuntimeError, "小时数据为空"):
                download_weather_chunk(city, "2020-01-01", "2024-12-31", sleep_func=lambda _: None)
        write_mock.assert_not_called()
        parquet_mock.assert_not_called()

    def test_config_and_date_chunks_remain_five_years(self):
        cfg = load_config()
        self.assertEqual(cfg["request_chunk_years"], 5)
        self.assertEqual(cfg["request_sleep_seconds"], 15)
        self.assertEqual(cfg["request_max_retries"], 8)
        self.assertEqual(cfg["request_timeout_seconds"], 180)
        chunks = list(_date_chunks(pd.Timestamp("1990-01-01"), pd.Timestamp("2001-12-31"), 5))
        self.assertEqual(chunks[0], (pd.Timestamp("1990-01-01"), pd.Timestamp("1994-12-31")))
        self.assertEqual(chunks[1], (pd.Timestamp("1995-01-01"), pd.Timestamp("1999-12-31")))

    def test_legacy_one_year_failure_maps_back_to_five_year_chunk(self):
        coords = pd.DataFrame([{"城市标准名称": "测试市", "latitude": 1.0, "longitude": 2.0}])
        failed = pd.DataFrame([{
            "城市": "测试市", "开始日期": "1992-01-01", "结束日期": "1992-12-31", "状态": "失败",
        }])
        plan = _build_retry_plan(coords, failed, pd.Timestamp("1990-01-01"), pd.Timestamp("2000-12-31"), 5)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0][1], pd.Timestamp("1990-01-01"))
        self.assertEqual(plan[0][2], pd.Timestamp("1994-12-31"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
