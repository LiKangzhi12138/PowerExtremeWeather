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

from geocoding import (
    ALL_QUERIES_EMPTY_STATUS,
    API_NETWORK_FAILURE_STATUS,
    COORDINATE_CONFIRMED_STATUS,
    MANUAL_CONFIRMATION_STATUS,
    MAX_CITY_REQUESTS,
    REQUEST_FAILURE_STATUS,
    _should_request,
    build_query_names,
    geocode_city,
    normalize_geographic_name,
    run_geocoding,
    select_geocoding_candidate,
)


class FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=response)


class FakeSession:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.headers = {}
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self):
        self.closed = True


class FakeSessionFactory:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.sessions = []

    def __call__(self):
        session = FakeSession([self.outcomes.pop(0)])
        self.sessions.append(session)
        return session


SUCCESS_PAYLOAD = {
    "results": [{
        "id": 2, "name": "南阳市", "admin1": "河南", "admin2": "南阳市", "admin3": "卧龙区",
        "country_code": "CN", "latitude": 32.99, "longitude": 112.53, "feature_code": "PPLA2",
    }]
}


class GeocodingRetryTests(unittest.TestCase):
    def run_geocode(self, factory, city="南阳市", province="河南省", aliases=None):
        logger = MagicMock()
        aliases = ["南阳"] if aliases is None else aliases
        with patch("geocoding.append_records"), patch("geocoding.setup_logging", return_value=logger):
            result = geocode_city(
                city, province, aliases, session_factory=factory, wait_strategy=wait_none()
            )
        return result, logger

    def test_ssl_error_is_retried_then_confirmed(self):
        factory = FakeSessionFactory([
            requests.exceptions.SSLError("UNEXPECTED_EOF_WHILE_READING"),
            FakeResponse(200, SUCCESS_PAYLOAD),
        ])
        result, logger = self.run_geocode(factory)
        self.assertEqual(result["status"], COORDINATE_CONFIRMED_STATUS)
        self.assertEqual(result["request_count"], 2)
        self.assertTrue(result["was_retried"])
        self.assertEqual(len(factory.sessions), 2)
        self.assertIsNot(factory.sessions[0], factory.sessions[1])
        self.assertTrue(all(session.closed for session in factory.sessions))
        session = factory.sessions[0]
        self.assertEqual(session.headers["User-Agent"], "PowerExtremeWeather/1.0")
        self.assertEqual(session.headers["Accept"], "application/json")
        self.assertEqual(session.headers["Connection"], "close")
        self.assertEqual(session.calls[0][1]["timeout"], (15, 60))
        self.assertNotIn("verify", session.calls[0][1])
        logger.warning.assert_called_once()

    def test_persistent_ssl_failure_is_not_manual_confirmation(self):
        factory = FakeSessionFactory([requests.exceptions.SSLError("SSLEOFError") for _ in range(MAX_CITY_REQUESTS)])
        result, logger = self.run_geocode(factory, "驻马店市", "河南省", ["驻马店", "Zhumadian"])
        self.assertEqual(result["status"], API_NETWORK_FAILURE_STATUS)
        self.assertNotEqual(result["status"], MANUAL_CONFIRMATION_STATUS)
        self.assertEqual(result["request_count"], MAX_CITY_REQUESTS)
        self.assertEqual(result["exception_type"], "SSLError")
        self.assertIsNone(result["selected"])
        self.assertEqual(logger.warning.call_count, MAX_CITY_REQUESTS - 1)

    def test_http_429_and_503_are_retried(self):
        for status_code in (429, 503):
            with self.subTest(status_code=status_code):
                factory = FakeSessionFactory([
                    FakeResponse(status_code, {"error": True}, text="temporary"),
                    FakeResponse(200, SUCCESS_PAYLOAD),
                ])
                result, _ = self.run_geocode(factory)
                self.assertEqual(result["status"], COORDINATE_CONFIRMED_STATUS)
                self.assertEqual(result["request_count"], 2)

    def test_successful_unmatched_response_requires_manual_confirmation(self):
        wrong = {"results": [{"name": "南阳市", "admin1": "福建省", "country_code": "CN"}]}
        factory = FakeSessionFactory([FakeResponse(200, wrong), FakeResponse(200, wrong)])
        result, _ = self.run_geocode(factory)
        self.assertEqual(result["status"], MANUAL_CONFIRMATION_STATUS)
        self.assertEqual(result["exception_type"], "")
        self.assertEqual(result["http_status"], 200)

    def test_malformed_nonempty_results_type_is_request_failure(self):
        factory = FakeSessionFactory([FakeResponse(200, {"results": "invalid"}) for _ in range(MAX_CITY_REQUESTS)])
        result, _ = self.run_geocode(factory)
        self.assertEqual(result["status"], API_NETWORK_FAILURE_STATUS)
        self.assertEqual(result["exception_type"], "InvalidGeocodingResponseError")

    def test_non_200_success_code_never_enters_candidate_matching(self):
        factory = FakeSessionFactory([FakeResponse(201, SUCCESS_PAYLOAD)])
        result, _ = self.run_geocode(factory)
        self.assertEqual(result["status"], API_NETWORK_FAILURE_STATUS)
        self.assertEqual(result["request_count"], 1)
        self.assertEqual(result["http_status"], 201)

    def test_resume_filter_only_retries_failed_rows(self):
        success = pd.Series({"匹配置信状态": COORDINATE_CONFIRMED_STATUS, "latitude": 1, "longitude": 2})
        failed = pd.Series({"匹配置信状态": REQUEST_FAILURE_STATUS, "latitude": None, "longitude": None})
        manual = pd.Series({"匹配置信状态": MANUAL_CONFIRMATION_STATUS, "latitude": None, "longitude": None})
        self.assertFalse(_should_request(success, force=False, retry_failed=False))
        self.assertTrue(_should_request(failed, force=False, retry_failed=False))
        self.assertTrue(_should_request(failed, force=False, retry_failed=True))
        empty = pd.Series({"匹配置信状态": ALL_QUERIES_EMPTY_STATUS, "latitude": None, "longitude": None})
        self.assertTrue(_should_request(manual, force=False, retry_failed=True))
        self.assertTrue(_should_request(empty, force=False, retry_failed=True))
        self.assertTrue(_should_request(success, force=True, retry_failed=False))

    def test_query_order_for_four_problem_cities(self):
        self.assertEqual(build_query_names("驻马店市", ["驻马店", "Zhumadian"]), ["驻马店市", "驻马店", "Zhumadian"])
        self.assertEqual(build_query_names("郑州市", ["郑州", "Zhengzhou"]), ["郑州市", "郑州", "Zhengzhou"])
        self.assertEqual(build_query_names("信阳市", ["信阳", "Xinyang"]), ["信阳市", "信阳", "Xinyang"])
        self.assertEqual(build_query_names("咸宁市", ["咸宁", "Xianning"]), ["咸宁市", "咸宁", "Xianning"])

    def test_missing_results_falls_back_to_stripped_name(self):
        zhengzhou = {"results": [{
            "id": 10, "name": "中原区", "admin1": "河南省", "admin2": "郑州市",
            "country_code": "CN", "feature_code": "PPLA2", "population": 12000000,
            "latitude": 34.75, "longitude": 113.62,
        }]}
        factory = FakeSessionFactory([FakeResponse(200, {"generationtime_ms": 1}), FakeResponse(200, zhengzhou)])
        result, _ = self.run_geocode(factory, "郑州市", "河南省", ["郑州", "Zhengzhou"])
        self.assertEqual(result["status"], COORDINATE_CONFIRMED_STATUS)
        self.assertEqual(result["attempted_queries"], ["郑州市", "郑州"])
        self.assertEqual(result["successful_query"], "郑州")
        self.assertEqual(result["successful_query_type"], "去“市”名称")

    def test_empty_results_falls_back_to_english_alias(self):
        xinyang = {"results": [{
            "id": 11, "name": "Xinyang", "admin1": "河南省", "admin2": "Xinyang Shi",
            "country_code": "CN", "feature_code": "PPLA2", "population": 6000000,
            "latitude": 32.13, "longitude": 114.07,
        }]}
        factory = FakeSessionFactory([
            FakeResponse(200, {"results": []}), FakeResponse(200, {}), FakeResponse(200, xinyang),
        ])
        result, _ = self.run_geocode(factory, "信阳市", "河南省", ["信阳", "Xinyang"])
        self.assertEqual(result["status"], COORDINATE_CONFIRMED_STATUS)
        self.assertEqual(result["successful_query"], "Xinyang")
        self.assertEqual(result["successful_query_type"], "英文或拼音别名")

    def test_all_query_names_empty_is_not_network_failure(self):
        factory = FakeSessionFactory([FakeResponse(200, {}), FakeResponse(200, {"results": []}), FakeResponse(200, {})])
        result, _ = self.run_geocode(factory, "郑州市", "河南省", ["郑州", "Zhengzhou"])
        self.assertEqual(result["status"], ALL_QUERIES_EMPTY_STATUS)
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["exception_type"], "")

    def test_xianning_admin_field_match_and_ranking(self):
        candidates = [
            {"id": 1, "name": "咸安区", "admin1": "湖北省", "admin2": "咸宁市", "country_code": "CN", "feature_code": "ADM3", "population": 900000},
            {"id": 2, "name": "Xianning", "admin1": "湖北", "admin2": "Xianning Shi", "country_code": "CN", "feature_code": "PPLA2", "population": 500000},
            {"id": 3, "name": "城区", "admin1": "湖北省", "admin4": "咸宁市辖区", "country_code": "CN", "feature_code": "PPLA2", "population": 200000},
        ]
        selected, status, reason = select_geocoding_candidate(candidates, "湖北省", ["咸宁", "Xianning"], "咸宁市")
        self.assertEqual(status, "唯一匹配")
        self.assertEqual(selected["id"], 2)
        self.assertIn("行政中心优先级=1", reason)

    def test_geographic_name_normalization(self):
        self.assertEqual(normalize_geographic_name("湖 北 省"), normalize_geographic_name("湖北"))
        self.assertEqual(normalize_geographic_name("咸宁市"), normalize_geographic_name("咸宁"))
        self.assertEqual(normalize_geographic_name("Ｘｉａｎｎｉｎｇ，Ｓｈｉ"), "xianning")

    def test_retry_failed_targets_three_retryable_statuses_and_formal_cache_only_contains_success(self):
        records = [
            {"城市标准名称": "成功市", "省份": "河南省", "别名": []},
            {"城市标准名称": "网络市", "省份": "河南省", "别名": []},
            {"城市标准名称": "空结果市", "省份": "河南省", "别名": []},
            {"城市标准名称": "人工市", "省份": "河南省", "别名": []},
        ]
        existing = pd.DataFrame([
            {"城市标准名称": "成功市", "省份": "河南省", "匹配置信状态": COORDINATE_CONFIRMED_STATUS, "latitude": 1.0, "longitude": 2.0, "是否人工覆盖": "否", "查询名称": "成功市"},
            {"城市标准名称": "网络市", "省份": "河南省", "匹配置信状态": API_NETWORK_FAILURE_STATUS, "latitude": None, "longitude": None, "是否人工覆盖": "否", "查询名称": "网络市"},
            {"城市标准名称": "空结果市", "省份": "河南省", "匹配置信状态": ALL_QUERIES_EMPTY_STATUS, "latitude": None, "longitude": None, "是否人工覆盖": "否", "查询名称": "空结果市"},
            {"城市标准名称": "人工市", "省份": "河南省", "匹配置信状态": MANUAL_CONFIRMATION_STATUS, "latitude": None, "longitude": None, "是否人工覆盖": "否", "查询名称": "人工市"},
        ])

        def result_for(city, province, aliases):
            if city == "网络市":
                return {
                    "selected": None, "status": API_NETWORK_FAILURE_STATUS, "reason": "SSL", "query": city,
                    "candidates": [], "request_count": 8, "last_request_time": "now", "exception_type": "SSLError",
                    "exception_message": "SSL", "http_status": None, "was_retried": True,
                    "attempted_queries": [city], "successful_query": "", "successful_query_type": "",
                    "candidate_count": 0, "candidate_filter_reason": "SSL",
                }
            if city == "人工市":
                return {
                    "selected": None, "status": MANUAL_CONFIRMATION_STATUS, "reason": "ambiguous", "query": city,
                    "candidates": [], "request_count": 1, "last_request_time": "now", "exception_type": "",
                    "exception_message": "", "http_status": 200, "was_retried": False,
                    "attempted_queries": [city], "successful_query": "", "successful_query_type": "",
                    "candidate_count": 2, "candidate_filter_reason": "ambiguous",
                }
            return {
                "selected": {"id": 9, "name": city, "admin1": province, "country_code": "CN", "latitude": 3.0, "longitude": 4.0},
                "status": COORDINATE_CONFIRMED_STATUS, "reason": "ok", "query": city, "candidates": [],
                "request_count": 1, "last_request_time": "now", "exception_type": "", "exception_message": "",
                "http_status": 200, "was_retried": False, "attempted_queries": [city], "successful_query": city,
                "successful_query_type": "标准名称", "candidate_count": 1, "candidate_filter_reason": "ok",
            }

        saved = {}
        def capture_parquet(frame, path, index=False):
            saved[Path(path).name] = frame.copy()

        with (
            patch("geocoding.setup_logging", return_value=MagicMock()),
            patch("geocoding.get_city_records", return_value=records),
            patch("geocoding.load_coordinate_overrides", return_value={}),
            patch("geocoding._load_existing_state", return_value=existing),
            patch("geocoding._load_existing_candidates", return_value=pd.DataFrame()),
            patch("geocoding.geocode_city", side_effect=result_for) as geocode_mock,
            patch("geocoding.build_place_mapping", return_value=pd.DataFrame()),
            patch("geocoding.export_excel"),
            patch.object(pd.DataFrame, "to_parquet", new=capture_parquet),
        ):
            state, _ = run_geocoding(retry_failed=True)

        self.assertEqual([call.args[0] for call in geocode_mock.call_args_list], ["网络市", "空结果市", "人工市"])
        self.assertEqual(len(state), 4)
        formal = saved["city_coordinates.parquet"]
        self.assertEqual(set(formal["城市标准名称"]), {"成功市", "空结果市"})
        self.assertTrue(formal[["latitude", "longitude"]].notna().all().all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
