from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from time import perf_counter
from typing import Any, Callable
import unicodedata

import pandas as pd
import requests
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from project_utils import (
    DATA_DIR,
    append_records,
    build_place_mapping,
    export_excel,
    get_city_records,
    load_config,
    load_coordinate_overrides,
    output_path,
    setup_logging,
)


MAX_CITY_REQUESTS = 8
CONNECT_TIMEOUT_SECONDS = 15
READ_TIMEOUT_SECONDS = 60
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
API_NETWORK_FAILURE_STATUS = "API网络请求失败"
REQUEST_FAILURE_STATUS = API_NETWORK_FAILURE_STATUS  # backward-compatible import name
ALL_QUERIES_EMPTY_STATUS = "所有查询名称均无候选结果"
MANUAL_CONFIRMATION_STATUS = "需要人工确认"
COORDINATE_CONFIRMED_STATUS = "坐标确认成功"
FAILURE_LIST_NAME = "地理编码请求失败清单.xlsx"
COORDINATE_TABLE_NAME = "城市经纬度确认表.xlsx"

RETRYABLE_EXCEPTIONS = (
    requests.exceptions.SSLError,
    requests.exceptions.ConnectionError,
    requests.exceptions.ConnectTimeout,
    requests.exceptions.ReadTimeout,
)

COORDINATE_COLUMNS = [
    "城市标准名称", "省份", "查询名称", "Open-Meteo地点ID", "返回地点名称", "admin1", "admin2", "admin3", "admin4",
    "country_code", "latitude", "longitude", "elevation", "timezone", "feature_code", "匹配方式",
    "匹配置信状态", "是否人工覆盖", "尝试过的查询名称", "成功查询名称", "成功查询类型", "候选结果数量",
    "候选筛选原因", "请求次数", "最后一次请求时间", "异常类型", "异常信息", "HTTP状态码", "是否已重试", "备注",
]

CANDIDATE_COLUMNS = [
    "城市标准名称", "预期省份", "查询名称", "候选排序", "Open-Meteo地点ID", "返回地点名称", "admin1",
    "admin2", "admin3", "admin4", "country_code", "latitude", "longitude", "elevation", "timezone", "feature_code", "population",
]

REQUEST_STATUS_COLUMNS = [
    "城市标准名称", "省份", "查询名称", "请求次数", "最后一次请求时间", "异常类型", "异常信息",
    "HTTP状态码", "是否已重试", "处理状态", "建议操作",
]


class RetryableGeocodingHTTPError(requests.exceptions.HTTPError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class InvalidGeocodingResponseError(requests.exceptions.RequestException):
    """A 200 response that cannot safely enter candidate matching."""


@dataclass
class RequestTracker:
    city: str
    province: str
    attempts: int = 0
    last_request_time: str = ""
    last_exception_type: str = ""
    last_exception_message: str = ""
    last_http_status: int | None = None


def normalize_geographic_name(value: Any) -> str:
    """Normalize Chinese/Latin place names without weakening the province constraint."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    text = re.sub(r"[省市]|自治州|地区", "", text)
    text = re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)
    if text and not re.search(r"[\u4e00-\u9fff]", text):
        text = re.sub(r"(?:city|prefecture|shi)$", "", text)
    return text


def _query_dedupe_key(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)


def build_query_names(city_name: str, aliases: list[str]) -> list[str]:
    chinese_aliases = [a for a in aliases if not re.search(r"[A-Za-z]", str(a))]
    latin_aliases = [a for a in aliases if re.search(r"[A-Za-z]", str(a))]
    ordered = [city_name, city_name.removesuffix("市"), *chinese_aliases, *latin_aliases]
    if city_name == "恩施土家族苗族自治州":
        ordered = ["恩施土家族苗族自治州", "恩施州", "恩施", *ordered, "Enshi"]
    result: list[str] = []
    seen: set[str] = set()
    for value in ordered:
        value = str(value).strip()
        key = _query_dedupe_key(value)
        if value and key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _query_type(query: str, city_name: str, aliases: list[str]) -> str:
    if query == city_name:
        return "标准名称"
    if query == city_name.removesuffix("市") and query != city_name:
        return "去“市”名称"
    if re.search(r"[A-Za-z]", query):
        return "英文或拼音别名"
    return "中文别名"


def _name_forms(city_name: str, aliases: list[str]) -> set[str]:
    forms = {city_name, city_name.removesuffix("市"), city_name.removesuffix("自治州"), *aliases}
    if city_name == "恩施土家族苗族自治州":
        forms.update({"恩施土家族苗族自治州", "恩施州", "恩施", "Enshi"})
    return {normalize_geographic_name(x) for x in forms if x}


def _dedupe_candidates(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in results:
        key = (
            item.get("id"), item.get("latitude"), item.get("longitude"),
            normalize_geographic_name(item.get("name")), normalize_geographic_name(item.get("admin2")),
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def select_geocoding_candidate(
    results: list[dict[str, Any]], province: str, aliases: list[str], city_name: str | None = None
) -> tuple[dict[str, Any] | None, str, str]:
    """Return a uniquely supported candidate without ever selecting the first result blindly."""
    expected_province = normalize_geographic_name(province)
    city_name = city_name or (aliases[0] if aliases else "")
    names = _name_forms(city_name, aliases)
    assessed: list[tuple[tuple[int, int], dict[str, Any], str]] = []
    for candidate in _dedupe_candidates(results):
        if str(candidate.get("country_code", "")).upper() != "CN":
            continue
        province_match = normalize_geographic_name(candidate.get("admin1")) == expected_province
        returned_names = {
            normalize_geographic_name(candidate.get("name")),
            normalize_geographic_name(candidate.get("admin2")),
            normalize_geographic_name(candidate.get("admin3")),
            normalize_geographic_name(candidate.get("admin4")),
        } - {""}
        if city_name == "咸宁市":
            name_match = any(
                expected and returned and (expected in returned or returned in expected)
                for expected in names for returned in returned_names
            )
        else:
            name_match = bool(names & returned_names)
        if not province_match or not name_match:
            continue
        administrative_centre = int(candidate.get("feature_code") in {"PPLA", "PPLA2", "PPLA3"})
        try:
            population = int(candidate.get("population") or -1)
        except (TypeError, ValueError):
            population = -1
        matched_fields = [
            field for field in ("name", "admin2", "admin3", "admin4")
            if normalize_geographic_name(candidate.get(field)) in names or (
                city_name == "咸宁市" and any(
                    expected and normalize_geographic_name(candidate.get(field)) and
                    (expected in normalize_geographic_name(candidate.get(field)) or normalize_geographic_name(candidate.get(field)) in expected)
                    for expected in names
                )
            )
        ]
        reason = (
            "country_code=CN、admin1省份一致，字段" + "、".join(matched_fields) +
            f"匹配；行政中心优先级={administrative_centre}，population={population}"
        )
        assessed.append(((administrative_centre, population), candidate, reason))
    if not assessed:
        return None, "未匹配", "没有同时满足 country_code=CN、省份一致和城市名称规则的候选"
    assessed.sort(key=lambda item: item[0], reverse=True)
    best_score = assessed[0][0]
    best = [item for item in assessed if item[0] == best_score]
    if len(best) != 1:
        return None, "多候选", f"存在 {len(best)} 个行政中心优先级和人口均相同的有效候选，需要人工确认"
    return best[0][1], "唯一匹配", best[0][2]


def _exception_http_status(exc: BaseException | None) -> int | None:
    if exc is None:
        return None
    status = getattr(exc, "status_code", None)
    if status is not None:
        return int(status)
    response = getattr(exc, "response", None)
    return int(response.status_code) if response is not None else None


def _request_once(
    session_factory: Callable[[], requests.Session],
    tracker: RequestTracker,
    query: str,
    endpoint: str,
    count: int,
) -> dict[str, Any]:
    tracker.attempts += 1
    tracker.last_request_time = datetime.now().astimezone().isoformat()
    tracker.last_exception_type = ""
    tracker.last_exception_message = ""
    tracker.last_http_status = None
    params = {"name": query, "count": count, "language": "zh", "countryCode": "CN", "format": "json"}
    tic = perf_counter()
    payload: dict[str, Any] = {}
    error = ""
    session = session_factory()
    session.headers.update({
        "User-Agent": "PowerExtremeWeather/1.0",
        "Accept": "application/json",
        "Connection": "close",
    })
    try:
        response = session.get(endpoint, params=params, timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS))
        tracker.last_http_status = int(response.status_code)
        if response.status_code in RETRYABLE_HTTP_STATUS_CODES:
            raise RetryableGeocodingHTTPError(response.status_code, f"HTTP {response.status_code}: {response.text[:500]}")
        if response.status_code != 200:
            response.raise_for_status()
            raise requests.exceptions.HTTPError(f"地理编码API仅接受HTTP 200，实际为HTTP {response.status_code}", response=response)
        try:
            parsed = response.json()
        except (ValueError, requests.exceptions.JSONDecodeError) as exc:
            raise InvalidGeocodingResponseError(f"HTTP 200 但JSON解析失败：{exc}") from exc
        if not isinstance(parsed, dict):
            raise InvalidGeocodingResponseError("HTTP 200 且JSON解析成功，但响应不是JSON对象")
        if "results" not in parsed or parsed.get("results") is None:
            parsed["results"] = []
        if not isinstance(parsed["results"], list):
            raise InvalidGeocodingResponseError("响应中的 results 字段不是列表")
        payload = parsed
        return payload
    except Exception as exc:
        error = str(exc)
        tracker.last_exception_type = type(exc).__name__
        tracker.last_exception_message = error
        status = _exception_http_status(exc)
        if status is not None:
            tracker.last_http_status = status
        raise
    finally:
        session.close()
        try:
            append_records(DATA_DIR / "intermediate" / "api_request_records.parquet", [{
                "请求时间": tracker.last_request_time, "接口": endpoint, "请求参数": str(params),
                "城市": tracker.city, "省份": tracker.province, "城市内请求次数": tracker.attempts,
                "状态码": tracker.last_http_status, "耗时秒": perf_counter() - tic,
                "返回记录数": len(payload.get("results", [])), "错误": error,
            }])
        except Exception:
            # Request-record persistence must never replace the original SSL/HTTP exception.
            setup_logging().exception("写入地理编码API请求记录失败：%s/%s", tracker.province, tracker.city)


def _before_retry_sleep(logger, tracker: RequestTracker) -> Callable[[Any], None]:
    def callback(retry_state: Any) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        wait_seconds = float(retry_state.next_action.sleep) if retry_state.next_action else 0.0
        logger.warning(
            "地理编码重试 | 城市=%s | 省份=%s | 当前第%d次请求 | 异常类型=%s | 异常信息=%s | 等待=%.2f秒",
            tracker.city, tracker.province, tracker.attempts,
            type(exc).__name__ if exc else "Unknown", str(exc), wait_seconds,
        )
    return callback


def _request_with_retry(
    session_factory: Callable[[], requests.Session],
    tracker: RequestTracker,
    query: str,
    endpoint: str,
    count: int,
    logger,
    wait_strategy: Any | None = None,
) -> dict[str, Any]:
    remaining = MAX_CITY_REQUESTS - tracker.attempts
    if remaining <= 0:
        raise requests.exceptions.ConnectionError(f"城市请求次数已达到上限 {MAX_CITY_REQUESTS}")
    retryer = Retrying(
        stop=stop_after_attempt(remaining),
        wait=wait_strategy if wait_strategy is not None else wait_exponential_jitter(initial=2, max=60, jitter=1),
        retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS + (RetryableGeocodingHTTPError, InvalidGeocodingResponseError)),
        before_sleep=_before_retry_sleep(logger, tracker),
        reraise=True,
    )
    return retryer(_request_once, session_factory, tracker, query, endpoint, count)


def geocode_city(
    city_name: str,
    province: str,
    aliases: list[str] | None = None,
    session_factory: Callable[[], requests.Session] | None = None,
    wait_strategy: Any | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    logger = setup_logging()
    aliases = aliases or []
    queries = build_query_names(city_name, aliases)
    tracker = RequestTracker(city_name, province)
    all_results: list[dict[str, Any]] = []
    query_used = ""
    attempted_queries: list[str] = []
    successful_query = ""
    successful_query_type = ""
    last_match_status = "未匹配"
    last_reason = "尚未获得候选结果"
    session_factory = session_factory or requests.Session
    for query in queries:
        attempted_queries.append(query)
        query_used = query
        try:
            payload = _request_with_retry(
                session_factory, tracker, query, cfg["geocoding_api"], int(cfg["geocoding_count"]), logger, wait_strategy
            )
        except Exception as exc:
            logger.error(
                "地理编码API请求最终失败 | 城市=%s | 省份=%s | 请求次数=%d | 异常类型=%s | 异常信息=%s",
                city_name, province, tracker.attempts, type(exc).__name__, str(exc),
            )
            return {
                "selected": None, "status": API_NETWORK_FAILURE_STATUS, "reason": str(exc), "query": query_used,
                "candidates": all_results, "request_count": tracker.attempts,
                "last_request_time": tracker.last_request_time, "exception_type": tracker.last_exception_type or type(exc).__name__,
                "exception_message": tracker.last_exception_message or str(exc), "http_status": tracker.last_http_status,
                "was_retried": tracker.attempts > len(attempted_queries),
                "attempted_queries": attempted_queries, "successful_query": "", "successful_query_type": "",
                "candidate_count": len(_dedupe_candidates(all_results)), "candidate_filter_reason": str(exc),
            }
        current_results = payload["results"]
        if not current_results:
            logger.info("地理编码当前查询词无候选 | 城市=%s | 省份=%s | 查询名称=%s", city_name, province, query)
            if tracker.attempts >= MAX_CITY_REQUESTS:
                break
            continue
        for rank, item in enumerate(current_results, start=1):
            row = dict(item)
            row["查询名称"] = query
            row["候选排序"] = rank
            all_results.append(row)
        candidate, match_status, reason = select_geocoding_candidate(current_results, province, aliases, city_name)
        last_match_status, last_reason = match_status, reason
        if candidate is not None:
            successful_query = query
            successful_query_type = _query_type(query, city_name, aliases)
            return {
                "selected": candidate, "status": COORDINATE_CONFIRMED_STATUS, "reason": reason,
                "query": query_used, "candidates": all_results, "request_count": tracker.attempts,
                "last_request_time": tracker.last_request_time, "exception_type": "", "exception_message": "",
                "http_status": tracker.last_http_status, "was_retried": tracker.attempts > len(attempted_queries),
                "match_status": match_status, "attempted_queries": attempted_queries,
                "successful_query": successful_query, "successful_query_type": successful_query_type,
                "candidate_count": len(_dedupe_candidates(all_results)), "candidate_filter_reason": reason,
            }
        if tracker.attempts >= MAX_CITY_REQUESTS:
            break
    unique_candidates = _dedupe_candidates(all_results)
    if not unique_candidates:
        final_status = ALL_QUERIES_EMPTY_STATUS
        last_reason = "；".join(f"{query}=0个候选" for query in attempted_queries)
    else:
        candidate, last_match_status, last_reason = select_geocoding_candidate(unique_candidates, province, aliases, city_name)
        if candidate is not None:
            # Defensive fallback: deduplicating candidates across query names may resolve duplicated API rows.
            successful_query = str(candidate.get("查询名称", query_used))
            successful_query_type = _query_type(successful_query, city_name, aliases)
            return {
                "selected": candidate, "status": COORDINATE_CONFIRMED_STATUS, "reason": last_reason,
                "query": successful_query, "candidates": all_results, "request_count": tracker.attempts,
                "last_request_time": tracker.last_request_time, "exception_type": "", "exception_message": "",
                "http_status": tracker.last_http_status, "was_retried": tracker.attempts > len(attempted_queries),
                "match_status": last_match_status, "attempted_queries": attempted_queries,
                "successful_query": successful_query, "successful_query_type": successful_query_type,
                "candidate_count": len(unique_candidates), "candidate_filter_reason": last_reason,
            }
        final_status = MANUAL_CONFIRMATION_STATUS
    return {
        "selected": None, "status": final_status, "reason": last_reason, "query": query_used,
        "candidates": all_results, "request_count": tracker.attempts,
        "last_request_time": tracker.last_request_time, "exception_type": "", "exception_message": "",
        "http_status": tracker.last_http_status, "was_retried": tracker.attempts > len(attempted_queries),
        "match_status": last_match_status, "attempted_queries": attempted_queries,
        "successful_query": "", "successful_query_type": "",
        "candidate_count": len(unique_candidates), "candidate_filter_reason": last_reason,
    }


def _load_existing_state() -> pd.DataFrame:
    state_path = DATA_DIR / "intermediate" / "geocoding_state.parquet"
    if state_path.exists():
        return pd.read_parquet(state_path)
    legacy_path = DATA_DIR / "intermediate" / "city_coordinates.parquet"
    if legacy_path.exists():
        return pd.read_parquet(legacy_path)
    excel_path = output_path("coordinates", COORDINATE_TABLE_NAME)
    if excel_path.exists():
        return pd.read_excel(excel_path, sheet_name="坐标确认")
    return pd.DataFrame(columns=COORDINATE_COLUMNS)


def _load_existing_candidates() -> pd.DataFrame:
    path = DATA_DIR / "intermediate" / "geocoding_candidates.parquet"
    if path.exists():
        return pd.read_parquet(path)
    excel_path = output_path("coordinates", "地理编码全部候选结果.xlsx")
    if excel_path.exists():
        return pd.read_excel(excel_path, sheet_name="全部候选")
    return pd.DataFrame(columns=CANDIDATE_COLUMNS)


def _is_confirmed(row: pd.Series | None) -> bool:
    if row is None:
        return False
    status = str(row.get("匹配置信状态", ""))
    return pd.notna(row.get("latitude")) and pd.notna(row.get("longitude")) and status not in {REQUEST_FAILURE_STATUS, "请求失败"}


def _is_request_failure(row: pd.Series | None) -> bool:
    if row is None:
        return False
    status = str(row.get("匹配置信状态", ""))
    return status in {
        API_NETWORK_FAILURE_STATUS, "API请求失败，等待重试", "请求失败", "请求失败待重试",
    } or "请求失败" in status


def _should_request(existing: pd.Series | None, force: bool, retry_failed: bool) -> bool:
    if force:
        return True
    if retry_failed:
        if existing is None:
            return False
        status = str(existing.get("匹配置信状态", ""))
        artificial = str(existing.get("是否人工覆盖", "否")) == "是"
        return _is_request_failure(existing) or status == ALL_QUERIES_EMPTY_STATUS or (
            status in {MANUAL_CONFIRMATION_STATUS, "多候选", "未匹配"} and not artificial
        )
    if existing is None:
        return True
    return _is_request_failure(existing) or str(existing.get("匹配置信状态", "")) == ALL_QUERIES_EMPTY_STATUS


def _normalized_existing_row(existing: pd.Series) -> dict[str, Any]:
    row = {col: existing.get(col) for col in COORDINATE_COLUMNS}
    status = str(existing.get("匹配置信状态", ""))
    if _is_request_failure(existing):
        row["匹配置信状态"] = API_NETWORK_FAILURE_STATUS
    elif pd.notna(existing.get("latitude")) and pd.notna(existing.get("longitude")):
        row["匹配置信状态"] = COORDINATE_CONFIRMED_STATUS
    elif status == ALL_QUERIES_EMPTY_STATUS:
        row["匹配置信状态"] = ALL_QUERIES_EMPTY_STATUS
    elif status in {"多候选", "未匹配", MANUAL_CONFIRMATION_STATUS}:
        row["匹配置信状态"] = MANUAL_CONFIRMATION_STATUS
    query = str(existing.get("查询名称", "") or "")
    city = str(existing.get("城市标准名称", "") or "")
    attempted_value = row.get("尝试过的查询名称")
    if (not attempted_value or pd.isna(attempted_value)) and query:
        row["尝试过的查询名称"] = query
    success_value = row.get("成功查询名称")
    if row["匹配置信状态"] == COORDINATE_CONFIRMED_STATUS and (not success_value or pd.isna(success_value)):
        row["成功查询名称"] = query
        if query == city:
            row["成功查询类型"] = "标准名称"
        elif query == city.removesuffix("市") and query != city:
            row["成功查询类型"] = "去“市”名称"
        elif re.search(r"[A-Za-z]", query):
            row["成功查询类型"] = "英文或拼音别名"
        else:
            row["成功查询类型"] = "中文别名"
    reason_value = row.get("候选筛选原因")
    if not reason_value or pd.isna(reason_value):
        row["候选筛选原因"] = existing.get("备注", "历史状态迁移")
    return row


def _result_to_coordinate_row(
    name: str, province: str, result: dict[str, Any], override: dict[str, Any] | None
) -> dict[str, Any]:
    selected = result.get("selected") or {}
    return {
        "城市标准名称": name, "省份": province, "查询名称": result.get("query", name),
        "Open-Meteo地点ID": selected.get("id"), "返回地点名称": selected.get("name"),
        "admin1": selected.get("admin1"), "admin2": selected.get("admin2"), "admin3": selected.get("admin3"), "admin4": selected.get("admin4"),
        "country_code": selected.get("country_code"), "latitude": selected.get("latitude"),
        "longitude": selected.get("longitude"), "elevation": selected.get("elevation"),
        "timezone": selected.get("timezone"), "feature_code": selected.get("feature_code"),
        "匹配方式": "人工覆盖" if override else "API候选规则匹配",
        "匹配置信状态": result["status"], "是否人工覆盖": "是" if override else "否",
        "尝试过的查询名称": "；".join(result.get("attempted_queries", [])),
        "成功查询名称": result.get("successful_query", ""),
        "成功查询类型": result.get("successful_query_type", ""),
        "候选结果数量": result.get("candidate_count", 0),
        "候选筛选原因": result.get("candidate_filter_reason", result.get("reason", "")),
        "请求次数": result.get("request_count", 0), "最后一次请求时间": result.get("last_request_time", ""),
        "异常类型": result.get("exception_type", ""), "异常信息": result.get("exception_message", ""),
        "HTTP状态码": result.get("http_status"), "是否已重试": "是" if result.get("was_retried") else "否",
        "备注": result.get("reason", ""),
    }


def _request_status_row(row: dict[str, Any]) -> dict[str, Any]:
    status = row["匹配置信状态"]
    if status == API_NETWORK_FAILURE_STATUS:
        processing = "请求失败待重试"
        suggestion = "网络请求失败，并非坐标歧义；请稍后运行 python scripts/01_geocode_cities.py --retry-failed"
    elif status == ALL_QUERIES_EMPTY_STATUS:
        processing = ALL_QUERIES_EMPTY_STATUS
        suggestion = "所有标准名和别名均无候选；再次运行 --retry-failed 时会重新请求，不会缓存为空的结果"
    elif status == MANUAL_CONFIRMATION_STATUS:
        processing = MANUAL_CONFIRMATION_STATUS
        suggestion = "API请求成功但候选无法唯一确定；请核验候选后填写人工覆盖"
    elif row["是否人工覆盖"] == "是":
        processing = COORDINATE_CONFIRMED_STATUS
        suggestion = "已使用人工覆盖，无需操作"
    else:
        processing = COORDINATE_CONFIRMED_STATUS
        suggestion = "坐标已确认，无需操作"
    return {
        "城市标准名称": row["城市标准名称"], "省份": row["省份"], "查询名称": row["查询名称"],
        "请求次数": row["请求次数"], "最后一次请求时间": row["最后一次请求时间"],
        "异常类型": row["异常类型"], "异常信息": row["异常信息"], "HTTP状态码": row["HTTP状态码"],
        "是否已重试": row["是否已重试"], "处理状态": processing, "建议操作": suggestion,
    }


def run_geocoding(force: bool = False, retry_failed: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if force and retry_failed:
        raise ValueError("--force 与 --retry-failed 不能同时使用")
    logger = setup_logging()
    cfg = load_config()
    records = get_city_records(cfg)
    overrides = load_coordinate_overrides()
    existing_state = _load_existing_state()
    if retry_failed and existing_state.empty:
        raise FileNotFoundError("没有找到上次地理编码状态，无法执行 --retry-failed；请先正常运行一次01_geocode_cities.py")
    existing_by_city = {
        str(row["城市标准名称"]): row for _, row in existing_state.iterrows()
    } if not existing_state.empty else {}
    if retry_failed:
        missing_state = [row["城市标准名称"] for row in records if row["城市标准名称"] not in existing_by_city]
        if missing_state:
            raise RuntimeError(
                "上次地理编码状态不完整，以下城市没有历史状态：" + "、".join(missing_state) +
                "。请不带参数正常运行，程序会请求缺失城市并仅重试失败城市。"
            )
    existing_candidates = _load_existing_candidates()
    requested_cities: set[str] = set()
    confirmed_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for city in records:
        name, province, aliases = city["城市标准名称"], city["省份"], city["别名"]
        override = overrides.get(name)
        existing = existing_by_city.get(name)
        if override:
            selected = {
                "id": override.get("location_id"), "name": override.get("returned_name", name),
                "admin1": province, "admin2": override.get("admin2"), "admin3": override.get("admin3"),
                "admin4": override.get("admin4"), "country_code": "CN", "latitude": override["latitude"],
                "longitude": override["longitude"], "elevation": override.get("elevation"),
                "timezone": override.get("timezone", cfg["timezone"]), "feature_code": override.get("feature_code"),
            }
            result = {
                "selected": selected, "status": COORDINATE_CONFIRMED_STATUS,
                "reason": override.get("note", "人工坐标覆盖优先，未发起API请求"), "query": name,
                "candidates": [], "request_count": 0, "last_request_time": "", "exception_type": "",
                "exception_message": "", "http_status": None, "was_retried": False,
                "attempted_queries": [], "successful_query": name, "successful_query_type": "人工覆盖",
                "candidate_count": 0, "candidate_filter_reason": "人工坐标覆盖优先",
            }
            requested_cities.add(name)
            confirmed_rows.append(_result_to_coordinate_row(name, province, result, override))
            continue
        if not _should_request(existing, force, retry_failed):
            if existing is not None:
                confirmed_rows.append(_normalized_existing_row(existing))
            continue
        requested_cities.add(name)
        result = geocode_city(name, province, aliases)
        for candidate in result["candidates"]:
            candidate_rows.append({
                "城市标准名称": name, "预期省份": province, "查询名称": candidate.get("查询名称"),
                "候选排序": candidate.get("候选排序"), "Open-Meteo地点ID": candidate.get("id"),
                "返回地点名称": candidate.get("name"), "admin1": candidate.get("admin1"),
                "admin2": candidate.get("admin2"), "admin3": candidate.get("admin3"), "admin4": candidate.get("admin4"),
                "country_code": candidate.get("country_code"), "latitude": candidate.get("latitude"),
                "longitude": candidate.get("longitude"), "elevation": candidate.get("elevation"),
                "timezone": candidate.get("timezone"), "feature_code": candidate.get("feature_code"),
                "population": candidate.get("population"),
            })
        confirmed_rows.append(_result_to_coordinate_row(name, province, result, None))

    confirmed = pd.DataFrame(confirmed_rows, columns=COORDINATE_COLUMNS)
    if not existing_candidates.empty:
        preserved = existing_candidates[~existing_candidates["城市标准名称"].isin(requested_cities)]
        candidates = pd.concat([preserved, pd.DataFrame(candidate_rows, columns=CANDIDATE_COLUMNS)], ignore_index=True)
    else:
        candidates = pd.DataFrame(candidate_rows, columns=CANDIDATE_COLUMNS)
    mapping = build_place_mapping(cfg)
    request_status = pd.DataFrame([_request_status_row(row) for row in confirmed.to_dict("records")], columns=REQUEST_STATUS_COLUMNS)
    failures = request_status[request_status["处理状态"].isin(["请求失败待重试", ALL_QUERIES_EMPTY_STATUS])].copy()

    coordinate_path = output_path("coordinates", COORDINATE_TABLE_NAME)
    failure_path = output_path("coordinates", FAILURE_LIST_NAME)
    export_excel(coordinate_path, {"坐标确认": confirmed, "地点—研究对象映射": mapping})
    export_excel(output_path("coordinates", "地理编码全部候选结果.xlsx"), {"全部候选": candidates})
    export_excel(failure_path, {"请求失败": failures, "全部请求状态": request_status})
    confirmed.to_parquet(DATA_DIR / "intermediate" / "geocoding_state.parquet", index=False)
    success_mask = (
        confirmed[["latitude", "longitude"]].notna().all(axis=1) &
        confirmed["匹配置信状态"].eq(COORDINATE_CONFIRMED_STATUS)
    )
    formal_coordinates = confirmed[success_mask].copy()
    formal_coordinates.to_parquet(DATA_DIR / "intermediate" / "city_coordinates.parquet", index=False)
    candidates.to_parquet(DATA_DIR / "intermediate" / "geocoding_candidates.parquet", index=False)
    mapping.to_parquet(DATA_DIR / "intermediate" / "place_mapping.parquet", index=False)

    confirmed_count = int(success_mask.sum())
    failure_count = int((confirmed["匹配置信状态"] == API_NETWORK_FAILURE_STATUS).sum())
    empty_count = int((confirmed["匹配置信状态"] == ALL_QUERIES_EMPTY_STATUS).sum())
    manual_count = int((confirmed["匹配置信状态"] == MANUAL_CONFIRMATION_STATUS).sum())
    override_count = int((confirmed["是否人工覆盖"] == "是").sum())
    english_count = int(
        (success_mask & confirmed["成功查询类型"].eq("英文或拼音别名")).sum()
    )
    stripped_count = int(
        (success_mask & confirmed["成功查询类型"].eq("去“市”名称")).sum()
    )
    print("\n========== 城市地理编码摘要 ==========")
    print(f"城市总数：{len(records)}")
    print(f"成功城市数量：{confirmed_count}")
    print(f"API网络失败数量：{failure_count}")
    print(f"全部别名均无结果数量：{empty_count}")
    print(f"需要人工确认数量：{manual_count}")
    print(f"成功使用英文别名数量：{english_count}")
    print(f"成功使用去“市”名称数量：{stripped_count}")
    print(f"使用人工覆盖数量：{override_count}")
    print(f"失败清单路径：{failure_path.resolve()}")
    print(f"坐标确认表路径：{coordinate_path.resolve()}")
    if failure_count:
        print("这些城市是网络请求失败，不是坐标歧义，请稍后使用 --retry-failed 重试，无需填写人工经纬度。")
    logger.info(
        "地理编码完成：总数=%d，确认=%d，API网络失败=%d，全查询无结果=%d，人工确认=%d，人工覆盖=%d，英文别名=%d，去市名称=%d",
        len(records), confirmed_count, failure_count, empty_count, manual_count, override_count, english_count, stripped_count,
    )
    return confirmed, candidates
