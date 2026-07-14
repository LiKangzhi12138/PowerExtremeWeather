from __future__ import annotations

import hashlib
import json
import math
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import requests
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from project_utils import (
    DATA_DIR,
    append_records,
    city_slug,
    load_config,
    read_json,
    require_file,
    setup_logging,
    sha256_file,
    write_json,
)


class RetryableAPIError(RuntimeError):
    pass


class NonRetryableAPIError(RuntimeError):
    pass


class RateLimitAPIError(RuntimeError):
    def __init__(self, response_body: str, retry_after: str | None = None):
        super().__init__(f"HTTP 429：{response_body[:800]}")
        self.status_code = 429
        self.response_body = response_body
        self.retry_after = retry_after


MAX_429_RETRIES = 8
DEFAULT_429_WAIT_SECONDS = 70.0
MIN_RETRY_AFTER_WAIT_SECONDS = 65.0
HISTORICAL_API_REQUEST_LOCK = threading.Lock()


@dataclass
class DownloadRunStats:
    request_total: int = 0
    http_429_count: int = 0
    total_wait_seconds: float = 0.0
    successful_chunks: int = 0
    cached_skips: int = 0
    recovered_429_chunks: int = 0
    final_failures: list[dict[str, Any]] = field(default_factory=list)


def _parse_retry_after(value: str | None) -> float:
    if value is None:
        return DEFAULT_429_WAIT_SECONDS
    try:
        seconds = float(str(value).strip())
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(value)
        return max(seconds, MIN_RETRY_AFTER_WAIT_SECONDS)
    except (TypeError, ValueError):
        return DEFAULT_429_WAIT_SECONDS


def _api_request(
    params: dict[str, Any],
    endpoint: str | None = None,
    stats: DownloadRunStats | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = load_config()
    endpoint = endpoint or cfg["historical_weather_api"]
    started = datetime.now().astimezone()
    tic = perf_counter()
    status_code: int | None = None
    error = ""
    record_count = 0
    try:
        if stats is not None:
            stats.request_total += 1
        with HISTORICAL_API_REQUEST_LOCK:
            response = requests.get(endpoint, params=params, timeout=cfg["request_timeout_seconds"])
        status_code = response.status_code
        if status_code == 400:
            raise NonRetryableAPIError(f"HTTP 400 参数错误：{response.text[:800]}")
        if status_code == 429:
            raise RateLimitAPIError(response.text, response.headers.get("Retry-After"))
        if 500 <= status_code <= 599:
            raise RetryableAPIError(f"HTTP {status_code}：{response.text[:500]}")
        response.raise_for_status()
        payload = response.json()
        record_count = max(len(payload.get("hourly", {}).get("time", [])), len(payload.get("daily", {}).get("time", [])))
        return payload, {"status_code": status_code, "elapsed_seconds": perf_counter() - tic, "record_count": record_count, "requested_at": started.isoformat(), "error": ""}
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        try:
            append_records(DATA_DIR / "intermediate" / "api_request_records.parquet", [{
                "请求时间": started.isoformat(), "接口": endpoint, "请求参数": str(params),
                "状态码": status_code, "耗时秒": perf_counter() - tic, "返回记录数": record_count, "错误": error,
            }])
        except Exception:
            setup_logging().exception("写入历史天气API请求记录失败")


def _request_with_retry(
    params: dict[str, Any],
    request_context: dict[str, Any] | None = None,
    stats: DownloadRunStats | None = None,
    sleep_func=time.sleep,
    ordinary_wait_strategy: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = load_config()
    logger = setup_logging()
    context = request_context or {}
    city = str(context.get("city", "LATEST_AVAILABLE_DATE探测"))
    start_date = str(context.get("start_date", params.get("start_date", "")))
    end_date = str(context.get("end_date", params.get("end_date", "")))
    rate_limit_retries = 0

    def before_ordinary_sleep(retry_state: Any) -> None:
        wait_seconds = float(retry_state.next_action.sleep) if retry_state.next_action else 0.0
        if stats is not None:
            stats.total_wait_seconds += wait_seconds
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        logger.warning(
            "历史天气普通重试 | 城市=%s | 开始=%s | 结束=%s | 第%d次请求 | 等待=%.2f秒 | 异常=%s",
            city, start_date, end_date, retry_state.attempt_number, wait_seconds, exc,
        )

    while True:
        retryer = Retrying(
            stop=stop_after_attempt(int(cfg["request_max_retries"])),
            wait=ordinary_wait_strategy if ordinary_wait_strategy is not None else wait_exponential(multiplier=1, min=1, max=60),
            retry=retry_if_exception_type((RetryableAPIError, requests.Timeout, requests.ConnectionError)),
            before_sleep=before_ordinary_sleep,
            reraise=True,
        )
        try:
            payload, meta = retryer(_api_request, params, None, stats)
            meta["rate_limit_retries"] = rate_limit_retries
            return payload, meta
        except RateLimitAPIError as exc:
            if stats is not None:
                stats.http_429_count += 1
            if rate_limit_retries >= MAX_429_RETRIES:
                logger.error(
                    "历史天气429达到重试上限 | 城市=%s | 开始=%s | 结束=%s | 当前重试次数=%d | 等待秒数=0 | 响应=%s",
                    city, start_date, end_date, rate_limit_retries, exc.response_body[:1000],
                )
                raise
            rate_limit_retries += 1
            wait_seconds = _parse_retry_after(exc.retry_after)
            if stats is not None:
                stats.total_wait_seconds += wait_seconds
            logger.warning(
                "历史天气429限流 | 城市=%s | 开始=%s | 结束=%s | 当前重试次数=%d | 等待秒数=%.2f | 响应=%s",
                city, start_date, end_date, rate_limit_retries, wait_seconds, exc.response_body[:1000],
            )
            sleep_func(wait_seconds)


def _base_weather_params(latitude: float, longitude: float) -> dict[str, Any]:
    cfg = load_config()
    return {
        "latitude": latitude, "longitude": longitude,
        cfg.get("api_model_parameter", "models"): cfg["model"],
        "timezone": cfg["timezone"], "temperature_unit": cfg["temperature_unit"],
        "wind_speed_unit": cfg["wind_speed_unit"], "precipitation_unit": cfg["precipitation_unit"],
        "cell_selection": cfg["cell_selection"],
    }


def _sleep_after_success(
    stats: DownloadRunStats | None = None,
    sleep_func=time.sleep,
    reason: str = "历史天气请求成功后的主动限速",
) -> None:
    cfg = load_config()
    wait_seconds = float(cfg["request_sleep_seconds"])
    if wait_seconds <= 0:
        return
    if stats is not None:
        stats.total_wait_seconds += wait_seconds
    setup_logging().info("%s：等待 %.2f 秒", reason, wait_seconds)
    sleep_func(wait_seconds)


def determine_latest_available_date(
    latitude: float | None = None,
    longitude: float | None = None,
    stats: DownloadRunStats | None = None,
    sleep_func=time.sleep,
) -> pd.Timestamp:
    cfg = load_config()
    coord_path = DATA_DIR / "intermediate" / "city_coordinates.parquet"
    if latitude is None or longitude is None:
        require_file(coord_path, "python scripts/01_geocode_cities.py")
        coords = pd.read_parquet(coord_path)
        coords = coords.dropna(subset=["latitude", "longitude"])
        if coords.empty:
            raise RuntimeError("没有已确认坐标，无法探测最新数据日期")
        latitude, longitude = float(coords.iloc[0]["latitude"]), float(coords.iloc[0]["longitude"])
    candidate_end = pd.Timestamp.now(tz=cfg["timezone"]).normalize().tz_localize(None) - pd.Timedelta(days=int(cfg["latest_date_lag_days"]))
    probe_start = candidate_end - pd.Timedelta(days=int(cfg["latest_date_probe_days"]) - 1)
    params = _base_weather_params(latitude, longitude)
    params.update({"start_date": probe_start.date().isoformat(), "end_date": candidate_end.date().isoformat(), "daily": "temperature_2m_max"})
    payload, request_meta = _request_with_retry(
        params,
        request_context={"city": "LATEST_AVAILABLE_DATE探测", "start_date": probe_start.date(), "end_date": candidate_end.date()},
        stats=stats,
        sleep_func=sleep_func,
    )
    daily = payload.get("daily", {})
    valid = [pd.Timestamp(day) for day, value in zip(daily.get("time", []), daily.get("temperature_2m_max", [])) if value is not None and not pd.isna(value)]
    if not valid:
        raise RuntimeError("最后14天探测请求没有返回任何有效温度日值，不能安全确定 LATEST_AVAILABLE_DATE")
    latest = max(valid)
    write_json(DATA_DIR / "intermediate" / "latest_available_date.json", {
        "latest_available_date": latest.date().isoformat(), "candidate_end_date": candidate_end.date().isoformat(),
        "probe_start_date": probe_start.date().isoformat(), "probe_coordinate": {"latitude": latitude, "longitude": longitude},
        "model": cfg["model"], "timezone": cfg["timezone"], "request_metadata": request_meta,
    })
    setup_logging().info("最新可用天气日期探测结果：%s", latest.date())
    _sleep_after_success(stats, sleep_func, "最新可用日期探测成功后的主动限速")
    return latest


def _chunk_is_complete(city: str, start_date: pd.Timestamp, end_date: pd.Timestamp) -> bool:
    folder = DATA_DIR / "hourly_parquet" / city_slug(city)
    for year in range(start_date.year, end_date.year + 1):
        path = folder / f"{year}.parquet"
        if not path.exists():
            return False
        try:
            frame = pd.read_parquet(path, columns=["time"])
        except Exception:
            return False
        if frame.empty:
            return False
        timestamps = pd.to_datetime(frame["time"], errors="coerce")
        if timestamps.isna().any() or timestamps.duplicated().any():
            return False
        minimum, maximum = timestamps.min(), timestamps.max()
        expected_start = max(start_date, pd.Timestamp(year=year, month=1, day=1))
        expected_end = min(end_date, pd.Timestamp(year=year, month=12, day=31)) + pd.Timedelta(hours=23)
        expected_count = int((expected_end - expected_start).total_seconds() / 3600) + 1
        if minimum != expected_start or maximum != expected_end or timestamps.nunique() != expected_count:
            return False
    return True


def _payload_to_frame(section: dict[str, Any], rename: dict[str, str] | None = None) -> pd.DataFrame:
    rename = rename or {}
    if not section or not section.get("time"):
        return pd.DataFrame()
    frame = pd.DataFrame(section).rename(columns=rename)
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    return frame


def download_weather_chunk(
    city: dict[str, Any] | pd.Series,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    force: bool = False,
    stats: DownloadRunStats | None = None,
    sleep_func=time.sleep,
) -> dict[str, Any]:
    cfg = load_config()
    logger = setup_logging()
    name = city["城市标准名称"]
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if not force and _chunk_is_complete(name, start, end):
        if stats is not None:
            stats.cached_skips += 1
        return {"城市": name, "开始日期": start.date(), "结束日期": end.date(), "状态": "已完整存在，跳过", "错误": ""}
    params = _base_weather_params(float(city["latitude"]), float(city["longitude"]))
    params.update({
        "start_date": start.date().isoformat(), "end_date": end.date().isoformat(),
        "hourly": ",".join(cfg["hourly_variables"]), "daily": ",".join(cfg["daily_variables"]),
    })
    requested_dew = "dew_point_2m"
    context = {"city": name, "start_date": start.date(), "end_date": end.date()}
    try:
        payload, request_meta = _request_with_retry(params, context, stats, sleep_func)
    except NonRetryableAPIError as exc:
        if requested_dew in params["hourly"] and "dew" in str(exc).lower():
            params["hourly"] = params["hourly"].replace("dew_point_2m", "dewpoint_2m")
            payload, request_meta = _request_with_retry(params, context, stats, sleep_func)
        else:
            raise
    response_sha256 = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    hourly = _payload_to_frame(payload.get("hourly", {}), {"dewpoint_2m": "dew_point_2m"})
    daily = _payload_to_frame(payload.get("daily", {}))
    if hourly.empty:
        raise RuntimeError(f"{name} {start.date()}—{end.date()} 小时数据为空")
    raw_dir = DATA_DIR / "raw_api_cache" / city_slug(name)
    raw_path = raw_dir / f"{start:%Y%m%d}_{end:%Y%m%d}.json"
    write_json(raw_path, {"request": params, "request_metadata": request_meta, "response": payload})
    metadata = {
        "城市": name, "省份": city["省份"], "请求纬度": float(city["latitude"]), "请求经度": float(city["longitude"]),
        "API返回纬度": payload.get("latitude"), "API返回经度": payload.get("longitude"), "API返回海拔": payload.get("elevation"),
        "时区": payload.get("timezone", cfg["timezone"]), "数据模型": cfg["model"], "数据来源": "Open-Meteo Historical Weather API / ERA5-Land",
    }
    for key, value in metadata.items():
        hourly[key] = value
        if not daily.empty:
            daily[key] = value
    hourly_folder = DATA_DIR / "hourly_parquet" / city_slug(name)
    direct_daily_folder = DATA_DIR / "intermediate" / "api_daily" / city_slug(name)
    hourly_folder.mkdir(parents=True, exist_ok=True)
    direct_daily_folder.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for year, frame in hourly.groupby(hourly["time"].dt.year):
        path = hourly_folder / f"{int(year)}.parquet"
        frame.sort_values("time").to_parquet(path, index=False)
        files.append({"path": str(path.relative_to(DATA_DIR)), "sha256": sha256_file(path), "rows": len(frame)})
    if not daily.empty:
        for year, frame in daily.groupby(daily["time"].dt.year):
            frame.sort_values("time").to_parquet(direct_daily_folder / f"{int(year)}.parquet", index=False)
    meta = {
        "city": name, "province": city["省份"], "model": cfg["model"], "requested_start_date": start.date().isoformat(),
        "actual_end_date": hourly["time"].max().date().isoformat(), "requested_coordinate": [city["latitude"], city["longitude"]],
        "api_coordinate": [payload.get("latitude"), payload.get("longitude")], "api_elevation": payload.get("elevation"),
        "timezone": payload.get("timezone"), "requested_at": request_meta["requested_at"],
        "hourly_units": payload.get("hourly_units", {}), "daily_units": payload.get("daily_units", {}),
        "raw_cache": str(raw_path.relative_to(DATA_DIR)), "raw_cache_sha256": sha256_file(raw_path),
        "response_sha256": response_sha256, "parquet_files": files,
    }
    write_json(raw_dir / f"{start:%Y%m%d}_{end:%Y%m%d}_metadata.json", meta)
    append_records(DATA_DIR / "intermediate" / "download_result_history.parquet", [{
        "城市": name, "省份": city["省份"], "请求开始日期": start.date(), "请求结束日期": end.date(),
        "请求纬度": city["latitude"], "请求经度": city["longitude"], "API返回纬度": payload.get("latitude"),
        "API返回经度": payload.get("longitude"), "API返回海拔": payload.get("elevation"),
        "响应数据SHA256": response_sha256, "记录时间": request_meta["requested_at"],
    }])
    logger.info("下载完成 %s %s—%s：%d 小时", name, start.date(), end.date(), len(hourly))
    rate_limit_retries = int(request_meta.get("rate_limit_retries", 0))
    if stats is not None:
        stats.successful_chunks += 1
        if rate_limit_retries:
            stats.recovered_429_chunks += 1
    _sleep_after_success(stats, sleep_func, f"{name} {start.date()}—{end.date()} 保存成功后的主动限速")
    status = "429重试后成功" if rate_limit_retries else "成功"
    return {
        "城市": name, "开始日期": start.date(), "结束日期": end.date(), "状态": status, "错误": "",
        "429重试次数": rate_limit_retries,
    }


def _date_chunks(start: pd.Timestamp, end: pd.Timestamp, years: int):
    cursor = start
    while cursor <= end:
        chunk_end = min(pd.Timestamp(year=cursor.year + years - 1, month=12, day=31), end)
        yield cursor, chunk_end
        cursor = chunk_end + pd.Timedelta(days=1)


def _failed_manifest_rows() -> pd.DataFrame:
    path = DATA_DIR / "intermediate" / "download_manifest.parquet"
    if not path.exists():
        raise FileNotFoundError("没有历史下载失败清单，无法执行 --retry-failed；请先正常运行下载脚本")
    manifest = pd.read_parquet(path)
    if manifest.empty or "状态" not in manifest:
        return pd.DataFrame(columns=manifest.columns)
    return manifest[manifest["状态"].astype(str).eq("失败")].copy()


def _cached_latest_date() -> pd.Timestamp | None:
    metadata = read_json(DATA_DIR / "intermediate" / "latest_available_date.json", {})
    value = metadata.get("latest_available_date") if isinstance(metadata, dict) else None
    return pd.Timestamp(value) if value else None


def _build_retry_plan(
    coords: pd.DataFrame,
    failed: pd.DataFrame,
    start: pd.Timestamp,
    latest: pd.Timestamp,
    chunk_years: int,
) -> list[tuple[pd.Series, pd.Timestamp, pd.Timestamp]]:
    failed = failed.copy()
    failed["开始日期"] = pd.to_datetime(failed["开始日期"])
    failed["结束日期"] = pd.to_datetime(failed["结束日期"])
    plan: list[tuple[pd.Series, pd.Timestamp, pd.Timestamp]] = []
    for _, city in coords.iterrows():
        city_failed = failed[failed["城市"] == city["城市标准名称"]]
        if city_failed.empty:
            continue
        for chunk_start, chunk_end in _date_chunks(start, latest, chunk_years):
            overlaps = (
                (city_failed["开始日期"] <= chunk_end) &
                (city_failed["结束日期"] >= chunk_start)
            )
            if overlaps.any():
                plan.append((city, chunk_start, chunk_end))
    return plan


def _save_download_manifest(
    run_manifest: pd.DataFrame,
    retry_failed: bool,
    plan: list[tuple[pd.Series, pd.Timestamp, pd.Timestamp]],
) -> None:
    path = DATA_DIR / "intermediate" / "download_manifest.parquet"
    if not retry_failed or not path.exists():
        run_manifest.to_parquet(path, index=False)
        return
    previous = pd.read_parquet(path)
    if previous.empty:
        run_manifest.to_parquet(path, index=False)
        return
    keep = pd.Series(True, index=previous.index)
    previous_start = pd.to_datetime(previous["开始日期"])
    previous_end = pd.to_datetime(previous["结束日期"])
    for city, chunk_start, chunk_end in plan:
        replace = (
            previous["城市"].eq(city["城市标准名称"]) &
            previous["状态"].astype(str).eq("失败") &
            previous_start.le(chunk_end) & previous_end.ge(chunk_start)
        )
        keep &= ~replace
    combined = pd.concat([previous[keep], run_manifest], ignore_index=True, sort=False)
    combined.to_parquet(path, index=False)


def _print_download_summary(stats: DownloadRunStats) -> None:
    print("\n========== 历史天气下载摘要 ==========")
    print(f"成功时间块数量：{stats.successful_chunks}")
    print(f"缓存跳过数量：{stats.cached_skips}")
    print(f"429重试后成功数量：{stats.recovered_429_chunks}")
    print(f"最终失败时间块数量：{len(stats.final_failures)}")
    print("最终失败时间块列表：")
    if stats.final_failures:
        for row in stats.final_failures:
            print(f"  {row['城市']} {row['开始日期']}—{row['结束日期']}：{row['错误']}")
    else:
        print("  无")
    print(f"请求总数：{stats.request_total}")
    print(f"429出现次数：{stats.http_429_count}")
    print(f"总等待时间：{stats.total_wait_seconds:.2f}秒")


def download_all_weather(force: bool = False, retry_failed: bool = False) -> pd.DataFrame:
    if force and retry_failed:
        raise ValueError("--force 与 --retry-failed 不能同时使用")
    cfg = load_config()
    logger = setup_logging()
    stats = DownloadRunStats()
    coord_path = DATA_DIR / "intermediate" / "city_coordinates.parquet"
    require_file(coord_path, "python scripts/01_geocode_cities.py")
    coords = pd.read_parquet(coord_path)
    state_path = DATA_DIR / "intermediate" / "geocoding_state.parquet"
    geocoding_state = pd.read_parquet(state_path) if state_path.exists() else coords
    unresolved = geocoding_state[
        geocoding_state["latitude"].isna() | geocoding_state["longitude"].isna()
    ]
    if not unresolved.empty:
        status = unresolved.get("匹配置信状态", pd.Series("", index=unresolved.index)).astype(str)
        request_failed = unresolved[status.str.contains("请求失败|网络失败", na=False)]
        no_candidates = unresolved[status.eq("所有查询名称均无候选结果")]
        manual = unresolved[~unresolved.index.isin(request_failed.index.union(no_candidates.index))]
        messages = []
        if not request_failed.empty:
            names = "、".join(request_failed["城市标准名称"].tolist())
            messages.append(
                f"以下城市是地理编码网络请求失败，不是坐标歧义：{names}。"
                "请稍后运行 python scripts/01_geocode_cities.py --retry-failed，无需填写人工经纬度。"
            )
        if not no_candidates.empty:
            names = "、".join(no_candidates["城市标准名称"].tolist())
            messages.append(
                f"以下城市的全部标准名和别名查询均无候选：{names}。"
                "请运行 python scripts/01_geocode_cities.py --retry-failed 重新请求；空结果不会写入正式坐标缓存。"
            )
        if not manual.empty:
            names = "、".join(manual["城市标准名称"].tolist())
            messages.append(
                f"以下城市的API请求已成功，但候选无法唯一确认：{names}。"
                "请核验候选结果后再决定是否填写 city_coordinate_overrides.yaml。"
            )
        raise RuntimeError(" ".join(messages))
    start = pd.Timestamp(cfg["data_start_date"])
    chunk_years = int(cfg["request_chunk_years"])
    if chunk_years != 5:
        raise ValueError(f"request_chunk_years 必须保持为5，当前为 {chunk_years}")
    if retry_failed:
        failed = _failed_manifest_rows()
        if failed.empty:
            _print_download_summary(stats)
            return pd.DataFrame(columns=["城市", "开始日期", "结束日期", "状态", "错误"])
        latest = _cached_latest_date()
        if latest is None:
            try:
                latest = determine_latest_available_date(stats=stats)
            except Exception as exc:
                stats.final_failures.append({
                    "城市": "LATEST_AVAILABLE_DATE探测", "开始日期": "", "结束日期": "", "错误": str(exc),
                })
                _print_download_summary(stats)
                raise
        plan = _build_retry_plan(coords, failed, start, latest, chunk_years)
    else:
        try:
            latest = determine_latest_available_date(stats=stats)
        except Exception as exc:
            stats.final_failures.append({
                "城市": "LATEST_AVAILABLE_DATE探测", "开始日期": "", "结束日期": "", "错误": str(exc),
            })
            _print_download_summary(stats)
            raise
        plan = [
            (city, chunk_start, chunk_end)
            for _, city in coords.iterrows()
            for chunk_start, chunk_end in _date_chunks(start, latest, chunk_years)
        ]
    rows: list[dict[str, Any]] = []
    for city, chunk_start, chunk_end in plan:
        requests_before = stats.request_total
        rate_limits_before = stats.http_429_count
        wait_before = stats.total_wait_seconds
        try:
            result = download_weather_chunk(city, chunk_start, chunk_end, force=force, stats=stats)
            result["本块请求次数"] = stats.request_total - requests_before
            result["本块429出现次数"] = stats.http_429_count - rate_limits_before
            result["本块等待秒数"] = stats.total_wait_seconds - wait_before
            rows.append(result)
        except Exception as exc:
            logger.exception("下载失败：%s %s—%s", city["城市标准名称"], chunk_start.date(), chunk_end.date())
            failure = {
                "城市": city["城市标准名称"], "开始日期": chunk_start.date(), "结束日期": chunk_end.date(),
                "状态": "失败", "错误": str(exc),
                "本块请求次数": stats.request_total - requests_before,
                "本块429出现次数": stats.http_429_count - rate_limits_before,
                "本块等待秒数": stats.total_wait_seconds - wait_before,
            }
            rows.append(failure)
            stats.final_failures.append(failure)
    manifest = pd.DataFrame(rows)
    _save_download_manifest(manifest, retry_failed, plan)
    _print_download_summary(stats)
    return manifest
