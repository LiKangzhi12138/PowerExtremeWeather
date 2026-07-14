"""独立的 Copernicus CDS ERA5 强对流代理事件流程。

该模块不读取或写入原 Open-Meteo 小时、日度、阈值或事件目录。强对流代理的
核心依据是 ERA5 小时降水、10 m U/V 风分量和 10 m 阵风；它不识别雷暴、冰雹、
龙卷或任何已确认灾害。
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import logging
import math
import random
import shutil
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
import requests
import yaml

from project_utils import (
    CONFIG_DIR,
    DATA_DIR,
    ROOT,
    city_slug,
    get_city_records,
    latest_available_date_from_metadata,
    load_config,
    write_json,
)


SC_ROOT = DATA_DIR / "strong_convection"
SC_DIRS = {
    "raw": SC_ROOT / "raw_era5",
    "hourly": SC_ROOT / "hourly",
    "daily": SC_ROOT / "daily",
    "thresholds": SC_ROOT / "thresholds",
    "events": SC_ROOT / "events",
    "matching": SC_ROOT / "matching",
    "quality": SC_ROOT / "quality",
    "logs": SC_ROOT / "logs",
    "metadata": SC_ROOT / "metadata",
}

CORE_COLUMNS = ["precipitation_mm", "u10_ms", "v10_ms", "gust_ms"]
DAILY_INDICATORS = [
    "max_1h_precip_mm",
    "max_3h_precip_mm",
    "daily_precip_mm",
    "max_wind_speed_10m_ms",
    "max_wind_gust_10m_ms",
]
PRECIP_INDICATORS = {"max_1h_precip_mm", "max_3h_precip_mm", "daily_precip_mm"}
WIND_INDICATORS = {"max_wind_speed_10m_ms", "max_wind_gust_10m_ms"}
CORE_REQUEST_NAMES = [
    "total_precipitation",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "instantaneous_10m_wind_gust",
]
EVENT_WINDOW_COLUMNS = [
    "event_id", "threshold_version", "city", "province", "start_date", "end_date", "duration_days", "event_days",
    "event_level", "event_type", "strict_compound_days", "same_day_compound_days",
    "peak_1h_precip_mm", "peak_1h_precip_time", "peak_3h_precip_mm", "peak_3h_precip_time", "peak_daily_precip_mm",
    "peak_wind_speed_10m_ms", "peak_wind_speed_time", "peak_wind_gust_10m_ms", "peak_wind_gust_time",
    "max_precip_q95_ratio", "max_precip_q99_ratio", "max_wind_q95_ratio", "max_wind_q99_ratio",
    "data_source", "method_version", "note",
]
MATCH_COLUMNS = [
    "event_id", "threshold_version", "city", "province", "start_date", "end_date", "event_level", "event_type",
    "object_type", "object_name", "endpoint_role", "matching_status", "confirmed_operational_impact", "confirmed_fault", "evidence",
]

# CDS NetCDF/GRIB short names vary by server-side conversion.  These aliases are
# used only to read the returned file; the request names remain documented CDS names.
VARIABLE_ALIASES: dict[str, tuple[str, ...]] = {
    "precipitation_mm": ("total_precipitation", "tp"),
    "u10_ms": ("10m_u_component_of_wind", "u10"),
    "v10_ms": ("10m_v_component_of_wind", "v10"),
    "gust_ms": (
        "instantaneous_10m_wind_gust", "i10fg", "10m_wind_gust_since_previous_post_processing", "10fg", "fg10",
    ),
    "cape_jkg": ("convective_available_potential_energy", "cape"),
    "convective_precipitation_mm": ("convective_precipitation", "cp"),
}


@dataclass(frozen=True)
class City:
    name: str
    province: str
    latitude: float
    longitude: float
    place_type: str
    associations: str


@dataclass
class RunOptions:
    resume: bool = True
    force: bool = False
    city: str | None = None
    start_date: pd.Timestamp | None = None
    end_date: pd.Timestamp | None = None
    baseline_only: bool = False
    research_only: bool = False
    years: tuple[int, ...] = ()
    months: tuple[int, ...] = ()
    variable_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class RequestTask:
    """One atomic, cacheable CDS request. All times are inclusive UTC hours."""

    request_id: str
    parent_request_id: str | None
    split_level: int
    dataset: str
    product_type: str
    group_id: str
    variables: tuple[str, ...]
    start_utc: str
    end_utc: str
    area: tuple[float, float, float, float]  # north, west, south, east
    data_format: str
    download_format: str
    cache_key: str
    target_file: str
    scope: str = "regional"
    city_names: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.start_utc)

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.end_utc)


class CDSError(RuntimeError):
    def __init__(self, error_type: str, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.error_type = error_type
        self.status_code = status_code


def ensure_sc_directories() -> None:
    for path in SC_DIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def setup_sc_logging() -> logging.Logger:
    ensure_sc_directories()
    logger = logging.getLogger("strong_convection_pipeline")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    try:
        file_handler = logging.FileHandler(SC_DIRS["logs"] / "strong_convection_pipeline.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except PermissionError:
        # A user may have the prior log open in Excel/editor on Windows. Do not make a
        # read-only --plan fail; retain console logging. In a normal user runtime the
        # primary path is used; this also tolerates a restricted test sandbox.
        logger.addHandler(logging.NullHandler())
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def load_sc_config() -> dict[str, Any]:
    with (CONFIG_DIR / "strong_convection.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _to_timestamp(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value).tz_localize(None) if pd.Timestamp(value).tzinfo else pd.Timestamp(value)


def _date_range_from_project(options: RunOptions, cfg: dict[str, Any], sc_cfg: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    if options.baseline_only and options.research_only:
        raise ValueError("--baseline-only 与 --research-only 不能同时使用")
    start = options.start_date or pd.Timestamp(cfg["data_start_date"])
    latest = latest_available_date_from_metadata()
    safe_cds_end = pd.Timestamp.now(tz=sc_cfg["timezone"]).normalize().tz_localize(None) - pd.Timedelta(days=6)
    if options.end_date is not None:
        end = options.end_date
    elif latest is not None:
        end = min(latest, safe_cds_end)
    else:
        end = safe_cds_end
    if options.baseline_only:
        start, end = pd.Timestamp(sc_cfg["baseline_start"]), pd.Timestamp(sc_cfg["baseline_end"])
    elif options.research_only:
        start = pd.Timestamp(cfg["event_start_date"])
    if end < start:
        raise ValueError(f"无有效研究期：{start.date()} 至 {end.date()}")
    return start.normalize(), end.normalize()


def load_confirmed_cities(selected: str | None = None) -> list[City]:
    """复用已确认坐标和已有城市—通道映射，不触发任何地理编码请求。"""
    coord_path = DATA_DIR / "intermediate" / "city_coordinates.parquet"
    if not coord_path.exists():
        raise FileNotFoundError("缺少已确认城市坐标 data/intermediate/city_coordinates.parquet；请先完成原项目地理编码。")
    coords = pd.read_parquet(coord_path)
    required = {"城市标准名称", "省份", "latitude", "longitude"}
    if not required.issubset(coords.columns):
        raise ValueError(f"已确认坐标表缺少字段：{sorted(required - set(coords.columns))}")
    cities_cfg = load_config()
    records = {r["城市标准名称"]: r for r in get_city_records(cities_cfg)}
    rows = coords.dropna(subset=["latitude", "longitude"]).drop_duplicates("城市标准名称")
    cities = [
        City(
            name=str(row["城市标准名称"]),
            province=str(row["省份"]),
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            place_type=str(records.get(row["城市标准名称"], {}).get("地点类型", "")),
            associations=str(records.get(row["城市标准名称"], {}).get("关联通道或线路", "")),
        )
        for _, row in rows.iterrows()
    ]
    if selected:
        needle = selected.strip().casefold().removesuffix("市")
        cities = [city for city in cities if city.name.casefold().removesuffix("市") == needle]
        if not cities:
            raise ValueError(f"--city={selected} 不在已确认城市坐标中")
    return sorted(cities, key=lambda city: (city.province, city.name))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return radius_km * 2 * math.asin(math.sqrt(a))


def _cds_access_status() -> dict[str, Any]:
    import importlib.util

    config_paths = [Path.home() / ".cdsapirc", ROOT / ".cdsapirc"]
    return {
        "checked_at": datetime.now().astimezone().isoformat(),
        "cdsapi_installed": importlib.util.find_spec("cdsapi") is not None,
        "xarray_installed": importlib.util.find_spec("xarray") is not None,
        "netcdf4_installed": importlib.util.find_spec("netCDF4") is not None,
        "cdsapirc_paths_found": [str(path) for path in config_paths if path.exists()],
    }


def check_access(logger: logging.Logger) -> bool:
    status = _cds_access_status()
    status["dataset_intended"] = "reanalysis-era5-single-levels"
    status["core_variables"] = CORE_REQUEST_NAMES
    ready = bool(status["cdsapi_installed"] and status["xarray_installed"] and status["netcdf4_installed"] and status["cdsapirc_paths_found"])
    status["ready_for_cds_request"] = ready
    status["next_action"] = (
        "可执行 --probe。" if ready else "请安装 requirements.txt 中依赖，并在用户目录创建 .cdsapirc 后再执行 --probe。"
    )
    write_json(SC_DIRS["metadata"] / "cds_access_check.json", status)
    logger.info("CDS 访问检查：cdsapi=%s, xarray=%s, netCDF4=%s, .cdsapirc=%s", status["cdsapi_installed"], status["xarray_installed"], status["netcdf4_installed"], bool(status["cdsapirc_paths_found"]))
    if not ready:
        logger.error("CDS 环境未就绪：%s", status["next_action"])
    return ready


def select_dataset(sc_cfg: dict[str, Any], logger: logging.Logger) -> tuple[str, dict[str, Any]]:
    """固定正式资料集，避免自动切换到不含阵风的 time-series 子集。"""
    selection = {
        "selected_dataset": sc_cfg["dataset"],
        "product_type": sc_cfg["product_type"],
        "required_core_variables": CORE_REQUEST_NAMES,
        "selection_reason": "正式核心变量统一从 ERA5 single-levels 下载；不自动切换 time-series 子集。",
        "checked_at": datetime.now().astimezone().isoformat(),
    }
    write_json(SC_DIRS["metadata"] / "dataset_selection.json", selection)
    logger.info("正式 CDS 数据集：%s", selection["selected_dataset"])
    return str(selection["selected_dataset"]), selection


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _config_hash(sc_cfg: dict[str, Any]) -> str:
    return _sha256_text(_canonical_json(sc_cfg))


def _cities_hash(cities: Sequence[City]) -> str:
    return _sha256_text(_canonical_json([asdict(city) for city in cities]))


def _as_utc_hour(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC").floor("h")
    return stamp.tz_convert("UTC").floor("h")


def _validate_area(area: Sequence[float], *, probe: bool = False) -> tuple[float, float, float, float]:
    if len(area) != 4:
        raise ValueError("CDS area 必须为 [north, west, south, east]")
    north, west, south, east = map(float, area)
    if not (north > south and east > west):
        raise ValueError(f"CDS area 顺序或范围非法：{area}；必须为 north > south、east > west")
    if not (15 <= south <= 55 and 15 <= north <= 55 and 70 <= west <= 140 and 70 <= east <= 140):
        raise ValueError(f"CDS area 不在中国研究区合理范围：{area}")
    if probe and (north - south > 1 or east - west > 1):
        raise ValueError(f"武汉 probe area 跨度超过 1°：{area}")
    return north, west, south, east


def _probe_area(city: City, sc_cfg: dict[str, Any]) -> tuple[float, float, float, float]:
    half = float(sc_cfg["probe"]["area_half_width_deg"])
    return _validate_area((city.latitude + half, city.longitude - half, city.latitude - half, city.longitude + half), probe=True)


def _regional_area(cities: Sequence[City], sc_cfg: dict[str, Any]) -> tuple[float, float, float, float]:
    if not cities:
        raise ValueError("没有已确认城市，无法建立区域下载框")
    margin = float(sc_cfg["regional_download"]["margin_deg"])
    return _validate_area((
        max(city.latitude for city in cities) + margin,
        min(city.longitude for city in cities) - margin,
        min(city.latitude for city in cities) - margin,
        max(city.longitude for city in cities) + margin,
    ))


def _estimated_grid_count(area: Sequence[float], resolution_deg: float = 0.25) -> int:
    north, west, south, east = area
    return max(1, math.ceil((north - south) / resolution_deg) + 1) * max(1, math.ceil((east - west) / resolution_deg) + 1)


def _dates_and_hours_for_interval(start: pd.Timestamp, end: pd.Timestamp) -> tuple[list[str], list[str]]:
    """Return exact request dimensions; caller guarantees the interval lies in one UTC day/month request."""
    if start.year != end.year or start.month != end.month:
        raise ValueError("一个 CDS 原子任务不得跨月份")
    dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    if len(dates) > 1 and (start.hour != 0 or end.hour != 23):
        raise ValueError("跨多日的部分小时区间必须按自然日拆分，避免日期—小时笛卡尔积")
    hours = list(range(24)) if len(dates) > 1 else list(range(start.hour, end.hour + 1))
    return [f"{date.day:02d}" for date in dates], [f"{hour:02d}:00" for hour in hours]


def _task_cache_key(
    *, dataset: str, product_type: str, group_id: str, variables: Sequence[str], start: pd.Timestamp,
    end: pd.Timestamp, area: Sequence[float], sc_cfg: dict[str, Any], scope: str, city_names: Sequence[str],
) -> str:
    return _sha256_text(_canonical_json({
        "dataset": dataset, "product_type": product_type, "group": group_id, "variables": list(variables),
        "start_utc": start.isoformat(), "end_utc": end.isoformat(), "area": list(area),
        "data_format": sc_cfg["data_format"], "download_format": sc_cfg["download_format"],
        "dataset_version": sc_cfg["dataset_version"], "method_version": sc_cfg["method_version"],
        "config_hash": _config_hash(sc_cfg), "scope": scope, "city_names": list(city_names),
    }))


def _new_task(
    start: Any, end: Any, area: Sequence[float], group_id: str, variables: Sequence[str], sc_cfg: dict[str, Any],
    *, parent_request_id: str | None = None, split_level: int = 0, scope: str = "regional", city_names: Sequence[str] = (),
) -> RequestTask:
    start_utc, end_utc = _as_utc_hour(start), _as_utc_hour(end)
    if end_utc < start_utc:
        raise ValueError("CDS 请求结束时间早于开始时间")
    area = _validate_area(area, probe=scope == "probe")
    _dates_and_hours_for_interval(start_utc, end_utc)
    dataset = str(sc_cfg["dataset"])
    product_type = str(sc_cfg["product_type"])
    key = _task_cache_key(
        dataset=dataset, product_type=product_type, group_id=group_id, variables=variables,
        start=start_utc, end=end_utc, area=area, sc_cfg=sc_cfg, scope=scope, city_names=city_names,
    )
    request_id = f"sc_{start_utc:%Y%m%d%H}_{group_id}_{key}"
    target = SC_DIRS["raw"] / scope / f"{start_utc:%Y}" / f"{request_id}.nc"
    return RequestTask(
        request_id=request_id, parent_request_id=parent_request_id, split_level=split_level,
        dataset=dataset, product_type=product_type, group_id=group_id, variables=tuple(variables),
        start_utc=start_utc.isoformat(), end_utc=end_utc.isoformat(), area=tuple(area),
        data_format=str(sc_cfg["data_format"]), download_format=str(sc_cfg["download_format"]),
        cache_key=key, target_file=str(target.relative_to(SC_ROOT)), scope=scope, city_names=tuple(city_names),
        metadata={"config_hash": _config_hash(sc_cfg)},
    )


def _tasks_for_interval(
    start: Any, end: Any, area: Sequence[float], group_id: str, variables: Sequence[str], sc_cfg: dict[str, Any],
    *, parent_request_id: str | None = None, split_level: int = 0, scope: str = "regional", city_names: Sequence[str] = (),
) -> list[RequestTask]:
    """Build monthly full-day tasks, splitting partial month edges by UTC day for exact hour selections."""
    start_utc, end_utc = _as_utc_hour(start), _as_utc_hour(end)
    tasks: list[RequestTask] = []
    month = start_utc.replace(day=1, hour=0)
    while month <= end_utc:
        month_end = (month + pd.offsets.MonthEnd(0)).replace(hour=23)
        segment_start, segment_end = max(start_utc, month), min(end_utc, month_end)
        full_month = segment_start == month and segment_end == month_end
        if full_month:
            tasks.append(_new_task(segment_start, segment_end, area, group_id, variables, sc_cfg, parent_request_id=parent_request_id, split_level=split_level, scope=scope, city_names=city_names))
        else:
            for day in pd.date_range(segment_start.normalize(), segment_end.normalize(), freq="D"):
                day_start = max(segment_start, day.tz_localize("UTC") if day.tzinfo is None else day)
                day_end = min(segment_end, day_start.normalize() + pd.Timedelta(hours=23))
                tasks.append(_new_task(day_start, day_end, area, group_id, variables, sc_cfg, parent_request_id=parent_request_id, split_level=split_level, scope=scope, city_names=city_names))
        month = (month + pd.offsets.MonthBegin(1)).replace(hour=0)
    return tasks


def _union_intervals(intervals: Sequence[tuple[pd.Timestamp, pd.Timestamp]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    ordered = sorted((start.normalize(), end.normalize()) for start, end in intervals if end >= start)
    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1] + pd.Timedelta(days=1):
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _formal_intervals(options: RunOptions, cfg: dict[str, Any], sc_cfg: dict[str, Any]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    latest = latest_available_date_from_metadata()
    safe_end = pd.Timestamp.now(tz=sc_cfg["timezone"]).normalize().tz_localize(None) - pd.Timedelta(days=6)
    if options.end_date is not None:
        end = options.end_date.normalize()
    elif latest is not None:
        end = min(latest.normalize(), safe_end)
    else:
        end = safe_end
    baseline = (pd.Timestamp(sc_cfg["baseline_start"]), pd.Timestamp(sc_cfg["baseline_end"]))
    research = (pd.Timestamp(cfg["event_start_date"]), end)
    intervals = [baseline] if options.baseline_only else [research] if options.research_only else [baseline, research]
    if options.start_date is not None:
        intervals = [(max(start, options.start_date), end_) for start, end_ in intervals]
    return _union_intervals(intervals)


def _selected_variable_groups(sc_cfg: dict[str, Any], selected: Sequence[str] = ()) -> dict[str, list[str]]:
    groups = {str(name): list(values) for name, values in sc_cfg["variable_groups"].items()}
    if not selected:
        return groups
    unknown = sorted(set(selected) - set(groups))
    if unknown:
        raise ValueError(f"未知 variable group：{unknown}")
    return {name: groups[name] for name in selected}


def build_download_plan(options: RunOptions, *, probe: bool = False, probe_stage: int = 0) -> list[RequestTask]:
    cfg, sc_cfg = load_config(), load_sc_config()
    cities = load_confirmed_cities(options.city)
    if probe:
        city = load_confirmed_cities(options.city or sc_cfg["probe"]["city"])[0]
        local_start = pd.Timestamp(sc_cfg["probe"]["local_start_date"]).tz_localize(sc_cfg["timezone"])
        local_end = (pd.Timestamp(sc_cfg["probe"]["local_end_date"]) + pd.Timedelta(days=1)).tz_localize(sc_cfg["timezone"]) - pd.Timedelta(hours=1)
        # Include two antecedent local hours so the first target-day 3-hour rolling window is auditable.
        start_utc, end_utc = local_start.tz_convert("UTC") - pd.Timedelta(hours=2), local_end.tz_convert("UTC")
        area, scope = _probe_area(city, sc_cfg), "probe"
        groups = _selected_variable_groups(sc_cfg)
        if probe_stage == 1:
            start_utc = local_start.tz_convert("UTC")
            end_utc = start_utc
            groups = {"connectivity": [sc_cfg["core_variables"]["total_precipitation"]]}
        tasks = [
            task for group_id, variables in groups.items()
            for task in _tasks_for_interval(start_utc, end_utc, area, group_id, variables, sc_cfg, scope=scope, city_names=[city.name])
        ]
    else:
        area = _regional_area(cities, sc_cfg)
        groups = _selected_variable_groups(sc_cfg, options.variable_groups)
        tasks = [
            task for start, end in _formal_intervals(options, cfg, sc_cfg)
            for group_id, variables in groups.items()
            for task in _tasks_for_interval(start, end + pd.Timedelta(hours=23), area, group_id, variables, sc_cfg, scope="regional", city_names=[city.name for city in cities])
        ]
    if options.years:
        tasks = [task for task in tasks if task.start.year in options.years]
    if options.months:
        tasks = [task for task in tasks if task.start.month in options.months]
    return sorted(tasks, key=lambda task: (task.start, task.group_id, task.request_id))


def task_to_request(task: RequestTask) -> dict[str, Any]:
    days, hours = _dates_and_hours_for_interval(task.start, task.end)
    return {
        "product_type": [task.product_type], "variable": list(task.variables),
        "year": [f"{task.start.year:04d}"], "month": [f"{task.start.month:02d}"],
        "day": days, "time": hours, "area": list(task.area),
        "data_format": task.data_format, "download_format": task.download_format,
    }


def task_summary(task: RequestTask) -> dict[str, Any]:
    request = task_to_request(task)
    day_count, hour_count = len(request["day"]), len(request["time"])
    grid_count = _estimated_grid_count(task.area)
    return {
        "request_id": task.request_id, "parent_request_id": task.parent_request_id, "split_level": task.split_level,
        "dataset": task.dataset, "product_type": task.product_type, "group_id": task.group_id, "variables": list(task.variables),
        "start_datetime": task.start.isoformat(), "end_datetime": task.end.isoformat(),
        "year": request["year"], "month": request["month"], "days": request["day"], "hours": request["time"],
        "area": request["area"], "data_format": task.data_format, "download_format": task.download_format,
        "variable_count": len(task.variables), "day_count": day_count, "hour_count": hour_count,
        "estimated_fields": len(task.variables) * day_count * hour_count,
        "estimated_spatial_grid_points": grid_count,
        "estimated_field_grid_cells": len(task.variables) * day_count * hour_count * grid_count,
        "target_file": task.target_file, "cache_key": task.cache_key, "scope": task.scope,
    }


def write_download_plan(tasks: Sequence[RequestTask], *, probe: bool, logger: logging.Logger) -> Path:
    payload = {
        "created_at": datetime.now().astimezone().isoformat(), "kind": "probe" if probe else "formal_download",
        "task_count": len(tasks), "estimated_fields_total": sum(task_summary(task)["estimated_fields"] for task in tasks),
        "tasks": [task_summary(task) for task in tasks],
    }
    path = SC_DIRS["metadata"] / "download_plan.json"
    write_json(path, payload)
    logger.info("%s 请求计划：%d 个原子任务，预计字段数 %d", "Probe" if probe else "正式下载", len(tasks), payload["estimated_fields_total"])
    for summary in payload["tasks"]:
        logger.info("计划 %s | %s | %s—%s | vars=%s | days=%d hours=%d | area=%s | fields=%d", summary["request_id"], summary["dataset"], summary["start_datetime"], summary["end_datetime"], ",".join(summary["variables"]), summary["day_count"], summary["hour_count"], summary["area"], summary["estimated_fields"])
    return path


def classify_cds_error(exception: BaseException) -> str:
    message = str(exception).casefold()
    status = getattr(getattr(exception, "response", None), "status_code", None)
    if status is None:
        status = getattr(exception, "status_code", None)
    too_large = ("cost limits exceeded", "request is too large", "reduce your selection", "fields limit exceeded", "request exceeds limit", "maximum request size", "too many items")
    if any(token in message for token in too_large):
        return "request_too_large"
    if status == 401 or "authentication" in message or "unauthori" in message or "invalid token" in message:
        return "authentication_error"
    if status == 403 or "forbidden" in message or "licence" in message or "license" in message or "terms of use" in message or "not authorised" in message:
        return "licence_error"
    if "variable" in message and any(token in message for token in ("not available", "invalid", "unknown", "does not exist")):
        return "variable_not_available"
    if status == 429 or "too many requests" in message or "rate limit" in message:
        return "rate_limit"
    if status in {500, 502, 503, 504} or "temporarily unavailable" in message or "internal server" in message:
        return "transient_server_error"
    if isinstance(exception, (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.SSLError)) or any(token in message for token in ("timeout", "connection reset", "name resolution", "dns", "temporarily failed")):
        return "network_error"
    if isinstance(exception, (OSError, zipfile.BadZipFile)) or "netcdf" in message or "disk" in message:
        return "local_file_error"
    if status == 400 or "invalid request" in message or "invalid date" in message or "area" in message:
        return "invalid_request"
    return "unknown_error"


def _manifest_path(name: str) -> Path:
    return SC_DIRS["metadata"] / name


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_canonical_json(row) + "\n")


def _task_target(task: RequestTask) -> Path:
    return SC_ROOT / task.target_file


def _task_ok_path(task: RequestTask) -> Path:
    return _task_target(task).with_suffix(".ok.json")


def _candidate_data_var(dataset: Any, aliases: Sequence[str]) -> str | None:
    lower = {name.casefold(): name for name in dataset.data_vars}
    for alias in aliases:
        if alias.casefold() in lower:
            return lower[alias.casefold()]
    # CDS conversions sometimes prefix/append a convention name; retain a strict alias containment fallback.
    for alias in aliases:
        for name in dataset.data_vars:
            if alias.casefold() in name.casefold() or name.casefold() in alias.casefold():
                return name
    return None


def _coordinate_name(dataset: Any, candidates: Sequence[str]) -> str | None:
    lower = {name.casefold(): name for name in dataset.coords}
    for candidate in candidates:
        if candidate.casefold() in lower:
            return lower[candidate.casefold()]
    return None


def _select_nearest_grid(data_array: Any, city: City) -> tuple[Any, float, float]:
    lat_name = _coordinate_name(data_array.to_dataset(name="value"), ("latitude", "lat"))
    lon_name = _coordinate_name(data_array.to_dataset(name="value"), ("longitude", "lon"))
    if not lat_name or not lon_name:
        raise ValueError("CDS 返回文件缺少 latitude/longitude 坐标")
    lon_values = np.asarray(data_array[lon_name].values, dtype=float)
    target_lon = city.longitude
    if np.nanmax(lon_values) > 180 and target_lon < 0:
        target_lon += 360
    selected = data_array.sel({lat_name: city.latitude, lon_name: target_lon}, method="nearest")
    return selected, float(selected[lat_name].item()), float(selected[lon_name].item())


def _normalise_time_series(data_array: Any, city: City, target_column: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read one CDS NetCDF data array at nearest grid point into valid-time rows."""
    selected, grid_lat, grid_lon = _select_nearest_grid(data_array, city)
    raw = selected.to_dataframe(name=target_column).reset_index()
    time_columns = [column for column in raw.columns if column.casefold() in {"valid_time", "time"}]
    if not time_columns:
        raise ValueError(f"变量 {target_column} 缺少 time/valid_time 坐标")
    valid_col = "valid_time" if "valid_time" in raw.columns else time_columns[0]
    raw["time_utc"] = pd.to_datetime(raw[valid_col], utc=True, errors="coerce")
    raw = raw.dropna(subset=["time_utc"])
    if "forecast_reference_time" in raw.columns:
        raw["forecast_reference_time"] = pd.to_datetime(raw["forecast_reference_time"], utc=True, errors="coerce")
    elif "time" in raw.columns and valid_col != "time" and "step" in raw.columns:
        raw["forecast_reference_time"] = pd.to_datetime(raw["time"], utc=True, errors="coerce")
    else:
        raw["forecast_reference_time"] = pd.NaT
    if "step" in raw.columns:
        step = pd.to_timedelta(raw["step"], errors="coerce")
        raw["step_hours"] = step.dt.total_seconds() / 3600.0
    else:
        raw["step_hours"] = np.nan
    keep = ["time_utc", "forecast_reference_time", "step_hours", target_column]
    metadata = {
        "grid_latitude": grid_lat,
        "grid_longitude": grid_lon,
        "units": str(data_array.attrs.get("units", "")),
        "long_name": str(data_array.attrs.get("long_name", "")),
        "cell_methods": str(data_array.attrs.get("cell_methods", "")),
        "step_type": str(data_array.attrs.get("GRIB_stepType", data_array.attrs.get("stepType", ""))),
        "data_type": str(data_array.attrs.get("GRIB_dataType", data_array.attrs.get("dataType", ""))),
        "grib_name": str(data_array.attrs.get("GRIB_name", data_array.attrs.get("long_name", ""))),
        "source_dimensions": list(data_array.dims),
        "has_valid_time": "valid_time" in raw.columns,
        "has_forecast_reference_time": raw["forecast_reference_time"].notna().any(),
        "has_step": raw["step_hours"].notna().any(),
    }
    return raw[keep].sort_values("time_utc").reset_index(drop=True), metadata


def _precipitation_to_mm_factor(source_unit: str) -> tuple[float, str]:
    normalized = source_unit.strip().casefold().replace(" ", "")
    if normalized in {"m", "metre", "metres", "meter", "meters"}:
        return 1000.0, "m→mm（乘以 1000）"
    if normalized in {"mm", "millimetre", "millimetres", "millimeter", "millimeters"}:
        return 1.0, "已为 mm（不转换）"
    raise ValueError(f"无法确认 total_precipitation 单位 {source_unit!r}；为避免错误求和而停止处理")


def _deaccumulate_precipitation(
    frame: pd.DataFrame, tolerance_mm: float, source_unit: str, source_metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Convert metres to hourly mm and de-accumulate only when forecast steps prove cumulative values.

    ERA5 HRES accumulations are normally one-hour amounts for the previous post-processing
    interval. If the returned NetCDF exposes a forecast reference plus increasing steps, values
    are differenced within each forecast. Otherwise no blind differencing is applied.
    """
    out = frame.copy()
    factor, unit_method = _precipitation_to_mm_factor(source_unit)
    values = pd.to_numeric(out["precipitation_mm"], errors="coerce") * factor
    has_groups = out["forecast_reference_time"].notna().any() and out["step_hours"].notna().any()
    should_difference = False
    if has_groups:
        varying = out.dropna(subset=["forecast_reference_time", "step_hours"]).groupby("forecast_reference_time")["step_hours"].nunique()
        should_difference = bool((varying > 1).any())
    if should_difference:
        ordered = out.assign(_value_mm=values).sort_values(["forecast_reference_time", "step_hours", "time_utc"])
        diffed = ordered.groupby("forecast_reference_time", dropna=False)["_value_mm"].diff()
        first = ordered.groupby("forecast_reference_time", dropna=False).cumcount().eq(0)
        # Step 0 is an initialization accumulation and is not a valid preceding-hour amount.
        # If a complete forecast sequence begins at step 1, its first value is the amount
        # accumulated over that first post-processing interval and must be retained.
        first_value = ordered["_value_mm"].where(ordered["step_hours"].ge(1), np.nan)
        ordered["precipitation_mm"] = diffed.where(~first, first_value)
        out = ordered.sort_values("time_utc").drop(columns="_value_mm")
        method = f"{unit_method}；forecast_reference_time 内按 step 差分；step 首项置为 NaN"
    else:
        out["precipitation_mm"] = values
        method = f"{unit_method}；CDS 返回为逐小时前一后处理时段累积；未再次累加或差分"
    if not should_difference:
        metadata = source_metadata or {}
        step_type = str(metadata.get("step_type", "")).casefold()
        data_type = str(metadata.get("data_type", "")).casefold()
        times = pd.to_datetime(out["time_utc"], utc=True, errors="coerce").sort_values()
        hourly_valid_time = len(times) >= 2 and bool((times.diff().dropna() == pd.Timedelta(hours=1)).all())
        direct_hourly = bool("accum" in step_type and hourly_valid_time and not has_groups)
        if source_metadata is not None and not direct_hourly:
            raise ValueError(
                "总降水时间语义不足以确认：需要逐小时 valid_time、GRIB_stepType=accum，"
                "或同一 forecast_reference_time 下递增 step 的明确累计序列；拒绝凭猜测继续。"
            )
        method = (
            f"{unit_method}；未差分。判断依据：GRIB_stepType={step_type or '未提供'}、"
            f"GRIB_dataType={data_type or '未提供'}、valid_time 连续逐小时；"
            "ERA5 single-levels hourly total precipitation 作为对应有效时刻前一小时累计量处理。"
        )
    tiny_negative = out["precipitation_mm"].lt(0) & out["precipitation_mm"].ge(-abs(tolerance_mm))
    out.loc[tiny_negative, "precipitation_mm"] = 0.0
    out["tiny_negative_precipitation_corrected"] = tiny_negative
    return out, method


def _open_downloaded_datasets(path: Path) -> list[Any]:
    try:
        import xarray as xr
    except ImportError as exc:
        raise RuntimeError("未安装 xarray/netCDF4。请执行 pip install -r requirements.txt") from exc
    files: list[Path] = []
    extract_dir = path.with_suffix(".extracted")
    if zipfile.is_zipfile(path):
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            archive.extractall(extract_dir)
        files = sorted([*extract_dir.rglob("*.nc"), *extract_dir.rglob("*.nc4"), *extract_dir.rglob("*.netcdf")])
    else:
        files = [path]
    if not files:
        raise RuntimeError("CDS 下载包中未找到 NetCDF 文件")
    datasets: list[Any] = []
    try:
        for file in files:
            datasets.append(xr.open_dataset(file, engine="netcdf4"))
        return datasets
    except Exception:
        for dataset in datasets:
            dataset.close()
        raise


def _parse_download(path: Path, city: City, sc_cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    datasets = _open_downloaded_datasets(path)
    try:
        located: dict[str, tuple[Any, str]] = {}
        for canonical, aliases in VARIABLE_ALIASES.items():
            for dataset in datasets:
                name = _candidate_data_var(dataset, aliases)
                if name:
                    located[canonical] = (dataset[name], name)
                    break
        missing = [column for column in CORE_COLUMNS if column not in located]
        if missing:
            available = sorted({name for dataset in datasets for name in dataset.data_vars})
            raise ValueError(f"CDS 返回缺少核心变量 {missing}；实际变量：{available}")
        frames: list[pd.DataFrame] = []
        source_meta: dict[str, Any] = {"actual_variable_names": {}, "variables": {}}
        for canonical in [*CORE_COLUMNS, "cape_jkg", "convective_precipitation_mm"]:
            if canonical not in located:
                continue
            data_array, actual = located[canonical]
            frame, meta = _normalise_time_series(data_array, city, canonical)
            source_meta["actual_variable_names"][canonical] = actual
            source_meta["variables"][canonical] = meta
            frames.append(frame)
        merged: pd.DataFrame | None = None
        for frame in frames:
            value_columns = [column for column in frame.columns if column not in {"time_utc", "forecast_reference_time", "step_hours"}]
            keep = ["time_utc", *value_columns]
            # Only precipitation needs forecast/step data. Other variables join on valid time.
            if "precipitation_mm" in value_columns:
                keep = ["time_utc", "forecast_reference_time", "step_hours", "precipitation_mm"]
            reduced = frame[keep].drop_duplicates("time_utc", keep="last")
            merged = reduced if merged is None else merged.merge(reduced, on="time_utc", how="outer")
        assert merged is not None
        precip = merged[["time_utc", "forecast_reference_time", "step_hours", "precipitation_mm"]].copy()
        precip_unit = str(source_meta["variables"]["precipitation_mm"]["units"])
        precip, conversion = _deaccumulate_precipitation(
            precip, float(sc_cfg["negative_precipitation_tolerance_mm"]), precip_unit,
            source_meta["variables"]["precipitation_mm"],
        )
        merged = merged.drop(columns=[column for column in ["forecast_reference_time", "step_hours", "precipitation_mm"] if column in merged])
        merged = merged.merge(precip[["time_utc", "precipitation_mm", "tiny_negative_precipitation_corrected"]], on="time_utc", how="outer")
        merged["u10_ms"] = pd.to_numeric(merged["u10_ms"], errors="coerce")
        merged["v10_ms"] = pd.to_numeric(merged["v10_ms"], errors="coerce")
        merged["gust_ms"] = pd.to_numeric(merged["gust_ms"], errors="coerce")
        for variable in ("u10_ms", "v10_ms", "gust_ms"):
            unit = str(source_meta["variables"][variable]["units"]).casefold().replace(" ", "")
            if not ("m" in unit and ("s-1" in unit or "/s" in unit or "s**-1" in unit)):
                raise ValueError(f"无法确认 {variable} 风速单位 {source_meta['variables'][variable]['units']!r} 为 m/s")
        merged["wind_speed_10m_ms"] = np.hypot(merged["u10_ms"], merged["v10_ms"])
        merged["time_utc"] = pd.to_datetime(merged["time_utc"], utc=True)
        merged["time_local"] = merged["time_utc"].dt.tz_convert(sc_cfg["timezone"])
        source_meta["precipitation_conversion"] = conversion
        source_meta["records"] = int(len(merged))
        return merged.sort_values("time_utc").reset_index(drop=True), source_meta
    finally:
        for dataset in datasets:
            dataset.close()


def _validate_hourly(frame: pd.DataFrame, city: City, sc_cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate without fabricating values; only tiny negative numeric roundoff is set to zero."""
    data = frame.copy().sort_values("time_utc").drop_duplicates("time_utc", keep="last").reset_index(drop=True)
    raw_count = len(frame)
    duplicate_count = int(raw_count - len(data))
    data["time_local"] = pd.to_datetime(data["time_local"], utc=True).dt.tz_convert(sc_cfg["timezone"])
    data["local_date"] = data["time_local"].dt.tz_localize(None).dt.normalize()
    data["wind_speed_10m_ms"] = np.hypot(pd.to_numeric(data["u10_ms"], errors="coerce"), pd.to_numeric(data["v10_ms"], errors="coerce"))
    anomalies: list[dict[str, Any]] = []
    if duplicate_count:
        anomalies.append({"city": city.name, "province": city.province, "time": "", "issue": "duplicate_time", "variable": "time_utc", "value": duplicate_count, "action": "保留最后一条，不填补"})
    expected = pd.date_range(data["time_utc"].min(), data["time_utc"].max(), freq="h", tz="UTC") if not data.empty else pd.DatetimeIndex([], tz="UTC")
    missing_times = expected.difference(pd.DatetimeIndex(data["time_utc"]))
    for moment in missing_times:
        anomalies.append({"city": city.name, "province": city.province, "time": moment.isoformat(), "issue": "missing_hour", "variable": "time_utc", "value": np.nan, "action": "保持缺失"})

    tolerance = float(sc_cfg["negative_precipitation_tolerance_mm"])
    significant_negative = data["precipitation_mm"].lt(-abs(tolerance))
    for _, row in data.loc[significant_negative, ["time_utc", "precipitation_mm"]].iterrows():
        anomalies.append({"city": city.name, "province": city.province, "time": row["time_utc"].isoformat(), "issue": "negative_precipitation", "variable": "precipitation_mm", "value": row["precipitation_mm"], "action": "设为 NaN，不按零降水处理"})
    data.loc[significant_negative, "precipitation_mm"] = np.nan
    invalid_gust = data["gust_ms"].lt(0)
    for _, row in data.loc[invalid_gust, ["time_utc", "gust_ms"]].iterrows():
        anomalies.append({"city": city.name, "province": city.province, "time": row["time_utc"].isoformat(), "issue": "negative_gust", "variable": "gust_ms", "value": row["gust_ms"], "action": "设为 NaN"})
    data.loc[invalid_gust, "gust_ms"] = np.nan
    for variable, limit in [("wind_speed_10m_ms", float(sc_cfg["max_reasonable_wind_ms"])), ("gust_ms", float(sc_cfg["max_reasonable_gust_ms"]))]:
        for _, row in data.loc[data[variable].gt(limit), ["time_utc", variable]].iterrows():
            anomalies.append({"city": city.name, "province": city.province, "time": row["time_utc"].isoformat(), "issue": "suspicious_high_value", "variable": variable, "value": row[variable], "action": "仅标记，保留原值"})

    annual_rows: list[dict[str, Any]] = []
    variable_rows: list[dict[str, Any]] = []
    data["year_local"] = data["local_date"].dt.year
    for year, group in data.groupby("year_local"):
        complete_year = pd.Timestamp(year=int(year), month=1, day=1)
        end_year = pd.Timestamp(year=int(year), month=12, day=31, hour=23)
        expected_year = len(pd.date_range(complete_year, end_year, freq="h", tz=sc_cfg["timezone"]))
        # A partial boundary year reports its observed temporal span, rather than a misleading full-year denominator.
        coverage_start = group["time_local"].min().tz_localize(None)
        coverage_end = group["time_local"].max().tz_localize(None)
        coverage_expected = len(pd.date_range(coverage_start.floor("h"), coverage_end.floor("h"), freq="h"))
        denominator = min(expected_year, coverage_expected)
        for variable in ["precipitation_mm", "u10_ms", "v10_ms", "gust_ms"]:
            valid = int(group[variable].notna().sum())
            abnormal = int(((group[variable] < 0) if variable in {"precipitation_mm", "gust_ms"} else pd.Series(False, index=group.index)).sum())
            row = {
                "city": city.name, "province": city.province, "year": int(year), "variable": variable,
                "expected_hours": int(denominator), "valid_hours": valid,
                "valid_rate": valid / denominator if denominator else np.nan,
                "anomaly_count": abnormal, "usable": bool(valid == denominator and denominator == expected_year),
            }
            annual_rows.append(row)
            variable_rows.append(row.copy())
    return data, pd.DataFrame(annual_rows), pd.DataFrame(variable_rows), pd.DataFrame(anomalies)


def _write_city_year_files(frame: pd.DataFrame, city: City) -> None:
    folder = SC_DIRS["hourly"] / city_slug(city.name)
    folder.mkdir(parents=True, exist_ok=True)
    for year, group in frame.groupby(frame["local_date"].dt.year):
        group.sort_values("time_utc").drop(columns=["year_local"], errors="ignore").to_parquet(folder / f"{int(year)}.parquet", index=False)


def _expected_aliases(task: RequestTask) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return every canonical output name and permitted aliases in one variable-group file."""
    expected: list[tuple[str, tuple[str, ...]]] = []
    for variable in task.variables:
        match = next(((canonical, aliases) for canonical, aliases in VARIABLE_ALIASES.items() if variable in aliases), None)
        if match is None:
            raise ValueError(f"无法确定请求变量 {variable!r} 的读取别名")
        expected.append(match)
    return tuple(expected)


def _open_single_dataset(path: Path) -> Any:
    try:
        import xarray as xr
    except ImportError as exc:
        raise RuntimeError("未安装 xarray/netCDF4。请执行 pip install -r requirements.txt") from exc
    return xr.open_dataset(path, engine="netcdf4")


def validate_task_cache(task: RequestTask, *, write_report: bool = False) -> dict[str, Any]:
    """Validate a finished atomic cache. A filename alone is never a cache hit."""
    target, ok_path = _task_target(task), _task_ok_path(task)
    result: dict[str, Any] = {
        "request_id": task.request_id, "target_file": task.target_file, "cache_key": task.cache_key,
        "valid": False, "reason": "", "file_size": target.stat().st_size if target.exists() else 0,
    }
    if target.suffix == ".part" or not target.exists() or target.stat().st_size == 0:
        result["reason"] = "文件不存在、为临时文件或大小为 0"
    elif not ok_path.exists():
        result["reason"] = "缺少验证记录"
    else:
        try:
            marker = json.loads(ok_path.read_text(encoding="utf-8"))
            if marker.get("cache_key") != task.cache_key:
                result["reason"] = "缓存键不一致"
            else:
                dataset = _open_single_dataset(target)
                try:
                    expected = _expected_aliases(task)
                    time_name = _coordinate_name(dataset, ("valid_time", "time"))
                    located = {canonical: _candidate_data_var(dataset, aliases) for canonical, aliases in expected}
                    missing = [canonical for canonical, actual in located.items() if actual is None]
                    if missing:
                        result["reason"] = f"目标变量缺失 {missing}；实际变量：{list(dataset.data_vars)}"
                    elif not time_name:
                        result["reason"] = "缺少时间坐标"
                    else:
                        values = [np.asarray(dataset[actual].values) for actual in located.values() if actual]
                        time_values = pd.to_datetime(dataset[time_name].values, utc=True, errors="coerce")
                        if len(time_values) == 0 or pd.isna(time_values).all():
                            result["reason"] = "时间坐标为空或不可解析"
                        elif any(np.isnan(value.astype(float, copy=False)).all() for value in values):
                            result["reason"] = "至少一个目标变量全部为 NaN"
                        elif time_values.min() > task.start or time_values.max() < task.end:
                            result["reason"] = "缓存时间范围未覆盖任务范围"
                        else:
                            result.update({"valid": True, "reason": "验证通过", "actual_variables": located,
                                           "time_start": pd.Timestamp(time_values.min()).isoformat(),
                                           "time_end": pd.Timestamp(time_values.max()).isoformat(),
                                           "canonical_variables": list(located)})
                finally:
                    dataset.close()
        except Exception as exc:
            result["reason"] = f"无法打开或验证 NetCDF：{type(exc).__name__}: {exc}"
    if write_report:
        _write_csv(pd.DataFrame([result]), SC_DIRS["quality"] / "cache_validation_report.csv")
    return result


def _task_is_reusable(task: RequestTask) -> bool:
    return bool(validate_task_cache(task).get("valid"))


def _task_manifest_row(
    task: RequestTask, *, status: str, attempts: int = 0, error_type: str | None = None,
    error_message: str | None = None, validation_status: str | None = None, completed_at: str | None = None,
) -> dict[str, Any]:
    target = _task_target(task)
    return {
        "request_id": task.request_id, "parent_request_id": task.parent_request_id, "split_level": task.split_level,
        "dataset": task.dataset, "product_type": task.product_type, "variables": list(task.variables),
        "group_id": task.group_id, "start_utc": task.start.isoformat(), "end_utc": task.end.isoformat(),
        "area": list(task.area), "target_file": task.target_file, "cache_key": task.cache_key, "status": status,
        "attempts": attempts, "error_type": error_type, "error_message": (error_message or "")[:1000],
        "created_at": datetime.now().astimezone().isoformat(), "completed_at": completed_at,
        "file_size": target.stat().st_size if target.exists() else 0, "validation_status": validation_status,
        "task": asdict(task),
    }


def _task_from_dict(payload: dict[str, Any]) -> RequestTask:
    fields = {name: payload[name] for name in RequestTask.__dataclass_fields__ if name in payload}
    fields["variables"] = tuple(fields["variables"])
    fields["area"] = tuple(fields["area"])
    fields["city_names"] = tuple(fields.get("city_names", ()))
    return RequestTask(**fields)


def _retrieve_task(task: RequestTask, sc_cfg: dict[str, Any], logger: logging.Logger) -> tuple[int, dict[str, Any]]:
    """Download exactly one payload. Only transient errors are retried unchanged."""
    try:
        import cdsapi
    except ImportError as exc:
        raise RuntimeError("未安装 cdsapi。请执行 pip install -r requirements.txt") from exc
    target = _task_target(task)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + str(sc_cfg["cache"]["temporary_suffix"]))
    if temporary.exists():
        temporary.unlink()
    request = task_to_request(task)
    retry = sc_cfg["retry"]
    max_attempts = int(retry["max_attempts"])
    for attempt in range(1, max_attempts + 1):
        try:
            # Create a fresh client per attempt; this avoids keeping a broken HTTP/TLS session.
            # cdsapi's own default retry_max=500 would defeat the pipeline's finite retry policy,
            # so transport retries are owned here and limited by retry.max_attempts.
            client = cdsapi.Client(
                quiet=True, progress=False, timeout=int(sc_cfg["request_timeout_seconds"]),
                retry_max=0, sleep_max=int(sc_cfg["retry"]["max_delay_seconds"]),
            )
            logger.info("提交 CDS 原子请求 %s，第 %d/%d 次：%s", task.request_id, attempt, max_attempts, request)
            client.retrieve(task.dataset, request, str(temporary))
            if not temporary.exists() or temporary.stat().st_size == 0:
                raise CDSError("local_file_error", "CDS 返回后临时文件不存在或大小为 0")
            # Validate before atomic rename. The temporary file intentionally has a suffix which xarray does not infer.
            # Direct validation of temporary uses a short-lived marker-independent helper.
            dataset = _open_single_dataset(temporary)
            try:
                expected = _expected_aliases(task)
                time_name = _coordinate_name(dataset, ("valid_time", "time"))
                actuals = [_candidate_data_var(dataset, aliases) for _, aliases in expected]
                values = [np.asarray(dataset[actual].values) for actual in actuals if actual]
                if not all(actuals) or not time_name or any(value.size == 0 or np.isnan(value.astype(float, copy=False)).all() for value in values):
                    raise CDSError("local_file_error", "临时 NetCDF 缺少变量/时间坐标或目标变量全为 NaN")
            finally:
                dataset.close()
            if target.exists():
                target.unlink()
            temporary.replace(target)
            marker = {
                "request_id": task.request_id, "cache_key": task.cache_key, "dataset": task.dataset,
                "request": request, "actual_variables_requested": list(task.variables),
                "validated_at": datetime.now().astimezone().isoformat(), "file_size": target.stat().st_size,
            }
            write_json(_task_ok_path(task), marker)
            validation = validate_task_cache(task)
            if not validation["valid"]:
                raise CDSError("local_file_error", f"原子重命名后缓存验证失败：{validation['reason']}")
            return attempt, validation
        except BaseException as exc:
            error_type = exc.error_type if isinstance(exc, CDSError) else classify_cds_error(exc)
            if temporary.exists():
                temporary.unlink()
            if error_type not in {"network_error", "rate_limit", "transient_server_error"} or attempt >= max_attempts:
                raise CDSError(error_type, f"{type(exc).__name__}: {exc}", status_code=getattr(exc, "status_code", None)) from exc
            delay = min(float(retry["max_delay_seconds"]), float(retry["initial_delay_seconds"]) * (2 ** (attempt - 1)))
            delay += random.uniform(0, float(retry.get("jitter_seconds", 0)))
            logger.warning("CDS 可重试错误：request=%s attempt=%d type=%s，%.1f 秒后重试：%s", task.request_id, attempt, error_type, delay, exc)
            time.sleep(delay)
    raise AssertionError("不可达")


def _split_task_for_cost(task: RequestTask, sc_cfg: dict[str, Any]) -> list[RequestTask]:
    """Create smaller *new* payloads. Never retry the same cost-limited payload."""
    if task.split_level >= int(sc_cfg["request_chunk"]["max_split_depth"]):
        return []
    kwargs = {"parent_request_id": task.request_id, "split_level": task.split_level + 1,
              "scope": task.scope, "city_names": task.city_names}
    if len(task.variables) > 1 and bool(sc_cfg["request_chunk"].get("split_variables_on_cost_limit", True)):
        return [_new_task(task.start, task.end, task.area, f"{task.group_id}_{index + 1}", [variable], sc_cfg, **kwargs)
                for index, variable in enumerate(task.variables)]
    duration_days = (task.end.normalize() - task.start.normalize()).days + 1
    for width in [int(value) for value in sc_cfg["request_chunk"]["fallback_days"]]:
        if duration_days > width:
            children: list[RequestTask] = []
            cursor = task.start
            while cursor <= task.end:
                child_end = min(task.end, cursor.normalize() + pd.Timedelta(days=width - 1, hours=23))
                children.append(_new_task(cursor, child_end, task.area, task.group_id, task.variables, sc_cfg, **kwargs))
                cursor = child_end + pd.Timedelta(hours=1)
            return children
    # At minimum time/variable granularity, split the longest spatial side.  A 0.25 degree
    # span is a conservative stopping threshold for the ERA5 0.25-degree native grid.
    north, west, south, east = task.area
    if bool(sc_cfg["request_chunk"].get("split_space_on_cost_limit", True)) and max(north - south, east - west) > 0.25:
        if north - south >= east - west:
            middle = (north + south) / 2
            areas = [(north, west, middle, east), (middle, west, south, east)]
        else:
            middle = (west + east) / 2
            areas = [(north, west, south, middle), (north, middle, south, east)]
        return [_new_task(task.start, task.end, area, task.group_id, task.variables, sc_cfg, **kwargs) for area in areas]
    return []


def _gust_fallback_task(task: RequestTask, sc_cfg: dict[str, Any]) -> RequestTask | None:
    if task.group_id != "gust" or len(task.variables) != 1:
        return None
    if task.variables[0] != sc_cfg["core_variables"]["instantaneous_10m_wind_gust"]:
        return None
    fallbacks = list(sc_cfg.get("gust_fallback_variables", []))
    if not fallbacks:
        return None
    return _new_task(task.start, task.end, task.area, "gust_fallback", [fallbacks[0]], sc_cfg,
                     parent_request_id=task.request_id, split_level=task.split_level + 1,
                     scope=task.scope, city_names=task.city_names)


def execute_download_tasks(tasks: Sequence[RequestTask], options: RunOptions, logger: logging.Logger) -> dict[str, list[RequestTask]]:
    """Serial task queue with adaptive splitting and durable JSONL manifests."""
    sc_cfg = load_sc_config()
    queue = list(tasks)
    complete: list[RequestTask] = []
    failed: list[RequestTask] = []
    validation_rows: list[dict[str, Any]] = []
    manifest_path, failed_path = _manifest_path("request_manifest.jsonl"), _manifest_path("failed_requests.jsonl")
    while queue:
        task = queue.pop(0)
        existing_validation = validate_task_cache(task)
        validation_rows.append(existing_validation)
        if options.resume and not options.force and existing_validation["valid"]:
            complete.append(task)
            _append_jsonl(manifest_path, _task_manifest_row(task, status="cached_skip", validation_status="valid"))
            continue
        if options.force:
            for path in (_task_target(task), _task_ok_path(task), _task_target(task).with_suffix(_task_target(task).suffix + str(sc_cfg["cache"]["temporary_suffix"]))):
                if path.exists():
                    path.unlink()
        try:
            attempts, validation = _retrieve_task(task, sc_cfg, logger)
            validation_rows.append(validation)
            complete.append(task)
            _append_jsonl(manifest_path, _task_manifest_row(task, status="completed", attempts=attempts,
                                                            validation_status=validation["reason"], completed_at=datetime.now().astimezone().isoformat()))
        except CDSError as exc:
            if exc.error_type == "request_too_large":
                children = _split_task_for_cost(task, sc_cfg)
                _append_jsonl(manifest_path, _task_manifest_row(task, status="split", error_type=exc.error_type,
                                                                error_message=str(exc), validation_status="not_reused"))
                if children:
                    logger.warning("CDS 请求过大：%s 已拆分为 %d 个新任务；不会重试原 payload。", task.request_id, len(children))
                    queue = children + queue
                    continue
            elif exc.error_type == "variable_not_available":
                fallback = _gust_fallback_task(task, sc_cfg)
                if fallback is not None:
                    _append_jsonl(manifest_path, _task_manifest_row(task, status="gust_fallback", error_type=exc.error_type,
                                                                    error_message=str(exc), validation_status="not_reused"))
                    queue.insert(0, fallback)
                    continue
            failed.append(task)
            row = _task_manifest_row(task, status="failed", error_type=exc.error_type, error_message=str(exc), validation_status="failed")
            _append_jsonl(manifest_path, row)
            _append_jsonl(failed_path, row)
            logger.error("CDS 原子请求失败：%s | %s | %s", task.request_id, exc.error_type, exc)
    _write_csv(pd.DataFrame(validation_rows), SC_DIRS["quality"] / "cache_validation_report.csv")
    return {"completed": complete, "failed": failed}


def _rebuild_combined_hourly(cities: Sequence[City]) -> Path:
    """Write the required all-city Parquet with a streaming ParquetWriter to avoid a large in-memory concat."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("未安装 pyarrow。请执行 pip install -r requirements.txt") from exc
    target = SC_DIRS["hourly"] / "强对流ERA5小时数据.parquet"
    temporary = target.with_suffix(".parquet.part")
    if temporary.exists():
        temporary.unlink()
    writer: Any | None = None
    try:
        for city in cities:
            for path in sorted((SC_DIRS["hourly"] / city_slug(city.name)).glob("*.parquet")):
                frame = pd.read_parquet(path)
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="snappy")
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise FileNotFoundError("没有可汇总的强对流小时 Parquet")
    temporary.replace(target)
    return target


def _coalesce_variable_frames(frames: Sequence[pd.DataFrame], value_column: str, *, ancillary: Sequence[str] = ()) -> pd.DataFrame:
    """Merge one variable across atomic files, detecting contradictory duplicate hours."""
    if not frames:
        return pd.DataFrame(columns=["time_utc", value_column, *ancillary])
    combined = pd.concat(frames, ignore_index=True).sort_values("time_utc")
    rows: list[pd.Series] = []
    for moment, group in combined.groupby("time_utc", sort=True):
        values = pd.to_numeric(group[value_column], errors="coerce").dropna()
        if len(values) > 1 and not np.allclose(values.to_numpy(), values.iloc[0], rtol=1e-9, atol=1e-10, equal_nan=True):
            raise ValueError(f"变量 {value_column} 在 {moment} 出现冲突重复记录，拒绝静默覆盖")
        row = group.iloc[-1].copy()
        if len(values):
            row[value_column] = values.iloc[-1]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)


def _task_frames_for_city(task: RequestTask, city: City) -> list[tuple[str, pd.DataFrame, dict[str, Any]]]:
    dataset = _open_single_dataset(_task_target(task))
    try:
        outputs: list[tuple[str, pd.DataFrame, dict[str, Any]]] = []
        for canonical, aliases in _expected_aliases(task):
            actual = _candidate_data_var(dataset, aliases)
            if actual is None:
                raise ValueError(f"缓存 {task.request_id} 缺少预期变量 {aliases}")
            frame, meta = _normalise_time_series(dataset[actual], city, canonical)
            meta.update({"request_id": task.request_id, "source_file": task.target_file, "actual_variable": actual})
            outputs.append((canonical, frame, meta))
        return outputs
    finally:
        dataset.close()


def assemble_hourly_from_tasks(tasks: Sequence[RequestTask], cities: Sequence[City], sc_cfg: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Locally combine variable-group NetCDF caches and extract each city's nearest ERA5 grid point."""
    raw: dict[str, dict[str, list[pd.DataFrame]]] = {city.name: {name: [] for name in CORE_COLUMNS} for city in cities}
    metadata: dict[str, dict[str, list[dict[str, Any]]]] = {city.name: {name: [] for name in CORE_COLUMNS} for city in cities}
    for task in tasks:
        if not _task_is_reusable(task):
            raise RuntimeError(f"无法合并未通过验证的缓存：{task.request_id}")
        for city in cities:
            for canonical, frame, meta in _task_frames_for_city(task, city):
                if canonical in raw[city.name]:
                    raw[city.name][canonical].append(frame)
                    metadata[city.name][canonical].append(meta)
    output: dict[str, pd.DataFrame] = {}
    for city in cities:
        variables: dict[str, pd.DataFrame] = {}
        for canonical in CORE_COLUMNS:
            ancillary = ("forecast_reference_time", "step_hours") if canonical == "precipitation_mm" else ()
            variables[canonical] = _coalesce_variable_frames(raw[city.name][canonical], canonical, ancillary=ancillary)
            if variables[canonical].empty:
                raise RuntimeError(f"{city.name} 缺少核心变量缓存：{canonical}")
        merged = variables["precipitation_mm"]
        for canonical in ("u10_ms", "v10_ms", "gust_ms"):
            merged = merged.merge(variables[canonical][["time_utc", canonical]], on="time_utc", how="outer", validate="one_to_one")
        precipitation_meta = metadata[city.name]["precipitation_mm"][0]
        converted, precipitation_method = _deaccumulate_precipitation(
            merged[["time_utc", "forecast_reference_time", "step_hours", "precipitation_mm"]],
            float(sc_cfg["negative_precipitation_tolerance_mm"]), str(precipitation_meta["units"]), precipitation_meta,
        )
        merged = merged.drop(columns=[name for name in ("precipitation_mm", "forecast_reference_time", "step_hours") if name in merged])
        merged = merged.merge(converted[["time_utc", "precipitation_mm", "tiny_negative_precipitation_corrected"]], on="time_utc", how="outer")
        for column in ("u10_ms", "v10_ms", "gust_ms"):
            units = str(metadata[city.name][column][0].get("units", "")).casefold().replace(" ", "")
            if not ("m" in units and ("s-1" in units or "/s" in units or "s**-1" in units)):
                raise ValueError(f"{city.name} {column} 单位不可确认是 m/s：{units!r}")
            merged[column] = pd.to_numeric(merged[column], errors="coerce")
        grid_lat = float(precipitation_meta["grid_latitude"])
        grid_lon = float(precipitation_meta["grid_longitude"])
        merged["time_utc"] = pd.to_datetime(merged["time_utc"], utc=True)
        merged["time_local"] = merged["time_utc"].dt.tz_convert(sc_cfg["timezone"])
        merged["city"], merged["province"] = city.name, city.province
        merged["requested_latitude"], merged["requested_longitude"] = city.latitude, city.longitude
        merged["era5_grid_latitude"], merged["era5_grid_longitude"] = grid_lat, grid_lon
        grid_distance = _haversine_km(city.latitude, city.longitude, grid_lat, grid_lon)
        if grid_distance > float(sc_cfg["quality"]["grid_distance_stop_km"]):
            raise RuntimeError(f"{city.name} 提取 ERA5 网格距离 {grid_distance:.1f} km，超过停止阈值 {sc_cfg['quality']['grid_distance_stop_km']} km")
        merged["grid_distance_km"] = grid_distance
        merged["data_source"], merged["method_version"] = sc_cfg["dataset"], sc_cfg["method_version"]
        merged["precipitation_conversion"] = precipitation_method
        output[city.name] = merged.sort_values("time_utc").reset_index(drop=True)
    return output, metadata


def _write_hourly_quality(hourly: dict[str, pd.DataFrame], cities: Sequence[City], sc_cfg: dict[str, Any]) -> None:
    annual_frames: list[pd.DataFrame] = []
    variable_frames: list[pd.DataFrame] = []
    anomaly_frames: list[pd.DataFrame] = []
    for city in cities:
        cleaned, annual, variables, anomalies = _validate_hourly(hourly[city.name], city, sc_cfg)
        hourly[city.name] = cleaned
        annual_frames.append(annual)
        variable_frames.append(variables)
        if not anomalies.empty:
            anomaly_frames.append(anomalies)
    _write_csv(pd.concat(annual_frames, ignore_index=True) if annual_frames else pd.DataFrame(), SC_DIRS["quality"] / "强对流数据质量检查_城市年度汇总.csv")
    _write_csv(pd.concat(variable_frames, ignore_index=True) if variable_frames else pd.DataFrame(), SC_DIRS["quality"] / "强对流数据质量检查_城市变量汇总.csv")
    _write_csv(pd.concat(anomaly_frames, ignore_index=True) if anomaly_frames else pd.DataFrame(), SC_DIRS["quality"] / "强对流数据异常明细.csv")


def _probe_marker_is_current(sc_cfg: dict[str, Any], cities: Sequence[City]) -> bool:
    path = SC_DIRS["metadata"] / "probe_passed.json"
    if not path.exists():
        return False
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
        return bool(marker.get("passed")) and marker.get("config_hash") == _config_hash(sc_cfg) and marker.get("cities_hash") == _cities_hash(cities) and marker.get("dataset") == sc_cfg["dataset"]
    except Exception:
        return False


def _write_probe_report(city: City, frame: pd.DataFrame, sc_cfg: dict[str, Any], task_meta: dict[str, Any]) -> tuple[pd.DataFrame, bool]:
    probe_cfg = sc_cfg["probe"]
    local_start, local_end = pd.Timestamp(probe_cfg["local_start_date"]), pd.Timestamp(probe_cfg["local_end_date"])
    local = pd.to_datetime(frame["time_local"], utc=True).dt.tz_convert(sc_cfg["timezone"])
    target = frame.loc[(local.dt.tz_localize(None).dt.normalize() >= local_start) & (local.dt.tz_localize(None).dt.normalize() <= local_end)].copy()
    rows: list[dict[str, Any]] = []
    for variable in CORE_COLUMNS:
        values = pd.to_numeric(target[variable], errors="coerce")
        source = task_meta[city.name][variable][0]
        rows.append({
            "city": city.name, "province": city.province, "variable": variable, "actual_variable": source["actual_variable"],
            "records": len(values), "non_null_records": int(values.notna().sum()), "non_null_rate": float(values.notna().mean()) if len(values) else np.nan,
            "minimum": values.min(skipna=True), "maximum": values.max(skipna=True), "mean": values.mean(skipna=True),
            "raw_unit": source.get("units"), "converted_unit": "mm" if variable == "precipitation_mm" else "m s-1",
            "utc_start": pd.to_datetime(target["time_utc"], utc=True).min() if not target.empty else pd.NaT,
            "utc_end": pd.to_datetime(target["time_utc"], utc=True).max() if not target.empty else pd.NaT,
            "local_start": local.min() if not target.empty else pd.NaT, "local_end": local.max() if not target.empty else pd.NaT,
            "era5_grid_latitude": source.get("grid_latitude"), "era5_grid_longitude": source.get("grid_longitude"),
            "grid_distance_km": _haversine_km(city.latitude, city.longitude, float(source["grid_latitude"]), float(source["grid_longitude"])),
        })
    daily, _, _, anomalies = _daily_from_hourly(target, city, sc_cfg)
    expected_days = int(probe_cfg["require_complete_local_days"])
    complete_days = int(daily["strong_convection_usable"].sum()) if not daily.empty else 0
    duplicate_count = int(target.duplicated("time_utc").sum())
    complete = bool(len(rows) == 4 and all(row["non_null_records"] > 0 for row in rows) and complete_days == expected_days and duplicate_count == 0 and len(daily) == expected_days)
    report = pd.DataFrame(rows)
    report["complete_local_days"] = complete_days
    report["required_complete_local_days"] = expected_days
    report["duplicate_time_count"] = duplicate_count
    report["daily_indicators_generated"] = bool(not daily.empty and daily[DAILY_INDICATORS].notna().any().all())
    report["probe_passed"] = complete
    _write_csv(report, SC_DIRS["quality"] / "probe_quality_report.csv")
    if not anomalies.empty:
        _write_csv(anomalies, SC_DIRS["quality"] / "probe_anomalies.csv")
    return report, complete


def probe(options: RunOptions, logger: logging.Logger) -> pd.DataFrame:
    sc_cfg = load_sc_config()
    city = load_confirmed_cities(str(sc_cfg["probe"]["city"]))[0]
    stage1 = build_download_plan(options, probe=True, probe_stage=1)
    stage2 = build_download_plan(options, probe=True, probe_stage=2)
    write_download_plan([*stage1, *stage2], probe=True, logger=logger)
    phase1 = execute_download_tasks(stage1, options, logger)
    if phase1["failed"]:
        raise RuntimeError("CDS probe 阶段 1 连通性检查失败；不继续阶段 2")
    phase2 = execute_download_tasks(stage2, options, logger)
    if phase2["failed"]:
        raise RuntimeError("CDS probe 阶段 2 核心变量下载失败；不生成 probe_passed.json")
    frames, metadata = assemble_hourly_from_tasks(phase2["completed"], [city], sc_cfg)
    report, passed = _write_probe_report(city, frames[city.name], sc_cfg, metadata)
    if not passed:
        raise RuntimeError("CDS probe 数据质量未通过：未取得三天完整北京时间核心变量；不生成 probe_passed.json")
    all_cities = load_confirmed_cities()
    marker = {
        "passed": True, "dataset": sc_cfg["dataset"], "actual_variables": {column: metadata[city.name][column][0]["actual_variable"] for column in CORE_COLUMNS},
        "precipitation_time_semantics": frames[city.name]["precipitation_conversion"].iloc[0],
        "gust_time_semantics": metadata[city.name]["gust_ms"][0].get("step_type", ""),
        "config_hash": _config_hash(sc_cfg), "cities_hash": _cities_hash(all_cities), "area": list(_probe_area(city, sc_cfg)),
        "probe_local_dates": [sc_cfg["probe"]["local_start_date"], sc_cfg["probe"]["local_end_date"]],
        "cdsapi_version": _module_version("cdsapi"), "xarray_version": _module_version("xarray"),
        "method_version": sc_cfg["method_version"], "checked_at": datetime.now().astimezone().isoformat(),
        "quality": report.to_dict(orient="records"),
    }
    write_json(SC_DIRS["metadata"] / "probe_passed.json", marker)
    logger.info("CDS probe 已通过：武汉 2020-06-01 至 2020-06-03 取得三个完整北京时间自然日。")
    return report


def _module_version(name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def download_all(options: RunOptions, logger: logging.Logger) -> pd.DataFrame:
    sc_cfg = load_sc_config()
    cities = load_confirmed_cities(options.city)
    if not _probe_marker_is_current(sc_cfg, load_confirmed_cities()):
        raise RuntimeError("缺少或失效的 probe_passed.json；正式 --download 前必须重新执行 --probe。")
    tasks = build_download_plan(options)
    write_download_plan(tasks, probe=False, logger=logger)
    result = execute_download_tasks(tasks, options, logger)
    status_rows = [_task_manifest_row(task, status="completed_or_cached") for task in result["completed"]]
    status_rows.extend(_task_manifest_row(task, status="failed") for task in result["failed"])
    status = pd.DataFrame(status_rows)
    _write_csv(status, SC_DIRS["metadata"] / "download_manifest.csv")
    if result["failed"]:
        raise RuntimeError(f"存在 {len(result['failed'])} 个失败原子请求；已写入 failed_requests.jsonl。请用 --retry-failed 或 --resume 补下，不能继续日度处理。")
    hourly, _ = assemble_hourly_from_tasks(result["completed"], cities, sc_cfg)
    _write_hourly_quality(hourly, cities, sc_cfg)
    for city in cities:
        _write_city_year_files(hourly[city.name], city)
    _rebuild_combined_hourly(cities)
    return status


def retry_failed(options: RunOptions, logger: logging.Logger) -> pd.DataFrame:
    failed_path = _manifest_path("failed_requests.jsonl")
    if not failed_path.exists():
        return pd.DataFrame(columns=["status", "request_id"])
    latest: dict[str, RequestTask] = {}
    for line in failed_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["request_id"]] = _task_from_dict(row["task"])
    result = execute_download_tasks(list(latest.values()), options, logger)
    return pd.DataFrame([{"request_id": task.request_id, "status": "completed"} for task in result["completed"]] + [{"request_id": task.request_id, "status": "failed"} for task in result["failed"]])


def download_status(options: RunOptions, logger: logging.Logger) -> pd.DataFrame:
    tasks = build_download_plan(options)
    failed_ids: set[str] = set()
    failed_path = _manifest_path("failed_requests.jsonl")
    if failed_path.exists():
        for line in failed_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                failed_ids.add(str(json.loads(line).get("request_id", "")))
    rows = []
    for task in tasks:
        validation = validate_task_cache(task)
        target_exists = _task_target(task).exists()
        status = "completed" if validation["valid"] else "failed" if task.request_id in failed_ids else "partial" if target_exists else "pending"
        rows.append({**task_summary(task), "status": status, "validation_reason": validation["reason"], "file_size": validation["file_size"]})
    report = pd.DataFrame(rows)
    _write_csv(report, SC_DIRS["metadata"] / "download_status.csv")
    counts = report["status"].value_counts().to_dict()
    by_year = report.groupby(report["start_datetime"].str[:4])["status"].apply(lambda values: f"{(values == 'completed').sum()}/{len(values)}").to_dict()
    by_group = report.groupby("group_id")["status"].apply(lambda values: f"{(values == 'completed').sum()}/{len(values)}").to_dict()
    logger.info("下载状态：总任务=%d，已完成=%d，待执行=%d，失败=%d，部分完成=%d，文件大小=%d 字节", len(report), counts.get("completed", 0), counts.get("pending", 0), counts.get("failed", 0), counts.get("partial", 0), int(report["file_size"].sum()))
    logger.info("按年份完成度：%s", by_year)
    logger.info("按变量组完成度：%s", by_group)
    return report


def _load_hourly_city(city: City) -> pd.DataFrame:
    files = sorted((SC_DIRS["hourly"] / city_slug(city.name)).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _argmax_time(frame: pd.DataFrame, column: str, time_column: str = "time_local") -> tuple[float, pd.Timestamp | pd.NaT]:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.notna().sum() == 0:
        return np.nan, pd.NaT
    index = values.idxmax()
    return float(values.loc[index]), frame.loc[index, time_column] if time_column in frame.columns else pd.NaT


def _daily_from_hourly(
    frame: pd.DataFrame, city: City, sc_cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data, annual_qc, variable_qc, anomalies = _validate_hourly(frame, city, sc_cfg)
    data["wind_speed_10m_ms"] = np.hypot(data["u10_ms"], data["v10_ms"])
    data["local_date"] = pd.to_datetime(data["local_date"])
    # Rolling 3 h uses the whole continuous local-time sequence, so a window ending at 00:00/01:00
    # can correctly include the prior local date. All three source hours must be valid and consecutive.
    ordered = data.sort_values("time_local").reset_index(drop=True)
    rolling_values = pd.Series(np.nan, index=ordered.index, dtype=float)
    for index in range(2, len(ordered)):
        window = ordered.iloc[index - 2:index + 1]
        times = window["time_local"].sort_values()
        continuous = (times.diff().dropna() == pd.Timedelta(hours=1)).all()
        precip = pd.to_numeric(window["precipitation_mm"], errors="coerce")
        if continuous and precip.notna().all():
            rolling_values.iloc[index] = float(precip.sum())
    ordered["rolling_3h_precip_mm"] = rolling_values
    rows: list[dict[str, Any]] = []
    for date, day in ordered.groupby("local_date", sort=True):
        precip_hours = int(day["precipitation_mm"].notna().sum())
        u_hours = int(day["u10_ms"].notna().sum())
        v_hours = int(day["v10_ms"].notna().sum())
        wind_hours = int((day["u10_ms"].notna() & day["v10_ms"].notna()).sum())
        gust_hours = int(day["gust_ms"].notna().sum())
        unique_hours = int(day["time_local"].nunique())
        duplicate_hours = int(len(day) - unique_hours)
        missing_hours = max(0, 24 - unique_hours)
        exact_24 = len(day) == 24 and unique_hours == 24
        usable = bool(exact_24 and precip_hours == 24 and u_hours == 24 and v_hours == 24 and wind_hours == 24 and gust_hours == 24)
        row: dict[str, Any] = {
            "city": city.name, "province": city.province,
            "latitude": city.latitude, "longitude": city.longitude,
            "era5_grid_latitude": day["era5_grid_latitude"].iloc[0], "era5_grid_longitude": day["era5_grid_longitude"].iloc[0],
            "date": date, "year": int(date.year), "month": int(date.month), "day_of_year": int(date.dayofyear),
            "calendar_day": date.strftime("%m-%d"), "precipitation_valid_hours": precip_hours,
            "u_wind_valid_hours": u_hours, "v_wind_valid_hours": v_hours, "wind_valid_hours": wind_hours, "gust_valid_hours": gust_hours,
            "unique_hour_count": unique_hours, "duplicate_hour_count": duplicate_hours, "missing_hour_count": missing_hours,
            "strong_convection_usable": usable,
            "data_source": day["data_source"].iloc[0], "method_version": sc_cfg["method_version"],
        }
        if usable:
            row["daily_precip_mm"] = float(pd.to_numeric(day["precipitation_mm"], errors="coerce").sum(min_count=24))
            row["max_1h_precip_mm"], row["max_1h_precip_time"] = _argmax_time(day, "precipitation_mm")
            row["max_3h_precip_mm"], row["max_3h_precip_end_time"] = _argmax_time(day, "rolling_3h_precip_mm")
            row["max_wind_speed_10m_ms"], row["max_wind_speed_10m_time"] = _argmax_time(day, "wind_speed_10m_ms")
            row["max_wind_gust_10m_ms"], row["max_wind_gust_time"] = _argmax_time(day, "gust_ms")
        else:
            for indicator in DAILY_INDICATORS:
                row[indicator] = np.nan
            row["max_1h_precip_time"] = pd.NaT
            row["max_3h_precip_end_time"] = pd.NaT
            row["max_wind_speed_10m_time"] = pd.NaT
            row["max_wind_gust_time"] = pd.NaT
        rows.append(row)
    return pd.DataFrame(rows), annual_qc, variable_qc, anomalies


def build_daily(options: RunOptions, logger: logging.Logger) -> pd.DataFrame:
    sc_cfg = load_sc_config()
    cities = load_confirmed_cities(options.city)
    daily_frames: list[pd.DataFrame] = []
    annual_frames: list[pd.DataFrame] = []
    variable_frames: list[pd.DataFrame] = []
    anomaly_frames: list[pd.DataFrame] = []
    for city in cities:
        hourly = _load_hourly_city(city)
        if hourly.empty:
            logger.warning("无强对流小时数据，跳过日度聚合：%s", city.name)
            continue
        daily, annual_qc, variable_qc, anomalies = _daily_from_hourly(hourly, city, sc_cfg)
        daily_frames.append(daily)
        annual_frames.append(annual_qc)
        variable_frames.append(variable_qc)
        anomaly_frames.append(anomalies)
    if not daily_frames:
        raise FileNotFoundError("没有可用强对流小时数据；请先通过 --probe 并执行 --download。")
    all_daily = pd.concat(daily_frames, ignore_index=True).sort_values(["city", "date"])
    _write_csv(all_daily, SC_DIRS["daily"] / "强对流日度指标.csv")
    all_daily.to_parquet(SC_DIRS["daily"] / "强对流日度指标.parquet", index=False)
    # 下载时可能已经生成报告；这里从持久化小时数据重新计算并覆盖独立流程自己的报告。
    annual = pd.concat(annual_frames, ignore_index=True) if annual_frames else pd.DataFrame()
    variables = pd.concat(variable_frames, ignore_index=True) if variable_frames else pd.DataFrame()
    anomalies = pd.concat(anomaly_frames, ignore_index=True) if anomaly_frames else pd.DataFrame()
    _write_csv(annual, SC_DIRS["quality"] / "强对流数据质量检查_城市年度汇总.csv")
    _write_csv(variables, SC_DIRS["quality"] / "强对流数据质量检查_城市变量汇总.csv")
    _write_csv(anomalies, SC_DIRS["quality"] / "强对流数据异常明细.csv")
    logger.info("强对流日度指标完成：%d 行，严格可用日 %d", len(all_daily), int(all_daily["strong_convection_usable"].sum()))
    return all_daily


def _calendar_days_365() -> list[str]:
    return pd.date_range("2001-01-01", "2001-12-31", freq="D").strftime("%m-%d").tolist()


def _circular_days(day: str, radius: int) -> list[str]:
    days = _calendar_days_365()
    index = days.index(day)
    return [days[(index + offset) % len(days)] for offset in range(-radius, radius + 1)]


def _three_month_days(day: str) -> list[str]:
    timestamp = pd.Timestamp(f"2001-{day}")
    months = {(timestamp.month - 2) % 12 + 1, timestamp.month, timestamp.month % 12 + 1}
    return [value for value in _calendar_days_365() if int(value[:2]) in months]


def _threshold_sample(city_daily: pd.DataFrame, indicator: str, calendar_days: Sequence[str], wet_day_threshold_mm: float) -> pd.Series:
    sample = city_daily[city_daily["calendar_day"].isin(calendar_days)]
    values = pd.to_numeric(sample[indicator], errors="coerce")
    if indicator in PRECIP_INDICATORS:
        values = values[sample["daily_precip_mm"].ge(wet_day_threshold_mm)]
    return values.dropna()


def build_thresholds(options: RunOptions, logger: logging.Logger) -> pd.DataFrame:
    sc_cfg = load_sc_config()
    path = SC_DIRS["daily"] / "强对流日度指标.parquet"
    if not path.exists():
        raise FileNotFoundError("缺少强对流日度指标；请先执行 --build-daily。")
    daily = pd.read_parquet(path)
    daily["date"] = pd.to_datetime(daily["date"])
    baseline = daily[(daily["date"] >= pd.Timestamp(sc_cfg["baseline_start"])) & (daily["date"] <= pd.Timestamp(sc_cfg["baseline_end"])) & daily["strong_convection_usable"]].copy()
    baseline = baseline[baseline["calendar_day"] != "02-29"]
    rows: list[dict[str, Any]] = []
    for (city, province), city_daily in baseline.groupby(["city", "province"], sort=True):
        for indicator in DAILY_INDICATORS:
            rule = f"有效湿日（daily_precip_mm >= {sc_cfg['wet_day_threshold_mm']}）" if indicator in PRECIP_INDICATORS else "所有严格有效日"
            for day in _calendar_days_365():
                selected_days = _circular_days(day, int(sc_cfg["threshold_window_days"]))
                sample = _threshold_sample(city_daily, indicator, selected_days, float(sc_cfg["wet_day_threshold_mm"]))
                used_rule = f"循环±{sc_cfg['threshold_window_days']}日；{rule}"
                window_days = 2 * int(sc_cfg["threshold_window_days"]) + 1
                if len(sample) < int(sc_cfg["min_threshold_samples"]):
                    selected_days = _circular_days(day, int(sc_cfg["expanded_window_days"]))
                    sample = _threshold_sample(city_daily, indicator, selected_days, float(sc_cfg["wet_day_threshold_mm"]))
                    used_rule = f"扩展循环±{sc_cfg['expanded_window_days']}日；{rule}"
                    window_days = 2 * int(sc_cfg["expanded_window_days"]) + 1
                if len(sample) < int(sc_cfg["min_threshold_samples"]):
                    selected_days = _three_month_days(day)
                    sample = _threshold_sample(city_daily, indicator, selected_days, float(sc_cfg["wet_day_threshold_mm"]))
                    used_rule = f"目标月及相邻月份；{rule}"
                    window_days = len(selected_days)
                usable = len(sample) >= int(sc_cfg["min_threshold_samples"])
                rows.append({
                    "city": city, "province": province, "calendar_day": day, "indicator": indicator,
                    "q95": float(np.quantile(sample, 0.95, method="linear")) if usable else np.nan,
                    "q99": float(np.quantile(sample, 0.99, method="linear")) if usable else np.nan,
                    "sample_count": int(len(sample)), "window_days": window_days, "sample_rule": used_rule,
                    "threshold_usable": usable, "baseline_start": sc_cfg["baseline_start"], "baseline_end": sc_cfg["baseline_end"],
                    "quantile_method": "linear", "note": "" if usable else f"样本不足 {len(sample)} < {sc_cfg['min_threshold_samples']}；阈值为 NaN",
                })
    thresholds = pd.DataFrame(rows)
    interpolated: list[dict[str, Any]] = []
    for keys, group in thresholds.groupby(["city", "province", "indicator"], sort=False):
        left, right = group[group["calendar_day"] == "02-28"], group[group["calendar_day"] == "03-01"]
        if left.empty or right.empty:
            continue
        row = left.iloc[0].to_dict()
        row["calendar_day"] = "02-29"
        row["q95"] = np.nanmean([left.iloc[0]["q95"], right.iloc[0]["q95"]])
        row["q99"] = np.nanmean([left.iloc[0]["q99"], right.iloc[0]["q99"]])
        row["sample_count"] = min(int(left.iloc[0]["sample_count"]), int(right.iloc[0]["sample_count"]))
        row["threshold_usable"] = bool(left.iloc[0]["threshold_usable"] and right.iloc[0]["threshold_usable"])
        row["sample_rule"] = "2月28日与3月1日动态阈值线性平均"
        row["note"] = "2月29日采用相邻日阈值平均"
        interpolated.append(row)
    thresholds = pd.concat([thresholds, pd.DataFrame(interpolated)], ignore_index=True).sort_values(["city", "indicator", "calendar_day"])
    _write_csv(thresholds, SC_DIRS["thresholds"] / "1991—2020年强对流动态阈值.csv")
    thresholds.to_parquet(SC_DIRS["thresholds"] / "1991—2020年强对流动态阈值.parquet", index=False)
    _write_csv(thresholds[~thresholds["threshold_usable"]], SC_DIRS["quality"] / "强对流阈值样本不足明细.csv")
    logger.info("强对流阈值完成：%d 行，可用 %d 行", len(thresholds), int(thresholds["threshold_usable"].sum()))
    return thresholds


def _merge_thresholds(daily: pd.DataFrame, thresholds: pd.DataFrame, indicator: str) -> pd.DataFrame:
    subset = thresholds[thresholds["indicator"] == indicator][["city", "calendar_day", "q95", "q99", "threshold_usable"]].rename(columns={"q95": f"{indicator}_q95", "q99": f"{indicator}_q99", "threshold_usable": f"{indicator}_threshold_usable"})
    return daily.merge(subset, on=["city", "calendar_day"], how="left", validate="many_to_one")


def _minimum_peak_delta_hours(row: pd.Series) -> float:
    rain_times = [row.get("max_1h_precip_time"), row.get("max_3h_precip_end_time")]
    wind_times = [row.get("max_wind_speed_10m_time"), row.get("max_wind_gust_time")]
    deltas = []
    for rain in rain_times:
        for wind in wind_times:
            if pd.notna(rain) and pd.notna(wind):
                deltas.append(abs((pd.Timestamp(rain) - pd.Timestamp(wind)).total_seconds()) / 3600.0)
    return min(deltas) if deltas else np.nan


def _ratio(value: Any, threshold: Any) -> float:
    if pd.isna(value) or pd.isna(threshold) or float(threshold) <= 0:
        return np.nan
    return float(value) / float(threshold)


def _event_windows(detail: pd.DataFrame, version: str, sc_cfg: dict[str, Any]) -> pd.DataFrame:
    flag_column = "event_p95_flag" if version == "P95" else "event_p99_flag"
    active = detail[detail[flag_column]].copy()
    rows: list[dict[str, Any]] = []
    for (city, province), group in active.groupby(["city", "province"], sort=True):
        group = group.sort_values("date").copy()
        group["_block"] = pd.to_datetime(group["date"]).diff().dt.days.ne(1).cumsum()
        for sequence, (_, event) in enumerate(group.groupby("_block"), start=1):
            event = event.sort_values("date")
            start, end = pd.Timestamp(event["date"].iloc[0]), pd.Timestamp(event["date"].iloc[-1])
            types = sorted(set(event["event_type"].dropna()) - {"无事件"})
            p1_value, p1_time = _argmax_time(event, "max_1h_precip_mm", "max_1h_precip_time")
            p3_value, p3_time = _argmax_time(event, "max_3h_precip_mm", "max_3h_precip_end_time")
            dp_value, _ = _argmax_time(event, "daily_precip_mm", "date")
            wind_value, wind_time = _argmax_time(event, "max_wind_speed_10m_ms", "max_wind_speed_10m_time")
            gust_value, gust_time = _argmax_time(event, "max_wind_gust_10m_ms", "max_wind_gust_time")
            precip_q95 = np.nanmax(np.asarray([
                _ratio(row["max_1h_precip_mm"], row["max_1h_precip_mm_q95"]) for _, row in event.iterrows()
            ] + [
                _ratio(row["max_3h_precip_mm"], row["max_3h_precip_mm_q95"]) for _, row in event.iterrows()
            ], dtype=float))
            precip_q99 = np.nanmax(np.asarray([
                _ratio(row["max_1h_precip_mm"], row["max_1h_precip_mm_q99"]) for _, row in event.iterrows()
            ] + [
                _ratio(row["max_3h_precip_mm"], row["max_3h_precip_mm_q99"]) for _, row in event.iterrows()
            ], dtype=float))
            wind_q95 = np.nanmax(np.asarray([
                _ratio(row["max_wind_speed_10m_ms"], row["max_wind_speed_10m_ms_q95"]) for _, row in event.iterrows()
            ] + [
                _ratio(row["max_wind_gust_10m_ms"], row["max_wind_gust_10m_ms_q95"]) for _, row in event.iterrows()
            ], dtype=float))
            wind_q99 = np.nanmax(np.asarray([
                _ratio(row["max_wind_speed_10m_ms"], row["max_wind_speed_10m_ms_q99"]) for _, row in event.iterrows()
            ] + [
                _ratio(row["max_wind_gust_10m_ms"], row["max_wind_gust_10m_ms_q99"]) for _, row in event.iterrows()
            ], dtype=float))
            rows.append({
                "event_id": f"{version}_{city_slug(city)}_{sequence:04d}", "threshold_version": version,
                "city": city, "province": province, "start_date": start, "end_date": end,
                "duration_days": int((end - start).days + 1), "event_days": int(len(event)),
                "event_level": "P99级" if event["event_p99_flag"].any() else "P95级",
                "event_type": "；".join(types), "strict_compound_days": int(event["strict_compound"].sum()),
                "same_day_compound_days": int(event["same_day_compound"].sum()),
                "peak_1h_precip_mm": p1_value, "peak_1h_precip_time": p1_time,
                "peak_3h_precip_mm": p3_value, "peak_3h_precip_time": p3_time,
                "peak_daily_precip_mm": dp_value, "peak_wind_speed_10m_ms": wind_value, "peak_wind_speed_time": wind_time,
                "peak_wind_gust_10m_ms": gust_value, "peak_wind_gust_time": gust_time,
                "max_precip_q95_ratio": precip_q95, "max_precip_q99_ratio": precip_q99,
                "max_wind_q95_ratio": wind_q95, "max_wind_q99_ratio": wind_q99,
                "data_source": event["data_source"].iloc[0], "method_version": sc_cfg["method_version"],
                "note": "强对流代理事件：基于 ERA5 降水和近地面风场；不等同雷暴、冰雹、龙卷或已确认灾害。",
            })
    return pd.DataFrame(rows, columns=EVENT_WINDOW_COLUMNS)


def detect_events(options: RunOptions, logger: logging.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg, sc_cfg = load_config(), load_sc_config()
    daily_path = SC_DIRS["daily"] / "强对流日度指标.parquet"
    threshold_path = SC_DIRS["thresholds"] / "1991—2020年强对流动态阈值.parquet"
    if not daily_path.exists() or not threshold_path.exists():
        raise FileNotFoundError("缺少强对流日度指标或阈值；请依次执行 --build-daily、--build-thresholds。")
    daily = pd.read_parquet(daily_path)
    daily["date"] = pd.to_datetime(daily["date"])
    _, end = _date_range_from_project(options, cfg, sc_cfg)
    daily = daily[(daily["date"] >= pd.Timestamp(cfg["event_start_date"])) & (daily["date"] <= end)].copy()
    thresholds = pd.read_parquet(threshold_path)
    for indicator in DAILY_INDICATORS:
        daily = _merge_thresholds(daily, thresholds, indicator)
    usable = daily["strong_convection_usable"].fillna(False)
    for indicator in DAILY_INDICATORS:
        daily[f"{indicator}_threshold_usable"] = daily[f"{indicator}_threshold_usable"].fillna(False)
    daily["rain_p95_flag"] = usable & (
        (daily["max_1h_precip_mm"] >= daily["max_1h_precip_mm_q95"]) |
        (daily["max_3h_precip_mm"] >= daily["max_3h_precip_mm_q95"])
    )
    daily["rain_p99_flag"] = usable & (
        (daily["max_1h_precip_mm"] >= daily["max_1h_precip_mm_q99"]) |
        (daily["max_3h_precip_mm"] >= daily["max_3h_precip_mm_q99"])
    )
    daily["wind_p95_flag"] = usable & (
        (daily["max_wind_speed_10m_ms"] >= daily["max_wind_speed_10m_ms_q95"]) |
        (daily["max_wind_gust_10m_ms"] >= daily["max_wind_gust_10m_ms_q95"])
    )
    daily["wind_p99_flag"] = usable & (
        (daily["max_wind_speed_10m_ms"] >= daily["max_wind_speed_10m_ms_q99"]) |
        (daily["max_wind_gust_10m_ms"] >= daily["max_wind_gust_10m_ms_q99"])
    )
    daily["daily_precip_p95_auxiliary"] = usable & daily["daily_precip_mm"].ge(daily["daily_precip_mm_q95"])
    daily["daily_precip_p99_auxiliary"] = usable & daily["daily_precip_mm"].ge(daily["daily_precip_mm_q99"])
    daily["same_day_compound"] = daily["rain_p95_flag"] & daily["wind_p95_flag"]
    daily["compound_peak_time_difference_hours"] = daily.apply(_minimum_peak_delta_hours, axis=1)
    daily["strict_compound"] = daily["same_day_compound"] & daily["compound_peak_time_difference_hours"].le(float(sc_cfg["compound_time_window_hours"]))
    daily["event_p95_flag"] = daily["rain_p95_flag"] | daily["wind_p95_flag"]
    daily["event_p99_flag"] = daily["rain_p99_flag"] | daily["wind_p99_flag"]
    daily["event_level"] = np.where(daily["event_p99_flag"], "P99级", np.where(daily["event_p95_flag"], "P95级", "无事件"))
    daily["event_type"] = np.select(
        [daily["strict_compound"], daily["same_day_compound"], daily["rain_p95_flag"], daily["wind_p95_flag"]],
        ["降水—大风复合型", "日尺度复合型", "短时强降水型", "大风代理型"],
        default="无事件",
    )
    _write_csv(daily, SC_DIRS["events"] / "强对流逐日判定结果.csv")
    daily.to_parquet(SC_DIRS["events"] / "强对流逐日判定结果.parquet", index=False)
    events_p95 = _event_windows(daily, "P95", sc_cfg)
    events_p99 = _event_windows(daily, "P99", sc_cfg)
    _write_csv(events_p95, SC_DIRS["events"] / "强对流事件窗口.csv")
    _write_csv(events_p95, SC_DIRS["events"] / "强对流事件窗口_P95.csv")
    _write_csv(events_p99, SC_DIRS["events"] / "强对流事件窗口_P99.csv")
    events_p95.to_parquet(SC_DIRS["events"] / "强对流事件窗口.parquet", index=False)
    logger.info("强对流代理事件识别完成：P95 窗口 %d，P99 窗口 %d", len(events_p95), len(events_p99))
    return daily, events_p95


def build_summary(options: RunOptions, logger: logging.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_path = SC_DIRS["events"] / "强对流逐日判定结果.parquet"
    events_path = SC_DIRS["events"] / "强对流事件窗口.parquet"
    if not daily_path.exists() or not events_path.exists():
        raise FileNotFoundError("缺少强对流事件结果；请先执行 --detect-events。")
    daily, events = pd.read_parquet(daily_path), pd.read_parquet(events_path)
    cities = load_confirmed_cities(options.city)
    city_summary = events.groupby(["city", "province"], dropna=False).agg(
        p95_event_count=("event_id", "count"), p99_event_count=("event_level", lambda value: int((value == "P99级").sum())),
        event_days=("event_days", "sum"), max_duration_days=("duration_days", "max"),
        strict_compound_days=("strict_compound_days", "sum"), same_day_compound_days=("same_day_compound_days", "sum"),
    ).reset_index() if not events.empty else pd.DataFrame(columns=["city", "province", "p95_event_count", "p99_event_count", "event_days", "max_duration_days", "strict_compound_days", "same_day_compound_days"])
    city_summary = pd.DataFrame({"city": [city.name for city in cities], "province": [city.province for city in cities]}).merge(city_summary, on=["city", "province"], how="left").fillna(0)
    _write_csv(city_summary, SC_DIRS["events"] / "强对流城市统计汇总.csv")
    configured = pd.DataFrame({"city": [city.name for city in cities], "province": [city.province for city in cities]})
    totals = configured.groupby("province")["city"].nunique().rename("total_configured_city_count")
    active = daily[daily["event_p95_flag"]].copy()
    active["date"] = pd.to_datetime(active["date"])
    province_daily = active.groupby(["province", "date"], dropna=False).agg(
        affected_city_count=("city", "nunique"), p95_city_count=("event_p95_flag", "sum"), p99_city_count=("event_p99_flag", "sum"),
        rain_type_city_count=("rain_p95_flag", "sum"), wind_type_city_count=("wind_p95_flag", "sum"), compound_type_city_count=("same_day_compound", "sum"),
    ).reset_index()
    dates = pd.date_range(pd.to_datetime(daily["date"]).min(), pd.to_datetime(daily["date"]).max(), freq="D")
    grid = pd.MultiIndex.from_product([totals.index, dates], names=["province", "date"]).to_frame(index=False)
    province_daily = grid.merge(province_daily, on=["province", "date"], how="left").merge(totals.reset_index(), on="province", how="left").fillna(0)
    province_daily["affected_city_ratio"] = province_daily["affected_city_count"] / province_daily["total_configured_city_count"]
    _write_csv(province_daily, SC_DIRS["events"] / "强对流省级逐日汇总.csv")
    window_rows: list[dict[str, Any]] = []
    for province, group in province_daily[province_daily["affected_city_count"] > 0].groupby("province"):
        group = group.sort_values("date").copy()
        group["block"] = group["date"].diff().dt.days.ne(1).cumsum()
        for _, block in group.groupby("block"):
            relevant = active[(active["province"] == province) & (active["date"] >= block["date"].min()) & (active["date"] <= block["date"].max())]
            affected = sorted(relevant["city"].unique())
            window_rows.append({
                "province": province, "start_date": block["date"].min(), "end_date": block["date"].max(),
                "cities": "；".join(affected), "affected_city_count": len(affected),
                "coverage_ratio_max": block["affected_city_ratio"].max(),
                "highest_level": "P99级" if relevant["event_p99_flag"].any() else "P95级",
                "event_types": "；".join(sorted(set(relevant["event_type"]) - {"无事件"})),
                "note": "客观城市覆盖统计，不定义省级强对流事件。",
            })
    province_windows = pd.DataFrame(window_rows, columns=[
        "province", "start_date", "end_date", "cities", "affected_city_count", "coverage_ratio_max", "highest_level", "event_types", "note",
    ])
    _write_csv(province_windows, SC_DIRS["events"] / "强对流省级事件窗口汇总.csv")
    logger.info("强对流城市/省级汇总完成：城市 %d，省级逐日 %d", len(city_summary), len(province_daily))
    return city_summary, province_daily


def match_channels(options: RunOptions, logger: logging.Logger) -> dict[str, pd.DataFrame]:
    events_path = SC_DIRS["events"] / "强对流事件窗口.parquet"
    if not events_path.exists():
        raise FileNotFoundError("缺少强对流事件窗口；请先执行 --detect-events。")
    events = pd.read_parquet(events_path)
    cfg = load_config()
    records = {record["城市标准名称"]: record for record in get_city_records(cfg)}
    receiving = set(cfg["cities_config"].get("receiving_cities", []))
    lines = cfg["cities_config"].get("lines", [])
    base_columns = ["event_id", "threshold_version", "city", "province", "start_date", "end_date", "event_level", "event_type"]
    channel_rows: list[dict[str, Any]] = []
    section_rows: list[dict[str, Any]] = []
    line_rows: list[dict[str, Any]] = []
    for _, event in events.iterrows():
        common = {key: event.get(key) for key in base_columns}
        if event["city"] in receiving:
            channel_rows.append({**common, "object_type": "跨区通道受端城市代理", "object_name": "跨区通道受端城市", "endpoint_role": "受端城市", "matching_status": "气象暴露", "confirmed_operational_impact": False, "confirmed_fault": False, "evidence": "城市点位强对流代理事件与受端城市空间匹配；不代表已确认运行影响或故障。"})
        for line in lines:
            if event["city"] not in {line["start"], line["end"]}:
                continue
            role = "起点城市" if event["city"] == line["start"] else "终点城市"
            item = {**common, "object_name": line["name"], "endpoint_role": role, "matching_status": "气象暴露", "confirmed_operational_impact": False, "confirmed_fault": False, "evidence": "线路端点城市代理匹配；不代表整条线路走廊覆盖、运行影响或故障。"}
            section_rows.append({**item, "object_type": "省间断面"})
            line_rows.append({**item, "object_type": "输电线路"})
    outputs = {
        "强对流代理事件_跨区通道匹配结果.csv": pd.DataFrame(channel_rows, columns=MATCH_COLUMNS),
        "强对流代理事件_省间断面匹配结果.csv": pd.DataFrame(section_rows, columns=MATCH_COLUMNS),
        "强对流代理事件_输电线路匹配结果.csv": pd.DataFrame(line_rows, columns=MATCH_COLUMNS),
    }
    for name, frame in outputs.items():
        _write_csv(frame, SC_DIRS["matching"] / name)
    logger.info("输电对象匹配完成：跨区通道 %d，省间断面 %d，线路 %d", len(channel_rows), len(section_rows), len(line_rows))
    return outputs


def write_method_metadata(options: RunOptions) -> None:
    cfg, sc_cfg = load_config(), load_sc_config()
    start, end = _date_range_from_project(options, cfg, sc_cfg)
    metadata = {
        "method_version": sc_cfg["method_version"], "formal_name": "强对流代理事件",
        "data_source": "Copernicus Climate Data Store ERA5 hourly single levels",
        "selected_dataset": sc_cfg["dataset"],
        "dataset_selection_reason": "四项核心变量使用同一 ERA5 single-levels 数据集；不自动切换到 time-series 产品。",
        "core_variables": CORE_REQUEST_NAMES, "timezone": sc_cfg["timezone"],
        "research_period": [start.date().isoformat(), end.date().isoformat()],
        "baseline_period": [sc_cfg["baseline_start"], sc_cfg["baseline_end"]],
        "daily_usability": "每个本地自然日降水、U、V、阵风均为 24 个有效小时，否则全部强对流日指标为 NaN 且不参与阈值/判定。",
        "precipitation": "总降水 m 转 mm；仅在返回 forecast_reference_time 和递增 step 证明为累计序列时差分。",
        "quantile_interpolation": sc_cfg["quantile_interpolation"],
        "wet_day_rule": "降水阈值样本仅使用 daily_precip_mm >= 1.0 的严格有效湿日。",
        "event_interpretation": "基于降水和近地面风场的强对流风险代理，不能等同雷暴、雷电、冰雹、龙卷或已确认灾害。",
    }
    write_json(SC_DIRS["metadata"] / "强对流方法与数据源说明.json", metadata)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="独立 CDS ERA5 强对流代理事件流程")
    actions = parser.add_mutually_exclusive_group(required=False)
    actions.add_argument("--check-access", action="store_true", help="检查 CDS 客户端和 .cdsapirc 配置")
    actions.add_argument("--probe", action="store_true", help="武汉市 2020-06-01 至 2020-06-03 分阶段核心变量探测")
    actions.add_argument("--download", action="store_true", help="下载全部强对流 ERA5 小时数据")
    actions.add_argument("--retry-failed", action="store_true", help="只重试 failed_requests.jsonl 中的强对流原子请求")
    actions.add_argument("--status", action="store_true", help="输出正式下载任务的缓存完成度，不访问 CDS")
    actions.add_argument("--build-daily", action="store_true", help="由小时数据构建严格日度指标")
    actions.add_argument("--build-thresholds", action="store_true", help="计算 1991—2020 动态 P95/P99 阈值")
    actions.add_argument("--detect-events", action="store_true", help="识别逐日和连续事件窗口")
    actions.add_argument("--build-summary", action="store_true", help="生成城市和省级客观汇总")
    actions.add_argument("--match-channels", action="store_true", help="生成独立输电对象气象暴露匹配")
    actions.add_argument("--all", action="store_true", help="依次执行访问检查、探测、下载、统计与匹配")
    parser.add_argument("--plan", action="store_true", help="仅构造并输出请求计划；必须与 --probe 或 --download 一起使用，不连接 CDS")
    parser.add_argument("--resume", action="store_true", default=True, help="启用断点续传（默认）")
    parser.add_argument("--force", action="store_true", help="仅强制重下载/重写本独立强对流目录中的目标结果")
    parser.add_argument("--city", help="仅处理一个已确认城市")
    parser.add_argument("--start-date", help="覆盖本次操作起始日期，YYYY-MM-DD")
    parser.add_argument("--end-date", help="覆盖本次操作结束日期，YYYY-MM-DD")
    parser.add_argument("--baseline-only", action="store_true", help="下载/处理 1991—2020 基准期")
    parser.add_argument("--research-only", action="store_true", help="下载/处理原项目事件研究期")
    parser.add_argument("--year", dest="years", action="append", type=int, help="仅计划/下载指定年份；可重复传入")
    parser.add_argument("--month", dest="months", action="append", type=int, choices=range(1, 13), help="仅计划/下载指定月份；可重复传入")
    parser.add_argument("--variable-group", dest="variable_groups", action="append", help="仅计划/下载指定变量组（precipitation、wind、gust）")
    parsed = parser.parse_args(argv)
    if not any(getattr(parsed, name) for name in ("check_access", "probe", "download", "retry_failed", "status", "build_daily", "build_thresholds", "detect_events", "build_summary", "match_channels", "all")):
        parser.error("必须选择一个操作，例如 --plan --probe 或 --download")
    if parsed.plan and not (parsed.probe or parsed.download):
        parser.error("--plan 必须与 --probe 或 --download 一起使用")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logger = setup_sc_logging()
    options = RunOptions(
        resume=args.resume, force=args.force, city=args.city,
        start_date=pd.Timestamp(args.start_date) if args.start_date else None,
        end_date=pd.Timestamp(args.end_date) if args.end_date else None,
        baseline_only=args.baseline_only, research_only=args.research_only,
        years=tuple(args.years or ()), months=tuple(args.months or ()), variable_groups=tuple(args.variable_groups or ()),
    )
    try:
        write_method_metadata(options)
        if args.plan:
            tasks = ([*build_download_plan(options, probe=True, probe_stage=1), *build_download_plan(options, probe=True, probe_stage=2)]
                     if args.probe else build_download_plan(options, probe=False))
            path = write_download_plan(tasks, probe=args.probe, logger=logger)
            logger.info("计划模式完成：%s；未连接 CDS、未创建下载任务。", path)
            return 0
        if args.check_access:
            return 0 if check_access(logger) else 2
        if args.probe:
            if not check_access(logger):
                return 2
            probe(options, logger)
        elif args.download:
            if not check_access(logger):
                return 2
            download_all(options, logger)
        elif args.retry_failed:
            if not check_access(logger):
                return 2
            retry_failed(options, logger)
        elif args.status:
            download_status(options, logger)
        elif args.build_daily:
            build_daily(options, logger)
        elif args.build_thresholds:
            build_thresholds(options, logger)
        elif args.detect_events:
            detect_events(options, logger)
        elif args.build_summary:
            build_summary(options, logger)
        elif args.match_channels:
            match_channels(options, logger)
        elif args.all:
            if not check_access(logger):
                return 2
            probe(options, logger)
            download_all(options, logger)
            build_daily(options, logger)
            build_thresholds(options, logger)
            detect_events(options, logger)
            build_summary(options, logger)
            match_channels(options, logger)
        logger.info("强对流代理流程完成。结果根目录：%s", SC_ROOT.resolve())
        return 0
    except Exception as exc:
        logger.exception("强对流代理流程失败：%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
