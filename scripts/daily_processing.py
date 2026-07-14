from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from project_utils import (
    DATA_DIR,
    append_records,
    city_slug,
    export_excel,
    get_city_records,
    load_config,
    output_path,
    require_file,
    setup_logging,
)


NONNEGATIVE_COLUMNS = ["precipitation", "rain", "wind_speed_10m", "wind_gusts_10m"]
CORE_HOURLY_COLUMNS = [
    "temperature_2m", "apparent_temperature", "relative_humidity_2m", "dew_point_2m",
    "precipitation", "rain", "weather_code", "wind_speed_10m", "wind_gusts_10m",
]


def validate_hourly_weather(frame: pd.DataFrame, city: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    df = frame.copy()
    city = city or (str(df["城市"].iloc[0]) if "城市" in df and not df.empty else "")
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")
    duplicated = df["time"].duplicated(keep=False)
    duplicate_count = int(duplicated.sum())
    # Duplicate timestamps are invalid for aggregation; keep the first and report all duplicates.
    df = df.drop_duplicates("time", keep="first")
    expected = pd.date_range(df["time"].min(), df["time"].max(), freq="h") if not df.empty else pd.DatetimeIndex([])
    missing_timestamps = expected.difference(pd.DatetimeIndex(df["time"]))
    negative_counts: dict[str, int] = {}
    for col in NONNEGATIVE_COLUMNS:
        if col in df:
            numeric = pd.to_numeric(df[col], errors="coerce")
            mask = numeric < 0
            negative_counts[col] = int(mask.sum())
            # Physical-invalid negative values become missing; no value is fabricated.
            df.loc[mask, col] = np.nan
    for col in CORE_HOURLY_COLUMNS:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    suspicious = (
        (df["temperature_2m"] < -60) | (df["temperature_2m"] > 60) |
        (df["relative_humidity_2m"] < 0) | (df["relative_humidity_2m"] > 100) |
        (df["wind_gusts_10m"] > 80) | (df["precipitation"] > 200)
    )
    df["可疑极值标记"] = suspicious.fillna(False)
    local_time = df["time"]
    if local_time.dt.tz is None:
        df["本地时间"] = local_time.dt.tz_localize(cfg["timezone"], ambiguous="NaT", nonexistent="NaT")
    else:
        df["本地时间"] = local_time.dt.tz_convert(cfg["timezone"])
    df["本地日期"] = df["本地时间"].dt.tz_localize(None).dt.normalize()
    df["年份"] = df["本地日期"].dt.year
    qc_rows: list[dict[str, Any]] = [{
        "检查类别": "小时连续性", "城市": city, "年份": None, "变量": "time",
        "记录数": len(df), "有效数": len(df), "有效率": 1.0 if len(df) else 0.0,
        "重复时间数": duplicate_count, "缺失时间数": len(missing_timestamps),
        "负值数": sum(negative_counts.values()), "可疑极值数": int(df["可疑极值标记"].sum()),
        "检查状态": "通过" if duplicate_count == 0 and len(missing_timestamps) == 0 else "失败",
        "备注": "重复时间去重保留首条；缺失时间未填补",
    }]
    for year, part in df.groupby("年份"):
        theoretical = 8784 if pd.Timestamp(year=int(year), month=12, day=31).is_leap_year else 8760
        # Current/partial years use covered hours rather than a full-year denominator.
        covered = int((part["本地时间"].max() - part["本地时间"].min()).total_seconds() / 3600) + 1
        denominator = min(theoretical, covered)
        for col in CORE_HOURLY_COLUMNS:
            valid = int(part[col].notna().sum())
            qc_rows.append({
                "检查类别": "年度小时变量有效率", "城市": city, "年份": int(year), "变量": col,
                "记录数": denominator, "有效数": valid, "有效率": valid / denominator if denominator else np.nan,
                "重复时间数": 0, "缺失时间数": max(denominator - len(part), 0),
                "负值数": negative_counts.get(col, 0), "可疑极值数": int(part["可疑极值标记"].sum()),
                "检查状态": "通过" if valid == denominator else "注意", "备注": "未进行任何插值或填充",
            })
    return df, pd.DataFrame(qc_rows)


def calculate_rolling_3h_precipitation(day: pd.DataFrame, precip_col: str = "precipitation") -> float:
    if day.empty or precip_col not in day:
        return np.nan
    part = day.sort_values("本地时间")[["本地时间", precip_col]].reset_index(drop=True)
    values: list[float] = []
    for i in range(len(part) - 2):
        window = part.iloc[i:i + 3]
        if window[precip_col].notna().all():
            diffs = window["本地时间"].diff().dropna().dt.total_seconds().div(3600)
            if (diffs == 1).all():
                values.append(float(window[precip_col].sum()))
    return max(values) if values else np.nan


def aggregate_hourly_to_daily(hourly: pd.DataFrame, city: str | None = None, province: str | None = None) -> pd.DataFrame:
    cfg = load_config()
    city = city or str(hourly["城市"].iloc[0])
    province = province or str(hourly["省份"].iloc[0])
    thunder_codes = set(cfg["thunderstorm_weather_codes"])
    rows: list[dict[str, Any]] = []
    for local_date, day in hourly.groupby("本地日期", sort=True):
        effective_hours = int(day["temperature_2m"].notna().sum())
        complete = effective_hours >= int(cfg["minimum_valid_hours_per_day"])
        thunder = day["weather_code"].isin(thunder_codes)
        rain_hours = int((day["precipitation"].fillna(0) > 0).sum())
        first = day.iloc[0]
        rows.append({
            "城市": city, "省份": province, "日期": pd.Timestamp(local_date), "年份": pd.Timestamp(local_date).year,
            "月份": pd.Timestamp(local_date).month, "日历日": pd.Timestamp(local_date).strftime("%m-%d"),
            "纬度": first.get("请求纬度"), "经度": first.get("请求经度"),
            "API返回纬度": first.get("API返回纬度"), "API返回经度": first.get("API返回经度"), "API返回海拔": first.get("API返回海拔"),
            "日最高气温_C": day["temperature_2m"].max(skipna=True), "日最低气温_C": day["temperature_2m"].min(skipna=True),
            "日平均气温_C": day["temperature_2m"].mean(skipna=True),
            "日最高体感温度_C": day["apparent_temperature"].max(skipna=True),
            "日最低体感温度_C": day["apparent_temperature"].min(skipna=True),
            "日平均相对湿度_%": day["relative_humidity_2m"].mean(skipna=True),
            "日平均露点温度_C": day["dew_point_2m"].mean(skipna=True),
            "日累计降水_mm": day["precipitation"].sum(min_count=1),
            "日最大1小时降水_mm": day["precipitation"].max(skipna=True),
            "日最大连续3小时降水_mm": calculate_rolling_3h_precipitation(day),
            "日降水小时数": rain_hours, "日最大10米风速_ms": day["wind_speed_10m"].max(skipna=True),
            "日最大10米阵风_ms": day["wind_gusts_10m"].max(skipna=True),
            "日雷暴天气代码小时数": int(thunder.sum()), "日是否出现雷暴天气代码": bool(thunder.any()),
            "有效小时数": effective_hours, "数据完整状态": "完整" if complete else "日数据不完整",
            "数据模型": cfg["model"], "数据来源": "Open-Meteo Historical Weather API / ERA5-Land",
            "可疑极值小时数": int(day["可疑极值标记"].sum()),
        })
    return pd.DataFrame(rows)


def _load_city_hourly(city: str) -> pd.DataFrame:
    files = sorted((DATA_DIR / "hourly_parquet" / city_slug(city)).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _load_direct_daily(city: str) -> pd.DataFrame:
    files = sorted((DATA_DIR / "intermediate" / "api_daily" / city_slug(city)).glob("*.parquet"))
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True) if files else pd.DataFrame()


def _crosscheck_daily(aggregated: pd.DataFrame, direct: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    if direct.empty:
        aggregated["API日最高气温_C"] = np.nan
        aggregated["API日最低气温_C"] = np.nan
        return aggregated, pd.DataFrame([{"检查类别": "日尺度交叉校验", "检查状态": "注意", "备注": "缺少 API 直接日值"}])
    direct = direct.rename(columns={"time": "日期", "temperature_2m_max": "API日最高气温_C", "temperature_2m_min": "API日最低气温_C"})
    direct["日期"] = pd.to_datetime(direct["日期"]).dt.normalize()
    keep = ["日期", "API日最高气温_C", "API日最低气温_C"]
    merged = aggregated.merge(direct[keep].drop_duplicates("日期"), on="日期", how="left")
    merged["日最高气温差值_C"] = merged["日最高气温_C"] - merged["API日最高气温_C"]
    merged["日最低气温差值_C"] = merged["日最低气温_C"] - merged["API日最低气温_C"]
    tolerance = float(cfg["daily_crosscheck_tolerance_c"])
    bad = merged[(merged["日最高气温差值_C"].abs() > tolerance) | (merged["日最低气温差值_C"].abs() > tolerance)]
    qc = bad[["城市", "省份", "日期", "日最高气温差值_C", "日最低气温差值_C"]].copy()
    if not qc.empty:
        qc["检查类别"] = "日尺度交叉校验"
        qc["检查状态"] = "失败"
        qc["备注"] = f"小时聚合值与 API 直接日值差异超过 {tolerance}°C；未静默覆盖"
    return merged, qc


def build_all_daily_weather(force: bool = False) -> pd.DataFrame:
    logger = setup_logging()
    coord_path = DATA_DIR / "intermediate" / "city_coordinates.parquet"
    require_file(coord_path, "python scripts/01_geocode_cities.py")
    coords = pd.read_parquet(coord_path)
    daily_frames: list[pd.DataFrame] = []
    qc_frames: list[pd.DataFrame] = []
    for _, coord in coords.dropna(subset=["latitude", "longitude"]).iterrows():
        city, province = coord["城市标准名称"], coord["省份"]
        try:
            raw = _load_city_hourly(city)
            if raw.empty:
                logger.warning("缺少小时数据，跳过：%s", city)
                continue
            valid, hourly_qc = validate_hourly_weather(raw, city)
            daily = aggregate_hourly_to_daily(valid, city, province)
            daily, cross_qc = _crosscheck_daily(daily, _load_direct_daily(city))
            daily_frames.append(daily)
            hourly_qc["省份"] = province
            qc_frames.extend([hourly_qc, cross_qc])
            export_excel(output_path("weather", f"{province}_{city}_天气数据_1990_最新日期.xlsx"), {"日度天气": daily})
            logger.info("日度聚合完成：%s，%d 日", city, len(daily))
        except Exception:
            logger.exception("日度聚合失败：%s", city)
    if not daily_frames:
        raise RuntimeError("没有可用于构建日度天气的数据")
    all_daily = pd.concat(daily_frames, ignore_index=True).sort_values(["城市", "日期"])
    all_daily.to_parquet(DATA_DIR / "daily_weather" / "全部城市日度天气_1990_最新日期.parquet", index=False)
    qc = pd.concat([q for q in qc_frames if not q.empty], ignore_index=True, sort=False) if qc_frames else pd.DataFrame()
    qc.to_parquet(DATA_DIR / "intermediate" / "weather_quality.parquet", index=False)
    return all_daily

