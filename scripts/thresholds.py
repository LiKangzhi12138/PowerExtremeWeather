from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from project_utils import DATA_DIR, export_excel, load_config, output_path, require_file, setup_logging


@dataclass(frozen=True)
class ThresholdVariable:
    name: str
    weather_type: str
    unit: str
    direction: str
    precipitation: bool = False


THRESHOLD_VARIABLES = [
    ThresholdVariable("日最高气温_C", "高温", "°C", "高值"),
    ThresholdVariable("日最低气温_C", "低温", "°C", "低值"),
    ThresholdVariable("日最大1小时降水_mm", "强对流代理", "mm", "高值", True),
    ThresholdVariable("日最大连续3小时降水_mm", "强对流代理", "mm", "高值", True),
    ThresholdVariable("日累计降水_mm", "强对流代理", "mm", "高值", True),
    ThresholdVariable("日最大10米阵风_ms", "强对流代理", "m/s", "高值"),
    ThresholdVariable("日最大10米风速_ms", "强对流代理", "m/s", "高值"),
]


def build_calendar_day_index() -> pd.DataFrame:
    dates = pd.date_range("2001-01-01", "2001-12-31", freq="D")
    return pd.DataFrame({
        "日历日": dates.strftime("%m-%d"), "月份": dates.month,
        "日期序号": np.arange(1, 366), "参考日期": dates,
    })


def get_five_day_circular_window(calendar_day: str, window_days: int = 5) -> list[str]:
    if window_days % 2 != 1:
        raise ValueError("threshold_window_days 必须是奇数")
    index = build_calendar_day_index()["日历日"].tolist()
    if calendar_day == "02-29":
        return ["02-27", "02-28", "03-01", "03-02", "03-03"]
    position = index.index(calendar_day)
    radius = window_days // 2
    return [index[(position + offset) % len(index)] for offset in range(-radius, radius + 1)]


def _theoretical_sample_count(start: pd.Timestamp, end: pd.Timestamp, calendar_days: list[str]) -> int:
    dates = pd.date_range(start, end, freq="D")
    dates = dates[~((dates.month == 2) & (dates.day == 29))]
    return int(pd.Series(dates.strftime("%m-%d")).isin(calendar_days).sum())


def _quantiles(series: pd.Series, method: str) -> dict[str, float]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {q: np.nan for q in ["Q01", "Q05", "Q50", "Q95", "Q99"]}
    values = np.quantile(clean.to_numpy(), [0.01, 0.05, 0.50, 0.95, 0.99], method=method)
    return dict(zip(["Q01", "Q05", "Q50", "Q95", "Q99"], values))


def calculate_daily_percentile_thresholds(
    daily: pd.DataFrame,
    baseline_start: str | pd.Timestamp,
    baseline_end: str | pd.Timestamp,
    baseline_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    start, end = pd.Timestamp(baseline_start), pd.Timestamp(baseline_end)
    eligible = daily.copy()
    eligible["日期"] = pd.to_datetime(eligible["日期"])
    eligible = eligible[(eligible["日期"] >= start) & (eligible["日期"] <= end)]
    eligible = eligible[eligible["数据完整状态"] == "完整"]
    eligible = eligible[eligible["日历日"] != "02-29"]
    calendar = build_calendar_day_index()
    rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    min_samples = int(cfg["minimum_threshold_samples"])
    window_days = int(cfg["threshold_window_days"])
    method = cfg["quantile_method"]
    window_map = {day: get_five_day_circular_window(day, window_days) for day in calendar["日历日"]}
    theoretical_map = {day: _theoretical_sample_count(start, end, days) for day, days in window_map.items()}
    for (city, province), city_data in eligible.groupby(["城市", "省份"], sort=True):
        for variable in THRESHOLD_VARIABLES:
            scopes = ["全样本"] + (["湿日条件"] if variable.precipitation else [])
            for scope in scopes:
                scoped = city_data
                if scope == "湿日条件":
                    scoped = scoped[scoped["日累计降水_mm"] >= float(cfg["wet_day_threshold_mm"])]
                values_by_day = {
                    key: pd.to_numeric(part[variable.name], errors="coerce").dropna().to_numpy()
                    for key, part in scoped.groupby("日历日", sort=False)
                }
                for cal in calendar.itertuples(index=False):
                    days = window_map[cal.日历日]
                    arrays = [values_by_day.get(day, np.array([], dtype=float)) for day in days]
                    sample = pd.Series(np.concatenate(arrays), dtype=float) if arrays else pd.Series(dtype=float)
                    valid_count = len(sample)
                    theoretical = theoretical_map[cal.日历日]
                    sufficient = valid_count >= min_samples
                    qs = _quantiles(sample, method) if sufficient else {q: np.nan for q in ["Q01", "Q05", "Q50", "Q95", "Q99"]}
                    zero_ratio = np.nan
                    if variable.precipitation and scope == "全样本":
                        clean = pd.to_numeric(sample, errors="coerce").dropna()
                        zero_ratio = float((clean == 0).mean()) if len(clean) else np.nan
                    note = ""
                    if not sufficient:
                        note = f"有效样本数 {valid_count} 少于最低要求 {min_samples}，阈值置为NaN"
                    elif variable.precipitation and scope == "全样本" and qs["Q95"] == 0:
                        note = "零降水比例导致Q95为0；请结合湿日条件百分位解释"
                    row = {
                        "城市": city, "省份": province, "日历日": cal.日历日, "月份": cal.月份, "日期序号": cal.日期序号,
                        "天气类型": variable.weather_type, "变量名称": variable.name, "变量单位": variable.unit,
                        "阈值方向": variable.direction, "样本口径": scope, "基准期标签": baseline_label,
                        "基准期开始年份": start.year, "基准期结束年份": end.year, "窗口天数": window_days,
                        "有效样本数": valid_count, "理论样本数": theoretical,
                        "有效样本率": valid_count / theoretical if theoretical else np.nan,
                        **qs, "分位数插值方法": method, "是否达到最小样本要求": sufficient,
                        "零值比例": zero_ratio, "备注": note,
                    }
                    rows.append(row)
                    quality_rows.append({
                        "城市": city, "省份": province, "日历日": cal.日历日, "变量名称": variable.name,
                        "样本口径": scope, "基准期标签": baseline_label, "有效样本数": valid_count,
                        "理论样本数": theoretical, "有效样本率": row["有效样本率"],
                        "最低样本要求": min_samples, "检查状态": "通过" if sufficient else "失败", "原因": note,
                    })
    thresholds = interpolate_feb29_thresholds(pd.DataFrame(rows))
    quality = pd.DataFrame(quality_rows)
    feb_quality = thresholds[thresholds["日历日"] == "02-29"][[
        "城市", "省份", "日历日", "变量名称", "样本口径", "基准期标签", "有效样本数",
        "理论样本数", "有效样本率", "是否达到最小样本要求", "备注",
    ]].rename(columns={"是否达到最小样本要求": "检查状态", "备注": "原因"})
    feb_quality["检查状态"] = feb_quality["检查状态"].map({True: "通过", False: "失败"})
    feb_quality["最低样本要求"] = min_samples
    quality = pd.concat([quality, feb_quality], ignore_index=True, sort=False)
    return thresholds, quality


def interpolate_feb29_thresholds(thresholds: pd.DataFrame) -> pd.DataFrame:
    if thresholds.empty:
        return thresholds
    keys = ["城市", "省份", "天气类型", "变量名称", "变量单位", "阈值方向", "样本口径", "基准期标签"]
    rows: list[dict[str, Any]] = []
    for _, group in thresholds.groupby(keys, dropna=False, sort=False):
        feb28 = group[group["日历日"] == "02-28"]
        mar01 = group[group["日历日"] == "03-01"]
        if feb28.empty or mar01.empty:
            continue
        left, right = feb28.iloc[0], mar01.iloc[0]
        row = left.to_dict()
        row.update({"日历日": "02-29", "月份": 2, "日期序号": 60})
        for q in ["Q01", "Q05", "Q50", "Q95", "Q99"]:
            row[q] = np.nanmean([left[q], right[q]]) if pd.notna(left[q]) and pd.notna(right[q]) else np.nan
        row["有效样本数"] = min(left["有效样本数"], right["有效样本数"])
        row["理论样本数"] = min(left["理论样本数"], right["理论样本数"])
        row["有效样本率"] = min(left["有效样本率"], right["有效样本率"])
        row["是否达到最小样本要求"] = bool(left["是否达到最小样本要求"] and right["是否达到最小样本要求"])
        row["备注"] = "2月29日阈值为2月28日与3月1日对应阈值的线性平均"
        rows.append(row)
    result = pd.concat([thresholds, pd.DataFrame(rows)], ignore_index=True)
    calendar_order = {d: i for i, d in enumerate(pd.date_range("2000-01-01", "2000-12-31").strftime("%m-%d"), start=1)}
    result["日期序号"] = result["日历日"].map(calendar_order)
    return result.sort_values(["城市", "变量名称", "样本口径", "日期序号"]).reset_index(drop=True)


def _threshold_difference(primary: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    keys = ["城市", "省份", "日历日", "天气类型", "变量名称", "变量单位", "阈值方向", "样本口径"]
    quantiles = ["Q01", "Q05", "Q50", "Q95", "Q99"]
    left = primary[keys + quantiles].rename(columns={q: f"主阈值_{q}" for q in quantiles})
    right = history[keys + quantiles].rename(columns={q: f"全历史_{q}" for q in quantiles})
    out = left.merge(right, on=keys, how="outer")
    for q in quantiles:
        out[f"差异_{q}"] = out[f"全历史_{q}"] - out[f"主阈值_{q}"]
    return out


def build_all_thresholds() -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    logger = setup_logging()
    daily_path = DATA_DIR / "daily_weather" / "全部城市日度天气_1990_最新日期.parquet"
    require_file(daily_path, "python scripts/03_build_daily_weather.py")
    daily = pd.read_parquet(daily_path)
    primary, primary_qc = calculate_daily_percentile_thresholds(
        daily, cfg["primary_baseline_start"], cfg["primary_baseline_end"], "主阈值_1991-2020"
    )
    latest = pd.to_datetime(daily["日期"]).max()
    history, history_qc = calculate_daily_percentile_thresholds(
        daily, cfg["data_start_date"], latest, "全历史阈值_敏感性分析"
    )
    difference = _threshold_difference(primary, history)
    all_thresholds = pd.concat([primary, history], ignore_index=True)
    quality = pd.concat([primary_qc, history_qc], ignore_index=True)
    all_thresholds.to_parquet(DATA_DIR / "intermediate" / "daily_thresholds.parquet", index=False)
    quality.to_parquet(DATA_DIR / "intermediate" / "threshold_quality.parquet", index=False)
    export_excel(output_path("thresholds", "各城市逐日动态天气阈值表.xlsx"), {
        "主阈值_1991-2020": primary,
        "全历史阈值_敏感性分析": history,
        "阈值样本质量": quality,
        "主阈值与全历史阈值差异": difference,
    })
    logger.info("阈值计算完成：主阈值 %d 行，全历史敏感性阈值 %d 行", len(primary), len(history))
    return all_thresholds, quality
