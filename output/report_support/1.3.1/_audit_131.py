from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[3]


def parquet_info(relative: str) -> dict:
    path = ROOT / relative
    if not path.exists():
        return {"exists": False, "path": relative}
    frame = pd.read_parquet(path)
    return {
        "exists": True,
        "path": relative,
        "size": path.stat().st_size,
        "mtime": pd.Timestamp(path.stat().st_mtime, unit="s").isoformat(),
        "rows": len(frame),
        "cols": len(frame.columns),
        "columns": list(frame.columns),
        "head": frame.head(2).astype(str).to_dict("records"),
    }


def main() -> None:
    with (ROOT / "config/weather_config.yaml").open(encoding="utf-8") as handle:
        weather_config = yaml.safe_load(handle)
    with (ROOT / "config/cities.yaml").open(encoding="utf-8") as handle:
        cities_config = yaml.safe_load(handle)

    paths = {
        "coords": "data/intermediate/city_coordinates.parquet",
        "daily": "data/daily_weather/全部城市日度天气_1990_最新日期.parquet",
        "thresholds": "data/intermediate/daily_thresholds.parquet",
        "threshold_quality": "data/intermediate/threshold_quality.parquet",
        "weather_quality": "data/intermediate/weather_quality.parquet",
        "download_manifest": "data/intermediate/download_manifest.parquet",
        "download_history": "data/intermediate/download_result_history.parquet",
        "event_identification_quality": "data/intermediate/event_identification_quality.parquet",
        "event_windows_p95": "data/intermediate/event_windows_P95.parquet",
        "event_windows_p99": "data/intermediate/event_windows_P99.parquet",
        "event_window_quality": "data/intermediate/event_window_quality.parquet",
    }
    out = {
        "weather_config": weather_config,
        "cities_config": cities_config,
        "files": {key: parquet_info(value) for key, value in paths.items()},
    }

    coords = pd.read_parquet(ROOT / paths["coords"])
    out["coords_records"] = coords.where(coords.notna(), None).to_dict("records")

    daily = pd.read_parquet(ROOT / paths["daily"])
    daily["日期"] = pd.to_datetime(daily["日期"])
    daily_summary = daily.groupby(["省份", "城市"], dropna=False).agg(
        rows=("日期", "size"),
        start=("日期", "min"),
        end=("日期", "max"),
        min_year=("年份", "min"),
        max_year=("年份", "max"),
        complete=("数据完整状态", lambda series: int(series.eq("完整").sum())),
        incomplete=("数据完整状态", lambda series: int(series.ne("完整").sum())),
        min_hours=("有效小时数", "min"),
        max_hours=("有效小时数", "max"),
        mean_hours=("有效小时数", "mean"),
        tmax_valid=("日最高气温_C", "count"),
        tmin_valid=("日最低气温_C", "count"),
    ).reset_index()
    out["daily_summary"] = daily_summary.to_dict("records")
    out["daily_global"] = {
        "rows": len(daily),
        "cols": len(daily.columns),
        "columns": list(daily.columns),
        "start": daily["日期"].min(),
        "end": daily["日期"].max(),
        "cities": daily["城市"].nunique(),
        "provinces": daily["省份"].nunique(),
        "status_counts": daily["数据完整状态"].value_counts(dropna=False).to_dict(),
        "temp_min": daily["日最低气温_C"].min(),
        "temp_max": daily["日最高气温_C"].max(),
    }

    weather_quality = pd.read_parquet(ROOT / paths["weather_quality"])
    continuity = weather_quality[weather_quality["检查类别"].eq("小时连续性")].copy()
    annual_temperature = weather_quality[
        weather_quality["检查类别"].eq("年度小时变量有效率")
        & weather_quality["变量"].eq("temperature_2m")
    ].copy()
    crosscheck = weather_quality[weather_quality["检查类别"].eq("日尺度交叉校验")].copy()
    out["weather_quality_detail"] = {
        "continuity": continuity.where(continuity.notna(), None).to_dict("records"),
        "annual_temperature_status": annual_temperature["检查状态"].value_counts(dropna=False).to_dict(),
        "annual_temperature_min_rate": annual_temperature["有效率"].min(),
        "annual_temperature_below_one": annual_temperature[annual_temperature["有效率"].lt(1)].where(
            annual_temperature[annual_temperature["有效率"].lt(1)].notna(), None
        ).to_dict("records"),
        "crosscheck_rows": len(crosscheck),
        "crosscheck_status": crosscheck["检查状态"].value_counts(dropna=False).to_dict(),
        "crosscheck_head": crosscheck.head(20).where(crosscheck.head(20).notna(), None).to_dict("records"),
    }

    thresholds = pd.read_parquet(ROOT / paths["thresholds"])
    unique_columns = [
        "天气类型", "变量名称", "变量单位", "阈值方向", "样本口径", "基准期标签",
        "基准期开始年份", "基准期结束年份", "窗口天数", "分位数插值方法",
    ]
    out["threshold_unique"] = {
        column: [str(value) for value in thresholds[column].drop_duplicates().tolist()]
        for column in unique_columns
    }
    primary = thresholds[thresholds["基准期标签"].eq("主阈值_1991-2020")].copy()
    temperatures = primary[primary["变量名称"].isin(["日最高气温_C", "日最低气温_C"])].copy()
    out["temp_primary_summary"] = {
        "rows": len(temperatures),
        "cities": temperatures["城市"].nunique(),
        "days": temperatures["日历日"].nunique(),
        "duplicates": int(temperatures.duplicated(["城市", "变量名称", "样本口径", "日历日"]).sum()),
        "nan_counts": temperatures[["Q01", "Q05", "Q50", "Q95", "Q99"]].isna().sum().to_dict(),
        "sample_min": temperatures["有效样本数"].min(),
        "sample_max": temperatures["有效样本数"].max(),
        "sample_mean": temperatures["有效样本数"].mean(),
        "theoretical_unique": sorted(temperatures["理论样本数"].dropna().unique().tolist()),
        "sufficient": temperatures["是否达到最小样本要求"].value_counts(dropna=False).to_dict(),
        "feb29_rows": int(temperatures["日历日"].eq("02-29").sum()),
        "feb29_nan": temperatures.loc[temperatures["日历日"].eq("02-29"), ["Q01", "Q05", "Q95", "Q99"]].isna().sum().to_dict(),
        "date_counts": temperatures.groupby(["城市", "变量名称"])["日历日"].nunique().value_counts().to_dict(),
    }
    out["threshold_primary_by_variable"] = primary.groupby(["变量名称", "样本口径"]).agg(
        rows=("日历日", "size"), cities=("城市", "nunique"), days=("日历日", "nunique"),
        min_samples=("有效样本数", "min"), max_samples=("有效样本数", "max"),
    ).reset_index().to_dict("records")

    quality = pd.read_parquet(ROOT / paths["threshold_quality"])
    out["threshold_quality_summary"] = {
        "labels": quality["基准期标签"].value_counts(dropna=False).to_dict(),
        "statuses": quality["检查状态"].value_counts(dropna=False).to_dict(),
        "primary_temp_statuses": quality[
            quality["基准期标签"].eq("主阈值_1991-2020")
            & quality["变量名称"].isin(["日最高气温_C", "日最低气温_C"])
        ]["检查状态"].value_counts(dropna=False).to_dict(),
    }

    manifest = pd.read_parquet(ROOT / paths["download_manifest"])
    out["download_manifest_summary"] = {
        "rows": len(manifest),
        "statuses": manifest["状态"].value_counts(dropna=False).to_dict(),
        "failed": manifest[manifest["状态"].eq("失败")].where(manifest[manifest["状态"].eq("失败")].notna(), None).to_dict("records"),
    }

    hourly_dirs = []
    for city_dir in sorted((ROOT / "data/hourly_parquet").iterdir()):
        if not city_dir.is_dir():
            continue
        files = sorted(city_dir.glob("*.parquet"))
        starts = []
        ends = []
        rows = 0
        temperature_missing = 0
        for path in files:
            parquet = pq.ParquetFile(path)
            rows += parquet.metadata.num_rows
            names = parquet.schema.names
            time_index = names.index("time")
            temperature_index = names.index("temperature_2m")
            for group_index in range(parquet.metadata.num_row_groups):
                group = parquet.metadata.row_group(group_index)
                time_stats = group.column(time_index).statistics
                temp_stats = group.column(temperature_index).statistics
                if time_stats and time_stats.has_min_max:
                    starts.append(pd.Timestamp(time_stats.min))
                    ends.append(pd.Timestamp(time_stats.max))
                if temp_stats and temp_stats.null_count is not None:
                    temperature_missing += int(temp_stats.null_count)
        years = sorted(int(path.stem) for path in files if path.stem.isdigit())
        hourly_dirs.append({
            "city": city_dir.name,
            "files": len(files),
            "rows": rows,
            "start": min(starts) if starts else None,
            "end": max(ends) if ends else None,
            "duplicate_times": "由 weather_quality.parquet 核查",
            "invalid_times": "由 weather_quality.parquet 核查",
            "temperature_valid": rows - temperature_missing,
            "temperature_missing": temperature_missing,
            "min_year": min(years) if years else None,
            "max_year": max(years) if years else None,
            "missing_years": sorted(set(range(min(years), max(years) + 1)).difference(years)) if years else [],
        })
    out["hourly_dirs"] = hourly_dirs

    raw_metadata = sorted((ROOT / "data/raw_api_cache").rglob("*_metadata.json"))
    out["raw_metadata_count"] = len(raw_metadata)
    if raw_metadata:
        sample_path = raw_metadata[0]
        out["sample_raw_metadata_path"] = str(sample_path.relative_to(ROOT))
        out["sample_raw_metadata"] = json.loads(sample_path.read_text(encoding="utf-8"))

    out["related_outputs"] = []
    for path in sorted((ROOT / "output").rglob("*")):
        if not path.is_file() or not any(token in path.name for token in ("阈值", "事件", "影响")):
            continue
        record = {
            "path": str(path.relative_to(ROOT)),
            "size": path.stat().st_size,
            "mtime": pd.Timestamp(path.stat().st_mtime, unit="s").isoformat(),
        }
        if path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(path)
            record.update(rows=len(frame), cols=len(frame.columns), columns=list(frame.columns))
        elif path.suffix.lower() == ".xlsx":
            workbook = load_workbook(path, read_only=True, data_only=False)
            record["sheets"] = workbook.sheetnames
            record["sheet_shapes"] = {sheet.title: [max(sheet.max_row - 1, 0), sheet.max_column] for sheet in workbook.worksheets}
            record["sheet_columns"] = {
                sheet.title: [cell.value for cell in next(sheet.iter_rows(min_row=1, max_row=1))]
                for sheet in workbook.worksheets
            }
            workbook.close()
        out["related_outputs"].append(record)

    out["event_result_stats"] = {}
    event_output_dir = ROOT / "output/04_极端天气事件窗口"
    for version in ("P95", "P99"):
        detail_candidates = sorted(event_output_dir.glob(f"极端天气逐日判定明细_{version}版_2019_最新日期.parquet"))
        if detail_candidates:
            detail_path = detail_candidates[0]
            detail = pd.read_parquet(detail_path)
            type_counts = detail.groupby("天气类型").agg(
                rows=("日期", "size"),
                extreme_rows=("是否超过阈值", "sum"),
                cities=("城市", "nunique"),
                start=("日期", "min"),
                end=("日期", "max"),
            ).reset_index()
            out["event_result_stats"][f"detail_{version}"] = {
                "path": str(detail_path.relative_to(ROOT)),
                "rows": len(detail),
                "cols": len(detail.columns),
                "columns": list(detail.columns),
                "type_counts": type_counts.to_dict("records"),
                "heat_extreme_days": int(detail.loc[detail["天气类型"].eq("高温") & detail["是否超过阈值"], ["城市", "日期"]].drop_duplicates().shape[0]),
                "cold_extreme_days": int(detail.loc[detail["天气类型"].eq("低温") & detail["是否超过阈值"], ["城市", "日期"]].drop_duplicates().shape[0]),
                "event_id_nonnull_heat": int(detail.loc[detail["天气类型"].eq("高温"), "事件ID"].notna().sum()),
                "event_id_nonnull_cold": int(detail.loc[detail["天气类型"].eq("低温"), "事件ID"].notna().sum()),
            }
        window_path = ROOT / f"data/intermediate/event_windows_{version}.parquet"
        if window_path.exists():
            windows = pd.read_parquet(window_path)
            out["event_result_stats"][f"windows_{version}"] = {
                "path": str(window_path.relative_to(ROOT)),
                "rows": len(windows),
                "cols": len(windows.columns),
                "columns": list(windows.columns),
                "type_counts": windows.groupby("天气大类").size().to_dict(),
                "heat_windows": int(windows["天气大类"].eq("高温").sum()),
                "cold_windows": int(windows["天气大类"].eq("低温").sum()),
                "heat_duration_min": windows.loc[windows["天气大类"].eq("高温"), "持续天数"].min(),
                "cold_duration_min": windows.loc[windows["天气大类"].eq("低温"), "持续天数"].min(),
                "heat_single_day": int((windows["天气大类"].eq("高温") & windows["持续天数"].eq(1)).sum()),
                "cold_single_day": int((windows["天气大类"].eq("低温") & windows["持续天数"].eq(1)).sum()),
            }

    logs = []
    for path in sorted((ROOT / "output/logs").glob("*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        relevant = [line for line in text.splitlines() if any(token in line for token in ("阈值", "日级判定", "事件窗口", "日度聚合", "下载完成"))]
        logs.append({
            "path": str(path.relative_to(ROOT)),
            "size": path.stat().st_size,
            "mtime": pd.Timestamp(path.stat().st_mtime, unit="s").isoformat(),
            "relevant_tail": relevant[-30:],
        })
    out["logs"] = logs

    output_path = Path(__file__).with_name("_audit_facts.json")
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
