from __future__ import annotations

from calendar import monthrange
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

from project_utils import (
    CONFIG_DIR,
    DATA_DIR,
    OUTPUT_DIR,
    build_place_mapping,
    export_excel,
    get_city_records,
    load_config,
    normalize_text,
    output_path,
    read_json,
    require_file,
    setup_logging,
)


NEWS_COLUMNS = [
    "新闻事件ID", "新闻标题", "来源媒体", "报道日期", "事件开始日期", "事件结束日期", "省份", "城市",
    "天气类型", "事件描述", "来源链接", "是否权威来源", "备注",
]


def ensure_news_template() -> Path:
    path = CONFIG_DIR / "news_events_template.xlsx"
    if not path.exists():
        template = pd.DataFrame(columns=NEWS_COLUMNS)
        instructions = pd.DataFrame({
            "填写说明": [
                "每行一个新闻事件；日期请使用 yyyy-mm-dd。",
                "城市应填写 cities.yaml 中的标准城市名或已配置别名。",
                "该模板不自动抓取新闻；来源链接和权威性由填写人负责核验。",
                "匹配采用城市、天气类型与日期窗口交集；未命中事件仍会保留。",
            ]
        })
        export_excel(path, {"新闻事件": template, "填写说明": instructions})
    wb = load_workbook(path)
    ws = wb["新闻事件"]
    widths = {"A": 14, "B": 28, "C": 18, "D": 14, "E": 14, "F": 14, "G": 12, "H": 16, "I": 18, "J": 38, "K": 38, "L": 16, "M": 28}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for col in ["D", "E", "F"]:
        for cell in ws[col][1:1000]:
            cell.number_format = "yyyy-mm-dd"
    ws.data_validations.dataValidation = []
    weather_validation = DataValidation(type="list", formula1='"高温,低温,强对流代理"', allow_blank=True)
    authority_validation = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    ws.add_data_validation(weather_validation)
    ws.add_data_validation(authority_validation)
    weather_validation.add("I2:I1000")
    authority_validation.add("L2:L1000")
    wb.save(path)
    return path


def _last_complete_month(latest: pd.Timestamp) -> pd.Timestamp:
    month_end = latest + pd.offsets.MonthEnd(0)
    return month_end if latest.normalize() == month_end.normalize() else latest - pd.offsets.MonthEnd(1)


def build_monthly_summary(detail: pd.DataFrame, events: pd.DataFrame, version: str) -> pd.DataFrame:
    cfg = load_config()
    frame = detail.copy()
    frame["日期"] = pd.to_datetime(frame["日期"])
    latest = frame["日期"].max()
    complete_end = _last_complete_month(latest)
    start = pd.Timestamp(cfg["event_start_date"])
    frame = frame[(frame["日期"] >= start) & (frame["日期"] <= complete_end)]
    extreme = frame[frame["是否超过阈值"]].copy()
    if extreme.empty:
        return pd.DataFrame()
    extreme["年月"] = extreme["日期"].dt.to_period("M").astype(str)
    meta = {r["城市标准名称"]: r for r in get_city_records(cfg)}
    rows: list[dict[str, Any]] = []
    group_cols = ["年月", "城市", "省份", "天气类型", "事件子类型"]
    for keys, days in extreme.groupby(group_cols, sort=True):
        ym, city, province, weather_type, subtype = keys
        period = pd.Period(ym, freq="M")
        month_start, month_end = period.start_time, period.end_time.normalize()
        event_ids = days["事件ID"].dropna().unique().tolist()
        matching = events[events["事件ID"].isin(event_ids)].copy()
        strongest = matching.loc[matching["最大超阈值幅度"].astype(float).idxmax()] if not matching.empty else None
        p99_event_ids = days.loc[days["是否达到P99"], "事件ID"].dropna().nunique()
        denominator = monthrange(period.year, period.month)
        status_days = frame[
            (frame["城市"] == city) & (frame["天气类型"] == weather_type) &
            (frame["事件子类型"] == subtype) & (frame["日期"] >= month_start) & (frame["日期"] <= month_end)
        ].drop_duplicates("日期")
        data_validity = status_days["数据完整状态"].eq("完整").sum() / denominator if denominator else np.nan
        city_meta = meta.get(city, {})
        rows.append({
            "年份": period.year, "月份": period.month, "年月": ym, "城市": city, "省份": province,
            "地点类型": city_meta.get("地点类型", ""), "关联通道或线路": city_meta.get("关联通道或线路", ""),
            "天气大类": weather_type, "事件子类型": subtype, "阈值版本": version,
            "极端事件次数": len(event_ids), "极端天气日数": int(days["日期"].nunique()),
            "最长持续天数": int(matching["持续天数"].max()) if not matching.empty else np.nan,
            "平均持续天数": float(matching["持续天数"].mean()) if not matching.empty else np.nan,
            "最强事件开始日期": strongest["开始日期"] if strongest is not None else pd.NaT,
            "最强事件结束日期": strongest["结束日期"] if strongest is not None else pd.NaT,
            "峰值日期": strongest["峰值日期"] if strongest is not None else pd.NaT,
            "峰值观测值": strongest["峰值观测值"] if strongest is not None else np.nan,
            "峰值阈值": strongest["峰值对应阈值"] if strongest is not None else np.nan,
            "最大超阈值幅度": strongest["最大超阈值幅度"] if strongest is not None else np.nan,
            "P99事件次数": int(p99_event_ids), "P99极端日数": int(days.loc[days["是否达到P99"], "日期"].nunique()),
            "复合强对流事件次数": len(event_ids) if subtype == "复合强对流代理事件" else 0,
            "当月是否完整": True, "数据有效率": data_validity,
            "备注": "仅汇总至最新完整自然月；跨月事件在涉及的各月计1次，极端日数按当月日级判定去重",
        })
    return pd.DataFrame(rows)


def _canonical_city(value: Any) -> str:
    if pd.isna(value):
        return ""
    cfg = load_config()
    target = normalize_text(value)
    for record in get_city_records(cfg):
        forms = [record["城市标准名称"], record["城市标准名称"].removesuffix("市"), *record["别名"]]
        if target in {normalize_text(x) for x in forms}:
            return record["城市标准名称"]
    return str(value).strip()


def match_news_events(news: pd.DataFrame, p95_events: pd.DataFrame, p99_events: pd.DataFrame) -> pd.DataFrame:
    if news.empty:
        return pd.DataFrame(columns=NEWS_COLUMNS + [
            "标准化城市", "是否命中P95事件", "P95事件ID", "是否命中P99事件", "P99事件ID",
            "对应观测值", "对应阈值", "异常幅度", "匹配状态",
        ])
    rows: list[dict[str, Any]] = []
    for _, item in news.iterrows():
        city = _canonical_city(item.get("城市"))
        start = pd.to_datetime(item.get("事件开始日期"), errors="coerce")
        end = pd.to_datetime(item.get("事件结束日期"), errors="coerce")
        weather = str(item.get("天气类型", "")).strip()
        if pd.isna(start):
            start = pd.to_datetime(item.get("报道日期"), errors="coerce")
        if pd.isna(end):
            end = start
        def matches(events: pd.DataFrame) -> pd.DataFrame:
            subset = events[events["城市"] == city].copy()
            if weather:
                subset = subset[(subset["天气大类"] == weather) | (subset["事件子类型"] == weather)]
            if pd.notna(start) and pd.notna(end):
                subset = subset[(pd.to_datetime(subset["开始日期"]) <= end) & (pd.to_datetime(subset["结束日期"]) >= start)]
            return subset
        m95, m99 = matches(p95_events), matches(p99_events)
        best = m99 if not m99.empty else m95
        strongest = best.loc[best["最大超阈值幅度"].astype(float).idxmax()] if not best.empty else None
        row = item.to_dict()
        row.update({
            "标准化城市": city, "是否命中P95事件": not m95.empty,
            "P95事件ID": "；".join(m95["事件ID"].astype(str).tolist()), "是否命中P99事件": not m99.empty,
            "P99事件ID": "；".join(m99["事件ID"].astype(str).tolist()),
            "对应观测值": strongest["峰值观测值"] if strongest is not None else np.nan,
            "对应阈值": strongest["峰值对应阈值"] if strongest is not None else np.nan,
            "异常幅度": strongest["最大超阈值幅度"] if strongest is not None else np.nan,
            "匹配状态": "命中P99事件" if not m99.empty else "命中P95事件" if not m95.empty else "新闻事件未达到当前统计阈值",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def _monthly_reconciliation(detail: pd.DataFrame, monthly: pd.DataFrame, version: str) -> pd.DataFrame:
    if monthly.empty:
        return pd.DataFrame([{"阈值版本": version, "检查项": "月度极端日数与逐日表一致", "检查状态": "通过", "失败数量": 0, "详情": "无月度事件"}])
    d = detail[detail["是否超过阈值"]].copy()
    d["年月"] = pd.to_datetime(d["日期"]).dt.to_period("M").astype(str)
    grouped = d.groupby(["年月", "城市", "天气类型", "事件子类型"])["日期"].nunique().rename("逐日表日数").reset_index()
    check = monthly.merge(grouped, left_on=["年月", "城市", "天气大类", "事件子类型"], right_on=["年月", "城市", "天气类型", "事件子类型"], how="left")
    bad = check[check["极端天气日数"] != check["逐日表日数"]]
    return pd.DataFrame([{"阈值版本": version, "检查项": "月度极端日数与逐日表一致", "检查状态": "通过" if bad.empty else "失败", "失败数量": len(bad), "详情": str(bad.head(20).to_dict("records"))}])


def export_quality_reports(monthly_outputs: dict[str, pd.DataFrame] | None = None) -> int:
    cfg = load_config()
    state_path = DATA_DIR / "intermediate" / "geocoding_state.parquet"
    coord_path = state_path if state_path.exists() else DATA_DIR / "intermediate" / "city_coordinates.parquet"
    daily_path = DATA_DIR / "daily_weather" / "全部城市日度天气_1990_最新日期.parquet"
    coords = pd.read_parquet(coord_path) if coord_path.exists() else pd.DataFrame()
    daily = pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame()
    coord_qc = pd.DataFrame()
    ranges = pd.DataFrame()
    daily_completeness = pd.DataFrame()
    missing = pd.DataFrame()
    coordinate_drift = pd.DataFrame()
    repeat_consistency = pd.DataFrame()
    download_manifest = pd.DataFrame()
    if not coords.empty:
        coord_qc = coords[["城市标准名称", "省份", "latitude", "longitude", "匹配置信状态", "是否人工覆盖", "备注"]].copy()
        counts = coord_qc.groupby("城市标准名称")["城市标准名称"].transform("size")
        coord_qc["坐标记录数"] = counts
        coord_qc["检查状态"] = np.where(coord_qc[["latitude", "longitude"]].notna().all(axis=1) & counts.eq(1), "通过", "失败")
    if not daily.empty:
        daily["日期"] = pd.to_datetime(daily["日期"])
        ranges = daily.groupby(["城市", "省份"], as_index=False).agg(实际开始日期=("日期", "min"), 实际结束日期=("日期", "max"), 日数=("日期", "nunique"))
        if not coords.empty:
            expected = coords[["城市标准名称", "省份"]].rename(columns={"城市标准名称": "城市"})
            ranges = expected.merge(ranges, on=["城市", "省份"], how="left")
            ranges["检查状态"] = np.where(ranges["实际开始日期"].notna(), "通过", "失败")
        daily_completeness = daily.groupby(["城市", "省份", "年份"], as_index=False).agg(记录日数=("日期", "nunique"), 完整日数=("数据完整状态", lambda s: int((s == "完整").sum())))
        daily_completeness["日度数据完整率"] = daily_completeness["完整日数"] / daily_completeness["记录日数"]
        weather_cols = [c for c in daily.columns if c.startswith("日") and c not in {"日期", "日历日"}]
        missing = daily.groupby(["城市", "年份"])[weather_cols].agg(lambda s: float(s.isna().mean())).stack().rename("缺失率").reset_index().rename(columns={"level_2": "变量"})
    weather_qc_path = DATA_DIR / "intermediate" / "weather_quality.parquet"
    weather_qc = pd.read_parquet(weather_qc_path) if weather_qc_path.exists() else pd.DataFrame()
    history_path = DATA_DIR / "intermediate" / "download_result_history.parquet"
    if history_path.exists():
        history = pd.read_parquet(history_path)
        drift_rows = []
        for city, part in history.groupby("城市"):
            request_pairs = part[["请求纬度", "请求经度"]].drop_duplicates()
            api_pairs = part[["API返回纬度", "API返回经度"]].drop_duplicates()
            drift_rows.append({
                "城市": city, "请求坐标组合数": len(request_pairs), "API返回坐标组合数": len(api_pairs),
                "检查状态": "通过" if len(request_pairs) == 1 and len(api_pairs) == 1 else "失败",
                "备注": "同一城市跨时间块的请求坐标和API网格坐标均应稳定",
            })
        coordinate_drift = pd.DataFrame(drift_rows)
        repeat_rows = []
        for keys, part in history.groupby(["城市", "请求开始日期", "请求结束日期"], dropna=False):
            repeat_rows.append({
                "城市": keys[0], "请求开始日期": keys[1], "请求结束日期": keys[2], "重复下载次数": len(part),
                "不同响应哈希数": part["响应数据SHA256"].nunique(),
                "检查状态": "通过" if part["响应数据SHA256"].nunique() == 1 else "失败",
                "备注": "相同城市、相同时间块重复下载时比较规范化API响应SHA-256；单次下载也记为通过",
            })
        repeat_consistency = pd.DataFrame(repeat_rows)
    manifest_path = DATA_DIR / "intermediate" / "download_manifest.parquet"
    if manifest_path.exists():
        download_manifest = pd.read_parquet(manifest_path)
    export_excel(output_path("quality", "城市天气数据质量检查.xlsx"), {
        "坐标唯一性": coord_qc, "数据起止日期": ranges, "年度日度完整率": daily_completeness,
        "变量缺失率": missing, "小时与日度检查": weather_qc, "坐标漂移检查": coordinate_drift,
        "重复下载一致性": repeat_consistency, "下载成功失败缺失清单": download_manifest,
    })
    threshold_qc_path = DATA_DIR / "intermediate" / "threshold_quality.parquet"
    threshold_qc = pd.read_parquet(threshold_qc_path) if threshold_qc_path.exists() else pd.DataFrame()
    export_excel(output_path("quality", "阈值样本质量检查.xlsx"), {"阈值样本质量": threshold_qc})
    event_quality_frames = []
    for name in ["event_identification_quality.parquet", "event_window_quality.parquet"]:
        path = DATA_DIR / "intermediate" / name
        if path.exists():
            event_quality_frames.append(pd.read_parquet(path))
    if monthly_outputs:
        for version, monthly in monthly_outputs.items():
            detail_path = output_path("events", f"极端天气逐日判定明细_{version}版_2019_最新日期.parquet")
            if detail_path.exists():
                event_quality_frames.append(_monthly_reconciliation(pd.read_parquet(detail_path), monthly, version))
    event_quality = pd.concat(event_quality_frames, ignore_index=True, sort=False) if event_quality_frames else pd.DataFrame()
    export_excel(output_path("quality", "极端事件识别质量检查.xlsx"), {"事件识别质量": event_quality})
    api_path = DATA_DIR / "intermediate" / "api_request_records.parquet"
    api_records = pd.read_parquet(api_path) if api_path.exists() else pd.DataFrame(columns=["请求时间", "接口", "请求参数", "状态码", "耗时秒", "返回记录数", "错误"])
    export_excel(output_path("quality", "API请求记录.xlsx"), {"API请求记录": api_records})
    statuses = []
    for frame in [coord_qc, ranges, weather_qc, coordinate_drift, repeat_consistency, threshold_qc, event_quality]:
        if not frame.empty and "检查状态" in frame:
            statuses.extend(frame["检查状态"].astype(str).tolist())
    return sum(s == "失败" for s in statuses)


def export_all_monthly_results() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, int]:
    logger = setup_logging()
    ensure_news_template()
    monthly_outputs: dict[str, pd.DataFrame] = {}
    events_by_version: dict[str, pd.DataFrame] = {}
    for version in ["P95", "P99"]:
        detail_path = output_path("events", f"极端天气逐日判定明细_{version}版_2019_最新日期.parquet")
        event_path = DATA_DIR / "intermediate" / f"event_windows_{version}.parquet"
        require_file(detail_path, "python scripts/05_identify_extreme_events.py")
        require_file(event_path, "python scripts/06_merge_event_windows.py")
        detail, events = pd.read_parquet(detail_path), pd.read_parquet(event_path)
        monthly = build_monthly_summary(detail, events, version)
        monthly_outputs[version] = monthly
        events_by_version[version] = events
        export_excel(output_path("monthly", f"2019_最新完整月份_极端天气表_{version}版.xlsx"), {"年月汇总": monthly})
        logger.info("%s 月度汇总完成：%d 行", version, len(monthly))
    news_path = ensure_news_template()
    news = pd.read_excel(news_path, sheet_name="新闻事件")
    matched = match_news_events(news, events_by_version["P95"], events_by_version["P99"])
    export_excel(output_path("news", "新闻事件与百分位事件匹配结果.xlsx"), {"匹配结果": matched})
    failures = export_quality_reports(monthly_outputs)
    return monthly_outputs, matched, failures
