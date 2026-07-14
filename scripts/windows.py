from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from events import CONVECTIVE_VARIABLES
from project_utils import (
    DATA_DIR,
    export_excel,
    get_city_records,
    load_config,
    output_path,
    require_file,
    setup_logging,
)


def _id_token(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", text)[:12]


EVENT_WINDOW_COLUMNS = [
    "事件ID", "阈值版本", "城市", "省份", "天气大类", "事件子类型", "事件等级", "开始日期", "结束日期",
    "持续天数", "极端日数", "峰值日期", "峰值观测值", "峰值对应阈值", "最大超阈值幅度", "平均超阈值幅度",
    "P99日数", "超过要素列表", "是否复合强对流", "是否有雷暴代码支持", "是否复合天气", "关联通道或线路",
    "数据模型", "阈值基准期", "备注",
]


def merge_consecutive_events(detail: pd.DataFrame, version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    extreme = detail[detail["是否超过阈值"]].copy()
    extreme["日期"] = pd.to_datetime(extreme["日期"])
    city_meta = {r["城市标准名称"]: r for r in get_city_records(cfg)}
    event_rows: list[dict[str, Any]] = []
    assignments: dict[int, str] = {}
    group_cols = ["城市", "省份", "天气类型", "事件子类型"]
    for keys, group in extreme.groupby(group_cols, sort=True):
        group = group.sort_values("日期")
        group["_event_block"] = group["日期"].diff().dt.days.ne(1).cumsum()
        sequence = 0
        for _, event in group.groupby("_event_block"):
            sequence += 1
            city, province, weather_type, subtype = keys
            event_id = f"{version}_{_id_token(city)}_{_id_token(weather_type)}_{_id_token(subtype)}_{sequence:04d}"
            for idx in event.index:
                assignments[int(idx)] = event_id
            peak_idx = event["超阈值幅度"].astype(float).idxmax() if event["超阈值幅度"].notna().any() else event.index[0]
            peak = event.loc[peak_idx]
            dates = event["日期"].drop_duplicates().sort_values()
            start, end = dates.iloc[0], dates.iloc[-1]
            max_amplitude = event["超阈值幅度"].max(skipna=True)
            mean_amplitude = event["超阈值幅度"].mean(skipna=True)
            variables = [x for x in event["超过要素列表"].dropna().astype(str) if x]
            if weather_type == "强对流代理" and subtype != "复合强对流代理事件":
                variables.append(str(event["变量名称"].iloc[0]))
            meta = city_meta.get(city, {})
            event_rows.append({
                "事件ID": event_id, "阈值版本": version, "城市": city, "省份": province,
                "天气大类": weather_type, "事件子类型": subtype,
                "事件等级": "P99级" if event["是否达到P99"].any() else "P95级",
                "开始日期": start, "结束日期": end, "持续天数": int((end - start).days + 1),
                "极端日数": int(dates.nunique()), "峰值日期": peak["日期"],
                "峰值观测值": peak["实际观测值"], "峰值对应阈值": peak["当前判定阈值"],
                "最大超阈值幅度": max_amplitude, "平均超阈值幅度": mean_amplitude,
                "P99日数": int(event.loc[event["是否达到P99"], "日期"].nunique()),
                "超过要素列表": "；".join(dict.fromkeys("；".join(variables).split("；"))) if variables else "",
                "是否复合强对流": bool(event["是否复合强对流代理事件"].any()),
                "是否有雷暴代码支持": bool(event["是否有雷暴天气代码支持"].any()),
                "是否复合天气": bool(event["是否复合天气"].any()),
                "关联通道或线路": meta.get("关联通道或线路", ""),
                "数据模型": cfg["model"], "阈值基准期": "1991-2020",
                "备注": "强对流为多变量气象代理，不等同实况雷电、冰雹或龙卷" if weather_type == "强对流代理" else "",
            })
    events = pd.DataFrame(event_rows, columns=EVENT_WINDOW_COLUMNS)
    updated = detail.copy()
    if assignments:
        updated.loc[list(assignments), "事件ID"] = [assignments[i] for i in assignments]
    return events, updated


def build_line_endpoint_impact(detail: pd.DataFrame, version: str) -> pd.DataFrame:
    cfg = load_config()
    lines = cfg["cities_config"]["lines"]
    frame = detail.copy()
    frame["日期"] = pd.to_datetime(frame["日期"])
    # Any extreme subtype makes that city/weather-class an affected endpoint.
    status = frame.groupby(["城市", "日期", "天气类型"], as_index=False)["是否超过阈值"].max()
    dates = pd.date_range(frame["日期"].min(), frame["日期"].max(), freq="D")
    weather_types = ["高温", "低温", "强对流代理"]
    lookup = status.set_index(["城市", "日期", "天气类型"])["是否超过阈值"]
    rows: list[dict[str, Any]] = []
    note = "当前为线路端点城市代理口径，后续如获得线路走廊网格数据，应进行空间覆盖修正。"
    for line in lines:
        for day in dates:
            for weather_type in weather_types:
                start_flag = bool(lookup.get((line["start"], day, weather_type), False))
                end_flag = bool(lookup.get((line["end"], day, weather_type), False))
                count = int(start_flag) + int(end_flag)
                common = {
                    "线路名称": line["name"], "起点城市": line["start"], "终点城市": line["end"], "日期": day,
                    "起点是否极端": start_flag, "终点是否极端": end_flag, "受影响端点数量": count,
                    "端点覆盖比例": count / 2, "天气类型": weather_type, "阈值版本": version, "备注": note,
                }
                rows.append({**common, "线路影响口径": "任一端点达到阈值", "是否形成线路影响日": count >= 1})
                rows.append({**common, "线路影响口径": "两个端点同时达到阈值", "是否形成线路影响日": count == 2})
    return pd.DataFrame(rows)


def _event_window_quality(events: pd.DataFrame, detail: pd.DataFrame, version: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if events.empty:
        return pd.DataFrame([{"阈值版本": version, "检查项": "事件窗口存在", "检查状态": "注意", "失败数量": 0, "详情": "没有识别到事件"}])
    duration_bad = events[events["持续天数"] != (pd.to_datetime(events["结束日期"]) - pd.to_datetime(events["开始日期"])).dt.days + 1]
    day_bad = events[events["持续天数"] != events["极端日数"]]
    orphan = detail[detail["是否超过阈值"] & detail["事件ID"].isna()]
    rows.extend([
        {"阈值版本": version, "检查项": "持续天数公式", "检查状态": "通过" if duration_bad.empty else "失败", "失败数量": len(duration_bad), "详情": "结束日期-开始日期+1"},
        {"阈值版本": version, "检查项": "窗口无日期断裂", "检查状态": "通过" if day_bad.empty else "失败", "失败数量": len(day_bad), "详情": "不允许跨非极端日合并"},
        {"阈值版本": version, "检查项": "极端日已分配事件ID", "检查状态": "通过" if orphan.empty else "失败", "失败数量": len(orphan), "详情": "逐日极端行应可追溯至事件窗口"},
    ])
    return pd.DataFrame(rows)


def build_all_event_windows() -> dict[str, pd.DataFrame]:
    logger = setup_logging()
    outputs: dict[str, pd.DataFrame] = {}
    quality_frames: list[pd.DataFrame] = []
    for version in ["P95", "P99"]:
        detail_path = output_path("events", f"极端天气逐日判定明细_{version}版_2019_最新日期.parquet")
        require_file(detail_path, "python scripts/05_identify_extreme_events.py")
        detail = pd.read_parquet(detail_path)
        events, updated = merge_consecutive_events(detail, version)
        updated.to_parquet(detail_path, index=False)
        events.to_parquet(DATA_DIR / "intermediate" / f"event_windows_{version}.parquet", index=False)
        export_excel(output_path("events", f"极端天气事件窗口_{version}版_2019_最新日期.xlsx"), {"事件窗口": events})
        line_impact = build_line_endpoint_impact(updated, version)
        line_impact.to_parquet(output_path("events", f"线路端点影响日_{version}版_2019_最新日期.parquet"), index=False)
        export_excel(output_path("events", f"线路端点影响日_{version}版_2019_最新日期.xlsx"), {"线路端点代理": line_impact})
        quality_frames.append(_event_window_quality(events, updated, version))
        outputs[version] = events
        logger.info("%s 事件窗口合并完成：%d 个窗口", version, len(events))
    pd.concat(quality_frames, ignore_index=True).to_parquet(DATA_DIR / "intermediate" / "event_window_quality.parquet", index=False)
    return outputs
