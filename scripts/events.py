from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from project_utils import DATA_DIR, load_config, output_path, require_file, setup_logging


CONVECTIVE_VARIABLES = {
    "日最大1小时降水_mm": "短时强降水1小时事件",
    "日最大连续3小时降水_mm": "短时强降水3小时事件",
    "日累计降水_mm": "日累计强降水事件",
    "日最大10米阵风_ms": "强阵风事件",
    "日最大10米风速_ms": "强平均风速事件",
}


BASE_DETAIL_COLUMNS = [
    "城市", "省份", "日期", "天气类型", "事件子类型", "变量名称", "实际观测值",
    "Q01", "Q05", "Q95", "Q99", "当前判定阈值", "是否超过阈值", "极端等级",
    "超阈值幅度", "是否达到P99", "事件ID", "数据完整状态", "P95超过要素数量",
    "P99超过要素数量", "超过要素列表", "是否复合强对流代理事件", "是否有雷暴天气代码支持",
    "是否复合天气", "数据模型", "阈值基准期", "备注",
]


def _prepare_threshold_lookup(thresholds: pd.DataFrame, variable: str) -> pd.DataFrame:
    selected = thresholds[
        (thresholds["基准期标签"] == "主阈值_1991-2020") &
        (thresholds["样本口径"] == "全样本") &
        (thresholds["变量名称"] == variable)
    ]
    return selected[["城市", "日历日", "Q01", "Q05", "Q95", "Q99", "是否达到最小样本要求"]].drop_duplicates(["城市", "日历日"])


def _base_evaluation(daily: pd.DataFrame, thresholds: pd.DataFrame, variable: str) -> pd.DataFrame:
    lookup = _prepare_threshold_lookup(thresholds, variable)
    merged = daily.merge(lookup, on=["城市", "日历日"], how="left", validate="many_to_one")
    merged["实际观测值"] = pd.to_numeric(merged[variable], errors="coerce")
    merged["变量名称"] = variable
    return merged


def _finalize_rows(frame: pd.DataFrame, weather_type: str, subtype: str, version: str, low: bool = False) -> pd.DataFrame:
    out = frame.copy()
    qcol = "Q05" if version == "P95" and low else "Q01" if low else "Q95" if version == "P95" else "Q99"
    threshold = out[qcol]
    valid = out["数据完整状态"].eq("完整") & out["实际观测值"].notna() & threshold.notna()
    exceeded = (out["实际观测值"] <= threshold) if low else (out["实际观测值"] >= threshold)
    out["当前判定阈值"] = threshold
    out["是否超过阈值"] = valid & exceeded
    out["是否达到P99"] = valid & ((out["实际观测值"] <= out["Q01"]) if low else (out["实际观测值"] >= out["Q99"]))
    out["极端等级"] = np.where(out["是否达到P99"], "P99级", np.where(out["是否超过阈值"], "P95级" if version == "P95" else "P99级", "非极端"))
    out["超阈值幅度"] = np.where(low, threshold - out["实际观测值"], out["实际观测值"] - threshold)
    out.loc[~out["是否超过阈值"], "超阈值幅度"] = np.nan
    out["天气类型"] = weather_type
    out["事件子类型"] = subtype
    out["事件ID"] = pd.NA
    out["P95超过要素数量"] = 0
    out["P99超过要素数量"] = 0
    out["超过要素列表"] = ""
    out["是否复合强对流代理事件"] = False
    out["是否有雷暴天气代码支持"] = out.get("日是否出现雷暴天气代码", False).fillna(False).astype(bool)
    out["是否复合天气"] = False
    out["阈值基准期"] = "1991-2020"
    missing_reason = np.select(
        [out["数据完整状态"].ne("完整"), threshold.isna(), out["实际观测值"].isna()],
        ["日数据不完整，不参与判定", "主阈值样本不足或缺失，不参与判定", "观测值缺失，不参与判定"], default=""
    )
    out["备注"] = missing_reason
    return out[BASE_DETAIL_COLUMNS]


def identify_heat_extremes(daily: pd.DataFrame, thresholds: pd.DataFrame, version: str = "P95") -> pd.DataFrame:
    return _finalize_rows(_base_evaluation(daily, thresholds, "日最高气温_C"), "高温", "高温事件", version, low=False)


def identify_cold_extremes(daily: pd.DataFrame, thresholds: pd.DataFrame, version: str = "P95") -> pd.DataFrame:
    return _finalize_rows(_base_evaluation(daily, thresholds, "日最低气温_C"), "低温", "低温事件", version, low=True)


def identify_convective_proxy_extremes(daily: pd.DataFrame, thresholds: pd.DataFrame, version: str = "P95") -> pd.DataFrame:
    component_frames: list[pd.DataFrame] = []
    for variable, subtype in CONVECTIVE_VARIABLES.items():
        component_frames.append(_finalize_rows(_base_evaluation(daily, thresholds, variable), "强对流代理", subtype, version, low=False))
    components = pd.concat(component_frames, ignore_index=True)
    extreme_lists = components[components["是否超过阈值"]].groupby(["城市", "日期"])["变量名称"].agg(list)
    p95_mask = (
        components["数据完整状态"].eq("完整") & components["实际观测值"].notna() &
        components["Q95"].notna() & components["实际观测值"].ge(components["Q95"])
    )
    p95_lists = components[p95_mask].groupby(["城市", "日期"])["变量名称"].agg(list)
    p99_lists = components[components["是否达到P99"]].groupby(["城市", "日期"])["变量名称"].agg(list)
    keys = pd.MultiIndex.from_frame(components[["城市", "日期"]])
    components["P95超过要素数量"] = [len(p95_lists.get(key, [])) for key in keys]
    components["P99超过要素数量"] = [len(p99_lists.get(key, [])) for key in keys]
    components["超过要素列表"] = ["；".join(extreme_lists.get(key, []) if version == "P95" else p99_lists.get(key, [])) for key in keys]
    components["是否复合强对流代理事件"] = components["P95超过要素数量"].ge(2) if version == "P95" else components["P99超过要素数量"].ge(2)
    # Add one auditable composite row per city-day. Component rows remain intact.
    base = components.drop_duplicates(["城市", "日期"])[BASE_DETAIL_COLUMNS].copy()
    base["天气类型"] = "强对流代理"
    base["事件子类型"] = "复合强对流代理事件"
    base["变量名称"] = "达到同级阈值的强对流代理要素数量"
    base["实际观测值"] = base["P95超过要素数量"] if version == "P95" else base["P99超过要素数量"]
    base[["Q01", "Q05", "Q95", "Q99"]] = np.nan
    base["当前判定阈值"] = 2.0
    base["是否超过阈值"] = base["实际观测值"].ge(2) & base["数据完整状态"].eq("完整")
    base["超阈值幅度"] = np.where(base["是否超过阈值"], base["实际观测值"] - 2.0, np.nan)
    base["是否达到P99"] = base["P99超过要素数量"].ge(2) & base["数据完整状态"].eq("完整")
    base["极端等级"] = np.where(base["是否达到P99"], "P99级", np.where(base["是否超过阈值"], "P95级", "非极端"))
    base["是否复合强对流代理事件"] = base["是否超过阈值"]
    base["备注"] = "至少两个强对流代理变量达到同一级别阈值；属于气象代理，不能等同实况雷电、冰雹或龙卷"
    return pd.concat([components, base], ignore_index=True)


def _mark_cross_weather(detail: pd.DataFrame) -> pd.DataFrame:
    result = detail.copy()
    extremes = result[result["是否超过阈值"]]
    counts = extremes.groupby(["城市", "日期"])["天气类型"].nunique()
    keys = pd.MultiIndex.from_frame(result[["城市", "日期"]])
    result["是否复合天气"] = [counts.get(key, 0) >= 2 for key in keys]
    return result


def identify_all_extremes() -> dict[str, pd.DataFrame]:
    cfg = load_config()
    logger = setup_logging()
    daily_path = DATA_DIR / "daily_weather" / "全部城市日度天气_1990_最新日期.parquet"
    threshold_path = DATA_DIR / "intermediate" / "daily_thresholds.parquet"
    require_file(daily_path, "python scripts/03_build_daily_weather.py")
    require_file(threshold_path, "python scripts/04_calculate_dynamic_thresholds.py")
    daily = pd.read_parquet(daily_path)
    daily["日期"] = pd.to_datetime(daily["日期"])
    daily = daily[daily["日期"] >= pd.Timestamp(cfg["event_start_date"])]
    thresholds = pd.read_parquet(threshold_path)
    outputs: dict[str, pd.DataFrame] = {}
    for version in ["P95", "P99"]:
        detail = pd.concat([
            identify_heat_extremes(daily, thresholds, version),
            identify_cold_extremes(daily, thresholds, version),
            identify_convective_proxy_extremes(daily, thresholds, version),
        ], ignore_index=True)
        detail = _mark_cross_weather(detail).sort_values(["城市", "日期", "天气类型", "事件子类型"])
        path = output_path("events", f"极端天气逐日判定明细_{version}版_2019_最新日期.parquet")
        detail.to_parquet(path, index=False)
        outputs[version] = detail
        logger.info("%s 日级判定完成：%d 个判定行，%d 个极端行", version, len(detail), int(detail["是否超过阈值"].sum()))
    p95_keys = set(map(tuple, outputs["P95"].loc[outputs["P95"]["是否超过阈值"], ["城市", "日期", "事件子类型"]].to_numpy()))
    p99_rows = outputs["P99"].loc[outputs["P99"]["是否超过阈值"], ["城市", "日期", "事件子类型"]]
    subset_failures = [tuple(row) for row in p99_rows.to_numpy() if tuple(row) not in p95_keys]
    qc = pd.DataFrame([{
        "检查项": "P99事件是否为P95事件子集", "检查状态": "通过" if not subset_failures else "失败",
        "失败数量": len(subset_failures), "详情": str(subset_failures[:20]),
    }])
    qc.to_parquet(DATA_DIR / "intermediate" / "event_identification_quality.parquet", index=False)
    return outputs
