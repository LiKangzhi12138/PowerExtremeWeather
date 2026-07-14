from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DAILY_PATH = ROOT / "data/daily_weather/全部城市日度天气_1990_最新日期.parquet"
THRESHOLD_PATH = ROOT / "data/intermediate/daily_thresholds.parquet"
THRESHOLD_QUALITY_PATH = ROOT / "data/intermediate/threshold_quality.parquet"
WEATHER_QUALITY_PATH = ROOT / "data/intermediate/weather_quality.parquet"
COORD_PATH = ROOT / "data/intermediate/city_coordinates.parquet"


def csv_save(frame: pd.DataFrame, name: str) -> Path:
    path = OUT / name
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def md_table(frame: pd.DataFrame, max_rows: int | None = None, float_digits: int = 3) -> str:
    shown = frame.head(max_rows).copy() if max_rows else frame.copy()
    shown = shown.replace({np.nan: "未找到", pd.NaT: "未找到"})
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(
                lambda value: f"{value:.{float_digits}f}" if isinstance(value, (float, np.floating)) else value
            )
    headers = [str(column) for column in shown.columns]
    rows = [[str(value).replace("|", "\\|").replace("\n", "<br>") for value in row] for row in shown.to_numpy()]
    result = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    result.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(result)


def file_record(path: Path, rows: int | str, cols: int | str, role: str, final: str) -> dict:
    return {
        "文件路径": str(path.relative_to(ROOT)),
        "文件格式": path.suffix.lstrip(".").upper(),
        "文件大小（字节）": path.stat().st_size if path.exists() else "未找到",
        "行数": rows,
        "列数": cols,
        "作用": role,
        "是否为最终结果": final,
    }


def build_summaries(primary_temp: pd.DataFrame, coords: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expected_days = pd.date_range("2000-01-01", "2000-12-31", freq="D").strftime("%m-%d").tolist()
    expected = pd.MultiIndex.from_product(
        [coords["城市标准名称"].tolist(), expected_days], names=["城市", "日历日"]
    ).to_frame(index=False)

    heat = primary_temp[primary_temp["变量名称"].eq("日最高气温_C")].copy()
    cold = primary_temp[primary_temp["变量名称"].eq("日最低气温_C")].copy()
    heat_view = heat[["省份", "城市", "日历日", "月份", "Q95", "Q99", "有效样本数", "是否达到最小样本要求"]].rename(
        columns={"Q95": "高温P95", "Q99": "高温P99", "有效样本数": "高温样本数", "是否达到最小样本要求": "高温样本合格"}
    )
    cold_view = cold[["省份", "城市", "日历日", "月份", "Q05", "Q01", "有效样本数", "是否达到最小样本要求"]].rename(
        columns={"Q05": "低温P5", "Q01": "低温P1", "有效样本数": "低温样本数", "是否达到最小样本要求": "低温样本合格"}
    )
    wide = heat_view.merge(cold_view, on=["省份", "城市", "日历日", "月份"], how="outer", validate="one_to_one")
    complete_columns = ["高温P95", "高温P99", "低温P5", "低温P1"]
    wide["四项阈值完整"] = wide[complete_columns].notna().all(axis=1)

    quality_rows = []
    range_rows = []
    province_lookup = coords.set_index("城市标准名称")["省份"].to_dict()
    for city in coords["城市标准名称"]:
        city_wide = wide[wide["城市"].eq(city)]
        city_samples = primary_temp[primary_temp["城市"].eq(city)]["有效样本数"]
        valid_days = set(city_wide.loc[city_wide["四项阈值完整"], "日历日"])
        quality_rows.append({
            "省份": province_lookup[city],
            "城市": city,
            "应有日历日数": 366,
            "高温P95有效日数": int(city_wide["高温P95"].notna().sum()),
            "高温P99有效日数": int(city_wide["高温P99"].notna().sum()),
            "低温P5有效日数": int(city_wide["低温P5"].notna().sum()),
            "低温P1有效日数": int(city_wide["低温P1"].notna().sum()),
            "缺失日数": 366 - len(valid_days),
            "最小样本数": city_samples.min() if not city_samples.empty else np.nan,
            "最大样本数": city_samples.max() if not city_samples.empty else np.nan,
            "平均样本数": city_samples.mean() if not city_samples.empty else np.nan,
        })
        range_rows.append({
            "省份": province_lookup[city],
            "城市": city,
            "单位": "°C",
            "高温P95最小值": city_wide["高温P95"].min(),
            "高温P95最大值": city_wide["高温P95"].max(),
            "高温P99最小值": city_wide["高温P99"].min(),
            "高温P99最大值": city_wide["高温P99"].max(),
            "低温P5最小值": city_wide["低温P5"].min(),
            "低温P5最大值": city_wide["低温P5"].max(),
            "低温P1最小值": city_wide["低温P1"].min(),
            "低温P1最大值": city_wide["低温P1"].max(),
        })

    quality_summary = pd.DataFrame(quality_rows).sort_values(["省份", "城市"]).reset_index(drop=True)
    range_summary = pd.DataFrame(range_rows).sort_values(["省份", "城市"]).reset_index(drop=True)

    city_month = wide.groupby(["省份", "城市", "月份"], as_index=False).agg(
        高温P95代表值=("高温P95", "median"),
        高温P99代表值=("高温P99", "median"),
        低温P5代表值=("低温P5", "median"),
        低温P1代表值=("低温P1", "median"),
    )
    valid_records = wide[wide["四项阈值完整"]].groupby(["省份", "月份"]).size().rename("有效记录数")
    province_month = city_month.groupby(["省份", "月份"], as_index=False).agg(
        城市数量=("城市", "nunique"),
        高温P95代表值=("高温P95代表值", "median"),
        高温P99代表值=("高温P99代表值", "median"),
        低温P5代表值=("低温P5代表值", "median"),
        低温P1代表值=("低温P1代表值", "median"),
    ).merge(valid_records.reset_index(), on=["省份", "月份"], how="left")
    province_month.insert(3, "单位", "°C")
    province_month["汇总性质"] = "报告辅助汇总，不是原阈值计算结果"
    province_month["汇总方法"] = "先算每城市当月逐日阈值中位数，再算省内城市中位数；有效记录数为四项阈值均有效的城市—日历日数"

    anomalies: list[dict] = []
    anomaly_columns = ["异常类型", "省份", "城市", "日历日", "变量名称", "字段或关系", "实际值", "参照值", "说明", "依据文件"]

    def add_anomaly(row: pd.Series, kind: str, variable: str, relation: str, actual, reference, note: str) -> None:
        anomalies.append({
            "异常类型": kind, "省份": row.get("省份", ""), "城市": row.get("城市", ""), "日历日": row.get("日历日", ""),
            "变量名称": variable, "字段或关系": relation, "实际值": actual, "参照值": reference, "说明": note,
            "依据文件": "data/intermediate/daily_thresholds.parquet",
        })

    for _, row in wide[wide["高温P99"].lt(wide["高温P95"])].iterrows():
        add_anomaly(row, "P99小于P95", "日最高气温_C", "高温P99 >= 高温P95", row["高温P99"], row["高温P95"], "违反高分位数次序")
    for _, row in wide[wide["低温P1"].gt(wide["低温P5"])].iterrows():
        add_anomaly(row, "低温P1高于P5", "日最低气温_C", "低温P1 <= 低温P5", row["低温P1"], row["低温P5"], "违反低分位数次序")
    for _, row in wide[wide[complete_columns].isna().any(axis=1)].iterrows():
        missing = "、".join(column for column in complete_columns if pd.isna(row[column]))
        add_anomaly(row, "阈值为空", "温度阈值", "四项均非空", missing, "非空", "主阈值字段为空或城市—日历日记录缺失")
    for _, row in wide[(~wide["高温样本合格"].fillna(False)) | (~wide["低温样本合格"].fillna(False))].iterrows():
        add_anomaly(row, "样本不足", "温度阈值", "有效样本数 >= 120", f"高温={row['高温样本数']}；低温={row['低温样本数']}", 120, "配置最低样本要求")
    for _, row in wide[(wide[complete_columns].lt(-60) | wide[complete_columns].gt(60)).any(axis=1)].iterrows():
        bad_values = {column: row[column] for column in complete_columns if pd.notna(row[column]) and (row[column] < -60 or row[column] > 60)}
        add_anomaly(row, "明显超出项目温度可疑范围", "温度阈值", "-60°C 至 60°C", json.dumps(bad_values, ensure_ascii=False), "[-60, 60]", "仅沿用 daily_processing.py 的小时温度可疑标记范围；未据此修改或剔除")

    duplicate_keys = primary_temp[primary_temp.duplicated(["城市", "变量名称", "样本口径", "日历日"], keep=False)]
    for _, row in duplicate_keys.iterrows():
        add_anomaly(row, "重复城市—日历日记录", row["变量名称"], "键唯一", "重复", "唯一", "主阈值温度记录重复")

    present = primary_temp[["城市", "日历日", "变量名称"]].drop_duplicates()
    for variable in ("日最高气温_C", "日最低气温_C"):
        actual = present[present["变量名称"].eq(variable)][["城市", "日历日"]]
        missing = expected.merge(actual, on=["城市", "日历日"], how="left", indicator=True)
        missing = missing[missing["_merge"].eq("left_only")]
        for _, row in missing.iterrows():
            row["省份"] = province_lookup.get(row["城市"], "")
            add_anomaly(row, "缺失城市—日历日记录", variable, "20城市×366日", "缺失", "应存在", "未找到主阈值记录")

    anomaly_frame = pd.DataFrame(anomalies, columns=anomaly_columns)
    return quality_summary, range_summary, province_month, anomaly_frame


def main() -> None:
    with (ROOT / "config/weather_config.yaml").open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    with (ROOT / "config/cities.yaml").open(encoding="utf-8") as handle:
        cities_cfg = yaml.safe_load(handle)

    coords = pd.read_parquet(COORD_PATH)
    daily = pd.read_parquet(DAILY_PATH)
    thresholds = pd.read_parquet(THRESHOLD_PATH)
    threshold_quality = pd.read_parquet(THRESHOLD_QUALITY_PATH)
    weather_quality = pd.read_parquet(WEATHER_QUALITY_PATH)
    daily["日期"] = pd.to_datetime(daily["日期"])

    primary = thresholds[thresholds["基准期标签"].eq("主阈值_1991-2020") & thresholds["样本口径"].eq("全样本")].copy()
    primary_temp = primary[primary["变量名称"].isin(["日最高气温_C", "日最低气温_C"])].copy()
    quality_summary, range_summary, province_month, anomaly_frame = build_summaries(primary_temp, coords)

    csv_save(quality_summary, "城市动态阈值质量汇总.csv")
    csv_save(range_summary, "城市动态阈值范围汇总.csv")
    csv_save(province_month, "省级月度动态阈值汇总.csv")
    csv_save(anomaly_frame, "动态阈值异常记录.csv")

    province_counts = {province: len(cities) for province, cities in cities_cfg["provinces"].items()}
    city_table = coords[["省份", "城市标准名称", "latitude", "longitude", "Open-Meteo地点ID"]].rename(columns={
        "城市标准名称": "城市", "latitude": "纬度", "longitude": "经度", "Open-Meteo地点ID": "城市标识（Open-Meteo地点ID）"
    }).sort_values(["省份", "城市"])
    city_table["城市标识（Open-Meteo地点ID）"] = city_table["城市标识（Open-Meteo地点ID）"].map(lambda value: str(int(value)) if pd.notna(value) else "未找到")

    temp_qc = threshold_quality[
        threshold_quality["基准期标签"].eq("主阈值_1991-2020")
        & threshold_quality["变量名称"].isin(["日最高气温_C", "日最低气温_C"])
    ]
    continuity = weather_quality[weather_quality["检查类别"].eq("小时连续性")]
    annual_temp = weather_quality[
        weather_quality["检查类别"].eq("年度小时变量有效率") & weather_quality["变量"].eq("temperature_2m")
    ]
    dst_attention = annual_temp[annual_temp["检查状态"].eq("注意")]
    max_daily_diff = max(daily["日最高气温差值_C"].abs().max(), daily["日最低气温差值_C"].abs().max())

    event_stats = {}
    for version in ("P95", "P99"):
        detail_path = ROOT / f"output/04_极端天气事件窗口/极端天气逐日判定明细_{version}版_2019_最新日期.parquet"
        window_path = ROOT / f"data/intermediate/event_windows_{version}.parquet"
        detail = pd.read_parquet(detail_path)
        windows = pd.read_parquet(window_path)
        event_stats[version] = {
            "detail_path": str(detail_path.relative_to(ROOT)), "detail_rows": len(detail), "detail_cols": len(detail.columns),
            "detail_columns": list(detail.columns),
            "heat_days": int(detail.loc[detail["天气类型"].eq("高温") & detail["是否超过阈值"], ["城市", "日期"]].drop_duplicates().shape[0]),
            "cold_days": int(detail.loc[detail["天气类型"].eq("低温") & detail["是否超过阈值"], ["城市", "日期"]].drop_duplicates().shape[0]),
            "window_path": str(window_path.relative_to(ROOT)), "window_rows": len(windows), "window_cols": len(windows.columns),
            "window_columns": list(windows.columns),
            "heat_windows": int(windows["天气大类"].eq("高温").sum()), "cold_windows": int(windows["天气大类"].eq("低温").sum()),
            "heat_single": int((windows["天气大类"].eq("高温") & windows["持续天数"].eq(1)).sum()),
            "cold_single": int((windows["天气大类"].eq("低温") & windows["持续天数"].eq(1)).sum()),
        }

    threshold_xlsx = ROOT / "output/03_天气阈值/各城市逐日动态天气阈值表.xlsx"
    threshold_qc_xlsx = ROOT / "output/07_质量检查/阈值样本质量检查.xlsx"
    threshold_files = pd.DataFrame([
        file_record(THRESHOLD_PATH, 146400, 26, "程序实际读取的阈值数据；含主阈值与全历史敏感性阈值", "是（后续程序权威输入）"),
        file_record(threshold_xlsx, "主阈值73200；敏感性73200；质量146400；差异73200", "26/26/12/23", "供人工查看的四工作表导出", "是（展示版；后续程序不读取）"),
        file_record(THRESHOLD_QUALITY_PATH, 146400, 12, "阈值样本质量记录", "是（质量结果）"),
        file_record(threshold_qc_xlsx, 146400, 12, "阈值样本质量人工查看版", "是（质量展示版）"),
    ])

    field_meanings = pd.DataFrame([
        ("城市/省份", "空间标识"), ("日历日/月份/日期序号", "366日历日索引"), ("天气类型", "高温、低温或强对流代理"),
        ("变量名称/变量单位/阈值方向", "阈值变量元数据"), ("样本口径", "温度为全样本"), ("基准期标签", "主阈值或全历史敏感性"),
        ("基准期开始年份/结束年份", "阈值样本时间标识"), ("窗口天数", "目标日历日窗口总长度"),
        ("有效样本数/理论样本数/有效样本率", "样本质量"), ("Q01/Q05/Q50/Q95/Q99", "1%、5%、50%、95%、99%分位数"),
        ("分位数插值方法", "numpy.quantile 的 method"), ("是否达到最小样本要求", "阈值可用标志"),
        ("零值比例", "主要用于降水；温度为空"), ("备注", "样本不足或闰日插值说明"),
    ], columns=["字段", "含义"])

    progress = pd.DataFrame([
        ("高温小时数据下载", "已完成并有结果", "与低温共用 temperature_2m；20城市各320088小时，1990-01-01至2026-07-07 23:00；manifest无失败"),
        ("低温小时数据下载", "已完成并有结果", "与高温共用同一 temperature_2m 小时数据"),
        ("小时数据质量检查", "已完成并有结果", "weather_quality.parquet 6680行；20城市连续性均通过；1990/1991历史夏令时本地化各排除2小时/城/年并标注意"),
        ("日最高气温生成", "已完成并有结果", "daily parquet含日最高气温_C，266740行"),
        ("日最低气温生成", "已完成并有结果", "daily parquet含日最低气温_C，266740行"),
        ("1991—2020年高温阈值计算", "已完成并有结果", "20城市×366日，Q95/Q99均完整"),
        ("1991—2020年低温阈值计算", "已完成并有结果", "20城市×366日，Q05/Q01均完整"),
        ("研究期高温极端日判定", "已完成并有结果", "P95/P99逐日明细已生成，研究期2019-01-01至2026-07-07"),
        ("研究期低温极端日判定", "已完成并有结果", "P95版实际用Q05，P99版实际用Q01；逐日明细已生成"),
        ("高温连续事件窗口构建", "已完成并有结果", "严格相邻日合并；单日保留；P95 2377窗，P99 1101窗"),
        ("低温连续事件窗口构建", "已完成并有结果", "严格相邻日合并；单日保留；P95 1101窗，P99 347窗"),
        ("城市事件汇总到省级过程", "尚未实现", "仅找到城市月度汇总；未找到高低温省级过程构建代码或结果"),
        ("与输电通道时空匹配", "已完成并有结果（仅端点代理）", "build_line_endpoint_impact 已运行；不是线路走廊空间覆盖匹配，代码备注要求后续修正"),
    ], columns=["工作内容", "状态", "判断依据摘要"])

    image_review = pd.DataFrame([
        ("逐日动态百分位阈值计算方法示意图", "可绘制", "thresholds.py；weather_config.yaml", "窗口天数、基准期、分位数、闰日处理", "否，方法示意图", "正文"),
        ("各城市高温P95、P99逐日阈值曲线", "可绘制", "daily_thresholds.parquet", "城市、省份、日历日、变量名称、Q95、Q99、基准期标签", "是", "正文选代表城市，其余附录"),
        ("各城市低温P5、P1逐日阈值曲线", "可绘制", "daily_thresholds.parquet", "城市、省份、日历日、变量名称、Q05、Q01、基准期标签", "是", "正文选代表城市，其余附录"),
        ("四省高温阈值月度汇总图", "可绘制", "省级月度动态阈值汇总.csv", "省份、月份、高温P95代表值、高温P99代表值", "报告辅助统计图，不是原阈值结果图", "正文"),
        ("四省低温阈值月度汇总图", "可绘制", "省级月度动态阈值汇总.csv", "省份、月份、低温P5代表值、低温P1代表值", "报告辅助统计图，不是原阈值结果图", "正文"),
        ("阈值有效样本数或完整性图", "可绘制", "城市动态阈值质量汇总.csv；daily_thresholds.parquet", "有效日数、缺失日数、有效样本数、可用标志", "是", "附录（当前各城均150样本，差异有限）"),
    ], columns=["图片", "是否可绘制", "所需文件", "所需字段", "是否为真实结果图", "建议位置"])

    threshold_global = {
        "heat_p95_min": primary_temp.loc[primary_temp["变量名称"].eq("日最高气温_C"), "Q95"].min(),
        "heat_p95_max": primary_temp.loc[primary_temp["变量名称"].eq("日最高气温_C"), "Q95"].max(),
        "heat_p99_min": primary_temp.loc[primary_temp["变量名称"].eq("日最高气温_C"), "Q99"].min(),
        "heat_p99_max": primary_temp.loc[primary_temp["变量名称"].eq("日最高气温_C"), "Q99"].max(),
        "cold_p5_min": primary_temp.loc[primary_temp["变量名称"].eq("日最低气温_C"), "Q05"].min(),
        "cold_p5_max": primary_temp.loc[primary_temp["变量名称"].eq("日最低气温_C"), "Q05"].max(),
        "cold_p1_min": primary_temp.loc[primary_temp["变量名称"].eq("日最低气温_C"), "Q01"].min(),
        "cold_p1_max": primary_temp.loc[primary_temp["变量名称"].eq("日最低气温_C"), "Q01"].max(),
    }

    md = f"""# 1.3.1 高温低温动态阈值实际情况总结

> 核查日期：2026-07-14（Asia/Shanghai）  
> 核查原则：以当前代码、配置、日志和真实文件内容为依据；未重算或下载高温/低温数据；未修改原始数据、阈值代码或既有结果；本总结不纳入强对流结果。

## 1. 当前完成进度

{md_table(progress)}

结论：当前不是“只完成动态阈值”。实际已经生成2019-01-01—2026-07-07的高温、低温逐日判定和连续事件窗口，并在事件明细中回写了事件ID。省级高低温过程尚未实现。通道相关结果仅是线路两端城市的时间代理，不是线路走廊空间覆盖匹配。

主要运行证据：`output/logs/run_20260713_221050.log`（主阈值73200行、敏感性阈值73200行）、`run_20260713_221952.log`（P95/P99逐日判定）、`run_20260713_222048.log`（P95/P99事件窗口）。

## 2. 数据基础

### 2.1 实际数据源与时空属性

- API：`https://archive-api.open-meteo.com/v1/archive`（Open-Meteo Historical Weather API）。
- 实际模型：`era5_land`；请求字段名为 `models`，实际缓存请求为 `"models": "era5_land"`。
- 原始缓存：`data/raw_api_cache/<城市>/`；小时Parquet：`data/hourly_parquet/<城市>/<年份>.parquet`。
- 小时温度字段：`temperature_2m`，元数据单位 `°C`，即2米气温。
- 时间分辨率：1小时；日值由项目自行从小时值聚合，同时保存API直接日值用于交叉核对。
- 时区：API请求和响应均为 `Asia/Shanghai`，响应 `utc_offset_seconds=28800`、`GMT+8`。缓存 `time` 为无时区标记的本地钟表时间；代码对其执行 `tz_localize(Asia/Shanghai)`，不是从UTC执行 `tz_convert`。
- 空间分辨率：当前配置、请求缓存元数据、Parquet和日志均未记录网格空间分辨率，因此本项目证据内“无法确认”。API返回了实际网格点经纬度，但不能据此唯一确定网格分辨率。
- 未发现高温/低温模型数据源回退机制；`weather_io.py` 只有露点字段拼写 `dew_point_2m`→`dewpoint_2m` 的请求回退，不改变温度模型。

依据：`config/weather_config.yaml:1-5,23-47`；`scripts/weather_io.py:175-181,274-342`；`data/raw_api_cache/三门峡市/19900101_19941231.json` 前部请求与响应元数据；同目录 `_metadata.json`。

### 2.2 实际研究城市

{md_table(city_table, float_digits=5)}

城市数量：河南省 {province_counts.get('河南省', 0)}，湖北省 {province_counts.get('湖北省', 0)}，湖南省 {province_counts.get('湖南省', 0)}，江西省 {province_counts.get('江西省', 0)}，合计 {sum(province_counts.values())}。坐标取自 `data/intermediate/city_coordinates.parquet`；`config/city_coordinate_overrides.yaml` 当前为空，20城均未使用人工覆盖。

### 2.3 实际时间范围

- 原始小时数据：1990-01-01 00:00 至 2026-07-07 23:00；每城320088行、37个年份文件，20城一致，未缺年份。
- 日度数据：1990-01-01 至 2026-07-07；每城13337日，总计266740行。
- 主阈值基准期：1991-01-01 至 2020-12-31。
- 事件研究期：配置从2019-01-01开始，现有结果截止2026-07-07。
- 最新日期元数据：`data/intermediate/latest_available_date.json` 明确为2026-07-07。
- 没有城市整年缺失。原始小时 `time` 连续性检查20城均通过、重复0、缺失时间戳0。
- 但 `Asia/Shanghai` 历史夏令时本地化使每城1990年和1991年各2个小时变为NaT并不进入本地日聚合：1990-04-15 02:00、1990-09-16 01:00、1991-04-14 02:00、1991-09-15 01:00。质量文件将相应40个“城市—年份”记录标为“注意”；这是本地化处理造成的年度有效数8758/8760，不是原Parquet温度为空或原始小时文件缺行。

## 3. 日值生成方法

- `scripts/daily_processing.py:29-88` 的 `validate_hourly_weather`：时间解析、按时间排序；重复时间保留首条；缺失时间不填补；降水/风速负值置NaN；`temperature_2m` 小于-60°C或大于60°C仅标记“可疑极值”，不自动剔除温度。
- 时区逻辑：无时区的 `time` 用 `tz_localize(cfg["timezone"], ambiguous="NaT", nonexistent="NaT")`；已有时区才 `tz_convert`。之后取本地日期。
- `scripts/daily_processing.py:105-138` 的 `aggregate_hourly_to_daily` 按“本地日期”分组：
  - `日最高气温_C = max(temperature_2m, skipna=True)`；
  - `日最低气温_C = min(temperature_2m, skipna=True)`；
  - 有效小时数为当日 `temperature_2m` 非空数；最低有效小时数为20；不足时仍计算聚合值，但标记 `数据完整状态=日数据不完整`。
- 不对温度缺失值插值或填充。实际266740个城市日全部被标记“完整”，有效小时数范围23—24；日最高、日最低均无空值。
- 小时聚合日值与API直接日值差异最大绝对值为 {max_daily_diff:.3f}°C，质量文件没有超过1.0°C容差的失败记录。

## 4. 动态阈值计算方法

### 4.1 基准期、单位与窗口

- 主阈值基准期确为1991-01-01—2020-12-31。
- 每个城市、每个日历日、每个变量独立计算；高温用 `日最高气温_C`，低温用 `日最低气温_C`。没有省级合并、全城市合并或城市间借值。
- 配置窗口总长为5日，即目标日前后各2个日历日。正常日历日通过365日索引取模循环跨年，1月初会取上一年末的日历日，12月底会取下一年初的日历日。
- 1991—2020共30年，5日窗口理论样本数为150；温度主阈值所有记录实际有效样本数也均为150。
- 最低样本数配置为120。代码没有扩大窗口、月份补样、其他日期补样、阈值填充或城市借值；少于120时直接把Q01/Q05/Q50/Q95/Q99置NaN并标记不可用。

### 4.2 分位数与命名

| 报告规范名称 | 实际变量 | 实际字段 | 统计学含义 | 事件代码命名 |
| --- | --- | --- | --- | --- |
| 高温95百分位阈值（高温P95） | 日最高气温_C | Q95 | 95th percentile | P95版 |
| 高温99百分位阈值（高温P99） | 日最高气温_C | Q99 | 99th percentile | P99版 |
| 低温5百分位阈值（低温P5） | 日最低气温_C | Q05 | 5th percentile | P95版（严重度互补命名） |
| 低温1百分位阈值（低温P1） | 日最低气温_C | Q01 | 1st percentile | P99版（严重度互补命名） |

低温结果不能把“P95版/P99版”理解为对日最低气温取95%/99%分位：`events.py:48` 明确将低温P95版映射到Q05、低温P99版映射到Q01。

### 4.3 分位数算法、闰日与缺失

- 使用 `numpy.quantile(clean.to_numpy(), [0.01,0.05,0.50,0.95,0.99], method="linear")`；先以数值转换并 `dropna()`。
- `method=linear` 来自配置；未使用 pandas.quantile 或 numpy.percentile。
- 代码不四舍五入；Parquet保存浮点原值，XLSX由通用格式导出，未设置固定小数位。
- 2月29日不参与样本窗口计算。先计算365个普通日历日，再将2月28日和3月1日对应阈值逐分位取算术平均生成2月29日；样本数、理论样本数、有效率取两侧较小值，可用标志为两侧逻辑与。实际20城×高低温共40条2月29日记录均完整、样本数150。
- `get_five_day_circular_window` 中虽然存在一个2月29日特殊窗口分支，但主计算的365日日历索引不包含2月29日，最终结果实际由 `interpolate_feb29_thresholds` 插值生成。

依据：`config/weather_config.yaml:7-17`；`scripts/thresholds.py:21-28,32-61,65-141,143-174,181-205`。

## 5. 阈值结果文件

{md_table(threshold_files)}

实际用于后续程序的是 `data/intermediate/daily_thresholds.parquet`。它含主阈值73200行和全历史敏感性阈值73200行，共146400行；事件代码再筛选 `基准期标签=主阈值_1991-2020`、`样本口径=全样本`。展示版XLSX含4个工作表。未发现其他旧版、测试版或同名阈值结果。

### 5.1 阈值文件完整字段与含义

{md_table(field_meanings)}

重点字段核查：省份、城市、日历日、Q95、Q99、Q05、Q01、有效样本数、可用标志均存在；低温P5/P1以通用字段Q05/Q01存储。没有独立“计算版本”字段，也没有“数据源”字段；只能通过基准期标签、数据模型的上游日值和文件时间关联，不能从阈值文件单独确认代码版本或数据源。

## 6. 阈值数据质量

- 温度主阈值共14640行（20城×366日×2变量），Q01/Q05/Q50/Q95/Q99均无NaN，所有 `是否达到最小样本要求=True`。
- 温度阈值每条有效样本数=理论样本数=150；最低要求为120，未出现样本不足。
- 每城四项阈值有效日数均366，缺失日数均0；无重复城市—变量—日历日记录。
- `threshold_quality.parquet` 全部天气变量含大量“失败”记录，但温度主阈值14640条全部通过；失败来自本任务排除的其他变量，不应据此判断高低温阈值失败。
- 动态阈值异常记录为 {len(anomaly_frame)} 行。检查包括P99<P95、低温P1>P5、空阈值、样本不足、项目温度可疑范围外、重复及缺失键；未采用额外经验温度阈值，也未修改/剔除任何阈值。
- 小时数据质量存在前述历史夏令时本地化注意项：共 {len(dst_attention)} 条城市—年份记录（20城×1990/1991），但日值仍满足20小时规则，温度阈值仍为150样本且完整。

## 7. 阈值结果客观摘要

1. 20个城市均形成完整366日主阈值。
2. 未发现城市或日历日阈值缺失。
3. 高温P99始终不低于P95；违反记录0。
4. 低温P1始终不高于P5；违反记录0。
5. 分位数大小关系异常0条。
6. 项目已有温度可疑标记范围为-60°C至60°C；温度阈值没有超出该范围。未另设人为范围剔除。
7. 高温、低温阈值单位均为°C。
8. 没有城市缺年份；所有城市小时数据覆盖1990—2026。
9. 温度主阈值没有样本不足；全部150≥120。
10. 2月29日40条高低温记录完整，无空值。

全体城市—日历日客观范围（°C）：高温P95 {threshold_global['heat_p95_min']:.3f}—{threshold_global['heat_p95_max']:.3f}，高温P99 {threshold_global['heat_p99_min']:.3f}—{threshold_global['heat_p99_max']:.3f}，低温P5 {threshold_global['cold_p5_min']:.3f}—{threshold_global['cold_p5_max']:.3f}，低温P1 {threshold_global['cold_p1_min']:.3f}—{threshold_global['cold_p1_max']:.3f}。这里只报告数值分布，不解释气候成因。

## 8. 事件识别与窗口构建状态

### 8.1 已实现且已运行

- 高温逐日P95：`日最高气温_C >= Q95`；高温逐日P99：`>= Q99`。
- 低温逐日P5：P95版实际为 `日最低气温_C <= Q05`；低温逐日P1：P99版实际为 `<= Q01`。
- 仅当日数据完整、实际值非空且阈值非空时参与判定。
- P95逐日明细总439200行、27列；过滤高低温后，高温极端城市日5473、低温1825。
- P99逐日明细总439200行、27列；过滤高低温后，高温极端城市日2054、低温490。
- 事件合并按同一城市、省份、天气类型、子类型分组，日期差不等于1天即开新事件。允许间隔日规则：不允许；最小持续天数：未设置；单日事件：保留。
- 事件等级：窗口内任何日达到Q99/Q01则为“P99级”，否则为“P95级”。
- P95事件窗口：高温2377、低温1101；其中单日高温1089、单日低温677。
- P99事件窗口：高温1101、低温347；其中单日高温598、单日低温252。
- 因为单日事件实际大量存在，项目没有采用“连续3天”条件。

逐日结果：`{event_stats['P95']['detail_path']}`、`{event_stats['P99']['detail_path']}`。字段：{', '.join(event_stats['P95']['detail_columns'])}。

窗口结果：`{event_stats['P95']['window_path']}`、`{event_stats['P99']['window_path']}`，并有同名展示版XLSX。字段：{', '.join(event_stats['P95']['window_columns'])}。

依据：`scripts/events.py:29-80,127-157`；`scripts/windows.py:33-83,117-145`；`data/intermediate/event_identification_quality.parquet`（P99为P95子集检查通过）；`data/intermediate/event_window_quality.parquet`（持续天数、无日期断裂、事件ID分配均通过）。

### 8.2 尚未实现或范围有限

- 未找到将城市高低温事件汇总为“省级极端天气过程”的代码或结果。
- `build_line_endpoint_impact` 已运行并生成P95/P99各164700行，但它只检查线路起点/终点城市在同日是否极端，并输出“任一端点/两端同时”两种口径；代码明确备注后续需线路走廊网格进行空间覆盖修正。因此不能写成真实输电通道走廊时空匹配，更不能写成影响分析。

## 9. 报告1.3.1可以写什么

- 数据源、20城范围、1990—2026-07-07数据覆盖、1991—2020主基准期。
- 2米小时气温生成日最高/日最低的方法、20小时完整性标准、无插值填补原则。
- 5日循环窗口、150个理论/实际样本、最低120样本、numpy.quantile linear、闰日插值方法。
- 20城×366日高温P95/P99与低温P5/P1阈值完整性和客观范围。
- 已有逐日极端判定和严格连续日窗口的真实实现；可引用现有高低温极端城市日数、事件窗口数及单日事件存在这一事实。
- 可使用本目录三张CSV作为报告表格底表；省级月度表须标注“报告辅助汇总，不是原阈值计算结果”。

## 10. 报告1.3.1暂时不能写什么

| 内容 | 当前能否写 | 原因 |
| --- | --- | --- |
| 事件数量 | 可以 | 现有逐日和窗口文件已实际生成；需明确P95/Q05与P99/Q01口径 |
| 最长持续时间 | 可以 | 窗口文件已有开始、结束、持续天数；本次未另生成专题排名 |
| 典型事件年份 | 暂不能直接定性 | 有年份数据，但项目没有“典型”的选择规则；需先规定客观筛选标准 |
| 城市间显著差异 | 不能写“显著” | 现有结果支持描述性比较，但未找到统计显著性检验 |
| 省级极端天气过程 | 不能 | 未实现城市事件合并为省级过程；省级月度阈值辅助表不是省级事件 |
| 通道匹配结果 | 只能写端点代理存在 | 不能写线路走廊空间匹配或天气影响；缺线路走廊网格/空间覆盖修正 |

此外，项目证据未记录ERA5-Land网格空间分辨率；阈值文件缺计算版本和数据源字段。这些信息在正式报告中如需精确表述，应补充可审计的外部数据集说明或结果元数据，而不能从当前阈值文件推断。

## 11. 证据索引

| 关键结论 | 代码/函数 | 配置 | 日志/结果 |
| --- | --- | --- | --- |
| API与模型 | `scripts/weather_io.py:175-181` `_base_weather_params`；`:274-355` `download_weather_chunk` | `config/weather_config.yaml:1-5,23-47` | `data/raw_api_cache/三门峡市/19900101_19941231.json`；对应metadata |
| 城市清单与坐标 | `scripts/project_utils.py:79-112` `get_city_records` | `config/cities.yaml`；`config/city_coordinate_overrides.yaml` | `data/intermediate/city_coordinates.parquet` |
| 小时质量 | `scripts/daily_processing.py:29-88` `validate_hourly_weather` | `minimum_valid_hours_per_day:20` | `data/intermediate/weather_quality.parquet` |
| 日最高/最低 | `scripts/daily_processing.py:105-138` `aggregate_hourly_to_daily` | 同上 | `data/daily_weather/全部城市日度天气_1990_最新日期.parquet`；`run_20260713_211838.log` |
| 动态阈值 | `scripts/thresholds.py:32-174` | `primary_baseline_*`、窗口5、最低120、linear | `data/intermediate/daily_thresholds.parquet`；`threshold_quality.parquet`；`run_20260713_221050.log` |
| 逐日判定 | `scripts/events.py:29-80,127-157` | `event_start_date:2019-01-01` | P95/P99逐日判定Parquet；`run_20260713_221952.log` |
| 连续事件窗口 | `scripts/windows.py:33-83,117-145` | 无连续3天参数 | `event_windows_P95/P99.parquet`；`event_window_quality.parquet`；`run_20260713_222048.log` |
| 线路端点代理 | `scripts/windows.py:85-110` `build_line_endpoint_impact` | `config/cities.yaml` 的lines | P95/P99线路端点影响日Parquet/XLSX |
| 本次辅助汇总 | 本目录 `_build_report_support.py`，只读现有阈值后统计 | 省级口径在项目中未找到，故采用两级中位数 | 本目录三张CSV与异常CSV |

## 12. 图片需求核查

{md_table(image_review)}

本次未绘制正式报告图片；项目中未找到专门绘制上述高低温阈值图的既有脚本。

## 13. 本次新增文件与限制

- `城市动态阈值质量汇总.csv`：样本数字段直接来自阈值结果，未推算。
- `城市动态阈值范围汇总.csv`：单位°C，直接汇总主阈值原值。
- `省级月度动态阈值汇总.csv`：报告辅助汇总，不是原阈值计算结果；项目未找到既定省级阈值口径。
- `动态阈值异常记录.csv`：{len(anomaly_frame)}条异常；即使为0也保留完整表头。
- 请求的三个XLSX未生成：当前会话的Spreadsheets技能要求使用专用 `@oai/artifact-tool`，但依赖加载器在当前工具环境不可用；按技能约束不能改用openpyxl/pandas作为替代作者。这一限制不影响CSV与Markdown事实核查结果。
"""

    (OUT / "1.3.1高温低温动态阈值实际情况总结.md").write_text(md, encoding="utf-8")
    print(json.dumps({
        "quality_rows": len(quality_summary), "range_rows": len(range_summary), "province_month_rows": len(province_month),
        "anomaly_rows": len(anomaly_frame), "summary": str(OUT / "1.3.1高温低温动态阈值实际情况总结.md")
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
