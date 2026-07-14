from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from daily_processing import build_all_daily_weather
from events import identify_all_extremes
from geocoding import run_geocoding
from project_utils import DATA_DIR, OUTPUT_DIR, ensure_directories, load_config, output_path, read_json, setup_logging
from reporting import ensure_news_template, export_all_monthly_results
from thresholds import build_all_thresholds
from weather_io import download_all_weather
from windows import build_all_event_windows


def _print_final_summary(failures: int) -> None:
    cfg = load_config()
    state_path = DATA_DIR / "intermediate" / "geocoding_state.parquet"
    coords = pd.read_parquet(state_path if state_path.exists() else DATA_DIR / "intermediate" / "city_coordinates.parquet")
    daily = pd.read_parquet(DATA_DIR / "daily_weather" / "全部城市日度天气_1990_最新日期.parquet")
    latest_meta = read_json(DATA_DIR / "intermediate" / "latest_available_date.json", {})
    print("\n========== 最终运行摘要 ==========")
    print(f"成功解析的城市数量：{coords['latitude'].notna().sum()}")
    status = coords.get("匹配置信状态", pd.Series("", index=coords.index)).astype(str)
    print(f"API网络失败的城市数量：{status.str.contains('请求失败|网络失败', na=False).sum()}")
    print(f"全部别名均无结果的城市数量：{status.eq('所有查询名称均无候选结果').sum()}")
    print(f"真正需要人工确认坐标的城市数量：{status.eq('需要人工确认').sum()}")
    print("每个城市实际天气数据起止日期：")
    ranges = daily.groupby("城市")["日期"].agg(["min", "max"])
    for city, row in ranges.iterrows():
        print(f"  {city}: {pd.Timestamp(row['min']).date()} — {pd.Timestamp(row['max']).date()}")
    print(f"主阈值基准期：{cfg['primary_baseline_start']} — {cfg['primary_baseline_end']}")
    print(f"最新可用天气日期：{latest_meta.get('latest_available_date', pd.to_datetime(daily['日期']).max().date())}")
    for version in ["P95", "P99"]:
        detail = pd.read_parquet(output_path("events", f"极端天气逐日判定明细_{version}版_2019_最新日期.parquet"))
        extreme = detail[detail["是否超过阈值"]]
        counts = extreme.groupby("天气类型")["事件ID"].nunique()
        print(f"{version} 高温/低温/强对流代理事件数量：{counts.get('高温', 0)}/{counts.get('低温', 0)}/{counts.get('强对流代理', 0)}")
        windows = pd.read_parquet(DATA_DIR / "intermediate" / f"event_windows_{version}.parquet")
        print(f"{version} 事件窗口数量：{len(windows)}")
    print(f"质量检查失败项数量：{failures}")
    print(f"项目输出根目录：{OUTPUT_DIR.resolve()}")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="完整执行极端天气统计流程")
    parser.add_argument("--force", action="store_true", help="强制重新下载已完整存在的天气块")
    parser.add_argument("--start-step", type=int, choices=range(1, 8), default=1, help="从指定步骤继续执行")
    args = parser.parse_args()
    ensure_directories()
    ensure_news_template()
    logger = setup_logging()
    steps = [
        (1, "城市地理编码", lambda: run_geocoding(force=args.force)),
        (2, "历史天气下载", lambda: download_all_weather(force=args.force)),
        (3, "小时转日度", build_all_daily_weather),
        (4, "动态阈值", build_all_thresholds),
        (5, "极端日识别", identify_all_extremes),
        (6, "事件窗口合并", build_all_event_windows),
        (7, "月度、新闻与质量报告", export_all_monthly_results),
    ]
    failures = 0
    for number, name, function in steps:
        if number < args.start_step:
            continue
        logger.info("开始步骤 %d：%s", number, name)
        result = function()
        if number == 7:
            failures = result[2]
    _print_final_summary(failures)


if __name__ == "__main__":
    main()
