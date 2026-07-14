from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent


def main() -> None:
    files = {}
    for path in sorted(OUT.iterdir()):
        if not path.is_file():
            continue
        files[path.name] = {"size": path.stat().st_size}
        if path.suffix == ".csv":
            frame = pd.read_csv(path, encoding="utf-8-sig")
            files[path.name].update(rows=len(frame), cols=len(frame.columns), columns=list(frame.columns), head=frame.head(2).to_dict("records"))

    quality = pd.read_csv(OUT / "城市动态阈值质量汇总.csv", encoding="utf-8-sig")
    ranges = pd.read_csv(OUT / "城市动态阈值范围汇总.csv", encoding="utf-8-sig")
    monthly = pd.read_csv(OUT / "省级月度动态阈值汇总.csv", encoding="utf-8-sig")
    summary = (OUT / "1.3.1高温低温动态阈值实际情况总结.md").read_text(encoding="utf-8")
    checks = {
        "quality_rows_20": len(quality) == 20,
        "all_days_366": quality["应有日历日数"].eq(366).all(),
        "all_valid_366": quality[["高温P95有效日数", "高温P99有效日数", "低温P5有效日数", "低温P1有效日数"]].eq(366).all().all(),
        "no_missing": quality["缺失日数"].eq(0).all(),
        "samples_150": quality[["最小样本数", "最大样本数", "平均样本数"]].eq(150).all().all(),
        "range_minmax_order": (
            ranges["高温P95最小值"].le(ranges["高温P95最大值"]).all()
            and ranges["高温P99最小值"].le(ranges["高温P99最大值"]).all()
            and ranges["低温P5最小值"].le(ranges["低温P5最大值"]).all()
            and ranges["低温P1最小值"].le(ranges["低温P1最大值"]).all()
        ),
        "province_month_48": len(monthly) == 48,
        "province_counts": monthly.groupby("省份")["城市数量"].unique().apply(list).to_dict(),
        "one_method": monthly["汇总方法"].nunique() == 1,
        "aux_label": monthly["汇总性质"].nunique() == 1 and monthly["汇总性质"].iloc[0] == "报告辅助汇总，不是原阈值计算结果",
        "summary_sections_1_to_13": all(f"## {index}." in summary for index in range(1, 14)),
    }
    print(json.dumps({"files": files, "checks": checks}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
