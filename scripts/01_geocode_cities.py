from __future__ import annotations

import argparse
from geocoding import geocode_city, run_geocoding, select_geocoding_candidate
from project_utils import load_coordinate_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="获取并严格核验研究城市坐标")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--retry-failed", action="store_true",
        help="重试API网络失败、全部查询名无候选及尚无人工覆盖的待确认城市",
    )
    mode.add_argument("--force", action="store_true", help="强制重新请求全部未人工覆盖的城市")
    args = parser.parse_args()
    run_geocoding(force=args.force, retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
