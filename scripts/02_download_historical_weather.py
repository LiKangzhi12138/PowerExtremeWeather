from __future__ import annotations

import argparse
from weather_io import determine_latest_available_date, download_all_weather, download_weather_chunk


def main() -> None:
    parser = argparse.ArgumentParser(description="按城市和5年块下载 ERA5-Land 历史天气")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="强制覆盖完整缓存")
    mode.add_argument("--retry-failed", action="store_true", help="只补下失败清单中涉及的5年时间块")
    args = parser.parse_args()
    download_all_weather(force=args.force, retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
