from thresholds import (
    build_all_thresholds,
    build_calendar_day_index,
    calculate_daily_percentile_thresholds,
    get_five_day_circular_window,
    interpolate_feb29_thresholds,
)


def main() -> None:
    build_all_thresholds()


if __name__ == "__main__":
    main()

