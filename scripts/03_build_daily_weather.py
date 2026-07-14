from daily_processing import (
    aggregate_hourly_to_daily,
    build_all_daily_weather,
    calculate_rolling_3h_precipitation,
    validate_hourly_weather,
)


def main() -> None:
    build_all_daily_weather()


if __name__ == "__main__":
    main()

