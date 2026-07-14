from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

OUTPUT_SUBDIRS = {
    "coordinates": "01_城市经纬度",
    "weather": "02_城市天气数据表",
    "thresholds": "03_天气阈值",
    "events": "04_极端天气事件窗口",
    "monthly": "05_极端天气年月汇总",
    "news": "06_新闻典型事件匹配",
    "quality": "07_质量检查",
    "logs": "logs",
}

PROVINCE_ALIASES = {
    "河南": "河南省", "河南省": "河南省", "Henan": "河南省",
    "湖南": "湖南省", "湖南省": "湖南省", "Hunan": "湖南省",
    "湖北": "湖北省", "湖北省": "湖北省", "Hubei": "湖北省",
    "江西": "江西省", "江西省": "江西省", "Jiangxi": "江西省",
}


def ensure_directories() -> None:
    paths = [
        DATA_DIR / "raw_api_cache",
        DATA_DIR / "hourly_parquet",
        DATA_DIR / "daily_weather",
        DATA_DIR / "intermediate",
        *(OUTPUT_DIR / name for name in OUTPUT_SUBDIRS.values()),
    ]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config() -> dict[str, Any]:
    cfg = load_yaml(CONFIG_DIR / "weather_config.yaml")
    cities_cfg = load_yaml(CONFIG_DIR / "cities.yaml")
    cfg["cities_config"] = cities_cfg
    return cfg


def load_coordinate_overrides() -> dict[str, dict[str, Any]]:
    overrides = load_yaml(CONFIG_DIR / "city_coordinate_overrides.yaml")
    required = {"latitude", "longitude"}
    for city, item in overrides.items():
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"{city} 的人工坐标覆盖必须包含 latitude 和 longitude")
        lat, lon = float(item["latitude"]), float(item["longitude"])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"{city} 的人工坐标超出合法范围")
    return overrides


def get_city_records(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    cc = cfg["cities_config"]
    receiving = set(cc.get("receiving_cities", []))
    lines = cc.get("lines", [])
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for province, cities in cc["provinces"].items():
        for city in cities:
            if city in seen:
                raise ValueError(f"cities.yaml 出现重复城市：{city}")
            seen.add(city)
            memberships = []
            associations = []
            if city in receiving:
                memberships.append("跨区通道受端城市")
                associations.append("跨区通道受端城市")
            for line in lines:
                if line["start"] == city:
                    memberships.append("跨省线路起点")
                    associations.append(line["name"])
                if line["end"] == city:
                    memberships.append("跨省线路终点")
                    associations.append(line["name"])
            records.append({
                "城市标准名称": city,
                "省份": province,
                "别名": cc.get("aliases", {}).get(city, []),
                "地点类型": "；".join(dict.fromkeys(memberships)),
                "关联通道或线路": "；".join(dict.fromkeys(associations)),
            })
    return records


def build_place_mapping(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    cc = cfg["cities_config"]
    province_map = {
        city: province for province, cities in cc["provinces"].items() for city in cities
    }
    rows: list[dict[str, str]] = []
    for city in cc.get("receiving_cities", []):
        rows.append({"城市": city, "省份": province_map[city], "地点类型": "跨区通道受端城市", "关联通道或线路": "跨区通道受端城市"})
    for line in cc.get("lines", []):
        rows.append({"城市": line["start"], "省份": province_map[line["start"]], "地点类型": "跨省线路起点", "关联通道或线路": line["name"]})
        rows.append({"城市": line["end"], "省份": province_map[line["end"]], "地点类型": "跨省线路终点", "关联通道或线路": line["name"]})
    return pd.DataFrame(rows).drop_duplicates().sort_values(["省份", "城市", "地点类型", "关联通道或线路"])


def setup_logging(name: str = "power_extreme_weather") -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(
        OUTPUT_DIR / OUTPUT_SUBDIRS["logs"] / f"run_{datetime.now():%Y%m%d_%H%M%S}.log",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def normalize_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return re.sub(r"[\s·・\-—_]+", "", str(value)).casefold()


def normalize_province(value: Any) -> str:
    text = str(value or "").strip()
    return PROVINCE_ALIASES.get(text, text)


def city_slug(city: str) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", city).strip("_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if pd.isna(value):
        return None
    raise TypeError(type(value).__name__)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=json_default)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def append_records(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    combined.to_parquet(path, index=False)


def excel_safe_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime().replace(tzinfo=None)
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.replace(tzinfo=None)
    return value


def export_excel(path: Path, sheets: dict[str, pd.DataFrame], freeze_header: bool = True) -> None:
    """Export flat, machine-readable sheets with consistent scientific-table formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl", datetime_format="yyyy-mm-dd", date_format="yyyy-mm-dd") as writer:
        for raw_name, frame in sheets.items():
            name = str(raw_name)[:31]
            out = frame.copy()
            for col in out.select_dtypes(include=["datetimetz"]).columns:
                out[col] = out[col].dt.tz_localize(None)
            out.to_excel(writer, sheet_name=name, index=False)
    wb = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        if freeze_header:
            ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for column_cells in ws.columns:
            values = [str(c.value) if c.value is not None else "" for c in list(column_cells)[:500]]
            width = min(max(max((len(v) for v in values), default=8) + 2, 10), 38)
            ws.column_dimensions[column_cells[0].column_letter].width = width
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, (datetime, date)):
                    cell.number_format = "yyyy-mm-dd"
    wb.save(path)


def require_file(path: Path, instruction: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path.relative_to(ROOT)}；请先执行 {instruction}")


def latest_available_date_from_metadata() -> pd.Timestamp | None:
    meta = read_json(DATA_DIR / "intermediate" / "latest_available_date.json", {})
    value = meta.get("latest_available_date")
    return pd.Timestamp(value) if value else None


def output_path(kind: str, filename: str) -> Path:
    return OUTPUT_DIR / OUTPUT_SUBDIRS[kind] / filename

