# CDS ERA5 强对流代理事件流程

这是原项目的独立增量流程。它只读已确认的城市坐标和城市—输电对象映射，所有新增缓存、数据、质量报告和结果都位于 `data/strong_convection/`；不会读取、修改或覆盖原 Open-Meteo 高温、低温数据、阈值、事件或匹配结果。

“强对流代理事件”依据 ERA5 降水和近地面风场识别气象暴露，不能表述为已观测雷暴、雷电、冰雹、龙卷或已确认设备故障/运行影响。

## 数据与下载

- 正式数据集固定为 Copernicus CDS `reanalysis-era5-single-levels`（ERA5 hourly single levels，约 0.25°）。不自动切换到 time-series 产品。
- 核心变量：`total_precipitation`、`10m_u_component_of_wind`、`10m_v_component_of_wind`、`instantaneous_10m_wind_gust`。仅当首选阵风字段被 CDS 明确判为不可用时，才尝试 `10m_wind_gust_since_previous_post_processing`；不会用平均风速伪造阵风。
- 原子请求为“区域框 × UTC 自然月 × 变量组”：降水、U/V 风、阵风分别请求。五年仅用于进度组织，绝不是单个 CDS 请求。
- 区域框由已确认研究城市坐标及 `regional_download.margin_deg` 自动计算。探测框由武汉坐标和 `probe.area_half_width_deg` 自动计算，CDS `area` 固定为 `[north, west, south, east]`。
- 缓存先下载到 `.part`，检查非空、变量、时间、网格和非全 NaN 后原子重命名，并写入 `.ok.json`。`--resume` 不会把仅有文件名、零字节、损坏、全 NaN 或缓存键不一致的文件当作成功。
- 遇到 `cost limits exceeded`、`reduce your selection` 等请求过大错误时，不重试原 payload；立即按变量、15 日、7 日、单日、必要时空间切片生成新的任务。网络、429、500/502/503/504 才作有限的指数退避重试。

## 探测与运行

准备 CDS 账号、接受 ERA5 许可，并在用户目录配置 `.cdsapirc`。安装依赖：

```powershell
cd D:\workspace\power_extreme_weather\PowerExtremeWeather
pip install -r requirements.txt
```

先检查环境与计划：

```powershell
python scripts/strong_convection_pipeline.py --check-access
python scripts/strong_convection_pipeline.py --plan --probe
```

`--probe` 分两阶段运行：一个单变量、单小时连通性请求；随后下载武汉本地 2020-06-01 至 2020-06-03 所需的 UTC 边界（包括前置两小时），并在北京时间裁剪。只有四项核心变量非空、三个目标日均有 24 个有效小时、没有不可解释重复且日度五项指标可生成时，才写入 `metadata/probe_passed.json`。

```powershell
python scripts/strong_convection_pipeline.py --probe
```

探测通过后，先审阅正式计划，再分阶段下载。不要在未审阅计划时运行 `--all`。

```powershell
python scripts/strong_convection_pipeline.py --plan --download
python scripts/strong_convection_pipeline.py --status
python scripts/strong_convection_pipeline.py --download --resume
python scripts/strong_convection_pipeline.py --retry-failed
python scripts/strong_convection_pipeline.py --build-daily
python scripts/strong_convection_pipeline.py --build-thresholds
python scripts/strong_convection_pipeline.py --detect-events
python scripts/strong_convection_pipeline.py --build-summary
python scripts/strong_convection_pipeline.py --match-channels
```

可以用 `--baseline-only`、`--research-only`、`--year`、`--month`、`--variable-group` 和 `--city` 缩小范围。`--force` 只删除本次选定任务对应的 `data/strong_convection` 原子缓存，绝不删除原高温、低温目录。

## 数据处理口径

- 原始时间解释为 UTC，再转换为 `Asia/Shanghai`。每日必须有 24 个唯一小时，以及降水、U、V、阵风各 24 个有效值；否则 `strong_convection_usable=False`，五项指标均为 `NaN`，不参与阈值或事件识别。
- 总降水只在单位和时间语义确认后从 m 转为 mm。若同一 `forecast_reference_time` 下有递增 `step` 的累计序列，则在组内差分；若返回连续逐小时 `valid_time` 且 `GRIB_stepType=accum`，按 ERA5 小时累计量直接使用；其他情况停止处理，不猜测或填零。
- 五项日指标为最大 1 小时降水、最大连续 3 小时降水、日累计降水、最大 10 m 风速（`sqrt(u10²+v10²)`）和最大 10 m 阵风。三小时窗口可跨本地午夜，三小时必须连续且均有效。
- 阈值基准期为 1991-01-01 至 2020-12-31。每个城市独立计算 P95/P99；默认动态窗口为目标日历日 ±15 日，样本不足 120 时扩展至 ±30 日，再扩展至相邻三个月，仍不足即为 `NaN`。分位数插值为 `linear`。
- 降水阈值样本仅使用完整且 `daily_precip_mm >= 1.0` 的湿日；风阈值使用全部完整有效日。无降水日不会被删除、填为零或混入湿日百分位。
- 短时强降水由 1 小时或 3 小时降水触发；日累计降水只作湿日和强度背景。大风代理由最大风速或阵风触发。同日两类触发为日尺度复合；任一降水峰值与任一风峰值最小间隔不超过 6 小时才是严格“降水—大风复合型”。
- 事件窗口保留单日事件；同一城市连续事件日合并，一个正常日立即中断。P99 必须是 P95 的子集。

## 输出与审计

```text
data/strong_convection/
├─ raw_era5/       原子 NetCDF 缓存、.ok.json
├─ hourly/         城市年 Parquet 与全城市小时 Parquet
├─ daily/          日度五项指标 CSV / Parquet
├─ thresholds/     1991—2020 动态阈值
├─ events/         每日判定、P95/P99 窗口、城市和省级客观汇总
├─ matching/       输电对象“气象暴露”匹配，非故障结论
├─ quality/        probe、缓存、小时/日度、阈值质量报告
├─ metadata/       下载计划、probe_passed、JSONL manifest、失败清单
└─ logs/           strong_convection_pipeline.log
```

参考资料类别及用途：CDS API 使用说明（凭据与请求）、ERA5 hourly single-levels 数据集目录（变量和网格）、CDS 请求限制/小请求建议（任务拆分）、ERA5 时间与累计变量说明（降水语义）、ERA5 变量元数据（单位与 step type）、Climdex 极端降水指标说明（1 mm 湿日口径）。访问日期和实际变量名记录在方法元数据、请求 manifest 和 `probe_passed.json` 中。
