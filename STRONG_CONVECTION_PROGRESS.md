# 强对流 ERA5 下载进度交接

本仓库仅携带 `data/strong_convection/` 下已经通过缓存验证的强对流数据，以及复现相同任务所需的 `data/intermediate/city_coordinates.parquet`。原高温、低温天气缓存、阈值、事件和结果均未纳入 Git。

## 当前进度快照

- 正式计划：1299 个初始原子任务。
- 已完成：219 个。
- 待执行：1079 个。
- 失败记录：1 个；它是用户中断造成的 `KeyboardInterrupt`，不是数据不存在。
- 已下载的强对流目录约 389 MB；原始 NetCDF 使用 Git LFS 管理。
- 已完成真实武汉 probe，并保留 `probe_passed.json`。

该数字是提交时的快照。实际状态以以下命令生成的报告为准：

```powershell
python scripts/strong_convection_pipeline.py --status
```

## 克隆后继续下载

先安装 Git LFS 并取得大文件：

```powershell
git lfs install
git lfs pull
```

安装 Python 依赖，并按 `STRONG_CONVECTION_README.md` 配置个人 `.cdsapirc`。CDS token 不在仓库中，每位使用者必须使用自己的账号并接受 ERA5 数据许可。

```powershell
pip install -r requirements.txt
python scripts/strong_convection_pipeline.py --check-access
python scripts/strong_convection_pipeline.py --status
```

先补下失败任务，再继续正式下载：

```powershell
python scripts/strong_convection_pipeline.py --retry-failed
python scripts/strong_convection_pipeline.py --download --baseline-only --resume
python scripts/strong_convection_pipeline.py --download --research-only --resume
```

下载完成后依次执行：

```powershell
python scripts/strong_convection_pipeline.py --build-daily
python scripts/strong_convection_pipeline.py --build-thresholds
python scripts/strong_convection_pipeline.py --detect-events
python scripts/strong_convection_pipeline.py --build-summary
python scripts/strong_convection_pipeline.py --match-channels
```

不要删除 `.nc` 对应的 `.ok.json`；断点续传只有在正式缓存、验证记录、缓存键和文件内容全部匹配时才会跳过任务。
