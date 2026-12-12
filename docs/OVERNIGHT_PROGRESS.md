# FaceGuard 通宵自主落地进度账本 (Overnight Progress Log)

> 启动时间：2026-12-12 00:40 (UTC+8)
> 主机：`eve` (CPU-only, `C:` 盘 17.57 GB free, `D:` 盘 108.26 GB free)
> 隔离约定：所有大体积 Conda 环境、Pip/HF/Torch 缓存、离线 `.npz` 轨迹特征与大体积 ONNX 权重均放置于 `D:\` 根目录（OneDrive 之外）。

---

## 一、四阶段总览 Checklist

- [x] **Phase 1**：`eve` 本地底座与契约冻结（`D:\conda_envs\faceguard`、`effnb4_best.pth`、`w600k_r50.onnx`、`scripts/colab_cli.sh`、`src/` 核心模块、`data_tools/splits.py`、`tests/test_phase1_foundation.py`）
- [x] **Phase 2**：Colab 单台 `L4` 一站式拉数据、训 `GenD-CLIP` 实验 1 与导出全集 `.npz` 缓存/ONNX/预设素材回传，并通过 Google Drive 分卷全量备份（`101.793 GB` / `29,122` 文件）
- [x] **Phase 3**：`eve` 本地 `TrackTempoNet` 序列消融（BiGRU / 1D-TCN / Transformer / `-q_t` / `-diff`）、Stage 4 校准与 5 组核心实验图表 & `outputs/RESULTS.md`
- [x] **Phase 4**：升级 `src/render.py`、预渲染 4 大预设案例（双阈值档位）、验证双 Tab `app/workbench.py`、全套 13 项 `pytest` 回归、编写 `docs/EXPERIMENT_AUDIT_GUIDE.md` 并推送至 GitHub `origin/main`

---

## 二、Colab 算力会话起止账单 (`yu.pan.3208@gmail.com`)

| 会话名 | GPU 规格 | 启动时间 | 结束时间 | 起始余额 (CU) | 结束余额 (CU) | 消耗 (CU) | 状态核验 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| *(预检)* | — | 2026-12-12 00:32 | 2026-12-12 00:32 | 2500.00 | 2500.00 | 0.00 | `Active assignments: 0` |
| `faceguard_a100` | `L4 (23 GB, 12 vCPU)` *(A100 503 回退)* | 2026-12-12 01:03 | 2026-12-12 14:09 | 2500.00 | **2465.96** | **34.04** | **`Active assignments: 0`, `Usage rate: 0.00/hr`** |

---

## 三、Google Drive 全量备份清单（`yu.pan.3208@gmail.com` `/MyDrive/FaceGuard_DL_Backup_20261212/`）

全部 8 卷 `.tar` 与 `BACKUP_MANIFEST.json` 均已逐卷 `drive.flush_and_unmount()` 并二次重挂载校验文件数、字节大小与 MD5/SHA-256（总计 **`29,122` 个文件 / `101.793 GB`**）：

| 卷名 | 文件数 | 体积 (GB) | MD5 |
| --- | ---: | ---: | --- |
| `outputs_and_models.tar` | 80 | 0.354 | `6712d2196cf56bfa9010741a945ee0dc` |
| `track_cache_npz.tar` | 9,356 | 1.242 | `72cee876f61ed4fae969aec0238a4d0d` |
| `spliced_videos.tar` | 182 | 0.376 | `7aa1bbddd6e7fd51f703e615a1a34b52` |
| `raw_crops_ffpp_train.tar` | 7,200 | 30.751 | `58096f683785446a2118bec783c4862c` |
| `raw_crops_ffpp_val.tar` | 1,400 | 19.309 | `9ab0081e5c1fdacb5cd1496677f1501c` |
| `raw_crops_ffpp_test.tar` | 1,680 | 24.555 | `1f810764add7ac35fe7300c9aa5717da` |
| `raw_crops_dfd.tar` | 6,862 | 15.448 | `570652ec56bd70eb9d3f1cc4c81a84e7` |
| `raw_crops_celebdf_spliced.tar` | 2,362 | 9.756 | `52cc07ac54d6815a249a9f89c673a347` |

---

## 四、阶段执行日志与关键指标

### [Phase 1] 本地底座与模块初始化（`00:40 ~ 01:01`）
- Conda 环境：`D:\conda_envs\faceguard` (Python 3.11.18 + ffmpeg 9.1.0 + PyTorch 2.15.0+cpu + ONNXRuntime 1.32.0 + Transformers 5.27.1 + Gradio 6.33.0)
- 权重校验：`effnb4_best.pth` & `w600k_r50.onnx` (174.38 MB, SHA-256 `4c06341c...`)
- 单元测试：`pytest tests/test_phase1_foundation.py -v` **6/6 PASSED**

### [Phase 2] Colab L4 云端全流程与回传（`01:03 ~ 11:34`）
- 数据集 100% 拉取验证：`FF++ c23 (5,140)`、`Google DFD c23 (3,431)`、`Celeb-DF-v2 (9.953 GB, 518 测试集)`；
- 生成局部混剪 `val (65)`、`test (115)`、Preset Case 2 (`42.12s`)；12 核 `YuNet + GPU ArcFace + Tracker` 完成全部 `9,752 / 9,752` 段视频提取；
- 实验 1 六个静态主干训练与跨库评测完结：`GenD-CLIP L/14` 跨库 `Celeb-DF-v2 (518)` AUROC 达 **`94.89%`**（Baseline 0 `B4` 为 `81.62%`）、`Google DFD Test-10` 达 **`96.45%`**、`FaceShifter` 达 **`86.24%`**；
- 82 个 `<=20 MB` 分片（`1706.62 MB`, TAR SHA-256 `1a8f981d...`）安全回传至 `D:\dl_track_cache` 与工作区，并在本地补齐 `Case 3 (FaceShifter 599_585)` 30fps 特征与热力图。

### [Phase 3] `TrackTempoNet`、Stage 4 校准与实验 1～5（`11:35 ~ 13:47`）
- 本地 `.npz` 完成 `BiGRU / 1D-TCN / Transformer / -q_t / -diff` 五组训练；
- Stage 4 校准：$T_{\text{fake}}=3.50179$, ECE `0.08527 → 0.07831`, `tau_1%=0.9167`, `tau_5%=0.5274`, `tau_id=0.3200`；
- 实验 2：`TrackTempoNet-BiGRU` 将真片频闪由 `40.44 Flips/min` 降至 **`1.48`**，`BG-FPR` 由 `13.62%` 降至 **`5.91%`**，`1D-TCN` 帧级 F1 达 `82.59%`；
- 实验 3：`dfd_test10` 四象限 Macro-F1 达 **`75.04%`**（硬规则仅 `49.97%`），`celebdf_cross_interview` 达 **`77.44%`**（Q2 告警 AUROC **`97.93%`**）；
- 生成 `outputs/RESULTS.md`、5 张 300-DPI PNG/PDF 图表与 `docs/EXPERIMENT_AUDIT_GUIDE.md`。

### [Phase 4] 预设渲染、回归测试与联调（`13:47 ~ 14:10`）
- 完成 4 大预设案例双阈值档位（`balanced_5pct` & `strict_1pct`）预渲染（`<0.5s` 秒开）：Case 1 准确消去演播室 2 名路人误报、Case 2 `42.12s` 混剪精准定位 `[8.60s, 11.08s]`（`tIoU = 0.984`）、Case 3 稳定捕获未见 `FaceShifter`、Case 4 `Celeb-DF-v2` 跨访谈准确告警并支持 20 明星 `1:N` Top-3 溯源；
- `original 599` 样例实测 FPR 从 `36.7%` 降至 **`0.0%`**，跳变 `0.00/min`；
- `pytest tests/ -v` **13/13 PASSED**；修复 Windows 本地代理环境变量导致 Gradio localhost 自检报错后，验证 `app.workbench` `HTTP 200` 正常启动；
- 完成全量 Drive 备份 (`101.793 GB` / `29,122` 文件)、本地 `.gitignore` 审计、`git push origin main` 推送，以及销毁 Colab L4 实例并最终核销账单（结束余额 **`2465.96 CU`**，全程累计消耗 **`34.04 CU`**，`Active assignments: 0`，`Usage rate: 0.00/hr`）。
