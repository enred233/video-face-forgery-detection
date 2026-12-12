# Video Face Forgery Detection (FaceGuard)

面向**特定人物肖像侵权检测与可疑时段定位**的视频伪造鉴伪系统（基于 50% `Reference Dropout` 策略，同时无缝兼容**无参考照的全员通用多脸鉴伪**与 **1:N 换脸身份溯源**）。

> 核心方法与实验详细审核入口：**[实验方法与结果审核总览 (docs/EXPERIMENT_AUDIT_GUIDE.md)](docs/EXPERIMENT_AUDIT_GUIDE.md)** ｜ **[5 组实验完整汇总报告 (outputs/RESULTS.md)](outputs/RESULTS.md)** ｜ **[通宵运行与计费账本 (docs/OVERNIGHT_PROGRESS.md)](docs/OVERNIGHT_PROGRESS.md)**

---

## 系统四阶段架构

1. **Stage 1 多目标人脸感知与追踪 (`src/perception/`)**：封装 `YuNet` 人脸检测，采用 5 点无反射相似变换同步对齐 `112×112`（身份）与 `224×224 1.3×` 外扩（鉴伪）双尺度裁剪图，提取 6 维几何画质向量 $q_t$，并结合 `IoU + ArcFace` 外观余弦进行匈牙利跨帧轨迹追踪。
2. **Stage 2A 静态鉴伪主干 (`src/models/gend_clip.py`, `train/cloud_train_gend.py`)**：参照 WACV 2026 `GenD` 范式，冻结 >99.9% CLIP 参数，仅解冻全部 `LayerNorm` 仿射参数与分类头（可训比例仅 `0.0355%~0.0510%`），配合同源配对采样、超球面度量损失、对称降质增强与 `Google DFD` 跨库监控早停；推理时导出 `ViT-B/16` ONNX 加速并支持梯度注意力空间热力图。
3. **Stage 2B & Stage 3 身份比对与画质门控时序融合 (`src/models/track_tempo.py`, `train/train_track_tempo.py`)**：结合 `ArcFace` 身份相似度与 `6` 维 $q_t$ 门控序列特征，对比 `BiGRU / 1D-TCN / Transformer` 与特征消融；引入 `50% Reference Dropout` 实现“定向肖像维权 / 通用全员鉴伪”双模式切换。
4. **Stage 4 统计校准与五态裁决 (`src/calibration/`)**：验证集 Temperature Scaling 校准（$T_{\text{fake}}=3.5018$）、Neyman-Pearson `1%/5% FPR` 受控阈值、`min_side < 48 px` 低清免强判拒判与双阈值迟滞时段解码，输出以人脸轨迹为单元的五态裁决及干净视频渲染。

---

## 核心实验结果亮点（详见 [outputs/RESULTS.md](outputs/RESULTS.md)）

- **跨库泛化（实验 1，1000× Bootstrap）**：仅在 `FF++ train` 训练，`GenD-CLIP L/14` 在未见零样本库 `Celeb-DF-v2 (518)` AUROC 达 **`94.89%`**（Baseline 0 `B4` 为 `81.62%`）、`Google DFD Test-10` 达 **`96.45%`**、未见算法 `FaceShifter` 达 **`86.24%`**（较 `B4` `63.76%` 提升 `+22.48%`）；端侧部署版 `GenD-CLIP B/16` 在 `Celeb-DF-v2` 达 **`86.90%`**。
- **痛点抑制与混剪时段定位（实验 2）**：`TrackTempoNet-BiGRU` 将单帧真片频闪从 `40.44 Flips/min` 降至 **`1.48`**（`original 599` 样例实测 FPR `36.7% → 0.0%`、跳变 `0.0/min`），多人背景路人误报 `BG-FPR` 从 `13.62%` 降至 **`5.91%`**；Preset Case 2 `42.12s` 局部混剪实现 `tIoU = 0.984`。
- **定向肖像维权四象限（实验 3）**：相比硬规则 `Cos>0.6 & P>0.5` 拼接，`TrackTempoNet` 有监督融合在 `DFD Test-10` 上将四象限 `Macro-F1` 从 `49.97%` 提升至 **`75.04%`**；在 `Celeb-DF-v2` 跨访谈集上从 `45.86%` 提升至 **`77.44%`**（Q2 告警 AUROC **`97.93%`**）。

---

## 本地快速启动（使用 `D:\conda_envs\faceguard`）

```powershell
# 1. 拉取 Baseline 0 对比权重与检查本地缓存（大体积外置缓存位于 D:\dl_track_cache）
D:\conda_envs\faceguard\python.exe scripts\fetch_b4_weights.py

# 2. 启动清爽版双 Tab Gradio 工作台（Tab 1 肖像维权与通用鉴伪 / Tab 2 1:N 换脸溯源）
D:\conda_envs\faceguard\python.exe -m app.workbench

# 3. 批量评测本地自定义域外视频目录（OOD CLI 接口）
D:\conda_envs\faceguard\python.exe -m eval.eval_custom_ood --videos-dir path\to\videos --refs-dir path\to\refs

# 4. 运行全部 Phase 1 + Phase 4 单元测试与端到端回归
D:\conda_envs\faceguard\python.exe -m pytest tests\ --basetemp=D:\tmp\pytest_tmp -v
```

---

## 仓库目录总览（保留原 Baseline 0 全套目录与产物）

| 目录 | 内容 |
| --- | --- |
| [src/](src/) | FaceGuard 四阶段核心引擎（感知追踪、`GenD-CLIP`、`TrackTempoNet`、校准裁决、渲染与推理管线） |
| [train/](train/) | Colab GPU 静态主干训练与流水线（`cloud_*.py`）及本地 `TrackTempoNet` 训练（`train_track_tempo.py`） |
| [eval/](eval/) | Stage 4 校准、实验 1～5 评测与 300-DPI 科研图表生成、域外 OOD 评测接口 (`eval_custom_ood.py`) |
| [app/](app/) | 清爽版双 Tab Gradio 可交互工作台 (`app/workbench.py`) |
| [data_tools/](data_tools/) | 零泄露数据集切分与身份映射 (`splits.py`)、预设案例渲染 (`render_presets.py`)、Colab 调度工具 |
| [tests/](tests/) | Phase 1 基础模块单测与 Phase 4 端到端回归测试 |
| [gallery/](gallery/) | Tab 2 `1:N` 换脸溯源底库（20 位明星参考照仅存本地，由 `.gitignore` 排除） |
| [models/gend_clip/](models/gend_clip/) & [models/track_tempo/](models/track_tempo/) & [models/calibration/](models/calibration/) | 参数高效微调增量权重（`<1.5 MB`）与校准阈值配置 |
| [outputs/RESULTS.md](outputs/RESULTS.md) & [outputs/figures/](outputs/figures/) | 实验 1～5 汇总指标 JSON、300-DPI PNG/PDF 科研图表（预设视频产物仅存本地） |
| [data/FaceForensics++-sample/](data/FaceForensics++-sample/) | FaceForensics++ 样例文件清单（视频、掩码及预览图仅在本地） |
| [data/OpenForensics/](data/OpenForensics/) | OpenForensics 验证集标注、文件清单、下载脚本和日志 |
| [docs/](docs/) | 课程要求、参考论文、[实验方法与结果审核总览](docs/EXPERIMENT_AUDIT_GUIDE.md)与[进度账本](docs/OVERNIGHT_PROGRESS.md) |
| [models/yunet/](models/yunet/) | YuNet 人脸检测权重、模型说明和许可证 |
| [models/deepfakebench_b4/](models/deepfakebench_b4/) | EfficientNet-B4 权重的来源和校验值（权重文件仅在本地） |
| [outputs/yunet_ffpp_sample/](outputs/yunet_ffpp_sample/) | Baseline 0 人脸检测框、关键点和评估记录（原样保留） |
| [outputs/yunet_b4_ffpp/](outputs/yunet_b4_ffpp/) | Baseline 0 逐脸伪造分数、逐片记录和汇总统计（原样保留） |
| [scripts/](scripts/) | Baseline 0 原始脚本（原样保留）+ `colab_cli.sh`（严格隔离至 `yupan3208`） |
