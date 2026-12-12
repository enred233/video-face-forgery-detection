# 面向肖像维权的 AI 视频鉴别与换脸定位系统 — 方法设计与实验结果审核总览（V2 Complete Audit Guide）

本文档面向课程验收与代码/实验严谨性审核，完整汇总 **双分支级联系统（`DefakerOne2` 全生成 AIGC 路由 + `FaceGuard` 实拍局部换脸时序定位）** 的研究问题、六套零泄露数据集协议、端云双档（`Edge ViT-B/16 INT8` + `Cloud ViT-L/14`）模型设定、三项统计细节修复记录，以及 **实验 1～7 全部定量指标（含 1000× Video-level Bootstrap 95% 置信区间）**。

---

## 一、统一研究问题、双分支级联逻辑与五态业务矩阵

### 1.1 统一研究问题
> 给定受保护人物的 1～3 张真实参考照与待筛查视频库，如何通过 **Step 1 目标人脸快速召回（`YuNet + ArcFace`）**、**Branch A 全生成 AIGC 视频路由（`DefakerOne2 · Qwen3.5-2B`）** 与 **Branch B 实拍人脸轨迹鉴伪及可疑时段定位（`GenD-CLIP + TrackTempoNet`）** 的双分支级联架构，同时捕获「全生成 AIGC 肖像盗用」与「实拍局部换脸/表情篡改」，抑制真片频闪与多人背景路人误报，并定位可疑时间段 `[t_start, t_end]`？

### 1.2 双分支级联与双模式兼容
- **双分支串行门控（`src/cascade/unified_pipeline.py`）**：
  1. `Step 1` 快速扫帧过滤无目标人脸视频；
  2. `Step 2 (Branch A · 姜承昊)`：`DefakerOne2 preview (Qwen3.5-2B)` 整帧 `2 FPS` 均匀抽样 + `8s/2s` 滑窗评分识别全生成 AIGC 视频并直接告警（`AIGC_SYNTHETIC_ALERT`）；
  3. `Step 3 (Branch B · 潘羽)`：实拍候选视频进入 `GenD-CLIP + TrackTempoNet` 做逐轨迹五态裁决与 `[t_start, t_end]` 迟滞区间解码（`REAL_SHOOT_FACE_SWAP_ALERT`）。
- **50% Reference Dropout 双模式统一**：`TrackTempoNet` 训练期对 `[s_id_mean, s_id_max, has_ref]` 施加 `p = 0.50` 随机置零，同一权重既支持**上传参考照的定向五态维权**，也支持**无参考照的全员通用多脸鉴伪**（`Cloud L/14` 在 `DFD Test-10` 通用模式 AUROC = **`97.87%`**，`Celeb-DF-v2` 通用模式 AUROC = **`95.80%`**）。

---

## 二、全链路模型规模、超参数与校准参数总表

| 模块层级 | 模型 / 变体 | 总参数 / 非零参数 | 可训参数 (占比) | 权重体积 | 关键训练 / 推理与校准设定 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Step 1 感知 | `YuNet + ArcFace (w600k_r50)` | 冻结推理引擎 | `0 (0.00%)` | `0.23 + 166 MB` | 5 点相似变换双路对齐：`112×112` 身份 + `224×224` (`1.3×`) 鉴伪 |
| Branch A 路由 | `DefakerOne2 preview (Qwen3.5-2B)` | `~2.0 B` (BF16 SDPA) | 冻结路由 | `~4.1 GB` *(外置)* | `2 FPS` 均匀抽样 (`4–32` 帧) + `8s/2s` 滑窗；同域受控 `5% FPR` 标定 $\tau_A = 0.9964$ |
| Branch B 端侧主干 | `GenD-CLIP ViT-B/16 (+Sym-Deg)` | `85,803,269` | **`43,781 (0.0510%)`** | Delta `190 KB` / **INT8 `84.7 MB`** | 仅 `FF++ 720` 源 ID 训练；同源配对 + 对称降质增强 |
| Branch B 云端主干 | `GenD-CLIP ViT-L/14 (+Sym-Deg)` | `303,184,901` | **`107,525 (0.0355%)`** | Delta **`454 KB`** | 仅 `FF++` 训练 + `DFD` 跨库监控早停；`Celeb-DF` **`94.89%`** |
| Stage 3 端侧时序 | `TrackTempoNet-BiGRU (B/16, h=64)` | `225,990` | `100%` 时序头 | `895.5 KB` | `z_dim=768`, `50% Ref-Drop`；$T_{\text{fake}}=3.5018, \tau_{5\%}=0.5274, \tau_{\text{id}}=0.3200$ |
| Stage 3 剪枝档位 | `BiGRU 50% L1 / h=32 / h=16` | `114,082 / 74,470 / 25,574` | 非结构化 / 通道剪枝 | `492.5 / 303.7 / 112.7 KB` | `eve` CPU 96 帧序列延迟 `32.4–40.4 ms` |
| Stage 3 云端时序 | **`TrackTempoNet-L/14 (h=64)`** | `242,374` | `100%` 时序头 | **`949.5 KB`** | `z_dim=1024`（`9,355` 段轨迹训练）；$T_{\text{fake}}=2.2636, \tau_{5\%}=0.6828$ |

---

## 三、实验 1～7 核心定量结果与三项统计修复记录

### 3.1 实验 1：静态鉴伪主干跨库泛化（视频级 AUROC %，1000× Bootstrap 95% CI）
- `Baseline 0 (B4)`：FF++ `98.40%` | FaceShifter `63.76%` | DFD Test-10 `86.79%` | Celeb-DF-v2 `81.62%`
- **`GenD-CLIP B/16 (+Sym-Deg, 端侧)`**：FF++ `97.05%` | FaceShifter `78.38%` | DFD Test-10 **`94.54%`** | Celeb-DF-v2 **`86.90%`**
- **`GenD-CLIP L/14 (+Sym-Deg, 云端)`**：FF++ **`98.43%`** | FaceShifter **`86.24%`** (`+22.48%`) | DFD Test-10 **`96.45%`** | Celeb-DF-v2 **`94.89%`** (`+13.27%`)

### 3.2 实验 2：时序定位与频闪/路人抑制（【统计修复 1】全变体独立验证集 Temperature Scaling + 5% FPR 公平标定）
- 单帧无平滑：`AP@0.75 = 52.82%`, `Flips/min = 40.44`, `BG-FPR = 13.62%`
- `TrackTempoNet-BiGRU (Edge B/16)`（$T=3.50, \tau_{5\%}=0.527$）：`AP@0.75 = 60.88%`, `Frame F1 = 80.00%`, **`Flips/min = 1.48`**（较 `1D-TCN` `3.51` 与 `Transformer` `7.55` 最稳）, `BG-FPR = 5.91%`；去 `q_t` / 去帧间差分后 `AP@0.75` 分别掉至 `55.81% / 55.71%`。
- **`TrackTempoNet-L/14 (Cloud 高精)`**（$T=2.26, \tau_{5\%}=0.683$）：**`AP@0.50 = 79.02%`**, **`AP@0.75 = 73.33%`** (`+12.45%`), **`Frame F1 = 85.25%`**, `Flips/min = 2.37`, **`BG-FPR = 0.79%`**！

### 3.3 实验 3：定向肖像维权四象限评估（【统计修复 2】`np.interp` 上包络 ROC 线性插值 + $\tau_{\text{id}}$ 敏感性扫描）
- 修复后所有方法的所有点估计 100% 严格位于 1000× Bootstrap 95% CI 内部；
- `dfd_test10 (866 对)`：硬规则 `49.97%` → `Edge B/16` **`75.04% [71.43, 78.27]`** → **`Cloud L/14` `80.86% [77.99, 83.45]`**（Q2 AUROC **`88.31%`**）；
- `celebdf_cross_interview (966 对)`：硬规则 `45.86%` → `Edge B/16` **`77.44% [74.71, 80.03]`** → **`Cloud L/14` `80.32% [77.47, 82.89]`**（`TPR@5%FPR = 90.00%`）；调节 $\tau_{\text{id}}$ 至 `0.50–0.60` 可进一步收紧 `Q4→Q2` 误归因率。

### 3.4 实验 4：统计校准与双场景拆分 Risk-Coverage（【统计修复 3】解耦同域低清拒判与高清未见算法偏移）
- **① 同域 + 多人低清场景 (`FF++ 4 方法 + original + 背景路人`)**：AURC = `0.1073`，`<48px` + 画质门控 $g_t$ + 选择性置信度拒判将选择性错误率从 `10.70%` 显著压低至 **`8.19%`**（`-2.51` 个百分点，保留覆盖率 `53.54%`）；
- **② 高清未见高保真算法 (`FaceShifter + original`)**：升级至 **`Cloud L/14`** 将同口径帧级风险从 `36.04%` 压降至 **`27.84%`**（视频级 `FaceShifter` 误判率从 `57.86%` 骤降至 **`36.43%`**）。

### 3.5 实验 5：误差归因与端云双档 (`Edge B/16` vs `Cloud L/14`) 全类别对比
- `1,358` 条测试主轨迹：`Cloud L/14` 在 `Deepfakes (0.71%)`、`FaceSwap (2.14%)`、`Face2Face (3.57%)` 上接近饱和，将 `NeuralTextures` 误判率从 `21.43%` 压半至 **`10.00%`**，`FaceShifter` 误判率从 `57.86%` 降至 **`36.43%`**，`Celeb-DF-v2` 实片/假片误判率从 `15.73% / 27.06%` 降至 **`6.74% / 17.06%`**（轨迹 AUROC **`95.25%`**）。

### 3.6 实验 6：双分支级联互补性实证（`eval/run_exp6_cascade.py`）
- 组员 `DefakerOne2` 基准核验：`GenBuster-200K-mini` **`100%` (AUROC `1.0000`)**、`ViF-CoT` AUROC **`0.8916`**、`FilmBench 100` 32 帧滑窗复检 **`77.0% → 97.0%`**，B 站 AI MV `0.9859 / 0.8808` vs 黄仁勋实拍 `0.0110`。
- `315` 段完整 `.mp4` 多威胁同源面板（同等 `5% Real-FPR` 标定）：
  - 单用 `DefakerOne2 (5% FPR)`：局部混剪召回仅 **`34.78%`**，综合 `F1 = 76.61%`, `AUROC = 91.67%`（若用原始 `0.50` 则压缩实拍误报高达 `30.00%`）；
  - 单用 `FaceGuard (Edge B/16 / Cloud L/14)`：局部混剪召回 **`79.13% / 92.17%`**，但全生成 `FilmBench 40` 召回仅 `32.50% / 22.50%`；
  - **双分支级联 (`DefakerOne2 + Cloud L/14`)**：局部混剪 **`94.78%`**、`DF/FS` **`100.00%`**、`FaceShifter` **`100.00%`**、全生成 AIGC **`67.50%`**（`Edge B/16` 级联 `77.50%`、高敏档 **`95.00%`**），综合 F1 达 **`95.70%`**、统一风险 AUROC 达 **`96.92% [94.83, 98.54]`**！

### 3.7 实验 7：端侧 ONNX INT8 动态量化与时序网络剪枝帕累托（`eval/run_exp7_efficiency_pruning.py`）
- `GenD-CLIP ViT-B/16` ONNX INT8 动态量化：`327.53 MB → 84.70 MB` (**`3.87×` 压缩**)，`eve` CPU 单帧延迟 `306.48 ms (PyTorch) → 226.34 ms (ONNX FP32) → 195.30 ms (ONNX INT8, 1.57× 提速)`，批处理 `6.07 FPS`，帧级 `AUROC 99.02% → 98.37%` (`Δ = -0.64%`)，视频级 `AUROC = 100.00%`。
- `TrackTempoNet-BiGRU` 剪枝：`h=64 + 50% L1`（`492.5 KB`, `AP@0.75 = 63.48%`, `Celeb-DF Macro-F1 = 79.64%`）、`h=32`（`303.7 KB`, `33.81 ms`, `AP@0.75 = 60.57%`）、`h=16`（`112.7 KB`, `32.43 ms`）。

---

## 四、复现与核查指令索引

| 审核项目 | 执行命令 / 文件路径 |
| :--- | :--- |
| 全量结果汇总与 7 张 300-DPI 科研图 | [outputs/RESULTS.md](outputs/RESULTS.md), `outputs/figures/fig{1..7}_*.{png,pdf}` |
| 实验 6 双分支级联评测重跑 | `D:\conda_envs\faceguard\python.exe -m eval.run_exp6_cascade` |
| 实验 7 端侧量化与剪枝评测 | `D:\conda_envs\faceguard\python.exe -m eval.run_exp7_efficiency_pruning` |
| 三 Tab 交互工作台启动 | `D:\conda_envs\faceguard\python.exe -m app.workbench` |
| 课堂答辩矢量 PDF + 可编辑 PPTX + 讲稿渲染 | `D:\conda_envs\faceguard\python.exe -m slides.final_defense.build_defense_html` → `render_deck.py` → `export_pptx.py` → `build_speaking_script.py` |
| 全量自动化回归测试（24 项契约） | `D:\conda_envs\faceguard\python.exe -m pytest tests/ --basetemp=D:\dl_track_cache\pytest_tmp -v` |
