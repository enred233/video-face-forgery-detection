# 面向肖像维权的 AI 视频鉴别与换脸定位系统（FaceGuard + DefakerOne2 双分支级联 V2）

> **给评委与组员的阅读入口**：本仓库将 `FaceGuard`（实拍局部换脸鉴伪、跨帧轨迹时序定位与特定人物肖像维权）与组员姜承昊的 `ai-video-detection-lab`（`DefakerOne2` 全生成 AIGC 视频路由 + 滑窗复检）深度融合为统一肖像维权筛查系统，完整保留 `Baseline 0` 对照，并交付 **7 组可复现实验报告、端云双档 (`Edge B/16 INT8` + `Cloud L/14`) 模型权重及 3-Tab 交互工作台**。

---

## 零、主线 Storyline 导读（供组员理解项目逻辑与制作汇报 PPT）

> **汇报切忌罗列所有测试变体与消融细节**。推荐按下面 4 段主线逻辑只讲透**最终选定的正式模型**，辅助实验一两页带过即可：
> 1. **痛点驱动（为什么要把两个人的系统级联？）**：视频肖像侵权分为两类互补威胁——**全画面 AI 生成**（无局部贴脸缝，盯脸框容易漏检）和**实拍视频局部换脸**（大片真实背景稀释全局分数、多人同框干扰、真假仅占几秒）；单用任何一侧都会丢掉另一半。
> 2. **正式方案主线（三步级联，一步一责）**：
>    - **Step 1 目标人脸召回**（`YuNet + ArcFace`）：用 1～3 张参考照快速滤除无关视频；
>    - **Step 2 Branch A · 姜承昊 `DefakerOne2`（`Qwen3.5-2B`）**：整帧 `2 FPS` + `8s/2s` 滑窗评分，抓出全生成 AIGC 视频并直接告警拦截；
>    - **Step 3 Branch B · 潘羽 `FaceGuard` 四阶实拍法医**（仅接手实拍底片）：多脸轨迹追踪解耦路人 → `GenD-CLIP` 仅微调 `<0.05% LayerNorm` 防跨库过拟合 → 自研 `TrackTempoNet (BiGRU + 6D 画质门控 + 50% 参考照丢弃)` 抑频闪与低清抖动 → 温度缩放 + `Neyman-Pearson` 固定误报控制 + 双阈值迟滞解码精确框出 `[t_start, t_end]`。
> 3. **主次分明的实验呈现建议**：
>    - **核心主线重点讲**：**实验 6**（319 段同源视频直接证明双分支 `1+1>2`，综合 F1 `95.70%` / AUROC `96.92%`，`fig6`）、**实验 2 & 3**（`TrackTempoNet` 时序定位、频闪降 `96.3%`、路人误报压至 `0.79%` 与定向维权四象限，`fig2 / fig3`）、**实验 1 主结果**（零样本跨库 `Celeb-DF-v2` `94.89%`，`fig1`）；
>    - **一笔带过做佐证**：`models/ablations/` 里的架构消融与剪枝（证明为什么最终选择 `LN-Tuning` 与 `BiGRU+画质门控`，对应 `fig7` `INT8` 端侧压缩至 `84.7 MB`）。

---

## 一、统一研究问题与双分支级联架构（对标 `docs/老师要求.md`）

### 一句话研究问题
> 给定受保护人物的 1～3 张真实参考照与待筛查视频库，如何通过 **Step 1 目标人脸快速召回（`YuNet + ArcFace`）**、**Branch A 全生成 AIGC 视频路由（`DefakerOne2 · Qwen3.5-2B`）** 与 **Branch B 实拍人脸轨迹鉴伪及可疑时段定位（`GenD-CLIP + TrackTempoNet`）** 的双分支级联架构，同时覆盖「全生成 AIGC 肖像盗用」与「实拍局部换脸/表情篡改」两类侵权威胁，抑制真实视频频闪与多人背景误报，并输出精准可疑时段 `[t_start, t_end]`？

### 统一级联筛查流水线（`src/cascade/unified_pipeline.py`）
1. **Step 1 · 目标人脸检索与召回（`YuNet + ArcFace`）**：快速扫帧提取 512 维身份嵌入，筛除不含受保护人物的无关视频（`FILTERED_NO_TARGET_FACE`）；
2. **Step 2 · Branch A 全生成 AIGC 视频路由（`src/cascade/aigc_router.py`）**：对含目标人物候选视频，使用整帧多模态路由器 `DefakerOne2 preview (Qwen3.5-2B)` 以 `2 FPS` 均匀采样 + `8s 窗 / 2s 步长` 滑窗评分：
   - **判定为全生成 AIGC 视频** → **直接拦截告警**（纳入非正常视频集合 `AIGC_SYNTHETIC_ALERT`，保留 8s 滑窗峰值轨迹）；
   - **判定为实拍底片（或无独显端侧优雅回退）** → **路由至 Branch B 实拍换脸定位分支**；
3. **Step 3 · Branch B 实拍轨迹鉴伪与五态裁决（`src/pipeline.py`）**：以跨帧人脸轨迹（Tracklet）为单元，由 `GenD-CLIP`（端侧 `B/16` / `INT8` 或云端 `L/14`）与画质门控时序网络 `TrackTempoNet`（含 `50% Reference Dropout` 双模式）输出五态裁决与 `[t_start, t_end]` 定位；
4. **最终统一输出**：合并输出涉及目标人物肖像侵权的**非正常视频集合报告**（区分「全生成 AIGC 侵权」与「实拍局部换脸侵权」两类结构化证据 JSON / Markdown / HTML）。

### 业务五态输出矩阵（Branch B 以人脸轨迹 Tracklet 为单元）
| 业务状态 | 触发条件 | 视频标注与处理策略 |
| :--- | :--- | :--- |
| 🟢 **本人·真实出镜** (`TARGET_REAL`) | 匹配参考照 (`P_id ≥ τ_id`) 且伪造风险低 | 绿框安全放行 |
| 🔴 **肖像侵权告警** (`TARGET_FORGERY_ALERT`) | 匹配参考照 且 检出伪造风险/区间 | 粗红框高亮 + 输出 `[t_start, t_end]` + 区分换脸冒用 / 表情篡改 |
| ⚪ **无关人物** (`UNRELATED_REAL`) | 不匹配参考照 且 伪造风险低 | 细灰框静默弱化，消除多人背景误报 |
| 🟠 **非目标人物伪造** (`NON_TARGET_FORGERY`) | 不匹配参考照 且 伪造风险高 | 定向模式隔离不报本人误警；Tab 2 支持 `1:N` 人物库溯源 |
| ⚪/🟡 **低清免强判** (`LOW_QUALITY_SKIP / REVIEW`) | `min_side < 48 px` 或画质门控 `g_t < 0.25` 占比 `≥ 70%` | 低质低风险灰框静默略过，低质高风险标黄存疑复核 |

---

## 二、六套数据集分工与零泄露规则（`data_tools/splits.py`）

| 数据集 | 所属分支 | 规模与用途 | 零泄露划分与身份映射规则 |
| :--- | :---: | :--- | :--- |
| **GenBuster-200K-mini & ViF-CoT** | Branch A | `100 + 100` 段真/AI 视频 + B 站实战 AI MV 与黄仁勋 GTC 实拍对照 | SHA-256 锁定，纯零样本路由基准与高阈值防实拍误拦检验 |
| **FilmBench (`Kling V3 / Seedance 2.0`)** | Branch A + B | `100` 段全生成人物戏剧（其中 `40` 段纳入实验 6 同源对决） | 检验 `8s/2s` 滑窗全帧复检及双分支互补收益 |
| **FaceForensics++ (`c23`)** | Branch B | `1,000` 原片 + `4,000` 伪造 (`DF / F2F / FS / NT`)，官方 `720 / 140 / 140` | `GenD-CLIP` **唯一训练集**；`DF/FS` 受害者为 `B`，`F2F/NT` 受害者为 `A` |
| **FF++ 局部像素混剪集** | Branch A + B | 5 帧余弦过渡真-假-真像素混剪：`val 65` 段、`test 115` 段 + `Case 2 (42.12s)` | 严格出自对应 `val / test` split，仅篡改时段 `[t_start, t_end]` 为正例 |
| **FF++ FaceShifter (`c23`)** | Branch A + B | 测试集 `140` 对真假视频 | **0 帧参与任何训练/校准**，纯测未见高保真换脸泛化 |
| **Google DFD & Celeb-DF-v2** | Branch B | DFD 按演员 `14 / 4 / 10` 三切分；Celeb-DF-v2 官方 `518` 测试集 + `966` 跨访谈配对 | 参考照强制跨场景（`scene` 不同）或跨访谈（`interview_id` 不同）抽取 |

---

## 三、7 组核心实验结果速览（含 1000× Bootstrap 95% CI）

> 完整数据表与图表详见 **[7 组实验完整汇总报告 (outputs/RESULTS.md)](outputs/RESULTS.md)** 与 **[方法与实验审核总览 (docs/EXPERIMENT_AUDIT_GUIDE.md)](docs/EXPERIMENT_AUDIT_GUIDE.md)**。

- **实验 1（静态主干参数高效微调与跨库泛化，视频级 AUROC）**：
  - `GenD-CLIP L/14 (+Sym-Deg)` 仅微调 **`0.0355%`** 参数（`454 KB`），在零样本 `Celeb-DF-v2 (518)` 达 **`94.89%`**（Baseline 0 `B4` 为 `81.62%`）、`DFD Test-10` 达 **`96.45%`**、未见 `FaceShifter` 达 **`86.24%`**（`B4` 为 `63.76%`）；端侧 `B/16 (+Sym-Deg)` 在 `Celeb-DF-v2` 达 **`86.90%`**。
- **实验 2（时序局部定位、抗频闪与路人抑制，全变体独立 5% FPR 公平校准）**：
  - 端侧 `TrackTempoNet-BiGRU (B/16)` 将真片频闪从单帧 `40.44 Flips/min` 压降至 **`1.48`**（降幅 `96.3%`），背景路人误报 `BG-FPR` 从 `13.62%` 降至 **`5.91%`**，`AP@tIoU=0.75` 达 **`60.88%`**；
  - 云端高精档 **`TrackTempoNet-L/14`** 将严格定位 `AP@tIoU=0.75` 进一步推高至 **`73.33%`**（`AP@0.50 = 79.02%`，帧 F1 **`85.25%`**），并将多人背景误报 `BG-FPR` 压至 **`0.79%`**！
- **实验 3（定向肖像维权四象限评估，线性插值 ROC + $\tau_{\text{id}}$ 敏感性扫描）**：
  - 相比硬规则 `Cos>0.6 & P>0.5`，`TrackTempoNet` 在 `DFD Test-10` 将四象限 `Macro-F1` 从 `49.97%` 提升至 **`75.04%` (`Edge B/16`) / `80.86%` (`Cloud L/14`)**；在 `Celeb-DF-v2` 跨访谈集从 `45.86%` 提升至 **`77.44%` (`B/16`) / `80.32%` (`L/14`, `TPR@5%FPR = 90.00%`)**。
- **实验 4（概率校准、双场景拆分 Risk-Coverage 与压缩鲁棒性）**：
  - 同框拆分曲线清晰验证：① 在同域及多人低清场景下，`<48px` + 画质门控 $g_t$ + 选择性置信度拒判将选择性风险从 `10.70%` 显著压低至 **`8.19%`**（`-2.51` 个百分点）；② 在高清大脸未见算法 `FaceShifter` 上，通过升级至 **`Cloud L/14`** 将同口径帧级风险从 `36.04%` 压降至 **`27.84%`**（视频级误判率 `57.86% → 36.43%`）。
- **实验 5（高难样本误差归因与端云双档对比）**：
  - 在 `1,358` 条测试主轨迹上，升级 `Cloud L/14` 使未见 `FaceShifter` 误判率从 `57.86%` 降至 **`36.43%`**，极微弱唇动 `NeuralTextures` 误判率从 `21.43%` 减半至 **`10.00%`**，`Celeb-DF-v2` 轨迹 AUROC 达 **`95.25%`**。
- **实验 6（双分支级联互补性实证：315 段原生 `.mp4` 同源面板 + `expanded300`）**：
  - 组员 Branch A `DefakerOne2` 在 `GenBuster` 达 **`100%`**、`FilmBench 100` 滑窗复检达 **`97.0%`**，B 站 AI MV `0.9859 / 0.8808` vs 黄仁勋实拍 `0.0110`；
  - 在 `315` 段同源混合面板同等 `5% Real-FPR` 受控误报标定下，单用 `DefakerOne2` 对 115 段实拍局部混剪召回仅 **`34.78%`**（`F1 = 76.61%`），单用 `FaceGuard` 对全生成戏剧召回仅 **`32.50%`**；**双分支级联 (`DefakerOne2 + Cloud L/14`)** 将综合异常 F1 推升至 **`95.70%`**、统一风险 AUROC 达 **`96.92%`**！
- **实验 7（端侧 ONNX INT8 动态量化与时序网络剪枝帕累托前沿）**：
  - `GenD-CLIP B/16` 动态 INT8 量化将模型体积从 `327.53 MB` 压缩至 **`84.70 MB` (`3.87×`)**，本机 CPU 单帧推理从 `306.48 ms` 提速至 **`195.30 ms` (`1.57×`)**，帧级 `ΔAUROC = -0.64%`、视频级 AUROC 保持 **`100.00%`**；
  - `TrackTempoNet-BiGRU` 50% L1 剪枝（`492.5 KB`）与结构化通道剪枝 `h=32`（`303.7 KB`, `33.8 ms`）构成端侧帕累托最优前沿。

---

## 四、快速上手与实验图表索引

### 1. 启动三 Tab 统一交互工作台 / 运行全量测试
```bash
# 启动三 Tab Gradio 工作台（Tab 1 定向维权 · Tab 2 1:N 溯源 · Tab 3 双分支级联筛查）
python -m app.workbench

# 运行全量单元测试与端到端回归测试（原有 13 项 + 新增 V2 级联/量化/剪枝/统计修复测试）
python -m pytest tests/ --basetemp=D:/dl_track_cache/pytest_tmp -v
```

### 2. 实验总报告与高清科研图表（供理解架构与制作汇报材料）
- [outputs/RESULTS.md](outputs/RESULTS.md)：实验 1～7 完整定量指标汇总表（含 1000× Bootstrap 95% 置信区间）；
- [outputs/figures/](outputs/figures/)：`fig1`～`fig7` 共 7 张 300-DPI 科研图表（`.png` 与矢量 `.pdf` 双格式）；
- [docs/EXPERIMENT_AUDIT_GUIDE.md](docs/EXPERIMENT_AUDIT_GUIDE.md)：各实验设计逻辑、核查指令与复现指引。

---

## 五、仓库目录总览

| 目录 | 内容说明 |
| :--- | :--- |
| [src/](src/) | 统一引擎核心（`src/cascade/` 双分支级联路由与批筛流水线、`src/perception/`、`src/models/`、`src/calibration/`） |
| [train/](train/) | Colab GPU 静态主干训练、V2 云端全链路升级 (`cloud_v2_upgrade.py`) 及 `TrackTempoNet` 训练 (`train_track_tempo.py`) |
| [eval/](eval/) | Stage 4 校准、实验 1～7 评测与 300-DPI 图表生成、[generate_results_md.py](eval/generate_results_md.py) |
| [app/](app/) | 三 Tab Gradio 交互工作台 ([app/workbench.py](app/workbench.py)) |
| [tests/](tests/) | Phase 1 基础单测、Phase 4 端到端回归测试与 V2 级联/量化/剪枝测试 ([test_v2_cascade_and_efficiency.py](tests/test_v2_cascade_and_efficiency.py)) |
| [models/](models/) | **仅存放最终选定的正式主力模型**（`gend_clip/`、`track_tempo/`、`calibration/`、`yunet/`）；消融与剪枝对照权重已单独归档至 [models/ablations/](models/ablations/) |
| [outputs/](outputs/) | 实验 1～7 定量 JSON、[RESULTS.md](outputs/RESULTS.md)、`figures/fig1..fig7` 300-DPI 图表及 Baseline 0 产物 |
| [docs/](docs/) | [老师要求.md](docs/老师要求.md)、[EXPERIMENT_AUDIT_GUIDE.md](docs/EXPERIMENT_AUDIT_GUIDE.md)、[OVERNIGHT_PROGRESS.md](docs/OVERNIGHT_PROGRESS.md)、[V2_UPGRADE_PROGRESS.md](docs/V2_UPGRADE_PROGRESS.md) |
| [scripts/](scripts/) | Baseline 0 原始脚本（原样保留）+ `colab_cli.sh` |
